#!/usr/bin/env python3
"""Data self-check (CPU, seconds): the prepared tree, the primitive labels, the latent-CoT labels and the product
sidecar agree with each other.  Run after scripts/prepare_data.py:
    bash -c '. scripts/_env.sh && python3 scripts/check_data.py'
"""
import json, os, sys

import numpy as np
import pyarrow.parquet as pq

T, L = os.environ["IW_TREE"], os.environ["LABELS"]
ok = True


def bad(msg):
    global ok
    ok = False
    print("[FAIL]", msg)


info = json.load(open(os.path.join(T, "meta", "info.json")))
eps = {json.loads(l)["episode_index"]: json.loads(l) for l in open(os.path.join(T, "meta", "episodes.jsonl"))}
tasks = {json.loads(l)["task_index"]: json.loads(l)["task"] for l in open(os.path.join(T, "meta", "tasks.jsonl"))}
f = info["features"]
print("[tree] episodes=%d frames=%d fps=%s state=%s state_iw=%s cams=%s" % (
    len(eps), info["total_frames"], info["fps"], f["observation.state"]["shape"], f["observation.state_iw"]["shape"],
    [k for k, v in f.items() if v.get("dtype") == "video"]))
for ep in (0, len(eps) - 1):
    tb = pq.read_table(os.path.join(T, info["data_path"].format(episode_chunk=ep // 1000, episode_index=ep)))
    if tb.num_rows != eps[ep]["length"]:
        bad("episode %d rows %d != length %d" % (ep, tb.num_rows, eps[ep]["length"]))
    for cam in [k for k, v in f.items() if v.get("dtype") == "video"]:
        v = os.path.join(T, info["video_path"].format(episode_chunk=ep // 1000, video_key=cam, episode_index=ep))
        if not os.path.exists(v):
            bad("missing video %s (symlink target gone?)" % v)

labs = [json.loads(l) for l in open(os.path.join(L, "primitive_labels_v10_arc8p2", "shard_000.jsonl"))]
n_el, verbs = 0, {}
for r in labs:
    ep, n = r["episode_index"], r["n_frames"]
    if ep not in eps or eps[ep]["length"] != n:
        bad("label episode %d n_frames %d vs tree %s" % (ep, n, eps.get(ep, {}).get("length")))
        continue
    for p in r["primitives"]:
        n_el += 1
        verbs[p["verb"]] = verbs.get(p["verb"], 0) + 1
        if not (0 <= p["t0"] < p["t1"] <= n):
            bad("ep %d element t0 %d t1 %d outside [0, %d]" % (ep, p["t0"], p["t1"], n))
        if any(not (0 <= w["t"] < n) for w in p.get("waypoints", [])):
            bad("ep %d waypoint t outside the episode" % ep)
    if r.get("fps") != 15.0:
        bad("ep %d label fps %s (must be 15)" % (ep, r.get("fps")))
print("[labels] episodes=%d elements=%d verbs=%s" % (len(labs), n_el, dict(sorted(verbs.items()))))

cots = {json.loads(l)["episode_index"]: json.loads(l) for l in open(os.path.join(L, "latent_cot_v1", "cot-zerith-v10.jsonl"))}
for ep, r in cots.items():
    if r["n_frames"] != eps[ep]["length"] or r["spans"][-1][1] != r["n_frames"]:
        bad("cot episode %d spans do not cover its %d frames" % (ep, eps[ep]["length"]))
print("[cot] episodes=%d" % len(cots))

prod = {json.loads(l)["episode_index"]: json.loads(l) for l in open(os.path.join(T, "meta", "products.jsonl"), encoding="utf-8")}
named = sum(1 for p in prod.values() if p.get("product_name"))
img = [p for p in prod.values() if p.get("product_name") and p.get("sku_image")]
missing = [p["sku_image"] for p in img if not os.path.exists(os.path.join(T, p["sku_image"]))]
if missing:
    bad("%d SKU images missing, e.g. %s" % (len(missing), missing[:2]))
print("[product] episodes=%d named=%d sku_image=%d" % (len(prod), named, len(img)))

for ep in (0, len(eps) // 2, len(eps) - 1):
    r = next((x for x in labs if x["episode_index"] == ep), None)
    p0 = r["primitives"][0] if r else None
    span0 = cots[ep]["spans"][0][2] if ep in cots else None
    print("[sample %d] task=%r product=%r | element 0: %s %s t %d-%d (%d wp) | cot@0=%s" % (
        ep, tasks[pq.read_table(os.path.join(T, info["data_path"].format(episode_chunk=0, episode_index=ep)),
                                columns=["task_index"]).column(0)[0].as_py()],
        prod[ep].get("product_name"), p0 and p0["verb"], p0 and p0["arm"], p0["t0"] if p0 else -1,
        p0["t1"] if p0 else -1, len(p0["waypoints"]) if p0 else 0, json.dumps(span0, ensure_ascii=False)))
print("OK" if ok else "FAILED")
sys.exit(0 if ok else 1)
