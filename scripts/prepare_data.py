#!/usr/bin/env python3
"""Build the primitive trainer's view of the flux3_cot_repro data (CPU, seconds; nothing is copied but parquet).

The Qwen3-VL primitive policy reads a LeRobot v2.1 tree whose state IS the end-effector pose (kinematics mode
pose_state, configs/embodiments/zerith_h1_waistin_15fps.json).  This script writes that tree under $WORK:

    <out>/data/chunk-000/episode_%06d.parquet   observation.state [14]  per arm TCP xyz | rotvec | g (1 = open)
                                                observation.state_iw [17]  + waist (daogui, body_pitch, body_yaw)
                                                action [14] = observation.state[t+1] (unused by the waypoint head)
                                                timestamp / frame_index / episode_index / index / task_index (as is)
    <out>/videos/...                            SYMLINKS to the flux3 package's mp4s (nothing re-encoded)
    <out>/meta/{info,tasks,episodes,episodes_stats,products}.jsonl|json, <out>/sku -> flux3 package sku/
    <out>/dataset_stats.json                    full-data statistics (labels/stats/primitive_dataset_stats_full.json,
                                                = datasets/zerith_pnp_iw, 10,472 episodes) -- see README section 4
    <out>/dataset_stats_subset.json             the same statistics computed on these 600 episodes

observation.state_iw comes from the labels package (labels/ee/*.parquet, FK of the ACTION columns with the labels'
own chain); with --recompute it is recomputed here from the flux3 parquet (labels/tools/zerith_fk.py) and checked.
"""
import argparse, json, os, shutil, sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

ap = argparse.ArgumentParser()
ap.add_argument("--data", default=os.environ.get("DATA"), help="flux3_cot_repro/data/zerith_flux15p_repro")
ap.add_argument("--labels", default=os.environ.get("LABELS"), help="zerith_repro_labels")
ap.add_argument("--out", default=os.environ.get("IW_TREE"))
ap.add_argument("--recompute", action="store_true", help="recompute the 17-d state by FK and compare")
args = ap.parse_args()
D, L, O = args.data, args.labels, args.out
assert D and L and O, "set --data / --labels / --out (or DATA / LABELS / IW_TREE via scripts/_env.sh)"
NAMES14 = ["left_x", "left_y", "left_z", "left_rx", "left_ry", "left_rz", "left_gripper",
           "right_x", "right_y", "right_z", "right_rx", "right_ry", "right_rz", "right_gripper"]
WAIST = ["daogui", "body_pitch", "body_yaw"]
CAMS = ("observation.images.top", "observation.images.wrist_left", "observation.images.wrist_right")
if args.recompute:
    sys.path.insert(0, os.path.join(L, "tools"))
    import zerith_fk as zf

info = json.load(open(os.path.join(D, "meta", "info.json")))
eps = [json.loads(l) for l in open(os.path.join(D, "meta", "episodes.jsonl"), encoding="utf-8")]
os.makedirs(os.path.join(O, "meta"), exist_ok=True)
X, worst = [], 0.0
for e in eps:
    ep = e["episode_index"]
    rel = info["data_path"].format(episode_chunk=ep // 1000, episode_index=ep)
    tb = pq.read_table(os.path.join(D, rel))
    lab = pq.read_table(os.path.join(L, "ee", "chunk-%03d" % (ep // 1000), "episode_%06d.parquet" % ep))
    iw = np.stack(lab.column("observation.state_iw").to_numpy(zero_copy_only=False)).astype(np.float32)
    assert len(iw) == tb.num_rows == e["length"], (ep, len(iw), tb.num_rows)
    if args.recompute:
        A = np.stack(tb.column("action").to_numpy(zero_copy_only=False))
        worst = max(worst, float(np.abs(zf.iw_state17(A).astype(np.float32) - iw).max()))
    st = iw[:, :14]
    ac = np.vstack([st[1:], st[-1:]])
    cols = {"observation.state": pa.array(st.tolist(), type=pa.list_(pa.float32(), 14)),
            "observation.state_iw": pa.array(iw.tolist(), type=pa.list_(pa.float32(), 17)),
            "action": pa.array(ac.tolist(), type=pa.list_(pa.float32(), 14))}
    for k in ("timestamp", "frame_index", "episode_index", "index", "task_index"):
        cols[k] = tb.column(k)
    dst = os.path.join(O, rel)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    pq.write_table(pa.table(cols), dst)
    for cam in CAMS:
        vrel = info["video_path"].format(episode_chunk=ep // 1000, video_key=cam, episode_index=ep)
        src, d = os.path.join(os.path.abspath(D), vrel), os.path.join(O, vrel)
        assert os.path.exists(src), src
        os.makedirs(os.path.dirname(d), exist_ok=True)
        if os.path.lexists(d):
            os.remove(d)
        os.symlink(src, d)
    X.append(iw)

feats = {k: dict(v) for k, v in info["features"].items()
         if k in CAMS or k in ("timestamp", "frame_index", "episode_index", "index", "task_index")}
feats["observation.state"] = {"dtype": "float32", "shape": [14], "names": NAMES14}
feats["observation.state_iw"] = {"dtype": "float32", "shape": [17], "names": NAMES14 + WAIST}
feats["action"] = {"dtype": "float32", "shape": [14], "names": NAMES14}
out_info = dict(info, robot_type="zerith_h1_pose14", features=feats,
                _source={"data": os.path.abspath(D), "labels": os.path.abspath(L),
                         "builder": "qwen_primitive_repro/scripts/prepare_data.py",
                         "state": "per arm TCP xyz (wrist_pitch + 0.11924 x) + unwrapped rotvec + g (1 open), from the "
                                  "ACTION columns like the labels; state_iw adds waist[3]; action = state[t+1]"})
json.dump(out_info, open(os.path.join(O, "meta", "info.json"), "w"), indent=2)
for name in ("tasks.jsonl", "episodes.jsonl", "products.jsonl"):
    shutil.copyfile(os.path.join(D, "meta", name), os.path.join(O, "meta", name))
with open(os.path.join(O, "meta", "episodes_stats.jsonl"), "w") as fh:
    for e in eps:
        fh.write(json.dumps({"episode_index": e["episode_index"], "stats": {}}) + "\n")
if not os.path.lexists(os.path.join(O, "sku")):
    os.symlink(os.path.join(os.path.abspath(D), "sku"), os.path.join(O, "sku"))

Xa = np.concatenate(X).astype(np.float64)
S = Xa[:, :14]


def st_(x, rows):
    d = {"min": x.min(0), "max": x.max(0), "q01": np.percentile(x, 1, 0), "q99": np.percentile(x, 99, 0),
         "mean": x.mean(0), "std": x.std(0)}
    o = {}
    for k, v in d.items():
        o["stepwise_" + k] = [v.tolist()] * rows
        o["global_" + k] = v.tolist()
    return {"default": o}


Acts = np.vstack([S[1:], S[-1:]])
json.dump({"state": st_(S, 1), "action": st_(Acts, 4), "num_episodes": len(eps), "num_transition": len(Xa)},
          open(os.path.join(O, "dataset_stats_subset.json"), "w"))
shutil.copyfile(os.path.join(L, "stats", "primitive_dataset_stats_full.json"), os.path.join(O, "dataset_stats.json"))
json.dump({"observation.state": {k: getattr(S, k)(0).tolist() for k in ("mean", "std", "min", "max")}},
          open(os.path.join(O, "meta", "stats.json"), "w"))
print("[prepare] %d episodes, %d frames -> %s%s" % (len(eps), len(Xa), O,
      (" | FK recompute max |d| %.2e" % worst) if args.recompute else ""))
