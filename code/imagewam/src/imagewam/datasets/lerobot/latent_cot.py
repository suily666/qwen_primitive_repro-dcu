"""Latent chain-of-thought for the primitive policy: schema, label store, tokens.

Design (docs/latent_cot_b0_design_20260928.md, framework in
docs/vla_latent_cot_enhancement_framework_20260920.md):

    [instr][images][history][proprio][ z_A x12 | z_B x4 ][verb slots] [CoT_A][CoT_B]
                                      ^^^^^^^^^^^^^^^^^^^               ^^^^^^^^^^^^^
                                      learnable latents, read by        TRAINING ONLY:
                                      the verb head (causal) and the    teacher-forced text,
                                      tower (context K/V) -- at train   CoT_A reads z_A + its
                                      AND at deploy                     own prefix, CoT_B reads
                                                                        z_B + its own prefix

The CoT tail is never decoded at deployment; its only job is the CE gradient
that forces z to carry what the text says (SELR's bottleneck). Nothing before
it can see it (it is the causal tail), and the tower's context mask excludes it.

Eight keys, two latents each. Group A = state, group B = decision:

    progress  "left approach"                target_l/r "bottle [x0,y0,x1,y1]" | none
    dest_l/r  "(x,y)" | none                 delta      "dx=+32 dy=+03 dz=-17"
    left/right  "GRASP" | "MOVE" | ...  (verb only; the points live in dest)

Label values come from scripts/action_space/91_build_latent_cot_labels.py; a
null value is an ignore label (-100), and the key is then left out of the text.
"""

from __future__ import annotations

import bisect
import json

GROUP_A = ("progress", "target_l", "target_r", "dest_l", "dest_r", "delta")
GROUP_B = ("left", "right")
KEYS = GROUP_A + GROUP_B
PREFIX = {
    "progress": "progress: ", "target_l": "left target: ", "target_r": "right target: ",
    "dest_l": "left destination: ", "dest_r": "right destination: ", "delta": "delta: ",
    "left": "left arm: ", "right": "right arm: ",
}
#: What each latent row is seeded from (mean word embedding), two rows per key.
LATENT_SEED_WORDS = {
    "progress": "progress", "target_l": "left target", "target_r": "right target",
    "dest_l": "left destination", "dest_r": "right destination", "delta": "offset",
    "left": "left arm", "right": "right arm",
}


def latent_groups(n_latent: int) -> tuple[int, int]:
    """(n_A, n_B): latents split in proportion to the keys, 6:2."""
    if n_latent <= 0:
        return (0, 0)
    if n_latent % len(KEYS):
        raise ValueError("n_latent=%d must be a multiple of %d (keys)" % (n_latent, len(KEYS)))
    per = n_latent // len(KEYS)
    return (per * len(GROUP_A), per * len(GROUP_B))


def latent_seed_words(n_latent: int) -> list[str]:
    per = n_latent // len(KEYS)
    return [LATENT_SEED_WORDS[k] for k in KEYS for _ in range(per)]


class CotLabelStore:
    """Per-frame CoT labels from 91_build_latent_cot_labels.py (run-length spans)."""

    def __init__(self, path: str):
        self.path = path
        self.spans: dict[int, tuple[list[int], list]] = {}
        with open(path) as fh:
            for line in fh:
                r = json.loads(line)
                sp = r["spans"]
                self.spans[int(r["episode_index"])] = ([int(a) for a, _, _ in sp], sp)

    def __len__(self):
        return len(self.spans)

    def get(self, episode_index: int, frame_index: int):
        hit = self.spans.get(int(episode_index))
        if hit is None:
            return None
        starts, sp = hit
        i = bisect.bisect_right(starts, int(frame_index)) - 1
        if i < 0:
            return None
        a, b, lab = sp[i]
        return lab if a <= int(frame_index) < b else None


class CotTokenizer:
    """Label dict -> (ids, labels, group, weight) for the CoT tail.

    Prefix tokens ("left target: ") carry label -100: they are template, the
    model gets them for free, and supervising them would let the CE fall
    without z carrying anything (the framework doc's "template tokens dominate"
    trap). Only the value tokens are supervised.
    """

    def __init__(self, tokenizer, weight_a: float = 1.0, weight_b: float = 0.3):
        self.tok = tokenizer
        self.w = {1: float(weight_a), 2: float(weight_b)}
        self._pre = {k: self._enc(v) for k, v in PREFIX.items()}

    def _enc(self, s):
        return list(self.tok.encode(s, add_special_tokens=False))

    def group_tokens(self, lab: dict, keys, group: int):
        ids, labels = [], []
        for k in keys:
            v = lab.get(k)
            if v is None:
                continue
            val = self._enc(str(v) + "\n")
            ids += self._pre[k] + val
            labels += [-100] * len(self._pre[k]) + val
        return ids, labels, [group] * len(ids), [self.w[group]] * len(ids)

    def __call__(self, lab: dict):
        a = self.group_tokens(lab, GROUP_A, 1)
        b = self.group_tokens(lab, GROUP_B, 2)
        return tuple(x + y for x, y in zip(a, b))


def shift_targets(labels, groups):
    """Target at position p = label of token p+1 when p+1 is in the SAME group.

    So every supervised prediction is made FROM a CoT position of that group --
    whose attention the mask restricts to its own latents and its own prefix --
    never from the last verb slot or from the other group's text.
    """
    n = len(labels)
    out = [-100] * n
    for p in range(n - 1):
        if groups[p] and groups[p + 1] == groups[p] and labels[p + 1] >= 0:
            out[p] = labels[p + 1]
    return out
