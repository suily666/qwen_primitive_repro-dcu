"""log pi of ONE replan decision of the primitive policy, shared by deploy and training.

The same function scores a decision twice: in `deploy_policy` right after the
sampled decode (the behaviour log-prob written to the rollout log) and in the
trainer on the re-encoded rollout (the PPO ratio's numerator). Two copies would
drift; the round trip (`--rl-roundtrip`) compares exactly these two numbers.

WHAT COUNTS AS THE ACTION (doc section 3.2)
-------------------------------------------
A replan samples a window of N elements x 2 arms but the executor runs only
element n0, the first one not already satisfied (`_first_unsatisfied`):

- verbs of elements 0..n0, both arms. Elements before n0 were sampled too, and
  their being satisfied is what made the executor skip them.
- slots of element n0, for every arm whose verb is not DONE:
  * the K waypoint slots, all 9 dims (HOLD arms move too -- the executor runs
    every non-DONE arm's waypoints);
  * scalar slot dims 0:2 (gripper start/end) only where the executor reads
    them, i.e. not for DONE and not for GRIP_KEEP_VERBS (those re-issue the
    last commanded grip).
- n0 == -1: the executor found the whole window satisfied and the episode ends.
  The action is the verbs up to and including the first all-DONE element (all
  of them if there is none); no slots.
- n0 == -2: the executor aborted before choosing (stuck TCP). Not an action;
  log pi is 0 and the dataset drops the decision.

Elements after n0 are masked: they never touched the environment.

SHARED SLOT NOISE
-----------------
`slot_noise="shared"` draws ONE eps per (element, arm, dim) for all K waypoint
slots (primitive_infer._slot_noise), so the sample is mean + sigma * eps with
the same eps on every waypoint. The density of that sample is the density of
the OFFSET: r = mean_k (z_k - mu_k) ~ N(0, sigma^2) per dim. Under updated
means the same formula scores the logged path as "the new mean path plus the
offset that best explains it", which is what the ratio needs. "iid" scores
every waypoint dim independently.
"""

from __future__ import annotations

import math

import torch

from ..datasets.lerobot.primitive_action import GRIP_KEEP_VERBS, VERB_ID, VERBS

N0_PLAN_COMPLETE = -1
N0_ABORTED = -2

_LOG_2PI = math.log(2.0 * math.pi)


def _verb_sets(device):
    done = VERB_ID["DONE"]
    keep = torch.tensor(sorted(VERB_ID[v] for v in GRIP_KEEP_VERBS if v in VERB_ID),
                        dtype=torch.long, device=device)
    return done, keep


def exec_masks(verb_id: torch.Tensor, n0: torch.Tensor):
    """-> (verb_mask [B,N,2], wp_arm [B,N,2], sc_arm [B,N,2]) bool.

    `verb_id` [B,N,2] long, `n0` [B] long (see module docstring for -1 / -2).
    """
    B, N, A = verb_id.shape
    dev = verb_id.device
    done, keep = _verb_sets(dev)
    n0 = n0.to(dev).long()
    rows = torch.arange(N, device=dev).view(1, N)                       # [1,N]
    is_done = verb_id == done                                           # [B,N,2]
    # ids past the vocabulary are executed as HOLD (deploy_policy), a grip-keep verb
    is_keep = torch.isin(verb_id, keep) | (verb_id >= len(VERBS))

    # n0 >= 0: verbs of rows 0..n0
    vm_exec = (rows <= n0.view(B, 1)) & (n0.view(B, 1) >= 0)
    # n0 == -1: rows up to and including the first all-DONE row (all rows if none)
    all_done = is_done.all(-1)                                          # [B,N]
    first = torch.where(all_done.any(-1), all_done.float().argmax(-1),
                        torch.full((B,), N - 1, device=dev, dtype=torch.long))
    vm_done = (rows <= first.view(B, 1)) & (n0.view(B, 1) == N0_PLAN_COMPLETE)
    verb_mask = (vm_exec | vm_done).unsqueeze(-1).expand(B, N, A).clone()

    at_n0 = (rows == n0.view(B, 1)).unsqueeze(-1).expand(B, N, A)       # False when n0 < 0
    wp_arm = at_n0 & ~is_done
    sc_arm = wp_arm & ~is_keep
    return verb_mask, wp_arm, sc_arm


def verb_log_probs(verb_logits, verb_temp=1.0, verb_eps=0.0, verb_eps_ids=()):
    """[B,N,2,V] log of the BEHAVIOUR verb distribution (primitive_infer._sample_verb):
    (1 - eps) softmax(logits / T) + eps * Uniform(verb_eps_ids). T, eps: float or [B]."""
    dev = verb_logits.device
    T = torch.as_tensor(verb_temp, dtype=torch.float32, device=dev)
    T = T.view(-1, 1, 1, 1) if T.ndim else T
    lsm = torch.log_softmax(verb_logits.float() / T, dim=-1)
    eps = torch.as_tensor(verb_eps, dtype=torch.float32, device=dev)
    if not bool((eps > 0).any()):
        return lsm
    eps = eps.view(-1, 1, 1, 1) if eps.ndim else eps
    ids = list(verb_eps_ids)
    if not ids:
        raise ValueError("verb_eps > 0 needs verb_eps_ids")
    lu = torch.full_like(lsm, float("-inf"))
    lu[..., ids] = -math.log(len(ids))
    # log((1-eps) p + eps u); eps = 0 rows reduce to lsm exactly (log(0) = -inf)
    return torch.logaddexp(torch.log1p(-eps) + lsm, torch.log(eps) + lu)


def _normal_logpdf(x, std):
    return -0.5 * (x / std) ** 2 - torch.log(std) - 0.5 * _LOG_2PI


def decision_logp(verb_logits, verb_id, mu, z, std, n0, *, k_waypoints: int,
                  verb_temp=1.0, slot_noise: str = "shared", verb_eps=0.0, verb_eps_ids=()):
    """-> (logp_verb [B], logp_slot [B]) float32.

    verb_logits [B,N,2,V]; verb_id [B,N,2]; mu / z [B,N,2,S,D] the slot mean and the
    executed (sampled) slots, both in the normaliser's space; std [B,N,2,S,D] the
    behaviour sigma (head sigma x slot_scale); n0 [B]. `verb_temp` is a float or
    a [B] tensor. Verb sampling must have used minp = 0 (the truncated
    distribution's support depends on the probabilities themselves).
    """
    vm, wp_arm, sc_arm = exec_masks(verb_id, n0)
    lsm = verb_log_probs(verb_logits, verb_temp, verb_eps, verb_eps_ids)
    lp_v = lsm.gather(-1, verb_id.long().clamp(0, lsm.shape[-1] - 1).unsqueeze(-1))[..., 0]
    logp_verb = (lp_v * vm).sum(dim=(1, 2))

    K = int(k_waypoints)
    r = (z.float() - mu.float())
    sd = std.float()
    if str(slot_noise) == "shared":
        off = r[..., :K, :].mean(dim=-2)                                # [B,N,2,D]
        lp_w = _normal_logpdf(off, sd[..., :K, :].mean(dim=-2)).sum(-1)
    else:
        lp_w = _normal_logpdf(r[..., :K, :], sd[..., :K, :]).sum(dim=(-1, -2))
    lp_s = _normal_logpdf(r[..., K, 0:2], sd[..., K, 0:2]).sum(-1)       # [B,N,2]
    logp_slot = (lp_w * wp_arm).sum(dim=(1, 2)) + (lp_s * sc_arm).sum(dim=(1, 2))
    return logp_verb, logp_slot


def decision_kl(verb_logits_ref, verb_logits, verb_id, mu_ref, mu, std, n0, *,
                k_waypoints: int, verb_temp=1.0, verb_eps=0.0, verb_eps_ids=()):
    """-> (kl_verb [B], kl_slot [B]) float32: KL(pi_ref || pi) over the EXECUTED part
    of the decision (the same masks `decision_logp` scores).

    For the augmentation-consistency term (DrAC-style): `ref` is the policy on the
    observation the action was sampled from (pass it detached), the other the same
    policy on an appearance-augmented copy. Verbs: the behaviour distribution
    (temperature + eps mixture) at every executed row, both arms. Slots: equal-sigma
    Gaussians, KL = 0.5 ((mu - mu_ref) / std)^2, scored PER WAYPOINT even under shared
    noise -- the shared-noise density only sees the mean offset, so it would let the
    augmented path change shape for free.
    """
    vm, wp_arm, sc_arm = exec_masks(verb_id, n0)
    lr = verb_log_probs(verb_logits_ref, verb_temp, verb_eps, verb_eps_ids)
    lq = verb_log_probs(verb_logits, verb_temp, verb_eps, verb_eps_ids)
    pr = lr.exp()
    kv = torch.where(pr > 0, pr * (lr - lq), torch.zeros_like(pr)).sum(-1)    # [B,N,2]
    kl_verb = (kv * vm).sum(dim=(1, 2))

    K = int(k_waypoints)
    q = ((mu.float() - mu_ref.float()) / std.float()) ** 2 * 0.5
    kw = q[..., :K, :].sum(dim=(-1, -2))                                     # [B,N,2]
    ks = q[..., K, 0:2].sum(-1)
    kl_slot = (kw * wp_arm).sum(dim=(1, 2)) + (ks * sc_arm).sum(dim=(1, 2))
    return kl_verb, kl_slot
