"""Cached autoregressive inference for the primitive policy.

WHY THIS EXISTS
---------------
Training is teacher-forced: every verb slot is shown the TRUE verbs before it.
Inference has to feed back the verbs it decoded, or it is answering a different
question -- measured on the trained checkpoint, feeding every slot <BOP> at once
drops verb accuracy from 100% to 41%, silently.

Done naively that costs N*2 = 16 FULL backbone forwards per inference, because
each decoded verb changes the prompt.  With a KV cache it costs ONE prefix
forward (the ~780 tokens of images, instruction and proprio, which do not
change) plus 16 single-token steps.

A SECOND THING THE CACHE GIVES US FOR FREE
------------------------------------------
The action tower attends over the backbone's per-layer K/V.  Training
reconstructs those from `output_hidden_states` by re-applying each layer's own
projections.  The cache simply *is* them -- already post-k_norm, already
post-RoPE, and already carrying the DeepStack injection that layers 1-3 see.
So the cached path is both cheaper and strictly more faithful; the reconstruction
exists for training, where there is no cache.
"""

from __future__ import annotations

import torch

from ...datasets.lerobot.primitive_action import SLOT_DIM, SLOT_WAYPOINT
from ...utils.hf_compat import get_rope_index as hf_get_rope_index
from ...utils.hf_compat import split_image_features


class CachedPrimitiveDecoder:
    """One-prefix, N-step verb decoding plus the slot head."""

    def __init__(self, policy, spec):
        self.p = policy
        self.spec = spec
        self.vl = policy._vl_model()
        if self.vl is None:
            raise ValueError("cached inference needs a Qwen3-VL backbone")

    # -- prompt ---------------------------------------------------------------
    def _embed(self, lm_kwargs, attention_mask, proprio, proprio_positions,
               recent_dt, recent_valid, recent_spans, verb_positions, bop,
               history=None, history_positions=None):
        p, vl = self.p, self.vl
        lm_kwargs = dict(lm_kwargs)
        ids = lm_kwargs.pop("input_ids")
        pixel_values = lm_kwargs.pop("pixel_values", None)
        grid = lm_kwargs.pop("image_grid_thw", None)

        emb = vl.get_input_embeddings()(ids)
        visual_pos_masks, deepstack = None, None
        if pixel_values is not None:
            feats, deepstack = split_image_features(
                vl.get_image_features(pixel_values.to(vl.dtype), grid))
            feats = torch.cat(feats, dim=0).to(emb.device, emb.dtype)
            mask, _ = vl.get_placeholder_mask(ids, inputs_embeds=emb, image_features=feats)
            emb = emb.masked_scatter(mask, feats)
            visual_pos_masks = mask[..., 0]
        # AFTER the image merge: masked_scatter replaces the placeholder
        # embedding, so anything written before it is discarded.
        emb = p._add_recent_dt(emb, recent_spans, recent_dt, recent_valid)
        if proprio is not None:
            emb = p._write_slots(emb, p.proprio_encoder(proprio.to(emb.dtype)),
                                 proprio_positions)
        B = emb.shape[0]
        if history is not None and history_positions is not None:
            h = history.to(emb.device).long().reshape(B, -1).clamp(
                0, p.verb_embed.num_embeddings - 1)
            emb = p._write_slots(emb, p.verb_embed(h),
                                 history_positions.reshape(B, -1))
        if getattr(p, "align_q", None) is not None:
            # LingBot align queries: reserved right before the latents
            # (PromptBuilder n_align); same filler check as the latents below.
            ap = p.align_positions(verb_positions)
            fill = ids.gather(1, verb_positions.reshape(B, -1)[:, :1].to(ids.device))
            if not bool((ids.gather(1, ap.to(ids.device)) == fill).all()):
                raise ValueError(
                    "this policy has %d align queries but the prompt did not reserve them "
                    "-- build the PromptBuilder with n_align=%d (from the checkpoint's "
                    "args)" % (p.n_align, p.n_align))
            emb = p.write_align(emb, verb_positions)
        if getattr(p, "latent_embed", None) is not None:
            # The latents sit right before the verb block (PromptBuilder with
            # n_latent). A prompt built WITHOUT them would put real text and
            # proprio/history there; every reserved position carries the same
            # filler id as the verb slots, so check that before overwriting.
            lp = p.latent_positions(verb_positions)
            fill = ids.gather(1, verb_positions.reshape(B, -1)[:, :1].to(ids.device))
            if not bool((ids.gather(1, lp.to(ids.device)) == fill).all()):
                raise ValueError(
                    "this policy has %d latent-CoT queries but the prompt did not reserve "
                    "them -- build the PromptBuilder with n_latent=%d (from the "
                    "checkpoint's args)" % (p.n_latent, p.n_latent))
            emb = p.write_latents(emb, verb_positions)
        if getattr(p, "slotq_embed", None) is not None:
            # The slot queries sit right AFTER the verb block; same filler check
            # as the latents. A prompt built without them has nothing reserved
            # there and the scatter would land on real tokens.
            sp = p.slotq_positions(verb_positions)
            fill = ids.gather(1, verb_positions.reshape(B, -1)[:, :1].to(ids.device))
            if not bool((ids.gather(1, sp.reshape(B, -1).to(ids.device)) == fill).all()):
                raise ValueError(
                    "this policy has %d slot queries but the prompt did not reserve "
                    "them -- build the PromptBuilder with n_slotq=%d (from the "
                    "checkpoint's args)"
                    % (p.slotq_embed.num_embeddings, p.slotq_embed.num_embeddings))
            emb = p.write_slotq(emb, verb_positions)
        vin = torch.full((B, verb_positions[0].numel()), int(bop),
                         dtype=torch.long, device=emb.device)
        emb = p._write_slots(emb, p.verb_embed(vin), verb_positions.reshape(B, -1))
        pos, _ = hf_get_rope_index(
            vl, ids, grid, None,
            attention_mask=None if attention_mask is None else attention_mask.long())
        return emb, pos, visual_pos_masks, deepstack

    # -- the decode -----------------------------------------------------------
    @torch.no_grad()
    def decode(self, *, lm_kwargs, attention_mask, verb_positions, proprio=None,
               history=None, history_positions=None,
               proprio_positions=None, recent_dt_index=None, recent_valid=None,
               recent_spans=None, bop=None, objective="gauss", n_steps=4,
               slot_type=None, slot_mask=None, generator=None, geo_views01=None,
               sample=None):
        """-> dict with verb_id / speed_id / until_id / anchor / slots [B,N,2,S,D].

        `sample=None` is the greedy decode, bit-identical to what every earlier
        number was measured with. A dict turns on SAMPLING (EXPO-FT stage 0,
        docs/expo_ft_integration_20260928.md):

        - `verb_temp`, `verb_minp`: each verb is drawn from softmax(logits / T)
          restricted to classes with p >= minp (the argmax always survives), and
          the DRAWN verb is what the next verb step conditions on -- the verb
          block is autoregressive, so sampling only the output would decode
          later verbs against a history that was never chosen.
        - `slot_scale`, `slot_noise`: gauss slots become mean + scale * sigma *
          eps, with sigma the head's own learned per-(slot type, dim) scale.
          `slot_noise="shared"` draws ONE eps per (element, arm, dim) for all
          waypoint slots, so a sample is a coherently shifted path rather than
          jitter; scalar slots get independent eps. "iid" = independent for all.
        - `generator`: a torch.Generator on the model's device. REQUIRED --
          RoboTwin reseeds the GLOBAL torch RNG with the scene seed in
          setup_demo, so global draws would repeat across replicas of a scene.

        speed / until stay argmax.

        `slot_type` / `slot_mask` say which slots exist.  At deployment they come
        from the decoded VERBS (a MOVE has waypoints, a HOLD has none), so the
        caller builds them after the verbs are known; passing them in keeps this
        function about decoding and not about the verb table's semantics.
        """
        from transformers.cache_utils import DynamicCache

        p, vl = self.p, self.vl
        lm = vl.language_model
        bop = int(bop if bop is not None else p.verb_embed.num_embeddings - 1)
        emb, pos, vmask, deep = self._embed(
            lm_kwargs, attention_mask, proprio, proprio_positions,
            recent_dt_index, recent_valid, recent_spans, verb_positions, bop,
            history, history_positions)

        B, L, H = emb.shape
        vp = verb_positions.reshape(B, -1)
        n_verb = vp.shape[1]
        n_slotq = (int(p.slotq_embed.num_embeddings)
                   if getattr(p, "slotq_embed", None) is not None else 0)
        first = int(vp.min())
        want = first + torch.arange(n_verb, device=vp.device)
        if not bool((vp == want).all()) or first + n_verb + n_slotq != L:
            # Every sample's verb block IS its own contiguous tail, but a batch is
            # RIGHT-PADDED to the longest prompt, so the blocks sit at different
            # absolute positions and only the longest one ends the tensor. The
            # single-token steps address one shared position, so a mixed-length
            # batch would step the short samples through their own padding while
            # still returning finite numbers.
            #
            # Deployment is batch=1 (one robot, one observation), so this is a
            # real restriction only for offline batch scoring. With slot queries
            # the tail is verb block + slotq block, in that order.
            raise ValueError(
                "cached decoding needs the verb block (+ %d slot queries) to be the "
                "contiguous tail of EVERY sample. Got verb positions %s..%s in a "
                "prompt of %d, which means the batch is right-padded to mixed "
                "lengths -- decode with batch=1, or pad on the left."
                % (n_slotq, int(vp.min()), int(vp.max()), L))

        # From the config: a hybrid backbone (Qwen3.5) needs per-layer-type cache
        # slots -- conv + recurrent state for its linear-attention layers. A bare
        # DynamicCache() has none and dies in update_conv_state (IndexError).
        try:
            cache = DynamicCache(config=lm.config)
        except TypeError:          # a transformers without config-aware caches
            cache = DynamicCache()
        am = attention_mask
        # DeepStack only where the backbone has it (Qwen3-VL); Qwen3.5 has none.
        ds_kw = {}
        if deep:
            ds_kw = {"visual_pos_masks": vmask[:, :first] if vmask is not None else None,
                     "deepstack_visual_embeds": deep}
        # Linear-attention taps (TowerConfig.lin_kv): the cache holds only their
        # recurrent state, so collect those layers' INPUT hidden states over the
        # prefix and every verb step and project them like training does.
        lin_taps = ([i for i in p.tower.layer_map if str(i) in getattr(p, "lin_kv", {})]
                    if p.tower is not None else [])
        lin_hs = {i: [] for i in lin_taps}
        f3 = getattr(p, "flux3_head", None) is not None
        hs_kw = {"output_hidden_states": True} if lin_taps else {}
        pre_kw = {"output_hidden_states": True} if (lin_taps or f3) else {}
        # 1. the PREFIX: everything that does not change while decoding.
        out = lm(inputs_embeds=emb[:, :first], position_ids=pos[..., :first],
                 attention_mask=None if am is None else am[:, :first],
                 past_key_values=cache, use_cache=True, return_dict=True, **ds_kw, **pre_kw)
        # qwen_flux3 reads the prefix hidden states (instruction, latents, current
        # views all sit before the verb block; causal, so same as training's full pass)
        prefix_hs = out.hidden_states if f3 else None
        # the prefix's final hidden states: what the geo text path reads
        # (training reads `hs[-1]` over the same causal prefix)
        prefix_last = out.last_hidden_state
        for i in lin_taps:
            lin_hs[i].append(out.hidden_states[i])

        # 2. one token per verb slot, feeding back what was decoded.
        verb_logits, until_logits, speed_logits, anchors, hiddens = [], [], [], [], []
        picked = []
        if sample is not None and sample.get("generator") is None:
            raise ValueError("decode(sample=...) needs sample['generator'] (see docstring)")
        step_emb = emb[:, first:first + 1]
        for k in range(n_verb):
            o = lm(inputs_embeds=step_emb,
                   position_ids=pos[..., first + k:first + k + 1],
                   attention_mask=None if am is None else am[:, :first + k + 1],
                   past_key_values=cache, use_cache=True, return_dict=True, **hs_kw)
            for i in lin_taps:
                lin_hs[i].append(o.hidden_states[i])
            h = o.last_hidden_state[:, -1]                      # [B, H]
            vl_, ul_, sl_ = p.verb_head(h.unsqueeze(1))
            verb_logits.append(vl_[:, 0])
            until_logits.append(ul_[:, 0])
            speed_logits.append(sl_[:, 0])
            anchors.append(p.anchor_head(h.unsqueeze(1))[:, 0])
            hiddens.append(h)
            pick = None if sample is None else _sample_verb(vl_[:, 0], sample)
            if pick is not None:
                picked.append(pick)
            if k + 1 < n_verb:
                nxt = (vl_[:, 0].argmax(-1) if pick is None else pick
                       ).clamp(0, p.verb_embed.num_embeddings - 1)
                step_emb = p.verb_embed(nxt).unsqueeze(1).to(emb.dtype)

        # 2b. the slot queries (slotq variant): one token at a time after the
        # verbs. They sit AFTER the verb block, so their hidden states only
        # exist once every verb step has run; feeding the static table rows in
        # flat order through the SAME cache reproduces the training forward's
        # causal layout exactly (the CPU test checks this against a full
        # teacher-forced encode, position for position).
        slotq_hidden = None
        if n_slotq:
            rows = p.slotq_embed.weight.to(emb.dtype)
            base = first + n_verb
            sq = []
            for k in range(n_slotq):
                o = lm(inputs_embeds=rows[k].view(1, 1, H).expand(B, -1, -1),
                       position_ids=pos[..., base + k:base + k + 1],
                       attention_mask=(None if am is None
                                       else am[:, :base + k + 1]),
                       past_key_values=cache, use_cache=True, return_dict=True)
                sq.append(o.last_hidden_state[:, -1])
            slotq_hidden = torch.stack(sq, 1).reshape(B, *p.slotq_shape, H)

        N, A = self.spec.n_lookahead, 2
        stack = lambda xs: torch.stack(xs, 1).reshape(B, N, A, -1)  # noqa: E731
        verb_logits = stack(verb_logits)
        out = {
            "verb_id": (verb_logits.argmax(-1) if sample is None
                        else torch.stack(picked, 1).reshape(B, N, A)),
            "speed_id": stack(speed_logits).argmax(-1),
            "until_id": stack(until_logits).argmax(-1),
            "anchor": stack(anchors),
            "verb_logits": verb_logits,
        }

        # 3. the tower, reading the cache's OWN per-layer K/V -- or, for the
        # slotq variant, nothing at all: the queries were stepped in 2b and the
        # readout runs off their hidden states alone.
        vh = torch.stack(hiddens, 1).reshape(B, N, A, H)
        ctx = ({} if p.tower is None else
               {i: (cache.layers[i].keys, cache.layers[i].values)
                for i in p.tower.layer_map if i not in lin_hs})
        if lin_taps:
            cos, sin = p._rotary(emb, pos)
            for i in lin_taps:
                ctx[i] = p.lin_context(i, torch.cat(lin_hs[i], dim=1), cos, sin)
        mask = (am.bool() if am is not None
                else torch.ones(B, L, dtype=torch.bool, device=emb.device))
        enc = {"ctx": ctx, "ctx_mask": mask, "last": emb, "verb_hidden": vh,
               "anchor_pred": out["anchor"], "slotq_hidden": slotq_hidden}
        if f3:
            enc.update({
                "hs": prefix_hs, "visual_pos_masks": vmask,
                "image_grid_thw": lm_kwargs.get("image_grid_thw"),
                "merge": int(getattr(getattr(vl.config, "vision_config", vl.config),
                                     "spatial_merge_size", 2)),
                "verb_positions": verb_positions})
        if (p.tower is not None
                and str(getattr(p.tower.cfg, "query_pos", "zero")) == "next"):
            # SAME rule as training (`_forward_merged`): max prompt position over
            # valid tokens and all mrope axes, + 1. Leaving it out would run the
            # xs tower's queries unrotated -- no error, just a different model.
            pos3 = pos if pos.dim() == 3 else pos.unsqueeze(0)       # 1-D RoPE: [B, L]
            nxt = pos3.masked_fill(~mask[None], -1).amax(dim=(0, 2)) + 1
            enc["query_rope"] = p._rotary(emb, p.query_pos_ids(nxt))
        if p.geo is not None and not p.geo.skip:
            # Same rotary as the cache's own keys: `pos` is the prompt's mrope
            # ids, and the backbone's rotary module turns them into the cos/sin
            # the training path reads off `_forward_merged`.
            cos, sin = p._rotary(emb, pos)
            merge = int(getattr(getattr(vl.config, "vision_config", vl.config),
                                "spatial_merge_size", 2))
            gt = gm = None
            if getattr(p.geo_cfg, "text_blocks", ()):
                gt, gm = p.geo_text_tokens(prefix_last,
                                           None if am is None else am[:, :first],
                                           None if vmask is None else vmask[:, :first], vh)
            enc["geo_ctx"] = p.geo_context(geo_views01, cos, sin, vmask,
                                           lm_kwargs.get("image_grid_thw"), merge,
                                           text=gt, text_mask=gm)
        if slot_type is None:
            raise ValueError("decode() needs slot_type/slot_mask for the slot head")
        if objective in ("gauss", "l2"):
            z = p.regress_slots(enc, slot_type, slot_mask)
            # the mean BEFORE any sampling noise: what log pi is measured
            # against (imagewam.rl.logp; the rollout log stores both)
            out["slots_mean"] = z.float()
            if sample is not None and float(sample.get("slot_scale", 0.0)) > 0:
                if objective != "gauss":
                    raise ValueError("slot sampling needs the gauss head's sigma; "
                                     "objective=%r has none" % objective)
                z = z.float() + _slot_noise(p.slot_gauss, slot_type, tuple(z.shape), sample)
        else:
            z = p.sample_slots(enc, slot_type, slot_mask, n_steps=n_steps,
                               generator=generator)
        out["slots"] = z.float()
        out["slot_type"], out["slot_mask"] = slot_type, slot_mask
        out["elem_mask"] = torch.ones(B, N, A, dtype=torch.bool, device=emb.device)
        return out


def _sample_verb(logits, sample):
    """[B, V] logits -> [B] class ids drawn from softmax(logits / T), p >= minp.

    `verb_eps` > 0 mixes in a uniform draw over `verb_eps_ids` (the verbs this
    embodiment actually uses): p = (1 - eps) softmax + eps U. The trained verb
    head is saturated (p ~ 1 - 1e-4 on RoboTwin, smoke 2026-10-12), so a
    temperature alone explores nothing; the mixture is exact to score
    (imagewam.rl.logp.verb_log_probs).
    """
    g = sample["generator"]
    T = max(float(sample.get("verb_temp", 1.0)), 1e-6)
    pr = (logits.float() / T).softmax(-1)
    eps = float(sample.get("verb_eps", 0.0))
    if eps > 0:
        u = torch.zeros_like(pr)
        u[..., list(sample["verb_eps_ids"])] = 1.0 / len(sample["verb_eps_ids"])
        pr = (1.0 - eps) * pr + eps * u
    minp = float(sample.get("verb_minp", 0.0))
    if minp > 0:
        keep = (pr >= minp) | (pr >= pr.max(-1, keepdim=True).values)
        pr = pr * keep
        pr = pr / pr.sum(-1, keepdim=True)
    return torch.multinomial(pr, 1, generator=g).squeeze(-1)


def _slot_noise(slot_gauss, slot_type, shape, sample):
    """scale * sigma(slot_type) * eps, float32, `shape` = [B, N, A, S, D]."""
    g = sample["generator"]
    dev = slot_type.device
    std = slot_gauss.std_for(slot_type).float()                 # [B, N, A, S, D]
    eps = torch.randn(shape, generator=g, device=dev, dtype=torch.float32)
    if str(sample.get("slot_noise", "shared")) == "shared":
        B, N, A, S, D = shape
        shared = torch.randn((B, N, A, 1, D), generator=g, device=dev,
                             dtype=torch.float32).expand(shape)
        eps = torch.where((slot_type == SLOT_WAYPOINT)[..., None], shared, eps)
    return float(sample.get("slot_scale", 1.0)) * std * eps
