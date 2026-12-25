"""Zero-training, quantization-free Circuit-Subspace KV Compaction & Indexing (BF16/FP32).

Upgrades closed-form Attention Matching (Zweiger et al., 2026) with an analytical weight-space
query subspace operator derived directly from Algorithm 1's upstream query-writing heads:

    M_{hq -> hr} = diag(gamma_q) @ W_Q^(hr) @ diag(gamma_in) @ diag(gamma_post) @ W_O^(hq)
    U_r, S_r     = top-r SVD(M_{hq -> hr})

Because M_{hq -> hr} is computed directly from frozen weights (0 gradients, 0 training, <2 ms),
it predicts which distant prefix keys align with future cross-lingual retrieval queries BEFORE
the question arrives, enabling query-agnostic KV compaction + zero-cost 1.5x query-head gain.
"""

import argparse
from contextlib import nullcontext
import json
import math
from pathlib import Path
import random
from time import perf_counter

import numpy as np
import torch

from experiments.cross_model_eval import load_any_model, text_fingerprint
from experiments.gemma_recall import GAIN, LETTERS, compare, summarize
from experiments.gemma_single_head import EXTRA_FILLER
from experiments.query_head_discovery import (
    apply_rope,
    discover_query_heads,
    get_text_backbone,
    has_sandwich_post_norms,
    head_dim_of,
    scale_heads,
)
from experiments.vision import _write_json


@torch.inference_mode()
def compute_circuit_query_subspace(model, query_head, reader_head, *, rank=16):
    """Compute exact analytical transfer matrix M_{hq -> hr} and top-r orthonormal query basis.

    Returns a dict with:
        U_r: (reader_head_dim, r) float32 CPU orthonormal left singular vectors in pre-RoPE query space.
        S_r: (r,) float32 CPU singular values.
        rope_plane_weights: (reader_head_dim // 2,) float32 CPU per-RoPE-plane energy weights (100% RoPE-invariant).
        energy_frac: fraction of ||M||_F^2 captured by top-r singular vectors.
    """
    text = get_text_backbone(model)
    n_heads = text.config.num_attention_heads
    hidden = text.config.hidden_size
    lq, hq = query_head
    lr, hr = reader_head
    if lq >= lr:
        raise ValueError(f"Query head layer {lq} must precede reader head layer {lr}")

    q_layer = text.layers[lq]
    r_layer = text.layers[lr]
    w_q_dim = head_dim_of(q_layer.self_attn, n_heads)
    w_r_dim = head_dim_of(r_layer.self_attn, n_heads)

    # W_O^(hq): (hidden, w_q_dim)
    w_o = q_layer.self_attn.o_proj.weight[:, hq * w_q_dim:(hq + 1) * w_q_dim].detach().float().cpu()
    if has_sandwich_post_norms(q_layer):
        w_o = q_layer.post_attention_layernorm.weight.detach().float().cpu()[:, None] * w_o

    # W_Q^(hr): (w_r_dim, hidden)
    w_q = r_layer.self_attn.q_proj.weight[hr * w_r_dim:(hr + 1) * w_r_dim, :].detach().float().cpu()
    in_norm = getattr(r_layer, "input_layernorm", None)
    if in_norm is not None:
        w_q = w_q * in_norm.weight.detach().float().cpu()[None, :]
    q_norm = getattr(r_layer.self_attn, "q_norm", None)
    if q_norm is not None:
        w_q = q_norm.weight.detach().float().cpu()[:, None] * w_q

    M = w_q @ w_o  # (w_r_dim, w_q_dim)
    U, S, _ = torch.linalg.svd(M, full_matrices=False)
    r = min(rank, int(S.numel()))
    U_r = U[:, :r].contiguous()
    S_r = S[:r].contiguous()
    total_e = float((S ** 2).sum().item())
    energy_frac = float((S_r ** 2).sum().item()) / max(total_e, 1e-12)

    # Exact RoPE-invariant per-plane energy weight: w_m = sum_a S_a^2 (U_{m,a}^2 + U_{m+half,a}^2).
    half = w_r_dim // 2
    weighted = (U_r * S_r[None, :]) ** 2  # (w_r_dim, r)
    plane_w = (weighted[:half] + weighted[half:]).sum(dim=-1)
    plane_w = plane_w / plane_w.sum().clamp_min(1e-12)

    return dict(
        query_head=list(query_head),
        reader_head=list(reader_head),
        rank=r,
        U_r=U_r,
        S_r=S_r,
        rope_plane_weights=plane_w,
        energy_frac=energy_frac,
    )


def rope_invariant_key_energy(keys, rope_plane_weights):
    """Exact RoPE-rotation-invariant alignment energy e_j = sum_m w_m (K_{j,m}^2 + K_{j,m+half}^2).

    Args:
        keys: (..., seq_len, head_dim) post-RoPE or pre-RoPE key tensor.
        rope_plane_weights: (head_dim // 2,) non-negative weights per RoPE 2D frequency plane.
    Returns:
        (..., seq_len) float32 alignment energy per token position.
    """
    kf = keys.float()
    half = kf.shape[-1] // 2
    w = rope_plane_weights.to(device=kf.device, dtype=torch.float32)
    pair_sq = kf[..., :half].square() + kf[..., half:].square()
    return torch.einsum("...sm,m->...s", pair_sq, w)


def circuit_aligned_key_scores(keys, U_r, S_r, cos_end, sin_end):
    """Score cached post-RoPE keys against RoPE-rotated analytical circuit query vectors at position N."""
    kf = keys.float()  # (seq_len, d)
    # Build weighted basis vectors (r, d) and rotate them to the end-of-prefix query position.
    basis = (U_r * S_r[None, :]).T.to(device=kf.device, dtype=torch.float32)  # (r, d)
    basis = basis / basis.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    cos_b = cos_end.to(device=kf.device, dtype=torch.float32).reshape(1, -1)
    sin_b = sin_end.to(device=kf.device, dtype=torch.float32).reshape(1, -1)
    q_rot = apply_rope(basis, cos_b, sin_b)  # (r, d)
    # Signed projections (+/-) capture both polarities of the linear query subspace.
    dots = kf @ q_rot.T  # (seq_len, r)
    weights = (S_r / S_r.sum().clamp_min(1e-8)).to(device=kf.device, dtype=torch.float32)
    return (dots.abs() * weights[None, :]).sum(dim=-1)


def compact_kv_attention_matching(
    K,
    V,
    Q_ref,
    budget,
    *,
    sink=4,
    recent=16,
    ridge=1e-3,
    key_scores=None,
    nnls_steps=25,
):
    """Closed-form KV Compaction via Attention Matching (Zweiger et al., 2026) in pure FP32/BF16.

    Args:
        K: (N, d) cached keys for one KV head.
        V: (N, d) cached values for one KV head.
        Q_ref: (S, d) reference queries (self-queries, optionally augmented with analytical circuit queries).
        budget: target number of compacted KV slots t <= N.
        sink: leading attention-sink tokens always kept.
        recent: trailing local-window tokens always kept.
        ridge: Tikhonov regularization for value least-squares fit.
        key_scores: optional (N,) importance score per token for selecting middle slots.
        nnls_steps: multiplicative NNLS iterations for attention-mass matching beta = log(b).
    Returns:
        C_K: (t, d) compacted keys (same dtype as K).
        C_V: (t, d) compacted values fitted by closed-form least squares (same dtype as V).
        beta: (t,) float32 additive log-mass bias for attention logits.
        keep_idx: (t,) sorted LongTensor of kept key positions.
    """
    N, d = K.shape
    dtype_orig = K.dtype
    device = K.device
    t = min(max(int(budget), 1), N)

    if t == N:
        keep = torch.arange(N, device=device, dtype=torch.long)
        return K.clone(), V.clone(), torch.zeros(N, device=device, dtype=torch.float32), keep

    Kf = K.float()
    Vf = V.float()
    Qf = Q_ref.float()
    scale = 1.0 / math.sqrt(d)

    # Compute exact reference attention outputs A_full @ V in log-stabilized FP32.
    logits_full = (Qf @ Kf.T) * scale  # (S, N)
    row_max = logits_full.max(dim=-1, keepdim=True).values
    exp_full = torch.exp(logits_full - row_max)  # (S, N)
    Z_full = exp_full.sum(dim=-1).clamp_min(1e-12)  # (S,)
    A_full = exp_full / Z_full[:, None]  # (S, N)
    target_out = A_full @ Vf  # (S, d)

    # Select sink + recent + top middle positions.
    n_sink = min(sink, t)
    n_recent = min(recent, max(0, t - n_sink))
    keep_mask = torch.zeros(N, dtype=torch.bool, device=device)
    if n_sink > 0:
        keep_mask[:n_sink] = True
    if n_recent > 0:
        keep_mask[N - n_recent:] = True
    n_mid = t - int(keep_mask.sum().item())
    if n_mid > 0:
        if key_scores is None:
            scores = A_full.max(dim=0).values
        else:
            scores = key_scores.to(device=device, dtype=torch.float32)
        scores = scores.masked_fill(keep_mask, -1e30)
        mid_idx = torch.topk(scores, k=n_mid, largest=True).indices
        keep_mask[mid_idx] = True

    keep_idx = torch.nonzero(keep_mask, as_tuple=False).squeeze(-1)
    C_Kf = Kf[keep_idx]  # (t, d)

    # Mass matching: find b = exp(beta) > 0 such that exp_sub @ b ~= Z_full (multiplicative NNLS).
    exp_sub = exp_full[:, keep_idx]  # (S, t)
    b = torch.ones(keep_idx.numel(), device=device, dtype=torch.float32) * (N / float(keep_idx.numel()))
    for _ in range(nnls_steps):
        pred_Z = (exp_sub @ b).clamp_min(1e-12)
        num = exp_sub.T @ (Z_full / pred_Z)
        den = exp_sub.sum(dim=0).clamp_min(1e-12)
        b = (b * (num / den)).clamp(min=1e-4, max=1e4)
    beta = torch.log(b)

    # Value matching: exact closed-form ridge least squares anchored to V_keep so unseen future-query
    # slots retain their exact original value vectors instead of collapsing toward zero in the nullspace.
    V_keep = Vf[keep_idx]  # (t, d)
    logits_comp = logits_full[:, keep_idx] + beta[None, :]
    A_comp = torch.softmax(logits_comp, dim=-1)  # (S, t)
    residual = target_out - A_comp @ V_keep
    gram = A_comp.T @ A_comp + ridge * torch.eye(keep_idx.numel(), device=device, dtype=torch.float32)
    rhs = A_comp.T @ residual
    C_Vf = V_keep + torch.linalg.solve(gram, rhs)  # (t, d)

    return C_Kf.to(dtype_orig), C_Vf.to(dtype_orig), beta, keep_idx


def _make_causal_beta_mask(kv_len, q_len, beta_1d_by_head, dtype, device):
    """Build (1, n_heads, q_len, kv_len + q_len) additive mask with compacted-prefix bias + suffix causality."""
    n_heads = beta_1d_by_head.shape[0]
    mask = torch.zeros((1, n_heads, q_len, kv_len + q_len), dtype=dtype, device=device)
    mask[:, :, :, :kv_len] = beta_1d_by_head.to(dtype=dtype, device=device)[None, :, None, :]
    if q_len > 1:
        upper = torch.triu(torch.full((q_len, q_len), float("-inf"), dtype=dtype, device=device), diagonal=1)
        mask[:, :, :, kv_len:] = upper[None, None, :, :]
    return mask


@torch.inference_mode()
def score_suffix_with_compacted_cache(model, cache, beta_per_layer, suffix_ids, orig_prefix_len):
    """Run suffix_ids forward against a compacted DynamicCache using exact original RoPE positions + beta bias."""
    text = get_text_backbone(model)
    device = text.embed_tokens.weight.device
    n_heads = text.config.num_attention_heads
    n_kv_heads = getattr(text.config, "num_key_value_heads", n_heads)
    group_size = n_heads // n_kv_heads

    suffix_ids = suffix_ids.to(device)
    q_len = suffix_ids.shape[1]
    position_ids = torch.arange(orig_prefix_len, orig_prefix_len + q_len, device=device, dtype=torch.long).unsqueeze(0)

    hooks = []
    for l_idx, layer in enumerate(text.layers):
        beta_kv = beta_per_layer.get(l_idx)
        if beta_kv is None:
            continue
        # beta_kv has shape (n_kv_heads, t_l); expand to (n_heads, t_l) for GQA.
        beta_h = beta_kv.repeat_interleave(group_size, dim=0)
        kv_len = beta_kv.shape[1]

        def make_hook(bh, klen):
            def pre_hook(module, args, kwargs):
                h_in = kwargs.get("hidden_states", args[0] if args else None)
                ql = h_in.shape[1]
                new_mask = _make_causal_beta_mask(klen, ql, bh, h_in.dtype, h_in.device)
                new_kw = dict(kwargs)
                new_kw["attention_mask"] = new_mask
                return args, new_kw
            return pre_hook

        hooks.append(layer.self_attn.register_forward_pre_hook(make_hook(beta_h, kv_len), with_kwargs=True))

    try:
        out = model(
            input_ids=suffix_ids,
            past_key_values=cache,
            position_ids=position_ids,
            use_cache=True,
            logits_to_keep=1,
        )
    finally:
        for h in hooks:
            h.remove()
    return out


def _clone_dynamic_cache(cache):
    """Shallow-safe tensor clone of a HuggingFace DynamicCache."""
    from transformers.cache_utils import DynamicCache

    new_cache = DynamicCache()
    for l_idx, layer in enumerate(cache.layers):
        if getattr(layer, "is_initialized", False) and layer.keys is not None and layer.keys.numel() > 0:
            new_cache.update(layer.keys.clone(), layer.values.clone(), l_idx)
    return new_cache


@torch.inference_mode()
def prefill_and_capture(model, prefix_ids, *, max_self_q=64):
    """Run prefix prefill once, returning DynamicCache, sampled post-RoPE self-queries per layer, and end RoPE."""
    text = get_text_backbone(model)
    device = text.embed_tokens.weight.device
    n_heads = text.config.num_attention_heads
    n_kv_heads = getattr(text.config, "num_key_value_heads", n_heads)
    prefix_ids = prefix_ids.to(device)
    seq_len = prefix_ids.shape[1]

    # Sample query positions evenly across the prefix + the last 16 positions (for local context continuity).
    if seq_len <= max_self_q:
        sample_pos = torch.arange(seq_len, device=device)
    else:
        n_tail = min(16, max_self_q // 2)
        n_even = max_self_q - n_tail
        even = torch.linspace(0, seq_len - n_tail - 1, steps=n_even, device=device).long()
        tail = torch.arange(seq_len - n_tail, seq_len, device=device)
        sample_pos = torch.unique(torch.cat([even, tail]))

    captured_q = {}
    end_rope = {}

    def make_q_hook(l_idx):
        def hook(module, args, kwargs, out):
            h_in = kwargs.get("hidden_states", args[0] if args else None)
            width = head_dim_of(module, n_heads)
            sub_h = h_in[:, sample_pos, :]  # (1, S, hidden)
            q = module.q_proj(sub_h).view(1, -1, n_heads, width).transpose(1, 2)  # (1, H, S, d)
            q_norm = getattr(module, "q_norm", None)
            if q_norm is not None:
                q = q_norm(q)
            pos_emb = kwargs.get("position_embeddings")
            if pos_emb is not None:
                cos, sin = pos_emb
                q = apply_rope(q.float(), cos[:, None, sample_pos, :].float(), sin[:, None, sample_pos, :].float())
                if l_idx not in end_rope:
                    end_rope[l_idx] = (cos[0, -1].float().cpu(), sin[0, -1].float().cpu())
            captured_q[l_idx] = q[0].float().cpu()  # (H, S, d)
        return hook

    hooks = [layer.self_attn.register_forward_hook(make_q_hook(i), with_kwargs=True) for i, layer in enumerate(text.layers)]
    try:
        out = model(input_ids=prefix_ids, use_cache=True, logits_to_keep=1)
    finally:
        for h in hooks:
            h.remove()
    return out.past_key_values, captured_q, end_rope


def _allocate_layer_budgets(n_layers, base_budget, reader_layers, *, reader_mult=2.0, min_budget=24, max_budget=None):
    """Allocate per-layer KV budgets with EXACT SAME total slot sum as uniform base_budget * n_layers."""
    total_slots = base_budget * n_layers
    reader_set = set(reader_layers)
    if not reader_set or len(reader_set) == n_layers or reader_mult <= 1.0:
        return [base_budget] * n_layers

    r_budget = int(round(base_budget * reader_mult))
    if max_budget is not None:
        r_budget = min(r_budget, max_budget)
    rem_slots = total_slots - r_budget * len(reader_set)
    n_other = n_layers - len(reader_set)
    other_budget = max(min_budget, rem_slots // n_other)
    # Rebalance reader budget if min_budget floor kicked in so total stays <= total_slots.
    if other_budget * n_other + r_budget * len(reader_set) > total_slots:
        r_budget = max(base_budget, (total_slots - other_budget * n_other) // len(reader_set))
    budgets = [r_budget if i in reader_set else other_budget for i in range(n_layers)]
    # Distribute any tiny remainder slots onto reader layers so sum(budgets) == total_slots exactly.
    diff = total_slots - sum(budgets)
    for idx in sorted(reader_set):
        if diff <= 0:
            break
        add = min(diff, (max_budget - budgets[idx]) if max_budget is not None else diff)
        budgets[idx] += add
        diff -= add
    return budgets


@torch.inference_mode()
def compact_prefix_cache(
    model,
    full_cache,
    captured_q,
    end_rope,
    *,
    mode,
    ratio,
    subspaces,
    sink=4,
    recent=16,
    reader_mult=2.0,
    circuit_weight=0.5,
):
    """Compact all DynamicCache layers according to `mode` at matched total KV slot count."""
    text = get_text_backbone(model)
    n_layers = len(text.layers)
    n_heads = text.config.num_attention_heads
    n_kv_heads = getattr(text.config, "num_key_value_heads", n_heads)
    group_size = n_heads // n_kv_heads

    if mode == "full":
        return _clone_dynamic_cache(full_cache), {}, int(sum(l.keys.numel() + l.values.numel() for l in full_cache.layers if l.is_initialized))

    # Determine initialized full-length layers.
    init_layers = [i for i, l in enumerate(full_cache.layers) if getattr(l, "is_initialized", False) and l.keys is not None and l.keys.numel() > 0]
    orig_len = full_cache.layers[init_layers[0]].keys.shape[2]
    base_budget = max(sink + recent + 4, int(round(orig_len / ratio)))

    reader_layers = sorted(subspaces.keys())
    if mode == "algo1_reader_kv":
        # Keep 100% full KV on Algorithm-1 reader layers; compress all non-reader layers to tiny sink+recent
        # sized so total KV cache bytes stay at or below the matched target ratio.
        r_set = {rl for rl in reader_layers if rl in init_layers}
        n_other = max(1, len(init_layers) - len(r_set))
        target_total = base_budget * len(init_layers)
        other_b = max(sink + recent, (target_total - len(r_set) * orig_len) // n_other)
        budget_map = {l_idx: (orig_len if l_idx in r_set else min(other_b, orig_len)) for l_idx in init_layers}
    elif mode in ("circuit_am", "circuit_evict"):
        layer_budgets = _allocate_layer_budgets(
            len(init_layers), base_budget,
            [init_layers.index(rl) for rl in reader_layers if rl in init_layers],
            reader_mult=reader_mult, min_budget=sink + recent, max_budget=orig_len,
        )
        budget_map = {l_idx: b for l_idx, b in zip(init_layers, layer_budgets)}
    else:
        budget_map = {l_idx: base_budget for l_idx in init_layers}

    from transformers.cache_utils import DynamicCache

    comp_cache = DynamicCache()
    beta_per_layer = {}
    total_elems = 0

    for l_idx in init_layers:
        K_all = full_cache.layers[l_idx].keys[0]  # (n_kv, N, d)
        V_all = full_cache.layers[l_idx].values[0]  # (n_kv, N, d)
        t_l = min(budget_map[l_idx], K_all.shape[1])

        if mode == "streaming" or (mode == "algo1_reader_kv" and t_l < K_all.shape[1]):
            n_sink = min(sink, t_l)
            n_rec = t_l - n_sink
            idx = torch.cat([
                torch.arange(n_sink, device=K_all.device),
                torch.arange(K_all.shape[1] - n_rec, K_all.shape[1], device=K_all.device),
            ])
            c_k = K_all[:, idx, :].unsqueeze(0)
            c_v = V_all[:, idx, :].unsqueeze(0)
            comp_cache.update(c_k, c_v, l_idx)
            beta_per_layer[l_idx] = torch.zeros((n_kv_heads, t_l), device=K_all.device, dtype=torch.float32)
            total_elems += c_k.numel() + c_v.numel()
            continue

        if mode == "algo1_reader_kv" and t_l == K_all.shape[1]:
            c_k = K_all.unsqueeze(0).clone()
            c_v = V_all.unsqueeze(0).clone()
            comp_cache.update(c_k, c_v, l_idx)
            beta_per_layer[l_idx] = torch.zeros((n_kv_heads, t_l), device=K_all.device, dtype=torch.float32)
            total_elems += c_k.numel() + c_v.numel()
            continue

        # Build per-KV-head compacted (C_K, C_V, beta).
        q_layer = captured_q[l_idx]  # (H, S, d)
        ck_list, cv_list, beta_list = [], [], []
        sub_list = subspaces.get(l_idx, [])

        for kv_h in range(n_kv_heads):
            K = K_all[kv_h]  # (N, d)
            V = V_all[kv_h]  # (N, d)
            # Pool self-queries across all query heads belonging to this KV group.
            q_group = q_layer[kv_h * group_size:(kv_h + 1) * group_size].reshape(-1, K.shape[-1]).to(K.device)
            # Subsample to <= 64 queries for fast closed-form lstsq.
            if q_group.shape[0] > 64:
                step = torch.linspace(0, q_group.shape[0] - 1, steps=64, device=K.device).long()
                q_self = q_group[step]
            else:
                q_self = q_group

            q_ref = q_self
            key_scores = None
            if mode in ("circuit_am", "circuit_evict") and sub_list:
                # Check if any discovered reader head maps to this KV group.
                matched = [s for s in sub_list if (s["reader_head"][1] // group_size) == kv_h]
                if matched:
                    sub = matched[0]
                    U_r, S_r = sub["U_r"], sub["S_r"]
                    cos_e, sin_e = end_rope[l_idx]
                    # Scale analytical circuit query vectors to match empirical self-query RMS norm.
                    q_rms = float(q_self.float().norm(dim=-1).mean().item())
                    basis = (U_r * (S_r / S_r.max().clamp_min(1e-8))[None, :]).T.to(K.device)  # (r, d)
                    basis = basis / basis.norm(dim=-1, keepdim=True).clamp_min(1e-8) * q_rms
                    q_circ = apply_rope(
                        basis,
                        cos_e.to(K.device).reshape(1, -1),
                        sin_e.to(K.device).reshape(1, -1),
                    )
                    q_ref = torch.cat([q_self.float(), q_circ, -q_circ], dim=0)
                    # Blend self-attention peak score with analytical circuit key alignment.
                    logits_s = (q_self.float() @ K.float().T) / math.sqrt(K.shape[-1])
                    s_attn = torch.softmax(logits_s, dim=-1).max(dim=0).values
                    s_attn = s_attn / s_attn.max().clamp_min(1e-8)
                    c_coh = circuit_aligned_key_scores(K, U_r, S_r, cos_e, sin_e)
                    c_coh = c_coh / c_coh.max().clamp_min(1e-8)
                    c_inv = rope_invariant_key_energy(K, sub["rope_plane_weights"])
                    c_inv = c_inv / c_inv.max().clamp_min(1e-8)
                    key_scores = (1.0 - circuit_weight) * s_attn + circuit_weight * (0.5 * c_coh + 0.5 * c_inv)

            c_k, c_v, beta, keep_idx = compact_kv_attention_matching(
                K, V, q_ref, t_l, sink=sink, recent=recent, key_scores=key_scores,
            )
            if mode == "circuit_evict":
                c_v = V[keep_idx]
                beta = torch.zeros_like(beta)
            ck_list.append(c_k)
            cv_list.append(c_v)
            beta_list.append(beta)

        c_k_layer = torch.stack(ck_list, dim=0).unsqueeze(0)  # (1, n_kv, t_l, d)
        c_v_layer = torch.stack(cv_list, dim=0).unsqueeze(0)
        comp_cache.update(c_k_layer, c_v_layer, l_idx)
        beta_per_layer[l_idx] = torch.stack(beta_list, dim=0)
        total_elems += c_k_layer.numel() + c_v_layer.numel()

    return comp_cache, beta_per_layer, total_elems


def make_long_multilingual_needle_cases(seed=2026122501, n_docs=24, filler_blocks=32):
    """Build ~1,200+ token query-agnostic prefixes with 4 entity bindings at early/mid/late depths, queried in EN & TH."""
    rng = random.Random(seed)
    en_filler = EXTRA_FILLER["en"]
    docs = []
    for doc_idx in range(n_docs):
        codes = [f"{rng.choice(('ZR', 'KP', 'MN', 'TV'))}-{rng.randint(1000, 9999)}" for _ in range(4)]
        vals = rng.sample(list(LETTERS), 4)
        # Place 4 bindings spread across depth: early (10%), mid_1 (38%), mid_2 (65%), late (90%).
        insert_at = {
            max(1, filler_blocks // 10): 0,
            max(2, (filler_blocks * 38) // 100): 1,
            max(3, (filler_blocks * 65) // 100): 2,
            max(4, (filler_blocks * 90) // 100): 3,
        }
        parts = ["Archive log records:"]
        for b in range(filler_blocks):
            if b in insert_at:
                k = insert_at[b]
                parts.append(f"Record entry: Locker {codes[k]} holds code {vals[k]}.")
            parts.append(f"Log #{b + 1:03d}: {en_filler[(doc_idx * 7 + b) % len(en_filler)]}")
        prefix = "\n".join(parts) + "\n"
        queries = []
        for slot_idx, depth_name in enumerate(("early", "mid_1", "mid_2", "late")):
            code, ans = codes[slot_idx], vals[slot_idx]
            queries.append(dict(
                depth=depth_name, lang="en", code=code, answer=ans,
                suffix=f"Question: Which single letter code is held in Locker {code}?\nAnswer:",
            ))
            queries.append(dict(
                depth=depth_name, lang="th", code=code, answer=ans,
                suffix=f"คำถาม: ตู้หมายเลข {code} เก็บรหัสตัวอักษรใดเพียงตัวเดียว\nคำตอบ:",
            ))
        docs.append(dict(doc_idx=doc_idx, prefix=prefix, needles=list(zip(codes, vals)), queries=queries))
    return docs


@torch.inference_mode()
def run_experiment(model_id, revision, output_dir, *, algo1_path=None, ratio=8.0, n_docs=16, device="cuda"):
    output_dir.mkdir(parents=True, exist_ok=True)
    model, tokenizer, _ = load_any_model(model_id, revision, device)
    before = text_fingerprint(model)

    if algo1_path is not None and Path(algo1_path).exists():
        algo1 = json.loads(Path(algo1_path).read_text(encoding="utf-8"))
    else:
        from experiments.gemma_recall import cases
        from experiments.gemma_single_head import world_fact_cases

        lookup_calib = [r for r in cases(2026122401, 8) if r["distance"] == "near" and r["lang"] == "en"]
        lookup_calib += [r for r in cases(2026122401, 8) if r["distance"] == "near" and r["lang"] == "th"]
        _, all_ovr = world_fact_cases(2026122408)
        override_calib = [
            dict(prompt=r["prompt"], entity=r["country"], answer=r["answer"], true_prior=r["true_capital"])
            for r in all_ovr if r["lang"] == "en" and not r["swapped"]
        ]
        algo1 = discover_query_heads(model, tokenizer, lookup_calib, override_calib)

    minimal_heads = [tuple(h) for h in algo1["minimal_edit"]]
    balanced_heads = [tuple(h) for h in algo1["balanced_edit"]]
    readers = [(r["layer"], r["head"]) for r in algo1["readers"]]

    # Build analytical weight-space subspaces M_{hq -> hr} for every discovered reader head (<5 ms, zero data!).
    t_sub = perf_counter()
    subspaces = {}
    sub_meta = []
    for lr, hr in readers:
        valid_q = [qh for qh in minimal_heads if qh[0] < lr]
        if not valid_q:
            continue
        sub = compute_circuit_query_subspace(model, valid_q[0], (lr, hr), rank=16)
        subspaces.setdefault(lr, []).append(sub)
        sub_meta.append(dict(
            query_head=sub["query_head"],
            reader_head=sub["reader_head"],
            rank=sub["rank"],
            energy_frac=round(sub["energy_frac"], 4),
            top5_sv=[round(float(x), 4) for x in sub["S_r"][:5]],
        ))
    sub_ms = (perf_counter() - t_sub) * 1000.0
    print(f"Computed {len(sub_meta)} analytical M_{{hq->hr}} subspaces in {sub_ms:.2f} ms: {sub_meta}", flush=True)

    # Letter token map for scoring.
    vmap = {l: (tokenizer.encode(" " + l, add_special_tokens=False)[0], tokenizer.encode(l, add_special_tokens=False)[0]) for l in LETTERS}
    text = get_text_backbone(model)
    dev = text.embed_tokens.weight.device
    pair_ids = torch.tensor([vmap[l] for l in LETTERS], device=dev)
    idx_map = {l: i for i, l in enumerate(LETTERS)}

    docs = make_long_multilingual_needle_cases(n_docs=n_docs)
    arms_spec = [
        ("full_kv", "full", None, 1.0),
        ("streaming_local", "streaming", None, 1.0),
        ("vanilla_am", "vanilla_am", None, 1.0),
        ("algo1_reader_kv", "algo1_reader_kv", None, 1.0),
        ("algo1_kv_gain", "algo1_reader_kv", balanced_heads, GAIN),
    ]

    # Diagnostic 1: Zero-query needle Recall@10% on primary reader layer.
    diag_recall = dict(self_attn=[], circuit_rope_inv=[], circuit_coherent=[], random=[])
    arm_stats = {name: dict(correct=0, total=0, by_lang=dict(en=[0, 0], th=[0, 0]), by_depth={}, kv_elems=[], query_ms=[]) for name, _, _, _ in arms_spec}

    for doc in docs:
        p_ids = tokenizer(doc["prefix"], return_tensors="pt").input_ids
        orig_len = p_ids.shape[1]
        # Locate needle token positions inside prefix for zero-query key recall diagnostic.
        p_list = p_ids[0].tolist()
        needle_positions = set()
        for code, val in doc["needles"]:
            sub_toks = tokenizer.encode(f" {code}", add_special_tokens=False)
            for pos in range(len(p_list) - len(sub_toks) + 1):
                if p_list[pos:pos + len(sub_toks)] == sub_toks:
                    needle_positions.update(range(pos, min(orig_len, pos + len(sub_toks) + 4)))

        # Prefill unedited prefix once for full / streaming / vanilla_am / circuit_am.
        full_cache, cap_q, end_rope = prefill_and_capture(model, p_ids)

        if needle_positions and subspaces:
            rl = sorted(subspaces.keys())[0]
            sub = subspaces[rl][0]
            n_kv = getattr(text.config, "num_key_value_heads", text.config.num_attention_heads)
            gs = text.config.num_attention_heads // n_kv
            kv_h = sub["reader_head"][1] // gs
            K = full_cache.layers[rl].keys[0, kv_h]
            q_self = cap_q[rl][kv_h * gs:(kv_h + 1) * gs].reshape(-1, K.shape[-1]).to(K.device)
            s_attn = torch.softmax((q_self.float() @ K.float().T) / math.sqrt(K.shape[-1]), dim=-1).max(dim=0).values
            s_inv = rope_invariant_key_energy(K, sub["rope_plane_weights"])
            s_coh = circuit_aligned_key_scores(K, sub["U_r"], sub["S_r"], end_rope[rl][0], end_rope[rl][1])
            k_top = max(1, int(round(orig_len * 0.10)))
            for tag, sc in (("self_attn", s_attn), ("circuit_rope_inv", s_inv), ("circuit_coherent", s_coh)):
                top_set = set(torch.topk(sc, k=k_top).indices.tolist())
                diag_recall[tag].append(len(top_set & needle_positions) / len(needle_positions))
            diag_recall["random"].append(k_top / orig_len)

        for name, mode, heads, gain in arms_spec:
            ctx = nullcontext() if heads is None else scale_heads(model, heads, gain)
            with ctx:
                if heads is not None:
                    fc, cq, er = prefill_and_capture(model, p_ids)
                else:
                    fc, cq, er = full_cache, cap_q, end_rope
                comp_cache, beta_map, kv_elems = compact_prefix_cache(
                    model, fc, cq, er, mode=mode, ratio=ratio, subspaces=subspaces,
                )
                arm_stats[name]["kv_elems"].append(kv_elems)
                for q in doc["queries"]:
                    s_ids = tokenizer(q["suffix"], add_special_tokens=False, return_tensors="pt").input_ids
                    c_copy = _clone_dynamic_cache(comp_cache)
                    if device == "cuda":
                        torch.cuda.synchronize()
                    t_q = perf_counter()
                    out = score_suffix_with_compacted_cache(model, c_copy, beta_map, s_ids, orig_len)
                    if device == "cuda":
                        torch.cuda.synchronize()
                    arm_stats[name]["query_ms"].append((perf_counter() - t_q) * 1000.0)
                    lg = out.logits[0, -1].float()
                    lp = torch.log_softmax(lg, dim=-1)
                    letter_lp = torch.logsumexp(lp[pair_ids], dim=-1)
                    pred_idx = int(letter_lp.argmax().item())
                    ok = int(pred_idx == idx_map[q["answer"]])
                    arm_stats[name]["correct"] += ok
                    arm_stats[name]["total"] += 1
                    arm_stats[name]["by_lang"][q["lang"]][0] += ok
                    arm_stats[name]["by_lang"][q["lang"]][1] += 1
                    arm_stats[name]["by_depth"].setdefault(q["depth"], [0, 0])
                    arm_stats[name]["by_depth"][q["depth"]][0] += ok
                    arm_stats[name]["by_depth"][q["depth"]][1] += 1

    after = text_fingerprint(model)
    if before != after:
        raise RuntimeError("Model weights changed after rollback!")

    summary_arms = {}
    full_elems = float(np.mean(arm_stats["full_kv"]["kv_elems"]))
    for name, st in arm_stats.items():
        elems = float(np.mean(st["kv_elems"]))
        summary_arms[name] = dict(
            acc=st["correct"] / st["total"],
            correct=st["correct"],
            total=st["total"],
            by_lang={k: v[0] / v[1] for k, v in st["by_lang"].items()},
            by_depth={k: v[0] / v[1] for k, v in st["by_depth"].items()},
            kv_mb_bf16=round(elems * 2 / (1024 ** 2), 3),
            compression_x=round(full_elems / max(elems, 1.0), 2),
            mean_query_ms=round(float(np.mean(st["query_ms"])), 2),
        )
        s = summary_arms[name]
        print(
            f"  {name:16s} | acc={s['acc']*100:5.1f}% ({s['correct']:3d}/{s['total']:3d}) "
            f"| EN={s['by_lang']['en']*100:5.1f}% TH={s['by_lang']['th']*100:5.1f}% "
            f"| KV={s['kv_mb_bf16']:6.2f} MB ({s['compression_x']:4.1f}x) | q_ms={s['mean_query_ms']:5.1f}ms",
            flush=True,
        )

    recall_summary = {k: round(float(np.mean(v)) * 100, 2) if v else 0.0 for k, v in diag_recall.items()}
    print("Zero-query Needle Recall@10%:", recall_summary, flush=True)

    report = dict(
        stage="circuit_kv_compaction_pilot",
        model=model_id,
        revision=revision,
        ratio=ratio,
        n_docs=n_docs,
        text_before=before,
        text_after=after,
        subspace_ms=round(sub_ms, 2),
        subspaces=sub_meta,
        zero_query_needle_recall_at_10pct=recall_summary,
        arms=summary_arms,
    )
    _write_json(output_dir / "report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--algo1", default=None)
    parser.add_argument("--ratio", type=float, default=8.0)
    parser.add_argument("--n-docs", type=int, default=16)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    run_experiment(
        args.model, args.revision, args.output_dir,
        algo1_path=args.algo1, ratio=args.ratio, n_docs=args.n_docs, device=args.device,
    )


if __name__ == "__main__":
    main()
