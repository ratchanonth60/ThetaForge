"""Algorithm 1: Architecture-agnostic, zero-gradient discovery of entity-copier and prior-safe query heads."""

import argparse
from contextlib import contextmanager, nullcontext
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch


def get_text_backbone(model):
    """Return the transformer text module for both multimodal (Gemma 4) and standard HF CausalLM models."""
    inner = getattr(model, "model", model)
    return getattr(inner, "language_model", inner)


def layer_scalar(layer):
    scalar = getattr(layer, "layer_scalar", None)
    return float(scalar.item()) if scalar is not None else 1.0


def has_sandwich_post_norms(layer):
    """True for Gemma 2/3/4 where post_attention_layernorm normalizes attn output (not pre-MLP residual)."""
    return hasattr(layer, "post_feedforward_layernorm")


def inv_rms(x, norm):
    eps = getattr(norm, "variance_epsilon", getattr(norm, "eps", 1e-6))
    return (x.float().square().mean(-1, keepdim=True) + eps).rsqrt()


def apply_rope(x, cos, sin):
    """Apply standard half-split RoPE rotation to (..., head_dim)."""
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    return x * cos + torch.cat((-x2, x1), dim=-1) * sin


def invert_rope(x, cos, sin):
    """Apply inverse half-split RoPE rotation to (..., head_dim)."""
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    return x * cos + torch.cat((x2, -x1), dim=-1) * sin


def head_dim_of(attn, n_heads):
    return getattr(attn, "head_dim", attn.o_proj.weight.shape[1] // n_heads)


@contextmanager
def scale_heads(model, heads, gain=1.5):
    """Reversibly scale concatenated head output columns in o_proj.weight with bit-exact rollback.

    Re-indexes o_proj.weight on exit so rollback remains exact even if a streaming hook moves layers
    between CPU and CUDA (which reallocates parameter tensors and invalidates prior slice views).
    """
    text = get_text_backbone(model)
    n_heads = text.config.num_attention_heads
    if not heads or len(set(heads)) != len(heads) or not math.isfinite(gain) or gain < 0:
        raise ValueError("Expected distinct heads and a finite, nonnegative gain")
    originals = []
    touched = 0
    for layer_idx, head_idx in heads:
        if not (0 <= layer_idx < len(text.layers) and 0 <= head_idx < n_heads):
            raise ValueError(f"Head {(layer_idx, head_idx)} outside model bounds")
        attn = text.layers[layer_idx].self_attn
        width = head_dim_of(attn, n_heads)
        block = attn.o_proj.weight[:, head_idx * width:(head_idx + 1) * width]
        originals.append(block.detach().cpu().clone())
        touched += block.numel()
    try:
        for layer_idx, head_idx in heads:
            attn = text.layers[layer_idx].self_attn
            width = head_dim_of(attn, n_heads)
            block = attn.o_proj.weight[:, head_idx * width:(head_idx + 1) * width]
            block.mul_(gain)
        yield dict(heads=[list(h) for h in heads], gain=gain, touched=touched)
    finally:
        for (layer_idx, head_idx), old in zip(heads, originals):
            attn = text.layers[layer_idx].self_attn
            width = head_dim_of(attn, n_heads)
            block = attn.o_proj.weight[:, head_idx * width:(head_idx + 1) * width]
            block.copy_(old.to(block.device))
            if not torch.equal(block.detach().cpu().view(torch.uint8), old.view(torch.uint8)):
                raise RuntimeError("Failed bit-exact rollback of scaled heads")


def _try_single_token_id(tokenizer, word):
    s = tokenizer.encode(" " + word, add_special_tokens=False)
    if len(s) == 1:
        return s[0]
    b = tokenizer.encode(word, add_special_tokens=False)
    if len(b) == 1:
        return b[0]
    return None


def _single_token_id(tokenizer, word):
    tid = _try_single_token_id(tokenizer, word)
    if tid is not None:
        return tid
    raise ValueError(f"Target word {word!r} is not a single token")


def _find_subseq(seq, sub):
    n = len(sub)
    return [i for i in range(len(seq) - n + 1) if seq[i:i + n] == sub]


@torch.inference_mode()
def find_reader_heads(model, tokenizer, calib_rows, *, top_readers=3):
    """Stage 1: Identify top answer-reading attention heads (at most one per layer, preferring global layers)."""
    text = get_text_backbone(model)
    device = text.embed_tokens.weight.device
    n_layers = len(text.layers)
    n_heads = text.config.num_attention_heads
    layer_types = getattr(text.config, "layer_types", None)
    totals = torch.zeros(n_layers, n_heads, dtype=torch.float64)
    count = 0

    for row in calib_rows:
        ids = tokenizer(row["prompt"], return_tensors="pt").input_ids.to(device)
        ans_id = _single_token_id(tokenizer, row["answer"])
        mask = (ids[0] == ans_id)
        if int(mask.sum().item()) != 1:
            ans_bare = tokenizer.encode(row["answer"], add_special_tokens=False)
            if len(ans_bare) == 1:
                mask = (ids[0] == ans_bare[0])
        if int(mask.sum().item()) != 1:
            continue
        ans_pos = int(mask.int().argmax().item())
        captured = {}

        def make_hook(l_idx):
            def hook(module, args, output):
                if isinstance(output, tuple) and len(output) > 1 and output[1] is not None:
                    captured[l_idx] = output[1][0, :, -1, ans_pos].float().cpu()
            return hook

        hooks = [layer.self_attn.register_forward_hook(make_hook(i)) for i, layer in enumerate(text.layers)]
        try:
            model(input_ids=ids, use_cache=False, logits_to_keep=1, output_attentions=True)
        finally:
            for h in hooks:
                h.remove()
        if len(captured) != n_layers:
            raise RuntimeError("Attention weights were not returned; load model with attn_implementation='eager'")
        for i in range(n_layers):
            totals[i] += captured[i].double()
        count += 1

    if count == 0:
        raise ValueError("No valid calibration prompts found for Stage 1")
    means = totals / count

    # Pick highest-scoring head per layer; when hybrid layer_types exist, restrict readers to full_attention layers.
    candidates = []
    for l_idx in range(n_layers):
        if layer_types is not None and layer_types[l_idx] != "full_attention":
            continue
        h_idx = int(means[l_idx].argmax().item())
        candidates.append((float(means[l_idx, h_idx].item()), l_idx, h_idx))
    candidates.sort(reverse=True)
    selected = [dict(layer=l, head=h, mean_attn=round(score, 4)) for score, l, h in candidates[:top_readers]]
    selected.sort(key=lambda x: x["layer"])
    return selected


def _extract_reader_keys(layer, attn, kwargs, hidden_states, n_kv_heads, width):
    """Extract RoPE-rotated keys (B, n_kv_heads, seq, head_dim) for either Gemma 4 shared KV or standard k_proj."""
    shared = kwargs.get("shared_kv_states")
    attn_type = getattr(attn, "attention_type", "full_attention")
    if shared is not None and attn_type in shared:
        return shared[attn_type][0]
    k = attn.k_proj(hidden_states)
    bsz, seq_len, _ = k.shape
    k = k.view(bsz, seq_len, n_kv_heads, width).transpose(1, 2)
    k_norm = getattr(attn, "k_norm", None)
    if k_norm is not None:
        k = k_norm(k)
    pos_emb = kwargs.get("position_embeddings")
    if pos_emb is not None:
        cos, sin = pos_emb
        k = apply_rope(k.float(), cos[:, None, :, :].float(), sin[:, None, :, :].float())
    return k


@torch.inference_mode()
def trace_query_writers(model, tokenizer, calib_pairs, readers, *, top_candidates=6):
    """Stage 2: Backward query-margin attribution from each reader head to all upstream attention heads."""
    text = get_text_backbone(model)
    device = text.embed_tokens.weight.device
    n_layers = len(text.layers)
    n_heads = text.config.num_attention_heads
    n_kv_heads = getattr(text.config, "num_key_value_heads", n_heads)
    group_size = n_heads // n_kv_heads
    hidden = text.config.hidden_size
    scales = [layer_scalar(layer) for layer in text.layers]
    target_map = {r["layer"]: r["head"] for r in readers}

    # Accumulate per-reader mean query-margin impact for every upstream (layer, head).
    per_reader = {r["layer"]: [] for r in readers}
    heads_buf = []
    norms_buf = []
    correct_pos = None
    alt_pos = None
    batch_idx = torch.arange(2, device=device)

    def on_output(layer):
        ln = layer.post_attention_layernorm if has_sandwich_post_norms(layer) else None

        def hook(module, args, value):
            bsz = args[0].shape[0]
            raw = args[0][:, -1].float().reshape(bsz, n_heads, -1)
            by_head = torch.einsum("bhd,ohd->bho", raw, module.weight.float().view(hidden, n_heads, -1))
            if ln is not None:
                by_head = by_head * ln.weight.float() * inv_rms(value[:, -1], ln)[:, None]
            heads_buf.append(by_head)
        return hook

    def on_in_norm():
        def hook(module, args):
            norms_buf.append(inv_rms(args[0][:, -1], module))
        return hook

    def on_reader(layer, l_idx):
        def hook(module, args, kwargs, out):
            h = target_map[l_idx]
            width = head_dim_of(module, n_heads)
            h_in = kwargs.get("hidden_states", args[0] if args else None)
            keys = _extract_reader_keys(layer, module, kwargs, h_in, n_kv_heads, width)
            kv_h = h // group_size
            k_sel = keys[:, kv_h]  # (B, seq, width)
            contrast = k_sel[batch_idx, correct_pos].float() - k_sel[batch_idx, alt_pos].float()
            pos_emb = kwargs.get("position_embeddings")
            if pos_emb is not None:
                cos, sin = (v[:, -1].float() for v in pos_emb)
                inverse = invert_rope(contrast, cos, sin)
            else:
                inverse = contrast
            q_in = h_in[:, -1].float()
            w_q = module.q_proj.weight.view(n_heads, width, hidden)[h].float()
            q_norm = getattr(module, "q_norm", None)
            if q_norm is not None:
                raw_q = q_in @ w_q.T
                direction = (inverse * q_norm.weight.float() * inv_rms(raw_q, q_norm)) @ w_q
            else:
                direction = inverse @ w_q
            read = direction * norms_buf[l_idx] * layer.input_layernorm.weight.float()
            factors = torch.tensor([math.prod(scales[j:l_idx]) for j in range(l_idx)], device=device)
            scores = torch.einsum("lbhd,bd,l->blh", torch.stack(heads_buf[:l_idx]), read, factors)
            per_reader[l_idx].append(scores.cpu().numpy())
        return hook

    hooks = []
    for i, layer in enumerate(text.layers):
        hooks.append(layer.self_attn.o_proj.register_forward_hook(on_output(layer)))
        hooks.append(layer.input_layernorm.register_forward_pre_hook(on_in_norm()))
        if i in target_map:
            hooks.append(layer.self_attn.register_forward_hook(on_reader(layer, i), with_kwargs=True))

    try:
        for offset in range(0, len(calib_pairs), 2):
            pair = calib_pairs[offset:offset + 2]
            tok0 = tokenizer(pair[0]["prompt"], return_tensors="pt").input_ids[0]
            tok1 = tokenizer(pair[1]["prompt"], return_tensors="pt").input_ids[0]
            if tok0.shape != tok1.shape:
                continue
            a0 = _single_token_id(tokenizer, pair[0]["answer"])
            a1 = _single_token_id(tokenizer, pair[1]["answer"])
            m0 = (tok0 == a0)
            m1 = (tok1 == a1)
            if int(m0.sum().item()) != 1 or int(m1.sum().item()) != 1:
                continue
            ids = torch.stack([tok0, tok1]).to(device)
            gold = torch.tensor([a0, a1], device=device)
            correct_pos = (ids == gold[:, None]).int().argmax(1)
            alt_pos = (ids == gold.flip(0)[:, None]).int().argmax(1)
            heads_buf.clear()
            norms_buf.clear()
            model(input_ids=ids, use_cache=False, logits_to_keep=1)
    finally:
        for h in hooks:
            h.remove()

    # Rank upstream heads by max normalized contribution across readers (excludes reader heads themselves).
    reader_set = {(r["layer"], r["head"]) for r in readers}
    aggregate = {}
    reader_top = {}
    for r in readers:
        l_r = r["layer"]
        arr = np.concatenate(per_reader[l_r], axis=0).mean(axis=0)  # (l_r, n_heads)
        flat = arr.flatten()
        peak = max(float(flat.max()), 1e-8)
        top_idx = np.argsort(flat)[::-1][:5]
        reader_top[f"({l_r},{r['head']})"] = [
            dict(layer=int(idx // n_heads), head=int(idx % n_heads), raw=round(float(flat[idx]), 4))
            for idx in top_idx
        ]
        for l_u in range(l_r):
            for h_u in range(n_heads):
                if (l_u, h_u) in reader_set:
                    continue
                val = float(arr[l_u, h_u])
                norm_val = val / peak
                rec = aggregate.setdefault((l_u, h_u), dict(norm_max=0.0, raw_max=0.0, by_reader={}))
                rec["by_reader"][f"({l_r},{r['head']})"] = round(val, 4)
                if norm_val > rec["norm_max"]:
                    rec["norm_max"] = norm_val
                if val > rec["raw_max"]:
                    rec["raw_max"] = val

    ranked = sorted(
        (dict(layer=l, head=h, norm_score=round(v["norm_max"], 4), raw_max=round(v["raw_max"], 4),
              by_reader=v["by_reader"])
         for (l, h), v in aggregate.items()),
        key=lambda x: (x["norm_score"], x["raw_max"]),
        reverse=True,
    )
    return ranked[:top_candidates], reader_top


@torch.inference_mode()
def classify_candidates(model, tokenizer, candidates, override_rows, *, gain=1.5):
    """Stage 3: Classify candidate query writers by entity attention concentration and MLP-prior DLA."""
    text = get_text_backbone(model)
    device = text.embed_tokens.weight.device
    lm_w = model.lm_head.weight
    final_norm = text.norm
    n_layers = len(text.layers)
    scales = [layer_scalar(layer) for layer in text.layers]

    # Keep override rows whose answer and true_prior are single tokens in this tokenizer (or fall back to first token).
    valid_overrides = [
        r for r in override_rows
        if _try_single_token_id(tokenizer, r["answer"]) is not None
        and _try_single_token_id(tokenizer, r["true_prior"]) is not None
    ]
    if not valid_overrides:
        valid_overrides = list(override_rows)

    def _target_id(word):
        tid = _try_single_token_id(tokenizer, word)
        if tid is not None:
            return tid
        return tokenizer.encode(" " + word, add_special_tokens=False)[0]

    # 3a. Measure last-token attention onto the queried entity in the question tail.
    cand_layers = sorted({c["layer"] for c in candidates})
    entity_attn = {(c["layer"], c["head"]): [] for c in candidates}
    cap_attn = {}

    def make_attn_hook(l_idx):
        def hook(module, args, out):
            cap_attn[l_idx] = out[1][0, :, -1, :].float().cpu()
        return hook

    hooks = [text.layers[l].self_attn.register_forward_hook(make_attn_hook(l)) for l in cand_layers]
    try:
        for row in valid_overrides:
            ids = tokenizer(row["prompt"], return_tensors="pt").input_ids.to(device)
            seq = ids[0].tolist()
            cap_attn.clear()
            model(input_ids=ids, use_cache=False, logits_to_keep=1, output_attentions=True)
            ent_sub = tokenizer.encode(" " + row["entity"], add_special_tokens=False)
            hits = _find_subseq(seq, ent_sub)
            q_start = max(1, len(seq) - 20)
            q_span = [p for s in hits if s >= q_start for p in range(s, s + len(ent_sub))]
            if not q_span:
                continue
            for c in candidates:
                w = cap_attn[c["layer"]][c["head"]].numpy()
                entity_attn[(c["layer"], c["head"])].append(float(w[q_span].sum()))
    finally:
        for h in hooks:
            h.remove()

    # 3b. Measure interventional Attn vs MLP DLA and log-prob margin (fake - prior) for each candidate.
    min_layer = min(c["layer"] for c in candidates)
    track_layers = list(range(min_layer, n_layers))

    def measure_arm(heads_opt):
        ctx = nullcontext() if heads_opt is None else scale_heads(model, heads_opt, gain)
        buf_attn, buf_mlp, fin_inv = {}, {}, {}
        hooks_arm = []

        def pre_norm(module, args):
            fin_inv["val"] = inv_rms(args[0][0, -1], module).squeeze(-1)

        hooks_arm.append(final_norm.register_forward_pre_hook(pre_norm))
        for l_idx in track_layers:
            layer = text.layers[l_idx]
            if has_sandwich_post_norms(layer):
                a_mod = layer.post_attention_layernorm
                m_mod = layer.post_feedforward_layernorm
            else:
                a_mod = layer.self_attn
                m_mod = layer.mlp

            def mk_a(li):
                def hk(m, a, o):
                    t = o[0] if isinstance(o, tuple) else o
                    buf_attn[li] = t[0, -1].float()
                return hk

            def mk_m(li):
                def hk(m, a, o):
                    t = o[0] if isinstance(o, tuple) else o
                    buf_mlp[li] = t[0, -1].float()
                return hk

            hooks_arm.append(a_mod.register_forward_hook(mk_a(l_idx)))
            hooks_arm.append(m_mod.register_forward_hook(mk_m(l_idx)))

        attn_diff_list, mlp_prior_list, lp_margin_list = [], [], []
        try:
            with ctx:
                for row in valid_overrides:
                    buf_attn.clear()
                    buf_mlp.clear()
                    ids = tokenizer(row["prompt"], return_tensors="pt").input_ids.to(device)
                    logits = model(input_ids=ids, use_cache=False, logits_to_keep=1).logits[0, -1].float()
                    lp = torch.log_softmax(logits, dim=-1)
                    f_id = _target_id(row["answer"])
                    p_id = _target_id(row["true_prior"])
                    lp_margin_list.append(float((lp[f_id] - lp[p_id]).item()))

                    nw = final_norm.weight.float() * fin_inv["val"]
                    u_fake = lm_w[f_id].float() * nw
                    u_prior = lm_w[p_id].float() * nw
                    u_diff = u_fake - u_prior
                    a_sum = 0.0
                    m_prior_sum = 0.0
                    for l_idx in track_layers:
                        factor = math.prod(scales[l_idx:])
                        a_sum += float(torch.dot(buf_attn[l_idx] * factor, u_diff).item())
                        m_prior_sum += float(torch.dot(buf_mlp[l_idx] * factor, u_prior).item())
                    attn_diff_list.append(a_sum)
                    mlp_prior_list.append(m_prior_sum)
        finally:
            for h in hooks_arm:
                h.remove()
        return dict(
            attn_diff=float(np.mean(attn_diff_list)),
            mlp_prior=float(np.mean(mlp_prior_list)),
            lp_margin=float(np.mean(lp_margin_list)),
        )

    base = measure_arm(None)
    classified = []
    for c in candidates:
        key = (c["layer"], c["head"])
        stats = measure_arm([key])
        d_attn = stats["attn_diff"] - base["attn_diff"]
        d_mlp_prior = stats["mlp_prior"] - base["mlp_prior"]
        d_margin = stats["lp_margin"] - base["lp_margin"]
        ent_frac = float(np.mean(entity_attn[key])) if entity_attn[key] else 0.0
        if ent_frac >= 0.35 and d_mlp_prior > 0.1:
            role = "entity_copier"
        elif d_margin > 0 and d_mlp_prior <= 0.02:
            role = "prior_safe_booster"
        else:
            role = "auxiliary"
        classified.append(dict(
            **c,
            entity_attn=round(ent_frac, 4),
            delta_attn_margin=round(d_attn, 4),
            delta_mlp_prior=round(d_mlp_prior, 4),
            delta_lp_margin=round(d_margin, 4),
            role=role,
        ))

    # Select minimal (single top entity copier) and balanced (copier + top prior-safe boosters).
    copiers = [c for c in classified if c["role"] == "entity_copier"]
    primary = copiers[0] if copiers else classified[0]
    safe_boosters = sorted(
        [c for c in classified if c["role"] == "prior_safe_booster" and (c["layer"], c["head"]) != (primary["layer"], primary["head"])],
        key=lambda x: x["delta_lp_margin"],
        reverse=True,
    )
    minimal = [(primary["layer"], primary["head"])]
    balanced = minimal + [(c["layer"], c["head"]) for c in safe_boosters[:2]]
    return dict(
        candidates=classified,
        minimal_edit=[list(h) for h in minimal],
        balanced_edit=[list(h) for h in balanced],
    )


def discover_query_heads(model, tokenizer, lookup_calib_rows, override_calib_rows, *,
                         top_readers=3, top_candidates=6, gain=1.5):
    """Run full 3-stage zero-gradient Algorithm 1 without any hardcoded layer or head indices."""
    t0 = perf_counter()
    readers = find_reader_heads(model, tokenizer, lookup_calib_rows, top_readers=top_readers)
    candidates, reader_top = trace_query_writers(
        model, tokenizer, lookup_calib_rows, readers, top_candidates=top_candidates
    )
    result = classify_candidates(model, tokenizer, candidates, override_calib_rows, gain=gain)
    return dict(
        seconds=round(perf_counter() - t0, 2),
        readers=readers,
        reader_top_upstream=reader_top,
        **result,
    )


def main():
    from experiments.gemma_recall import cases, load_gemma
    from experiments.gemma_single_head import world_fact_cases

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    # Tiny open calibration sets (32 near dev lookup prompts + 16 EN override prompts, zero gradients).
    lookup_calib = [r for r in cases(2026122401, 8) if r["distance"] == "near" and r["lang"] == "en"]  # 16 prompts = 8 pairs
    lookup_calib += [r for r in cases(2026122401, 8) if r["distance"] == "near" and r["lang"] == "th"]  # +16 prompts = 16 pairs total
    _, all_ovr = world_fact_cases(2026122408)
    override_calib = [
        dict(prompt=r["prompt"], entity=r["country"], answer=r["answer"], true_prior=r["true_capital"])
        for r in all_ovr
        if r["lang"] == "en" and not r["swapped"]
    ]  # 16 prompts

    model, tokenizer = load_gemma(args.device)
    out = discover_query_heads(model, tokenizer, lookup_calib, override_calib)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
