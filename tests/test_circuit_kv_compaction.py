import unittest
from types import SimpleNamespace

import torch
from torch import nn

from experiments.circuit_kv_compaction import (
    _allocate_layer_budgets,
    compact_kv_attention_matching,
    compute_circuit_query_subspace,
    rope_invariant_key_energy,
    score_suffix_with_compacted_cache,
)
from experiments.query_head_discovery import apply_rope
from tests.test_query_head_discovery import _DummyCausalLM


class _CacheLayer:
    def __init__(self, k, v):
        self.keys = k
        self.values = v
        self.is_initialized = True


class _SimpleCache:
    def __init__(self, kv_list):
        self.layers = [_CacheLayer(k, v) for k, v in kv_list]

    def update(self, k, v, layer_idx, cache_kwargs=None):
        layer = self.layers[layer_idx]
        layer.keys = torch.cat([layer.keys, k], dim=-2)
        layer.values = torch.cat([layer.values, v], dim=-2)
        return layer.keys, layer.values


class _CachedDummyAttention(nn.Module):
    def __init__(self, base_attn, layer_idx):
        super().__init__()
        self.base = base_attn
        self.layer_idx = layer_idx
        self.o_proj = base_attn.o_proj
        self.q_proj = base_attn.q_proj
        self.k_proj = base_attn.k_proj
        self.v_proj = base_attn.v_proj
        self.head_dim = base_attn.head_dim
        self.n_heads = base_attn.n_heads
        self.n_kv_heads = base_attn.n_kv_heads

    def forward(self, hidden_states, position_embeddings=None, attention_mask=None, past_key_values=None, **kwargs):
        bsz, seq, _ = hidden_states.shape
        q = self.q_proj(hidden_states).view(bsz, seq, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(hidden_states).view(bsz, seq, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(hidden_states).view(bsz, seq, self.n_kv_heads, self.head_dim).transpose(1, 2)
        if position_embeddings is not None:
            cos, sin = position_embeddings
            q = apply_rope(q, cos[:, None, :, :], sin[:, None, :, :])
            k = apply_rope(k, cos[:, None, :, :], sin[:, None, :, :])
        if past_key_values is not None:
            k, v = past_key_values.update(k, v, self.layer_idx)
        rep = self.n_heads // self.n_kv_heads
        k_exp = k.repeat_interleave(rep, dim=1)
        v_exp = v.repeat_interleave(rep, dim=1)
        scores = torch.matmul(q, k_exp.transpose(-2, -1)) / (self.head_dim ** 0.5)
        if attention_mask is not None:
            scores = scores + attention_mask
        else:
            causal = torch.triu(torch.full((seq, k_exp.shape[2]), float("-inf")), diagonal=1)
            scores = scores + causal
        attn = torch.softmax(scores, dim=-1)
        ctx = torch.matmul(attn, v_exp).transpose(1, 2).contiguous().view(bsz, seq, -1)
        return self.o_proj(ctx), attn


class _CachedDummyLM(nn.Module):
    def __init__(self):
        super().__init__()
        base = _DummyCausalLM(vocab=20, hidden=16, n_layers=3, n_heads=4, n_kv_heads=2)
        self.model = base.model
        self.lm_head = base.lm_head
        for i, layer in enumerate(self.model.layers):
            layer.self_attn = _CachedDummyAttention(layer.self_attn, i)
        self.requires_grad_(False)

    def forward(self, input_ids, past_key_values=None, position_ids=None, **kwargs):
        x = self.model.embed_tokens(input_ids)
        bsz, seq, _ = x.shape
        head_dim = self.model.config.hidden_size // self.model.config.num_attention_heads
        if position_ids is None:
            pos = torch.arange(seq, dtype=torch.float32)[None, :, None]
        else:
            pos = position_ids.float()[:, :, None]
        angles = pos * 0.1
        cos = torch.cos(angles).expand(bsz, seq, head_dim)
        sin = torch.sin(angles).expand(bsz, seq, head_dim)
        for layer in self.model.layers:
            h = layer.input_layernorm(x)
            a_out, _ = layer.self_attn(hidden_states=h, position_embeddings=(cos, sin), past_key_values=past_key_values)
            x = x + a_out
            x = x + layer.mlp(layer.post_attention_layernorm(x))
        return SimpleNamespace(logits=self.lm_head(self.model.norm(x)), past_key_values=past_key_values)


class CircuitKVCompactionTest(unittest.TestCase):
    def test_compute_circuit_query_subspace_is_orthonormal_and_valid(self):
        torch.manual_seed(0)
        model = _DummyCausalLM(vocab=16, hidden=16, n_layers=3, n_heads=4, n_kv_heads=2)
        sub = compute_circuit_query_subspace(model, (0, 1), (2, 3), rank=3)
        self.assertEqual(sub["U_r"].shape, (4, 3))
        self.assertEqual(sub["rope_plane_weights"].shape, (2,))
        gram = sub["U_r"].T @ sub["U_r"]
        self.assertTrue(torch.allclose(gram, torch.eye(3), atol=1e-5))
        self.assertAlmostEqual(float(sub["rope_plane_weights"].sum().item()), 1.0, places=5)

    def test_rope_invariant_key_energy_is_exact_under_arbitrary_rotation(self):
        torch.manual_seed(1)
        K = torch.randn(20, 16)
        w = torch.rand(8)
        w = w / w.sum()
        angles = torch.randn(20, 8).repeat(1, 2)
        K_rot = apply_rope(K, torch.cos(angles), torch.sin(angles))
        e_pre = rope_invariant_key_energy(K, w)
        e_post = rope_invariant_key_energy(K_rot, w)
        self.assertTrue(torch.allclose(e_pre, e_post, atol=1e-5))

    def test_attention_matching_exact_at_full_budget_and_beats_naive_eviction(self):
        torch.manual_seed(2)
        N, d = 64, 16
        # Create 8 clusters of similar keys so 4x compaction has strong low-rank structure.
        centers_k = torch.randn(8, d)
        centers_v = torch.randn(8, d)
        assign = torch.arange(N) % 8
        K = centers_k[assign] + 0.05 * torch.randn(N, d)
        V = centers_v[assign] + 0.05 * torch.randn(N, d)
        Q_ref = torch.randn(48, d)

        # Full budget must be exact.
        ck_f, cv_f, beta_f, _ = compact_kv_attention_matching(K, V, Q_ref, budget=N)
        self.assertTrue(torch.allclose(ck_f, K))
        self.assertTrue(torch.allclose(cv_f, V))
        self.assertTrue(torch.allclose(beta_f, torch.zeros(N)))

        # 4x compaction: Attention Matching must beat naive eviction on attention output error.
        ck, cv, beta, keep = compact_kv_attention_matching(K, V, Q_ref, budget=16, sink=2, recent=4)
        scale = d ** -0.5
        out_full = torch.softmax((Q_ref @ K.T) * scale, dim=-1) @ V
        out_am = torch.softmax((Q_ref @ ck.T) * scale + beta[None, :], dim=-1) @ cv
        out_evict = torch.softmax((Q_ref @ K[keep].T) * scale, dim=-1) @ V[keep]
        err_am = float((out_full - out_am).norm().item())
        err_evict = float((out_full - out_evict).norm().item())
        self.assertLess(err_am, err_evict)

    def test_layer_budget_allocation_preserves_exact_total_slots(self):
        budgets = _allocate_layer_budgets(28, 128, [19, 20, 22], reader_mult=2.0, min_budget=24, max_budget=1024)
        self.assertEqual(sum(budgets), 28 * 128)
        self.assertGreater(budgets[19], budgets[0])

    def test_suffix_scoring_with_uncompacted_cache_matches_full_forward(self):
        torch.manual_seed(3)
        model = _CachedDummyLM()
        full_ids = torch.randint(0, 20, (1, 12))
        ref_logits = model(full_ids).logits[:, -1]

        # Build cache on first 8 tokens, then run 4 suffix tokens via score_suffix_with_compacted_cache.
        prefix_ids, suffix_ids = full_ids[:, :8], full_ids[:, 8:]
        empty_kv = [(torch.empty(1, 2, 0, 4), torch.empty(1, 2, 0, 4)) for _ in range(3)]
        cache = _SimpleCache(empty_kv)
        model(prefix_ids, past_key_values=cache)
        beta_zero = {i: torch.zeros(2, 8) for i in range(3)}
        out = score_suffix_with_compacted_cache(model, cache, beta_zero, suffix_ids, orig_prefix_len=8)
        self.assertTrue(torch.allclose(out.logits[:, -1], ref_logits, atol=1e-5))
