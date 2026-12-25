import unittest
from types import SimpleNamespace

import torch
from torch import nn

from experiments.query_head_discovery import (
    apply_rope,
    discover_query_heads,
    invert_rope,
    scale_heads,
)


class _DummyRMSNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.variance_epsilon = 1e-6

    def forward(self, x):
        return x * (x.square().mean(-1, keepdim=True) + self.variance_epsilon).rsqrt() * self.weight


class _DummyAttention(nn.Module):
    """Minimal GQA eager attention compatible with both standard k_proj and Algorithm 1 hooks."""

    def __init__(self, hidden, n_heads, n_kv_heads):
        super().__init__()
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = hidden // n_heads
        self.q_proj = nn.Linear(hidden, hidden, bias=False)
        self.k_proj = nn.Linear(hidden, n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(hidden, n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(hidden, hidden, bias=False)

    def forward(self, hidden_states, position_embeddings=None, **kwargs):
        bsz, seq, _ = hidden_states.shape
        q = self.q_proj(hidden_states).view(bsz, seq, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(hidden_states).view(bsz, seq, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(hidden_states).view(bsz, seq, self.n_kv_heads, self.head_dim).transpose(1, 2)
        if position_embeddings is not None:
            cos, sin = position_embeddings
            q = apply_rope(q, cos[:, None, :, :], sin[:, None, :, :])
            k = apply_rope(k, cos[:, None, :, :], sin[:, None, :, :])
        rep = self.n_heads // self.n_kv_heads
        k_exp = k.repeat_interleave(rep, dim=1)
        v_exp = v.repeat_interleave(rep, dim=1)
        scores = torch.matmul(q, k_exp.transpose(-2, -1)) / (self.head_dim ** 0.5)
        causal = torch.triu(torch.full((seq, seq), float("-inf")), diagonal=1)
        attn = torch.softmax(scores + causal, dim=-1)
        ctx = torch.matmul(attn, v_exp).transpose(1, 2).contiguous().view(bsz, seq, -1)
        return self.o_proj(ctx), attn


class _DummyLayer(nn.Module):
    def __init__(self, hidden, n_heads, n_kv_heads):
        super().__init__()
        self.input_layernorm = _DummyRMSNorm(hidden)
        self.self_attn = _DummyAttention(hidden, n_heads, n_kv_heads)
        # Qwen2/Llama-style pre-MLP norm named post_attention_layernorm (NOT sandwich post-attn norm).
        self.post_attention_layernorm = _DummyRMSNorm(hidden)
        self.mlp = nn.Sequential(nn.Linear(hidden, hidden, bias=False), nn.ReLU(), nn.Linear(hidden, hidden, bias=False))

    def forward(self, x, position_embeddings=None):
        h = self.input_layernorm(x)
        attn_out, _ = self.self_attn(hidden_states=h, position_embeddings=position_embeddings)
        x = x + attn_out
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


class _DummyCausalLM(nn.Module):
    """Standard Llama/Qwen-style causal LM (no shared_kv_states, no q_norm, no layer_scalar)."""

    def __init__(self, vocab=32, hidden=16, n_layers=3, n_heads=4, n_kv_heads=2):
        super().__init__()
        self.model = nn.Module()
        self.model.config = SimpleNamespace(
            num_attention_heads=n_heads,
            num_key_value_heads=n_kv_heads,
            hidden_size=hidden,
        )
        self.model.embed_tokens = nn.Embedding(vocab, hidden)
        self.model.layers = nn.ModuleList([_DummyLayer(hidden, n_heads, n_kv_heads) for _ in range(n_layers)])
        self.model.norm = _DummyRMSNorm(hidden)
        self.lm_head = nn.Linear(hidden, vocab, bias=False)
        self.requires_grad_(False)

    def forward(self, input_ids, **kwargs):
        x = self.model.embed_tokens(input_ids)
        bsz, seq, _ = x.shape
        head_dim = self.model.config.hidden_size // self.model.config.num_attention_heads
        angles = torch.arange(seq, dtype=torch.float32)[None, :, None] * 0.1
        cos = torch.cos(angles).expand(bsz, seq, head_dim)
        sin = torch.sin(angles).expand(bsz, seq, head_dim)
        for layer in self.model.layers:
            x = layer(x, position_embeddings=(cos, sin))
        logits = self.lm_head(self.model.norm(x))
        return SimpleNamespace(logits=logits)


class _WordTokenizer:
    def __init__(self):
        self.vocab = {"<bos>": 0, "France": 1, "Paris": 2, "Lima": 3, "Rome": 4, "is": 5, "Capital:": 6, "Japan": 7}

    def encode(self, text, add_special_tokens=False):
        toks = text.strip().split()
        return [self.vocab[t] for t in toks]

    def __call__(self, text, return_tensors="pt"):
        ids = [0] + self.encode(text)
        return SimpleNamespace(input_ids=torch.tensor([ids], dtype=torch.long))


class QueryHeadDiscoveryTest(unittest.TestCase):
    def test_rope_inverse_is_exact(self):
        torch.manual_seed(0)
        x = torch.randn(2, 8)
        angles = torch.randn(2, 4).repeat(1, 2)
        cos, sin = torch.cos(angles), torch.sin(angles)
        roundtrip = invert_rope(apply_rope(x, cos, sin), cos, sin)
        self.assertTrue(torch.allclose(roundtrip, x, atol=1e-6))

    def test_scale_heads_restores_exact_bits_on_standard_lm(self):
        model = _DummyCausalLM()
        before = {k: v.clone() for k, v in model.state_dict().items()}
        with scale_heads(model, [(1, 2)], 1.5) as info:
            self.assertEqual(info["touched"], 16 * 4)
            # Simulate a layer-streaming hook reallocating o_proj.weight.data during forward.
            attn = model.model.layers[1].self_attn
            attn.o_proj.weight.data = attn.o_proj.weight.data.clone()
        for k, v in model.state_dict().items():
            self.assertTrue(torch.equal(v, before[k]))

    def test_algorithm_1_runs_end_to_end_on_standard_gqa_causal_lm(self):
        torch.manual_seed(42)
        model = _DummyCausalLM(vocab=16, hidden=16, n_layers=3, n_heads=4, n_kv_heads=2)
        tok = _WordTokenizer()
        lookup_calib = [
            dict(prompt="France is Lima Japan is Rome France Capital:", answer="Lima"),
            dict(prompt="France is Rome Japan is Lima France Capital:", answer="Rome"),
        ]
        override_calib = [
            dict(prompt="France is Lima Japan is Rome France Capital:", entity="France", answer="Lima", true_prior="Paris"),
        ]
        out = discover_query_heads(model, tok, lookup_calib, override_calib, top_readers=2, top_candidates=3)
        self.assertEqual(len(out["readers"]), 2)
        self.assertTrue(len(out["candidates"]) >= 1)
        self.assertEqual(len(out["minimal_edit"]), 1)
        self.assertGreaterEqual(len(out["balanced_edit"]), 1)
