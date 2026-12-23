"""A plain decoder-only transformer in NumPy. It only multiplies the arrays it is given."""

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Layer:
    heads: list = field(default_factory=list)  # (query, key, value, output) matrices
    mlp: tuple | None = None  # (input weights, bias, output weights)


@dataclass
class Transformer:
    tokens: np.ndarray  # vocabulary x width
    positions: np.ndarray  # context x width
    layers: list
    unembed: np.ndarray  # width x vocabulary

    def parameters(self):
        arrays = [self.tokens, self.positions, self.unembed]
        for layer in self.layers:
            arrays += [m for head in layer.heads for m in head] + list(layer.mlp or ())
        return sum(a.size for a in arrays), sum(int(np.count_nonzero(a)) for a in arrays)

    def logits(self, ids):
        n = len(ids)
        if not 0 < n <= len(self.positions):
            raise ValueError(f"Need 1 to {len(self.positions)} tokens, got {n}")
        x = self.tokens[ids] + self.positions[:n]
        future = np.triu(np.ones((n, n), dtype=bool), 1)
        for layer in self.layers:
            change = np.zeros_like(x)
            for query, key, value, output in layer.heads:
                a = (x @ query) @ (x @ key).T
                a[future] = -np.inf
                a -= a.max(axis=1, keepdims=True)
                np.exp(a, out=a)
                a /= a.sum(axis=1, keepdims=True)
                change += a @ (x @ value) @ output
            x += change
            if layer.mlp:
                weights, bias, output = layer.mlp
                x += np.maximum(x @ weights + bias, 0) @ output
        return x @ self.unembed

    def log_probs(self, ids):
        z = self.logits(ids)
        z -= z.max(axis=1, keepdims=True)
        return z - np.log(np.exp(z).sum(axis=1, keepdims=True))

    def generate(self, ids, stop, limit):
        """Greedy decoding until the stop token."""
        ids = list(ids)
        for _ in range(limit):
            ids.append(int(self.logits(ids)[-1].argmax()))
            if ids[-1] == stop:
                break
        return ids
