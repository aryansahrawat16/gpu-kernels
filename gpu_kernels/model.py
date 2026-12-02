"""A small pre-LN transformer block, written out by hand so every op shows up in the profiler."""

import math

import torch
import torch.nn as nn

from . import fused_softmax


class Block(nn.Module):
    def __init__(self, d_model=512, n_heads=8, max_seq=2048, use_fused_softmax=False):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.use_fused_softmax = use_fused_softmax

        self.ln1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, 4 * d_model)
        self.fc2 = nn.Linear(4 * d_model, d_model)
        self.act = nn.GELU()
        # True above the diagonal = positions a query is not allowed to see
        self.register_buffer(
            "future", torch.ones(max_seq, max_seq, dtype=torch.bool).triu(1), persistent=False
        )

    def attention(self, x):
        B, S, D = x.shape
        qkv = self.qkv(x).view(B, S, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # (B, H, S, hd)
        scale = 1.0 / math.sqrt(self.head_dim)

        scores = q @ k.transpose(-2, -1)  # (B, H, S, S)
        if self.use_fused_softmax:
            p = fused_softmax(scores, scale, causal=True)
        else:
            scores = scores * scale
            scores = scores.masked_fill(self.future[:S, :S], float("-inf"))
            p = torch.softmax(scores, dim=-1)

        out = (p @ v).transpose(1, 2).reshape(B, S, D)
        return self.proj(out)

    def forward(self, x):
        x = x + self.attention(self.ln1(x))
        x = x + self.fc2(self.act(self.fc1(self.ln2(x))))
        return x
