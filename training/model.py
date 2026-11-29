"""A small GPT-style decoder. Deliberately plain so the browser port (web/src/model/)
can mirror it line by line: pre-norm RMSNorm, learned positions, causal multi-head
attention, GELU(tanh) MLP, tied embeddings, no biases.

With n_experts > 0 (v3) each MLP becomes a mixture of experts with top-1 ("Switch") routing: a router
picks one expert MLP per token and scales its output by the router probability. Training uses a fixed
capacity per expert, so shapes are static (tokens over capacity skip the MLP and pass through the
residual); in eval mode capacity is unlimited, which is what the browser does."""
import math
from dataclasses import dataclass, asdict

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class Config:
    vocab_size: int = 4096
    ctx: int = 384
    d_model: int = 256
    n_layers: int = 6
    n_heads: int = 8
    mlp_mult: int = 4
    n_experts: int = 0  # 0 = dense MLP
    capacity: float = 1.25  # expert capacity factor during training

    def to_dict(self):
        return asdict(self)


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class MoE(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        E, C, H = c.n_experts, c.d_model, c.mlp_mult * c.d_model
        self.E, self.capacity = E, c.capacity
        self.router = nn.Linear(C, E, bias=False)
        self.fc = nn.Parameter(torch.randn(E, H, C) * 0.02)
        self.out = nn.Parameter(torch.randn(E, C, H) * 0.02)

    def forward(self, x):
        B, T, C = x.shape
        x = x.reshape(-1, C)
        N, E = x.shape[0], self.E
        probs = F.softmax(self.router(x), dim=-1)
        gate, expert = probs.max(dim=-1)
        onehot = F.one_hot(expert, E)
        # load-balancing loss (Switch Transformer): E * sum_i (fraction routed to i) * (mean prob of i)
        aux = E * (onehot.float().mean(0) * probs.mean(0)).sum()

        cap = math.ceil(N / E * self.capacity) if self.training else N
        pos = (torch.cumsum(onehot, 0) * onehot).sum(-1) - 1  # rank of each token within its expert
        kept = pos < cap
        slot = torch.where(kept, expert * cap + pos, E * cap)  # dropped tokens go to a spare slot
        buf = x.new_zeros(E * cap + 1, C).index_copy(0, slot, x)
        h = buf[:-1].view(E, cap, C)
        y = torch.bmm(F.gelu(torch.bmm(h, self.fc.transpose(1, 2)), approximate="tanh"), self.out.transpose(1, 2))
        y = torch.cat([y.reshape(-1, C), y.new_zeros(1, C)])[slot]
        y = y * (gate * kept).unsqueeze(1)
        return y.view(B, T, C), aux


class Block(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.n_heads = c.n_heads
        self.norm1 = RMSNorm(c.d_model)
        self.qkv = nn.Linear(c.d_model, 3 * c.d_model, bias=False)
        self.proj = nn.Linear(c.d_model, c.d_model, bias=False)
        self.norm2 = RMSNorm(c.d_model)
        if c.n_experts:
            self.moe = MoE(c)
        else:
            self.fc = nn.Linear(c.d_model, c.mlp_mult * c.d_model, bias=False)
            self.out = nn.Linear(c.mlp_mult * c.d_model, c.d_model, bias=False)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(self.norm1(x)).split(C, dim=2)
        q, k, v = (t.view(B, T, self.n_heads, C // self.n_heads).transpose(1, 2) for t in (q, k, v))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(y.transpose(1, 2).reshape(B, T, C))
        if hasattr(self, "moe"):
            y, aux = self.moe(self.norm2(x))
            return x + y, aux
        x = x + self.out(F.gelu(self.fc(self.norm2(x)), approximate="tanh"))
        return x, x.new_zeros(())


class GPT(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.config = c
        self.tok_emb = nn.Embedding(c.vocab_size, c.d_model)
        self.pos_emb = nn.Embedding(c.ctx, c.d_model)
        self.blocks = nn.ModuleList(Block(c) for _ in range(c.n_layers))
        self.norm = RMSNorm(c.d_model)
        self.apply(self._init)
        for name, p in self.named_parameters():
            if name.endswith(("proj.weight", "out.weight", "moe.out")):
                nn.init.normal_(p, std=0.02 / math.sqrt(2 * c.n_layers))

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)

    def forward(self, idx, return_aux=False):
        T = idx.shape[1]
        x = self.tok_emb(idx) + self.pos_emb(torch.arange(T, device=idx.device))
        aux = 0
        for b in self.blocks:
            x, a = b(x)
            aux = aux + a
        logits = self.norm(x) @ self.tok_emb.weight.T  # tied output head
        return (logits, aux / len(self.blocks)) if return_aux else logits

    def num_params(self):
        return sum(p.numel() for p in self.parameters()) - self.pos_emb.weight.numel()

    def active_params(self):
        """Parameters used per token (one expert per MoE layer)."""
        c = self.config
        if not c.n_experts:
            return self.num_params()
        per_expert = 2 * c.mlp_mult * c.d_model ** 2
        return self.num_params() - c.n_layers * (c.n_experts - 1) * per_expert
