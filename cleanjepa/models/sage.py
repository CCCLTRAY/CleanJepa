"""SAGE: Subgoal-Conditioned Action Generation for Latent World Model Planning.

Cheng, Zhang and Wang (arXiv:2607.17973). The visual Grid9 variant uses one CLS token
per frame, one fixed option duration per run and a residual from the final goal.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass
class SageConfig:
    """Architecture of the two SAGE heads, with offsets measured in model steps."""

    horizon: int = 8
    max_offset: int = 25
    hidden_dim: int = 512
    heads: int = 8
    generator_depth: int = 4
    prior_depth: int = 3
    modes: int = 8

    def validate(self) -> None:
        """Check dimensions after resolving CLI overrides."""
        if min(vars(self).values()) < 1 or self.horizon >= self.max_offset:
            raise ValueError("SAGE needs positive sizes and horizon < max_offset")
        if self.hidden_dim % self.heads:
            raise ValueError("hidden_dim must be divisible by heads")


def _decoder(width: int, heads: int, depth: int) -> nn.TransformerDecoder:
    layer = nn.TransformerDecoderLayer(
        width, heads, 4 * width, dropout=0.0, activation="gelu", batch_first=True, norm_first=True
    )
    return nn.TransformerDecoder(layer, depth)


def _encoder(size: int, width: int) -> nn.Sequential:
    return nn.Sequential(
        nn.LayerNorm(size), nn.Linear(size, width), nn.SiLU(), nn.Linear(width, width)
    )


def _offsets(remaining: Tensor, cfg: SageConfig) -> Tensor:
    goal = remaining.float().clamp_min(cfg.horizon)
    duration = torch.full_like(goal, cfg.horizon)
    return torch.stack((goal / cfg.max_offset, duration / cfg.max_offset, duration / goal), dim=1)


class SubgoalGenerator(nn.Module):
    """Predict a local target from a history and a distant image goal."""

    def __init__(self, dim: int, cfg: SageConfig):
        super().__init__()
        self.cfg = cfg
        w = cfg.hidden_dim
        self.visual_norm = nn.LayerNorm(dim)
        self.visual_proj = nn.Linear(dim, w)
        self.history_type = nn.Parameter(torch.zeros(1, 1, w))
        self.goal_type = nn.Parameter(torch.zeros(1, 1, w))
        self.target_type = nn.Parameter(torch.zeros(1, 1, w))
        self.decoder = _decoder(w, cfg.heads, cfg.generator_depth)
        self.offset_token_proj = _encoder(w, w)
        self.offset_encoder = _encoder(3, w)
        # The reference also initializes a conditioning MLP for its non-decoder path.
        # Consume the same CPU draws so a training seed still selects the same weights.
        for i in range(cfg.generator_depth):
            nn.Linear(3 * w if i == 0 else w, w)
        self.token_block = nn.Sequential(
            nn.LayerNorm(2 * w), nn.Linear(2 * w, w), nn.GELU(), nn.Linear(w, w), nn.GELU()
        )
        self.delta_head = nn.Linear(w, dim)
        for token in (self.history_type, self.goal_type, self.target_type):
            nn.init.trunc_normal_(token, std=0.02)
        nn.init.zeros_(self.delta_head.bias)

    def forward(self, history: Tensor, goal: Tensor, remaining: Tensor) -> Tensor:
        """Map (B,T,D), (B,1,D) and offsets (B,) to the local latent (B,1,D)."""
        h = self.visual_proj(self.visual_norm(history)) + self.history_type
        g = self.visual_proj(self.visual_norm(goal)) + self.goal_type
        time = self.offset_token_proj(self.offset_encoder(_offsets(remaining, self.cfg)))
        query = g + self.target_type
        decoded = self.decoder(query, torch.cat((h, g, time[:, None]), dim=1))
        delta = self.delta_head(self.token_block(torch.cat((query, decoded), dim=-1)))
        return torch.where((remaining <= self.cfg.horizon)[:, None, None], goal, goal + delta)


class ActionPrior(nn.Module):
    """A Gaussian mixture over entire trajectories, with one shared mode per plan."""

    def __init__(self, dim: int, action_dim: int, cfg: SageConfig):
        super().__init__()
        self.cfg = cfg
        w = cfg.hidden_dim
        self.visual_norm = nn.LayerNorm(dim)
        self.visual_proj = nn.Linear(dim, w)
        self.history_type = nn.Parameter(torch.zeros(1, 1, w))
        self.goal_type = nn.Parameter(torch.zeros(1, 1, w))
        self.far_goal_type = nn.Parameter(torch.zeros(1, 1, w))
        self.length_encoder = _encoder(5, w)
        self.offset_encoder = _encoder(3, w)
        self.length_type = nn.Parameter(torch.zeros(1, 1, w))
        self.offset_type = nn.Parameter(torch.zeros(1, 1, w))
        self.action_queries = nn.Parameter(torch.zeros(1, cfg.horizon, w))
        self.action_pos = nn.Parameter(torch.zeros(1, cfg.horizon, w))
        self.decoder = _decoder(w, cfg.heads, cfg.prior_depth)
        self.memory_norm = nn.LayerNorm(w)
        self.output_norm = nn.LayerNorm(w)
        self.logit_head = nn.Linear(w, cfg.modes)
        self.mean_head = nn.Linear(w, cfg.modes * action_dim)
        self.log_std_head = nn.Linear(w, cfg.modes * action_dim)
        for token in (
            self.history_type,
            self.goal_type,
            self.far_goal_type,
            self.length_type,
            self.offset_type,
            self.action_queries,
            self.action_pos,
        ):
            nn.init.trunc_normal_(token, std=0.02)
        nn.init.zeros_(self.logit_head.bias)
        nn.init.zeros_(self.mean_head.bias)
        nn.init.constant_(self.log_std_head.bias, -1.0)

    def forward(
        self, history: Tensor, local: Tensor, goal: Tensor, remaining: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Condition on history (B,T,D), two goals (B,1,D) and remaining offsets (B,).

        Returns logits (B,M), means and log standard deviations (B,M,K,A).
        """
        b = history.size(0)
        # Fixed duration: the original length feature K / max_plan_horizon is one.
        x = history.new_ones(b, 1)
        phase = x * math.pi
        length = torch.cat(
            (x, phase.sin(), phase.cos(), (2 * phase).sin(), (2 * phase).cos()), dim=1
        )
        memory = torch.cat(
            (
                self.visual_proj(self.visual_norm(history)) + self.history_type,
                self.visual_proj(self.visual_norm(local)) + self.goal_type,
                self.visual_proj(self.visual_norm(goal)) + self.far_goal_type,
                self.length_encoder(length)[:, None] + self.length_type,
                self.offset_encoder(_offsets(remaining, self.cfg))[:, None] + self.offset_type,
            ),
            dim=1,
        )
        query = (self.action_queries + self.action_pos).expand(b, -1, -1)
        y = self.output_norm(self.decoder(query, self.memory_norm(memory)))
        # Match the reference head order: it affects accumulation of gradients into y.
        logits = self.logit_head(y.sum(1) / self.cfg.horizon)
        shape = (b, self.cfg.horizon, self.cfg.modes, -1)
        means = self.mean_head(y).reshape(shape).transpose(1, 2).contiguous()
        scales = self.log_std_head(y).reshape(shape).transpose(1, 2).contiguous().clamp(-5, 1)
        return logits, means, scales


def trajectory_loss(logits: Tensor, means: Tensor, log_std: Tensor, actions: Tensor) -> Tensor:
    """Mixture NLL plus best-mode L1 for normalized action chunks (B,K,A)."""
    diff = actions[:, None] - means
    logp = -0.5 * (diff * (-log_std).exp()).square() - log_std - 0.5 * math.log(2 * math.pi)
    nll = -torch.logsumexp(logits.log_softmax(-1) + logp.sum((-1, -2)), dim=1)
    return nll.mean() + 0.05 * diff.abs().mean((-1, -2)).min(1).values.mean()


def sample_plans(
    logits: Tensor, means: Tensor, log_std: Tensor, count: int, rng: torch.Generator
) -> Tensor:
    """Reserve the top mode mean, then sample whole plans (B,S,K,A) from the prior."""
    rows = torch.arange(len(logits), device=logits.device)[:, None]
    top = means[rows, logits.argmax(1, keepdim=True)]
    if count == 1:
        return top
    modes = torch.multinomial(F.softmax(logits, dim=-1), count - 1, replacement=True, generator=rng)
    centers = means[rows, modes]
    noise = torch.randn(centers.shape, device=means.device, dtype=means.dtype, generator=rng)
    return torch.cat((top, centers + noise * log_std[rows, modes].exp()), dim=1)
