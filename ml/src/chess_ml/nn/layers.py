"""Reusable building blocks: position encoder, skill/behaviour conditioning, FiLM-SE residual and transformer blocks, policy & value heads."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from chess_ml.core.board_encoding import CONTEXT_DIM, NUM_BOARD_CHANNELS
from chess_ml.core.move_encoding import NUM_MOVE_PLANES, POLICY_SIZE
from chess_ml.core.profiles import NUM_PERSONALITIES


class PositionEncoder(nn.Module):
    """Encodes (B, 22, 8, 8) chess plane tensors into spatial and square-token representations."""

    def __init__(self, in_channels: int = NUM_BOARD_CHANNELS, hidden_dim: int = 96):
        super().__init__()
        self.conv_in = nn.Conv2d(in_channels, hidden_dim, kernel_size=3, padding=1, bias=False)
        self.norm = nn.GroupNorm(num_groups=8, num_channels=hidden_dim)
        self.pos_embed_2d = nn.Parameter(torch.randn(1, hidden_dim, 8, 8) * 0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.norm(self.conv_in(x)))
        return h + self.pos_embed_2d


class SkillEstimator(nn.Module):
    """Maps context vector (Elo, time control, phase, tension) to skill embedding and estimates Elo."""

    def __init__(self, context_dim: int = CONTEXT_DIM, embed_dim: int = 64, feat_dim: int = 96):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(context_dim, embed_dim),
            nn.SiLU(),
            nn.Linear(embed_dim, embed_dim),
            nn.SiLU(),
        )
        self.elo_head = nn.Sequential(
            nn.Linear(feat_dim + embed_dim, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )

    def encode(self, context: torch.Tensor) -> torch.Tensor:
        return self.encoder(context)

    def estimate_elo_norm(self, pooled_board: torch.Tensor, skill_emb: torch.Tensor) -> torch.Tensor:
        return self.elo_head(torch.cat([pooled_board, skill_emb], dim=-1)).squeeze(-1)


class DecisionTimeHead(nn.Module):
    """Predicts human decision-time log-normal parameters (mu_log_sec, log_sigma)."""

    def __init__(self, in_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.SiLU(),
            nn.Linear(64, 2),
        )

    def forward(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.net(h)
        mu = out[:, 0]
        log_sigma = torch.clamp(out[:, 1], min=-2.0, max=1.5)
        return mu, log_sigma


class HumanBehaviorModel(nn.Module):
    """Learned personality embeddings, FiLM conditioning, style prediction, and decision-time head."""

    def __init__(self, num_personalities: int = NUM_PERSONALITIES, style_dim: int = 48, skill_dim: int = 64, pooled_dim: int = 96):
        super().__init__()
        self.style_embeddings = nn.Embedding(num_personalities, style_dim)
        self.cond_proj = nn.Sequential(
            nn.Linear(skill_dim + style_dim, 128),
            nn.SiLU(),
            nn.Linear(128, 128),
            nn.SiLU(),
        )
        self.style_classifier = nn.Sequential(
            nn.Linear(pooled_dim + skill_dim, 64),
            nn.SiLU(),
            nn.Linear(64, num_personalities),
        )
        self.time_head = DecisionTimeHead(pooled_dim + 128)

    def build_condition(self, skill_emb: torch.Tensor, style_ids: torch.Tensor) -> torch.Tensor:
        style_emb = self.style_embeddings(style_ids)
        return self.cond_proj(torch.cat([skill_emb, style_emb], dim=-1))

    def predict_style_logits(self, pooled_board: torch.Tensor, skill_emb: torch.Tensor) -> torch.Tensor:
        return self.style_classifier(torch.cat([pooled_board, skill_emb], dim=-1))

    def predict_decision_time(self, pooled_board: torch.Tensor, cond_emb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.time_head(torch.cat([pooled_board, cond_emb], dim=-1))


class PolicyNetwork(nn.Module):
    """Spatial 73-plane per-square policy head yielding (B, 4672) logits."""

    def __init__(self, in_channels: int = 96, cond_dim: int = 128):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, bias=False)
        self.norm1 = nn.GroupNorm(8, in_channels)
        self.film = nn.Linear(cond_dim, in_channels * 2)
        self.conv_out = nn.Conv2d(in_channels, NUM_MOVE_PLANES, kernel_size=1)

    def forward(self, spatial: torch.Tensor, cond_emb: torch.Tensor) -> torch.Tensor:
        h = self.norm1(self.conv1(spatial))
        gamma, beta = self.film(cond_emb).chunk(2, dim=-1)
        h = F.silu(h * (1.0 + gamma[:, :, None, None]) + beta[:, :, None, None])
        planes = self.conv_out(h)  # (B, 73, 8, 8)
        # Permute to (B, 8[rank], 8[file], 73) so flat index = from_sq * 73 + plane
        return planes.permute(0, 2, 3, 1).reshape(spatial.size(0), POLICY_SIZE)


class ValueNetwork(nn.Module):
    """Win / Draw / Loss 3-class value head conditioned on board and skill."""

    def __init__(self, in_channels: int = 96, cond_dim: int = 128):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, 32, kernel_size=1, bias=False)
        self.norm = nn.GroupNorm(4, 32)
        self.fc = nn.Sequential(
            nn.Linear(32 * 64 + cond_dim, 128),
            nn.SiLU(),
            nn.Linear(128, 3),
        )

    def forward(self, spatial: torch.Tensor, cond_emb: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.norm(self.conv(spatial))).flatten(1)
        return self.fc(torch.cat([h, cond_emb], dim=-1))


class FiLMSEResBlock(nn.Module):
    """Squeeze-and-Excitation Residual Block with FiLM skill/personality modulation."""

    def __init__(self, channels: int, cond_dim: int = 128, reduction: int = 8):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.norm1 = nn.GroupNorm(8, channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.norm2 = nn.GroupNorm(8, channels)
        self.film = nn.Linear(cond_dim, channels * 2)
        self.se = nn.Sequential(
            nn.Linear(channels, max(8, channels // reduction)),
            nn.SiLU(),
            nn.Linear(max(8, channels // reduction), channels),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor, cond_emb: torch.Tensor) -> torch.Tensor:
        residual = x
        h = F.silu(self.norm1(self.conv1(x)))
        h = self.norm2(self.conv2(h))
        gamma, beta = self.film(cond_emb).chunk(2, dim=-1)
        h = h * (1.0 + gamma[:, :, None, None]) + beta[:, :, None, None]
        # Squeeze & excitation
        pooled = h.mean(dim=(2, 3))
        scale = self.se(pooled)[:, :, None, None]
        return F.silu(residual + h * scale)


class TransformerBlock(nn.Module):
    """Pre-Norm Transformer encoder block compatible with CPU & Apple MPS."""

    def __init__(self, d_model: int, n_heads: int, mlp_ratio: float = 2.5, dropout: float = 0.05):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        hidden = int(d_model * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        nx = self.norm1(x)
        attn_out, _ = self.attn(nx, nx, nx, need_weights=False)
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return x
