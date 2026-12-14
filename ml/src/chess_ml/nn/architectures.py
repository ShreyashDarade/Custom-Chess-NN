"""Skill- and personality-conditioned chess networks (Maia-style human move prediction).

Three interchangeable architectures share one output contract (`forward_dict`):
  * ChessSEResNet      - SE-ResNet trunk with FiLM conditioning (Maia / AlphaZero lineage)
  * ChessTransformer   - 64 square tokens + [CLS], [SKILL], [COND] tokens (skill-conditioned attention)
  * ChessHybridNet     - residual tactical stem + global attention + FiLM fusion

Attribute names are part of the checkpoint format (state_dict keys): do not rename them.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from chess_ml.core.board_encoding import CONTEXT_DIM, NUM_BOARD_CHANNELS
from chess_ml.core.profiles import NUM_PERSONALITIES

from chess_ml.nn.layers import (
    FiLMSEResBlock,
    HumanBehaviorModel,
    PolicyNetwork,
    PositionEncoder,
    SkillEstimator,
    TransformerBlock,
    ValueNetwork,
)


class BaseChessNet(nn.Module):
    """Unified output interface across ResNet, Transformer, and Hybrid architectures."""

    architecture_name: str = "base"

    def forward_dict(
        self,
        boards: torch.Tensor,
        contexts: torch.Tensor,
        style_ids: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        raise NotImplementedError


class ChessSEResNet(BaseChessNet):
    """Maia / AlphaZero-inspired Squeeze-and-Excitation ResNet with FiLM skill/style conditioning."""

    architecture_name = "resnet"

    def __init__(self, channels: int = 96, num_blocks: int = 5):
        super().__init__()
        self.position_encoder = PositionEncoder(NUM_BOARD_CHANNELS, channels)
        self.skill_estimator = SkillEstimator(CONTEXT_DIM, embed_dim=64, feat_dim=channels)
        self.behavior_model = HumanBehaviorModel(
            num_personalities=NUM_PERSONALITIES, style_dim=48, skill_dim=64, pooled_dim=channels
        )
        self.blocks = nn.ModuleList([FiLMSEResBlock(channels, cond_dim=128) for _ in range(num_blocks)])
        self.policy_network = PolicyNetwork(channels, cond_dim=128)
        self.value_network = ValueNetwork(channels, cond_dim=128)

    def forward_dict(
        self,
        boards: torch.Tensor,
        contexts: torch.Tensor,
        style_ids: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        skill_emb = self.skill_estimator.encode(contexts)
        cond_emb = self.behavior_model.build_condition(skill_emb, style_ids)
        spatial = self.position_encoder(boards)
        for blk in self.blocks:
            spatial = blk(spatial, cond_emb)
        pooled = spatial.mean(dim=(2, 3))

        policy_logits = self.policy_network(spatial, cond_emb)
        value_logits = self.value_network(spatial, cond_emb)
        elo_pred = self.skill_estimator.estimate_elo_norm(pooled, skill_emb)
        style_logits = self.behavior_model.predict_style_logits(pooled, skill_emb)
        time_mu, time_log_sigma = self.behavior_model.predict_decision_time(pooled, cond_emb)
        return {
            "policy_logits": policy_logits,
            "value_logits": value_logits,
            "elo_pred": elo_pred,
            "style_logits": style_logits,
            "time_mu": time_mu,
            "time_log_sigma": time_log_sigma,
        }


class ChessTransformer(BaseChessNet):
    """Square-token Transformer over 64 squares + [CLS], [SKILL], [STYLE] conditioning tokens."""

    architecture_name = "transformer"

    def __init__(self, d_model: int = 112, num_layers: int = 4, n_heads: int = 4):
        super().__init__()
        self.position_encoder = PositionEncoder(NUM_BOARD_CHANNELS, d_model)
        self.skill_estimator = SkillEstimator(CONTEXT_DIM, embed_dim=64, feat_dim=d_model)
        self.behavior_model = HumanBehaviorModel(
            num_personalities=NUM_PERSONALITIES, style_dim=48, skill_dim=64, pooled_dim=d_model
        )
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.cond_to_token = nn.Linear(128, d_model)
        self.skill_to_token = nn.Linear(64, d_model)
        self.blocks = nn.ModuleList([TransformerBlock(d_model, n_heads) for _ in range(num_layers)])
        self.norm_out = nn.LayerNorm(d_model)
        self.policy_network = PolicyNetwork(d_model, cond_dim=128)
        self.value_network = ValueNetwork(d_model, cond_dim=128)

    def forward_dict(
        self,
        boards: torch.Tensor,
        contexts: torch.Tensor,
        style_ids: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        bsz = boards.size(0)
        skill_emb = self.skill_estimator.encode(contexts)
        cond_emb = self.behavior_model.build_condition(skill_emb, style_ids)

        spatial = self.position_encoder(boards)  # (B, D, 8, 8)
        # Flatten (B, D, 8, 8) -> (B, 64, D) with rank*8+file order
        sq_tokens = spatial.permute(0, 2, 3, 1).reshape(bsz, 64, -1)
        cls_tok = self.cls_token.expand(bsz, -1, -1)
        sk_tok = self.skill_to_token(skill_emb).unsqueeze(1)
        cd_tok = self.cond_to_token(cond_emb).unsqueeze(1)

        tokens = torch.cat([cls_tok, sk_tok, cd_tok, sq_tokens], dim=1)  # (B, 67, D)
        for blk in self.blocks:
            tokens = blk(tokens)
        tokens = self.norm_out(tokens)

        cls_out = tokens[:, 0, :]
        sq_out = tokens[:, 3:, :].reshape(bsz, 8, 8, -1).permute(0, 3, 1, 2)  # (B, D, 8, 8)

        policy_logits = self.policy_network(sq_out, cond_emb)
        value_logits = self.value_network(sq_out, cond_emb)
        elo_pred = self.skill_estimator.estimate_elo_norm(cls_out, skill_emb)
        style_logits = self.behavior_model.predict_style_logits(cls_out, skill_emb)
        time_mu, time_log_sigma = self.behavior_model.predict_decision_time(cls_out, cond_emb)
        return {
            "policy_logits": policy_logits,
            "value_logits": value_logits,
            "elo_pred": elo_pred,
            "style_logits": style_logits,
            "time_mu": time_mu,
            "time_log_sigma": time_log_sigma,
        }


class ChessHybridNet(BaseChessNet):
    """Hybrid Conv-Transformer: SE-ResNet local tactical stem + Transformer global attention + FiLM."""

    architecture_name = "hybrid"

    def __init__(self, channels: int = 96, res_blocks: int = 2, attn_layers: int = 3, n_heads: int = 4):
        super().__init__()
        self.position_encoder = PositionEncoder(NUM_BOARD_CHANNELS, channels)
        self.skill_estimator = SkillEstimator(CONTEXT_DIM, embed_dim=64, feat_dim=channels)
        self.behavior_model = HumanBehaviorModel(
            num_personalities=NUM_PERSONALITIES, style_dim=48, skill_dim=64, pooled_dim=channels
        )
        self.res_stem = nn.ModuleList([FiLMSEResBlock(channels, cond_dim=128) for _ in range(res_blocks)])
        self.cond_token_proj = nn.Linear(128, channels)
        self.attn_blocks = nn.ModuleList([TransformerBlock(channels, n_heads) for _ in range(attn_layers)])
        self.norm_attn = nn.LayerNorm(channels)
        self.fuse_conv = FiLMSEResBlock(channels, cond_dim=128)
        self.policy_network = PolicyNetwork(channels, cond_dim=128)
        self.value_network = ValueNetwork(channels, cond_dim=128)

    def forward_dict(
        self,
        boards: torch.Tensor,
        contexts: torch.Tensor,
        style_ids: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        bsz = boards.size(0)
        skill_emb = self.skill_estimator.encode(contexts)
        cond_emb = self.behavior_model.build_condition(skill_emb, style_ids)

        local = self.position_encoder(boards)
        for blk in self.res_stem:
            local = blk(local, cond_emb)

        sq_tokens = local.permute(0, 2, 3, 1).reshape(bsz, 64, -1)
        cond_tok = self.cond_token_proj(cond_emb).unsqueeze(1)
        tokens = torch.cat([cond_tok, sq_tokens], dim=1)
        for blk in self.attn_blocks:
            tokens = blk(tokens)
        tokens = self.norm_attn(tokens)

        global_spatial = tokens[:, 1:, :].reshape(bsz, 8, 8, -1).permute(0, 3, 1, 2)
        fused = self.fuse_conv(local + global_spatial, cond_emb)
        pooled = fused.mean(dim=(2, 3))

        policy_logits = self.policy_network(fused, cond_emb)
        value_logits = self.value_network(fused, cond_emb)
        elo_pred = self.skill_estimator.estimate_elo_norm(pooled, skill_emb)
        style_logits = self.behavior_model.predict_style_logits(pooled, skill_emb)
        time_mu, time_log_sigma = self.behavior_model.predict_decision_time(pooled, cond_emb)
        return {
            "policy_logits": policy_logits,
            "value_logits": value_logits,
            "elo_pred": elo_pred,
            "style_logits": style_logits,
            "time_mu": time_mu,
            "time_log_sigma": time_log_sigma,
        }


def build_chess_model(architecture: str = "hybrid", compact: bool = False) -> BaseChessNet:
    """Instantiate one of the three benchmarked chess neural architectures."""
    arch = architecture.lower().strip()
    if arch == "resnet":
        return ChessSEResNet(channels=64 if compact else 96, num_blocks=3 if compact else 5)
    if arch == "transformer":
        return ChessTransformer(d_model=80 if compact else 112, num_layers=3 if compact else 4, n_heads=4)
    if arch == "hybrid":
        return ChessHybridNet(
            channels=64 if compact else 96,
            res_blocks=2,
            attn_layers=2 if compact else 3,
            n_heads=4,
        )
    raise ValueError(f"Unknown chess architecture: {architecture}. Expected resnet, transformer, or hybrid.")


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
