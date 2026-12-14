"""Weight-space variation operators: relative gaussian mutation and aligned per-tensor crossover.

Mutation: for every floating-point tensor W, W' = W + N(0, 1) * std(W) * weight_noise_std * strength.
Scaling by the tensor's own std makes the perturbation *relative* (a 1% nudge for every layer,
whatever its scale). Normalisation parameters (LayerNorm / GroupNorm affine terms) are skipped and
embeddings / positional / [CLS] tokens are shrunk (x0.1): they are fragile and noise there mostly
destroys information. Tensors with zero spread (e.g. freshly initialised biases) are skipped.

Crossover: only between parents whose `ModelSpec`s are equal AND whose state dicts have identical
keys and shapes (aligned tensors). Each tensor is taken whole from one parent (uniform per-tensor
choice). Weights are never averaged: averaging networks that are not in a shared basin destroys
both.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import torch

from chess_ml.nn.checkpoint import ModelSpec

SKIP_PATTERNS = ("norm",)                                     # LayerNorm / GroupNorm weights & biases
SHRINK_PATTERNS = ("embed", "cls_token", "pos_embed")          # embeddings & learned tokens
SHRINK_FACTOR = 0.1


class CrossoverError(ValueError):
    """Raised when two parents are not aligned (different spec, keys or shapes)."""


@dataclass
class WeightMutationReport:
    relative_std: float          # weight_noise_std * strength actually applied (unshrunk tensors)
    tensors_perturbed: int
    tensors_shrunk: int
    tensors_skipped: int
    mean_relative_change: float  # mean over perturbed tensors of ||dW|| / ||W||

    def describe(self) -> str:
        return (f"gaussian noise rel_std={self.relative_std:.4g} on {self.tensors_perturbed} tensors "
                f"({self.tensors_shrunk} shrunk x{SHRINK_FACTOR}, {self.tensors_skipped} skipped); "
                f"mean |dW|/|W|={self.mean_relative_change:.4g}")


def _category(name: str) -> str:
    low = name.lower()
    if any(p in low for p in SKIP_PATTERNS):
        return "skip"
    if any(p in low for p in SHRINK_PATTERNS):
        return "shrink"
    return "full"


@torch.no_grad()
def mutate_weights(state: Mapping[str, torch.Tensor], weight_noise_std: float, strength: float,
                   generator: torch.Generator) -> tuple[dict[str, torch.Tensor], WeightMutationReport]:
    """Return a new state dict with relative gaussian noise (inputs are not modified)."""
    rel = float(weight_noise_std) * float(np.clip(strength, 0.0, 1.0))
    out: dict[str, torch.Tensor] = {}
    perturbed = shrunk = skipped = 0
    changes: list[float] = []
    for name, t in state.items():
        if not torch.is_floating_point(t) or t.numel() < 2 or rel <= 0:
            out[name] = t.clone()
            skipped += 1 if torch.is_floating_point(t) else 0
            continue
        cat = _category(name)
        std = float(t.float().std())
        if cat == "skip" or std <= 1e-12:
            out[name] = t.clone()
            skipped += 1
            continue
        scale = rel * std * (SHRINK_FACTOR if cat == "shrink" else 1.0)
        noise = torch.randn(t.shape, generator=generator, dtype=torch.float32) * scale
        new = (t.float() + noise).to(t.dtype)
        out[name] = new
        if cat == "shrink":
            shrunk += 1
        else:
            perturbed += 1
            denom = float(t.float().norm())
            if denom > 0:
                changes.append(float((new.float() - t.float()).norm()) / denom)
    return out, WeightMutationReport(rel, perturbed, shrunk, skipped, float(np.mean(changes)) if changes else 0.0)


def check_aligned(spec_a: ModelSpec, state_a: Mapping[str, torch.Tensor], spec_b: ModelSpec,
                  state_b: Mapping[str, torch.Tensor]) -> None:
    if spec_a != spec_b:
        raise CrossoverError(f"model specs differ: {spec_a} vs {spec_b}")
    if set(state_a) != set(state_b):
        raise CrossoverError("state dict keys differ")
    for k in state_a:
        if tuple(state_a[k].shape) != tuple(state_b[k].shape) or state_a[k].dtype != state_b[k].dtype:
            raise CrossoverError(f"tensor {k!r} not aligned: {tuple(state_a[k].shape)} vs {tuple(state_b[k].shape)}")


@torch.no_grad()
def crossover_weights(spec_a: ModelSpec, state_a: Mapping[str, torch.Tensor], spec_b: ModelSpec,
                      state_b: Mapping[str, torch.Tensor], rng: np.random.Generator,
                      p_from_a: float = 0.5) -> tuple[dict[str, torch.Tensor], float]:
    """Uniform per-tensor crossover. Returns (child state, fraction of parameters taken from A).
    Raises CrossoverError if the parents are not aligned."""
    check_aligned(spec_a, state_a, spec_b, state_b)
    child: dict[str, torch.Tensor] = {}
    from_a = total = 0
    for k in state_a:
        take_a = bool(rng.random() < p_from_a)
        src = state_a[k] if take_a else state_b[k]
        child[k] = src.clone()
        n = state_a[k].numel()
        total += n
        from_a += n if take_a else 0
    return child, from_a / max(1, total)
