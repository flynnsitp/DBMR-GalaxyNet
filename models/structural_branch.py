from __future__ import annotations

from typing import List, Mapping, Sequence

import torch
import torch.nn as nn

from .common import MLP, make_1d_norm, pool_spatial_feature


class StructuralBranch(nn.Module):
    """Use shared predictor features for auxiliary regression and classification fusion."""

    def __init__(
        self,
        *,
        feature_names: Sequence[str],
        in_channels: int = 256,
        num_targets: int = 14,
        predictor_dims: Sequence[int] = (256, 128),
        dropout: Sequence[float] | None = None,
        activation: str = "gelu",
        norm: str = "ln",
        norm_groups: int = 32,
        pool_mode: str = "avgmax",
    ):
        super().__init__()

        self.feature_names = [str(name) for name in feature_names]
        if len(self.feature_names) == 0:
            raise ValueError("feature_names must not be empty")

        self.num_targets = int(num_targets)
        if self.num_targets <= 0:
            raise ValueError(f"num_targets must be > 0, got {num_targets}")
        self.pool_mode = str(pool_mode).strip().lower()
        if self.pool_mode not in {"avg", "avgmax"}:
            raise ValueError(f"Unsupported pool_mode: {pool_mode}")

        pooled_channels = int(in_channels) * (2 if self.pool_mode == "avgmax" else 1)
        self.pooled_dim = pooled_channels * len(self.feature_names)
        self.pre_norm = make_1d_norm(norm, self.pooled_dim, num_groups=int(norm_groups))
        self.predictor_backbone = MLP(
            in_dim=self.pooled_dim,
            hidden_dims=list(predictor_dims),
            dropout=dropout,
            activation=activation,
        )
        self.regressor = nn.Linear(int(self.predictor_backbone.out_dim), self.num_targets)

    @property
    def out_dim(self) -> int:
        return int(getattr(self.predictor_backbone, "out_dim"))

    def forward(self, features: Mapping[str, torch.Tensor]) -> Mapping[str, torch.Tensor]:
        if not isinstance(features, Mapping):
            raise ValueError("StructuralBranch expects a mapping of named feature maps")

        pooled_parts: List[torch.Tensor] = []
        for name in self.feature_names:
            if name not in features:
                raise ValueError(f"Selected feature '{name}' not found for structural branch")

            feat = features[name]
            pooled_parts.append(pool_spatial_feature(feat, source=name, mode=self.pool_mode))

        pooled = pooled_parts[0] if len(pooled_parts) == 1 else torch.cat(pooled_parts, dim=1)
        pooled = self.pre_norm(pooled)
        predictor_hidden = self.predictor_backbone(pooled)
        predictions = self.regressor(predictor_hidden)
        return {
            "predictions": predictions,
            "embedding": predictor_hidden,
            "pooled_features": pooled,
        }
