from __future__ import annotations

import math
from typing import List, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


def as_float_list(x, default: Optional[List[float]] = None) -> List[float]:
    if x is None:
        return default or []
    if isinstance(x, (list, tuple)):
        return [float(v) for v in x]
    return [float(x)]


class LayerNorm2d(nn.Module):
    def __init__(self, num_channels: int, eps: float = 1e-6):
        super().__init__()
        self.num_channels = int(num_channels)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(self.num_channels))
        self.bias = nn.Parameter(torch.zeros(self.num_channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4:
            raise ValueError(f"LayerNorm2d expects [B,C,H,W], got shape {tuple(x.shape)}")
        x = x.permute(0, 2, 3, 1)
        x = F.layer_norm(x, (self.num_channels,), self.weight, self.bias, self.eps)
        return x.permute(0, 3, 1, 2)


class GroupNorm1d(nn.Module):
    def __init__(self, num_features: int, num_groups: int = 32):
        super().__init__()
        channels = int(num_features)
        groups = max(1, int(num_groups))
        if channels % groups != 0:
            groups = max(1, math.gcd(channels, groups))
        self.norm = nn.GroupNorm(groups, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 2:
            raise ValueError(f"GroupNorm1d expects [B,C], got shape {tuple(x.shape)}")
        return self.norm(x.unsqueeze(-1)).squeeze(-1)


def make_activation(name: str) -> nn.Module:
    act = str(name).strip().lower()
    if act in {"", "none", "identity"}:
        return nn.Identity()
    if act == "relu":
        return nn.ReLU(inplace=True)
    if act == "relu6":
        return nn.ReLU6(inplace=True)
    if act == "gelu":
        return nn.GELU()
    if act in {"gelu_tanh", "gelu-tanh"}:
        return nn.GELU(approximate="tanh")
    if act in {"silu", "swish"}:
        return nn.SiLU(inplace=True)
    if act in {"leaky_relu", "leaky-relu", "lrelu"}:
        return nn.LeakyReLU(negative_slope=0.01, inplace=True)
    if act == "elu":
        return nn.ELU(inplace=True)
    if act == "selu":
        return nn.SELU(inplace=True)
    if act == "mish":
        return nn.Mish()
    if act in {"hardswish", "hard_swish", "hard-swish"}:
        return nn.Hardswish(inplace=True)
    if act == "tanh":
        return nn.Tanh()
    if act == "sigmoid":
        return nn.Sigmoid()
    if act == "softplus":
        return nn.Softplus()
    if act == "prelu":
        return nn.PReLU()
    raise ValueError(f"Unsupported activation: {name}")


def make_1d_norm(name: str, num_features: int, *, num_groups: int = 32) -> nn.Module:
    norm = str(name).strip().lower()
    if norm in {"", "none", "identity"}:
        return nn.Identity()
    if norm in {"ln", "layernorm", "layer_norm"}:
        return nn.LayerNorm(int(num_features))
    if norm in {"bn", "batchnorm", "batch_norm"}:
        return nn.BatchNorm1d(int(num_features))
    if norm in {"gn", "groupnorm", "group_norm"}:
        return GroupNorm1d(int(num_features), num_groups=int(num_groups))
    raise ValueError(f"Unsupported 1D norm: {name}")


def make_2d_norm(name: str, num_channels: int, *, num_groups: int = 32) -> nn.Module:
    norm = str(name).strip().lower()
    if norm in {"", "none", "identity"}:
        return nn.Identity()
    if norm in {"ln", "layernorm", "layer_norm"}:
        return LayerNorm2d(int(num_channels))
    if norm in {"bn", "batchnorm", "batch_norm"}:
        return nn.BatchNorm2d(int(num_channels))
    if norm in {"gn", "groupnorm", "group_norm"}:
        groups = max(1, int(num_groups))
        if int(num_channels) % groups != 0:
            groups = max(1, math.gcd(int(num_channels), groups))
        return nn.GroupNorm(groups, int(num_channels))
    raise ValueError(f"Unsupported 2D norm: {name}")


class MLP(nn.Module):
    def __init__(
        self,
        in_dim: int,
        hidden_dims: Sequence[int],
        dropout: Optional[Sequence[float]] = None,
        activation: str = "gelu",
    ):
        super().__init__()

        hidden_dims = [int(d) for d in hidden_dims]

        dropout_list = as_float_list(dropout)
        if len(dropout_list) == 0:
            dropout_list = [0.0] * len(hidden_dims)
        elif len(dropout_list) == 1 and len(hidden_dims) > 1:
            dropout_list = dropout_list * len(hidden_dims)
        elif len(dropout_list) < len(hidden_dims):
            dropout_list = dropout_list + [dropout_list[-1]] * (
                len(hidden_dims) - len(dropout_list)
            )

        if len(hidden_dims) == 0:
            self.net = nn.Identity()
            self.out_dim = int(in_dim)
        else:
            layers: List[nn.Module] = []
            prev = int(in_dim)
            for dim, p in zip(hidden_dims, dropout_list):
                layers.append(nn.Linear(prev, int(dim)))
                layers.append(make_activation(activation))
                if float(p) > 0:
                    layers.append(nn.Dropout(p=float(p)))
                prev = int(dim)

            self.net = nn.Sequential(*layers)
            self.out_dim = prev

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def pool_spatial_feature(
    feat: torch.Tensor,
    *,
    source: str,
    mode: str = "avgmax",
) -> torch.Tensor:
    mode_norm = str(mode).strip().lower()
    if feat.ndim == 4:
        avg = feat.mean(dim=(2, 3))
        if mode_norm == "avg":
            return avg
        if mode_norm == "avgmax":
            max_v = torch.amax(feat, dim=(2, 3))
            return torch.cat([avg, max_v], dim=1)
        raise ValueError(f"Unsupported pool mode: {mode}")
    if feat.ndim == 2:
        return feat
    raise ValueError(
        f"Expected {source} feature to be [B,C,H,W] or [B,D], got shape {tuple(feat.shape)}"
    )


class MultiScalePoolingProjector(nn.Module):
    def __init__(
        self,
        *,
        feature_names: Sequence[str],
        in_channels: int,
        mlp_dims: Sequence[int] = (128,),
        dropout: Optional[Sequence[float]] = None,
        activation: str = "gelu",
        norm: str = "ln",
        norm_groups: int = 32,
        pool_mode: str = "avgmax",
    ):
        super().__init__()

        self.feature_names = [str(name) for name in feature_names]
        if len(self.feature_names) == 0:
            raise ValueError("feature_names must not be empty")

        self.pool_mode = str(pool_mode).strip().lower()
        if self.pool_mode not in {"avg", "avgmax"}:
            raise ValueError(f"Unsupported pool_mode: {pool_mode}")

        pooled_channels = int(in_channels) * (2 if self.pool_mode == "avgmax" else 1)
        self.concat_dim = pooled_channels * len(self.feature_names)
        self.pre_norm = make_1d_norm(norm, self.concat_dim, num_groups=int(norm_groups))
        self.projector = MLP(
            in_dim=self.concat_dim,
            hidden_dims=list(mlp_dims),
            dropout=dropout,
            activation=activation,
        )

    @property
    def out_dim(self) -> int:
        return int(getattr(self.projector, "out_dim", self.concat_dim))

    def forward(self, features) -> torch.Tensor:
        pooled_parts = [
            pool_spatial_feature(features[name], source=name, mode=self.pool_mode)
            for name in self.feature_names
        ]
        merged = pooled_parts[0] if len(pooled_parts) == 1 else torch.cat(pooled_parts, dim=1)
        merged = self.pre_norm(merged)
        return self.projector(merged)
