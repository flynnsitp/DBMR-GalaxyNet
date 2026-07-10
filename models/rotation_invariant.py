from __future__ import annotations

import math
from typing import List, Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import MLP, make_2d_norm, make_activation, pool_spatial_feature


def _resolve_orientation_operator(implementation: str):
    impl = str(implementation).strip().lower()
    if impl == "escnn":
        return _EscnnOrientationOperator
    if impl in {"manual", "custom"}:
        return _ManualOrientationOperator
    raise ValueError(
        f"Unsupported rotation implementation: {implementation}. Use 'escnn' or 'manual'"
    )


class _ManualOrientationOperator(nn.Module):
    """Shared-conv orientation pooling implemented with explicit image rotations."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        num_angles: int = 8,
        kernel_size: int = 3,
    ):
        super().__init__()

        if int(num_angles) <= 0:
            raise ValueError(f"num_angles must be > 0, got {num_angles}")
        if int(kernel_size) <= 0 or int(kernel_size) % 2 == 0:
            raise ValueError(f"kernel_size must be a positive odd integer, got {kernel_size}")

        self._out_channels = int(out_channels)
        self.num_angles = int(num_angles)
        self.kernel_size = int(kernel_size)
        self.shared_conv = nn.Conv2d(
            int(in_channels),
            self._out_channels,
            kernel_size=self.kernel_size,
            padding=self.kernel_size // 2,
            bias=True,
        )
        self.angles_deg = [
            360.0 * float(i) / float(self.num_angles) for i in range(self.num_angles)
        ]

    @property
    def out_channels(self) -> int:
        return self._out_channels

    @staticmethod
    def _rotate_feature_map(x: torch.Tensor, angle_deg: float) -> torch.Tensor:
        if x.ndim != 4:
            raise ValueError(f"Expected [B,C,H,W] feature map, got shape {tuple(x.shape)}")

        angle_rad = math.radians(float(angle_deg))
        cos_a = math.cos(angle_rad)
        sin_a = math.sin(angle_rad)

        batch = int(x.shape[0])
        theta = x.new_zeros((batch, 2, 3))
        theta[:, 0, 0] = cos_a
        theta[:, 0, 1] = -sin_a
        theta[:, 1, 0] = sin_a
        theta[:, 1, 1] = cos_a

        grid = F.affine_grid(theta, size=x.shape, align_corners=False)
        return F.grid_sample(
            x,
            grid,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=False,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        responses: List[torch.Tensor] = []
        for angle_deg in self.angles_deg:
            x_rot = self._rotate_feature_map(x, angle_deg)
            y_rot = self.shared_conv(x_rot)
            y = self._rotate_feature_map(y_rot, -float(angle_deg))
            responses.append(y)

        stacked = torch.stack(responses, dim=2)
        return stacked.max(dim=2).values


class _EscnnOrientationOperator(nn.Module):
    """Orientation pooling implemented with escnn cyclic or dihedral equivariant convolution."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        num_angles: int = 8,
        group: str = "cyclic",
        kernel_size: int = 3,
    ):
        super().__init__()

        if int(num_angles) <= 0:
            raise ValueError(f"num_angles must be > 0, got {num_angles}")
        if int(kernel_size) <= 0 or int(kernel_size) % 2 == 0:
            raise ValueError(f"kernel_size must be a positive odd integer, got {kernel_size}")

        try:
            from escnn import gspaces  # type: ignore[import-not-found]
            from escnn import nn as escnn_nn  # type: ignore[import-not-found]
        except Exception as e:  # pragma: no cover
            raise ImportError(
                "MODEL.ROTATION.IMPLEMENTATION='escnn' requires the 'escnn' package. "
                "Install it with: pip install escnn"
            ) from e

        self._escnn_nn = escnn_nn
        self.num_angles = int(num_angles)
        self._out_channels = int(out_channels)
        self.group = str(group).strip().lower()

        if self.group == "cyclic":
            self.gspace = gspaces.rot2dOnR2(N=self.num_angles)
        elif self.group == "dihedral":
            self.gspace = gspaces.flipRot2dOnR2(N=self.num_angles)
        else:
            raise ValueError(f"Unsupported rotation group: {group}. Use 'cyclic' or 'dihedral'")
        self.group_order = int(self.gspace.fibergroup.order())
        self.in_type = escnn_nn.FieldType(
            self.gspace,
            [self.gspace.trivial_repr] * int(in_channels),
        )
        self.out_type = escnn_nn.FieldType(
            self.gspace,
            [self.gspace.regular_repr] * self._out_channels,
        )
        self.conv = escnn_nn.R2Conv(
            self.in_type,
            self.out_type,
            kernel_size=int(kernel_size),
            padding=int(kernel_size) // 2,
            bias=False,
        )

    @property
    def out_channels(self) -> int:
        return self._out_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4:
            raise ValueError(f"Expected [B,C,H,W] feature map, got shape {tuple(x.shape)}")

        y = self.conv(self._escnn_nn.GeometricTensor(x, self.in_type)).tensor
        b, c_total, h, w = y.shape
        expected_channels = self._out_channels * self.group_order
        if int(c_total) != int(expected_channels):
            raise RuntimeError(
                f"Unexpected escnn output channels: got {c_total}, expected {expected_channels}"
            )

        y = y.reshape(int(b), self._out_channels, self.group_order, int(h), int(w))
        return y.max(dim=2).values


class MultiScaleOrientationAdapter(nn.Module):
    """Apply orientation-equivariant transforms to selected backbone feature maps.

    Input/output are mappings like {"C2": tensor, "C3": tensor, "C4": tensor}.
    Selected levels are transformed before downstream FPN consumes them.
    """

    def __init__(
        self,
        *,
        feature_names: Sequence[str],
        in_channels: Mapping[str, int],
        out_channels: int = 256,
        implementation: str = "escnn",
        group: str = "cyclic",
        num_angles: int = 8,
        kernel_size: int = 3,
        norm: str = "ln",
        norm_groups: int = 32,
        activation: str = "gelu",
        apply_orientation: bool = True,
    ):
        super().__init__()

        self.feature_names = [str(name) for name in feature_names]
        if len(self.feature_names) == 0:
            raise ValueError("feature_names must not be empty")

        self.apply_orientation = bool(apply_orientation)
        self._input_channels = {str(name): int(ch) for name, ch in in_channels.items()}
        missing = [name for name in self.feature_names if name not in self._input_channels]
        if missing:
            raise ValueError(f"Missing input channel definitions for: {missing}")

        self.implementation = str(implementation).strip().lower()
        self.group = str(group).strip().lower()
        self._out_channels = dict(self._input_channels)
        self.post_blocks = nn.ModuleDict()

        if self.apply_orientation:
            operator_cls = _resolve_orientation_operator(self.implementation)
            if self.implementation == "escnn":
                self.operators = nn.ModuleDict(
                    {
                        name: _EscnnOrientationOperator(
                            self._input_channels[name],
                            int(out_channels),
                            num_angles=int(num_angles),
                            group=self.group,
                            kernel_size=int(kernel_size),
                        )
                        for name in self.feature_names
                    }
                )
            else:
                self.operators = nn.ModuleDict(
                    {
                        name: operator_cls(
                            self._input_channels[name],
                            int(out_channels),
                            num_angles=int(num_angles),
                            kernel_size=int(kernel_size),
                        )
                        for name in self.feature_names
                    }
                )
            for name in self.feature_names:
                self._out_channels[name] = int(out_channels)
                self.post_blocks[name] = nn.Sequential(
                    make_2d_norm(norm, int(out_channels), num_groups=int(norm_groups)),
                    make_activation(activation),
                )
        else:
            self.operators = nn.ModuleDict()

    @property
    def out_channels(self) -> dict[str, int]:
        return dict(self._out_channels)

    def forward(self, features: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        if not isinstance(features, Mapping):
            raise ValueError("MultiScaleOrientationAdapter expects a mapping of named feature maps")

        outputs: dict[str, torch.Tensor] = {}
        for name, feat in features.items():
            key = str(name)
            if key in self.operators:
                outputs[key] = self.post_blocks[key](self.operators[key](feat))
            else:
                outputs[key] = feat

        for name in self.feature_names:
            if name not in outputs:
                raise ValueError(f"Selected feature '{name}' not found for rotation adaptation")

        return outputs


class OrientationPoolingBranch(nn.Module):
    """Apply orientation pooling to selected FPN features and GAP to vectors.

    For each selected feature level, this branch produces:
      feature_map -> orientation pooling max_theta -> [B, C, H, W] -> GAP -> [B, C]

    Outputs from multiple selected levels are concatenated.
    """

    def __init__(
        self,
        *,
        feature_names: Sequence[str],
        in_channels: int = 256,
        out_channels: int = 256,
        implementation: str = "escnn",
        num_angles: int = 8,
        kernel_size: int = 3,
        apply_orientation: bool = True,
        mlp_dims: Sequence[int] = (256,),
        mlp_dropout: Sequence[float] | None = None,
        activation: str = "gelu",
        pool_mode: str = "avgmax",
    ):
        super().__init__()

        self.feature_names = [str(name) for name in feature_names]
        if len(self.feature_names) == 0:
            raise ValueError("feature_names must not be empty")
        self.apply_orientation = bool(apply_orientation)
        self.pool_mode = str(pool_mode).strip().lower()
        if self.pool_mode not in {"avg", "avgmax"}:
            raise ValueError(f"Unsupported pool_mode: {pool_mode}")

        impl = str(implementation).strip().lower()
        self.implementation = impl
        if self.apply_orientation:
            operator_cls = _resolve_orientation_operator(impl)

            self.operator: nn.Module | None = operator_cls(
                int(in_channels),
                int(out_channels),
                num_angles=int(num_angles),
                kernel_size=int(kernel_size),
            )
            pooled_channels = int(getattr(self.operator, "out_channels"))
        else:
            self.operator = None
            pooled_channels = int(in_channels)

        pooled_channels = pooled_channels * (2 if self.pool_mode == "avgmax" else 1)
        self.concat_dim = pooled_channels * len(self.feature_names)
        self.projector = MLP(
            in_dim=self.concat_dim,
            hidden_dims=list(mlp_dims),
            dropout=mlp_dropout,
            activation=activation,
        )

    @property
    def out_channels(self) -> int:
        if self.operator is not None:
            return int(getattr(self.operator, "out_channels"))
        return self.concat_dim // max(1, len(self.feature_names))

    @property
    def out_dim(self) -> int:
        return int(getattr(self.projector, "out_dim", self.concat_dim))

    def forward(self, features: Mapping[str, torch.Tensor]) -> torch.Tensor:
        if not isinstance(features, Mapping):
            raise ValueError("OrientationPoolingBranch expects a mapping of named feature maps")

        pooled_vectors: List[torch.Tensor] = []
        for name in self.feature_names:
            if name not in features:
                raise ValueError(f"Selected feature '{name}' not found for rotation pooling")

            if self.operator is None:
                oriented = features[name]
            else:
                oriented = self.operator(features[name])
            pooled_vectors.append(pool_spatial_feature(oriented, source=name, mode=self.pool_mode))

        merged = pooled_vectors[0] if len(pooled_vectors) == 1 else torch.cat(pooled_vectors, dim=1)
        return self.projector(merged)
