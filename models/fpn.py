from __future__ import annotations

import math
from typing import Dict, Mapping

import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import make_2d_norm, make_activation


def _resolve_group_count(num_channels: int, requested_groups: int) -> int:
    groups = max(1, int(requested_groups))
    if int(num_channels) % groups == 0:
        return groups
    return math.gcd(int(num_channels), groups) or 1


class _RefineBlock(nn.Module):
    def __init__(
        self,
        channels: int,
        *,
        norm: str = "ln",
        norm_groups: int = 32,
        activation: str = "gelu",
    ):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(int(channels), int(channels), kernel_size=3, stride=1, padding=1, bias=False),
            make_2d_norm(norm, int(channels), num_groups=int(norm_groups)),
            make_activation(activation),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class FeaturePyramidNetwork(nn.Module):
    """Standard top-down FPN with lateral projection and 3x3 refinement.

    Expected inputs:
      - C2: [B, C2, H/8,  W/8]
      - C3: [B, C3, H/16, W/16]
      - C4: [B, C4, H/32, W/32]

    Outputs:
      - P2/P3/P4 with unified channel dimension.
    """

    REQUIRED_INPUTS = ("C2", "C3", "C4")
    OUTPUTS = ("P2", "P3", "P4")

    def __init__(
        self,
        in_channels: Mapping[str, int],
        out_channels: int = 256,
        *,
        norm: str = "ln",
        norm_groups: int = 32,
        activation: str = "gelu",
        upsample_mode: str = "nearest",
    ):
        super().__init__()

        missing = [name for name in self.REQUIRED_INPUTS if name not in in_channels]
        if missing:
            raise ValueError(f"FPN missing input channels for: {missing}")

        self._out_channels = int(out_channels)
        if self._out_channels <= 0:
            raise ValueError(f"out_channels must be > 0, got {out_channels}")

        self.upsample_mode = str(upsample_mode).strip().lower()
        if self.upsample_mode not in {"nearest", "bilinear"}:
            raise ValueError(
                f"Unsupported FPN upsample_mode: {upsample_mode}. Use 'nearest' or 'bilinear'"
            )

        self.lateral_c2 = nn.Conv2d(
            int(in_channels["C2"]), self._out_channels, kernel_size=1, bias=False
        )
        self.lateral_c3 = nn.Conv2d(
            int(in_channels["C3"]), self._out_channels, kernel_size=1, bias=False
        )
        self.lateral_c4 = nn.Conv2d(
            int(in_channels["C4"]), self._out_channels, kernel_size=1, bias=False
        )

        self.lateral_norm_c2 = make_2d_norm(norm, self._out_channels, num_groups=int(norm_groups))
        self.lateral_norm_c3 = make_2d_norm(norm, self._out_channels, num_groups=int(norm_groups))
        self.lateral_norm_c4 = make_2d_norm(norm, self._out_channels, num_groups=int(norm_groups))

        self.refine_p2 = _RefineBlock(
            self._out_channels,
            norm=norm,
            norm_groups=int(norm_groups),
            activation=activation,
        )
        self.refine_p3 = _RefineBlock(
            self._out_channels,
            norm=norm,
            norm_groups=int(norm_groups),
            activation=activation,
        )
        self.refine_p4 = _RefineBlock(
            self._out_channels,
            norm=norm,
            norm_groups=int(norm_groups),
            activation=activation,
        )

    def _upsample(self, x: torch.Tensor, *, size: torch.Size) -> torch.Tensor:
        if self.upsample_mode == "nearest":
            return F.interpolate(x, size=size, mode="nearest")
        return F.interpolate(x, size=size, mode="bilinear", align_corners=False)

    @property
    def out_channels(self) -> int:
        return self._out_channels

    def forward(self, features: Mapping[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        missing = [name for name in self.REQUIRED_INPUTS if name not in features]
        if missing:
            raise ValueError(f"FPN missing input features: {missing}")

        c2 = features["C2"]
        c3 = features["C3"]
        c4 = features["C4"]

        p4_inner = self.lateral_norm_c4(self.lateral_c4(c4))
        p3_inner = self.lateral_norm_c3(self.lateral_c3(c3)) + self._upsample(
            p4_inner, size=c3.shape[-2:]
        )
        p2_inner = self.lateral_norm_c2(self.lateral_c2(c2)) + self._upsample(
            p3_inner, size=c2.shape[-2:]
        )

        p4 = self.refine_p4(p4_inner)
        p3 = self.refine_p3(p3_inner)
        p2 = self.refine_p2(p2_inner)

        return {
            "P2": p2,
            "P3": p3,
            "P4": p4,
        }
