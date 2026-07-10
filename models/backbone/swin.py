from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn


@dataclass(frozen=True)
class SwinBackboneOutput:
    feature_map: torch.Tensor


def _resolve_weights(variant: str, weights: Optional[str]):
    """Resolve torchvision Swin weights enum from a string.

    weights can be:
      - None: no pretrained weights
      - "DEFAULT": torchvision default weights
      - specific enum name like "IMAGENET1K_V1" (if available)
    """

    from torchvision.models import Swin_B_Weights, Swin_S_Weights, Swin_T_Weights

    mapping = {
        "swin_tiny": Swin_T_Weights,
        "swin_small": Swin_S_Weights,
        "swin_base": Swin_B_Weights,
    }

    if variant not in mapping:
        raise ValueError(f"Unsupported Swin variant: {variant}")

    if weights is None:
        return None

    enum_cls = mapping[variant]
    if isinstance(weights, str):
        w = weights.upper()
        if w == "DEFAULT":
            return enum_cls.DEFAULT
        if hasattr(enum_cls, w):
            return getattr(enum_cls, w)

    raise ValueError(
        f"Unknown weights '{weights}' for {variant}. "
        "Use None, 'DEFAULT', or a valid torchvision weights enum name."
    )


class SwinBackbone(nn.Module):
    """Swin Transformer backbone wrapper (torchvision).

    Uses torchvision's Swin implementation to avoid re-implementing the model.

    Forward returns the last-stage feature map (before global pooling), i.e.
    a tensor shaped [B, C, H, W].

    Notes:
      - This wrapper currently supports only the last stage output (OUT_STAGE=3)
        to keep compatibility with existing downstream rotation pooling.
    """

    def __init__(
        self,
        variant: str = "swin_tiny",
        weights: Optional[str] = "DEFAULT",
        out_stage: int = 3,
    ):
        super().__init__()

        from torchvision import models

        variant = variant.lower()
        if out_stage != 3:
            raise ValueError(f"Swin backbone currently supports out_stage=3 only, got {out_stage}")

        self.variant = variant
        self.out_stage = int(out_stage)
        w = _resolve_weights(variant, weights)

        if variant == "swin_tiny":
            self.model = models.swin_t(weights=w)
        elif variant == "swin_small":
            self.model = models.swin_s(weights=w)
        elif variant == "swin_base":
            self.model = models.swin_b(weights=w)
        else:
            raise ValueError(f"Unsupported Swin variant: {variant}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # torchvision versions may return channels-first, channels-last, or token tensors.
        features = getattr(self.model, "features", None)
        if features is None:
            raise RuntimeError("torchvision Swin model has no .features; cannot extract map")

        y = features(x)

        expected_c = self.out_channels

        if y.ndim == 4:
            if int(y.shape[1]) == int(expected_c):
                return y
            if int(y.shape[-1]) == int(expected_c):
                return y.permute(0, 3, 1, 2).contiguous()

            if y.shape[1] < y.shape[-1]:
                return y.permute(0, 3, 1, 2).contiguous()
            return y

        if y.ndim == 3:
            b, l, c = y.shape
            h_out = int(x.shape[-2]) // 32
            w_out = int(x.shape[-1]) // 32
            if h_out > 0 and w_out > 0 and int(h_out * w_out) == int(l):
                y2 = y.view(int(b), int(h_out), int(w_out), int(c))
                return y2.permute(0, 3, 1, 2).contiguous()

            side = int(round(float(l) ** 0.5))
            if side * side == int(l):
                y2 = y.view(int(b), int(side), int(side), int(c))
                return y2.permute(0, 3, 1, 2).contiguous()

            raise RuntimeError(
                f"Cannot reshape Swin features [B,L,C]={tuple(y.shape)} to [B,C,H,W]"
            )

        raise RuntimeError(f"Unexpected Swin features output shape: {tuple(y.shape)}")

    @property
    def out_channels(self) -> int:
        dims = {
            "swin_tiny": 768,
            "swin_small": 768,
            "swin_base": 1024,
        }
        if self.variant not in dims:
            raise RuntimeError(f"Unknown Swin dims for variant={self.variant}")
        return int(dims[self.variant])


def create_swin_backbone(
    variant: str,
    pretrained: bool = True,
    weights: Optional[str] = "DEFAULT",
    out_stage: int = 3,
) -> SwinBackbone:
    """Factory for Swin backbone.

    If pretrained=False, forces weights=None.
    """

    if not pretrained:
        weights = None

    return SwinBackbone(variant=variant, weights=weights, out_stage=out_stage)


def swin_tiny_backbone(**kwargs) -> SwinBackbone:
    return create_swin_backbone("swin_tiny", **kwargs)


def swin_small_backbone(**kwargs) -> SwinBackbone:
    return create_swin_backbone("swin_small", **kwargs)


def swin_base_backbone(**kwargs) -> SwinBackbone:
    return create_swin_backbone("swin_base", **kwargs)
