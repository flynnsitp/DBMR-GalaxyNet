from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import torch
import torch.nn as nn


@dataclass(frozen=True)
class ConvNeXtBackboneOutput:
    feature_map: torch.Tensor


def _resolve_weights(variant: str, weights: Optional[str]):
    """Resolve torchvision weights enum from a string.

    weights can be:
      - None: no pretrained weights
      - "DEFAULT": torchvision default weights
      - specific enum name like "IMAGENET1K_V1" (if available)
    """

    from torchvision.models import (
        ConvNeXt_Base_Weights,
        ConvNeXt_Small_Weights,
        ConvNeXt_Tiny_Weights,
    )

    mapping = {
        "convnext_tiny": ConvNeXt_Tiny_Weights,
        "convnext_small": ConvNeXt_Small_Weights,
        "convnext_base": ConvNeXt_Base_Weights,
    }

    if variant not in mapping:
        raise ValueError(f"Unsupported ConvNeXt variant: {variant}")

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


class ConvNeXtBackbone(nn.Module):
    """ConvNeXt backbone wrapper.

    Uses torchvision's ConvNeXt implementation to keep correctness and enable
    loading official pretrained weights.

    Forward returns the last-stage feature map (before global pooling), i.e.
    a tensor shaped [B, C, H, W].
    """

    def __init__(
        self,
        variant: str = "convnext_tiny",
        weights: Optional[str] = "DEFAULT",
        out_stage: int = 3,
        return_features: bool = False,
        stochastic_depth_prob: Optional[float] = None,
        layer_scale_init_value: Optional[float] = None,
    ):
        super().__init__()

        from torchvision import models

        variant = variant.lower()
        if out_stage not in (0, 1, 2, 3):
            raise ValueError(f"out_stage must be in (0,1,2,3), got {out_stage}")
        self.variant = variant
        self.out_stage = int(out_stage)
        self.return_features = bool(return_features)
        w = _resolve_weights(variant, weights)

        kwargs = {}
        if stochastic_depth_prob is not None:
            kwargs["stochastic_depth_prob"] = float(stochastic_depth_prob)
        if layer_scale_init_value is not None:
            kwargs["layer_scale_init_value"] = float(layer_scale_init_value)

        if variant == "convnext_tiny":
            self.model = models.convnext_tiny(weights=w, **kwargs)
        elif variant == "convnext_small":
            self.model = models.convnext_small(weights=w, **kwargs)
        elif variant == "convnext_base":
            self.model = models.convnext_base(weights=w, **kwargs)
        else:
            raise ValueError(f"Unsupported ConvNeXt variant: {variant}")

    def _get_features_sequential(self) -> nn.Sequential:
        features = getattr(self.model, "features", None)
        if not isinstance(features, nn.Sequential):
            raise RuntimeError(
                "ConvNeXt model.features is not nn.Sequential; cannot select intermediate stage"
            )
        if len(features) < 8:
            raise RuntimeError(
                f"Unexpected ConvNeXt features length={len(features)}; cannot select stage"
            )
        return features

    def _extract_multi_scale_features(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        features = self._get_features_sequential()

        outputs: Dict[str, torch.Tensor] = {}
        # torchvision feature indices corresponding to C2-C4.
        stage_map = {
            3: "C2",
            5: "C3",
            7: "C4",
        }

        for idx, module in enumerate(features):
            x = module(x)
            name = stage_map.get(idx)
            if name is not None:
                outputs[name] = x

        missing = [name for name in ("C2", "C3", "C4") if name not in outputs]
        if missing:
            raise RuntimeError(
                f"Failed to extract ConvNeXt multi-scale features: missing {missing}"
            )

        return outputs

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.return_features:
            return self._extract_multi_scale_features(x)

        if self.out_stage == 3:
            return self.model.features(x)

        features = self._get_features_sequential()

        stage_map = {0: 1, 1: 3, 2: 5, 3: 7}
        target_idx = stage_map[self.out_stage]

        for idx, m in enumerate(features):
            x = m(x)
            if idx == target_idx:
                return x

        raise RuntimeError("Failed to extract ConvNeXt stage feature")

    @property
    def out_channels(self) -> int:
        dims = {
            "convnext_tiny": [96, 192, 384, 768],
            "convnext_small": [96, 192, 384, 768],
            "convnext_base": [128, 256, 512, 1024],
        }
        if self.variant not in dims:
            raise RuntimeError(f"Unknown ConvNeXt dims for variant={self.variant}")
        return int(dims[self.variant][self.out_stage])

    @property
    def multi_scale_out_channels(self) -> Dict[str, int]:
        dims = {
            "convnext_tiny": {"C2": 192, "C3": 384, "C4": 768},
            "convnext_small": {"C2": 192, "C3": 384, "C4": 768},
            "convnext_base": {"C2": 256, "C3": 512, "C4": 1024},
        }
        if self.variant not in dims:
            raise RuntimeError(f"Unknown ConvNeXt dims for variant={self.variant}")
        return dict(dims[self.variant])


def create_convnext_backbone(
    variant: str,
    pretrained: bool = True,
    weights: Optional[str] = "DEFAULT",
    out_stage: int = 3,
    return_features: bool = False,
    stochastic_depth_prob: Optional[float] = None,
    layer_scale_init_value: Optional[float] = None,
) -> ConvNeXtBackbone:
    """Factory for ConvNeXt backbone.

    If pretrained=False, forces weights=None.
    """

    if not pretrained:
        weights = None

    return ConvNeXtBackbone(
        variant=variant,
        weights=weights,
        out_stage=out_stage,
        return_features=return_features,
        stochastic_depth_prob=stochastic_depth_prob,
        layer_scale_init_value=layer_scale_init_value,
    )


def convnext_tiny_backbone(**kwargs) -> ConvNeXtBackbone:
    return create_convnext_backbone("convnext_tiny", **kwargs)


def convnext_small_backbone(**kwargs) -> ConvNeXtBackbone:
    return create_convnext_backbone("convnext_small", **kwargs)


def convnext_base_backbone(**kwargs) -> ConvNeXtBackbone:
    return create_convnext_backbone("convnext_base", **kwargs)
