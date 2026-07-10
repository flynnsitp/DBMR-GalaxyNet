from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn


@dataclass(frozen=True)
class CvtBackboneOutput:
    feature_map: torch.Tensor


def _normalize_variant(variant: str) -> str:
    v = str(variant).strip().lower()
    v = v.replace("_", "-")
    return v


def _variant_to_timm_name(variant: str) -> str:
    v = _normalize_variant(variant)
    if v in {"cvt-13", "cvt13"}:
        return "cvt_13"
    if v in {"cvt-21", "cvt21"}:
        return "cvt_21"
    raise ValueError("Unsupported CvT variant: %s (expected 'cvt-13' or 'cvt-21')" % variant)


class CvtBackbone(nn.Module):
    """CvT backbone wrapper (timm).

    Uses timm's CvT implementation to avoid re-implementing the model.

    Forward returns a feature map tensor shaped [B, C, H, W] suitable for
    downstream rotation pooling.

    Notes:
      - CvT has 3 stages; this wrapper accepts out_stage in {0,1,2,3} where
        3 maps to the last stage for compatibility with existing defaults.
    """

    def __init__(
        self,
        variant: str = "cvt-13",
        pretrained: bool = True,
        out_stage: int = 3,
    ):
        super().__init__()

        self.variant = _normalize_variant(variant)

        if out_stage not in (0, 1, 2, 3):
            raise ValueError(f"out_stage must be in (0,1,2,3), got {out_stage}")
        self.out_stage = int(out_stage)

        try:
            import timm  # type: ignore
        except Exception as e:  # pragma: no cover
            raise ImportError(
                "CvT backbone requires 'timm'. Install it via: pip install timm"
            ) from e

        model_name = _variant_to_timm_name(self.variant)

        self.model = timm.create_model(
            model_name,
            pretrained=bool(pretrained),
            features_only=True,
        )

        fi = getattr(self.model, "feature_info", None)
        if fi is None or not hasattr(fi, "channels"):
            raise RuntimeError(
                "timm CvT features_only model has no feature_info; cannot infer channels"
            )

        channels = list(fi.channels())
        if len(channels) == 0:
            raise RuntimeError("timm CvT feature_info.channels() is empty")

        self._channels = [int(c) for c in channels]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.model(x)
        if not isinstance(feats, (list, tuple)) or len(feats) == 0:
            raise RuntimeError(
                "Expected timm features_only model to return a non-empty list of feature maps"
            )

        if self.out_stage == 3:
            idx = len(feats) - 1
        else:
            idx = min(int(self.out_stage), len(feats) - 1)

        y = feats[idx]

        expected_c = self.out_channels
        if y.ndim != 4:
            raise RuntimeError(f"Unexpected CvT feature shape: {tuple(y.shape)}")

        if int(y.shape[1]) == int(expected_c):
            return y
        if int(y.shape[-1]) == int(expected_c):
            return y.permute(0, 3, 1, 2).contiguous()

        if y.shape[1] < y.shape[-1]:
            return y.permute(0, 3, 1, 2).contiguous()
        return y

    @property
    def out_channels(self) -> int:
        if self.out_stage == 3:
            idx = len(self._channels) - 1
        else:
            idx = min(int(self.out_stage), len(self._channels) - 1)
        return int(self._channels[idx])


def create_cvt_backbone(
    variant: str,
    pretrained: bool = True,
    weights: Optional[str] = None,
    out_stage: int = 3,
) -> CvtBackbone:
    """Factory for CvT backbone.

    Args:
      variant: 'cvt-13' or 'cvt-21'
      pretrained: whether to load timm pretrained weights
      weights: kept for interface compatibility with other backbones (ignored)
      out_stage: 0/1/2 stage index; 3 maps to last stage (default)
    """

    _ = weights
    return CvtBackbone(variant=variant, pretrained=pretrained, out_stage=out_stage)


def cvt_13_backbone(**kwargs) -> CvtBackbone:
    return create_cvt_backbone("cvt-13", **kwargs)


def cvt_21_backbone(**kwargs) -> CvtBackbone:
    return create_cvt_backbone("cvt-21", **kwargs)
