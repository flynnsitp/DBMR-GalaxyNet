from __future__ import annotations

from dataclasses import dataclass
from typing import List, Mapping, Optional, Sequence

import torch
import torch.nn as nn

from .common import MLP, as_float_list, make_1d_norm


@dataclass(frozen=True)
class GalaxyClassifierConfig:
    num_classes: int
    mlp_dims: List[int]
    mlp_dropout: List[float]
    mlp_activation: str
    feature_names: List[str]
    uses_fpn: bool
    visual_branch_enabled: bool
    rotation_enabled: bool
    structural_branch_enabled: bool


class GalaxyClassifier(nn.Module):
    """Backbone + optional shared feature adapters + fusion head."""

    def __init__(
        self,
        backbone: nn.Module,
        num_classes: int,
        mlp_dims: Sequence[int] = (512, 256),
        mlp_dropout: Optional[Sequence[float]] = (0.2, 0.2),
        mlp_activation: str = "gelu",
        head_norm: str = "ln",
        head_norm_groups: int = 32,
        backbone_feature_adapter: Optional[nn.Module] = None,
        feature_adapter: Optional[nn.Module] = None,
        feature_names: Optional[Sequence[str]] = None,
        visual_branch: Optional[nn.Module] = None,
        rotation_branch: Optional[nn.Module] = None,
        structural_branch: Optional[nn.Module] = None,
    ):
        super().__init__()

        if feature_adapter is None and not hasattr(backbone, "out_channels"):
            raise ValueError("backbone must expose .out_channels")

        self.backbone = backbone
        self.freeze_backbone = False
        self.backbone_feature_adapter = backbone_feature_adapter
        self.feature_adapter = feature_adapter
        self.feature_names = [str(name) for name in (feature_names or [])]
        self.visual_branch = visual_branch
        if rotation_branch is not None:
            raise ValueError(
                "post-FPN rotation_branch is no longer supported; use backbone_feature_adapter instead"
            )
        self.rotation_branch = None
        self.structural_branch = structural_branch

        branch_specs: List[tuple[str, int]] = []

        if self.visual_branch is not None:
            if len(self.feature_names) == 0:
                raise ValueError("visual_branch requires named features")
            branch_dim = getattr(visual_branch, "out_dim", None)
            if branch_dim is None:
                raise ValueError("visual_branch must expose .out_dim")
            branch_specs.append(("fpn", int(branch_dim)))

        branch_dims: List[int] = []

        if self.structural_branch is not None:
            if len(self.feature_names) == 0:
                raise ValueError("structural_branch requires named features")
            branch_dim = getattr(structural_branch, "out_dim", None)
            if branch_dim is None:
                raise ValueError("structural_branch must expose .out_dim")
            branch_specs.append(("structural", int(branch_dim)))
            branch_dims.append(int(branch_dim))

        if self.visual_branch is not None:
            branch_dims = [int(getattr(visual_branch, "out_dim"))] + branch_dims

        if len(branch_dims) > 0:
            in_dim = int(sum(branch_dims))
        elif self.feature_adapter is None:
            in_dim = int(getattr(backbone, "out_channels"))
        else:
            if not hasattr(feature_adapter, "out_channels"):
                raise ValueError("feature_adapter must expose .out_channels")
            if len(self.feature_names) == 0:
                raise ValueError("feature_names must be provided when feature_adapter is enabled")
            in_dim = int(getattr(feature_adapter, "out_channels")) * len(self.feature_names)

        self.mlp_in_dim = int(in_dim)
        self.branch_specs = list(branch_specs)
        self.pre_mlp_norm = make_1d_norm(
            head_norm,
            self.mlp_in_dim,
            num_groups=int(head_norm_groups),
        )

        if len(self.branch_specs) > 1:
            self.fusion_gates = nn.ModuleDict(
                {name: nn.Linear(self.mlp_in_dim, int(dim)) for name, dim in self.branch_specs}
            )
        else:
            self.fusion_gates = None

        self.mlp = MLP(
            in_dim=self.mlp_in_dim,
            hidden_dims=list(mlp_dims),
            dropout=mlp_dropout,
            activation=mlp_activation,
        )
        self.classifier = nn.Linear(self.mlp.out_dim, int(num_classes))

        self.cfg = GalaxyClassifierConfig(
            num_classes=int(num_classes),
            mlp_dims=[int(d) for d in mlp_dims],
            mlp_dropout=as_float_list(mlp_dropout),
            mlp_activation=str(mlp_activation).lower(),
            feature_names=list(self.feature_names),
            uses_fpn=bool(self.feature_adapter is not None),
            visual_branch_enabled=bool(self.visual_branch is not None),
            rotation_enabled=bool(
                getattr(self.backbone_feature_adapter, "apply_orientation", False)
            ),
            structural_branch_enabled=bool(self.structural_branch is not None),
        )

    def set_freeze_backbone(self, freeze: bool = True) -> None:
        self.freeze_backbone = bool(freeze)
        for param in self.backbone.parameters():
            param.requires_grad = not self.freeze_backbone
        if self.freeze_backbone:
            self.backbone.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        if mode and self.freeze_backbone:
            self.backbone.eval()
        return self

    @staticmethod
    def _pool_feature(feat: torch.Tensor, *, source: str) -> torch.Tensor:
        if feat.ndim == 4:
            return feat.mean(dim=(2, 3))
        if feat.ndim == 2:
            return feat
        raise ValueError(
            f"Expected {source} feature to be [B,C,H,W] or [B,D], got shape {tuple(feat.shape)}"
        )

    def _select_named_features(self, feat: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        selected: dict[str, torch.Tensor] = {}
        for name in self.feature_names:
            if name not in feat:
                raise ValueError(f"Selected feature '{name}' not found in adapted features")
            selected[name] = feat[name]
        return selected

    def forward(self, x: torch.Tensor, *, return_aux: bool = False):
        feat = self.backbone(x)
        aux_outputs: dict[str, object] = {}

        if self.backbone_feature_adapter is not None:
            feat = self.backbone_feature_adapter(feat)
            if not isinstance(feat, Mapping):
                raise ValueError(
                    "backbone_feature_adapter must return a mapping of named feature maps"
                )

        use_branch_features = (
            self.feature_adapter is not None
            or self.visual_branch is not None
            or self.structural_branch is not None
        )

        if use_branch_features:
            visual_features_are_fpn = self.feature_adapter is not None
            if self.feature_adapter is not None:
                feat = self.feature_adapter(feat)
                if not isinstance(feat, Mapping):
                    raise ValueError("feature_adapter must return a mapping of named feature maps")
            elif not isinstance(feat, Mapping):
                feat = {"backbone": feat}

            pooled_parts: List[torch.Tensor] = []
            branch_vectors: dict[str, torch.Tensor] = {}

            if self.visual_branch is not None:
                visual_features = self.visual_branch(feat)
                pooled_parts.append(visual_features)
                branch_vectors["fpn"] = visual_features
                aux_outputs["visual_features"] = visual_features
                if visual_features_are_fpn:
                    aux_outputs["fpn_features"] = visual_features

            if self.structural_branch is not None:
                structural_output = self.structural_branch(feat)
                if not isinstance(structural_output, Mapping):
                    raise ValueError(
                        "structural_branch must return a mapping with embedding/predictions"
                    )
                embedding = structural_output.get("embedding")
                if not isinstance(embedding, torch.Tensor):
                    raise ValueError(
                        "structural_branch output must include tensor 'embedding'"
                    )
                pooled_parts.append(embedding)
                branch_vectors["structural"] = embedding
                aux_outputs["structural_branch"] = dict(structural_output)

            if len(pooled_parts) == 0:
                feat = self._select_named_features(feat)
                for name, feature_map in feat.items():
                    pooled_parts.append(self._pool_feature(feature_map, source=name))

            if len(branch_vectors) > 1:
                context = torch.cat([branch_vectors[name] for name, _ in self.branch_specs], dim=1)

                fused_parts: List[torch.Tensor] = []
                gate_outputs: dict[str, torch.Tensor] = {}
                for name, _dim in self.branch_specs:
                    branch_vec = branch_vectors[name]
                    gate_layer = self.fusion_gates[name] if self.fusion_gates is not None else None
                    gate = torch.sigmoid(gate_layer(context)) if gate_layer is not None else 1.0
                    if isinstance(gate, torch.Tensor):
                        gate_outputs[name] = gate
                        fused_parts.append(branch_vec * gate)
                    else:
                        fused_parts.append(branch_vec)
                pooled = torch.cat(fused_parts, dim=1)
                aux_outputs["fusion_gates"] = gate_outputs
            else:
                pooled = (
                    pooled_parts[0] if len(pooled_parts) == 1 else torch.cat(pooled_parts, dim=1)
                )
        else:
            if isinstance(feat, Mapping):
                raise ValueError(
                    "backbone returned multiple features but no feature_adapter is configured"
                )
            pooled = self._pool_feature(feat, source="backbone")

        if pooled.ndim == 2:
            pooled = self.pre_mlp_norm(pooled)

        fused = self.mlp(pooled)
        logits = self.classifier(fused)

        if return_aux:
            out = {"logits": logits, "fused_features": fused}
            out.update(aux_outputs)
            return out
        return logits
