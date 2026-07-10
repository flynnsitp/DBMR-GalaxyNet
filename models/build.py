from __future__ import annotations

import os
import re
from typing import Any, Mapping, Optional, Sequence

import torch
import torch.nn as nn

from .backbone import create_convnext_backbone
from .backbone import create_swin_backbone
from .backbone import create_cvt_backbone
from .fpn import FeaturePyramidNetwork
from .structural_branch import StructuralBranch
from .galaxy_classifier import GalaxyClassifier
from .common import MultiScalePoolingProjector
from .rotation_invariant import MultiScaleOrientationAdapter

_CONVNEXT_OFFICIAL_WEIGHT_URLS = {
    "convnext_tiny": {
        "imagenet22k": {
            224: "https://dl.fbaipublicfiles.com/convnext/convnext_tiny_22k_224.pth",
        },
        "imagenet22k_1k": {
            224: "https://dl.fbaipublicfiles.com/convnext/convnext_tiny_22k_1k_224.pth",
            384: "https://dl.fbaipublicfiles.com/convnext/convnext_tiny_22k_1k_384.pth",
        },
    },
    "convnext_small": {
        "imagenet22k": {
            224: "https://dl.fbaipublicfiles.com/convnext/convnext_small_22k_224.pth",
        },
        "imagenet22k_1k": {
            224: "https://dl.fbaipublicfiles.com/convnext/convnext_small_22k_1k_224.pth",
            384: "https://dl.fbaipublicfiles.com/convnext/convnext_small_22k_1k_384.pth",
        },
    },
    "convnext_base": {
        "imagenet22k": {
            224: "https://dl.fbaipublicfiles.com/convnext/convnext_base_22k_224.pth",
        },
        "imagenet22k_1k": {
            224: "https://dl.fbaipublicfiles.com/convnext/convnext_base_22k_1k_224.pth",
            384: "https://dl.fbaipublicfiles.com/convnext/convnext_base_22k_1k_384.pth",
        },
    },
}

_CONVNEXT_OFFICIAL_WEIGHT_ALIASES = {
    "22k": "imagenet22k",
    "in22k": "imagenet22k",
    "imagenet22k": "imagenet22k",
    "imagenet_22k": "imagenet22k",
    "imagenet22k_pretrained": "imagenet22k",
    "in22k_pretrained": "imagenet22k",
    "22k_1k": "imagenet22k_1k",
    "in22k_1k": "imagenet22k_1k",
    "in22k_ft_in1k": "imagenet22k_1k",
    "imagenet22k_1k": "imagenet22k_1k",
    "imagenet_22k_1k": "imagenet22k_1k",
    "imagenet22k_imagenet1k": "imagenet22k_1k",
    "imagenet22k_1k_finetuned": "imagenet22k_1k",
    "imagenet22k_pretrained_imagenet1k_finetuned": "imagenet22k_1k",
}


def _cfg_get(cfg: Any, path: Sequence[str], default: Any = None) -> Any:
    """Best-effort nested getter for cfg objects (yacs) or dicts."""

    cur: Any = cfg
    for key in path:
        if cur is None:
            return default

        if isinstance(cur, Mapping):
            if key in cur:
                cur = cur[key]
            else:
                alt = key.lower()
                if alt in cur:
                    cur = cur[alt]
                else:
                    return default
        else:
            if hasattr(cur, key):
                cur = getattr(cur, key)
            elif hasattr(cur, key.lower()):
                cur = getattr(cur, key.lower())
            else:
                return default

    return cur


def _is_inherit_value(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str) and value.strip() == "":
        return True
    return False


def _first_configured(cfg: Any, paths: Sequence[Sequence[str]]) -> Any:
    for path in paths:
        value = _cfg_get(cfg, path, None)
        if not _is_inherit_value(value):
            return value
    return None


def _positive_int_or_none(value: Any) -> Optional[int]:
    if _is_inherit_value(value):
        return None
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return None
    if parsed <= 0:
        return None
    return parsed


def _apply_norm_act_to(cfg: Any, module_name: str, default: bool = True) -> bool:
    return bool(_cfg_get(cfg, ["MODEL", "APPLY_NORM_ACT_TO", module_name], default))


def _resolve_module_norm(
    cfg: Any,
    *,
    module_name: str,
    norm_paths: Sequence[Sequence[str]],
    norm_group_paths: Sequence[Sequence[str]],
    global_norm: str,
    global_norm_groups: int,
    default_apply: bool = True,
) -> tuple[str, int]:
    if not _apply_norm_act_to(cfg, module_name, default=default_apply):
        return "none", int(global_norm_groups)

    local_norm = _first_configured(cfg, norm_paths)
    norm = str(global_norm if local_norm is None else local_norm)

    local_groups = None
    for path in norm_group_paths:
        local_groups = _positive_int_or_none(_cfg_get(cfg, path, None))
        if local_groups is not None:
            break

    return norm, int(local_groups if local_groups is not None else global_norm_groups)


def _resolve_module_activation(
    cfg: Any,
    *,
    module_name: str,
    activation_paths: Sequence[Sequence[str]],
    global_activation: str,
    default_apply: bool = True,
) -> str:
    if not _apply_norm_act_to(cfg, module_name, default=default_apply):
        return "none"

    local_activation = _first_configured(cfg, activation_paths)
    return str(global_activation if local_activation is None else local_activation)


def _extract_state_dict(obj: Any) -> Mapping[str, torch.Tensor]:
    if isinstance(obj, Mapping):
        for key in ("state_dict", "model", "model_ema"):
            v = obj.get(key)
            if isinstance(v, Mapping):
                return v  # type: ignore[return-value]

        if all(isinstance(k, str) for k in obj.keys()):
            return obj  # type: ignore[return-value]

    raise ValueError("Unsupported checkpoint format: cannot extract state_dict")


def _strip_known_prefixes_from_key(key: str, prefixes: Sequence[str]) -> str:
    changed = True
    while changed:
        changed = False
        for prefix in prefixes:
            if key.startswith(prefix):
                key = key[len(prefix) :]
                changed = True
    return key


def _strip_known_prefixes(
    state_dict: Mapping[str, torch.Tensor],
    prefixes: Sequence[str],
) -> dict[str, torch.Tensor]:
    return {
        _strip_known_prefixes_from_key(str(k), prefixes): v
        for k, v in state_dict.items()
        if isinstance(k, str)
    }


def remap_legacy_structural_branch_keys(
    state_dict: Mapping[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    key_prefixes = (
        ("geometric_prior_branch.", "structural_branch."),
        ("fusion_gates.geometric.", "fusion_gates.structural."),
    )
    remapped: dict[str, torch.Tensor] = {}
    for key, value in state_dict.items():
        new_key = str(key)
        for old_prefix, new_prefix in key_prefixes:
            if new_key.startswith(old_prefix):
                new_key = new_prefix + new_key[len(old_prefix) :]
                break
        remapped[new_key] = value
    return remapped


def _normalize_weight_name(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")


def _resolve_convnext_official_weight_url(
    *,
    backbone_name: str,
    weights_name: str,
    input_size: int,
) -> Optional[tuple[str, str]]:
    token = _normalize_weight_name(weights_name)
    explicit_resolution: Optional[int] = None
    for resolution in (224, 384):
        suffix = f"_{resolution}"
        if token.endswith(suffix):
            token = token[: -len(suffix)]
            explicit_resolution = resolution
            break

    family = _CONVNEXT_OFFICIAL_WEIGHT_ALIASES.get(token)
    if family is None:
        return None

    variant_weights = _CONVNEXT_OFFICIAL_WEIGHT_URLS.get(backbone_name)
    if variant_weights is None:
        supported = ", ".join(sorted(_CONVNEXT_OFFICIAL_WEIGHT_URLS))
        raise ValueError(
            f"Official ConvNeXt weights '{weights_name}' are not available for "
            f"MODEL.BACKBONE={backbone_name!r}. Supported ConvNeXt backbones: {supported}."
        )

    family_weights = variant_weights[family]
    if explicit_resolution is None:
        preferred_resolution = int(input_size)
        if preferred_resolution in family_weights:
            resolution = preferred_resolution
        elif 224 in family_weights:
            resolution = 224
        else:
            resolution = sorted(family_weights)[0]
    else:
        resolution = explicit_resolution

    if resolution not in family_weights:
        choices = ", ".join(str(k) for k in sorted(family_weights))
        raise ValueError(
            f"Official ConvNeXt weights '{weights_name}' for {backbone_name} do not "
            f"provide {resolution}x{resolution}. Available resolutions: {choices}."
        )

    canonical_name = f"{family.upper()}_{resolution}"
    return family_weights[resolution], canonical_name


def _convert_official_convnext_state_dict(
    state_dict: Mapping[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Convert Meta ConvNeXt checkpoint keys to torchvision ConvNeXt keys."""

    downsample_to_feature = {0: 0, 1: 2, 2: 4, 3: 6}
    stage_to_feature = {0: 1, 1: 3, 2: 5, 3: 7}
    block_key_map = {
        "gamma": "layer_scale",
        "dwconv.weight": "block.0.weight",
        "dwconv.bias": "block.0.bias",
        "norm.weight": "block.2.weight",
        "norm.bias": "block.2.bias",
        "pwconv1.weight": "block.3.weight",
        "pwconv1.bias": "block.3.bias",
        "pwconv2.weight": "block.5.weight",
        "pwconv2.bias": "block.5.bias",
    }

    converted: dict[str, torch.Tensor] = {}
    for raw_key, value in state_dict.items():
        if not isinstance(raw_key, str):
            continue

        key = _strip_known_prefixes_from_key(raw_key, ("module.", "model.", "backbone."))
        parts = key.split(".")
        if len(parts) < 3:
            continue

        if parts[0] == "downsample_layers":
            try:
                layer_idx = int(parts[1])
            except ValueError:
                continue
            feature_idx = downsample_to_feature.get(layer_idx)
            if feature_idx is None:
                continue
            converted[f"features.{feature_idx}.{'.'.join(parts[2:])}"] = value
            continue

        if parts[0] != "stages" or len(parts) < 4:
            continue

        try:
            stage_idx = int(parts[1])
        except ValueError:
            continue
        feature_idx = stage_to_feature.get(stage_idx)
        mapped_key = block_key_map.get(".".join(parts[3:]))
        if feature_idx is None or mapped_key is None:
            continue

        if mapped_key == "layer_scale" and torch.is_tensor(value) and value.ndim == 1:
            value = value.reshape(-1, 1, 1)
        converted[f"features.{feature_idx}.{parts[2]}.{mapped_key}"] = value

    return converted


def _load_matching_state_dict(module: nn.Module, state_dict: Mapping[str, torch.Tensor]) -> int:
    target_state = module.state_dict()
    compatible = {
        k: v
        for k, v in state_dict.items()
        if isinstance(k, str)
        and torch.is_tensor(v)
        and k in target_state
        and tuple(v.shape) == tuple(target_state[k].shape)
    }
    if not compatible:
        return 0

    module.load_state_dict(compatible, strict=False)
    return len(compatible)


def _load_pretrained_state_dict(model: nn.Module, checkpoint: Any, *, source: str) -> None:
    state_dict = _extract_state_dict(checkpoint)
    sd = _strip_known_prefixes(state_dict, ("module.",))
    sd = remap_legacy_structural_branch_keys(sd)

    matched = _load_matching_state_dict(model, sd)

    backbone = getattr(model, "backbone", None)
    tv_model = getattr(backbone, "model", None)
    if isinstance(tv_model, nn.Module):
        backbone_sd = _strip_known_prefixes(sd, ("module.", "backbone.", "model."))
        matched = max(matched, _load_matching_state_dict(tv_model, backbone_sd))

        official_sd = _convert_official_convnext_state_dict(sd)
        matched = max(matched, _load_matching_state_dict(tv_model, official_sd))

    if matched <= 0:
        raise ValueError(f"No compatible pretrained weights were loaded from {source}")


def _normalize_feature_names(
    values: Any,
    *,
    valid: Sequence[str],
    default: Sequence[str],
    aliases: Optional[Mapping[str, str]] = None,
) -> list[str]:
    valid_names = {str(v).upper() for v in valid}
    alias_map = {str(k).upper(): str(v).upper() for k, v in (aliases or {}).items()}

    if values is None:
        raw = list(default)
    elif isinstance(values, str):
        raw = [values]
    else:
        raw = list(values)

    out: list[str] = []
    seen: set[str] = set()
    for item in raw:
        name = str(item).strip().upper()
        if not name:
            continue
        name = alias_map.get(name, name)
        if name not in valid_names:
            raise ValueError(
                f"Unsupported feature name: {name}. Valid choices: {sorted(valid_names)}"
            )
        if name not in seen:
            seen.add(name)
            out.append(name)

    if not out:
        out = [str(v).upper() for v in default]
    return out


def _load_pretrained_from_path(model: nn.Module, path: str) -> None:
    ckpt = torch.load(path, map_location="cpu")
    _load_pretrained_state_dict(model, ckpt, source=path)


def _load_pretrained_from_url(model: nn.Module, url: str) -> None:
    ckpt = torch.hub.load_state_dict_from_url(url, map_location="cpu", check_hash=False)
    _load_pretrained_state_dict(model, ckpt, source=url)


def build_model(cfg: Any) -> nn.Module:
    """Build model from cfg.

    Current supported pipeline:
    Backbone -> optional pre-FPN rotation adapter -> optional FPN -> {visual, structural} -> fusion

    Required/used cfg keys (defaults exist in config/default.*):
      - DATASET.NUM_CLASSES
      - MODEL.BACKBONE, MODEL.PRETRAINED, MODEL.OUT_STAGE
      - MODEL.FREEZE_BACKBONE
            - MODEL.FPN.ENABLED, MODEL.FPN.OUT_CHANNELS, MODEL.FPN.OUT_FEATURES
            - MODEL.ROTATION.ENABLED, MODEL.ROTATION.IMPLEMENTATION
      - MODEL.NORM, MODEL.NORM_GROUPS, MODEL.ACTIVATION
      - MODEL.APPLY_NORM_ACT_TO.{FPN,ROTATION,VISUAL_BRANCH,STRUCTURAL_BRANCH,HEAD}
      - MODEL.HEAD.MLP_DIMS, MODEL.HEAD.DROPOUT, MODEL.HEAD.ACTIVATION

    Notes:
      - If MODEL.PRETRAINED is True, weights defaults to "DEFAULT".
            - You may optionally set MODEL.WEIGHTS to a torchvision weights enum name,
              a local checkpoint path, a direct URL, or a supported official ConvNeXt
              alias such as "IMAGENET22K_1K" or "IMAGENET22K".
            - Supported backbones: convnext_tiny/small/base, swin_tiny/small/base.
            - For Swin backbones, currently only MODEL.OUT_STAGE=3 is supported.
      - MODEL.NORM / MODEL.ACTIVATION only apply to modules outside the backbone.
    """

    num_classes = int(_cfg_get(cfg, ["DATASET", "NUM_CLASSES"], 0) or 0)
    if num_classes <= 0:
        raise ValueError(f"Invalid DATASET.NUM_CLASSES: {num_classes}")

    backbone_name = str(_cfg_get(cfg, ["MODEL", "BACKBONE"], "convnext_tiny")).lower()
    pretrained = bool(_cfg_get(cfg, ["MODEL", "PRETRAINED"], True))
    freeze_backbone = bool(_cfg_get(cfg, ["MODEL", "FREEZE_BACKBONE"], False))
    out_stage = int(_cfg_get(cfg, ["MODEL", "OUT_STAGE"], 3))
    global_norm = str(_cfg_get(cfg, ["MODEL", "NORM"], "ln"))
    global_norm_groups = int(_cfg_get(cfg, ["MODEL", "NORM_GROUPS"], 32))
    global_activation = str(_cfg_get(cfg, ["MODEL", "ACTIVATION"], "gelu"))
    input_size = int(_cfg_get(cfg, ["AUGMENT", "INPUT_SIZE"], 224) or 224)

    if _apply_norm_act_to(cfg, "BACKBONE", default=False):
        raise ValueError(
            "MODEL.APPLY_NORM_ACT_TO.BACKBONE=True is not supported. "
            "Backbone norm/activation are kept unchanged to preserve pretrained-weight compatibility."
        )

    fpn_enabled = bool(_cfg_get(cfg, ["MODEL", "FPN", "ENABLED"], False))
    fpn_out_channels = int(_cfg_get(cfg, ["MODEL", "FPN", "OUT_CHANNELS"], 256))
    fpn_out_features = _normalize_feature_names(
        _cfg_get(cfg, ["MODEL", "FPN", "OUT_FEATURES"], ["P4"]),
        valid=("P2", "P3", "P4"),
        default=("P4",),
    )
    fpn_upsample_mode = str(_cfg_get(cfg, ["MODEL", "FPN", "UPSAMPLE_MODE"], "nearest"))
    fpn_branch_dims = _cfg_get(cfg, ["MODEL", "FPN", "MLP_DIMS"], [128])
    fpn_branch_dropout = _cfg_get(cfg, ["MODEL", "FPN", "DROPOUT"], [0.1])
    fpn_norm, fpn_norm_groups = _resolve_module_norm(
        cfg,
        module_name="FPN",
        norm_paths=(["MODEL", "FPN", "NORM"],),
        norm_group_paths=(["MODEL", "FPN", "NORM_GROUPS"],),
        global_norm=global_norm,
        global_norm_groups=global_norm_groups,
    )
    fpn_activation = _resolve_module_activation(
        cfg,
        module_name="FPN",
        activation_paths=(["MODEL", "FPN", "ACTIVATION"],),
        global_activation=global_activation,
    )
    visual_branch_norm, visual_branch_norm_groups = _resolve_module_norm(
        cfg,
        module_name="VISUAL_BRANCH",
        norm_paths=(["MODEL", "VISUAL_BRANCH", "NORM"], ["MODEL", "FPN", "NORM"]),
        norm_group_paths=(
            ["MODEL", "VISUAL_BRANCH", "NORM_GROUPS"],
            ["MODEL", "FPN", "NORM_GROUPS"],
        ),
        global_norm=global_norm,
        global_norm_groups=global_norm_groups,
    )
    visual_branch_activation = _resolve_module_activation(
        cfg,
        module_name="VISUAL_BRANCH",
        activation_paths=(
            ["MODEL", "VISUAL_BRANCH", "ACTIVATION"],
            ["MODEL", "FPN", "ACTIVATION"],
        ),
        global_activation=global_activation,
    )
    visual_branch_enabled_cfg = _cfg_get(cfg, ["MODEL", "VISUAL_BRANCH", "ENABLED"], None)
    visual_branch_enabled = (
        bool(fpn_enabled) if visual_branch_enabled_cfg is None else bool(visual_branch_enabled_cfg)
    )
    rotation_enabled = bool(_cfg_get(cfg, ["MODEL", "ROTATION", "ENABLED"], False))
    rotation_impl = str(_cfg_get(cfg, ["MODEL", "ROTATION", "IMPLEMENTATION"], "escnn"))
    rotation_group = str(_cfg_get(cfg, ["MODEL", "ROTATION", "GROUP"], "cyclic"))
    rotation_num_angles = int(_cfg_get(cfg, ["MODEL", "ROTATION", "NUM_ANGLES"], 8))
    rotation_out_channels = int(_cfg_get(cfg, ["MODEL", "ROTATION", "OUT_CHANNELS"], 256))
    rotation_kernel_size = int(_cfg_get(cfg, ["MODEL", "ROTATION", "KERNEL_SIZE"], 3))
    rotation_norm, rotation_norm_groups = _resolve_module_norm(
        cfg,
        module_name="ROTATION",
        norm_paths=(["MODEL", "ROTATION", "NORM"],),
        norm_group_paths=(["MODEL", "ROTATION", "NORM_GROUPS"],),
        global_norm=global_norm,
        global_norm_groups=global_norm_groups,
    )
    rotation_activation = _resolve_module_activation(
        cfg,
        module_name="ROTATION",
        activation_paths=(["MODEL", "ROTATION", "ACTIVATION"],),
        global_activation=global_activation,
    )
    rotation_feature_names = _normalize_feature_names(
        _cfg_get(cfg, ["MODEL", "ROTATION", "OUT_FEATURES"], ["C2", "C3", "C4"]),
        valid=("C2", "C3", "C4"),
        default=("C2", "C3", "C4"),
        aliases={"P2": "C2", "P3": "C3", "P4": "C4"},
    )
    structural_branch_enabled = bool(
        _cfg_get(cfg, ["MODEL", "STRUCTURAL_BRANCH", "ENABLED"], False)
    )
    if fpn_enabled:
        structural_branch_features = _normalize_feature_names(
            _cfg_get(cfg, ["MODEL", "STRUCTURAL_BRANCH", "OUT_FEATURES"], fpn_out_features),
            valid=("P2", "P3", "P4"),
            default=fpn_out_features,
        )
    else:
        structural_branch_features = ["backbone"]
    structural_branch_predictor_dims = _cfg_get(
        cfg, ["MODEL", "STRUCTURAL_BRANCH", "PREDICTOR_DIMS"], [256, 128]
    )
    structural_branch_dropout = _cfg_get(cfg, ["MODEL", "STRUCTURAL_BRANCH", "DROPOUT"], [0.1])
    structural_branch_norm, structural_branch_norm_groups = _resolve_module_norm(
        cfg,
        module_name="STRUCTURAL_BRANCH",
        norm_paths=(["MODEL", "STRUCTURAL_BRANCH", "NORM"],),
        norm_group_paths=(["MODEL", "STRUCTURAL_BRANCH", "NORM_GROUPS"],),
        global_norm=global_norm,
        global_norm_groups=global_norm_groups,
    )
    structural_branch_activation = _resolve_module_activation(
        cfg,
        module_name="STRUCTURAL_BRANCH",
        activation_paths=(["MODEL", "STRUCTURAL_BRANCH", "ACTIVATION"],),
        global_activation=global_activation,
    )
    structural_branch_target_names = (
        _cfg_get(cfg, ["DATASET", "STRUCTURAL_BRANCH", "TARGET_NAMES"], []) or []
    )
    structural_branch_target_dim = len(list(structural_branch_target_names))

    if fpn_enabled and backbone_name not in {"convnext_tiny", "convnext_small", "convnext_base"}:
        raise ValueError(
            "MODEL.FPN.ENABLED=True is currently supported only for ConvNeXt backbones"
        )
    if rotation_enabled and not fpn_enabled:
        raise ValueError("MODEL.ROTATION.ENABLED=True requires MODEL.FPN.ENABLED=True")
    if structural_branch_enabled and structural_branch_target_dim <= 0:
        raise ValueError(
            "DATASET.STRUCTURAL_BRANCH.TARGET_NAMES must be resolved before building the structural branch"
        )

    weights_cfg = _cfg_get(cfg, ["MODEL", "WEIGHTS"], None)
    local_weights_path: Optional[str] = None
    remote_weights_url: Optional[str] = None
    if isinstance(weights_cfg, str):
        w_str = weights_cfg.strip()
        if w_str == "":
            weights_cfg = None
        elif w_str.lower().startswith(("http://", "https://")):
            remote_weights_url = w_str
            weights_cfg = None
        else:
            looks_like_path = os.path.isabs(w_str) or w_str.lower().endswith((".pt", ".pth"))
            if looks_like_path:
                if not os.path.isfile(w_str):
                    raise FileNotFoundError(f"MODEL.WEIGHTS path not found: {w_str}")
                local_weights_path = w_str
                weights_cfg = None
            else:
                official_url = _resolve_convnext_official_weight_url(
                    backbone_name=backbone_name,
                    weights_name=w_str,
                    input_size=input_size,
                )
                if official_url is not None:
                    remote_weights_url, _canonical_weights_name = official_url
                    weights_cfg = None

    if not pretrained:
        weights = None
    else:
        weights = weights_cfg if weights_cfg is not None else "DEFAULT"

    # Explicit checkpoints are loaded after model creation.
    if local_weights_path is not None or remote_weights_url is not None:
        weights = None

    if backbone_name in {"convnext_tiny", "convnext_small", "convnext_base"}:
        backbone = create_convnext_backbone(
            variant=backbone_name,
            pretrained=pretrained,
            weights=weights,
            out_stage=out_stage,
            return_features=fpn_enabled,
        )
    elif backbone_name in {"swin_tiny", "swin_small", "swin_base"}:
        if out_stage != 3:
            raise ValueError(
                f"For Swin backbones, MODEL.OUT_STAGE must be 3 to keep [B,C,H,W] output; got {out_stage}"
            )
        backbone = create_swin_backbone(
            variant=backbone_name,
            pretrained=pretrained,
            weights=weights,
            out_stage=out_stage,
        )
    elif backbone_name in {"cvt-13", "cvt-21", "cvt_13", "cvt_21"}:
        backbone = create_cvt_backbone(
            variant=backbone_name,
            pretrained=pretrained,
            weights=weights,
            out_stage=out_stage,
        )
    else:
        raise ValueError(
            f"Unsupported MODEL.BACKBONE: {backbone_name}. "
            "Currently supported: convnext_tiny/convnext_small/convnext_base, "
            "swin_tiny/swin_small/swin_base, cvt-13/cvt-21"
        )

    mlp_dims = _cfg_get(cfg, ["MODEL", "HEAD", "MLP_DIMS"], [512, 256])
    mlp_dropout = _cfg_get(cfg, ["MODEL", "HEAD", "DROPOUT"], [0.2, 0.2])
    head_norm, head_norm_groups = _resolve_module_norm(
        cfg,
        module_name="HEAD",
        norm_paths=(["MODEL", "HEAD", "NORM"],),
        norm_group_paths=(["MODEL", "HEAD", "NORM_GROUPS"],),
        global_norm=global_norm,
        global_norm_groups=global_norm_groups,
    )
    mlp_activation = _resolve_module_activation(
        cfg,
        module_name="HEAD",
        activation_paths=(["MODEL", "HEAD", "ACTIVATION"],),
        global_activation=global_activation,
    )
    backbone_feature_adapter = None
    feature_adapter = None
    feature_names = None
    branch_feature_names = None
    branch_in_channels = None
    visual_branch = None
    structural_branch = None

    if fpn_enabled:
        if not hasattr(backbone, "multi_scale_out_channels"):
            raise ValueError("Enabled FPN requires backbone.multi_scale_out_channels")

        fpn_in_channels = dict(getattr(backbone, "multi_scale_out_channels"))
        if rotation_enabled:
            backbone_feature_adapter = MultiScaleOrientationAdapter(
                feature_names=rotation_feature_names,
                in_channels=fpn_in_channels,
                out_channels=rotation_out_channels,
                implementation=rotation_impl,
                group=rotation_group,
                num_angles=rotation_num_angles,
                kernel_size=rotation_kernel_size,
                norm=rotation_norm,
                norm_groups=rotation_norm_groups,
                activation=rotation_activation,
                apply_orientation=True,
            )
            fpn_in_channels = getattr(backbone_feature_adapter, "out_channels")

        feature_adapter = FeaturePyramidNetwork(
            in_channels=fpn_in_channels,
            out_channels=fpn_out_channels,
            norm=fpn_norm,
            norm_groups=fpn_norm_groups,
            activation=fpn_activation,
            upsample_mode=fpn_upsample_mode,
        )
        feature_names = list(fpn_out_features)
        branch_feature_names = list(feature_names)
        branch_in_channels = int(fpn_out_channels)

    elif visual_branch_enabled or structural_branch_enabled:
        if not hasattr(backbone, "out_channels"):
            raise ValueError("Backbone feature branches require backbone.out_channels")
        feature_names = ["backbone"]
        branch_feature_names = list(feature_names)
        branch_in_channels = int(getattr(backbone, "out_channels"))

    if visual_branch_enabled:
        if branch_feature_names is None or branch_in_channels is None:
            raise ValueError("visual branch requires named branch features")
        visual_branch = MultiScalePoolingProjector(
            feature_names=branch_feature_names,
            in_channels=branch_in_channels,
            mlp_dims=fpn_branch_dims,
            dropout=fpn_branch_dropout,
            activation=visual_branch_activation,
            norm=visual_branch_norm,
            norm_groups=visual_branch_norm_groups,
            pool_mode="avgmax",
        )

    if structural_branch_enabled:
        if branch_in_channels is None:
            raise ValueError("structural branch requires branch input channels")
        structural_branch = StructuralBranch(
            feature_names=structural_branch_features,
            in_channels=branch_in_channels,
            num_targets=structural_branch_target_dim,
            predictor_dims=structural_branch_predictor_dims,
            dropout=structural_branch_dropout,
            activation=structural_branch_activation,
            norm=structural_branch_norm,
            norm_groups=structural_branch_norm_groups,
            pool_mode="avgmax",
        )

    model = GalaxyClassifier(
        backbone=backbone,
        num_classes=num_classes,
        mlp_dims=mlp_dims,
        mlp_dropout=mlp_dropout,
        mlp_activation=mlp_activation,
        head_norm=head_norm,
        head_norm_groups=head_norm_groups,
        backbone_feature_adapter=backbone_feature_adapter,
        feature_adapter=feature_adapter,
        feature_names=feature_names,
        visual_branch=visual_branch,
        structural_branch=structural_branch,
    )

    if local_weights_path is not None:
        _load_pretrained_from_path(model, local_weights_path)
    if remote_weights_url is not None:
        _load_pretrained_from_url(model, remote_weights_url)
    if freeze_backbone:
        freeze_fn = getattr(model, "set_freeze_backbone", None)
        if callable(freeze_fn):
            freeze_fn(True)
        else:
            for param in model.backbone.parameters():
                param.requires_grad = False
            model.backbone.eval()

    return model
