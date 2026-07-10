from __future__ import annotations

import os
from typing import Optional, Sequence

import yaml
from yacs.config import CfgNode as CN


_LEGACY_CONFIG_PATHS = {
    "DATASET.GEOMETRIC_PRIOR": "DATASET.STRUCTURAL_BRANCH",
    "MODEL.APPLY_NORM_ACT_TO.GEOMETRIC_PRIOR": "MODEL.APPLY_NORM_ACT_TO.STRUCTURAL_BRANCH",
    "MODEL.GEOMETRIC_PRIOR": "MODEL.STRUCTURAL_BRANCH",
    "MODEL.LOSS.GEOMETRIC_TYPE": "MODEL.LOSS.STRUCTURAL_TYPE",
    "MODEL.LOSS.GEOMETRIC_WEIGHT": "MODEL.LOSS.STRUCTURAL_WEIGHT",
    "MODEL.LOSS.GEOMETRIC_BETA": "MODEL.LOSS.STRUCTURAL_BETA",
    "MODEL.LOSS.GEOMETRIC_WARMUP_EPOCHS": "MODEL.LOSS.STRUCTURAL_WARMUP_EPOCHS",
    "TEST.FEATURE_EXPORT.GEOMETRIC_FILENAME": "TEST.FEATURE_EXPORT.STRUCTURAL_FILENAME",
}


def _migrate_config_path(path: str) -> str:
    for legacy_path, structural_path in _LEGACY_CONFIG_PATHS.items():
        if path == legacy_path:
            return structural_path
        if path.startswith(legacy_path + "."):
            return structural_path + path[len(legacy_path) :]
    return path


def _migrate_legacy_config_dict(node, path: tuple[str, ...] = ()):
    if not isinstance(node, dict):
        return node

    migrated = {}
    for key, value in node.items():
        current_path = (*path, str(key))
        dotted_path = ".".join(current_path)
        migrated_path = _migrate_config_path(dotted_path).split(".")
        migrated_key = migrated_path[-1]
        migrated[migrated_key] = _migrate_legacy_config_dict(
            value,
            (*path, migrated_key),
        )
    return migrated


def _normalize_cli_opts(opts: Sequence[str]) -> list[str]:
    normalized = []
    for idx, value in enumerate(opts):
        if idx % 2 == 0 and isinstance(value, str):
            normalized.append(_migrate_config_path(value))
            continue
        if isinstance(value, str):
            lowered = value.strip().lower()
            if lowered in {"true", "false"}:
                normalized.append(lowered.capitalize())
                continue
        normalized.append(value)
    return normalized


def _merge_with_base(cfg, cfg_file: str) -> None:
    """Merge a yaml into yacs cfg, recursively merging BASE first.

    YAML example:
      BASE: ["base.yaml"]
    """

    with open(cfg_file, "r", encoding="utf-8") as f:
        yaml_cfg = yaml.safe_load(f) or {}

    for base in yaml_cfg.pop("BASE", [""]):
        if base:
            _merge_with_base(cfg, os.path.join(os.path.dirname(cfg_file), base))

    cfg.merge_from_other_cfg(CN(_migrate_legacy_config_dict(yaml_cfg)))


def update_config(cfg, args) -> None:
    """Update yacs cfg from args.

    Expected args:
      - args.cfg: path to yaml file
      - args.opts: list[str] overrides for cfg.merge_from_list
    """

    cfg.defrost()
    _merge_with_base(cfg, args.cfg)

    opts: Optional[Sequence[str]] = getattr(args, "opts", None)
    if opts:
        cfg.merge_from_list(_normalize_cli_opts(opts))

    cfg.freeze()


def save_config(cfg, path: str) -> None:
    """Save merged yacs cfg to a file."""

    with open(path, "w", encoding="utf-8") as f:
        f.write(cfg.dump())
