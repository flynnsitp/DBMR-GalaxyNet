from __future__ import annotations

import json
import os
import random
import math
from dataclasses import dataclass
from typing import Any, Dict, List, Sequence, Tuple

import torch
import numpy as np
from PIL import Image
from PIL import ImageFilter
from torch.utils.data import Dataset

IMG_EXTS = {".jpg", ".jpeg", ".png"}


def _resolve_structural_json_path(path: str) -> str:
    if os.path.isfile(path):
        return path
    if os.path.basename(path).lower() == "structural.json":
        legacy_path = os.path.join(os.path.dirname(path), "geo.json")
        if os.path.isfile(legacy_path):
            return legacy_path
    return path


def _is_valid_class_dir(path: str) -> bool:
    name = os.path.basename(path)
    if name.startswith("."):
        return False
    return os.path.isdir(path)


def make_dataset(
    path: str, exts: Sequence[str] = tuple(IMG_EXTS), classes: Sequence[str] | None = None
) -> Tuple[List[Tuple[str, int]], List[str]]:
    """Build samples list from an ImageFolder-style directory.

    Directory structure:
      path/
        class_a/*.jpg
        class_b/*.png

    Args:
      path: root directory containing class subdirectories
      exts: valid file extensions
      classes: optional list of class names to use (in order). If provided,
               only these classes will be loaded and their indices will match
               the list order. If None, auto-discover all classes (sorted).

    Returns:
      samples: [(image_path, class_index), ...] (NOT shuffled)
      classes: [class_name0, class_name1, ...] (ordered as specified or sorted)
    """

    exts_lc = {e.lower() for e in exts}

    if classes is not None and len(classes) > 0:
        class_names = list(classes)
    else:
        class_names = [d for d in os.listdir(path) if _is_valid_class_dir(os.path.join(path, d))]
        class_names = sorted(class_names)

    samples: List[Tuple[str, int]] = []
    for class_index, class_name in enumerate(class_names):
        class_dir = os.path.join(path, class_name)
        for fname in sorted(os.listdir(class_dir)):
            fpath = os.path.join(class_dir, fname)
            if not os.path.isfile(fpath):
                continue
            ext = os.path.splitext(fname)[1].lower()
            if ext in exts_lc:
                samples.append((fpath, class_index))

    return samples, class_names


@dataclass(frozen=True)
class GalaxyZooMeta:
    classes: List[str]
    num_classes: int


class GalaxyZoo(Dataset):
    def __init__(
        self,
        root: str,
        mode: str = "train",
        transform=None,
        classes: Sequence[str] | None = None,
        *,
        extra_sample: bool = False,
        extra_sample_targets: Sequence[Any] | None = None,
        extra_sample_seed: int | None = None,
        structural_branch_json_path: str | None = None,
        structural_target_names: Sequence[str] | None = None,
        structural_include_auxiliary: bool = False,
        structural_normalization: str = "none",
        style_aug_enabled: bool = False,
        style_aug_dir: str | None = None,
        style_aug_prob: float = 0.5,
    ):
        self.root = root
        self.mode = mode
        base_samples, self.classes = make_dataset(os.path.join(root, mode), classes=classes)
        self.transform = transform
        self.meta = GalaxyZooMeta(classes=self.classes, num_classes=len(self.classes))
        requested_structural_json_path = (
            str(structural_branch_json_path).strip() if structural_branch_json_path else ""
        )
        self.structural_branch_json_path = (
            _resolve_structural_json_path(requested_structural_json_path)
            if requested_structural_json_path
            else ""
        )
        self.structural_include_auxiliary = bool(structural_include_auxiliary)
        self.structural_normalization = str(structural_normalization).strip().lower()
        self.structural_target_names: List[str] = []
        self.structural_target_dim = 0
        self._structural_index: Dict[str, Dict[str, Any]] = {}
        self._structural_mean: torch.Tensor | None = None
        self._structural_std: torch.Tensor | None = None
        self.style_aug_prob = float(style_aug_prob)
        if not (0.0 <= self.style_aug_prob <= 1.0):
            raise ValueError(
                f"style_aug_prob must be in [0, 1], got {self.style_aug_prob}"
            )
        self.style_aug_dir = (
            str(style_aug_dir).strip() if style_aug_dir else os.path.join(root, "train_styleaug")
        )
        self.style_aug_enabled = bool(style_aug_enabled) and (self.mode == "train")
        self._style_aug_paths: Dict[str, str] = {}

        self.base_samples: List[Tuple[str, int]] = list(base_samples)

        if self.style_aug_enabled:
            self._style_aug_paths = self._build_style_aug_paths(
                base_samples=self.base_samples,
                classes=self.classes,
                style_aug_dir=self.style_aug_dir,
            )

        self._extra_flags: List[bool] = [False] * len(self.base_samples)
        self.samples: List[Tuple[str, int]] = list(self.base_samples)

        enabled = bool(extra_sample) and (self.mode == "train")
        if enabled and extra_sample_targets:
            rng = random.Random(int(extra_sample_seed) if extra_sample_seed is not None else None)
            extra_samples, extra_flags = self._build_extra_samples(
                base_samples=self.base_samples,
                classes=self.classes,
                targets=extra_sample_targets,
                rng=rng,
            )
            if extra_samples:
                self.samples.extend(extra_samples)
                self._extra_flags.extend(extra_flags)

        if self.structural_branch_json_path:
            self._init_structural_branch(
                target_names=structural_target_names,
                include_auxiliary=self.structural_include_auxiliary,
                normalization=self.structural_normalization,
            )

    @staticmethod
    def _build_style_aug_paths(
        *,
        base_samples: Sequence[Tuple[str, int]],
        classes: Sequence[str],
        style_aug_dir: str,
    ) -> Dict[str, str]:
        """Map each original train sample to its same-class style image."""

        if not os.path.isdir(style_aug_dir):
            raise FileNotFoundError(f"Style augmentation directory not found: {style_aug_dir}")

        missing_class_dirs = [
            class_name
            for class_name in classes
            if not os.path.isdir(os.path.join(style_aug_dir, class_name))
        ]
        if missing_class_dirs:
            raise FileNotFoundError(
                "Style augmentation class directories missing under "
                f"{style_aug_dir}: {missing_class_dirs}"
            )

        style_paths: Dict[str, str] = {}
        missing_images: List[str] = []
        for image_path, label in base_samples:
            class_name = classes[int(label)]
            image_name = os.path.basename(image_path)
            style_path = os.path.join(style_aug_dir, class_name, image_name)
            if not os.path.isfile(style_path):
                missing_images.append(os.path.join(class_name, image_name))
                continue
            style_paths[str(image_path)] = style_path

        if missing_images:
            preview = ", ".join(missing_images[:10])
            if len(missing_images) > 10:
                preview += ", ..."
            raise FileNotFoundError(
                "Missing style augmentation images for "
                f"{len(missing_images)} training samples under {style_aug_dir}: {preview}"
            )

        return style_paths

    def _select_image_path(self, image_path: str) -> str:
        if self.style_aug_enabled and random.random() < self.style_aug_prob:
            return self._style_aug_paths[str(image_path)]
        return image_path

    @staticmethod
    def _load_structural_entries(json_path: str) -> List[Dict[str, Any]]:
        with open(json_path, "r", encoding="utf-8") as f:
            payload = json.load(f)

        if not isinstance(payload, list):
            raise ValueError("structural branch json must contain a list of records")

        out: List[Dict[str, Any]] = []
        for item in payload:
            if isinstance(item, dict):
                out.append(item)
        return out

    @staticmethod
    def _resolve_target_names(
        entries: Sequence[Dict[str, Any]],
        *,
        target_names: Sequence[str] | None,
        include_auxiliary: bool,
    ) -> List[str]:
        if target_names is not None and len(target_names) > 0:
            return [str(name) for name in target_names]

        for entry in entries:
            if str(entry.get("status", "")).lower() != "ok":
                continue
            features = entry.get("features")
            auxiliary = entry.get("auxiliary")
            if not isinstance(features, dict):
                continue
            names = [str(name) for name in features.keys()]
            if include_auxiliary and isinstance(auxiliary, dict):
                names.extend(str(name) for name in auxiliary.keys())
            if names:
                return names

        return []

    @staticmethod
    def _extract_structural_values(
        entry: Dict[str, Any],
        *,
        target_names: Sequence[str],
    ) -> Tuple[List[float], bool]:
        if str(entry.get("status", "")).lower() != "ok":
            return [], False

        features = entry.get("features")
        auxiliary = entry.get("auxiliary")
        features = features if isinstance(features, dict) else {}
        auxiliary = auxiliary if isinstance(auxiliary, dict) else {}

        values: List[float] = []
        for name in target_names:
            if name in features:
                value = features[name]
            elif name in auxiliary:
                value = auxiliary[name]
            else:
                return [], False

            try:
                values.append(float(value))
            except (TypeError, ValueError):
                return [], False

        return values, True

    def _init_structural_branch(
        self,
        *,
        target_names: Sequence[str] | None,
        include_auxiliary: bool,
        normalization: str,
    ) -> None:
        if not os.path.isfile(self.structural_branch_json_path):
            raise FileNotFoundError(
                f"Structural branch json not found: {self.structural_branch_json_path}"
            )

        entries = self._load_structural_entries(self.structural_branch_json_path)
        self._structural_index = {
            str(item.get("image_name", "")).strip(): item
            for item in entries
            if str(item.get("image_name", "")).strip()
        }

        self.structural_target_names = self._resolve_target_names(
            entries,
            target_names=target_names,
            include_auxiliary=include_auxiliary,
        )
        self.structural_target_dim = len(self.structural_target_names)

        if self.structural_target_dim <= 0:
            raise ValueError("Failed to resolve structural branch target names from json/config")

        if normalization not in {"", "none", "zscore"}:
            raise ValueError(
                f"Unsupported structural_normalization={normalization}. Use 'none' or 'zscore'"
            )

        if normalization == "zscore":
            vectors: List[torch.Tensor] = []
            for entry in entries:
                values, valid = self._extract_structural_values(
                    entry,
                    target_names=self.structural_target_names,
                )
                if valid:
                    vectors.append(torch.tensor(values, dtype=torch.float32))

            if not vectors:
                raise ValueError(
                    "No valid structural branch entries available for zscore normalization"
                )

            stacked = torch.stack(vectors, dim=0)
            self._structural_mean = stacked.mean(dim=0)
            self._structural_std = stacked.std(dim=0, unbiased=False).clamp_min(1e-6)

    def _get_structural_target(self, image_path: str) -> Tuple[torch.Tensor, bool]:
        if self.structural_target_dim <= 0:
            return torch.zeros((0,), dtype=torch.float32), False

        image_name = os.path.basename(image_path)
        entry = self._structural_index.get(image_name)
        if entry is None:
            return torch.zeros((self.structural_target_dim,), dtype=torch.float32), False

        values, valid = self._extract_structural_values(
            entry,
            target_names=self.structural_target_names,
        )
        if not valid:
            return torch.zeros((self.structural_target_dim,), dtype=torch.float32), False

        target = torch.tensor(values, dtype=torch.float32)
        if self._structural_mean is not None and self._structural_std is not None:
            target = (target - self._structural_mean) / self._structural_std
        return target, True

    @staticmethod
    def _parse_targets(targets: Sequence[Any]) -> List[Tuple[str, float]]:
        parsed: List[Tuple[str, float]] = []
        for item in targets:
            if item is None:
                continue

            name = None
            ratio = None
            if isinstance(item, (list, tuple)) and len(item) >= 2:
                name = item[0]
                ratio = item[1]
            elif isinstance(item, dict):
                d: Dict[str, Any] = item
                name = d.get("class", d.get("name"))
                ratio = d.get("ratio", d.get("target_ratio"))

            if name is None or ratio is None:
                continue

            try:
                ratio_f = float(ratio)
            except (TypeError, ValueError):
                continue
            parsed.append((str(name), ratio_f))

        return parsed

    @classmethod
    def _build_extra_samples(
        cls,
        *,
        base_samples: List[Tuple[str, int]],
        classes: List[str],
        targets: Sequence[Any],
        rng: random.Random,
    ) -> Tuple[List[Tuple[str, int]], List[bool]]:
        """Create extra duplicated samples for specified classes.

        For each target (class_name, ratio), we ensure:
          count(class) >= ceil(ratio * original_total)
        where original_total is the number of samples in base_samples.

        Extra samples are produced by duplicating file paths; actual image diversity
        comes from additional per-sample augmentations in __getitem__.
        """

        parsed = cls._parse_targets(targets)
        if not parsed:
            return [], []

        original_total = len(base_samples)
        if original_total <= 0:
            return [], []

        paths_by_label: Dict[int, List[str]] = {}
        counts: Dict[int, int] = {}
        for p, y in base_samples:
            paths_by_label.setdefault(int(y), []).append(p)
            counts[int(y)] = counts.get(int(y), 0) + 1

        extra_samples: List[Tuple[str, int]] = []
        extra_flags: List[bool] = []

        for class_name, ratio in parsed:
            if class_name not in classes:
                raise ValueError(
                    f"Unknown class '{class_name}' in extra_sample_targets. "
                    f"Available: {classes}"
                )
            if ratio <= 0:
                continue

            label = int(classes.index(class_name))
            cur = int(counts.get(label, 0))
            desired = int(math.ceil(float(ratio) * float(original_total)))
            if cur >= desired:
                continue

            pool = paths_by_label.get(label, [])
            if not pool:
                continue

            need = desired - cur
            for _ in range(need):
                p = rng.choice(pool)
                extra_samples.append((p, label))
                extra_flags.append(True)

        return extra_samples, extra_flags

    @staticmethod
    def _extra_augment(image: Image.Image) -> Image.Image:
        """Extra augmentations used ONLY for oversampled items."""

        if random.random() < 0.9:
            angle = random.uniform(-180.0, 180.0)
            resample = getattr(getattr(Image, "Resampling", None), "BILINEAR", 2)
            image = image.rotate(angle, resample=resample)  # type: ignore[arg-type]

        if random.random() < 0.5:
            radius = random.uniform(0.2, 1.5)
            image = image.filter(ImageFilter.GaussianBlur(radius=radius))

        if random.random() < 0.6:
            arr = np.asarray(image).astype(np.float32)
            std = random.uniform(5.0, 20.0)
            noise = np.random.normal(0.0, std, size=arr.shape).astype(np.float32)
            arr = np.clip(arr + noise, 0.0, 255.0).astype(np.uint8)
            image = Image.fromarray(arr, mode="RGB")

        return image

    def __getitem__(self, index: int):
        original_image_path, label = self.samples[index]
        selected_image_path = self._select_image_path(original_image_path)
        image = Image.open(selected_image_path).convert("RGB")

        if index < len(self._extra_flags) and self._extra_flags[index]:
            image = self._extra_augment(image)

        if self.transform is not None:
            image = self.transform(image)

        if self.structural_branch_json_path:
            structural_target, structural_valid = self._get_structural_target(original_image_path)
            return {
                "image": image,
                "label": int(label),
                "image_path": original_image_path,
                "image_name": os.path.basename(original_image_path),
                "structural_target": structural_target,
                "structural_valid": bool(structural_valid),
            }

        return image, label

    def __len__(self) -> int:
        return len(self.samples)

    @staticmethod
    def collate_fn(batch):
        if len(batch) > 0 and isinstance(batch[0], dict):
            images: List[torch.Tensor] = []
            labels: List[int] = []
            image_paths: List[str] = []
            image_names: List[str] = []
            structural_targets: List[torch.Tensor] = []
            structural_valid: List[bool] = []

            for sample in batch:
                images.append(sample["image"])
                labels.append(int(sample["label"]))
                image_paths.append(str(sample.get("image_path", "")))
                image_names.append(str(sample.get("image_name", "")))
                if "structural_target" in sample:
                    structural_targets.append(sample["structural_target"])
                    structural_valid.append(bool(sample.get("structural_valid", False)))

            out = {
                "images": torch.stack(images, dim=0),
                "labels": torch.tensor(labels, dtype=torch.long),
                "image_paths": image_paths,
                "image_names": image_names,
            }
            if structural_targets:
                out["structural_target"] = torch.stack(structural_targets, dim=0)
                out["structural_valid"] = torch.tensor(structural_valid, dtype=torch.bool)
            return out

        images: List[torch.Tensor] = []
        labels: List[int] = []

        for image, label in batch:
            images.append(image)
            labels.append(int(label))

        images_t = torch.stack(images, dim=0)
        labels_t = torch.tensor(labels, dtype=torch.long)

        return images_t, labels_t
