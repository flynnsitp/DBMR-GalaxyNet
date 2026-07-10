from __future__ import annotations

import random
from typing import Any, Mapping, Sequence

import torch
from torchvision import transforms
from torchvision.transforms import InterpolationMode


def _cfg_get(cfg: Any, path: Sequence[str], default: Any = None) -> Any:
    """Best-effort nested getter for cfg objects or dicts."""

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


def _cfg_bool(cfg: Any, path: Sequence[str], default: bool = True) -> bool:
    value = _cfg_get(cfg, path, default)
    if isinstance(value, str):
        return value.strip().lower() not in {"0", "false", "no", "off", "none", ""}
    return bool(value)


def _is_cfg_set(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, str) and value.strip().lower() in {"", "none", "null"}:
        return False
    return True


def _cfg_optional_prob(cfg: Any, path: Sequence[str]) -> float | None:
    value = _cfg_get(cfg, path, None)
    if not _is_cfg_set(value):
        return None

    try:
        prob = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{'.'.join(path)} must be a probability in [0, 1]") from exc

    if not (0.0 <= prob <= 1.0):
        raise ValueError(f"{'.'.join(path)} must be in [0, 1], got {prob}")
    return prob


class RandomApplySome:
    """Apply up to `max_ops` transforms with a shared probability.

    If triggered (with probability `p`), it randomly selects N transforms (without
    replacement) where N is uniformly sampled from [1, max_ops], then applies
    them sequentially.
    """

    def __init__(self, ops: Sequence[Any], p: float = 0.5, max_ops: int = 3):
        self.ops = list(ops)
        self.p = float(p)
        self.max_ops = int(max_ops)

    def __call__(self, x):
        if not self.ops:
            return x
        if self.p <= 0:
            return x
        if random.random() >= self.p:
            return x

        max_k = max(1, min(self.max_ops, len(self.ops)))
        k = random.randint(1, max_k)
        chosen = random.sample(self.ops, k=k)
        for op in chosen:
            x = op(x)
        return x


class RandomApplyByProb:
    """Apply transforms independently by per-op probability, capped by max_ops."""

    def __init__(self, ops: Sequence[tuple[Any, float]], max_ops: int = 3):
        self.ops = [(op, float(prob)) for op, prob in ops if float(prob) > 0.0]
        self.max_ops = int(max_ops)

    def __call__(self, x):
        if not self.ops or self.max_ops <= 0:
            return x

        chosen = [
            (idx, op)
            for idx, (op, prob) in enumerate(self.ops)
            if random.random() < prob
        ]
        if not chosen:
            return x

        if len(chosen) > self.max_ops:
            keep = set(random.sample(range(len(chosen)), k=self.max_ops))
            chosen = [item for pos, item in enumerate(chosen) if pos in keep]

        for _, op in chosen:
            x = op(x)
        return x


class GaussianNoise:
    """Add Gaussian noise to a tensor image (expects float tensor in [0, 1])."""

    def __init__(self, std: float = 0.05, mean: float = 0.0, clamp: bool = True):
        self.std = float(std)
        self.mean = float(mean)
        self.clamp = bool(clamp)

    def __call__(self, x):
        if not torch.is_tensor(x):
            return x
        if self.std <= 0:
            return x

        noise = torch.randn_like(x) * self.std + self.mean
        x = x + noise
        if self.clamp:
            x = x.clamp(0.0, 1.0)
        return x


def build_transforms(cfg: Any, is_train: bool = True):
    """Build torchvision transforms from cfg.

    Expected cfg blocks (minimal):
    - AUGMENT: {INPUT_SIZE, MEAN, STD, ...}

    The function is resilient to missing keys and uses sensible defaults.
    """

    input_size = int(_cfg_get(cfg, ["AUGMENT", "INPUT_SIZE"], 224))
    mean = _cfg_get(cfg, ["AUGMENT", "MEAN"], [0.485, 0.456, 0.406])
    std = _cfg_get(cfg, ["AUGMENT", "STD"], [0.229, 0.224, 0.225])

    resize_interpolation = _cfg_get(cfg, ["AUGMENT", "RESIZE_INTERPOLATION"], "bicubic")
    if isinstance(resize_interpolation, str):
        interp = resize_interpolation.strip().lower()
        if interp == "bilinear":
            resize_interpolation_mode = InterpolationMode.BILINEAR
        elif interp == "nearest":
            resize_interpolation_mode = InterpolationMode.NEAREST
        else:
            resize_interpolation_mode = InterpolationMode.BICUBIC
    else:
        resize_interpolation_mode = InterpolationMode.BICUBIC

    base_ops = [
        transforms.Resize((input_size, input_size), interpolation=resize_interpolation_mode),
    ]

    if is_train:
        aug_prob = float(_cfg_get(cfg, ["AUGMENT", "TRAIN", "AUG_PROB"], 0.5))
        aug_max_ops = int(_cfg_get(cfg, ["AUGMENT", "TRAIN", "AUG_MAX_OPS"], 3))

        # Missing augmentation switches remain enabled for backward compatibility.
        enable_rotation = _cfg_bool(cfg, ["AUGMENT", "TRAIN", "ENABLE_RANDOM_ROTATION"], True)
        enable_hflip = _cfg_bool(cfg, ["AUGMENT", "TRAIN", "ENABLE_HFLIP"], True) and _cfg_bool(
            cfg, ["AUGMENT", "TRAIN", "HFLIP"], True
        )
        enable_vflip = _cfg_bool(cfg, ["AUGMENT", "TRAIN", "ENABLE_VFLIP"], True) and _cfg_bool(
            cfg, ["AUGMENT", "TRAIN", "VFLIP"], True
        )
        enable_color_jitter = _cfg_bool(cfg, ["AUGMENT", "TRAIN", "ENABLE_COLOR_JITTER"], True)
        enable_gaussian_blur = _cfg_bool(cfg, ["AUGMENT", "TRAIN", "ENABLE_GAUSSIAN_BLUR"], True)
        enable_grayscale = _cfg_bool(
            cfg, ["AUGMENT", "TRAIN", "ENABLE_RANDOM_GRAYSCALE"], True
        ) and _cfg_bool(cfg, ["AUGMENT", "TRAIN", "RANDOM_GRAYSCALE"], True)
        enable_gaussian_noise = _cfg_bool(
            cfg, ["AUGMENT", "TRAIN", "ENABLE_GAUSSIAN_NOISE"], True
        )

        rotation_deg = _cfg_get(cfg, ["AUGMENT", "TRAIN", "RANDOM_ROTATION"], 360)
        cj_brightness = _cfg_get(cfg, ["AUGMENT", "TRAIN", "COLOR_JITTER_BRIGHTNESS"], 0.2)
        cj_contrast = _cfg_get(cfg, ["AUGMENT", "TRAIN", "COLOR_JITTER_CONTRAST"], 0.2)
        gb_kernel = int(_cfg_get(cfg, ["AUGMENT", "TRAIN", "GAUSSIAN_BLUR_KERNEL"], 3))
        gb_sigma = _cfg_get(cfg, ["AUGMENT", "TRAIN", "GAUSSIAN_BLUR_SIGMA"], (0.1, 1.0))
        noise_std = float(_cfg_get(cfg, ["AUGMENT", "TRAIN", "GAUSSIAN_NOISE_STD"], 0.05))
        noise_mean = float(_cfg_get(cfg, ["AUGMENT", "TRAIN", "GAUSSIAN_NOISE_MEAN"], 0.0))
        noise_clamp = bool(_cfg_get(cfg, ["AUGMENT", "TRAIN", "GAUSSIAN_NOISE_CLAMP"], True))

        per_op_probs = {
            "random_rotation": _cfg_optional_prob(
                cfg, ["AUGMENT", "TRAIN", "RANDOM_ROTATION_PROB"]
            ),
            "hflip": _cfg_optional_prob(cfg, ["AUGMENT", "TRAIN", "HFLIP_PROB"]),
            "vflip": _cfg_optional_prob(cfg, ["AUGMENT", "TRAIN", "VFLIP_PROB"]),
            "color_jitter": _cfg_optional_prob(
                cfg, ["AUGMENT", "TRAIN", "COLOR_JITTER_PROB"]
            ),
            "gaussian_blur": _cfg_optional_prob(
                cfg, ["AUGMENT", "TRAIN", "GAUSSIAN_BLUR_PROB"]
            ),
            "random_grayscale": _cfg_optional_prob(
                cfg, ["AUGMENT", "TRAIN", "RANDOM_GRAYSCALE_PROB"]
            ),
            "gaussian_noise": _cfg_optional_prob(
                cfg, ["AUGMENT", "TRAIN", "GAUSSIAN_NOISE_PROB"]
            ),
        }
        per_op_mode = any(prob is not None for prob in per_op_probs.values())

        aug_ops = []
        aug_ops_by_prob = []
        missing_prob_ops = []

        def add_aug(name: str, op: Any) -> None:
            if per_op_mode:
                prob = per_op_probs[name]
                if prob is None:
                    missing_prob_ops.append(name)
                    return
                if prob > 0:
                    aug_ops_by_prob.append((op, prob))
                return
            aug_ops.append(op)

        try:
            rot = float(rotation_deg)
        except (TypeError, ValueError):
            rot = 0.0
        if enable_rotation and rot > 0:
            add_aug(
                "random_rotation",
                transforms.RandomRotation(degrees=rot, interpolation=InterpolationMode.BILINEAR),
            )
        if enable_hflip:
            add_aug("hflip", transforms.RandomHorizontalFlip(p=1.0))
        if enable_vflip:
            add_aug("vflip", transforms.RandomVerticalFlip(p=1.0))

        try:
            b = float(cj_brightness)
            c = float(cj_contrast)
        except (TypeError, ValueError):
            b, c = 0.0, 0.0
        if enable_color_jitter and (b > 0 or c > 0):
            add_aug("color_jitter", transforms.ColorJitter(brightness=b, contrast=c))

        if enable_gaussian_blur and gb_kernel > 0:
            if gb_kernel % 2 == 0:
                gb_kernel += 1
            add_aug("gaussian_blur", transforms.GaussianBlur(kernel_size=gb_kernel, sigma=gb_sigma))

        if enable_grayscale:
            add_aug("random_grayscale", transforms.RandomGrayscale(p=1.0))

        if enable_gaussian_noise and noise_std > 0:
            add_aug(
                "gaussian_noise",
                GaussianNoise(std=noise_std, mean=noise_mean, clamp=noise_clamp),
            )

        if missing_prob_ops:
            names = ", ".join(sorted(missing_prob_ops))
            raise ValueError(
                "Per-op augmentation mode requires probabilities for all enabled ops. "
                f"Missing probabilities for: {names}"
            )

        ops = [
            *base_ops,
            transforms.ToTensor(),
        ]
        if per_op_mode and aug_ops_by_prob and aug_max_ops > 0:
            ops.append(RandomApplyByProb(aug_ops_by_prob, max_ops=aug_max_ops))
        elif aug_ops and aug_prob > 0 and aug_max_ops > 0:
            ops.append(RandomApplySome(aug_ops, p=aug_prob, max_ops=aug_max_ops))
        ops.append(transforms.Normalize(mean=mean, std=std))
        return transforms.Compose(ops)

    center_crop = _cfg_get(cfg, ["AUGMENT", "TEST", "CENTER_CROP"], True)
    center_crop_ratio = _cfg_get(cfg, ["AUGMENT", "TEST", "CENTER_CROP_RATIO"], 0.9)

    ops = [
        *base_ops,
    ]

    enabled: bool
    if isinstance(center_crop, bool):
        enabled = center_crop
    elif isinstance(center_crop, (int, float)):
        # Numeric CENTER_CROP values are legacy crop ratios.
        enabled = float(center_crop) > 0
        center_crop_ratio = float(center_crop)
    else:
        enabled = bool(center_crop)

    if enabled:
        try:
            ratio = float(center_crop_ratio)
        except (TypeError, ValueError):
            ratio = 0.9
        if not (0 < ratio <= 1):
            ratio = 0.9
        crop_size = max(1, min(input_size, int(round(input_size * ratio))))

        ops.append(transforms.CenterCrop(crop_size))
        ops.append(
            transforms.Resize((input_size, input_size), interpolation=resize_interpolation_mode)
        )

    ops += [
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ]
    return transforms.Compose(ops)
