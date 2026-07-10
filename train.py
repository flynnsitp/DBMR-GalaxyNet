"""Training entrypoint.

We will fill in:
- config loading (yaml)
- dataset + dataloader
- model (backbone + wrapper)
- loss, optimizer, scheduler
- training loop + logging + checkpoints
"""

from __future__ import annotations

from collections.abc import Mapping
import csv
import gc
import logging
import math
import os
import random
import time
from typing import Optional, Sequence

import numpy as np

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from config import get_cfg_defaults, update_config
from dataset import GalaxyZoo
from dataset.transform import build_transforms
from loss import build_criterion
from models import build_model
from utils import (
    accuracy_top1,
    init_train_run,
    log_metrics,
    log_run_summary,
    parse_train_args,
    update_confusion_matrix,
)


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _get_dataset_num_classes(train_set) -> int | None:
    classes = getattr(train_set, "classes", None)
    if classes is not None:
        try:
            n = int(len(classes))
            return n if n > 0 else None
        except Exception:
            pass

    meta = getattr(train_set, "meta", None)
    n = getattr(meta, "num_classes", None)
    if n is None:
        return None
    try:
        n = int(n)
    except Exception:
        return None
    return n if n > 0 else None


def _get_class_names(train_set) -> list[str] | None:
    classes = getattr(train_set, "classes", None)
    if classes is not None:
        try:
            return list(classes)
        except Exception:
            return None

    meta = getattr(train_set, "meta", None)
    classes_meta = getattr(meta, "classes", None)
    if classes_meta is None:
        return None
    try:
        return list(classes_meta)
    except Exception:
        return None


def _sync_num_classes_from_dataset(cfg, *, train_set, logger: logging.Logger) -> int | None:
    """Treat YAML as source-of-truth; validate dataset num_classes.

    - If cfg.DATASET.NUM_CLASSES <= 0, set it from dataset (rare).
    - If cfg.DATASET.NUM_CLASSES > 0 but mismatches dataset, raise (no silent override).
    """

    ds_num_classes = _get_dataset_num_classes(train_set)
    if ds_num_classes is None:
        return None

    cfg_num_classes = int(getattr(cfg.DATASET, "NUM_CLASSES", 0))
    if cfg_num_classes <= 0:
        logger.info(
            "[info] cfg.DATASET.NUM_CLASSES is not set; using dataset num_classes=%d",
            ds_num_classes,
        )
        cfg.defrost()
        cfg.DATASET.NUM_CLASSES = int(ds_num_classes)
        cfg.freeze()
        return ds_num_classes

    if cfg_num_classes != ds_num_classes:
        raise ValueError(
            f"cfg.DATASET.NUM_CLASSES={cfg_num_classes} != dataset num_classes={ds_num_classes}. "
            "Please fix your yaml (DATASET.NUM_CLASSES / DATASET.CLASSES) to match the dataset."
        )

    return ds_num_classes


def _seed_worker(worker_id: int) -> None:
    worker_seed = (torch.initial_seed() + worker_id) % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def _move_batch_to_device(batch, device: str):
    if isinstance(batch, Mapping):
        moved = {}
        for key, value in batch.items():
            if torch.is_tensor(value):
                moved[key] = value.to(device, non_blocking=True)
            else:
                moved[key] = value
        return moved

    images, labels = batch
    return {
        "images": images.to(device, non_blocking=True),
        "labels": labels.to(device, non_blocking=True),
    }


def _extract_images_labels(batch) -> tuple[torch.Tensor, torch.Tensor]:
    if not isinstance(batch, Mapping):
        raise ValueError("Expected normalized mapping batch")

    images = batch.get("images")
    labels = batch.get("labels")
    if not isinstance(images, torch.Tensor) or not isinstance(labels, torch.Tensor):
        raise ValueError("Batch must contain tensor keys 'images' and 'labels'")
    return images, labels


def _sync_structural_branch_from_dataset(cfg, *, train_set, logger: logging.Logger) -> int:
    structural_cfg = getattr(getattr(cfg, "MODEL", None), "STRUCTURAL_BRANCH", None)
    if structural_cfg is None or not bool(getattr(structural_cfg, "ENABLED", False)):
        return 0

    target_dim = int(getattr(train_set, "structural_target_dim", 0) or 0)
    target_names = list(getattr(train_set, "structural_target_names", []) or [])
    if target_dim <= 0:
        raise ValueError(
            "Structural branch is enabled but dataset did not provide valid target metadata"
        )

    logger.info("structural branch targets=%d | names=%s", target_dim, target_names)
    cfg.defrost()
    cfg.DATASET.STRUCTURAL_BRANCH.TARGET_NAMES = list(target_names)
    cfg.freeze()
    return target_dim


def _compute_structural_loss_weight(cfg, *, epoch: int) -> float:
    loss_cfg = getattr(getattr(cfg, "MODEL", None), "LOSS", None)
    if loss_cfg is None:
        return 0.0

    structural_weight = float(getattr(loss_cfg, "STRUCTURAL_WEIGHT", 0.0))
    if structural_weight <= 0.0:
        return 0.0

    warmup_epochs = int(getattr(loss_cfg, "STRUCTURAL_WARMUP_EPOCHS", 0) or 0)
    if warmup_epochs <= 0:
        return structural_weight

    progress = min(max(int(epoch), 0), warmup_epochs) / float(warmup_epochs)
    return structural_weight * progress


def _set_criterion_structural_weight(criterion: nn.Module, weight: float) -> None:
    setter = getattr(criterion, "set_structural_loss_weight", None)
    if callable(setter):
        setter(float(weight))


def _init_loss_meter() -> dict[str, float]:
    return {
        "loss_total_sum": 0.0,
        "loss_cls_sum": 0.0,
        "loss_structural_sum": 0.0,
        "loss_structural_weighted_sum": 0.0,
        "sample_count": 0.0,
        "structural_valid_count": 0.0,
        "structural_weight": 0.0,
    }


def _update_loss_meter(
    loss_meter: dict[str, float],
    loss_items: Mapping[str, object],
    *,
    batch_size: int,
) -> None:
    loss_meter["sample_count"] += float(batch_size)
    loss_meter["loss_total_sum"] += float(loss_items.get("loss_total", 0.0)) * float(batch_size)
    loss_meter["loss_cls_sum"] += float(loss_items.get("loss_cls", 0.0)) * float(batch_size)
    loss_meter["structural_weight"] = float(loss_items.get("structural_weight", loss_meter["structural_weight"]))

    structural_valid_count = int(loss_items.get("structural_valid_count", 0) or 0)
    loss_meter["structural_valid_count"] += float(structural_valid_count)
    if structural_valid_count > 0:
        loss_meter["loss_structural_sum"] += float(loss_items.get("loss_structural", 0.0)) * float(
            structural_valid_count
        )
        loss_meter["loss_structural_weighted_sum"] += float(
            loss_items.get("loss_structural_weighted", 0.0)
        ) * float(structural_valid_count)


def _finalize_loss_meter(loss_meter: Mapping[str, float]) -> dict[str, float]:
    sample_count = max(1.0, float(loss_meter.get("sample_count", 0.0)))
    structural_valid_count = float(loss_meter.get("structural_valid_count", 0.0))
    structural_denom = max(1.0, structural_valid_count)
    return {
        "loss_total": float(loss_meter.get("loss_total_sum", 0.0)) / sample_count,
        "loss_cls": float(loss_meter.get("loss_cls_sum", 0.0)) / sample_count,
        "loss_structural": (
            float(loss_meter.get("loss_structural_sum", 0.0)) / structural_denom
            if structural_valid_count > 0
            else 0.0
        ),
        "loss_structural_weighted": (
            float(loss_meter.get("loss_structural_weighted_sum", 0.0)) / structural_denom
            if structural_valid_count > 0
            else 0.0
        ),
        "structural_valid_count": structural_valid_count,
        "structural_weight": float(loss_meter.get("structural_weight", 0.0)),
    }


_LOSS_HISTORY_COLUMNS = (
    "epoch",
    "lr",
    "structural_weight",
    "train_loss_total",
    "train_loss_cls",
    "train_loss_structural",
    "train_loss_structural_weighted",
    "train_structural_valid_count",
    "val_loss_total",
    "val_loss_cls",
    "val_loss_structural",
    "val_loss_structural_weighted",
    "val_structural_valid_count",
)


def _loss_stat(loss_stats: Mapping[str, object], key: str) -> float:
    return float(loss_stats.get(key, 0.0) or 0.0)


def _build_loss_history_row(
    *,
    epoch: int,
    lr: float,
    structural_weight: float,
    train_loss_stats: Mapping[str, object],
    val_loss_stats: Mapping[str, object],
) -> dict[str, float | int]:
    return {
        "epoch": int(epoch),
        "lr": float(lr),
        "structural_weight": float(structural_weight),
        "train_loss_total": _loss_stat(train_loss_stats, "loss_total"),
        "train_loss_cls": _loss_stat(train_loss_stats, "loss_cls"),
        "train_loss_structural": _loss_stat(train_loss_stats, "loss_structural"),
        "train_loss_structural_weighted": _loss_stat(train_loss_stats, "loss_structural_weighted"),
        "train_structural_valid_count": int(round(_loss_stat(train_loss_stats, "structural_valid_count"))),
        "val_loss_total": _loss_stat(val_loss_stats, "loss_total"),
        "val_loss_cls": _loss_stat(val_loss_stats, "loss_cls"),
        "val_loss_structural": _loss_stat(val_loss_stats, "loss_structural"),
        "val_loss_structural_weighted": _loss_stat(val_loss_stats, "loss_structural_weighted"),
        "val_structural_valid_count": int(round(_loss_stat(val_loss_stats, "structural_valid_count"))),
    }


def _write_loss_history_csv(path: str, rows: Sequence[Mapping[str, object]]) -> None:
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(_LOSS_HISTORY_COLUMNS))
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row.get(column, "") for column in _LOSS_HISTORY_COLUMNS})


def _plot_loss_history(path: str, rows: Sequence[Mapping[str, object]]) -> None:
    if not rows:
        return

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def values(key: str) -> list[float]:
        return [float(row.get(key, 0.0) or 0.0) for row in rows]

    epochs = [int(row.get("epoch", 0) or 0) for row in rows]
    figure, axes = plt.subplots(2, 1, figsize=(8.0, 7.0), sharex=True)

    axes[0].plot(epochs, values("train_loss_total"), marker="o", linewidth=1.8, label="train total")
    axes[0].plot(epochs, values("val_loss_total"), marker="o", linewidth=1.8, label="val total")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Total Loss by Epoch")
    axes[0].grid(True, linestyle="--", alpha=0.35)
    axes[0].legend()

    axes[1].plot(epochs, values("train_loss_cls"), marker="o", linewidth=1.8, label="train cls")
    axes[1].plot(epochs, values("val_loss_cls"), marker="o", linewidth=1.8, label="val cls")
    axes[1].plot(
        epochs,
        values("train_loss_structural_weighted"),
        marker="o",
        linewidth=1.8,
        label="train structural weighted",
    )
    axes[1].plot(
        epochs,
        values("val_loss_structural_weighted"),
        marker="o",
        linewidth=1.8,
        label="val structural weighted",
    )
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].set_title("Branch Loss by Epoch")
    axes[1].grid(True, linestyle="--", alpha=0.35)
    axes[1].legend()

    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def _save_loss_history(run_dir: str, rows: Sequence[Mapping[str, object]]) -> None:
    _write_loss_history_csv(os.path.join(run_dir, "loss_history.csv"), rows)
    _plot_loss_history(os.path.join(run_dir, "loss_curve.png"), rows)


_STRUCTURAL_PARAMETER_UNITS = {
    "half_light_radius": "pixel",
    "r20": "pixel",
    "r80": "pixel",
    "centroid_x": "pixel",
    "centroid_y": "pixel",
    "major_sigma": "pixel",
    "minor_sigma": "pixel",
    "mask_area": "pixel^2",
    "C": "dimensionless",
    "A": "dimensionless",
    "S": "dimensionless",
    "G": "dimensionless",
    "M20": "dimensionless",
    "ellipticity": "dimensionless",
    "sersic_n": "dimensionless",
    "B/T": "dimensionless",
    "shape_asymmetry": "dimensionless",
    "MID_M": "dimensionless",
    "MID_I": "dimensionless",
    "MID_D": "dimensionless",
    "color_gradient": "dimensionless",
}


def _structural_parameter_unit(name: str) -> str:
    return _STRUCTURAL_PARAMETER_UNITS.get(str(name), "-")


def _build_structural_regression_context(dataset) -> dict[str, object] | None:
    target_names = [str(name) for name in (getattr(dataset, "structural_target_names", []) or [])]
    target_dim = int(getattr(dataset, "structural_target_dim", 0) or len(target_names))
    if target_dim <= 0:
        return None

    if len(target_names) != target_dim:
        target_names = [
            target_names[i] if i < len(target_names) else str(i) for i in range(target_dim)
        ]

    mean = getattr(dataset, "_structural_mean", None)
    std = getattr(dataset, "_structural_std", None)
    if (
        torch.is_tensor(mean)
        and torch.is_tensor(std)
        and int(mean.numel()) == target_dim
        and int(std.numel()) == target_dim
    ):
        mean = mean.detach().cpu().to(torch.float64).reshape(1, target_dim)
        std = std.detach().cpu().to(torch.float64).reshape(1, target_dim)
    else:
        mean = None
        std = None

    return {
        "target_names": target_names,
        "target_dim": target_dim,
        "mean": mean,
        "std": std,
        "scale": "original",
    }


def _init_structural_regression_meter(target_dim: int) -> dict[str, object]:
    return {
        "count": 0,
        "sum_target": torch.zeros((target_dim,), dtype=torch.float64),
        "sum_target_sq": torch.zeros((target_dim,), dtype=torch.float64),
        "sum_abs_error": torch.zeros((target_dim,), dtype=torch.float64),
        "sum_sq_error": torch.zeros((target_dim,), dtype=torch.float64),
        "gt_min": torch.full((target_dim,), float("inf"), dtype=torch.float64),
        "gt_max": torch.full((target_dim,), float("-inf"), dtype=torch.float64),
        "pred_min": torch.full((target_dim,), float("inf"), dtype=torch.float64),
        "pred_max": torch.full((target_dim,), float("-inf"), dtype=torch.float64),
    }


def _maybe_denormalize_structural(
    values: torch.Tensor,
    *,
    context: Mapping[str, object],
) -> torch.Tensor:
    mean = context.get("mean")
    std = context.get("std")
    if torch.is_tensor(mean) and torch.is_tensor(std):
        mean = mean.to(dtype=values.dtype, device=values.device)
        std = std.to(dtype=values.dtype, device=values.device)
        return values * std + mean
    return values


def _update_structural_regression_meter(
    meter: dict[str, object],
    outputs,
    batch,
    *,
    context: Mapping[str, object],
) -> None:
    if not isinstance(outputs, Mapping) or not isinstance(batch, Mapping):
        return

    structural_output = outputs.get("structural_branch")
    if not isinstance(structural_output, Mapping):
        return

    predictions = structural_output.get("predictions")
    targets = batch.get("structural_target")
    valid = batch.get("structural_valid")
    if (
        not isinstance(predictions, torch.Tensor)
        or not isinstance(targets, torch.Tensor)
        or not isinstance(valid, torch.Tensor)
    ):
        return

    target_dim = int(context.get("target_dim", 0) or 0)
    if predictions.ndim != 2 or targets.ndim != 2:
        return
    if int(predictions.size(1)) != target_dim or int(targets.size(1)) != target_dim:
        return

    valid_mask = valid.reshape(-1).to(torch.bool)
    if not bool(valid_mask.any()):
        return

    pred = predictions[valid_mask].detach().cpu().to(torch.float64)
    target = targets[valid_mask].detach().cpu().to(torch.float64)
    pred = _maybe_denormalize_structural(pred, context=context)
    target = _maybe_denormalize_structural(target, context=context)

    errors = pred - target
    count = int(pred.size(0))
    meter["count"] = int(meter["count"]) + count
    meter["sum_target"] = meter["sum_target"] + target.sum(dim=0)
    meter["sum_target_sq"] = meter["sum_target_sq"] + target.square().sum(dim=0)
    meter["sum_abs_error"] = meter["sum_abs_error"] + errors.abs().sum(dim=0)
    meter["sum_sq_error"] = meter["sum_sq_error"] + errors.square().sum(dim=0)
    meter["gt_min"] = torch.minimum(meter["gt_min"], target.min(dim=0).values)
    meter["gt_max"] = torch.maximum(meter["gt_max"], target.max(dim=0).values)
    meter["pred_min"] = torch.minimum(meter["pred_min"], pred.min(dim=0).values)
    meter["pred_max"] = torch.maximum(meter["pred_max"], pred.max(dim=0).values)


def _finalize_structural_regression_meter(
    meter: Mapping[str, object],
    *,
    context: Mapping[str, object],
) -> dict[str, object]:
    count = int(meter.get("count", 0) or 0)
    target_names = [str(name) for name in (context.get("target_names", []) or [])]
    if count <= 0:
        return {
            "scale": str(context.get("scale", "original")),
            "valid_samples": 0,
            "rows": [],
        }

    sum_target = meter["sum_target"]
    sum_target_sq = meter["sum_target_sq"]
    sum_abs_error = meter["sum_abs_error"]
    sum_sq_error = meter["sum_sq_error"]
    gt_min = meter["gt_min"]
    gt_max = meter["gt_max"]
    pred_min = meter["pred_min"]
    pred_max = meter["pred_max"]

    sst = sum_target_sq - sum_target.square() / float(count)
    rows = []
    for idx, name in enumerate(target_names):
        mae = float((sum_abs_error[idx] / float(count)).item())
        rmse = float(torch.sqrt(sum_sq_error[idx] / float(count)).item())
        sse = float(sum_sq_error[idx].item())
        sst_i = float(sst[idx].item())
        r2 = float("nan")
        if count >= 2 and sst_i > 1e-12:
            r2 = 1.0 - (sse / sst_i)

        rows.append(
            {
                "id": idx,
                "parameter": name,
                "unit": _structural_parameter_unit(name),
                "n": count,
                "gt_min": float(gt_min[idx].item()),
                "gt_max": float(gt_max[idx].item()),
                "pred_min": float(pred_min[idx].item()),
                "pred_max": float(pred_max[idx].item()),
                "mae": mae,
                "rmse": rmse,
                "r2": r2,
            }
        )

    return {
        "scale": str(context.get("scale", "original")),
        "valid_samples": count,
        "rows": rows,
    }


def _format_structural_value(value: float) -> str:
    value = float(value)
    if not np.isfinite(value):
        return "nan"
    if value != 0.0 and abs(value) < 1e-4:
        return f"{value:.4e}"
    return f"{value:.4f}"


def _format_structural_range(lo: float, hi: float) -> str:
    return f"[{_format_structural_value(lo)}, {_format_structural_value(hi)}]"


def _emit_file_log(logger: logging.Logger, message: str) -> None:
    for handler in logger.handlers:
        if isinstance(handler, logging.FileHandler):
            handler.emit(
                logger.makeRecord(
                    logger.name,
                    logging.INFO,
                    "(unknown file)",
                    0,
                    str(message),
                    (),
                    None,
                )
            )


def _log_structural_regression_metrics(
    logger: logging.Logger,
    *,
    split: str,
    epoch: int,
    stats: Mapping[str, object] | None,
) -> None:
    if stats is None:
        return

    valid_samples = int(stats.get("valid_samples", 0) or 0)
    scale = str(stats.get("scale", "original"))
    if valid_samples <= 0:
        _emit_file_log(
            logger,
            f"{split} structural regression | epoch={int(epoch):03d} | "
            f"scale={scale} | valid_samples=0 | skipped",
        )
        return

    _emit_file_log(
        logger,
        f"{split} structural regression | epoch={int(epoch):03d} | "
        f"scale={scale} | valid_samples={valid_samples}",
    )
    _emit_file_log(
        logger,
        "  %-4s %-24s %-13s %-8s %-24s %-24s %-10s %-10s %-10s"
        % ("id", "parameter", "unit", "N", "GT range", "Pred range", "MAE", "RMSE", "R2"),
    )

    for row in stats.get("rows", []) or []:
        _emit_file_log(
            logger,
            "  %-4d %-24s %-13s %-8d %-24s %-24s %-10s %-10s %-10s"
            % (
                int(row["id"]),
                str(row["parameter"])[:24],
                str(row["unit"])[:13],
                int(row["n"]),
                _format_structural_range(float(row["gt_min"]), float(row["gt_max"])),
                _format_structural_range(float(row["pred_min"]), float(row["pred_max"])),
                _format_structural_value(float(row["mae"])),
                _format_structural_value(float(row["rmse"])),
                _format_structural_value(float(row["r2"])),
            ),
        )


@torch.no_grad()
def _validate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: str,
    *,
    logger: Optional[logging.Logger] = None,
    class_names: Optional[Sequence[str]] = None,
    structural_regression_context: Optional[Mapping[str, object]] = None,
):
    model.eval()
    criterion.eval()
    loss_sum = 0.0
    acc_sum = 0.0
    n = 0

    num_classes = None
    conf = None
    loss_meter = _init_loss_meter()
    structural_regression_meter = None
    if structural_regression_context is not None:
        target_dim = int(structural_regression_context.get("target_dim", 0) or 0)
        if target_dim > 0:
            structural_regression_meter = _init_structural_regression_meter(target_dim)

    for batch in loader:
        batch = _move_batch_to_device(batch, device)
        images, labels = _extract_images_labels(batch)

        outputs = model(images, return_aux=True)
        loss, loss_items = criterion(outputs, batch)
        logits = outputs["logits"] if isinstance(outputs, Mapping) else outputs

        preds = logits.argmax(dim=1)
        if num_classes is None:
            num_classes = int(logits.size(1))
            conf = torch.zeros((num_classes, num_classes), dtype=torch.int64)

        if conf is not None:
            update_confusion_matrix(conf, preds, labels, int(num_classes))

        bs = int(labels.size(0))
        _update_loss_meter(loss_meter, loss_items, batch_size=bs)
        if structural_regression_meter is not None and structural_regression_context is not None:
            _update_structural_regression_meter(
                structural_regression_meter,
                outputs,
                batch,
                context=structural_regression_context,
            )
        loss_sum += float(loss.item()) * bs
        acc_sum += accuracy_top1(logits, labels) * bs
        n += bs

        del outputs, loss, loss_items, logits, images, labels, batch

    if n == 0:
        num_classes = int(num_classes or 0)
        conf = torch.zeros((num_classes, num_classes), dtype=torch.int64)
        loss_stats = _finalize_loss_meter(loss_meter)
        if structural_regression_meter is not None and structural_regression_context is not None:
            loss_stats["structural_regression"] = _finalize_structural_regression_meter(
                structural_regression_meter,
                context=structural_regression_context,
            )
        return 0.0, 0.0, conf, loss_stats

    if conf is None:
        num_classes = int(num_classes or 0)
        conf = torch.zeros((num_classes, num_classes), dtype=torch.int64)
    loss_stats = _finalize_loss_meter(loss_meter)
    if structural_regression_meter is not None and structural_regression_context is not None:
        loss_stats["structural_regression"] = _finalize_structural_regression_meter(
            structural_regression_meter,
            context=structural_regression_context,
        )
    return loss_sum / n, acc_sum / n, conf, loss_stats


_TTA_ROTATION_COUNTS = {
    "d1": 1,
    "d2": 2,
    "d4": 4,
    "d8": 8,
    "d16": 16,
}


def _tta_rotation_count(*, mode: str) -> int:
    mode_normalized = str(mode).strip().lower()
    rotation_count = _TTA_ROTATION_COUNTS.get(mode_normalized)
    if rotation_count is None:
        supported = ", ".join(sorted(_TTA_ROTATION_COUNTS))
        raise ValueError(f"Unsupported TEST.TTA.MODE={mode!r}. Supported modes: {supported}")
    return int(rotation_count)


def _rotate_tta_view(images: torch.Tensor, *, index: int, rotation_count: int) -> torch.Tensor:
    if rotation_count in (1, 2, 4):
        k = (int(index) * 4) // int(rotation_count)
        return torch.rot90(images, k=int(k), dims=(-2, -1)).contiguous()

    angle = 360.0 * float(index) / float(rotation_count)
    if angle == 0.0:
        return images.contiguous()

    from torchvision.transforms import InterpolationMode
    from torchvision.transforms.functional import rotate

    return rotate(
        images,
        angle=angle,
        interpolation=InterpolationMode.BILINEAR,
        fill=0.0,
    ).contiguous()


def _build_tta_views(images: torch.Tensor, *, mode: str) -> list[torch.Tensor]:
    rotation_count = _tta_rotation_count(mode=mode)

    views: list[torch.Tensor] = []
    for index in range(rotation_count):
        views.append(_rotate_tta_view(images, index=index, rotation_count=rotation_count))

    flipped = torch.flip(images, dims=(-1,))
    for index in range(rotation_count):
        views.append(_rotate_tta_view(flipped, index=index, rotation_count=rotation_count))

    return views


def _num_tta_views(*, mode: str) -> int:
    return 2 * _tta_rotation_count(mode=mode)


@torch.no_grad()
def _validate_tta(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: str,
    *,
    mode: str,
    logger: Optional[logging.Logger] = None,
    class_names: Optional[Sequence[str]] = None,
    structural_regression_context: Optional[Mapping[str, object]] = None,
):
    del logger, class_names

    model.eval()
    criterion.eval()
    loss_sum = 0.0
    acc_sum = 0.0
    n = 0

    num_classes = None
    conf = None
    loss_meter = _init_loss_meter()
    structural_regression_meter = None
    if structural_regression_context is not None:
        target_dim = int(structural_regression_context.get("target_dim", 0) or 0)
        if target_dim > 0:
            structural_regression_meter = _init_structural_regression_meter(target_dim)

    for batch in loader:
        batch = _move_batch_to_device(batch, device)
        images, labels = _extract_images_labels(batch)

        logits_sum: torch.Tensor | None = None
        single_view_outputs = None
        views = _build_tta_views(images, mode=mode)
        for view_index, view_images in enumerate(views):
            outputs = model(view_images, return_aux=True)
            logits = outputs["logits"] if isinstance(outputs, Mapping) else outputs
            if not isinstance(logits, torch.Tensor):
                raise ValueError("TTA validation expects model outputs to contain logits")
            logits_sum = logits if logits_sum is None else logits_sum + logits
            if view_index == 0:
                single_view_outputs = outputs
            else:
                del outputs

        if logits_sum is None or single_view_outputs is None:
            raise RuntimeError("TTA validation did not produce any model outputs")

        mean_logits = logits_sum / float(len(views))
        if isinstance(single_view_outputs, Mapping):
            loss_outputs = dict(single_view_outputs)
            loss_outputs["logits"] = mean_logits
        else:
            loss_outputs = mean_logits

        loss, loss_items = criterion(loss_outputs, batch)

        preds = mean_logits.argmax(dim=1)
        if num_classes is None:
            num_classes = int(mean_logits.size(1))
            conf = torch.zeros((num_classes, num_classes), dtype=torch.int64)

        if conf is not None:
            update_confusion_matrix(conf, preds, labels, int(num_classes))

        bs = int(labels.size(0))
        _update_loss_meter(loss_meter, loss_items, batch_size=bs)
        if structural_regression_meter is not None and structural_regression_context is not None:
            _update_structural_regression_meter(
                structural_regression_meter,
                single_view_outputs,
                batch,
                context=structural_regression_context,
            )
        loss_sum += float(loss.item()) * bs
        acc_sum += accuracy_top1(mean_logits, labels) * bs
        n += bs

        del (
            single_view_outputs,
            loss_outputs,
            loss,
            loss_items,
            logits_sum,
            mean_logits,
            images,
            labels,
            batch,
            views,
        )

    if n == 0:
        num_classes = int(num_classes or 0)
        conf = torch.zeros((num_classes, num_classes), dtype=torch.int64)
        loss_stats = _finalize_loss_meter(loss_meter)
        if structural_regression_meter is not None and structural_regression_context is not None:
            loss_stats["structural_regression"] = _finalize_structural_regression_meter(
                structural_regression_meter,
                context=structural_regression_context,
            )
        return 0.0, 0.0, conf, loss_stats

    if conf is None:
        num_classes = int(num_classes or 0)
        conf = torch.zeros((num_classes, num_classes), dtype=torch.int64)
    loss_stats = _finalize_loss_meter(loss_meter)
    if structural_regression_meter is not None and structural_regression_context is not None:
        loss_stats["structural_regression"] = _finalize_structural_regression_meter(
            structural_regression_meter,
            context=structural_regression_context,
        )
    return loss_sum / n, acc_sum / n, conf, loss_stats


def _save_checkpoint(path: str, state: dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(state, path)


def _set_optimizer_lr(optimizer: torch.optim.Optimizer, lr: float) -> None:
    for group in optimizer.param_groups:
        group["lr"] = float(lr)


def _get_optimizer_lr(optimizer: torch.optim.Optimizer) -> float:
    if not optimizer.param_groups:
        return 0.0
    return float(optimizer.param_groups[0].get("lr", 0.0))


def _validate_lr_schedule_config(
    *,
    scheduler: str,
    base_lr: float,
    min_lr: float,
    warmup_epochs: int,
) -> None:
    if scheduler not in {"step", "cosine"}:
        raise ValueError(f'TRAIN.LR_SCHEDULER must be "step" or "cosine", got {scheduler!r}')
    if warmup_epochs < 0:
        raise ValueError(f"TRAIN.WARMUP_EPOCHS must be >= 0, got {warmup_epochs}")
    if min_lr < 0.0:
        raise ValueError(f"TRAIN.MIN_LR must be >= 0, got {min_lr}")
    if scheduler == "cosine" and min_lr > base_lr:
        raise ValueError(
            f"TRAIN.MIN_LR must be <= TRAIN.LR for cosine scheduler, got {min_lr} > {base_lr}"
        )


def _compute_cosine_lr(
    *,
    epoch: int,
    epochs: int,
    warmup_epochs: int,
    base_lr: float,
    min_lr: float,
) -> float:
    if warmup_epochs >= epochs:
        return float(base_lr)

    denominator = int(epochs) - int(warmup_epochs) - 1
    if denominator <= 0:
        progress = 0.0
    else:
        progress = float(int(epoch) - int(warmup_epochs) - 1) / float(denominator)
    progress = min(max(progress, 0.0), 1.0)
    return float(min_lr) + 0.5 * (float(base_lr) - float(min_lr)) * (
        1.0 + math.cos(math.pi * progress)
    )


def _train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: str,
    *,
    epoch: int,
    base_lr: float,
    init_lr: float,
    warmup_epochs: int = 1,
    class_names: Optional[Sequence[str]] = None,
    logger: Optional[logging.Logger] = None,
):
    model.train()
    criterion.train()

    loss_sum = 0.0
    acc_sum = 0.0
    n = 0

    num_classes = None
    conf = None
    loss_meter = _init_loss_meter()

    num_steps = max(1, len(loader))

    for step, batch in enumerate(loader):
        if warmup_epochs > 0 and epoch <= warmup_epochs:
            total_warmup_steps = max(1, int(warmup_epochs) * int(num_steps))
            warmup_step = (int(epoch) - 1) * int(num_steps) + int(step) + 1
            t = min(max(float(warmup_step) / float(total_warmup_steps), 0.0), 1.0)
            lr = float(init_lr) + (float(base_lr) - float(init_lr)) * t
            _set_optimizer_lr(optimizer, lr)

        batch = _move_batch_to_device(batch, device)
        images, labels = _extract_images_labels(batch)

        outputs = model(images, return_aux=True)
        loss, loss_items = criterion(outputs, batch)
        logits = outputs["logits"] if isinstance(outputs, Mapping) else outputs

        logits_detached = logits.detach()
        preds = logits_detached.argmax(dim=1)
        if conf is None:
            num_classes = int(num_classes or logits_detached.size(1))
            conf = torch.zeros((num_classes, num_classes), dtype=torch.int64)
        if conf is not None:
            update_confusion_matrix(conf, preds, labels, int(num_classes))

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        bs = int(labels.size(0))
        _update_loss_meter(loss_meter, loss_items, batch_size=bs)
        loss_sum += float(loss.item()) * bs
        acc_sum += accuracy_top1(logits_detached, labels) * bs
        n += bs

        del outputs, loss, loss_items, logits, logits_detached, images, labels, batch

    if n == 0:
        num_classes = int(num_classes or 0)
        conf = torch.zeros((num_classes, num_classes), dtype=torch.int64)
        return 0.0, 0.0, conf, _finalize_loss_meter(loss_meter)

    if conf is None:
        num_classes = int(num_classes or 0)
        conf = torch.zeros((num_classes, num_classes), dtype=torch.int64)

    return loss_sum / n, acc_sum / n, conf, _finalize_loss_meter(loss_meter)


def main():
    default_cfg_path = os.path.join(os.path.dirname(__file__), "config/config_224.yaml")
    args = parse_train_args(default_cfg_path=default_cfg_path)

    cfg = get_cfg_defaults()
    update_config(cfg, args)

    seed = int(getattr(cfg.TRAIN, "SEED", 42))
    set_seed(seed)
    if hasattr(cfg, "CUDNN"):
        torch.backends.cudnn.deterministic = bool(cfg.CUDNN.DETERMINISTIC)
        torch.backends.cudnn.benchmark = bool(cfg.CUDNN.BENCHMARK)

    run_dir, _run_stamp, logger, log_path = init_train_run(cfg, logger_name="train")

    device = args.device
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    train_tf = build_transforms(cfg, is_train=True)
    val_tf = build_transforms(cfg, is_train=False)

    classes_cfg = list(cfg.DATASET.CLASSES) if cfg.DATASET.CLASSES else None

    extra_sample = bool(getattr(cfg.DATASET, "EXTRA_SAMPLE", False))
    extra_sample_targets = list(getattr(cfg.DATASET, "EXTRA_SAMPLE_TARGETS", []) or [])
    style_aug_cfg = getattr(cfg.DATASET, "STYLE_AUG", None)
    style_aug_enabled = False
    style_aug_prob = 0.5
    style_aug_dir = None
    if style_aug_cfg is not None:
        style_aug_enabled = bool(getattr(style_aug_cfg, "ENABLED", False))
        style_aug_prob = float(getattr(style_aug_cfg, "PROB", 0.5))
        style_aug_dir_raw = str(getattr(style_aug_cfg, "DIR", "") or "").strip()
        style_aug_dir = style_aug_dir_raw or None
    structural_model_enabled = bool(getattr(cfg.MODEL.STRUCTURAL_BRANCH, "ENABLED", False))
    structural_data_cfg = getattr(cfg.DATASET, "STRUCTURAL_BRANCH", None)
    structural_json_path = ""
    structural_target_names = None
    structural_include_auxiliary = False
    structural_normalization = "none"
    if structural_data_cfg is not None:
        structural_json_path = str(getattr(structural_data_cfg, "JSON_PATH", "") or "").strip()
        targets_raw = list(getattr(structural_data_cfg, "TARGET_NAMES", []) or [])
        structural_target_names = targets_raw or None
        structural_include_auxiliary = bool(getattr(structural_data_cfg, "INCLUDE_AUXILIARY", False))
        structural_normalization = str(getattr(structural_data_cfg, "NORMALIZATION", "none")).strip()

    if structural_model_enabled and not structural_json_path:
        raise ValueError(
            "MODEL.STRUCTURAL_BRANCH.ENABLED=True requires DATASET.STRUCTURAL_BRANCH.JSON_PATH"
        )

    train_set = GalaxyZoo(
        root=cfg.DATASET.ROOT,
        mode="train",
        transform=train_tf,
        classes=classes_cfg,
        extra_sample=extra_sample,
        extra_sample_targets=extra_sample_targets,
        extra_sample_seed=seed,
        structural_branch_json_path=structural_json_path if structural_model_enabled else None,
        structural_target_names=structural_target_names,
        structural_include_auxiliary=structural_include_auxiliary,
        structural_normalization=structural_normalization,
        style_aug_enabled=style_aug_enabled,
        style_aug_dir=style_aug_dir,
        style_aug_prob=style_aug_prob,
    )
    logger.info(
        "style augmentation | enabled=%s | prob=%.3f | dir=%s",
        bool(getattr(train_set, "style_aug_enabled", False)),
        float(getattr(train_set, "style_aug_prob", 0.0)),
        str(getattr(train_set, "style_aug_dir", "") or "n/a"),
    )

    if structural_model_enabled:
        _sync_structural_branch_from_dataset(cfg, train_set=train_set, logger=logger)

    val_set = GalaxyZoo(
        root=cfg.DATASET.ROOT,
        mode="val",
        transform=val_tf,
        classes=classes_cfg,
        structural_branch_json_path=structural_json_path if structural_model_enabled else None,
        structural_target_names=(
            list(getattr(train_set, "structural_target_names", []) or [])
            if structural_model_enabled
            else None
        ),
        structural_include_auxiliary=structural_include_auxiliary,
        structural_normalization=structural_normalization,
    )
    test_set = GalaxyZoo(
        root=cfg.DATASET.ROOT,
        mode="test",
        transform=val_tf,
        classes=classes_cfg,
        structural_branch_json_path=structural_json_path if structural_model_enabled else None,
        structural_target_names=(
            list(getattr(train_set, "structural_target_names", []) or [])
            if structural_model_enabled
            else None
        ),
        structural_include_auxiliary=structural_include_auxiliary,
        structural_normalization=structural_normalization,
    )

    g = torch.Generator()
    g.manual_seed(seed)

    train_loader = DataLoader(
        train_set,
        batch_size=int(cfg.TRAIN.BATCH_SIZE),
        shuffle=True,
        num_workers=int(cfg.TRAIN.NUM_WORKERS),
        pin_memory=bool(cfg.TRAIN.PIN_MEMORY),
        collate_fn=GalaxyZoo.collate_fn,
        drop_last=bool(cfg.TRAIN.DROP_LAST),
        worker_init_fn=_seed_worker,
        generator=g,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=int(cfg.TEST.BATCH_SIZE),
        shuffle=False,
        num_workers=int(cfg.TEST.NUM_WORKERS),
        pin_memory=bool(cfg.TEST.PIN_MEMORY),
        collate_fn=GalaxyZoo.collate_fn,
        drop_last=False,
        worker_init_fn=_seed_worker,
        generator=g,
    )
    test_loader = DataLoader(
        test_set,
        batch_size=int(cfg.TEST.BATCH_SIZE),
        shuffle=False,
        num_workers=int(cfg.TEST.NUM_WORKERS),
        pin_memory=bool(cfg.TEST.PIN_MEMORY),
        collate_fn=GalaxyZoo.collate_fn,
        drop_last=False,
        worker_init_fn=_seed_worker,
        generator=g,
    )

    _sync_num_classes_from_dataset(cfg, train_set=train_set, logger=logger)
    class_names = _get_class_names(train_set)
    val_structural_regression_context = (
        _build_structural_regression_context(val_set) if structural_model_enabled else None
    )
    test_structural_regression_context = (
        _build_structural_regression_context(test_set) if structural_model_enabled else None
    )

    model = build_model(cfg).to(device)

    criterion = build_criterion(cfg)
    if hasattr(criterion, "weight") and criterion.weight is not None:
        criterion.weight = criterion.weight.to(device)
    logger.info("Loss function: %s", cfg.MODEL.LOSS.TYPE)
    loss_type = str(getattr(cfg.MODEL.LOSS, "TYPE", "ce")).lower().strip()
    if loss_type == "sce":
        logger.info(
            "SCE loss params: alpha=%.6g, beta=%.6g, eps=%.6g",
            float(getattr(cfg.MODEL.LOSS, "SCE_ALPHA", 0.1)),
            float(getattr(cfg.MODEL.LOSS, "SCE_BETA", 1.0)),
            float(getattr(cfg.MODEL.LOSS, "SCE_EPS", 1e-4)),
        )
    elif loss_type == "gce":
        logger.info("GCE loss params: q=%.6g", float(getattr(cfg.MODEL.LOSS, "GCE_Q", 0.7)))

    soft_cfg = getattr(getattr(cfg.MODEL, "LOSS", None), "SOFT_LABEL", None)
    if soft_cfg is not None and bool(getattr(soft_cfg, "ENABLED", False)):
        logger.info(
            "Soft label ENABLED: alpha=%.3f, confusion_matrix=%s",
            float(getattr(soft_cfg, "ALPHA", 0.20)),
            str(getattr(soft_cfg, "CONFUSION_MATRIX_PATH", "")),
        )
    else:
        logger.info("Soft label DISABLED (standard hard labels)")

    tta_cfg = getattr(getattr(cfg, "TEST", None), "TTA", None)
    eval_tta_enabled = bool(getattr(tta_cfg, "ENABLED", False)) if tta_cfg is not None else False
    eval_tta_mode = (
        str(getattr(tta_cfg, "MODE", "d4") if tta_cfg is not None else "d4").strip().lower()
    )
    if eval_tta_enabled:
        eval_tta_views = _num_tta_views(mode=eval_tta_mode)
        logger.info(
            "TTA enabled for val/test eval | mode=%s | views=%d | structural_stats=single_view",
            eval_tta_mode,
            int(eval_tta_views),
        )
    else:
        logger.info("TTA disabled for val/test eval")

    base_lr = float(cfg.TRAIN.LR)
    init_lr = float(getattr(cfg.TRAIN, "INIT_LR", base_lr))
    lr_scheduler = str(getattr(cfg.TRAIN, "LR_SCHEDULER", "step")).strip().lower()
    gamma = float(getattr(cfg.TRAIN, "LR_GAMMA", 0.1))
    milestones_raw = getattr(cfg.TRAIN, "LR_MILESTONES", [])
    milestones = sorted({int(e) for e in (milestones_raw or [])})
    warmup_epochs = int(getattr(cfg.TRAIN, "WARMUP_EPOCHS", 1))
    min_lr = float(getattr(cfg.TRAIN, "MIN_LR", 0.0))
    epochs = int(cfg.TRAIN.EPOCHS)
    _validate_lr_schedule_config(
        scheduler=lr_scheduler,
        base_lr=base_lr,
        min_lr=min_lr,
        warmup_epochs=warmup_epochs,
    )

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    trainable_param_count = sum(p.numel() for p in trainable_params)
    if not trainable_params:
        raise ValueError(
            "No trainable parameters found; check MODEL.FREEZE_BACKBONE and head config"
        )
    logger.info(
        "Trainable parameters: %d/%d",
        int(trainable_param_count),
        int(total_params),
    )

    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=base_lr,
        weight_decay=float(cfg.TRAIN.WEIGHT_DECAY),
    )

    _set_optimizer_lr(optimizer, init_lr if warmup_epochs > 0 else base_lr)

    ckpt_dir = os.path.join(run_dir, "checkpoints")
    best_val_acc = -1.0
    best_test_acc = -1.0

    log_run_summary(
        logger,
        run_dir=run_dir,
        device=device,
        seed=seed,
        train_size=len(train_set),
        val_size=len(val_set),
        test_size=len(test_set),
        epochs=epochs,
        log_path=log_path,
    )

    loss_history: list[dict[str, float | int]] = []

    for epoch in range(1, epochs + 1):
        t0 = time.time()

        structural_weight_now = _compute_structural_loss_weight(cfg, epoch=epoch)
        _set_criterion_structural_weight(criterion, structural_weight_now)

        if lr_scheduler == "step":
            if epoch in milestones and epoch > warmup_epochs:
                _set_optimizer_lr(optimizer, _get_optimizer_lr(optimizer) * gamma)
        elif epoch > warmup_epochs:
            _set_optimizer_lr(
                optimizer,
                _compute_cosine_lr(
                    epoch=epoch,
                    epochs=epochs,
                    warmup_epochs=warmup_epochs,
                    base_lr=base_lr,
                    min_lr=min_lr,
                ),
            )

        train_loss, train_acc, train_conf, train_loss_stats = _train_one_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            epoch=epoch,
            base_lr=base_lr,
            init_lr=init_lr,
            warmup_epochs=warmup_epochs,
            class_names=class_names,
            logger=logger,
        )

        if eval_tta_enabled:
            val_loss, val_acc, val_conf, val_loss_stats = _validate_tta(
                model=model,
                loader=val_loader,
                criterion=criterion,
                device=device,
                mode=eval_tta_mode,
                logger=logger,
                class_names=class_names,
                structural_regression_context=val_structural_regression_context,
            )
            test_loss, test_acc, test_conf, test_loss_stats = _validate_tta(
                model=model,
                loader=test_loader,
                criterion=criterion,
                device=device,
                mode=eval_tta_mode,
                logger=logger,
                class_names=class_names,
                structural_regression_context=test_structural_regression_context,
            )
        else:
            val_loss, val_acc, val_conf, val_loss_stats = _validate(
                model,
                val_loader,
                criterion,
                device,
                logger=logger,
                class_names=class_names,
                structural_regression_context=val_structural_regression_context,
            )
            test_loss, test_acc, test_conf, test_loss_stats = _validate(
                model,
                test_loader,
                criterion,
                device,
                logger=logger,
                class_names=class_names,
                structural_regression_context=test_structural_regression_context,
            )
        dt = time.time() - t0
        lr_now = _get_optimizer_lr(optimizer)

        logger.info(
            "epoch %03d/%03d | lr=%.6g | structural_weight=%.6g | %.1fs",
            epoch,
            epochs,
            lr_now,
            float(structural_weight_now),
            dt,
        )
        logger.info(
            "train losses | total=%.4f | cls=%.4f | structural=%.4f | structural_weight=%.4f | structural_valid=%d",
            float(train_loss_stats["loss_total"]),
            float(train_loss_stats["loss_cls"]),
            float(train_loss_stats["loss_structural"]),
            float(train_loss_stats["loss_structural_weighted"]),
            int(round(float(train_loss_stats["structural_valid_count"]))),
        )
        log_metrics(
            logger, split="train", loss=float(train_loss), conf=train_conf, class_names=class_names
        )
        logger.info(
            "val losses   | total=%.4f | cls=%.4f | structural=%.4f | structural_weight=%.4f | structural_valid=%d",
            float(val_loss_stats["loss_total"]),
            float(val_loss_stats["loss_cls"]),
            float(val_loss_stats["loss_structural"]),
            float(val_loss_stats["loss_structural_weighted"]),
            int(round(float(val_loss_stats["structural_valid_count"]))),
        )
        log_metrics(
            logger, split="val", loss=float(val_loss), conf=val_conf, class_names=class_names
        )
        _log_structural_regression_metrics(
            logger,
            split="val",
            epoch=epoch,
            stats=val_loss_stats.get("structural_regression"),
        )
        logger.info(
            "test losses  | total=%.4f | cls=%.4f | structural=%.4f | structural_weight=%.4f | structural_valid=%d",
            float(test_loss_stats["loss_total"]),
            float(test_loss_stats["loss_cls"]),
            float(test_loss_stats["loss_structural"]),
            float(test_loss_stats["loss_structural_weighted"]),
            int(round(float(test_loss_stats["structural_valid_count"]))),
        )
        log_metrics(
            logger,
            split="test",
            loss=float(test_loss),
            conf=test_conf,
            class_names=class_names,
        )
        _log_structural_regression_metrics(
            logger,
            split="test",
            epoch=epoch,
            stats=test_loss_stats.get("structural_regression"),
        )

        loss_history.append(
            _build_loss_history_row(
                epoch=epoch,
                lr=lr_now,
                structural_weight=structural_weight_now,
                train_loss_stats=train_loss_stats,
                val_loss_stats=val_loss_stats,
            )
        )
        _save_loss_history(run_dir, loss_history)

        # Release cached CUDA blocks before checkpoint serialization.
        gc.collect()
        if device != "cpu":
            torch.cuda.empty_cache()

        is_best_val = val_acc > best_val_acc
        if is_best_val:
            best_val_acc = float(val_acc)
        is_best_test = test_acc > best_test_acc
        if is_best_test:
            best_test_acc = float(test_acc)

        checkpoint_state = {
            "epoch": epoch,
            "cfg": cfg.dump(),
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "best_val_acc": best_val_acc,
            "best_test_acc": best_test_acc,
        }

        last_path = os.path.join(ckpt_dir, "last.pt")
        _save_checkpoint(last_path, checkpoint_state)

        if is_best_val:
            best_path = os.path.join(ckpt_dir, "best.pt")
            _save_checkpoint(best_path, checkpoint_state)

        if is_best_test:
            best_test_path = os.path.join(ckpt_dir, "best_test.pt")
            _save_checkpoint(best_test_path, checkpoint_state)

    logger.info(
        "done | best_val_acc=%.4f | best_test_acc=%.4f | checkpoints in %s",
        best_val_acc,
        best_test_acc,
        ckpt_dir,
    )


if __name__ == "__main__":
    main()
