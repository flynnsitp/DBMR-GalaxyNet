"""Evaluation entrypoint.

Loads a trained checkpoint, builds the configured dataset split, and reports the
same evaluation metrics/log format used during training validation.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import Any, Optional

import torch
from torch.utils.data import DataLoader

from config import get_cfg_defaults, save_config, update_config
from dataset import GalaxyZoo
from dataset.transform import build_transforms
from loss import build_criterion
from models import build_model
from models.build import remap_legacy_structural_branch_keys
from train import (
    _build_structural_regression_context,
    _compute_structural_loss_weight,
    _get_class_names,
    _log_structural_regression_metrics,
    _num_tta_views,
    _seed_worker,
    _set_criterion_structural_weight,
    _sync_structural_branch_from_dataset,
    _sync_num_classes_from_dataset,
    _validate,
    _validate_tta,
    set_seed,
)
from utils import log_metrics


class _JsonlFeatureWriter:
    def __init__(self, path: str):
        self.path = path
        self._handle = None
        self.count = 0

    def write(self, record: dict[str, Any]) -> None:
        if self._handle is None:
            os.makedirs(os.path.dirname(self.path), exist_ok=True)
            self._handle = open(self.path, "w", encoding="utf-8")

        self._handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        self.count += 1

    def close(self) -> None:
        if self._handle is not None:
            self._handle.close()
            self._handle = None


def build_test_arg_parser(*, default_cfg_path: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Galaxy morphology evaluation")
    parser.add_argument(
        "--cfg",
        type=str,
        default=str(default_cfg_path),
        help="Path to yaml config",
    )
    parser.add_argument(
        "--checkpoint",
        "--ckpt",
        dest="checkpoint",
        type=str,
        required=True,
        help="Path to trained checkpoint (.pt/.pth)",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="val",
        help="Dataset split directory to evaluate, e.g. 'val' or 'test'",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device override, e.g. 'cuda', 'cuda:0', 'cpu'",
    )
    parser.add_argument(
        "opts",
        nargs=argparse.REMAINDER,
        help="Override config options: KEY VALUE [KEY VALUE ...]",
    )
    return parser


def parse_test_args(
    *,
    default_cfg_path: str,
    argv: Optional[Sequence[str]] = None,
) -> argparse.Namespace:
    parser = build_test_arg_parser(default_cfg_path=default_cfg_path)
    return parser.parse_args(args=list(argv) if argv is not None else None)


def _setup_logger(*, name: str, log_path: str) -> logging.Logger:
    logger = logging.getLogger(str(name))
    logger.setLevel(logging.INFO)
    logger.propagate = False

    if not logger.handlers:
        fmt = logging.Formatter(
            "%(asctime)s | %(levelname)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
        )
        file_handler = logging.FileHandler(str(log_path), mode="a", encoding="utf-8")
        file_handler.setLevel(logging.INFO)
        file_handler.setFormatter(fmt)

        stream_handler = logging.StreamHandler()
        stream_handler.setLevel(logging.INFO)
        stream_handler.setFormatter(fmt)

        logger.addHandler(file_handler)
        logger.addHandler(stream_handler)

    return logger


def init_test_run(
    cfg,
    *,
    logger_name: str = "test",
    run_stamp: Optional[str] = None,
) -> tuple[str, str, logging.Logger, str]:
    if run_stamp is None:
        run_stamp = datetime.now().strftime("%Y%m%d-%H%M%S")

    output_dir = str(cfg.OUTPUT.DIR)
    run_dir = os.path.join(output_dir, f"test-{run_stamp}")
    os.makedirs(run_dir, exist_ok=True)

    save_config(cfg, os.path.join(run_dir, "config_merged.yaml"))

    log_path = os.path.join(run_dir, "test.log")
    logger = _setup_logger(name=logger_name, log_path=log_path)
    return run_dir, run_stamp, logger, log_path


def _extract_state_dict(obj: Any) -> Mapping[str, torch.Tensor]:
    if isinstance(obj, Mapping):
        model_state = obj.get("model")
        if isinstance(model_state, Mapping):
            return model_state

        direct_state = obj.get("state_dict")
        if isinstance(direct_state, Mapping):
            return direct_state

        if all(isinstance(key, str) and torch.is_tensor(value) for key, value in obj.items()):
            return obj

    raise ValueError("Unsupported checkpoint format: cannot extract state_dict")


def _strip_prefix(state_dict: Mapping[str, torch.Tensor], prefix: str) -> dict[str, torch.Tensor]:
    if not prefix:
        return dict(state_dict)

    out: dict[str, torch.Tensor] = {}
    for key, value in state_dict.items():
        new_key = key[len(prefix) :] if key.startswith(prefix) else key
        out[new_key] = value
    return out


def _load_checkpoint(
    model: torch.nn.Module,
    checkpoint_path: str,
    *,
    logger: logging.Logger,
) -> dict[str, Any]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    raw_state_dict = _extract_state_dict(checkpoint)
    state_dict = _strip_prefix(raw_state_dict, "module.")
    state_dict = remap_legacy_structural_branch_keys(state_dict)

    model_keys = set(model.state_dict().keys())
    ckpt_keys = set(state_dict.keys())
    matched_keys = model_keys & ckpt_keys
    if not matched_keys:
        raise ValueError(
            f"Checkpoint '{checkpoint_path}' does not match the current model definition"
        )

    incompat = model.load_state_dict(state_dict, strict=False)
    missing_keys = list(getattr(incompat, "missing_keys", []))
    unexpected_keys = list(getattr(incompat, "unexpected_keys", []))

    logger.info(
        "checkpoint=%s | matched=%d/%d | missing=%d | unexpected=%d",
        checkpoint_path,
        len(matched_keys),
        len(model_keys),
        len(missing_keys),
        len(unexpected_keys),
    )

    epoch = checkpoint.get("epoch") if isinstance(checkpoint, Mapping) else None
    best_val_acc = checkpoint.get("best_val_acc") if isinstance(checkpoint, Mapping) else None
    if epoch is not None or best_val_acc is not None:
        logger.info(
            "checkpoint meta | epoch=%s | best_val_acc=%s",
            str(epoch) if epoch is not None else "N/A",
            f"{float(best_val_acc):.4f}" if best_val_acc is not None else "N/A",
        )

    if missing_keys:
        logger.warning("missing keys (first 20) = %s", missing_keys[:20])
    if unexpected_keys:
        logger.warning("unexpected keys (first 20) = %s", unexpected_keys[:20])

    return checkpoint if isinstance(checkpoint, dict) else {"raw_checkpoint": checkpoint}


def _batch_to_images_labels(batch, device: str) -> tuple[torch.Tensor, torch.Tensor]:
    if isinstance(batch, Mapping):
        images = batch.get("images")
        labels = batch.get("labels")
    elif isinstance(batch, (list, tuple)) and len(batch) == 2:
        images, labels = batch
    else:
        raise ValueError("Unsupported evaluation batch format")

    if not isinstance(images, torch.Tensor) or not isinstance(labels, torch.Tensor):
        raise ValueError("Evaluation batch must provide tensor images and labels")

    return images.to(device, non_blocking=True), labels.to(device, non_blocking=True)


def _resolve_label_name(class_names: Sequence[str] | None, label_id: int) -> str:
    if class_names is None:
        return str(label_id)
    if 0 <= int(label_id) < len(class_names):
        return str(class_names[int(label_id)])
    return str(label_id)


def _maybe_get_feature_tensor(outputs: Mapping[str, Any], name: str) -> torch.Tensor | None:
    if name == "fpn":
        tensor = outputs.get("fpn_features")
        return tensor if isinstance(tensor, torch.Tensor) and tensor.ndim == 2 else None

    if name == "structural":
        structural_output = outputs.get("structural_branch")
        if isinstance(structural_output, Mapping):
            tensor = structural_output.get("embedding")
            if isinstance(tensor, torch.Tensor) and tensor.ndim == 2:
                return tensor
        return None

    if name == "fused":
        tensor = outputs.get("fused_features")
        return tensor if isinstance(tensor, torch.Tensor) and tensor.ndim == 2 else None

    raise ValueError(f"Unsupported feature export source: {name}")


def _export_tsne_features(
    model: torch.nn.Module,
    loader: DataLoader,
    dataset: GalaxyZoo,
    device: str,
    *,
    class_names: Sequence[str] | None,
    run_dir: str,
    logger: logging.Logger,
    cfg,
) -> None:
    export_cfg = getattr(getattr(cfg, "TEST", None), "FEATURE_EXPORT", None)
    if export_cfg is None or not bool(getattr(export_cfg, "ENABLED", False)):
        logger.info("feature export disabled")
        return

    samples = list(getattr(dataset, "samples", []) or [])
    if len(samples) != len(dataset):
        raise ValueError("Failed to align dataset.samples with evaluation dataloader order")

    filename_map = {
        "fpn": str(getattr(export_cfg, "FPN_FILENAME", "features_fpn.jsonl")),
        "structural": str(getattr(export_cfg, "STRUCTURAL_FILENAME", "features_structural.jsonl")),
        "fused": str(getattr(export_cfg, "FUSED_FILENAME", "features_fused.jsonl")),
    }
    writers = {
        name: _JsonlFeatureWriter(os.path.join(run_dir, filename))
        for name, filename in filename_map.items()
    }
    exported_counts = {name: 0 for name in filename_map}
    sample_offset = 0

    model.eval()
    with torch.no_grad():
        for batch in loader:
            images, labels = _batch_to_images_labels(batch, device)
            outputs = model(images, return_aux=True)
            if not isinstance(outputs, Mapping):
                raise ValueError("Expected model(..., return_aux=True) to return a mapping")

            batch_size = int(labels.size(0))
            batch_samples = samples[sample_offset : sample_offset + batch_size]
            if len(batch_samples) != batch_size:
                raise ValueError("Feature export sample alignment failed")
            sample_offset += batch_size

            tensor_map = {
                name: _maybe_get_feature_tensor(outputs, name)
                for name in ("fpn", "structural", "fused")
            }
            label_ids = labels.detach().cpu().tolist()

            for source_name, feature_tensor in tensor_map.items():
                if feature_tensor is None:
                    continue

                feature_rows = feature_tensor.detach().cpu().tolist()
                if len(feature_rows) != batch_size:
                    raise ValueError(f"Feature batch size mismatch for source '{source_name}'")

                writer = writers[source_name]
                for idx, feature_values in enumerate(feature_rows):
                    image_path, _dataset_label = batch_samples[idx]
                    label_id = int(label_ids[idx])
                    writer.write(
                        {
                            "image_name": os.path.basename(image_path),
                            "image_path": image_path,
                            "label_id": label_id,
                            "label_name": _resolve_label_name(class_names, label_id),
                            "feature": [float(value) for value in feature_values],
                        }
                    )
                exported_counts[source_name] += batch_size

            del outputs, images, labels

    for writer in writers.values():
        writer.close()

    if sample_offset != len(samples):
        raise ValueError("Feature export did not consume the full dataset")

    for source_name, count in exported_counts.items():
        if count > 0:
            logger.info(
                "feature export | source=%s | samples=%d | path=%s",
                source_name,
                count,
                writers[source_name].path,
            )
        else:
            logger.info("feature export skipped | source=%s unavailable", source_name)


def main() -> None:
    default_cfg_path = os.path.join(os.path.dirname(__file__), "config/config_224.yaml")
    args = parse_test_args(default_cfg_path=default_cfg_path)

    cfg = get_cfg_defaults()
    update_config(cfg, args)

    seed = int(getattr(cfg.TRAIN, "SEED", 42))
    set_seed(seed)
    if hasattr(cfg, "CUDNN"):
        torch.backends.cudnn.deterministic = bool(cfg.CUDNN.DETERMINISTIC)
        torch.backends.cudnn.benchmark = bool(cfg.CUDNN.BENCHMARK)

    device = args.device
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    checkpoint_path = os.path.abspath(os.path.expanduser(str(args.checkpoint)))
    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    split = str(args.split).strip()
    if not split:
        raise ValueError("--split must be a non-empty dataset directory name")

    split_dir = os.path.join(str(cfg.DATASET.ROOT), split)
    if not os.path.isdir(split_dir):
        raise FileNotFoundError(f"Dataset split directory not found: {split_dir}")

    run_dir, _run_stamp, logger, log_path = init_test_run(cfg, logger_name="test")

    eval_tf = build_transforms(cfg, is_train=False)
    classes_cfg = list(cfg.DATASET.CLASSES) if cfg.DATASET.CLASSES else None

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

    eval_set = GalaxyZoo(
        root=cfg.DATASET.ROOT,
        mode=split,
        transform=eval_tf,
        classes=classes_cfg,
        structural_branch_json_path=structural_json_path if structural_model_enabled else None,
        structural_target_names=structural_target_names,
        structural_include_auxiliary=structural_include_auxiliary,
        structural_normalization=structural_normalization,
    )

    if structural_model_enabled:
        _sync_structural_branch_from_dataset(cfg, train_set=eval_set, logger=logger)

    _sync_num_classes_from_dataset(cfg, train_set=eval_set, logger=logger)
    class_names = _get_class_names(eval_set)
    eval_structural_regression_context = (
        _build_structural_regression_context(eval_set) if structural_model_enabled else None
    )

    generator = torch.Generator()
    generator.manual_seed(seed)

    eval_loader = DataLoader(
        eval_set,
        batch_size=int(cfg.TEST.BATCH_SIZE),
        shuffle=False,
        num_workers=int(cfg.TEST.NUM_WORKERS),
        pin_memory=bool(cfg.TEST.PIN_MEMORY),
        collate_fn=GalaxyZoo.collate_fn,
        drop_last=False,
        worker_init_fn=_seed_worker,
        generator=generator,
    )

    model = build_model(cfg).to(device)
    checkpoint = _load_checkpoint(model, checkpoint_path, logger=logger)

    criterion = build_criterion(cfg)
    if hasattr(criterion, "weight") and criterion.weight is not None:
        criterion.weight = criterion.weight.to(device)

    checkpoint_epoch = checkpoint.get("epoch") if isinstance(checkpoint, Mapping) else None
    eval_epoch = 0
    if checkpoint_epoch is not None:
        try:
            eval_epoch = int(checkpoint_epoch)
        except (TypeError, ValueError):
            eval_epoch = 0
    if eval_epoch > 0:
        structural_weight = _compute_structural_loss_weight(cfg, epoch=eval_epoch)
        _set_criterion_structural_weight(criterion, structural_weight)
        logger.info(
            "eval structural loss weight | epoch=%03d | structural_weight=%.6g",
            eval_epoch,
            float(structural_weight),
        )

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

    logger.info(
        "run_dir=%s | device=%s | seed=%d | split=%s size=%d | checkpoint=%s | log=%s",
        run_dir,
        device,
        seed,
        split,
        len(eval_set),
        checkpoint_path,
        log_path,
    )

    tta_cfg = getattr(getattr(cfg, "TEST", None), "TTA", None)
    tta_enabled = bool(getattr(tta_cfg, "ENABLED", False)) if tta_cfg is not None else False
    tta_mode = str(getattr(tta_cfg, "MODE", "d4") if tta_cfg is not None else "d4").strip().lower()

    if tta_enabled:
        tta_views = _num_tta_views(mode=tta_mode)
        logger.info(
            "TTA enabled | mode=%s | views=%d | feature_export=single_view",
            tta_mode,
            int(tta_views),
        )
        eval_loss, eval_acc, eval_conf, eval_loss_stats = _validate_tta(
            model=model,
            loader=eval_loader,
            criterion=criterion,
            device=device,
            mode=tta_mode,
            logger=logger,
            class_names=class_names,
            structural_regression_context=eval_structural_regression_context,
        )
    else:
        eval_loss, eval_acc, eval_conf, eval_loss_stats = _validate(
            model=model,
            loader=eval_loader,
            criterion=criterion,
            device=device,
            logger=logger,
            class_names=class_names,
            structural_regression_context=eval_structural_regression_context,
        )

    logger.info(
        "%s losses | total=%.4f | cls=%.4f | structural=%.4f | structural_weight=%.4f | structural_valid=%d",
        split,
        float(eval_loss_stats["loss_total"]),
        float(eval_loss_stats["loss_cls"]),
        float(eval_loss_stats["loss_structural"]),
        float(eval_loss_stats["loss_structural_weighted"]),
        int(round(float(eval_loss_stats["structural_valid_count"]))),
    )
    log_metrics(
        logger,
        split=split,
        loss=float(eval_loss),
        conf=eval_conf,
        class_names=list(class_names) if class_names is not None else None,
    )
    _log_structural_regression_metrics(
        logger,
        split=split,
        epoch=eval_epoch,
        stats=eval_loss_stats.get("structural_regression"),
    )
    _export_tsne_features(
        model=model,
        loader=eval_loader,
        dataset=eval_set,
        device=device,
        class_names=class_names,
        run_dir=run_dir,
        logger=logger,
        cfg=cfg,
    )
    logger.info("done | split=%s | acc=%.4f | samples=%d", split, float(eval_acc), len(eval_set))


if __name__ == "__main__":
    main()
