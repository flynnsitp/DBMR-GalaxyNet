from __future__ import annotations

import argparse
import logging
import os
from datetime import datetime
from typing import Optional, Sequence, Tuple

import torch


def build_train_arg_parser(*, default_cfg_path: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Galaxy morphology classification")
    parser.add_argument(
        "--cfg",
        type=str,
        default=str(default_cfg_path),
        help="Path to yaml config",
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


def parse_train_args(
    *,
    default_cfg_path: str,
    argv: Optional[Sequence[str]] = None,
) -> argparse.Namespace:
    parser = build_train_arg_parser(default_cfg_path=default_cfg_path)
    return parser.parse_args(args=list(argv) if argv is not None else None)


def _setup_logger(*, name: str, log_path: str) -> logging.Logger:
    logger = logging.getLogger(str(name))
    logger.setLevel(logging.INFO)
    logger.propagate = False

    if not logger.handlers:
        fmt = logging.Formatter(
            "%(asctime)s | %(levelname)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
        )
        fh = logging.FileHandler(str(log_path), mode="a", encoding="utf-8")
        fh.setLevel(logging.INFO)
        fh.setFormatter(fmt)

        sh = logging.StreamHandler()
        sh.setLevel(logging.INFO)
        sh.setFormatter(fmt)

        logger.addHandler(fh)
        logger.addHandler(sh)

    return logger


def init_train_run(
    cfg,
    *,
    logger_name: str = "train",
    run_stamp: Optional[str] = None,
) -> Tuple[str, str, logging.Logger, str]:
    """Create run_dir, save merged config, and set up console+file logging.

    Returns: (run_dir, run_stamp, logger, log_path)
    """

    if run_stamp is None:
        run_stamp = datetime.now().strftime("%Y%m%d-%H%M%S")

    output_dir = str(cfg.OUTPUT.DIR)
    run_dir = os.path.join(output_dir, run_stamp)
    os.makedirs(run_dir, exist_ok=True)

    from config import save_config

    save_config(cfg, os.path.join(run_dir, "config_merged.yaml"))

    log_path = os.path.join(run_dir, "train.log")
    logger = _setup_logger(name=logger_name, log_path=log_path)

    return run_dir, run_stamp, logger, log_path


def log_run_summary(
    logger: logging.Logger,
    *,
    run_dir: str,
    device: str,
    seed: int,
    train_size: int,
    val_size: int,
    test_size: int | None = None,
    epochs: int,
    log_path: str,
) -> None:
    if test_size is not None:
        logger.info(
            "run_dir=%s | device=%s | seed=%d | train=%d val=%d test=%d | epochs=%d | log=%s",
            run_dir,
            device,
            int(seed),
            int(train_size),
            int(val_size),
            int(test_size),
            int(epochs),
            log_path,
        )
        return

    logger.info(
        "run_dir=%s | device=%s | seed=%d | train=%d val=%d | epochs=%d | log=%s",
        run_dir,
        device,
        int(seed),
        int(train_size),
        int(val_size),
        int(epochs),
        log_path,
    )


def accuracy_top1(logits: torch.Tensor, targets: torch.Tensor) -> float:
    preds = logits.argmax(dim=1)
    correct = (preds == targets).sum().item()
    return float(correct) / float(targets.numel())


def update_confusion_matrix(
    conf: torch.Tensor,
    preds: torch.Tensor,
    targets: torch.Tensor,
    num_classes: int,
) -> None:
    if num_classes <= 0:
        return

    preds = preds.reshape(-1).to(torch.int64).detach().cpu()
    targets = targets.reshape(-1).to(torch.int64).detach().cpu()

    valid = (targets >= 0) & (targets < num_classes)
    if not bool(valid.any()):
        return

    preds = preds[valid]
    targets = targets[valid]

    preds = preds.clamp(0, num_classes - 1)

    idx = targets * num_classes + preds
    binc = torch.bincount(idx, minlength=num_classes * num_classes)
    conf += binc.reshape(num_classes, num_classes)


def _safe_div(numer: torch.Tensor, denom: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(numer, dtype=torch.float32)
    denom_f = denom.to(torch.float32)
    mask = denom_f > 0
    out[mask] = numer.to(torch.float32)[mask] / denom_f[mask]
    return out


def metrics_from_confusion(conf: torch.Tensor) -> dict:
    conf_f = conf.to(torch.float32)
    total = float(conf_f.sum().item())
    if total <= 0.0:
        c = int(conf.shape[0])
        z = torch.zeros((c,), dtype=torch.float32)
        return {
            "accuracy": 0.0,
            "precision_weighted": 0.0,
            "recall_weighted": 0.0,
            "f1_weighted": 0.0,
            "precision": z,
            "recall": z,
            "f1": z,
            "support": z,
            "tp": z,
            "accuracy_per_class": z,
        }

    tp = conf_f.diag()
    support = conf_f.sum(dim=1)
    pred_count = conf_f.sum(dim=0)

    precision = _safe_div(tp, pred_count)
    recall = _safe_div(tp, support)
    f1 = _safe_div(2.0 * precision * recall, precision + recall)

    accuracy = float(tp.sum().item()) / total

    accuracy_per_class = _safe_div(tp, support)

    present = support > 0
    if bool(present.any()) and total > 0:
        weights = support[present] / total
        precision_weighted = float((precision[present] * weights).sum().item())
        recall_weighted = float((recall[present] * weights).sum().item())
        f1_weighted = float((f1[present] * weights).sum().item())
    else:
        precision_weighted = 0.0
        recall_weighted = 0.0
        f1_weighted = 0.0

    return {
        "accuracy": accuracy,
        "precision_weighted": precision_weighted,
        "recall_weighted": recall_weighted,
        "f1_weighted": f1_weighted,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "support": support,
        "tp": tp,
        "accuracy_per_class": accuracy_per_class,
    }


def log_metrics(
    logger: logging.Logger,
    *,
    split: str,
    loss: float,
    conf: torch.Tensor,
    class_names: list[str] | None,
) -> None:
    m = metrics_from_confusion(conf)
    logger.info(
        "%s | loss=%.4f | acc=%.4f | precision=%.4f | recall=%.4f | f1=%.4f",
        split,
        float(loss),
        float(m["accuracy"]),
        float(m["precision_weighted"]),
        float(m["recall_weighted"]),
        float(m["f1_weighted"]),
    )

    precision = m["precision"].tolist()
    recall = m["recall"].tolist()
    f1 = m["f1"].tolist()
    support = m["support"].tolist()
    tp = m["tp"].tolist()
    acc_per_class = m["accuracy_per_class"].tolist()

    c = int(conf.shape[0])
    if not class_names or len(class_names) != c:
        class_names = [str(i) for i in range(c)]

    logger.info("%s per-class:", split)
    logger.info(
        "  %-4s %-24s %-9s %-9s %-9s %-9s %-9s %-9s",
        "id",
        "class",
        "support",
        "TP",
        "acc",
        "prec",
        "rec",
        "f1",
    )
    for i in range(c):
        logger.info(
            "  %-4d %-24s %-9d %-9d %-9.4f %-9.4f %-9.4f %-9.4f",
            i,
            str(class_names[i])[:24],
            int(round(float(support[i]))),
            int(round(float(tp[i]))),
            float(acc_per_class[i]),
            float(precision[i]),
            float(recall[i]),
            float(f1[i]),
        )

    for handler in logger.handlers:
        if isinstance(handler, logging.FileHandler):
            handler.emit(
                logger.makeRecord(
                    logger.name,
                    logging.INFO,
                    "(unknown file)",
                    0,
                    f"{split} Confusion Matrix:",
                    (),
                    None,
                )
            )
            header_names = [str(class_names[i])[:8] for i in range(c)]
            header = "  True\\Pred  " + "".join([f"{name:>10}" for name in header_names])
            handler.emit(
                logger.makeRecord(logger.name, logging.INFO, "(unknown file)", 0, header, (), None)
            )
            conf_cpu = conf.cpu().numpy()
            for i in range(c):
                row_name = str(class_names[i])[:12]
                row_values = "".join([f"{int(conf_cpu[i, j]):>10}" for j in range(c)])
                handler.emit(
                    logger.makeRecord(
                        logger.name,
                        logging.INFO,
                        "(unknown file)",
                        0,
                        f"  {row_name:<12}  {row_values}",
                        (),
                        None,
                    )
                )
