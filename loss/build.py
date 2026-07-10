"""Build loss function based on config.

Baseline branch: classification only (CrossEntropyLoss).
Optional: confusion-matrix-based soft label smoothing and robust CE variants.
"""

from __future__ import annotations

import json
from collections.abc import Mapping

import torch
import torch.nn as nn
import torch.nn.functional as F


def _load_soft_targets(path: str, num_classes: int) -> torch.Tensor:
    """Load confusion matrix JSON and row-normalize to get P(j|i)."""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    matrix = torch.tensor(data["matrix"], dtype=torch.float32)
    if matrix.shape != (num_classes, num_classes):
        raise ValueError(
            f"Confusion matrix shape {tuple(matrix.shape)} != expected ({num_classes}, {num_classes})"
        )
    row_sums = matrix.sum(dim=1, keepdim=True).clamp(min=1e-8)
    return matrix / row_sums


class SoftLabelCrossEntropy(nn.Module):
    """Cross-entropy with confusion-matrix-based soft labels.

    Training:  y_soft = (1 - alpha) * onehot_i + alpha * P(·|i)
               loss   = -sum_j y_soft_j * log_softmax(logits)_j
    Eval:      standard F.cross_entropy (hard labels).
    """

    def __init__(self, soft_targets: torch.Tensor, alpha: float = 0.20):
        super().__init__()
        self.register_buffer("soft_targets", soft_targets)
        self.alpha = float(alpha)

    def forward(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        if not self.training:
            return F.cross_entropy(logits, labels)

        num_classes = logits.size(1)
        soft_targets = self.soft_targets.to(logits.device)
        confusion_dist = soft_targets[labels]
        onehot = F.one_hot(labels, num_classes=num_classes).to(logits.dtype)
        y_soft = (1.0 - self.alpha) * onehot + self.alpha * confusion_dist

        log_probs = F.log_softmax(logits, dim=1)
        loss = -(y_soft * log_probs).sum(dim=1).mean()
        return loss


class SymmetricCrossEntropyLoss(nn.Module):
    """Symmetric cross-entropy for noisy single-label classification.

    SCE = alpha * CE + beta * RCE
    RCE = -sum_j softmax(logits)_j * log(clipped_onehot_j)
    """

    def __init__(self, alpha: float = 0.1, beta: float = 1.0, eps: float = 1e-4):
        super().__init__()
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.eps = float(eps)
        if self.alpha < 0:
            raise ValueError(f"MODEL.LOSS.SCE_ALPHA must be >= 0, got {self.alpha}")
        if self.beta < 0:
            raise ValueError(f"MODEL.LOSS.SCE_BETA must be >= 0, got {self.beta}")
        if not 0.0 < self.eps < 1.0:
            raise ValueError(f"MODEL.LOSS.SCE_EPS must be in (0, 1), got {self.eps}")

    def forward(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(logits, labels)
        num_classes = logits.size(1)
        probs = F.softmax(logits.float(), dim=1)
        onehot = F.one_hot(labels, num_classes=num_classes).to(
            dtype=probs.dtype,
            device=probs.device,
        )
        clipped_targets = onehot.clamp(min=self.eps, max=1.0)
        rce = -(probs * torch.log(clipped_targets)).sum(dim=1).mean()
        return self.alpha * ce + self.beta * rce


class GeneralizedCrossEntropyLoss(nn.Module):
    """Generalized cross-entropy for noisy single-label classification.

    GCE = (1 - p_y^q) / q, q in (0, 1].
    """

    def __init__(self, q: float = 0.7):
        super().__init__()
        self.q = float(q)
        if not 0.0 < self.q <= 1.0:
            raise ValueError(f"MODEL.LOSS.GCE_Q must be in (0, 1], got {self.q}")

    def forward(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(logits.float(), dim=1)
        p_y = probs.gather(1, labels.reshape(-1, 1)).squeeze(1).clamp(min=1e-8)
        return ((1.0 - p_y.pow(self.q)) / self.q).mean()


class GalaxyCriterion(nn.Module):
    def __init__(
        self,
        classification_loss: nn.Module,
        *,
        structural_loss: nn.Module | None = None,
        structural_loss_weight: float = 1.0,
    ):
        super().__init__()
        self.classification_loss = classification_loss
        self.structural_loss = structural_loss
        self.base_structural_loss_weight = float(structural_loss_weight)
        self.structural_loss_weight = float(structural_loss_weight)

    def set_structural_loss_weight(self, weight: float) -> None:
        self.structural_loss_weight = float(weight)

    @property
    def weight(self):
        return getattr(self.classification_loss, "weight", None)

    @weight.setter
    def weight(self, value) -> None:
        if hasattr(self.classification_loss, "weight"):
            self.classification_loss.weight = value

    def forward(self, outputs, batch):
        if isinstance(outputs, Mapping):
            logits = outputs.get("logits")
        else:
            logits = outputs

        if not isinstance(logits, torch.Tensor):
            raise ValueError("criterion expects logits tensor or mapping with key 'logits'")

        if isinstance(batch, Mapping):
            labels = batch.get("labels")
        else:
            labels = batch[1]

        if not isinstance(labels, torch.Tensor):
            raise ValueError("criterion expects labels tensor in batch")

        loss_cls = self.classification_loss(logits, labels)
        total_loss = loss_cls
        zero = logits.new_zeros(())
        loss_structural = zero
        loss_structural_weighted = zero
        structural_valid_count = 0

        if (
            self.structural_loss is not None
            and isinstance(outputs, Mapping)
            and isinstance(batch, Mapping)
        ):
            structural_output = outputs.get("structural_branch")
            structural_target = batch.get("structural_target")
            structural_valid = batch.get("structural_valid")

            if isinstance(structural_output, Mapping):
                predictions = structural_output.get("predictions")
            else:
                predictions = None

            if (
                isinstance(predictions, torch.Tensor)
                and isinstance(structural_target, torch.Tensor)
                and isinstance(structural_valid, torch.Tensor)
            ):
                valid_mask = structural_valid.reshape(-1).to(torch.bool)
                if bool(valid_mask.any()):
                    structural_valid_count = int(valid_mask.sum().item())
                    loss_structural = self.structural_loss(predictions[valid_mask], structural_target[valid_mask])
                    loss_structural_weighted = self.structural_loss_weight * loss_structural
                    total_loss = total_loss + loss_structural_weighted

        # Convert metrics to Python floats to avoid retaining CUDA storage between epochs.
        _to_float = lambda t: float(t.detach().item()) if isinstance(t, torch.Tensor) else float(t)
        return total_loss, {
            "loss_total": _to_float(total_loss),
            "loss_cls": _to_float(loss_cls),
            "loss_structural": _to_float(loss_structural),
            "loss_structural_weighted": _to_float(loss_structural_weighted),
            "structural_weight": float(self.structural_loss_weight),
            "structural_valid_count": structural_valid_count,
        }


def build_criterion(cfg) -> nn.Module:
    """Build loss function based on configuration.

    Args:
        cfg: Configuration object with MODEL.LOSS settings.

    Returns:
        Loss criterion module.
    """
    loss_cfg = getattr(cfg, "MODEL", None)
    loss_cfg = getattr(loss_cfg, "LOSS", None)
    if loss_cfg is None:
        raise AttributeError("Missing cfg.MODEL.LOSS; please update your yaml config")

    loss_type = str(getattr(loss_cfg, "TYPE", "ce")).lower().strip()
    ce_aliases = {"ce", "crossentropy", "cross_entropy"}
    supported_types = {*ce_aliases, "sce", "gce"}
    if loss_type not in supported_types:
        supported = ", ".join(sorted(supported_types))
        raise ValueError(f"Unsupported MODEL.LOSS.TYPE: {loss_type}. Use one of: {supported}")

    soft_cfg = getattr(loss_cfg, "SOFT_LABEL", None)
    soft_enabled = bool(getattr(soft_cfg, "ENABLED", False)) if soft_cfg is not None else False

    if loss_type not in ce_aliases and soft_enabled:
        raise ValueError(
            "MODEL.LOSS.SOFT_LABEL.ENABLED=True is only supported with MODEL.LOSS.TYPE='ce'; "
            f"got TYPE='{loss_type}'"
        )

    if loss_type in ce_aliases and soft_enabled:
        alpha = float(getattr(soft_cfg, "ALPHA", 0.20))
        cm_path = str(getattr(soft_cfg, "CONFUSION_MATRIX_PATH", "")).strip()
        if not cm_path:
            raise ValueError("MODEL.LOSS.SOFT_LABEL.ENABLED=True requires CONFUSION_MATRIX_PATH")
        num_classes = int(getattr(cfg.DATASET, "NUM_CLASSES", 0))
        if num_classes <= 0:
            raise ValueError("DATASET.NUM_CLASSES must be > 0 when soft labels are enabled")
        soft_targets = _load_soft_targets(cm_path, num_classes)
        cls_loss: nn.Module = SoftLabelCrossEntropy(soft_targets, alpha=alpha)
    elif loss_type in ce_aliases:
        cls_loss = nn.CrossEntropyLoss()
    elif loss_type == "sce":
        cls_loss = SymmetricCrossEntropyLoss(
            alpha=float(getattr(loss_cfg, "SCE_ALPHA", 0.1)),
            beta=float(getattr(loss_cfg, "SCE_BETA", 1.0)),
            eps=float(getattr(loss_cfg, "SCE_EPS", 1e-4)),
        )
    else:
        cls_loss = GeneralizedCrossEntropyLoss(q=float(getattr(loss_cfg, "GCE_Q", 0.7)))

    structural_enabled = bool(
        getattr(getattr(getattr(cfg, "MODEL", None), "STRUCTURAL_BRANCH", None), "ENABLED", False)
    )
    if not structural_enabled:
        return GalaxyCriterion(cls_loss)

    structural_type = str(getattr(loss_cfg, "STRUCTURAL_TYPE", "smooth_l1")).lower().strip()
    structural_weight = float(getattr(loss_cfg, "STRUCTURAL_WEIGHT", 1.0))
    if structural_weight < 0:
        raise ValueError(f"MODEL.LOSS.STRUCTURAL_WEIGHT must be >= 0, got {structural_weight}")
    if structural_type in {"smooth_l1", "smoothl1", "huber"}:
        beta = float(getattr(loss_cfg, "STRUCTURAL_BETA", 1.0))
        structural_loss = nn.SmoothL1Loss(beta=beta)
    elif structural_type in {"mse", "mse_loss"}:
        structural_loss = nn.MSELoss()
    else:
        raise ValueError(
            f"Unsupported structural loss type: {structural_type}. Use 'smooth_l1' or 'mse'"
        )

    return GalaxyCriterion(
        classification_loss=cls_loss,
        structural_loss=structural_loss,
        structural_loss_weight=structural_weight,
    )
