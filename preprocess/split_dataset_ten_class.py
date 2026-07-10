from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import random
import shutil
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

IMG_EXTS = {".jpg", ".jpeg", ".png"}
DEFAULT_SOURCE_ROOT = Path("/home/flynn/work/datasets/astro/export_galaxy10_decals/images")
DEFAULT_OUTPUT_ROOT = Path("/home/flynn/work/datasets/astro/datasets/gzd5_cls_ten_final")
DEFAULT_SEED = 2026


@dataclass(frozen=True)
class ClassSplit:
    class_name: str
    train_files: list[str]
    val_files: list[str]
    test_files: list[str]

    @property
    def source_count(self) -> int:
        return len(self.train_files) + len(self.val_files) + len(self.test_files)


@dataclass(frozen=True)
class SplitPlan:
    classes: list[str]
    splits: dict[str, ClassSplit]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Split an unsplit ImageFolder-style class directory into train/val/test "
            "with per-class 8:1:1 sampling."
        )
    )
    parser.add_argument(
        "--source-root",
        type=Path,
        default=DEFAULT_SOURCE_ROOT,
        help=f"Unsplit dataset root containing class directories. Default: {DEFAULT_SOURCE_ROOT}",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help=f"Output dataset root. Default: {DEFAULT_OUTPUT_ROOT}",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Deterministic split seed. Default: {DEFAULT_SEED}",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Build the split plan, log stats, and write manifest, but do not copy images.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow deleting and recreating output-root for a non-dry run.",
    )
    return parser.parse_args()


def setup_logger(output_root: Path, *, seed: int, dry_run: bool) -> tuple[logging.Logger, Path]:
    output_root.mkdir(parents=True, exist_ok=True)
    log_dir = output_root / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    mode = "dryrun" if dry_run else "copy"
    log_path = log_dir / f"split_flat_dataset_seed{seed}_{mode}_{ts}.log"

    logger = logging.getLogger("split_flat_dataset")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    stream_handler = logging.StreamHandler()
    stream_handler.setLevel(logging.INFO)
    stream_handler.setFormatter(formatter)

    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(formatter)

    logger.addHandler(stream_handler)
    logger.addHandler(file_handler)
    logger.info("log file: %s", log_path)
    return logger, log_path


def ensure_output_ready(
    output_root: Path, *, source_root: Path, dry_run: bool, overwrite: bool
) -> None:
    source_resolved = source_root.resolve()
    output_resolved = output_root.resolve()
    if output_resolved == source_resolved:
        raise ValueError("output-root must differ from source-root")
    try:
        output_resolved.relative_to(source_resolved)
    except ValueError:
        pass
    else:
        raise ValueError("output-root must not be inside source-root")
    try:
        source_resolved.relative_to(output_resolved)
    except ValueError:
        pass
    else:
        raise ValueError("output-root must not contain source-root")

    if dry_run:
        return

    if output_root.exists():
        if not overwrite:
            raise FileExistsError(
                f"Output root already exists: {output_root}. Use --overwrite to recreate it."
            )
        shutil.rmtree(output_root)
    output_root.mkdir(parents=True, exist_ok=True)


def infer_classes(source_root: Path) -> list[str]:
    if not source_root.is_dir():
        raise FileNotFoundError(f"source-root is not a directory: {source_root}")

    classes = sorted(
        item.name
        for item in source_root.iterdir()
        if item.is_dir() and not item.name.startswith(".")
    )
    if not classes:
        raise ValueError(f"No class directories found under {source_root}")
    return classes


def image_files(class_dir: Path) -> list[str]:
    if not class_dir.is_dir():
        raise FileNotFoundError(f"Missing class directory: {class_dir}")
    return sorted(
        item.name
        for item in class_dir.iterdir()
        if item.is_file() and item.suffix.lower() in IMG_EXTS
    )


def stable_class_seed(seed: int, class_name: str) -> int:
    digest = hashlib.sha256(f"{int(seed)}:{class_name}".encode("utf-8")).hexdigest()
    return int(digest[:16], 16)


def ten_percent_count(count: int) -> int:
    return int(math.floor(float(count) * 0.1 + 0.5))


def make_split_plan(source_root: Path, *, seed: int) -> SplitPlan:
    classes = infer_classes(source_root)
    splits: dict[str, ClassSplit] = {}

    for class_name in classes:
        files = image_files(source_root / class_name)
        if not files:
            raise ValueError(f"No images found for class {class_name}: {source_root / class_name}")

        shuffled = list(files)
        rng = random.Random(stable_class_seed(seed, class_name))
        rng.shuffle(shuffled)

        val_count = ten_percent_count(len(shuffled))
        test_count = ten_percent_count(len(shuffled))
        if val_count + test_count > len(shuffled):
            raise ValueError(
                f"Invalid split counts for class {class_name}: "
                f"source={len(shuffled)}, val={val_count}, test={test_count}"
            )

        test_files = sorted(shuffled[:test_count])
        val_files = sorted(shuffled[test_count : test_count + val_count])
        train_files = sorted(shuffled[test_count + val_count :])

        splits[class_name] = ClassSplit(
            class_name=class_name,
            train_files=train_files,
            val_files=val_files,
            test_files=test_files,
        )

    return SplitPlan(classes=classes, splits=splits)


def iter_split_rels(plan: SplitPlan) -> list[str]:
    rels: list[str] = []
    for class_name in plan.classes:
        class_split = plan.splits[class_name]
        rels.extend(f"train/{class_name}/{name}" for name in class_split.train_files)
        rels.extend(f"val/{class_name}/{name}" for name in class_split.val_files)
        rels.extend(f"test/{class_name}/{name}" for name in class_split.test_files)
    return sorted(rels)


def split_fingerprint(plan: SplitPlan) -> str:
    payload = "\n".join(iter_split_rels(plan)).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def split_totals(plan: SplitPlan) -> Counter[str]:
    totals: Counter[str] = Counter()
    for class_name in plan.classes:
        class_split = plan.splits[class_name]
        totals.update(
            {
                "source": class_split.source_count,
                "train": len(class_split.train_files),
                "val": len(class_split.val_files),
                "test": len(class_split.test_files),
            }
        )
    return totals


def log_split_stats(logger: logging.Logger, plan: SplitPlan, *, seed: int) -> None:
    logger.info("===== Split Summary =====")
    logger.info("seed=%d", int(seed))
    logger.info("split_fingerprint_sha256=%s", split_fingerprint(plan))
    logger.info(
        "%-30s %8s %8s %8s %8s %9s %9s %9s",
        "class",
        "source",
        "train",
        "val",
        "test",
        "train_pct",
        "val_pct",
        "test_pct",
    )

    totals = split_totals(plan)
    for class_name in plan.classes:
        class_split = plan.splits[class_name]
        source_count = class_split.source_count
        train_count = len(class_split.train_files)
        val_count = len(class_split.val_files)
        test_count = len(class_split.test_files)
        denom = max(1, source_count)
        logger.info(
            "%-30s %8d %8d %8d %8d %8.2f%% %8.2f%% %8.2f%%",
            class_name,
            source_count,
            train_count,
            val_count,
            test_count,
            100.0 * train_count / denom,
            100.0 * val_count / denom,
            100.0 * test_count / denom,
        )

    total_source = max(1, totals["source"])
    logger.info(
        "%-30s %8d %8d %8d %8d %8.2f%% %8.2f%% %8.2f%%",
        "TOTAL",
        totals["source"],
        totals["train"],
        totals["val"],
        totals["test"],
        100.0 * totals["train"] / total_source,
        100.0 * totals["val"] / total_source,
        100.0 * totals["test"] / total_source,
    )

    for class_name in plan.classes:
        test_files = plan.splits[class_name].test_files
        preview = ", ".join(test_files[:8])
        if len(test_files) > 8:
            preview += ", ..."
        logger.info("test preview | %-30s | %s", class_name, preview)


def manifest_payload(
    *,
    source_root: Path,
    output_root: Path,
    seed: int,
    dry_run: bool,
    plan: SplitPlan,
) -> dict[str, object]:
    per_class: dict[str, dict[str, object]] = {}
    for class_name in plan.classes:
        class_split = plan.splits[class_name]
        per_class[class_name] = {
            "source_count": class_split.source_count,
            "train_count": len(class_split.train_files),
            "val_count": len(class_split.val_files),
            "test_count": len(class_split.test_files),
            "train": [f"train/{class_name}/{name}" for name in class_split.train_files],
            "val": [f"val/{class_name}/{name}" for name in class_split.val_files],
            "test": [f"test/{class_name}/{name}" for name in class_split.test_files],
        }

    totals = split_totals(plan)
    return {
        "source_root": str(source_root),
        "output_root": str(output_root),
        "seed": int(seed),
        "dry_run": bool(dry_run),
        "ratios": {"train": 0.8, "val": 0.1, "test": 0.1},
        "count_rule": "val_count=floor(n*0.1+0.5); test_count=floor(n*0.1+0.5); train gets remainder",
        "image_extensions": sorted(IMG_EXTS),
        "fingerprint_sha256": split_fingerprint(plan),
        "classes": list(plan.classes),
        "totals": {
            "source": int(totals["source"]),
            "train": int(totals["train"]),
            "val": int(totals["val"]),
            "test": int(totals["test"]),
        },
        "per_class": per_class,
    }


def write_manifest(
    output_root: Path,
    *,
    source_root: Path,
    seed: int,
    dry_run: bool,
    plan: SplitPlan,
) -> Path:
    manifest_path = output_root / f"split_manifest_seed{seed}.json"
    payload = manifest_payload(
        source_root=source_root,
        output_root=output_root,
        seed=seed,
        dry_run=dry_run,
        plan=plan,
    )
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
        f.write("\n")
    return manifest_path


def copy_named_files(src_dir: Path, dst_dir: Path, names: list[str]) -> None:
    dst_dir.mkdir(parents=True, exist_ok=True)
    for name in names:
        shutil.copy2(src_dir / name, dst_dir / name)


def write_dataset(source_root: Path, output_root: Path, plan: SplitPlan) -> None:
    for class_name in plan.classes:
        class_split = plan.splits[class_name]
        class_src_dir = source_root / class_name
        copy_named_files(
            class_src_dir,
            output_root / "train" / class_name,
            class_split.train_files,
        )
        copy_named_files(
            class_src_dir,
            output_root / "val" / class_name,
            class_split.val_files,
        )
        copy_named_files(
            class_src_dir,
            output_root / "test" / class_name,
            class_split.test_files,
        )


def main() -> None:
    args = parse_args()
    source_root = args.source_root.expanduser().resolve()
    output_root = args.output_root.expanduser().resolve()
    seed = int(args.seed)
    dry_run = bool(args.dry_run)

    ensure_output_ready(
        output_root,
        source_root=source_root,
        dry_run=dry_run,
        overwrite=bool(args.overwrite),
    )
    logger, _log_path = setup_logger(output_root, seed=seed, dry_run=dry_run)

    logger.info("source_root=%s", source_root)
    logger.info("output_root=%s", output_root)
    logger.info("seed=%d", seed)
    logger.info("dry_run=%s | overwrite=%s", dry_run, bool(args.overwrite))

    plan = make_split_plan(source_root, seed=seed)
    log_split_stats(logger, plan, seed=seed)

    manifest_path = write_manifest(
        output_root,
        source_root=source_root,
        seed=seed,
        dry_run=dry_run,
        plan=plan,
    )
    logger.info("manifest written: %s", manifest_path)

    if dry_run:
        logger.info("dry-run complete; no images were copied")
        return

    write_dataset(source_root, output_root, plan)
    totals = split_totals(plan)
    logger.info(
        "dataset written: %s | train=%d val=%d test=%d total=%d",
        output_root,
        totals["train"],
        totals["val"],
        totals["test"],
        totals["source"],
    )


if __name__ == "__main__":
    main()
