import hashlib
import json
import logging
import math
import os
import random
import shutil
from collections import Counter, defaultdict
from datetime import datetime

import pandas as pd
from tqdm import tqdm

ROOT = "/home/flynn/work/datasets/astro/kaggle"

IMG_DIR = os.path.join(ROOT, "images_training_rev1", "images_training_rev1")
CSV_PATH = os.path.join(ROOT, "training_solutions_rev1", "training_solutions_rev1.csv")
OUT_DIR = os.path.join(ROOT, "gz2_cls_seven_duplicated")

SPLITS = ("train", "val", "test")
SPLIT_RATIOS = {"train": 0.8, "val": 0.1, "test": 0.1}
COUNT_RULE = "val_count=floor(n*0.1+0.5); test_count=floor(n*0.1+0.5); train gets remainder"
SEED = 2026


def setup_logger(out_dir: str) -> logging.Logger:
    os.makedirs(out_dir, exist_ok=True)
    log_dir = os.path.join(out_dir, "logs")
    os.makedirs(log_dir, exist_ok=True)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = os.path.join(log_dir, f"gen_dataset_seven_{ts}.log")

    logger = logging.getLogger("gen_dataset_seven")
    logger.setLevel(logging.INFO)
    logger.propagate = False

    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()

    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
    )

    sh = logging.StreamHandler()
    sh.setLevel(logging.INFO)
    sh.setFormatter(fmt)

    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setLevel(logging.INFO)
    fh.setFormatter(fmt)

    logger.addHandler(sh)
    logger.addHandler(fh)

    logger.info("log file: %s", log_path)
    return logger


CLASSES = {
    0: "completely_round_smooth",
    1: "in_between_smooth",
    2: "cigar_shaped_smooth",
    3: "lenticular",
    4: "barred_spiral",
    5: "unbarred_spiral",
    6: "irregular",
}

def is_completely_round_smooth(row):
    return row["Class1.1"] >= 0.469 and row["Class7.1"] >= 0.5 and row["Class6.2"] >= 0.5


def is_in_between_smooth(row):
    return row["Class1.1"] >= 0.469 and row["Class7.2"] >= 0.5 and row["Class6.2"] >= 0.5


def is_cigar_shaped_smooth(row):
    return row["Class1.1"] >= 0.469 and row["Class7.3"] >= 0.5 and row["Class6.2"] >= 0.5


def is_lenticular(row):
    return row["Class1.2"] >= 0.430 and row["Class2.1"] >= 0.602 and row["Class6.2"] >= 0.5


def is_barred_spiral(row):
    return (
        row["Class1.2"] >= 0.430
        and row["Class2.2"] >= 0.715
        and row["Class3.1"] >= 0.715
        and row["Class4.1"] >= 0.619
    )


def is_unbarred_spiral(row):
    return (
        row["Class1.2"] >= 0.430
        and row["Class2.2"] >= 0.715
        and row["Class3.2"] >= 0.715
        and row["Class4.1"] >= 0.619
    )


def is_irregular(row):
    disturbed = max(
        row["Class8.3"],
        row["Class8.4"],
        row["Class8.5"],
        row["Class8.6"],
        row["Class8.7"],
    )
    return row["Class6.1"] >= 0.420 and disturbed >= 0.50


CHECK_FUNCS = {
    0: is_completely_round_smooth,
    1: is_in_between_smooth,
    2: is_cigar_shaped_smooth,
    3: is_lenticular,
    4: is_barred_spiral,
    5: is_unbarred_spiral,
    6: is_irregular,
}


def stable_class_seed(seed: int, class_name: str) -> int:
    digest = hashlib.sha256(f"{int(seed)}:{class_name}".encode("utf-8")).hexdigest()
    return int(digest[:16], 16)


def ten_percent_count(count: int) -> int:
    return int(math.floor(float(count) * 0.1 + 0.5))


def load_dataframe(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path, dtype={"GalaxyID": str})
    df["image"] = df["GalaxyID"].astype(str).str.strip() + ".jpg"
    return df


def filter_clean_samples(df: pd.DataFrame, image_dir: str):
    samples = {k: [] for k in CLASSES.keys()}

    matched_by_image = {}
    multi_match_counter = Counter()
    pair_overlap_counter = Counter()
    missing_images = 0

    for _, row in tqdm(df.iterrows(), total=len(df), desc="Filtering clean samples"):
        img_path = os.path.join(image_dir, row["image"])
        if not os.path.exists(img_path):
            missing_images += 1
            continue

        matched_labels = [label for label, fn in CHECK_FUNCS.items() if fn(row)]
        if not matched_labels:
            continue

        matched_by_image[img_path] = tuple(sorted(matched_labels))
        if len(matched_labels) > 1:
            multi_match_counter[len(matched_labels)] += 1
            matched_sorted = sorted(matched_labels)
            for i in range(len(matched_sorted)):
                for j in range(i + 1, len(matched_sorted)):
                    pair_overlap_counter[(matched_sorted[i], matched_sorted[j])] += 1

        # Preserve single-label output by assigning the lowest matching label.
        assigned_label = min(matched_labels)
        samples[assigned_label].append(img_path)

    return samples, matched_by_image, multi_match_counter, pair_overlap_counter, missing_images


def print_overlap_report(
    logger: logging.Logger,
    matched_map,
    multi_match_counter: Counter,
    pair_overlap_counter: Counter,
):
    total_matched = len(matched_map)
    if total_matched == 0:
        logger.info("[overlap] no matched samples; nothing to report")
        return

    multi_matched = sum(1 for v in matched_map.values() if len(v) > 1)
    logger.info("========== Overlap report (multi-label matches) ==========")
    logger.info(
        "[overlap] matched_images=%d, multi_label_images=%d (%.2f%%)",
        total_matched,
        multi_matched,
        (multi_matched / total_matched) * 100,
    )

    if multi_match_counter:
        buckets = ", ".join(f"{k}-labels:{v}" for k, v in sorted(multi_match_counter.items()))
        logger.info("[overlap] multi-label buckets: %s", buckets)

    overlap_matrix = defaultdict(lambda: defaultdict(int))
    for (a, b), cnt in pair_overlap_counter.items():
        overlap_matrix[a][b] = cnt
        overlap_matrix[b][a] = cnt

    if pair_overlap_counter:
        logger.info("[overlap] top pair overlaps:")
        for (a, b), cnt in pair_overlap_counter.most_common(10):
            logger.info("  - (%d:%s) <-> (%d:%s): %d", a, CLASSES[a], b, CLASSES[b], cnt)

    labels = list(CLASSES.keys())
    header = "     " + " ".join(f"{l:>4}" for l in labels)
    logger.info("[overlap] overlap matrix (counts of co-matched images)")
    logger.info(header)
    for i in labels:
        row_vals = []
        for j in labels:
            if i == j:
                row_vals.append("   -")
            else:
                row_vals.append(f"{overlap_matrix[i].get(j, 0):>4}")
        logger.info(f"{i:>3}  " + " ".join(row_vals))
    logger.info("========================================================")


def sort_paths(paths):
    return sorted(paths, key=lambda path: os.path.basename(path))


def split_relative_path(split_name: str, class_name: str, image_path: str) -> str:
    return os.path.join(split_name, class_name, os.path.basename(image_path)).replace(os.sep, "/")


def make_split_plan(samples, seed: int):
    split_plan = {split: {label: [] for label in CLASSES.keys()} for split in SPLITS}
    per_class = {}

    for label in sorted(CLASSES):
        class_name = CLASSES[label]
        img_list = list(samples[label])
        rng = random.Random(stable_class_seed(seed, class_name))
        rng.shuffle(img_list)

        test_count = ten_percent_count(len(img_list))
        val_count = ten_percent_count(len(img_list))
        if test_count + val_count > len(img_list):
            raise ValueError(
                f"Invalid split counts for {class_name}: "
                f"source={len(img_list)}, val={val_count}, test={test_count}"
            )

        test_imgs = img_list[:test_count]
        val_imgs = img_list[test_count : test_count + val_count]
        train_imgs = img_list[test_count + val_count :]

        split_plan["train"][label] = sort_paths(train_imgs)
        split_plan["val"][label] = sort_paths(val_imgs)
        split_plan["test"][label] = sort_paths(test_imgs)

        per_class[class_name] = {
            "class_index": int(label),
            "source_count": int(len(img_list)),
            "train_count": int(len(train_imgs)),
            "val_count": int(len(val_imgs)),
            "test_count": int(len(test_imgs)),
        }

    return split_plan, per_class


def split_totals(per_class):
    totals = Counter()
    for stats in per_class.values():
        totals["source"] += int(stats["source_count"])
        totals["train"] += int(stats["train_count"])
        totals["val"] += int(stats["val_count"])
        totals["test"] += int(stats["test_count"])
    return totals


def iter_split_images(split_plan):
    for split_name in SPLITS:
        for label in sorted(CLASSES):
            class_name = CLASSES[label]
            for image_path in split_plan[split_name][label]:
                yield split_name, label, class_name, image_path


def split_fingerprint(records) -> str:
    payload = "\n".join(record["relative_path"] for record in records).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def build_manifest_payload(split_plan, per_class, seed: int):
    records = []
    seen_images = set()
    seen_source_paths = set()

    for split_name, label, class_name, image_path in iter_split_images(split_plan):
        image_name = os.path.basename(image_path)
        if image_name in seen_images:
            raise ValueError(f"Duplicate image in split plan: {image_name}")
        if image_path in seen_source_paths:
            raise ValueError(f"Duplicate source path in split plan: {image_path}")

        seen_images.add(image_name)
        seen_source_paths.add(image_path)

        records.append(
            {
                "image": image_name,
                "source_path": image_path,
                "relative_path": split_relative_path(split_name, class_name, image_path),
                "split": split_name,
                "class_index": int(label),
                "class_name": class_name,
            }
        )

    totals = split_totals(per_class)
    payload = {
        "source_csv": CSV_PATH,
        "image_dir": IMG_DIR,
        "output_dir": OUT_DIR,
        "seed": int(seed),
        "ratios": dict(SPLIT_RATIOS),
        "count_rule": COUNT_RULE,
        "classes": [
            {"class_index": int(label), "class_name": CLASSES[label]} for label in sorted(CLASSES)
        ],
        "totals": {
            "source": int(totals["source"]),
            "train": int(totals["train"]),
            "val": int(totals["val"]),
            "test": int(totals["test"]),
        },
        "per_class": per_class,
        "images": records,
    }
    payload["fingerprint_sha256"] = split_fingerprint(records)
    return payload


def rebuild_split_dirs(out_dir: str, logger: logging.Logger):
    for split_name in SPLITS:
        split_dir = os.path.join(out_dir, split_name)
        if os.path.exists(split_dir):
            logger.info("removing existing split dir: %s", split_dir)
            shutil.rmtree(split_dir)

    for split_name in SPLITS:
        for class_name in CLASSES.values():
            os.makedirs(os.path.join(out_dir, split_name, class_name), exist_ok=True)


def copy_split_files(split_plan, out_dir: str, logger: logging.Logger):
    copied = 0
    for split_name, _, class_name, image_path in iter_split_images(split_plan):
        dst = os.path.join(out_dir, split_name, class_name, os.path.basename(image_path))
        shutil.copy(image_path, dst)
        copied += 1
    logger.info("copied_images=%d", copied)


def write_manifest(payload, out_dir: str, seed: int) -> str:
    manifest_path = os.path.join(out_dir, f"split_manifest_seed{seed}.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
        f.write("\n")
    return manifest_path


def log_split_stats(logger: logging.Logger, per_class):
    logger.info("===== Split Summary =====")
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

    for label in sorted(CLASSES):
        class_name = CLASSES[label]
        stats = per_class[class_name]
        source_count = int(stats["source_count"])
        train_count = int(stats["train_count"])
        val_count = int(stats["val_count"])
        test_count = int(stats["test_count"])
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

    totals = split_totals(per_class)
    total_source = max(1, int(totals["source"]))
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
    logger.info("=========================")


def main():
    logger = setup_logger(OUT_DIR)

    logger.info("ROOT=%s", ROOT)
    logger.info("IMG_DIR=%s", IMG_DIR)
    logger.info("CSV_PATH=%s", CSV_PATH)
    logger.info("OUT_DIR=%s", OUT_DIR)
    logger.info("SPLIT_RATIOS=%s", SPLIT_RATIOS)
    logger.info("COUNT_RULE=%s", COUNT_RULE)
    logger.info("SEED=%d", SEED)

    df = load_dataframe(CSV_PATH)
    (
        samples,
        matched_by_image,
        multi_match_counter,
        pair_overlap_counter,
        missing_images,
    ) = filter_clean_samples(df, IMG_DIR)

    logger.info("csv_rows=%d", len(df))
    logger.info("missing_images=%d", missing_images)
    logger.info("[total samples] %d", sum(len(v) for v in samples.values()))
    print_overlap_report(logger, matched_by_image, multi_match_counter, pair_overlap_counter)

    split_plan, per_class = make_split_plan(samples, SEED)
    manifest_payload = build_manifest_payload(split_plan, per_class, SEED)
    log_split_stats(logger, per_class)
    logger.info("split_fingerprint_sha256=%s", manifest_payload["fingerprint_sha256"])

    rebuild_split_dirs(OUT_DIR, logger)
    copy_split_files(split_plan, OUT_DIR, logger)
    manifest_path = write_manifest(manifest_payload, OUT_DIR, SEED)

    totals = manifest_payload["totals"]
    logger.info("manifest written: %s", manifest_path)
    logger.info(
        "Done. 7-class clean samples written to %s | train=%d val=%d test=%d total=%d",
        OUT_DIR,
        totals["train"],
        totals["val"],
        totals["test"],
        totals["source"],
    )


if __name__ == "__main__":
    main()
