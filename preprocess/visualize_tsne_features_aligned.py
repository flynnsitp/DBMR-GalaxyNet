from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler

DEFAULT_COLORS = [
    "#1f77b4",
    "#ff7f0e",
    "#2ca02c",
    "#d62728",
    "#9467bd",
    "#8c564b",
    "#e377c2",
    "#7f7f7f",
    "#bcbd22",
    "#17becf",
]

SEVEN_CLASS_TARGET_MAPPING = {
    0: "completely_round_smooth",
    1: "in_between_smooth",
    2: "cigar_shaped_smooth",
    3: "lenticular",
    4: "barred_spiral",
    5: "unbarred_spiral",
    6: "irregular",
}

TEN_CLASS_TARGET_MAPPING = {
    0: "barred_spiral",
    1: "cigar_shaped_smooth",
    2: "disturbed",
    3: "edge_on_no_bulge",
    4: "edge_on_with_bulge",
    5: "in_between_round_smooth",
    6: "merging",
    7: "round_smooth",
    8: "unbarred_loose_spiral",
    9: "unbarred_tight_spiral",
}

LEGEND_LOCATIONS = {
    "upper_left": "upper left",
    "upper_right": "upper right",
    "lower_right": "lower right",
}

LEGEND_ANCHORS = {
    "upper_left": (0.0, 1.0),
    "upper_right": (1.0, 1.0),
    "lower_right": (1.0, 0.0),
}


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Visualize feature JSONL files with t-SNE using morphology-style output."
    )
    parser.add_argument(
        "--input_jsonl",
        type=str,
        nargs="+",
        default=[
            "/home/flynn/work/run_logs/galaxy/gz2_cls_seven_duplicated/convNext_224/test-20260708-092710/features_fused.jsonl",
        ],
        help="One or more JSONL files exported by test.py feature export.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="tsne_feature_plots",
        help="Directory for output t-SNE figures.",
    )
    parser.add_argument(
        "--standardize",
        action="store_true",
        default=True,
        help="Apply z-score standardization before t-SNE (default: enabled).",
    )
    parser.add_argument(
        "--no-standardize",
        action="store_false",
        dest="standardize",
        help="Disable z-score standardization before t-SNE.",
    )
    parser.add_argument(
        "--perplexity",
        type=float,
        default=30.0,
        help="t-SNE perplexity. Will be clamped to fit the sample size.",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=200.0,
        help="t-SNE learning rate.",
    )
    parser.add_argument(
        "--n-iter",
        type=int,
        default=1000,
        help="Maximum number of t-SNE iterations.",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed used by t-SNE.",
    )
    parser.add_argument(
        "--figsize",
        type=float,
        nargs=2,
        default=(10.0, 8.0),
        metavar=("WIDTH", "HEIGHT"),
        help="Figure size in inches. Default: 10 8",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=600,
        help="Saved figure DPI.",
    )
    parser.add_argument(
        "--point-size",
        type=float,
        default=70.0,
        help="Marker size used for both scatter points and legend symbols.",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.80,
        help="Scatter point transparency.",
    )
    parser.add_argument(
        "--legend-position",
        type=str,
        choices=tuple(LEGEND_LOCATIONS),
        default="upper_right",
        help="Legend position inside the plot area.",
    )
    parser.add_argument(
        "--font-size",
        type=float,
        default=22.0,
        help="Font size used for text shown in the figure.",
    )
    parser.add_argument(
        "--font-family",
        type=str,
        default="Times New Roman",
        help="Font family used for text shown in the figure.",
    )
    parser.add_argument(
        "--legend-x-offset",
        type=float,
        default=0.15,
        help="Horizontal offset applied to the legend anchor; positive values move it right.",
    )
    return parser


def normalize_label_text(value: str) -> str:
    normalized = str(value).strip().casefold().replace("_", " ").replace("-", " ")
    return " ".join(normalized.split())


SEVEN_CLASS_ID_MAPPING = {
    normalize_label_text(label_name): class_id
    for class_id, label_name in SEVEN_CLASS_TARGET_MAPPING.items()
}


TEN_CLASS_ID_MAPPING = {
    normalize_label_text(label_name): class_id
    for class_id, label_name in TEN_CLASS_TARGET_MAPPING.items()
}


def resolve_class_id_mapping(labels: list[str]) -> dict[str, int]:
    normalized_labels = {normalize_label_text(label_name) for label_name in labels}
    if normalized_labels and normalized_labels.issubset(set(SEVEN_CLASS_ID_MAPPING)):
        return SEVEN_CLASS_ID_MAPPING
    if normalized_labels and normalized_labels.issubset(set(TEN_CLASS_ID_MAPPING)):
        return TEN_CLASS_ID_MAPPING
    return {}


def get_class_id(label_name: str, class_id_mapping: dict[str, int]) -> int | None:
    return class_id_mapping.get(normalize_label_text(label_name))


def resolve_class_tag(labels: list[str]) -> str:
    class_id_mapping = resolve_class_id_mapping(labels)
    if class_id_mapping is SEVEN_CLASS_ID_MAPPING:
        return "7cls"
    if class_id_mapping is TEN_CLASS_ID_MAPPING:
        return "10cls"
    return f"{len(set(labels))}cls"


def configure_matplotlib(font_size: float, font_family: str) -> None:
    matplotlib.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": [font_family, "STIXGeneral", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "axes.unicode_minus": False,
            "font.size": float(font_size),
            "axes.titlesize": float(font_size),
            "figure.titlesize": float(font_size),
            "axes.labelsize": float(font_size),
            "xtick.labelsize": max(float(font_size) - 1.0, 1.0),
            "ytick.labelsize": max(float(font_size) - 1.0, 1.0),
            "legend.fontsize": float(font_size),
        }
    )


def resolve_legend_anchor(legend_position: str, legend_x_offset: float) -> tuple[float, float]:
    anchor_x, anchor_y = LEGEND_ANCHORS[legend_position]
    return anchor_x + float(legend_x_offset), anchor_y


def load_jsonl_records(input_jsonl: str) -> list[dict[str, Any]]:
    jsonl_path = Path(input_jsonl)
    if not jsonl_path.exists():
        raise FileNotFoundError(f"Input JSONL does not exist: {input_jsonl}")

    print(f"[load] reading JSONL: {os.path.abspath(input_jsonl)}")
    records: list[dict[str, Any]] = []
    with jsonl_path.open("r", encoding="utf-8") as file:
        for line_no, line in enumerate(file, start=1):
            payload = line.strip()
            if not payload:
                continue
            try:
                record = json.loads(payload)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {input_jsonl}:{line_no}: {exc.msg}") from exc
            if not isinstance(record, dict):
                raise ValueError(f"Each JSONL row must be an object: {input_jsonl}:{line_no}")
            records.append(record)

            if line_no % 1000 == 0:
                print(f"[load] parsed {line_no} lines from {jsonl_path.name}")

    print(f"[load] finished {jsonl_path.name}: {len(records)} records")
    return records


def is_finite_number(value: Any) -> bool:
    if isinstance(value, bool) or value is None:
        return False
    if isinstance(value, (int, float, np.integer, np.floating)):
        return bool(np.isfinite(value))
    return False


def build_feature_matrix(
    records: list[dict[str, Any]],
) -> tuple[np.ndarray, list[str], dict[str, int], dict[str, int], int]:
    kept_vectors: list[list[float]] = []
    kept_labels: list[str] = []
    status_counter: Counter[str] = Counter()
    invalid_counter: Counter[str] = Counter()
    dropped_count = 0
    expected_dim: int | None = None

    for record in records:
        status_counter["total"] += 1

        label_name = str(record.get("label_name", "")).strip()
        if not label_name:
            label_id = record.get("label_id")
            if label_id is None or (isinstance(label_id, str) and not label_id.strip()):
                invalid_counter["missing_label"] += 1
                dropped_count += 1
                continue
            label_name = str(label_id)

        feature = record.get("feature")
        if not isinstance(feature, list) or len(feature) == 0:
            invalid_counter["missing_feature"] += 1
            dropped_count += 1
            continue

        vector: list[float] = []
        valid = True
        for value in feature:
            if not is_finite_number(value):
                invalid_counter["invalid_feature_vector"] += 1
                dropped_count += 1
                valid = False
                break
            vector.append(float(value))

        if not valid:
            continue

        if expected_dim is None:
            expected_dim = len(vector)
        elif len(vector) != expected_dim:
            invalid_counter["inconsistent_feature_dim"] += 1
            dropped_count += 1
            continue

        kept_vectors.append(vector)
        kept_labels.append(label_name)
        status_counter["ok"] += 1

    status_counter["dropped"] = dropped_count

    if not kept_vectors:
        raise ValueError("No valid samples remain after filtering incomplete feature vectors.")

    matrix = np.asarray(kept_vectors, dtype=np.float64)
    return matrix, kept_labels, dict(status_counter), dict(invalid_counter), dropped_count


def maybe_standardize_features(features: np.ndarray, standardize: bool) -> np.ndarray:
    if not standardize:
        return features
    scaler = StandardScaler()
    return scaler.fit_transform(features)


def resolve_perplexity(perplexity: float, n_samples: int) -> float:
    if n_samples < 2:
        raise ValueError("t-SNE requires at least 2 valid samples.")
    upper = max(1.0, float(n_samples - 1))
    adjusted = min(float(perplexity), upper)
    if adjusted < 1.0:
        raise ValueError("Perplexity must be at least 1 after adjustment.")
    return adjusted


def run_tsne(
    features: np.ndarray,
    perplexity: float,
    learning_rate: float,
    n_iter: int,
    random_state: int,
) -> tuple[np.ndarray, float]:
    effective_perplexity = resolve_perplexity(perplexity, features.shape[0])
    common_kwargs = {
        "n_components": 2,
        "perplexity": effective_perplexity,
        "learning_rate": learning_rate,
        "init": "pca",
        "random_state": random_state,
    }
    try:
        tsne = TSNE(max_iter=n_iter, **common_kwargs)
    except TypeError:
        tsne = TSNE(n_iter=n_iter, **common_kwargs)
    embedding = tsne.fit_transform(features)
    return embedding, effective_perplexity


def scatter_by_class(
    embedding: np.ndarray,
    labels: list[str],
    output_path: str,
    figsize: tuple[float, float],
    dpi: int,
    point_size: float,
    alpha: float,
    legend_position: str,
    font_size: float,
    font_family: str,
    legend_x_offset: float,
) -> None:
    configure_matplotlib(font_size=font_size, font_family=font_family)
    class_id_mapping = resolve_class_id_mapping(labels)
    unique_labels = sorted(
        set(labels),
        key=lambda label_name: (
            get_class_id(label_name, class_id_mapping) is None,
            (
                get_class_id(label_name, class_id_mapping)
                if get_class_id(label_name, class_id_mapping) is not None
                else label_name
            ),
        ),
    )
    figure, axis = plt.subplots(figsize=figsize)

    for idx, label_name in enumerate(unique_labels):
        mask = np.asarray([item == label_name for item in labels], dtype=bool)
        class_id = get_class_id(label_name, class_id_mapping)
        axis.scatter(
            embedding[mask, 0],
            embedding[mask, 1],
            s=point_size,
            alpha=alpha,
            c=DEFAULT_COLORS[idx % len(DEFAULT_COLORS)],
            marker="o",
            edgecolors="white",
            linewidths=0.35,
            label=str(class_id) if class_id is not None else label_name,
        )

    axis.set_xticks([])
    axis.set_yticks([])
    for spine in axis.spines.values():
        spine.set_visible(False)
    axis.legend(
        loc=LEGEND_LOCATIONS[legend_position],
        bbox_to_anchor=resolve_legend_anchor(legend_position, legend_x_offset),
        frameon=True,
        markerscale=1.0,
        scatterpoints=1,
    )
    figure.tight_layout()

    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(target, dpi=dpi, bbox_inches="tight")
    figure.savefig(target.with_suffix(".svg"), bbox_inches="tight")
    plt.close(figure)


def print_summary(
    *,
    input_jsonl: str,
    output_path: str,
    total_records: int,
    valid_samples: int,
    dropped_count: int,
    class_counts: Counter[str],
    status_counter: dict[str, int],
    invalid_counter: dict[str, int],
    standardize: bool,
    effective_perplexity: float,
    vector_dim: int,
) -> None:
    detected_classes = sorted(class_counts)

    print("========== t-SNE feature summary ==========")
    print(f"Input JSONL             : {os.path.abspath(input_jsonl)}")
    print(f"Output figure           : {os.path.abspath(output_path)}")
    print(f"Total records           : {total_records}")
    print(f"Valid samples           : {valid_samples}")
    print(f"Dropped samples         : {dropped_count}")
    print(f"Detected classes        : {len(detected_classes)}")
    print(f"Class names             : {', '.join(detected_classes)}")
    print(f"Vector dimension        : {vector_dim}")
    print(f"Feature mode            : {'standardized' if standardize else 'raw'}")
    print(f"Effective perplexity    : {effective_perplexity:g}")

    print("---------- Record status counts ----------")
    for status_name in sorted(status_counter):
        print(f"{status_name:24s}: {status_counter[status_name]}")

    print("---------- Dropped reasons ----------")
    if invalid_counter:
        for reason in sorted(invalid_counter):
            print(f"{reason:24s}: {invalid_counter[reason]}")
    else:
        print("none                    : 0")

    print("---------- Valid class counts ----------")
    for class_name in sorted(class_counts):
        print(f"{class_name:24s}: {class_counts[class_name]}")
    print("========================================")


def build_output_path(
    input_jsonl: str, output_dir: str, labels: list[str], used_names: set[str]
) -> str:
    base_name = Path(input_jsonl).stem
    class_tag = resolve_class_tag(labels)
    candidate = f"{base_name}_{class_tag}_tsne.png"
    suffix = 2
    while candidate in used_names:
        candidate = f"{base_name}_{class_tag}_tsne_{suffix}.png"
        suffix += 1
    used_names.add(candidate)
    return os.path.join(output_dir, candidate)


def process_one_file(input_jsonl: str, args: argparse.Namespace, used_names: set[str]) -> None:
    print(f"[step] start processing: {input_jsonl}")
    records = load_jsonl_records(input_jsonl)
    print(f"[step] building feature matrix: {Path(input_jsonl).name}")
    feature_matrix, labels, status_counter, invalid_counter, dropped_count = build_feature_matrix(
        records
    )

    print(
        f"[step] preprocessing features: {Path(input_jsonl).name} | standardize={'on' if args.standardize else 'off'}"
    )
    processed_features = maybe_standardize_features(feature_matrix, args.standardize)
    print(f"[step] running t-SNE: {Path(input_jsonl).name}")
    embedding, effective_perplexity = run_tsne(
        processed_features,
        perplexity=args.perplexity,
        learning_rate=args.learning_rate,
        n_iter=args.n_iter,
        random_state=args.random_state,
    )

    output_path = build_output_path(input_jsonl, args.output_dir, labels, used_names)
    class_counts: Counter[str] = Counter(labels)
    print(f"[step] saving figure: {output_path}")
    scatter_by_class(
        embedding=embedding,
        labels=labels,
        output_path=output_path,
        figsize=(float(args.figsize[0]), float(args.figsize[1])),
        dpi=args.dpi,
        point_size=args.point_size,
        alpha=args.alpha,
        legend_position=args.legend_position,
        font_size=args.font_size,
        font_family=args.font_family,
        legend_x_offset=args.legend_x_offset,
    )

    print(f"[step] summary: {Path(input_jsonl).name}")
    print_summary(
        input_jsonl=input_jsonl,
        output_path=output_path,
        total_records=len(records),
        valid_samples=feature_matrix.shape[0],
        dropped_count=dropped_count,
        class_counts=class_counts,
        status_counter=status_counter,
        invalid_counter=invalid_counter,
        standardize=args.standardize,
        effective_perplexity=effective_perplexity,
        vector_dim=feature_matrix.shape[1],
    )
    print(f"[done] completed: {input_jsonl}\n")


def main() -> None:
    args = build_argparser().parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    used_names: set[str] = set()
    total_files = len(args.input_jsonl)
    print(f"[start] processing {total_files} JSONL file(s)")
    for file_index, input_jsonl in enumerate(args.input_jsonl, start=1):
        print(f"[progress] file {file_index}/{total_files}")
        process_one_file(input_jsonl, args, used_names)
    print("[all done] finished all t-SNE visualizations")


if __name__ == "__main__":
    main()
