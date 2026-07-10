from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler

FEATURE_NAMES = [
    "C",
    "A",
    "S",
    "G",
    "M20",
    "ellipticity",
    "sersic_n",
    "half_light_radius",
    "B/T",
    "shape_asymmetry",
    "MID_M",
    "MID_I",
    "MID_D",
    "color_gradient",
]

AUXILIARY_NAMES = [
    "mask_area",
    "centroid_y",
    "centroid_x",
    "r20",
    "r80",
    "major_sigma",
    "minor_sigma",
]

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

RAW_CLASS_ID_MAPPING = {
    "barred spiral": 0,
    "cigar shaped smooth": 1,
    "disturbed": 2,
    "edge on no bulge": 3,
    "edge on with bulge": 4,
    "in-between round smooth": 5,
    "merging": 6,
    "round smooth": 7,
    "unbarred loose spiral": 8,
    "unbarred tight spiral": 9,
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

IGNORED_PATH_PARTS = {
    "train",
    "training",
    "val",
    "valid",
    "validation",
    "test",
    "testing",
    "image",
    "images",
    "img",
    "imgs",
    "sample",
    "samples",
}


@dataclass(frozen=True)
class SampleCandidate:
    record: dict[str, Any]
    image_path: str
    label_name: str | None


@dataclass(frozen=True)
class ImageSelectionSummary:
    image_dir: str
    match_mode: str
    scanned_images: int
    matched_records: int
    missing_records: int
    ambiguous_matches: int
    class_scan_counts: dict[str, int]


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Visualize 14D galaxy morphology features with t-SNE."
    )
    parser.add_argument(
        "--input_json",
        type=str,
        default="/home/flynn/work/datasets/astro/datasets/gzd5_cls_ten_review/structural.json",
        help="Path to morphology feature JSON file.",
    )
    parser.add_argument(
        "--output_path",
        type=str,
        default="./tsne_feature_plots/tsne_structural_params_10.png",
        help="Output figure path. Default: current directory/tsne_morphology.png",
    )
    parser.add_argument(
        "--image-dir",
        type=str,
        default="/home/flynn/work/datasets/astro/datasets/gzd5_cls_ten/val",
        help=(
            "Optional image root directory. When set, only files found directly under "
            "its first-level subdirectories are used, and those subdirectory names are "
            "treated as class labels."
        ),
    )
    parser.add_argument(
        "--match-mode",
        type=str,
        choices=("auto", "full_path", "filename"),
        default="auto",
        help=(
            "How image files are matched to JSON records when --image-dir is provided. "
            "'auto' prefers full path and falls back to filename."
        ),
    )
    parser.add_argument(
        "--include-auxiliary",
        action="store_true",
        default=True,
        help="Append auxiliary statistics to the 14D morphology vector before t-SNE.",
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


def load_records(input_json: str) -> list[dict[str, Any]]:
    json_path = Path(input_json)
    if not json_path.exists():
        raise FileNotFoundError(f"Input JSON does not exist: {input_json}")

    with json_path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, list):
        raise ValueError("Input JSON must contain a list of records.")
    return data


def is_finite_number(value: Any) -> bool:
    if isinstance(value, bool) or value is None:
        return False
    if isinstance(value, (int, float, np.integer, np.floating)):
        return bool(np.isfinite(value))
    return False


def to_float(value: Any) -> float:
    if not is_finite_number(value):
        raise ValueError("Value is not a finite number.")
    return float(value)


def normalize_match_text(value: str) -> str:
    return str(value).strip().replace("\\", "/").casefold()


def normalize_label_text(value: str) -> str:
    normalized = str(value).strip().casefold().replace("_", " ").replace("-", " ")
    return " ".join(normalized.split())


CLASS_ID_MAPPING = {
    normalize_label_text(label_name): class_id
    for label_name, class_id in RAW_CLASS_ID_MAPPING.items()
}


def get_class_id(label_name: str) -> int | None:
    return CLASS_ID_MAPPING.get(normalize_label_text(label_name))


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
            "svg.fonttype": "none",
        }
    )


def resolve_svg_output_path(output_path: str) -> Path:
    target = Path(output_path)
    if target.suffix.lower() == ".svg":
        return target
    return target.with_suffix(".svg")


def resolve_legend_anchor(legend_position: str, legend_x_offset: float) -> tuple[float, float]:
    anchor_x, anchor_y = LEGEND_ANCHORS[legend_position]
    return anchor_x + float(legend_x_offset), anchor_y


def extract_basename_key(path_value: str) -> str:
    normalized = normalize_match_text(path_value)
    if not normalized:
        return ""
    return normalized.rsplit("/", maxsplit=1)[-1]


def split_path_parts(image_path: str) -> list[str]:
    normalized = str(image_path).strip().replace("\\", "/")
    if not normalized:
        return []
    return [
        part.strip()
        for part in normalized.split("/")
        if part.strip() and part.strip() not in {".", ".."}
    ]


def infer_label_from_path(image_path: str) -> str | None:
    parts = split_path_parts(image_path)
    if len(parts) < 2:
        return None

    for part in reversed(parts[:-1]):
        normalized = part.strip()
        if not normalized:
            continue
        if normalized.endswith(":"):
            continue
        if normalized.lower() in IGNORED_PATH_PARTS:
            continue
        return normalized
    return None


def build_default_sample_candidates(records: list[dict[str, Any]]) -> list[SampleCandidate]:
    candidates: list[SampleCandidate] = []
    for record in records:
        image_path = str(record.get("path", "")).strip()
        candidates.append(
            SampleCandidate(
                record=record,
                image_path=image_path,
                label_name=infer_label_from_path(image_path),
            )
        )
    return candidates


def scan_image_directory(image_dir: str) -> tuple[list[tuple[str, str]], dict[str, int]]:
    image_root = Path(image_dir)
    if not image_root.exists():
        raise FileNotFoundError(f"Image directory does not exist: {image_dir}")
    if not image_root.is_dir():
        raise NotADirectoryError(f"Image directory is not a folder: {image_dir}")

    class_dirs = sorted(path for path in image_root.iterdir() if path.is_dir())
    if not class_dirs:
        raise ValueError(
            "Image directory must contain at least one first-level class subdirectory."
        )

    selected_images: list[tuple[str, str]] = []
    class_scan_counts: Counter[str] = Counter()
    for class_dir in class_dirs:
        for file_path in sorted(path for path in class_dir.iterdir() if path.is_file()):
            selected_images.append((str(file_path.resolve()), class_dir.name))
            class_scan_counts[class_dir.name] += 1

    if not selected_images:
        raise ValueError(
            "No files were found directly inside the first-level class subdirectories."
        )

    return selected_images, dict(class_scan_counts)


def build_record_indexes(
    records: list[dict[str, Any]],
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, list[dict[str, Any]]]]:
    full_path_index: dict[str, list[dict[str, Any]]] = {}
    filename_index: dict[str, list[dict[str, Any]]] = {}

    for record in records:
        record_path = str(record.get("path", "")).strip()
        if not record_path:
            continue

        full_key = normalize_match_text(record_path)
        if full_key:
            full_path_index.setdefault(full_key, []).append(record)

        filename_key = extract_basename_key(record_path)
        if filename_key:
            filename_index.setdefault(filename_key, []).append(record)

    return full_path_index, filename_index


def select_samples_from_directory(
    records: list[dict[str, Any]],
    image_dir: str,
    match_mode: str,
) -> tuple[list[SampleCandidate], ImageSelectionSummary]:
    selected_images, class_scan_counts = scan_image_directory(image_dir)
    full_path_index, filename_index = build_record_indexes(records)
    selected_filename_counts = Counter(
        extract_basename_key(image_path) for image_path, _ in selected_images
    )

    candidates: list[SampleCandidate] = []
    missing_records = 0
    ambiguous_matches = 0

    for image_path, label_name in selected_images:
        matched_record: dict[str, Any] | None = None
        full_key = normalize_match_text(image_path)
        filename_key = extract_basename_key(image_path)

        if match_mode in {"auto", "full_path"}:
            full_matches = full_path_index.get(full_key, [])
            if len(full_matches) == 1:
                matched_record = full_matches[0]
            elif len(full_matches) > 1:
                ambiguous_matches += 1
                continue

        if matched_record is None and match_mode in {"auto", "filename"}:
            if selected_filename_counts.get(filename_key, 0) > 1:
                ambiguous_matches += 1
                continue

            filename_matches = filename_index.get(filename_key, [])
            if len(filename_matches) == 1:
                matched_record = filename_matches[0]
            elif len(filename_matches) > 1:
                ambiguous_matches += 1
                continue

        if matched_record is None:
            missing_records += 1
            continue

        candidates.append(
            SampleCandidate(
                record=matched_record,
                image_path=image_path,
                label_name=label_name,
            )
        )

    summary = ImageSelectionSummary(
        image_dir=image_dir,
        match_mode=match_mode,
        scanned_images=len(selected_images),
        matched_records=len(candidates),
        missing_records=missing_records,
        ambiguous_matches=ambiguous_matches,
        class_scan_counts=class_scan_counts,
    )
    return candidates, summary


def build_feature_matrix(
    candidates: list[SampleCandidate],
    include_auxiliary: bool,
) -> tuple[np.ndarray, list[str], dict[str, int], dict[str, int], int]:
    kept_vectors: list[list[float]] = []
    kept_labels: list[str] = []
    status_counter: Counter[str] = Counter()
    invalid_counter: Counter[str] = Counter()
    dropped_count = 0

    for candidate in candidates:
        record = candidate.record
        status = str(record.get("status", "unknown"))
        status_counter[status] += 1
        if status != "ok":
            invalid_counter["status_not_ok"] += 1
            dropped_count += 1
            continue

        label_name = candidate.label_name
        if not label_name:
            invalid_counter["missing_label"] += 1
            dropped_count += 1
            continue

        features = record.get("features")
        if not isinstance(features, dict):
            invalid_counter["missing_features"] += 1
            dropped_count += 1
            continue

        vector: list[float] = []
        valid = True
        for feature_name in FEATURE_NAMES:
            value = features.get(feature_name)
            if not is_finite_number(value):
                invalid_counter["incomplete_feature_vector"] += 1
                dropped_count += 1
                valid = False
                break
            vector.append(to_float(value))

        if not valid:
            continue

        if include_auxiliary:
            auxiliary = record.get("auxiliary")
            if not isinstance(auxiliary, dict):
                invalid_counter["missing_auxiliary"] += 1
                dropped_count += 1
                continue

            for feature_name in AUXILIARY_NAMES:
                value = auxiliary.get(feature_name)
                if not is_finite_number(value):
                    invalid_counter["incomplete_auxiliary_vector"] += 1
                    dropped_count += 1
                    valid = False
                    break
                vector.append(to_float(value))

        if not valid:
            continue

        kept_vectors.append(vector)
        kept_labels.append(label_name)

    if not kept_vectors:
        raise ValueError("No valid samples remain after filtering incomplete vectors.")

    matrix = np.asarray(kept_vectors, dtype=np.float64)
    return matrix, kept_labels, dict(status_counter), dict(invalid_counter), dropped_count


def resolve_standardize_flag(standardize: bool, include_auxiliary: bool) -> tuple[bool, str | None]:
    if include_auxiliary and not standardize:
        return True, "Auxiliary statistics were included, so z-score standardization was forced on."
    return standardize, None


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
    standardize: bool,
    effective_perplexity: float,
    vector_dim: int,
    legend_position: str,
    font_size: float,
    font_family: str,
    legend_x_offset: float,
) -> None:
    configure_matplotlib(font_size=font_size, font_family=font_family)
    unique_labels = sorted(
        set(labels),
        key=lambda label_name: (
            get_class_id(label_name) is None,
            get_class_id(label_name) if get_class_id(label_name) is not None else label_name,
        ),
    )
    figure, axis = plt.subplots(figsize=figsize)

    for idx, label_name in enumerate(unique_labels):
        mask = np.asarray([item == label_name for item in labels], dtype=bool)
        class_id = get_class_id(label_name)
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
    svg_target = resolve_svg_output_path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    svg_target.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(target, dpi=dpi, bbox_inches="tight")
    if svg_target != target:
        figure.savefig(svg_target, format="svg", bbox_inches="tight")
    plt.close(figure)


def print_summary(
    *,
    input_json: str,
    output_path: str,
    svg_output_path: str,
    total_records: int,
    valid_samples: int,
    dropped_count: int,
    class_counts: Counter[str],
    status_counter: dict[str, int],
    invalid_counter: dict[str, int],
    standardize: bool,
    effective_perplexity: float,
    include_auxiliary: bool,
    vector_dim: int,
    standardize_note: str | None,
    selection_summary: ImageSelectionSummary | None,
) -> None:
    detected_classes = sorted(class_counts)

    print("========== t-SNE morphology summary ==========")
    print(f"Input JSON              : {os.path.abspath(input_json)}")
    print(f"Output figure           : {os.path.abspath(output_path)}")
    print(f"Output SVG              : {os.path.abspath(svg_output_path)}")
    if selection_summary is not None:
        print(f"Image directory         : {os.path.abspath(selection_summary.image_dir)}")
    print(f"Total records           : {total_records}")
    print(f"Valid samples           : {valid_samples}")
    print(f"Dropped samples         : {dropped_count}")
    print(f"Not included images     : {dropped_count}")
    print(f"Detected classes        : {len(detected_classes)}")
    print(f"Class names             : {', '.join(detected_classes)}")
    print(f"Vector dimension        : {vector_dim}")
    print(f"Auxiliary appended      : {'yes' if include_auxiliary else 'no'}")
    print(f"Feature mode            : {'standardized' if standardize else 'raw'}")
    print(f"Effective perplexity    : {effective_perplexity:g}")
    if standardize_note:
        print(f"Standardization note    : {standardize_note}")

    if selection_summary is not None:
        print("---------- Image directory selection ----------")
        print(f"Directory match mode    : {selection_summary.match_mode}")
        print(f"Scanned images          : {selection_summary.scanned_images}")
        print(f"Matched JSON records    : {selection_summary.matched_records}")
        print(f"Images without JSON     : {selection_summary.missing_records}")
        print(f"Ambiguous image matches : {selection_summary.ambiguous_matches}")
        print("---------- Directory class counts ----------")
        for class_name in sorted(selection_summary.class_scan_counts):
            print(f"{class_name:24s}: {selection_summary.class_scan_counts[class_name]}")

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
    print("==========================================")


def main() -> None:
    args = build_argparser().parse_args()
    if not os.path.isfile(args.input_json) and os.path.basename(args.input_json).lower() == "structural.json":
        legacy_input_json = os.path.join(os.path.dirname(args.input_json), "geo.json")
        if os.path.isfile(legacy_input_json):
            args.input_json = legacy_input_json
    records = load_records(args.input_json)

    standardize, standardize_note = resolve_standardize_flag(
        args.standardize, args.include_auxiliary
    )

    selection_summary: ImageSelectionSummary | None = None
    if args.image_dir:
        sample_candidates, selection_summary = select_samples_from_directory(
            records,
            image_dir=args.image_dir,
            match_mode=args.match_mode,
        )
    else:
        sample_candidates = build_default_sample_candidates(records)

    feature_matrix, labels, status_counter, invalid_counter, dropped_count = build_feature_matrix(
        sample_candidates,
        include_auxiliary=args.include_auxiliary,
    )
    processed_features = maybe_standardize_features(feature_matrix, standardize)
    embedding, effective_perplexity = run_tsne(
        processed_features,
        perplexity=args.perplexity,
        learning_rate=args.learning_rate,
        n_iter=args.n_iter,
        random_state=args.random_state,
    )

    class_counts: Counter[str] = Counter(labels)
    output_path = args.output_path
    scatter_by_class(
        embedding=embedding,
        labels=labels,
        output_path=output_path,
        figsize=(float(args.figsize[0]), float(args.figsize[1])),
        dpi=args.dpi,
        point_size=args.point_size,
        alpha=args.alpha,
        standardize=standardize,
        effective_perplexity=effective_perplexity,
        vector_dim=feature_matrix.shape[1],
        legend_position=args.legend_position,
        font_size=args.font_size,
        font_family=args.font_family,
        legend_x_offset=args.legend_x_offset,
    )

    print_summary(
        input_json=args.input_json,
        output_path=output_path,
        svg_output_path=str(resolve_svg_output_path(output_path)),
        total_records=len(records),
        valid_samples=feature_matrix.shape[0],
        dropped_count=dropped_count,
        class_counts=class_counts,
        status_counter=status_counter,
        invalid_counter=invalid_counter,
        standardize=standardize,
        effective_perplexity=effective_perplexity,
        include_auxiliary=args.include_auxiliary,
        vector_dim=feature_matrix.shape[1],
        standardize_note=standardize_note,
        selection_summary=selection_summary,
    )


if __name__ == "__main__":
    main()
