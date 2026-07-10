from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


SEVEN_CLASS_NAMES = [
    "barred_spiral",
    "cigar_shaped_smooth",
    "completely_round_smooth",
    "in_between_smooth",
    "irregular",
    "lenticular",
    "unbarred_spiral",
]

SEVEN_CLASS_MATRIX = np.asarray(
    [
        [73, 0, 0, 1, 2, 1, 6],
        [0, 31, 0, 6, 0, 20, 0],
        [0, 0, 771, 20, 1, 0, 1],
        [0, 1, 16, 736, 5, 0, 4],
        [3, 0, 5, 0, 135, 2, 5],
        [0, 5, 0, 1, 2, 364, 0],
        [1, 0, 0, 2, 11, 0, 323],
    ],
    dtype=np.int64,
)

SEVEN_CLASS_TARGET_MAPPING = {
    0: "completely_round_smooth",
    1: "in_between_smooth",
    2: "cigar_shaped_smooth",
    3: "lenticular",
    4: "barred_spiral",
    5: "unbarred_spiral",
    6: "irregular",
}

TEN_CLASS_NAMES = [
    "barred_spiral",
    "cigar_shaped_smooth",
    "disturbed",
    "edge_on_no_bulge",
    "edge_on_with_bulge",
    "in_between_round_smooth",
    "merging",
    "round_smooth",
    "unbarred_loose_spiral",
    "unbarred_tight_spiral",
]

TEN_CLASS_MATRIX = np.asarray(
    [
        [190, 0, 1, 0, 0, 0, 0, 1, 10, 2],
        [0, 26, 4, 0, 2, 1, 0, 0, 0, 0],
        [7, 2, 65, 0, 3, 5, 0, 3, 21, 2],
        [1, 0, 0, 138, 0, 0, 0, 0, 3, 0],
        [4, 0, 2, 2, 176, 0, 1, 0, 1, 1],
        [0, 1, 3, 0, 0, 196, 0, 0, 0, 3],
        [2, 0, 2, 1, 1, 1, 173, 2, 2, 1],
        [0, 0, 1, 0, 0, 0, 2, 257, 2, 3],
        [5, 1, 9, 4, 0, 1, 1, 0, 226, 16],
        [1, 1, 0, 0, 1, 1, 0, 5, 15, 159],
    ],
    dtype=np.int64,
)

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


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Visualize the seven-class and ten-class confusion matrices in one figure."
    )
    parser.add_argument(
        "--font-size",
        type=float,
        default=20.0,
        help="Font size used for axes, ticks, color bar label, and subplot captions.",
    )
    parser.add_argument(
        "--number-font-size",
        type=float,
        default=16.0,
        help="Font size used for sample numbers inside the confusion matrices.",
    )
    parser.add_argument(
        "--caption-font-size",
        type=float,
        default=24.0,
        help="Font size used for the subplot captions below each confusion matrix.",
    )
    parser.add_argument(
        "--caption-y-offset",
        type=float,
        default=-0.13,
        help=(
            "Vertical offset for the subplot captions in axis coordinates; "
            "larger values move the caption closer to Predicted label."
        ),
    )
    parser.add_argument(
        "--font-family",
        type=str,
        default="Times New Roman",
        help="Font family used for text shown in the figure.",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=1200,
        help="Saved figure DPI. Default: 1200",
    )
    parser.add_argument(
        "--figsize",
        type=float,
        nargs=2,
        default=(18.0, 8.4),
        metavar=("WIDTH", "HEIGHT"),
        help="Figure size in inches. Default: 18.0 8.4",
    )
    parser.add_argument(
        "--cmap",
        type=str,
        default="Blues",
        help="Matplotlib colormap name. Default: Blues",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(Path(__file__).resolve().parent / "confusion_matrix_plots"),
        help="Directory used to save the figure.",
    )
    parser.add_argument(
        "--output-name",
        type=str,
        default="confusion_matrix_counts_combined_7cls_10cls.png",
        help="Output image filename.",
    )
    parser.add_argument(
        "--svg-output-name",
        type=str,
        default=None,
        help=(
            "Output SVG filename. Defaults to --output-name with the suffix "
            "changed to .svg."
        ),
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display the figure window after saving.",
    )
    return parser


def reorder_confusion_matrix(
    raw_matrix: np.ndarray,
    raw_class_names: list[str],
    target_mapping: dict[int, str],
) -> tuple[np.ndarray, list[str]]:
    name_to_index = {name: index for index, name in enumerate(raw_class_names)}
    target_ids = sorted(target_mapping)
    reorder_indices = [name_to_index[target_mapping[target_id]] for target_id in target_ids]
    reordered = raw_matrix[np.ix_(reorder_indices, reorder_indices)]
    tick_labels = [str(target_id) for target_id in target_ids]
    return reordered, tick_labels


def draw_confusion_matrix(
    figure: plt.Figure,
    axis: plt.Axes,
    matrix: np.ndarray,
    tick_labels: list[str],
    cmap: str,
    font_size: float,
    number_font_size: float,
    caption_font_size: float,
    caption_y_offset: float,
    caption: str,
) -> None:
    image = axis.imshow(matrix, interpolation="nearest", cmap=cmap)
    colorbar = figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    colorbar.ax.tick_params(labelsize=max(float(font_size) - 1.0, 1.0))
    colorbar.set_label("Sample count", fontsize=float(font_size))

    axis.set_xlabel("Predicted label")
    axis.set_ylabel("True label")
    axis.set_xticks(np.arange(len(tick_labels)))
    axis.set_yticks(np.arange(len(tick_labels)))
    axis.set_xticklabels(tick_labels)
    axis.set_yticklabels(tick_labels)

    threshold = float(matrix.max()) / 2.0 if matrix.size else 0.0
    for row_index in range(matrix.shape[0]):
        for column_index in range(matrix.shape[1]):
            value = int(matrix[row_index, column_index])
            axis.text(
                column_index,
                row_index,
                f"{value}",
                ha="center",
                va="center",
                color="white" if value > threshold else "black",
                fontsize=float(number_font_size),
            )

    axis.text(
        0.5,
        float(caption_y_offset),
        caption,
        transform=axis.transAxes,
        ha="center",
        va="top",
        fontsize=float(caption_font_size),
    )


def main() -> None:
    args = build_argparser().parse_args()
    configure_matplotlib(font_size=args.font_size, font_family=args.font_family)

    seven_matrix, seven_tick_labels = reorder_confusion_matrix(
        SEVEN_CLASS_MATRIX,
        SEVEN_CLASS_NAMES,
        SEVEN_CLASS_TARGET_MAPPING,
    )
    ten_matrix, ten_tick_labels = reorder_confusion_matrix(
        TEN_CLASS_MATRIX,
        TEN_CLASS_NAMES,
        TEN_CLASS_TARGET_MAPPING,
    )

    figure, axes = plt.subplots(1, 2, figsize=tuple(args.figsize))
    draw_confusion_matrix(
        figure=figure,
        axis=axes[0],
        matrix=seven_matrix,
        tick_labels=seven_tick_labels,
        cmap=args.cmap,
        font_size=args.font_size,
        number_font_size=args.number_font_size,
        caption_font_size=args.caption_font_size,
        caption_y_offset=args.caption_y_offset,
        caption="(a) Confusion matrix for seven-class task",
    )
    draw_confusion_matrix(
        figure=figure,
        axis=axes[1],
        matrix=ten_matrix,
        tick_labels=ten_tick_labels,
        cmap=args.cmap,
        font_size=args.font_size,
        number_font_size=args.number_font_size,
        caption_font_size=args.caption_font_size,
        caption_y_offset=args.caption_y_offset,
        caption="(b) Confusion matrix for ten-class task",
    )

    figure.tight_layout(rect=(0.0, 0.08, 1.0, 1.0), w_pad=2.4)

    output_path = Path(args.output_dir).expanduser().resolve() / args.output_name
    svg_output_name = args.svg_output_name or f"{output_path.stem}.svg"
    svg_output_path = output_path.with_name(svg_output_name)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=args.dpi, bbox_inches="tight")
    figure.savefig(svg_output_path, format="svg", bbox_inches="tight")

    if args.show:
        plt.show()
    plt.close(figure)

    print("Saved combined confusion matrix figure:")
    print(output_path)
    print(svg_output_path)


if __name__ == "__main__":
    main()
