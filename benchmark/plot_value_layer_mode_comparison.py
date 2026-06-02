"""Plot DiffAPQP ValueFuncLayer forward-time mode comparisons."""

from __future__ import annotations

import argparse
import csv
import math
import pathlib
from collections.abc import Iterable

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


CSV_PATH = pathlib.Path("benchmark/results/value_layer/value_layer_summary.csv")
OUTPUT_DIR = pathlib.Path("benchmark/results/value_layer/figures")
MODES = (("cold", "CS"), ("warm", "WS"), ("upd", "WU"))
SOLVER_ORDER = ("osqp", "qpalm", "proxqp", "gurobi", "scs", "clarabel")
PANEL_SETTINGS = (
    ("qp", "dense", "well"),
    ("qp", "dense", "random"),
    ("qp", "sparse", "well"),
    ("qp", "sparse", "random"),
    ("lp", "dense", "well"),
    ("lp", "dense", "random"),
    ("lp", "sparse", "well"),
    ("lp", "sparse", "random"),
)
COLORS = {
    "canon": "#5F84B8",
    "solve": "#D4B24C",
    "overhead": "#D8E3F4",
    "warm": "#7A5AA6",
    "upd": "#B85754",
}
BAR_STEP = 0.78
GROUP_GAP = 0.66
GROUP_LABEL_Y = -0.18


def _set_publication_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "0.25",
            "axes.linewidth": 0.75,
            "axes.labelsize": 13,
            "axes.titlesize": 13,
            "xtick.labelsize": 9,
            "ytick.labelsize": 11,
            "legend.fontsize": 11,
            "font.size": 12,
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.03,
        }
    )


def _read_rows(csv_path: pathlib.Path) -> list[dict]:
    with csv_path.open(newline="") as f:
        return list(csv.DictReader(f))


def _float(row: dict, key: str) -> float:
    try:
        value = float(row.get(key, "nan"))
    except (TypeError, ValueError):
        return math.nan
    return value if math.isfinite(value) else math.nan


def _rows_for_setting(
    rows: Iterable[dict],
    problem_type: str,
    matrix_format: str,
    data_mode: str,
    size: str,
) -> list[dict]:
    selected = [
        row
        for row in rows
        if row.get("prob") == problem_type
        and row.get("mat") == matrix_format
        and row.get("data") == data_mode
        and row.get("size") == size
        and row.get("status") in {"success", "missing"}
    ]
    order = {solver: idx for idx, solver in enumerate(SOLVER_ORDER)}
    return sorted(selected, key=lambda row: order.get(row["solver"], len(order)))


def _style_axis(ax) -> None:
    ax.grid(axis="y", color="0.90", linewidth=0.65)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("0.35")
    ax.spines["bottom"].set_color("0.35")
    ax.tick_params(axis="y", colors="0.20", width=0.7, length=3)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))


def _draw_placeholders(ax, x_positions: list[float], width: float, label_missing: bool = True) -> None:
    if not x_positions:
        return
    ymax = ax.get_ylim()[1]
    height = max(ymax * 0.025, 1e-6)
    ax.bar(
        x_positions,
        [height] * len(x_positions),
        width,
        color="0.96",
        edgecolor="0.50",
        linewidth=0.6,
        hatch="///",
        label="_nolegend_",
    )
    if label_missing:
        for x in x_positions:
            ax.text(
                x,
                height * 1.5,
                "miss",
                ha="center",
                va="bottom",
                rotation=90,
                fontsize=8,
                color="0.30",
            )


def _finish_grouped_xaxis(
    ax,
    x_positions: list[float],
    mode_labels: list[str],
    solver_centers: list[float],
    solver_labels: list[str],
) -> None:
    ax.set_xticks(x_positions)
    ax.set_xticklabels(mode_labels, rotation=45, ha="right", rotation_mode="anchor")
    ax.tick_params(axis="x", labelsize=9)
    ax.tick_params(axis="x", length=0)
    for center, label in zip(solver_centers, solver_labels):
        ax.text(
            center,
            GROUP_LABEL_Y,
            label,
            ha="center",
            va="top",
            fontsize=10,
            fontweight="bold",
            transform=ax.get_xaxis_transform(),
        )


def _plot_panel(ax, rows: list[dict]) -> None:
    x_positions = []
    mode_labels = []
    solver_centers = []
    solver_labels = []
    canon_values = []
    solve_values = []
    overhead_values = []
    missing_positions = []

    position = 0.0
    for row in rows:
        start = position
        for mode_key, mode_label in MODES:
            forward_time = _float(row, f"{mode_key}_fwd")
            canon_time = _float(row, f"{mode_key}_canon")
            solve_time = _float(row, f"{mode_key}_solve")
            x_positions.append(position)
            mode_labels.append(mode_label)
            if any(math.isnan(value) for value in (forward_time, canon_time, solve_time)):
                canon_values.append(0.0)
                solve_values.append(0.0)
                overhead_values.append(0.0)
                missing_positions.append(position)
            else:
                canon_values.append(canon_time)
                solve_values.append(solve_time)
                overhead_values.append(max(forward_time - canon_time - solve_time, 0.0))
            position += BAR_STEP
        solver_centers.append((start + position - BAR_STEP) / 2.0)
        solver_labels.append(row["solver"].upper())
        position += GROUP_GAP

    bottoms = [0.0] * len(x_positions)
    handles = []
    for values, color, label in (
        (canon_values, COLORS["canon"], "Canonicalization"),
        (solve_values, COLORS["solve"], "Solve"),
        (overhead_values, COLORS["overhead"], "Overhead"),
    ):
        bars = ax.bar(
            x_positions,
            values,
            0.66,
            bottom=bottoms,
            color=color,
            edgecolor="white",
            linewidth=0.45,
            label=label,
        )
        handles.append(bars[0])
        bottoms = [bottom + value for bottom, value in zip(bottoms, values)]

    _style_axis(ax)
    _draw_placeholders(ax, missing_positions, width=0.66)
    _finish_grouped_xaxis(ax, x_positions, mode_labels, solver_centers, solver_labels)
    return handles


def _plot_savings_panel(ax, rows: list[dict]) -> list:
    x_positions = []
    mode_labels = []
    solver_centers = []
    solver_labels = []
    values = []
    colors = []
    missing_positions = []

    position = 0.0
    for row in rows:
        start = position
        cold_forward = _float(row, "cold_fwd")
        for mode_key, mode_label, color in (
            ("warm", "WS", COLORS["warm"]),
            ("upd", "WU", COLORS["upd"]),
        ):
            mode_forward = _float(row, f"{mode_key}_fwd")
            x_positions.append(position)
            mode_labels.append(mode_label)
            colors.append(color)
            if math.isnan(cold_forward) or math.isnan(mode_forward) or cold_forward == 0.0:
                values.append(0.0)
                missing_positions.append(position)
            else:
                values.append((1.0 - mode_forward / cold_forward) * 100.0)
            position += BAR_STEP
        solver_centers.append((start + position - BAR_STEP) / 2.0)
        solver_labels.append(row["solver"].upper())
        position += GROUP_GAP

    bars = ax.bar(
        x_positions,
        values,
        0.66,
        color=colors,
        edgecolor="white",
        linewidth=0.45,
    )
    ax.axhline(0.0, color="0.35", linewidth=0.75)
    _style_axis(ax)
    _draw_placeholders(ax, missing_positions, width=0.66)
    _finish_grouped_xaxis(ax, x_positions, mode_labels, solver_centers, solver_labels)
    return [bars[0], bars[1]] if len(bars) >= 2 else []


def _add_panel_labels(fig, axes, settings) -> None:
    letters = "abcdefghijklmnopqrstuvwxyz"
    for idx, (ax, (problem_type, matrix_format, data_mode)) in enumerate(zip(axes, settings)):
        bbox = ax.get_position()
        x = (bbox.x0 + bbox.x1) / 2.0
        label = f"({letters[idx]}) {problem_type.upper()}, {matrix_format}, {data_mode}"
        fig.text(x, bbox.y0 - 0.04, label, ha="center", va="top", fontsize=13)


def plot_all_modes(rows: list[dict], args: argparse.Namespace) -> pathlib.Path:
    _set_publication_style()
    fig, axes_grid = plt.subplots(
        4,
        2,
        figsize=(9.4, 12.6),
        constrained_layout=False,
        sharey=False,
    )
    axes = list(axes_grid.reshape(-1))
    legend_handles = None
    for idx, (ax, setting) in enumerate(zip(axes, PANEL_SETTINGS)):
        panel_rows = _rows_for_setting(rows, *setting, size=args.size)
        handles = _plot_panel(ax, panel_rows)
        legend_handles = legend_handles or handles
        if idx % 2 == 0:
            ax.set_ylabel("Time (s)")
        else:
            ax.set_ylabel("")

    fig.legend(
        legend_handles,
        ("Canonicalization", "Solve", "Overhead"),
        frameon=False,
        ncol=3,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.995),
        columnspacing=1.3,
        handlelength=1.2,
    )
    fig.subplots_adjust(left=0.08, right=0.995, bottom=0.08, top=0.925, wspace=0.16, hspace=0.50)
    _add_panel_labels(fig, axes, PANEL_SETTINGS)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_path = args.output_dir / f"value_mode_comparison_all_{args.size}.{args.format}"
    fig.savefig(output_path, dpi=args.dpi)
    plt.close(fig)
    return output_path


def plot_all_savings(rows: list[dict], args: argparse.Namespace) -> pathlib.Path:
    _set_publication_style()
    fig, axes_grid = plt.subplots(
        4,
        2,
        figsize=(9.4, 12.6),
        constrained_layout=False,
        sharey=False,
    )
    axes = list(axes_grid.reshape(-1))
    legend_handles = None
    for idx, (ax, setting) in enumerate(zip(axes, PANEL_SETTINGS)):
        panel_rows = _rows_for_setting(rows, *setting, size=args.size)
        handles = _plot_savings_panel(ax, panel_rows)
        legend_handles = legend_handles or handles
        if idx % 2 == 0:
            ax.set_ylabel("Forward saving vs CS (%)")
        else:
            ax.set_ylabel("")

    fig.legend(
        legend_handles,
        ("WS", "WU"),
        frameon=False,
        ncol=2,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.995),
        columnspacing=1.3,
        handlelength=1.2,
    )
    fig.subplots_adjust(left=0.08, right=0.995, bottom=0.08, top=0.925, wspace=0.16, hspace=0.50)
    _add_panel_labels(fig, axes, PANEL_SETTINGS)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_path = args.output_dir / f"value_mode_savings_all_{args.size}.{args.format}"
    fig.savefig(output_path, dpi=args.dpi)
    plt.close(fig)
    return output_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot DiffAPQP ValueFuncLayer forward mode comparisons for all cases."
    )
    parser.add_argument("--csv-path", type=pathlib.Path, default=CSV_PATH)
    parser.add_argument("--output-dir", type=pathlib.Path, default=OUTPUT_DIR)
    parser.add_argument("--size", default="medium")
    parser.add_argument("--format", choices=("pdf", "png", "svg"), default="pdf")
    parser.add_argument("--dpi", type=int, default=300)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = _read_rows(args.csv_path)
    mode_path = plot_all_modes(rows, args)
    savings_path = plot_all_savings(rows, args)
    print(f"Saved mode comparison plot to {mode_path}")
    print(f"Saved mode savings plot to {savings_path}")


if __name__ == "__main__":
    main()
