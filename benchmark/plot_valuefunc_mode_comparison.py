"""Plot ValueFuncLayer mode comparisons from saved benchmark results.

This script reads the current ``benchmark_valuefunc.py`` .npz outputs directly.
It excludes PROXQP by construction.  The latest experiment only saved WU
(warm start + update) runs, but the plotting code also supports CS/WS if those
files are generated later.
"""

from __future__ import annotations

import argparse
import math
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator


RESULTS_DIR = pathlib.Path("benchmark/results/valuefunc_benchmark")
OUTPUT_DIR = RESULTS_DIR / "figures"
SOLVER_ORDER = ("osqp", "qpalm", "gurobi", "scs", "clarabel")
PANEL_SETTINGS = (
    ("qp", "dense", "well_conditioned"),
    ("qp", "dense", "random"),
    ("qp", "sparse", "well_conditioned"),
    ("qp", "sparse", "random"),
    ("lp", "dense", "well_conditioned"),
    ("lp", "dense", "random"),
    ("lp", "sparse", "well_conditioned"),
    ("lp", "sparse", "random"),
)
MODES = (
    ("CS", False, False),
    ("WS", True, False),
    ("WU", True, True),
)
COLORS = {
    "forward": "#5F84B8",
    "backward": "#D4B24C",
    "WS": "#7A5AA6",
    "WU": "#B85754",
}
BAR_STEP = 0.78
GROUP_GAP = 0.66
GROUP_LABEL_Y = -0.18


def _set_style() -> None:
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


def _scalar(results: np.lib.npyio.NpzFile, key: str) -> float:
    return float(np.ravel(results[key])[0])


def _load_rows(results_dir: pathlib.Path, size: str) -> dict[tuple, dict]:
    rows: dict[tuple, dict] = {}
    for path in sorted(results_dir.glob("*.npz")):
        with np.load(path, allow_pickle=True) as results:
            args = results["args"].item()
            solver = str(args["solver"]).lower()
            if solver not in SOLVER_ORDER:
                continue
            if args.get("size") != size:
                continue
            key = (
                solver,
                args["problem_type"],
                args["matrix_format"],
                args["data_mode"],
                bool(args.get("warm_start", False)),
                bool(args.get("update", False)),
            )
            rows[key] = {
                "path": path,
                "forward_time": _scalar(results, "forward_time"),
                "backward_time": _scalar(results, "backward_time"),
                "mean_cores": _scalar(results, "effective_cores_mean"),
                "memory_gb": _scalar(results, "system_memory_peak_delta_mb") / 1024.0,
            }
    return rows


def _style_axis(ax) -> None:
    ax.grid(axis="y", color="0.90", linewidth=0.65)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("0.35")
    ax.spines["bottom"].set_color("0.35")
    ax.tick_params(axis="y", colors="0.20", width=0.7, length=3)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))


def _draw_missing(ax, positions: list[float], width: float) -> None:
    if not positions:
        return
    ymax = ax.get_ylim()[1]
    height = max(ymax * 0.025, 1e-6)
    ax.bar(
        positions,
        [height] * len(positions),
        width,
        color="0.96",
        edgecolor="0.50",
        linewidth=0.6,
        hatch="///",
    )
    for x in positions:
        ax.text(x, height * 1.5, "miss", ha="center", va="bottom", rotation=90, fontsize=8)


def _finish_xaxis(ax, x_positions, mode_labels, solver_centers, solver_labels) -> None:
    ax.set_xticks(x_positions)
    ax.set_xticklabels(mode_labels, rotation=45, ha="right", rotation_mode="anchor")
    ax.tick_params(axis="x", length=0)
    for center, label in zip(solver_centers, solver_labels):
        ax.text(
            center,
            GROUP_LABEL_Y,
            label.upper(),
            ha="center",
            va="top",
            fontsize=10,
            fontweight="bold",
            transform=ax.get_xaxis_transform(),
        )


def _panel_rows(rows: dict[tuple, dict], setting: tuple[str, str, str], solver: str, warm: bool, update: bool):
    problem_type, matrix_format, data_mode = setting
    return rows.get((solver, problem_type, matrix_format, data_mode, warm, update))


def _plot_time_panel(ax, rows: dict[tuple, dict], setting: tuple[str, str, str]) -> None:
    x_positions: list[float] = []
    mode_labels: list[str] = []
    solver_centers: list[float] = []
    solver_labels: list[str] = []
    forward_values: list[float] = []
    backward_values: list[float] = []
    missing_positions: list[float] = []

    position = 0.0
    for solver in SOLVER_ORDER:
        start = position
        for label, warm, update in MODES:
            row = _panel_rows(rows, setting, solver, warm, update)
            x_positions.append(position)
            mode_labels.append(label)
            if row is None:
                forward_values.append(0.0)
                backward_values.append(0.0)
                missing_positions.append(position)
            else:
                forward_values.append(row["forward_time"])
                backward_values.append(row["backward_time"])
            position += BAR_STEP
        solver_centers.append((start + position - BAR_STEP) / 2.0)
        solver_labels.append(solver)
        position += GROUP_GAP

    ax.bar(
        x_positions,
        forward_values,
        0.66,
        color=COLORS["forward"],
        edgecolor="white",
        linewidth=0.45,
        label="Forward",
    )
    ax.bar(
        x_positions,
        backward_values,
        0.66,
        bottom=forward_values,
        color=COLORS["backward"],
        edgecolor="white",
        linewidth=0.45,
        label="Backward",
    )
    _style_axis(ax)
    _draw_missing(ax, missing_positions, width=0.66)
    _finish_xaxis(ax, x_positions, mode_labels, solver_centers, solver_labels)


def _plot_savings_panel(ax, rows: dict[tuple, dict], setting: tuple[str, str, str]) -> None:
    x_positions: list[float] = []
    mode_labels: list[str] = []
    solver_centers: list[float] = []
    solver_labels: list[str] = []
    values: list[float] = []
    colors: list[str] = []
    missing_positions: list[float] = []

    position = 0.0
    for solver in SOLVER_ORDER:
        start = position
        cold = _panel_rows(rows, setting, solver, False, False)
        cold_time = None if cold is None else cold["forward_time"] + cold["backward_time"]
        for label, warm, update in (("WS", True, False), ("WU", True, True)):
            row = _panel_rows(rows, setting, solver, warm, update)
            x_positions.append(position)
            mode_labels.append(label)
            colors.append(COLORS[label])
            if row is None or cold_time in (None, 0.0):
                values.append(0.0)
                missing_positions.append(position)
            else:
                mode_time = row["forward_time"] + row["backward_time"]
                values.append((1.0 - mode_time / cold_time) * 100.0)
            position += BAR_STEP
        solver_centers.append((start + position - BAR_STEP) / 2.0)
        solver_labels.append(solver)
        position += GROUP_GAP

    ax.bar(x_positions, values, 0.66, color=colors, edgecolor="white", linewidth=0.45)
    ax.axhline(0.0, color="0.35", linewidth=0.75)
    _style_axis(ax)
    _draw_missing(ax, missing_positions, width=0.66)
    _finish_xaxis(ax, x_positions, mode_labels, solver_centers, solver_labels)


def _add_panel_labels(fig, axes, settings) -> None:
    letters = "abcdefghijklmnopqrstuvwxyz"
    for idx, (ax, (problem_type, matrix_format, data_mode)) in enumerate(zip(axes, settings)):
        bbox = ax.get_position()
        x = (bbox.x0 + bbox.x1) / 2.0
        data_short = "well" if data_mode == "well_conditioned" else data_mode
        label = f"({letters[idx]}) {problem_type.upper()}, {matrix_format}, {data_short}"
        fig.text(x, bbox.y0 - 0.04, label, ha="center", va="top", fontsize=13)


def _make_grid() -> tuple[plt.Figure, list]:
    fig, axes_grid = plt.subplots(4, 2, figsize=(9.4, 12.6), constrained_layout=False)
    return fig, list(axes_grid.reshape(-1))


def plot_mode_comparison(rows: dict[tuple, dict], args: argparse.Namespace) -> pathlib.Path:
    _set_style()
    fig, axes = _make_grid()
    for idx, (ax, setting) in enumerate(zip(axes, PANEL_SETTINGS)):
        _plot_time_panel(ax, rows, setting)
        ax.set_ylabel("End-to-end time (s)" if idx % 2 == 0 else "")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 0.995))
    fig.subplots_adjust(left=0.08, right=0.995, bottom=0.08, top=0.925, wspace=0.16, hspace=0.50)
    _add_panel_labels(fig, axes, PANEL_SETTINGS)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_path = args.output_dir / f"valuefunc_mode_comparison_all_{args.size}.{args.format}"
    fig.savefig(output_path, dpi=args.dpi)
    plt.close(fig)
    return output_path


def plot_mode_savings(rows: dict[tuple, dict], args: argparse.Namespace) -> pathlib.Path:
    _set_style()
    fig, axes = _make_grid()
    for idx, (ax, setting) in enumerate(zip(axes, PANEL_SETTINGS)):
        _plot_savings_panel(ax, rows, setting)
        ax.set_ylabel("End-to-end saving vs CS (%)" if idx % 2 == 0 else "")
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=COLORS["WS"], ec="white"),
        plt.Rectangle((0, 0), 1, 1, color=COLORS["WU"], ec="white"),
    ]
    fig.legend(handles, ("WS", "WU"), frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 0.995))
    fig.subplots_adjust(left=0.08, right=0.995, bottom=0.08, top=0.925, wspace=0.16, hspace=0.50)
    _add_panel_labels(fig, axes, PANEL_SETTINGS)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_path = args.output_dir / f"valuefunc_mode_savings_all_{args.size}.{args.format}"
    fig.savefig(output_path, dpi=args.dpi)
    plt.close(fig)
    return output_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot current ValueFuncLayer saved results.")
    parser.add_argument("--results-dir", type=pathlib.Path, default=RESULTS_DIR)
    parser.add_argument("--output-dir", type=pathlib.Path, default=OUTPUT_DIR)
    parser.add_argument("--size", default="large")
    parser.add_argument("--format", choices=("pdf", "png", "svg"), default="pdf")
    parser.add_argument("--dpi", type=int, default=300)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = _load_rows(args.results_dir, args.size)
    paths = [
        plot_mode_comparison(rows, args),
        plot_mode_savings(rows, args),
    ]
    for path in paths:
        print(f"Saved plot to {path}")


if __name__ == "__main__":
    main()
