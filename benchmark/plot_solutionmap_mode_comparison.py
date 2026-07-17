"""Plot solution-map warm-start/update mode comparisons from saved results.

This plot uses solution-map benchmark outputs rather than value-function
outputs, because the latest solution-map run contains all four combinations of
warm_start and update for reduced-KKT runs:

CS: no warm start, no update
WS: warm start only
UP: update only
WU: warm start + update

The script reads exact saved paths from ``nohup_solutionmap.log`` by default so
old PROXQP files in the result directory are ignored.
"""

from __future__ import annotations

import argparse
import math
import pathlib
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator


RESULTS_DIR = pathlib.Path("benchmark/results/solutionmap_benchmark")
RESULTS_LOG = RESULTS_DIR / "nohup_solutionmap.log"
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
    ("UP", False, True),
    ("WU", True, True),
)
COLORS = {
    "CS": "#D8E3F4",
    "WS": "#7A5AA6",
    "UP": "#D4B24C",
    "WU": "#B85754",
}
BAR_STEP = 0.72
GROUP_GAP = 0.58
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


def _saved_paths(log_path: pathlib.Path) -> list[pathlib.Path]:
    if not log_path.exists():
        return []
    text = log_path.read_text(errors="replace")
    matches = re.findall(r"Saved results to (benchmark/results/solutionmap_benchmark/[^\s]+\.npz)", text)
    return [pathlib.Path(path) for path in sorted(set(matches))]


def _load_rows(results_dir: pathlib.Path, log_path: pathlib.Path, size: str) -> dict[tuple, dict]:
    paths = _saved_paths(log_path)
    if not paths:
        paths = sorted(results_dir.glob("*.npz"))

    rows: dict[tuple, dict] = {}
    for path in paths:
        if not path.exists():
            continue
        with np.load(path, allow_pickle=True) as results:
            args = results["args"].item()
            solver = str(args["solver"]).lower()
            if solver not in SOLVER_ORDER:
                continue
            if args.get("size") != size:
                continue
            if not bool(args.get("reduced_kkt", False)):
                continue
            key = (
                solver,
                args["problem_type"],
                args["matrix_format"],
                args["data_mode"],
                bool(args.get("warm_start", False)),
                bool(args.get("update", False)),
                float(args.get("regularization_eps", 0.0)),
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


def _eps_for_setting(setting: tuple[str, str, str], lp_regularization_eps: float) -> float:
    return lp_regularization_eps if setting[0] == "lp" else 0.0


def _row(
    rows: dict[tuple, dict],
    setting: tuple[str, str, str],
    solver: str,
    warm_start: bool,
    update: bool,
    lp_regularization_eps: float,
) -> dict | None:
    problem_type, matrix_format, data_mode = setting
    return rows.get(
        (
            solver,
            problem_type,
            matrix_format,
            data_mode,
            warm_start,
            update,
            _eps_for_setting(setting, lp_regularization_eps),
        )
    )


def _plot_time_panel(
    ax,
    rows: dict[tuple, dict],
    setting: tuple[str, str, str],
    lp_regularization_eps: float,
) -> None:
    x_positions: list[float] = []
    mode_labels: list[str] = []
    solver_centers: list[float] = []
    solver_labels: list[str] = []
    forward_values: list[float] = []
    colors: list[str] = []
    missing_positions: list[float] = []

    position = 0.0
    for solver in SOLVER_ORDER:
        start = position
        for label, warm_start, update in MODES:
            result = _row(rows, setting, solver, warm_start, update, lp_regularization_eps)
            x_positions.append(position)
            mode_labels.append(label)
            colors.append(COLORS[label])
            if result is None:
                forward_values.append(0.0)
                missing_positions.append(position)
            else:
                forward_values.append(result["forward_time"])
            position += BAR_STEP
        solver_centers.append((start + position - BAR_STEP) / 2.0)
        solver_labels.append(solver)
        position += GROUP_GAP

    ax.bar(
        x_positions,
        forward_values,
        0.58,
        color=colors,
        edgecolor="white",
        linewidth=0.45,
    )
    _style_axis(ax)
    _draw_missing(ax, missing_positions, width=0.58)
    _finish_xaxis(ax, x_positions, mode_labels, solver_centers, solver_labels)


def _plot_savings_panel(
    ax,
    rows: dict[tuple, dict],
    setting: tuple[str, str, str],
    lp_regularization_eps: float,
) -> None:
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
        cold = _row(rows, setting, solver, False, False, lp_regularization_eps)
        cold_time = None if cold is None else cold["forward_time"]
        for label, warm_start, update in MODES[1:]:
            result = _row(rows, setting, solver, warm_start, update, lp_regularization_eps)
            x_positions.append(position)
            mode_labels.append(label)
            colors.append(COLORS[label])
            if result is None or cold_time in (None, 0.0):
                values.append(0.0)
                missing_positions.append(position)
            else:
                mode_time = result["forward_time"]
                values.append((1.0 - mode_time / cold_time) * 100.0)
            position += BAR_STEP
        solver_centers.append((start + position - BAR_STEP) / 2.0)
        solver_labels.append(solver)
        position += GROUP_GAP

    ax.bar(x_positions, values, 0.58, color=colors, edgecolor="white", linewidth=0.45)
    ax.axhline(0.0, color="0.35", linewidth=0.75)
    _style_axis(ax)
    _draw_missing(ax, missing_positions, width=0.58)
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


def _eps_suffix(lp_regularization_eps: float) -> str:
    if abs(lp_regularization_eps) < 1e-15:
        return "lp_reg0"
    return f"lp_reg{lp_regularization_eps:g}".replace(".", "p")


def plot_mode_comparison(
    rows: dict[tuple, dict],
    args: argparse.Namespace,
    lp_regularization_eps: float,
) -> pathlib.Path:
    _set_style()
    fig, axes = _make_grid()
    for idx, (ax, setting) in enumerate(zip(axes, PANEL_SETTINGS)):
        _plot_time_panel(ax, rows, setting, lp_regularization_eps)
        ax.set_ylabel("Forward time (s)" if idx % 2 == 0 else "")
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=COLORS["CS"], ec="white"),
        plt.Rectangle((0, 0), 1, 1, color=COLORS["WS"], ec="white"),
        plt.Rectangle((0, 0), 1, 1, color=COLORS["UP"], ec="white"),
        plt.Rectangle((0, 0), 1, 1, color=COLORS["WU"], ec="white"),
    ]
    labels = (
        "CS: cold start",
        "WS: warm start only",
        "UP: update only",
        "WU: warm start + update",
    )
    fig.legend(handles, labels, frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 0.995))
    fig.subplots_adjust(left=0.08, right=0.995, bottom=0.08, top=0.925, wspace=0.16, hspace=0.50)
    _add_panel_labels(fig, axes, PANEL_SETTINGS)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_path = (
        args.output_dir
        / f"solutionmap_mode_comparison_rkkt_{_eps_suffix(lp_regularization_eps)}_{args.size}.{args.format}"
    )
    fig.savefig(output_path, dpi=args.dpi)
    plt.close(fig)
    return output_path


def plot_mode_savings(
    rows: dict[tuple, dict],
    args: argparse.Namespace,
    lp_regularization_eps: float,
) -> pathlib.Path:
    _set_style()
    fig, axes = _make_grid()
    for idx, (ax, setting) in enumerate(zip(axes, PANEL_SETTINGS)):
        _plot_savings_panel(ax, rows, setting, lp_regularization_eps)
        ax.set_ylabel("Forward saving vs CS (%)" if idx % 2 == 0 else "")
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=COLORS["WS"], ec="white"),
        plt.Rectangle((0, 0), 1, 1, color=COLORS["UP"], ec="white"),
        plt.Rectangle((0, 0), 1, 1, color=COLORS["WU"], ec="white"),
    ]
    fig.legend(handles, ("WS", "UP", "WU"), frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 0.995))
    fig.subplots_adjust(left=0.08, right=0.995, bottom=0.08, top=0.925, wspace=0.16, hspace=0.50)
    _add_panel_labels(fig, axes, PANEL_SETTINGS)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_path = (
        args.output_dir
        / f"solutionmap_mode_savings_rkkt_{_eps_suffix(lp_regularization_eps)}_{args.size}.{args.format}"
    )
    fig.savefig(output_path, dpi=args.dpi)
    plt.close(fig)
    return output_path


def _lp_eps_values(raw: str) -> list[float]:
    if raw == "both":
        return [0.0, 1e-3]
    return [float(raw)]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot solution-map warm/update modes.")
    parser.add_argument("--results-dir", type=pathlib.Path, default=RESULTS_DIR)
    parser.add_argument("--results-log", type=pathlib.Path, default=RESULTS_LOG)
    parser.add_argument("--output-dir", type=pathlib.Path, default=OUTPUT_DIR)
    parser.add_argument("--size", default="large")
    parser.add_argument(
        "--lp-regularization-eps",
        default="both",
        help="LP regularization epsilon to plot, or 'both' for 0 and 1e-3.",
    )
    parser.add_argument("--format", choices=("pdf", "png", "svg"), default="pdf")
    parser.add_argument("--dpi", type=int, default=300)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = _load_rows(args.results_dir, args.results_log, args.size)
    print(f"Loaded {len(rows)} reduced-KKT solution-map rows.")
    paths = []
    for lp_regularization_eps in _lp_eps_values(args.lp_regularization_eps):
        paths.append(plot_mode_comparison(rows, args, lp_regularization_eps))
        paths.append(plot_mode_savings(rows, args, lp_regularization_eps))
    for path in paths:
        print(f"Saved plot to {path}")


if __name__ == "__main__":
    main()
