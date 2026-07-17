"""Plot current solution-map benchmark figures from saved results.

The solution-map directory can contain stale PROXQP files from older runs, so
this script reads the exact ``Saved results to ...`` paths from the latest
nohup log by default.  It also excludes PROXQP by solver order.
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
from matplotlib.colors import Normalize
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import MaxNLocator


SOLUTIONMAP_DIR = pathlib.Path("benchmark/results/solutionmap_benchmark")
VALUEFUNC_DIR = pathlib.Path("benchmark/results/valuefunc_benchmark")
CVXPYLAYERS_DIR = pathlib.Path("benchmark/results/cvxpylayers_benchmark")
SOLUTIONMAP_LOG = SOLUTIONMAP_DIR / "nohup_solutionmap.log"
OUTPUT_DIR = SOLUTIONMAP_DIR / "figures"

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
STRATEGY_COLORS = {
    "Full": "#D8E3F4",
    "RKKT": "#5F84B8",
    "Full+reg": "#FFF2CC",
    "RKKT+reg": "#D4B24C",
    "Value": "#7A5AA6",
    "CXL-SCS": "#F8CECC",
    "CXL-CLA": "#B85754",
}
BAR_STEP = 0.62
GROUP_GAP = 0.60
CXL_GROUP_GAP = 1.20
GROUP_LABEL_Y = -0.17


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
    if key not in results.files:
        return math.nan
    return float(np.ravel(results[key])[0])


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    a_flat = np.asarray(a, dtype=float).reshape(np.shape(a)[0], -1)
    b_flat = np.asarray(b, dtype=float).reshape(np.shape(b)[0], -1)
    if a_flat.shape != b_flat.shape:
        raise ValueError(f"Cosine inputs must have matching shapes, got {a_flat.shape} and {b_flat.shape}.")
    dot = np.einsum("bi,bi->b", a_flat, b_flat)
    denom = np.linalg.norm(a_flat, axis=1) * np.linalg.norm(b_flat, axis=1)
    return float(np.mean(dot / np.maximum(denom, 1e-12)))


def _load_npz(path: pathlib.Path, method: str, size: str) -> dict | None:
    with np.load(path, allow_pickle=True) as results:
        args = results["args"].item()
        solver = str(args["solver"]).lower()
        if solver not in SOLVER_ORDER and method != "cvxpylayers":
            return None
        if method == "cvxpylayers" and solver not in {"scs", "clarabel"}:
            return None
        if args.get("size") != size:
            return None
        row = {
            "method": method,
            "path": path,
            "solver": solver,
            "problem_type": args["problem_type"],
            "matrix_format": args["matrix_format"],
            "data_mode": args["data_mode"],
            "warm_start": bool(args.get("warm_start", False)),
            "update": bool(args.get("update", False)),
            "reduced_kkt": args.get("reduced_kkt"),
            "regularization_eps": float(args.get("regularization_eps", 0.0)),
            "forward_time": _scalar(results, "forward_time"),
            "backward_time": _scalar(results, "backward_time"),
            "mean_cores": _scalar(results, "effective_cores_mean"),
            "memory_gb": _scalar(results, "system_memory_peak_delta_mb") / 1024.0,
            "loss": np.array(results["loss"], copy=True),
            "solution": np.array(results["solution"], copy=True),
            "q_grad": np.array(results["q_grad"], copy=True),
            "h_grad": np.array(results["h_grad"], copy=True),
            "b_grad": np.array(results["b_grad"], copy=True),
        }
        return row


def _saved_solutionmap_paths(log_path: pathlib.Path) -> list[pathlib.Path]:
    if not log_path.exists():
        return []
    text = log_path.read_text(errors="replace")
    matches = re.findall(r"Saved results to (benchmark/results/solutionmap_benchmark/[^\s]+\.npz)", text)
    return [pathlib.Path(path) for path in sorted(set(matches))]


def _load_rows(args: argparse.Namespace) -> tuple[dict, dict, dict]:
    solution_paths = _saved_solutionmap_paths(args.solutionmap_log)
    if not solution_paths:
        solution_paths = sorted(args.solutionmap_dir.glob("*.npz"))

    solution_rows = []
    for path in solution_paths:
        if not path.exists():
            continue
        row = _load_npz(path, "solutionmap", args.size)
        if row is not None:
            solution_rows.append(row)

    value_rows = []
    for path in sorted(args.valuefunc_dir.glob("*.npz")):
        row = _load_npz(path, "valuefunc", args.size)
        if row is not None and row["warm_start"] and row["update"]:
            value_rows.append(row)

    cvxpy_rows = []
    for path in sorted(args.cvxpylayers_dir.glob("*.npz")):
        row = _load_npz(path, "cvxpylayers", args.size)
        if row is not None:
            cvxpy_rows.append(row)

    solution_index = {
        (
            row["solver"],
            row["problem_type"],
            row["matrix_format"],
            row["data_mode"],
            bool(row["reduced_kkt"]),
            row["regularization_eps"],
        ): row
        for row in solution_rows
        if row["warm_start"] and row["update"]
    }
    value_index = {
        (row["solver"], row["problem_type"], row["matrix_format"], row["data_mode"]): row
        for row in value_rows
    }
    cvxpy_index = {
        (row["solver"], row["problem_type"], row["matrix_format"], row["data_mode"]): row
        for row in cvxpy_rows
    }
    return solution_index, value_index, cvxpy_index


def _strategies(problem_type: str) -> list[str]:
    if problem_type == "lp":
        return ["Full", "RKKT", "Full+reg", "RKKT+reg", "Value"]
    return ["Full", "RKKT", "Value"]


def _short_strategy(strategy: str) -> str:
    return {
        "Full": "F",
        "RKKT": "R",
        "Full+reg": "F+r",
        "RKKT+reg": "R+r",
        "Value": "V",
    }[strategy]


def _short_solver(solver: str) -> str:
    return {
        "clarabel": "CLA",
        "gurobi": "GRB",
        "osqp": "OSQP",
        "qpalm": "QPM",
        "scs": "SCS",
    }.get(str(solver).lower(), str(solver).upper())


def _solution_row(solution_index: dict, setting: tuple[str, str, str], solver: str, strategy: str):
    problem_type, matrix_format, data_mode = setting
    reduced_kkt = strategy.startswith("RKKT")
    regularization_eps = 0.001 if strategy.endswith("+reg") else 0.0
    return solution_index.get(
        (solver, problem_type, matrix_format, data_mode, reduced_kkt, regularization_eps)
    )


def _value_row(value_index: dict, setting: tuple[str, str, str], solver: str):
    problem_type, matrix_format, data_mode = setting
    return value_index.get((solver, problem_type, matrix_format, data_mode))


def _strategy_row(solution_index: dict, value_index: dict, setting: tuple[str, str, str], solver: str, strategy: str):
    if strategy == "Value":
        return _value_row(value_index, setting, solver)
    return _solution_row(solution_index, setting, solver, strategy)


def _cvxpy_row(cvxpy_index: dict, setting: tuple[str, str, str], solver: str):
    problem_type, matrix_format, data_mode = setting
    return cvxpy_index.get((solver, problem_type, matrix_format, data_mode))


def _metric(row: dict | None, metric: str) -> float:
    if row is None:
        return math.nan
    if metric == "time":
        return row["forward_time"] + row["backward_time"]
    if metric == "cpu":
        return row["mean_cores"]
    if metric == "cpu_work":
        return row["mean_cores"] * (row["forward_time"] + row["backward_time"])
    if metric == "memory":
        return row["memory_gb"]
    raise ValueError(f"Unknown metric: {metric}")


def _time_parts(row: dict | None) -> tuple[float, float]:
    if row is None:
        return math.nan, math.nan
    return row["forward_time"], row["backward_time"]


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


def _finish_xaxis(ax, x_positions, labels, solver_centers, solver_labels) -> None:
    ax.set_xticks(x_positions)
    ax.set_xticklabels(labels, rotation=45, ha="right", rotation_mode="anchor")
    ax.tick_params(axis="x", length=0)
    for center, label in zip(solver_centers, solver_labels):
        ax.text(
            center,
            GROUP_LABEL_Y,
            label.upper(),
            ha="center",
            va="top",
            fontsize=9,
            fontweight="bold",
            transform=ax.get_xaxis_transform(),
        )


def _plot_grouped_metric_panel(
    ax,
    solution_index: dict,
    value_index: dict,
    cvxpy_index: dict,
    setting: tuple[str, str, str],
    metric: str,
) -> None:
    problem_type, _, _ = setting
    strategies = _strategies(problem_type)
    x_positions: list[float] = []
    labels: list[str] = []
    values: list[float] = []
    forward_values: list[float] = []
    backward_values: list[float] = []
    colors: list[str] = []
    missing_positions: list[float] = []
    solver_centers: list[float] = []
    solver_labels: list[str] = []

    position = 0.0
    for solver in SOLVER_ORDER:
        start = position
        for strategy in strategies:
            row = _strategy_row(solution_index, value_index, setting, solver, strategy)
            x_positions.append(position)
            labels.append(_short_strategy(strategy))
            colors.append(STRATEGY_COLORS[strategy])
            if metric == "time":
                forward_time, backward_time = _time_parts(row)
                if math.isfinite(forward_time) and math.isfinite(backward_time):
                    forward_values.append(forward_time)
                    backward_values.append(backward_time)
                    values.append(forward_time + backward_time)
                else:
                    forward_values.append(0.0)
                    backward_values.append(0.0)
                    values.append(0.0)
                    missing_positions.append(position)
            else:
                value = _metric(row, metric)
                if math.isfinite(value):
                    values.append(value)
                else:
                    values.append(0.0)
                    missing_positions.append(position)
            position += BAR_STEP
        solver_centers.append((start + position - BAR_STEP) / 2.0)
        solver_labels.append(solver)
        position += CXL_GROUP_GAP if solver == SOLVER_ORDER[-1] else GROUP_GAP

    start = position
    for solver, label in (("scs", "CXL-SCS"), ("clarabel", "CXL-CLA")):
        row = _cvxpy_row(cvxpy_index, setting, solver)
        x_positions.append(position)
        labels.append("SCS" if solver == "scs" else "CLA")
        colors.append(STRATEGY_COLORS[label])
        if metric == "time":
            forward_time, backward_time = _time_parts(row)
            if math.isfinite(forward_time) and math.isfinite(backward_time):
                forward_values.append(forward_time)
                backward_values.append(backward_time)
                values.append(forward_time + backward_time)
            else:
                forward_values.append(0.0)
                backward_values.append(0.0)
                values.append(0.0)
                missing_positions.append(position)
        else:
            value = _metric(row, metric)
            if math.isfinite(value):
                values.append(value)
            else:
                values.append(0.0)
                missing_positions.append(position)
        position += BAR_STEP
    solver_centers.append((start + position - BAR_STEP) / 2.0)
    solver_labels.append("CXL")

    if metric == "time":
        ax.bar(
            x_positions,
            forward_values,
            0.56,
            color=colors,
            edgecolor="white",
            linewidth=0.45,
        )
        ax.bar(
            x_positions,
            backward_values,
            0.56,
            bottom=forward_values,
            color=colors,
            edgecolor="0.30",
            linewidth=0.25,
            hatch="///",
        )
    else:
        ax.bar(x_positions, values, 0.56, color=colors, edgecolor="white", linewidth=0.45)
    _style_axis(ax)
    _draw_missing(ax, missing_positions, width=0.56)
    _finish_xaxis(ax, x_positions, labels, solver_centers, solver_labels)


def _add_panel_labels(fig, axes, settings) -> None:
    letters = "abcdefghijklmnopqrstuvwxyz"
    for idx, (ax, (problem_type, matrix_format, data_mode)) in enumerate(zip(axes, settings)):
        bbox = ax.get_position()
        x = (bbox.x0 + bbox.x1) / 2.0
        data_short = "well" if data_mode == "well_conditioned" else data_mode
        label = f"({letters[idx]}) {problem_type.upper()}, {matrix_format}, {data_short}"
        fig.text(x, bbox.y0 - 0.04, label, ha="center", va="top", fontsize=12)


def _make_grid_figure(ylabel: str):
    fig, axes_grid = plt.subplots(4, 2, figsize=(9.4, 12.6), constrained_layout=False)
    axes = list(axes_grid.reshape(-1))
    for idx, ax in enumerate(axes):
        ax.set_ylabel(ylabel if idx % 2 == 0 else "")
    return fig, axes


def plot_metric_grid(
    solution_index: dict,
    value_index: dict,
    cvxpy_index: dict,
    args: argparse.Namespace,
    metric: str,
    ylabel: str,
    filename: str,
) -> pathlib.Path:
    _set_style()
    fig, axes = _make_grid_figure(ylabel)
    for ax, setting in zip(axes, PANEL_SETTINGS):
        _plot_grouped_metric_panel(ax, solution_index, value_index, cvxpy_index, setting, metric)

    diffapqp_handles = [
        Patch(facecolor=STRATEGY_COLORS[strategy], edgecolor="white", label=label)
        for strategy, label in (
            ("Full", "Full-KKT"),
            ("RKKT", "Reduced-KKT"),
            ("Full+reg", "Full-KKT + reg"),
            ("RKKT+reg", "Reduced-KKT + reg"),
            ("Value", "Value layer"),
        )
    ]
    cvxpylayers_handles = [
        Patch(facecolor=STRATEGY_COLORS["CXL-SCS"], edgecolor="white", label="cvxpylayers SCS"),
        Patch(facecolor=STRATEGY_COLORS["CXL-CLA"], edgecolor="white", label="cvxpylayers Clarabel"),
    ]
    fig.legend(
        handles=diffapqp_handles,
        frameon=False,
        ncol=5,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.988),
        columnspacing=0.95,
        handlelength=1.2,
    )
    fig.legend(
        handles=cvxpylayers_handles,
        frameon=False,
        ncol=2,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.958),
        columnspacing=1.2,
        handlelength=1.4,
    )
    if metric == "time":
        component_handles = [
            Patch(facecolor="0.75", edgecolor="white", label="Forward"),
            Patch(facecolor="0.75", edgecolor="0.30", hatch="///", label="Backward"),
        ]
        fig.legend(
            handles=component_handles,
            frameon=False,
            ncol=2,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.928),
            columnspacing=1.1,
            handlelength=1.2,
        )
        top = 0.865
    else:
        top = 0.895

    fig.subplots_adjust(left=0.08, right=0.995, bottom=0.08, top=top, wspace=0.16, hspace=0.50)
    _add_panel_labels(fig, axes, PANEL_SETTINGS)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_path = args.output_dir / f"{filename}_{args.size}.{args.format}"
    fig.savefig(output_path, dpi=args.dpi)
    plt.close(fig)
    return output_path


def _gradient_value(
    row: dict | None,
    cvxpy_index: dict,
    setting: tuple[str, str, str],
    component: str,
    reference: str,
) -> float:
    if row is None:
        return math.nan
    if reference not in {"scs", "clarabel", "worst"}:
        raise ValueError(f"Unknown gradient reference: {reference}")
    ref_solvers = ("scs", "clarabel") if reference == "worst" else (reference,)
    values = []
    for ref_solver in ref_solvers:
        ref = _cvxpy_row(cvxpy_index, setting, ref_solver)
        if ref is None:
            continue
        values.append(_cosine(ref[f"{component}_grad"], row[f"{component}_grad"]))
    finite = [value for value in values if math.isfinite(value)]
    return min(finite) if finite else math.nan


def _cosine_values(
    solution_index: dict,
    value_index: dict,
    cvxpy_index: dict,
    component: str,
    reference: str,
) -> tuple[list[str], list[str], np.ndarray, np.ndarray]:
    row_labels: list[str] = []
    columns = [
        f"{problem.upper()} {matrix[0]} {'w' if data == 'well_conditioned' else 'r'}"
        for problem, matrix, data in PANEL_SETTINGS
    ]
    values: list[list[float]] = []
    statuses: list[list[str]] = []

    for solver in SOLVER_ORDER:
        for strategy in ["Full", "RKKT", "Full+reg", "RKKT+reg", "Value"]:
            label = f"{_short_solver(solver)}-{_short_strategy(strategy)}"
            row_values: list[float] = []
            row_statuses: list[str] = []
            has_any = False
            for setting in PANEL_SETTINGS:
                if setting[0] == "qp" and strategy in {"Full+reg", "RKKT+reg"}:
                    row_values.append(math.nan)
                    row_statuses.append("not_applicable")
                    continue
                row = _strategy_row(solution_index, value_index, setting, solver, strategy)
                value = _gradient_value(row, cvxpy_index, setting, component, reference)
                row_values.append(value)
                row_statuses.append("available" if math.isfinite(value) else "missing")
                has_any = has_any or math.isfinite(value)
            if has_any:
                row_labels.append(label)
                values.append(row_values)
                statuses.append(row_statuses)

    return (
        row_labels,
        columns,
        np.asarray(values, dtype=float),
        np.asarray(statuses, dtype=object),
    )


def plot_gradient_heatmaps(
    solution_index: dict,
    value_index: dict,
    cvxpy_index: dict,
    args: argparse.Namespace,
    reference: str,
) -> pathlib.Path:
    _set_style()
    fig, axes = plt.subplots(3, 1, figsize=(10.0, 13.2), constrained_layout=False)
    components = (("q", "q-gradient"), ("h", "h-gradient"), ("b", "b-gradient"))
    heatmaps = [
        (
            component,
            title,
            *_cosine_values(solution_index, value_index, cvxpy_index, component, reference),
        )
        for component, title in components
    ]
    norm = Normalize(vmin=0.0, vmax=1.0)
    last_image = None
    for ax, (_, title, row_labels, columns, values, statuses) in zip(axes, heatmaps):
        masked = np.ma.masked_invalid(values)
        cmap = plt.get_cmap("viridis").copy()
        cmap.set_bad(color="0.88")
        last_image = ax.imshow(masked, aspect="auto", cmap=cmap, norm=norm)
        ax.set_title(title)
        ax.set_xticks(range(len(columns)))
        ax.set_xticklabels(columns, rotation=35, ha="right", rotation_mode="anchor")
        ax.set_yticks(range(len(row_labels)))
        ax.set_yticklabels(row_labels)
        unavailable_y, unavailable_x = np.where(statuses != "available")
        for y, x in zip(unavailable_y, unavailable_x):
            not_applicable = statuses[y, x] == "not_applicable"
            ax.add_patch(
                Rectangle(
                    (x - 0.5, y - 0.5),
                    1.0,
                    1.0,
                    facecolor="0.94" if not_applicable else "0.78",
                    edgecolor="white",
                    linewidth=0.35,
                )
            )
            ax.text(
                x,
                y,
                "N/A" if not_applicable else "x",
                ha="center",
                va="center",
                fontsize=6 if not_applicable else 7,
                color="0.38" if not_applicable else "0.25",
            )
        ax.set_xticks(np.arange(values.shape[1] + 1) - 0.5, minor=True)
        ax.set_yticks(np.arange(values.shape[0] + 1) - 0.5, minor=True)
        ax.grid(which="minor", color="white", linewidth=0.35)
        ax.tick_params(length=0)
        ax.tick_params(which="minor", length=0)
        ax.tick_params(axis="y", labelsize=8)
        ax.set_facecolor("0.92")
        for spine in ax.spines.values():
            spine.set_visible(False)

    cbar_ax = fig.add_axes([0.90, 0.18, 0.018, 0.72])
    fig.colorbar(last_image, cax=cbar_ax)
    reference_label = {
        "scs": "CVXPYLayers-SCS",
        "clarabel": "CVXPYLayers-Clarabel",
        "worst": "the worse mean against CVXPYLayers-SCS and CVXPYLayers-Clarabel",
    }[reference]
    note = (
        f"Reference: {reference_label}.\n"
        "Abbrev.: F=Full-KKT, R=Reduced-KKT, F+r/R+r=regularized, V=Value layer.\n"
        "Columns: d=dense, s=sparse, w=well-conditioned, r=random; "
        "x=unsolved, N/A=regularized QP not evaluated."
    )
    fig.text(0.5, 0.025, note, ha="center", va="bottom", fontsize=10)
    fig.subplots_adjust(left=0.18, right=0.86, bottom=0.12, top=0.965, hspace=0.22)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    suffix = "" if reference == "worst" else f"_vs_{reference}"
    output_path = args.output_dir / (
        f"solutionmap_gradient_cosine_with_value{suffix}_{args.size}.{args.format}"
    )
    fig.savefig(output_path, dpi=args.dpi)
    plt.close(fig)
    return output_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot current solution-map saved benchmark results.")
    parser.add_argument("--solutionmap-dir", type=pathlib.Path, default=SOLUTIONMAP_DIR)
    parser.add_argument("--valuefunc-dir", type=pathlib.Path, default=VALUEFUNC_DIR)
    parser.add_argument("--cvxpylayers-dir", type=pathlib.Path, default=CVXPYLAYERS_DIR)
    parser.add_argument("--solutionmap-log", type=pathlib.Path, default=SOLUTIONMAP_LOG)
    parser.add_argument("--output-dir", type=pathlib.Path, default=OUTPUT_DIR)
    parser.add_argument("--size", default="large")
    parser.add_argument("--format", choices=("pdf", "png", "svg"), default="pdf")
    parser.add_argument("--dpi", type=int, default=300)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    solution_index, value_index, cvxpy_index = _load_rows(args)
    paths = [
        plot_metric_grid(
            solution_index,
            value_index,
            cvxpy_index,
            args,
            metric="time",
            ylabel="End-to-end time (s)",
            filename="solutionmap_end_to_end_with_value",
        ),
        plot_metric_grid(
            solution_index,
            value_index,
            cvxpy_index,
            args,
            metric="cpu",
            ylabel="Mean effective cores",
            filename="solutionmap_cpu_with_value",
        ),
        plot_metric_grid(
            solution_index,
            value_index,
            cvxpy_index,
            args,
            metric="cpu_work",
            ylabel="Estimated CPU work (core-s)",
            filename="solutionmap_cpu_work_with_value",
        ),
        plot_metric_grid(
            solution_index,
            value_index,
            cvxpy_index,
            args,
            metric="memory",
            ylabel="Memory usage (GB)",
            filename="solutionmap_memory_with_value",
        ),
        plot_gradient_heatmaps(solution_index, value_index, cvxpy_index, args, "scs"),
        plot_gradient_heatmaps(solution_index, value_index, cvxpy_index, args, "clarabel"),
        plot_gradient_heatmaps(solution_index, value_index, cvxpy_index, args, "worst"),
    ]
    print(
        "Loaded "
        f"{len(solution_index)} solution-map WU rows, "
        f"{len(value_index)} valuefunc WU rows, "
        f"{len(cvxpy_index)} cvxpylayers rows."
    )
    for path in paths:
        print(f"Saved plot to {path}")


if __name__ == "__main__":
    main()
