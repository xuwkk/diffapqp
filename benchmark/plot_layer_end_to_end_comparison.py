"""Plot Layer end-to-end timing, resources, and gradient agreement."""

from __future__ import annotations

import argparse
import math
import pathlib

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import Normalize
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator


LAYER_CSV = pathlib.Path("benchmark/results/layer/layer_summary.csv")
VALUE_CSV = pathlib.Path("benchmark/results/value_layer/value_layer_summary.csv")
OUTPUT_DIR = pathlib.Path("benchmark/results/layer/figures")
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
GROUP_LABEL_Y = -0.17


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


def _load_csv(path: pathlib.Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def _finite(value) -> float:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return math.nan
    return value if math.isfinite(value) else math.nan


def _strategies_for_problem(problem_type: str) -> list[str]:
    if problem_type == "lp":
        return ["Full", "RKKT", "Full+reg", "RKKT+reg", "Value"]
    return ["Full", "RKKT", "Value"]


def _strategy_row(
    layer_df: pd.DataFrame,
    value_df: pd.DataFrame,
    setting: tuple[str, str, str],
    size: str,
    solver: str,
    strategy: str,
) -> pd.Series | None:
    problem_type, matrix_format, data_mode = setting
    if strategy == "Value":
        df = value_df
        mask = (
            (df["prob"] == problem_type)
            & (df["mat"] == matrix_format)
            & (df["data"] == data_mode)
            & (df["size"] == size)
            & (df["solver"] == solver)
            & (df["status"] == "success")
        )
    else:
        reg = 0.001 if strategy.endswith("+reg") else 0.0
        rkkt = strategy.startswith("RKKT")
        df = layer_df
        mask = (
            (df["prob"] == problem_type)
            & (df["mat"] == matrix_format)
            & (df["data"] == data_mode)
            & (df["size"] == size)
            & (df["solver"] == solver)
            & (df["rkkt"] == rkkt)
            & (np.isclose(df["reg"].astype(float), reg))
            & (df["adj"] == "auto")
            & (df["status"] == "success")
        )
    rows = df.loc[mask]
    if rows.empty:
        return None
    return rows.iloc[0]


def _strategy_metric(row: pd.Series | None, metric: str) -> float:
    if row is None:
        return math.nan
    if metric == "time":
        return _finite(row.get("upd_fwd")) + _finite(row.get("upd_bwd"))
    if metric == "cpu":
        return _finite(row.get("upd_core_mean"))
    if metric == "memory":
        return _finite(row.get("upd_mem_delta")) / 1024.0
    raise ValueError(f"Unknown metric: {metric}")


def _strategy_time_parts(row: pd.Series | None) -> tuple[float, float]:
    if row is None:
        return math.nan, math.nan
    return _finite(row.get("upd_fwd")), _finite(row.get("upd_bwd"))


def _reference_time_parts(
    layer_df: pd.DataFrame,
    setting: tuple[str, str, str],
    size: str,
) -> dict[str, tuple[float, float]]:
    problem_type, matrix_format, data_mode = setting
    mask = (
        (layer_df["prob"] == problem_type)
        & (layer_df["mat"] == matrix_format)
        & (layer_df["data"] == data_mode)
        & (layer_df["size"] == size)
        & (layer_df["status"] == "success")
    )
    rows = layer_df.loc[mask]
    if rows.empty:
        return {}
    row = rows.iloc[0]
    refs = {}
    for solver, label in (("scs", "CXL-SCS"), ("clarabel", "CXL-CLA")):
        prefix = f"cxl_{solver}_reference"
        fwd = _finite(row.get(f"{prefix}_forward_time"))
        bwd = _finite(row.get(f"{prefix}_backward_time"))
        if math.isfinite(fwd) and math.isfinite(bwd):
            refs[label] = (fwd, bwd)
    return refs


def _reference_metric(
    layer_df: pd.DataFrame,
    setting: tuple[str, str, str],
    size: str,
    metric: str,
) -> dict[str, float]:
    problem_type, matrix_format, data_mode = setting
    mask = (
        (layer_df["prob"] == problem_type)
        & (layer_df["mat"] == matrix_format)
        & (layer_df["data"] == data_mode)
        & (layer_df["size"] == size)
        & (layer_df["status"] == "success")
    )
    rows = layer_df.loc[mask]
    if rows.empty:
        return {}
    row = rows.iloc[0]
    refs = {}
    for solver, label in (("scs", "CXL-SCS"), ("clarabel", "CXL-CLA")):
        prefix = f"cxl_{solver}_reference"
        if metric == "cpu":
            value = _finite(row.get(f"{prefix}_mean_cores"))
        elif metric == "memory":
            value = _finite(row.get(f"{prefix}_system_memory_peak_delta_mb")) / 1024.0
        else:
            raise ValueError(f"Unsupported cvxpylayers reference metric: {metric}")
        if math.isfinite(value):
            refs[label] = value
    return refs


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
    layer_df: pd.DataFrame,
    value_df: pd.DataFrame,
    setting: tuple[str, str, str],
    size: str,
    metric: str,
    include_references: bool = False,
) -> None:
    problem_type, _, _ = setting
    strategies = _strategies_for_problem(problem_type)
    x_positions = []
    labels = []
    values = []
    forward_values = []
    backward_values = []
    colors = []
    missing_positions = []
    solver_centers = []
    solver_labels = []

    position = 0.0
    for solver in SOLVER_ORDER:
        start = position
        for strategy in strategies:
            row = _strategy_row(layer_df, value_df, setting, size, solver, strategy)
            x_positions.append(position)
            labels.append(_short_strategy(strategy))
            colors.append(STRATEGY_COLORS[strategy])
            if metric == "time":
                forward_time, backward_time = _strategy_time_parts(row)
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
                value = _strategy_metric(row, metric)
                if math.isfinite(value):
                    values.append(value)
                else:
                    values.append(0.0)
                    missing_positions.append(position)
            position += BAR_STEP
        solver_centers.append((start + position - BAR_STEP) / 2.0)
        solver_labels.append(solver)
        position += GROUP_GAP

    if include_references:
        start = position
        refs = (
            _reference_time_parts(layer_df, setting, size)
            if metric == "time"
            else _reference_metric(layer_df, setting, size, metric)
        )
        for label in ("CXL-SCS", "CXL-CLA"):
            x_positions.append(position)
            labels.append("SCS" if label == "CXL-SCS" else "CLA")
            colors.append(STRATEGY_COLORS[label])
            if label in refs:
                if metric == "time":
                    forward_time, backward_time = refs[label]
                    forward_values.append(forward_time)
                    backward_values.append(backward_time)
                    values.append(forward_time + backward_time)
                else:
                    values.append(refs[label])
            else:
                if metric == "time":
                    forward_values.append(0.0)
                    backward_values.append(0.0)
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


def _short_strategy(strategy: str) -> str:
    return {
        "Full": "F",
        "RKKT": "R",
        "Full+reg": "F+r",
        "RKKT+reg": "R+r",
        "Value": "V",
    }[strategy]


def _add_panel_labels(fig, axes, settings) -> None:
    letters = "abcdefghijklmnopqrstuvwxyz"
    for idx, (ax, (problem_type, matrix_format, data_mode)) in enumerate(zip(axes, settings)):
        bbox = ax.get_position()
        x = (bbox.x0 + bbox.x1) / 2.0
        label = f"({letters[idx]}) {problem_type.upper()}, {matrix_format}, {data_mode}"
        fig.text(x, bbox.y0 - 0.04, label, ha="center", va="top", fontsize=12)


def _make_grid_figure(ylabel: str):
    fig, axes_grid = plt.subplots(4, 2, figsize=(9.4, 12.6), constrained_layout=False)
    axes = list(axes_grid.reshape(-1))
    for idx, ax in enumerate(axes):
        ax.set_ylabel(ylabel if idx % 2 == 0 else "")
    return fig, axes


def plot_metric_grid(
    layer_df: pd.DataFrame,
    value_df: pd.DataFrame,
    args: argparse.Namespace,
    metric: str,
    ylabel: str,
    filename: str,
    include_references: bool = False,
) -> pathlib.Path:
    _set_publication_style()
    fig, axes = _make_grid_figure(ylabel)
    for ax, setting in zip(axes, PANEL_SETTINGS):
        _plot_grouped_metric_panel(
            ax,
            layer_df,
            value_df,
            setting,
            args.size,
            metric,
            include_references=include_references,
        )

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
    component_handles = []
    cvxpylayers_handles = []
    if metric == "time":
        component_handles = [
            Patch(facecolor="0.75", edgecolor="white", label="Forward"),
            Patch(facecolor="0.75", edgecolor="0.30", hatch="///", label="Backward"),
        ]
    if include_references:
        cvxpylayers_handles = [
            Patch(facecolor=STRATEGY_COLORS["CXL-SCS"], edgecolor="white", label="cvxpylayers SCS"),
            Patch(facecolor=STRATEGY_COLORS["CXL-CLA"], edgecolor="white", label="cvxpylayers Clarabel"),
        ]
    legend_top = 0.988 if include_references else 0.985
    fig.legend(
        handles=diffapqp_handles,
        frameon=False,
        ncol=5,
        loc="upper center",
        bbox_to_anchor=(0.5, legend_top),
        columnspacing=0.95,
        handlelength=1.2,
    )
    if cvxpylayers_handles:
        fig.legend(
            handles=cvxpylayers_handles,
            frameon=False,
            ncol=2,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.958),
            columnspacing=1.2,
            handlelength=1.4,
        )
    if component_handles:
        fig.legend(
            handles=component_handles,
            frameon=False,
            ncol=2,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.928 if include_references else 0.955),
            columnspacing=1.1,
            handlelength=1.2,
        )
    top = 0.865 if include_references and component_handles else (0.895 if include_references else 0.92)
    fig.subplots_adjust(left=0.08, right=0.995, bottom=0.08, top=top, wspace=0.16, hspace=0.50)
    _add_panel_labels(fig, axes, PANEL_SETTINGS)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_path = args.output_dir / f"{filename}_{args.size}.{args.format}"
    fig.savefig(output_path, dpi=args.dpi)
    plt.close(fig)
    return output_path


def _cosine_values(
    layer_df: pd.DataFrame,
    value_df: pd.DataFrame,
    size: str,
    component: str,
) -> tuple[list[str], list[str], np.ndarray]:
    row_labels = []
    columns = [f"{p.upper()} {m[0]} {d[0]}" for p, m, d in PANEL_SETTINGS]
    values = []

    for solver in SOLVER_ORDER:
        strategies = ["Full", "RKKT", "Full+reg", "RKKT+reg", "Value"]
        for strategy in strategies:
            label = f"{_short_solver(solver)}-{_short_strategy(strategy)}"
            row_values = []
            has_any = False
            for setting in PANEL_SETTINGS:
                if setting[0] == "qp" and strategy in {"Full+reg", "RKKT+reg"}:
                    row_values.append(math.nan)
                    continue
                row = _strategy_row(layer_df, value_df, setting, size, solver, strategy)
                if row is None:
                    row_values.append(math.nan)
                    continue
                scs = _finite(row.get(f"cxl_scs_reference_grad_cos_{component}"))
                cla = _finite(row.get(f"cxl_clarabel_reference_grad_cos_{component}"))
                finite = [value for value in (scs, cla) if math.isfinite(value)]
                if finite:
                    row_values.append(min(finite))
                    has_any = True
                else:
                    row_values.append(math.nan)
            if has_any:
                row_labels.append(label)
                values.append(row_values)

    return row_labels, columns, np.asarray(values, dtype=float)


def plot_gradient_heatmaps(
    layer_df: pd.DataFrame,
    value_df: pd.DataFrame,
    args: argparse.Namespace,
) -> pathlib.Path:
    _set_publication_style()
    fig, axes = plt.subplots(3, 1, figsize=(10.0, 15.8), constrained_layout=False)
    components = (("q", "q-gradient"), ("h", "h-gradient"), ("b", "b-gradient"))
    last_image = None
    for ax, (component, title) in zip(axes, components):
        row_labels, columns, values = _cosine_values(layer_df, value_df, args.size, component)
        masked = np.ma.masked_invalid(values)
        cmap = plt.get_cmap("viridis").copy()
        cmap.set_bad(color="0.88")
        last_image = ax.imshow(masked, aspect="auto", cmap=cmap, norm=Normalize(0.8, 1.0))
        ax.set_title(title)
        ax.set_xticks(range(len(columns)))
        ax.set_xticklabels(columns, rotation=35, ha="right", rotation_mode="anchor")
        ax.set_yticks(range(len(row_labels)))
        ax.set_yticklabels(row_labels)
        missing_y, missing_x = np.where(np.isnan(values))
        for y, x in zip(missing_y, missing_x):
            ax.text(x, y, "x", ha="center", va="center", fontsize=7, color="0.35")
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
    cbar = fig.colorbar(last_image, cax=cbar_ax)
    cbar.set_label("Minimum cosine vs SCS/Clarabel reference")
    note = (
        "Abbrev.: F=Full-KKT, R=Reduced-KKT, F+r/R+r=regularized, V=Value layer.\n"
        "Columns: d=dense, s=sparse, w=well-conditioned, r=random; gray x=missing."
    )
    fig.text(0.5, 0.025, note, ha="center", va="bottom", fontsize=10)
    fig.subplots_adjust(left=0.18, right=0.86, bottom=0.11, top=0.965, hspace=0.34)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_path = args.output_dir / f"layer_gradient_cosine_with_value_{args.size}.{args.format}"
    fig.savefig(output_path, dpi=args.dpi)
    plt.close(fig)
    return output_path


def _short_solver(solver: str) -> str:
    return {
        "clarabel": "CLA",
        "gurobi": "GRB",
        "osqp": "OSQP",
        "proxqp": "PXQ",
        "qpalm": "QPM",
        "scs": "SCS",
    }.get(str(solver).lower(), str(solver).upper())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot Layer end-to-end comparisons with value-layer timing."
    )
    parser.add_argument("--layer-csv", type=pathlib.Path, default=LAYER_CSV)
    parser.add_argument("--value-csv", type=pathlib.Path, default=VALUE_CSV)
    parser.add_argument("--output-dir", type=pathlib.Path, default=OUTPUT_DIR)
    parser.add_argument("--size", default="medium")
    parser.add_argument("--format", choices=("pdf", "png", "svg"), default="pdf")
    parser.add_argument("--dpi", type=int, default=300)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    layer_df = _load_csv(args.layer_csv)
    value_df = _load_csv(args.value_csv)
    paths = [
        plot_metric_grid(
            layer_df,
            value_df,
            args,
            metric="time",
            ylabel="End-to-end time (s)",
            filename="layer_end_to_end_with_value",
            include_references=True,
        ),
        plot_metric_grid(
            layer_df,
            value_df,
            args,
            metric="cpu",
            ylabel="Mean effective cores",
            filename="layer_cpu_with_value",
            include_references=True,
        ),
        plot_metric_grid(
            layer_df,
            value_df,
            args,
            metric="memory",
            ylabel="Memory usage (GB)",
            filename="layer_memory_with_value",
            include_references=True,
        ),
        plot_gradient_heatmaps(layer_df, value_df, args),
    ]
    for path in paths:
        print(f"Saved plot to {path}")


if __name__ == "__main__":
    main()
