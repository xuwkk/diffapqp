"""Create a CSV summary from saved ValueFuncLayer benchmark results."""

from __future__ import annotations

import csv
import itertools
import pathlib
import sys

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmark.experiments_value_layer import VALUE_LAYER_EXPERIMENT_GROUPS


RESULTS_DIR = pathlib.Path("benchmark/results/value_layer")
CSV_PATH = RESULTS_DIR / "value_layer_summary.csv"
MODES = ("cold", "warm_only", "warm_update")
ROUND_DIGITS = 6
KEY_ALIASES = {
    "problem_type": "prob",
    "matrix_format": "mat",
    "data_mode": "data",
    "wall_time": "wall",
    "forward_time": "fwd",
    "canon_time": "canon",
    "solve_time": "solve",
    "backward_time": "bwd",
    "forward_change_percent": "fwd_pct",
    "mean_cores": "core_mean",
    "peak_cores": "core_peak",
    "system_memory_peak_mb": "mem_peak",
    "system_memory_peak_delta_mb": "mem_delta",
    "cvxpylayers": "cxl",
    "vs_cold_forward_change_percent": "vs_cold_fwd_pct",
    "solution_max_error": "sol_max_err",
    "solution_rel": "sol_rel",
    "loss_rel": "loss_rel",
    "loss_abs": "loss_abs",
    "grad_cos_q": "grad_q",
    "grad_cos_h": "grad_h",
    "grad_cos_b": "grad_b",
}
PREFIX_ALIASES = {
    "cold": "cold",
    "warm": "warm",
    "warm_only": "warm",
    "warm_update": "upd",
    "upd": "upd",
    "cxl": "cxl",
    "cvxpylayers": "cxl",
}
REFERENCE_SOLVERS = ("scs", "clarabel")


def _scalar(array, default=np.nan):
    if array is None:
        return default
    arr = np.asarray(array)
    if arr.size == 0:
        return default
    return arr.reshape(-1)[0].item()


def _percent_change(value, baseline):
    if not np.isfinite(value) or not np.isfinite(baseline) or baseline == 0:
        return np.nan
    return (value / baseline - 1.0) * 100.0


def _percent_saving(value, baseline):
    if not np.isfinite(value) or not np.isfinite(baseline) or baseline == 0:
        return np.nan
    return (1.0 - value / baseline) * 100.0


def _parse_value_result_name(path: pathlib.Path) -> dict:
    """Parse value_{problem}_{solver}_{matrix}_{data}_{size}.npz."""
    parts = path.stem.split("_")
    if len(parts) < 6 or parts[0] != "value":
        return {
            "problem_type": "unknown",
            "solver": "unknown",
            "matrix_format": "unknown",
            "data_mode": "unknown",
            "size": "unknown",
        }
    return {
        "problem_type": parts[1],
        "solver": parts[2],
        "matrix_format": parts[3],
        "data_mode": parts[4],
        "size": "_".join(parts[5:]),
    }


def _short_data_mode(data_mode: str) -> str:
    return "well" if data_mode == "well_conditioned" else data_mode


def _value_result_stem(problem_type: str, solver: str, matrix_format: str, data_mode: str, size: str) -> str:
    return "_".join(
        [
            "value",
            problem_type,
            solver.lower(),
            matrix_format,
            _short_data_mode(data_mode),
            size,
        ]
    )


def _mode_rows(data) -> dict:
    return {
        str(mode): {
            "wall_time": float(data["wall_time"][idx]),
            "speedup_percent": float(data["speedup_percent"][idx]),
            "forward_time": float(data["forward_time"][idx]),
            "canon_time": float(data["canon_time"][idx]),
            "solve_time": float(data["solve_time"][idx]),
            "backward_time": float(data["backward_time"][idx]),
            "effective_cores_mean": float(data["effective_cores_mean"][idx]),
            "effective_cores_peak": float(data["effective_cores_peak"][idx]),
            "system_memory_peak_mb": float(data["system_memory_peak_mb"][idx]),
            "system_memory_peak_delta_mb": float(data["system_memory_peak_delta_mb"][idx]),
        }
        for idx, mode in enumerate(data["mode"])
    }


def summarize_file(path: pathlib.Path) -> dict:
    with np.load(path, allow_pickle=False) as data:
        modes = _mode_rows(data)
        cold_forward = modes["cold"]["forward_time"]
        row = {
            "status": "success",
            "file": path.name,
            **_parse_value_result_name(path),
            "group": "",
        }

        for mode in MODES:
            mode_row = modes.get(mode, {})
            prefix = mode
            row[f"{prefix}_wall_time"] = mode_row.get("wall_time", np.nan)
            row[f"{prefix}_forward_time"] = mode_row.get("forward_time", np.nan)
            row[f"{prefix}_canon_time"] = mode_row.get("canon_time", np.nan)
            row[f"{prefix}_solve_time"] = mode_row.get("solve_time", np.nan)
            row[f"{prefix}_backward_time"] = mode_row.get("backward_time", np.nan)
            row[f"{prefix}_forward_change_percent"] = _percent_change(
                row[f"{prefix}_forward_time"],
                cold_forward,
            )
            row[f"{prefix}_mean_cores"] = mode_row.get("effective_cores_mean", np.nan)
            row[f"{prefix}_peak_cores"] = mode_row.get("effective_cores_peak", np.nan)
            row[f"{prefix}_system_memory_peak_mb"] = mode_row.get("system_memory_peak_mb", np.nan)
            row[f"{prefix}_system_memory_peak_delta_mb"] = mode_row.get(
                "system_memory_peak_delta_mb",
                np.nan,
            )

        if "cvxpylayers_forward_time" in data:
            cxl_forward = float(_scalar(data["cvxpylayers_forward_time"]))
            row.update(
                {
                    "cvxpylayers_forward_time": cxl_forward,
                    "cvxpylayers_backward_time": float(_scalar(data["cvxpylayers_backward_time"])),
                    "cvxpylayers_mean_cores": float(_scalar(data["cvxpylayers_effective_cores_mean"])),
                    "cvxpylayers_peak_cores": float(_scalar(data["cvxpylayers_effective_cores_peak"])),
                    "cvxpylayers_system_memory_peak_mb": float(_scalar(data["cvxpylayers_system_memory_peak_mb"])),
                    "cvxpylayers_system_memory_peak_delta_mb": float(
                        _scalar(data["cvxpylayers_system_memory_peak_delta_mb"])
                    ),
                    "cvxpylayers_vs_cold_forward_change_percent": _percent_change(
                        cxl_forward,
                        cold_forward,
                    ),
                    "cvxpylayers_loss_rel": float(_scalar(data.get("cvxpylayers_loss_rel"))),
                    "cvxpylayers_loss_abs": float(_scalar(data.get("cvxpylayers_loss_abs"))),
                    "cvxpylayers_solution_rel": float(_scalar(data.get("cvxpylayers_solution_rel"))),
                    "cvxpylayers_solution_max_error": float(
                        _scalar(data.get("cvxpylayers_solution_max_error"))
                    ),
                    "cvxpylayers_grad_cos_q": float(_scalar(data.get("cvxpylayers_grad_cos_q"))),
                    "cvxpylayers_grad_cos_h": float(_scalar(data.get("cvxpylayers_grad_cos_h"))),
                    "cvxpylayers_grad_cos_b": float(_scalar(data.get("cvxpylayers_grad_cos_b"))),
                }
            )
        else:
            row.update(
                {
                    "cvxpylayers_forward_time": np.nan,
                    "cvxpylayers_backward_time": np.nan,
                    "cvxpylayers_mean_cores": np.nan,
                    "cvxpylayers_peak_cores": np.nan,
                    "cvxpylayers_system_memory_peak_mb": np.nan,
                    "cvxpylayers_system_memory_peak_delta_mb": np.nan,
                    "cvxpylayers_vs_cold_forward_change_percent": np.nan,
                    "cvxpylayers_loss_rel": np.nan,
                    "cvxpylayers_loss_abs": np.nan,
                    "cvxpylayers_solution_rel": np.nan,
                    "cvxpylayers_solution_max_error": np.nan,
                    "cvxpylayers_grad_cos_q": np.nan,
                    "cvxpylayers_grad_cos_h": np.nan,
                    "cvxpylayers_grad_cos_b": np.nan,
                }
            )

        row.update(_reference_metrics_from_data(data))
        return row


def _reference_metrics_from_data(data) -> dict:
    row = {}
    for solver in REFERENCE_SOLVERS:
        prefix = f"cvxpylayers_{solver}_reference"
        row.update(
            {
                f"{prefix}_loaded": bool(_scalar(data.get(f"{prefix}_loaded"), False)),
                f"{prefix}_forward_time": float(_scalar(data.get(f"{prefix}_forward_time"))),
                f"{prefix}_backward_time": float(_scalar(data.get(f"{prefix}_backward_time"))),
                f"{prefix}_mean_cores": float(_scalar(data.get(f"{prefix}_effective_cores_mean"))),
                f"{prefix}_system_memory_peak_delta_mb": float(
                    _scalar(data.get(f"{prefix}_system_memory_peak_delta_mb"))
                ),
                f"{prefix}_loss_rel": float(_scalar(data.get(f"{prefix}_loss_rel"))),
                f"{prefix}_solution_rel": float(_scalar(data.get(f"{prefix}_solution_rel"))),
                f"{prefix}_grad_cos_q": float(_scalar(data.get(f"{prefix}_grad_cos_q"))),
                f"{prefix}_grad_cos_h": float(_scalar(data.get(f"{prefix}_grad_cos_h"))),
                f"{prefix}_grad_cos_b": float(_scalar(data.get(f"{prefix}_grad_cos_b"))),
            }
        )
    return row


def _empty_metrics() -> dict:
    row = {}
    for mode in MODES:
        row.update(
            {
                f"{mode}_wall_time": np.nan,
                f"{mode}_forward_time": np.nan,
                f"{mode}_canon_time": np.nan,
                f"{mode}_solve_time": np.nan,
                f"{mode}_backward_time": np.nan,
                f"{mode}_forward_change_percent": np.nan,
                f"{mode}_mean_cores": np.nan,
                f"{mode}_peak_cores": np.nan,
                f"{mode}_system_memory_peak_mb": np.nan,
                f"{mode}_system_memory_peak_delta_mb": np.nan,
            }
        )
    row.update(
        {
            "cvxpylayers_forward_time": np.nan,
            "cvxpylayers_backward_time": np.nan,
            "cvxpylayers_mean_cores": np.nan,
            "cvxpylayers_peak_cores": np.nan,
            "cvxpylayers_system_memory_peak_mb": np.nan,
            "cvxpylayers_system_memory_peak_delta_mb": np.nan,
            "cvxpylayers_vs_cold_forward_change_percent": np.nan,
            "cvxpylayers_loss_rel": np.nan,
            "cvxpylayers_loss_abs": np.nan,
            "cvxpylayers_solution_rel": np.nan,
            "cvxpylayers_solution_max_error": np.nan,
            "cvxpylayers_grad_cos_q": np.nan,
            "cvxpylayers_grad_cos_h": np.nan,
            "cvxpylayers_grad_cos_b": np.nan,
        }
    )
    row.update(_empty_reference_metrics())
    return row


def _empty_reference_metrics() -> dict:
    row = {}
    for solver in REFERENCE_SOLVERS:
        prefix = f"cvxpylayers_{solver}_reference"
        row.update(
            {
                f"{prefix}_forward_time": np.nan,
                f"{prefix}_loaded": False,
                f"{prefix}_backward_time": np.nan,
                f"{prefix}_mean_cores": np.nan,
                f"{prefix}_system_memory_peak_delta_mb": np.nan,
                f"{prefix}_loss_rel": np.nan,
                f"{prefix}_solution_rel": np.nan,
                f"{prefix}_grad_cos_q": np.nan,
                f"{prefix}_grad_cos_h": np.nan,
                f"{prefix}_grad_cos_b": np.nan,
            }
        )
    return row


def _expected_rows_for_sizes(existing_rows: list[dict]) -> list[dict]:
    sizes = sorted({row["size"] for row in existing_rows if row["size"] != "unknown"})
    if not sizes:
        return []

    existing_files = {row["file"] for row in existing_rows}
    missing_rows = []
    for size in sizes:
        for group_name, grid in VALUE_LAYER_EXPERIMENT_GROUPS.items():
            keys = list(grid.keys())
            for combo in itertools.product(*(grid[key] for key in keys)):
                config = dict(zip(keys, combo))
                stem = _value_result_stem(
                    problem_type=config["problem_type"],
                    solver=config["solver"],
                    matrix_format=config["matrix_format"],
                    data_mode=config["data_mode"],
                    size=size,
                )
                file_name = f"{stem}.npz"
                if file_name in existing_files:
                    continue
                missing_rows.append(
                    {
                        "status": "missing",
                        "file": file_name,
                        "problem_type": config["problem_type"],
                        "solver": config["solver"].lower(),
                        "matrix_format": config["matrix_format"],
                        "data_mode": _short_data_mode(config["data_mode"]),
                        "size": size,
                        "group": group_name,
                        **_empty_metrics(),
                    }
                )
    return missing_rows


def load_summaries() -> list[dict]:
    paths = sorted(RESULTS_DIR.glob("value_*.npz"))
    rows = [summarize_file(path) for path in paths]
    rows.extend(_expected_rows_for_sizes(rows))
    rows.sort(
        key=lambda row: (
            row["problem_type"],
            row["solver"],
            row["matrix_format"],
            row["data_mode"],
            row["size"],
            row["status"],
        )
    )
    return rows


def write_csv(rows: list[dict]):
    if not rows:
        print(f"No value_*.npz files found in {RESULTS_DIR}")
        return
    CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    output_rows = [_shorten_row(_round_row(row)) for row in rows]
    fieldnames = list(output_rows[0].keys())
    with CSV_PATH.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(output_rows)
    print(f"Wrote {len(rows)} rows to {CSV_PATH}")


def print_time_saving_summary(rows: list[dict]):
    if not rows:
        return

    print("\nTime-saving summary")
    print(
        "Definitions: WS/WU vs CS use layer forward time; "
        "WU vs CXL uses end-to-end forward+backward time."
    )
    print(
        "CXL uses inline cvxpylayers when present, otherwise the saved reference matching the row solver."
    )
    print(
        "prob solver    mat    data   size      WS vs CS      WU vs CS      WU vs CXL     CPU vs CXL     Mem vs CXL     loss rel   cxl cos(q/h/b)   scs cos(q/h/b)   cla cos(q/h/b)"
    )
    print("-" * 178)
    for row in rows:
        if row["status"] == "success":
            cold_forward = row["cold_forward_time"]
            warm_forward = row["warm_only_forward_time"]
            wu_forward = row["warm_update_forward_time"]
            wu_total = row["warm_update_forward_time"] + row["warm_update_backward_time"]
            cxl = _comparison_cxl_metrics(row)
            ws_saving = _format_percent(_percent_saving(warm_forward, cold_forward))
            wu_saving = _format_percent(_percent_saving(wu_forward, cold_forward))
            wu_vs_cxl = _format_percent(_percent_saving(wu_total, cxl["total_time"]))
            cpu_vs_cxl = _format_percent(
                _percent_saving(row["warm_update_mean_cores"], cxl["mean_cores"])
            )
            mem_vs_cxl = _format_percent(
                _percent_saving(
                    row["warm_update_system_memory_peak_delta_mb"],
                    cxl["memory_delta_mb"],
                )
            )
            loss_rel = _format_scientific(cxl["loss_rel"])
            grad_cos = _format_comparison_grad_cos(row, cxl["kind"], cxl["solver"])
            scs_ref_cos = _format_reference_grad_cos(row, "scs")
            clarabel_ref_cos = _format_reference_grad_cos(row, "clarabel")
        else:
            ws_saving = "missing"
            wu_saving = "missing"
            wu_vs_cxl = "missing"
            cpu_vs_cxl = "missing"
            mem_vs_cxl = "missing"
            loss_rel = "missing"
            grad_cos = "missing"
            scs_ref_cos = "missing"
            clarabel_ref_cos = "missing"

        print(
            f"{row['problem_type']:<4} "
            f"{row['solver']:<9} "
            f"{row['matrix_format']:<6} "
            f"{row['data_mode']:<6} "
            f"{row['size']:<8} "
            f"{ws_saving:>11} "
            f"{wu_saving:>11} "
            f"{wu_vs_cxl:>14} "
            f"{cpu_vs_cxl:>14} "
            f"{mem_vs_cxl:>14} "
            f"{loss_rel:>12} "
            f"{grad_cos:>17} "
            f"{scs_ref_cos:>17} "
            f"{clarabel_ref_cos:>17}"
        )


def _comparison_cxl_metrics(row: dict) -> dict:
    if np.isfinite(row["cvxpylayers_forward_time"]) and np.isfinite(row["cvxpylayers_backward_time"]):
        return {
            "kind": "inline",
            "solver": None,
            "total_time": row["cvxpylayers_forward_time"] + row["cvxpylayers_backward_time"],
            "mean_cores": row["cvxpylayers_mean_cores"],
            "memory_delta_mb": row["cvxpylayers_system_memory_peak_delta_mb"],
            "loss_rel": row["cvxpylayers_loss_rel"],
        }

    solver = row["solver"].lower()
    if solver in REFERENCE_SOLVERS:
        prefix = f"cvxpylayers_{solver}_reference"
        if row.get(f"{prefix}_loaded", False):
            return {
                "kind": "reference",
                "solver": solver,
                "total_time": row[f"{prefix}_forward_time"] + row[f"{prefix}_backward_time"],
                "mean_cores": row.get(f"{prefix}_mean_cores", np.nan),
                "memory_delta_mb": row.get(f"{prefix}_system_memory_peak_delta_mb", np.nan),
                "loss_rel": row[f"{prefix}_loss_rel"],
            }

    return {
        "kind": None,
        "solver": None,
        "total_time": np.nan,
        "mean_cores": np.nan,
        "memory_delta_mb": np.nan,
        "loss_rel": np.nan,
    }


def _format_comparison_grad_cos(row: dict, kind: str | None, solver: str | None) -> str:
    if kind == "inline":
        return _format_grad_cos(row)
    if kind == "reference" and solver is not None:
        return _format_reference_grad_cos(row, solver)
    return "-"


def _format_grad_cos(row: dict) -> str:
    values = [
        row["cvxpylayers_grad_cos_q"],
        row["cvxpylayers_grad_cos_h"],
        row["cvxpylayers_grad_cos_b"],
    ]
    if not all(np.isfinite(value) for value in values):
        return "-"
    return "/".join(f"{value:.3f}" for value in values)


def _format_reference_grad_cos(row: dict, solver: str) -> str:
    prefix = f"cvxpylayers_{solver}_reference"
    values = [
        row[f"{prefix}_grad_cos_q"],
        row[f"{prefix}_grad_cos_h"],
        row[f"{prefix}_grad_cos_b"],
    ]
    if not all(np.isfinite(value) for value in values):
        return "-"
    return "/".join(f"{value:.3f}" for value in values)


def _format_percent(value: float) -> str:
    if not np.isfinite(value):
        return "-"
    return f"{value:+.1f}%"


def _format_scientific(value: float) -> str:
    if not np.isfinite(value):
        return "-"
    return f"{value:.2e}"


def _round_row(row: dict) -> dict:
    rounded = {}
    for key, value in row.items():
        if isinstance(value, float):
            rounded[key] = round(value, ROUND_DIGITS) if np.isfinite(value) else value
        else:
            rounded[key] = value
    return rounded


def _shorten_key(key: str) -> str:
    if key in KEY_ALIASES:
        return KEY_ALIASES[key]
    parts = key.split("_")
    if len(parts) >= 2 and "_".join(parts[:2]) in PREFIX_ALIASES:
        prefix = PREFIX_ALIASES["_".join(parts[:2])]
        rest = "_".join(parts[2:])
        return f"{prefix}_{_shorten_key(rest)}"
    if parts[0] in PREFIX_ALIASES:
        prefix = PREFIX_ALIASES[parts[0]]
        rest = "_".join(parts[1:])
        return f"{prefix}_{_shorten_key(rest)}"
    return KEY_ALIASES.get(key, key)


def _shorten_row(row: dict) -> dict:
    return {_shorten_key(key): value for key, value in row.items()}


def main():
    rows = load_summaries()
    write_csv(rows)
    print_time_saving_summary(rows)


if __name__ == "__main__":
    main()
