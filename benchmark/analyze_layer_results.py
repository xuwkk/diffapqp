"""Create a CSV summary from saved Layer benchmark results."""

from __future__ import annotations

import csv
import itertools
import pathlib
import sys

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmark.experiments_layer import LAYER_EXPERIMENT_GROUPS


RESULTS_DIR = pathlib.Path("benchmark/results/layer")
REFERENCE_DIR = pathlib.Path("benchmark/results/references")
CSV_PATH = RESULTS_DIR / "layer_summary.csv"
MODES = ("cold", "warm_only", "warm_update")
ROUND_DIGITS = 6
KEY_ALIASES = {
    "problem_type": "prob",
    "matrix_format": "mat",
    "data_mode": "data",
    "reduced_kkt": "rkkt",
    "regularization_eps": "reg",
    "adjoint_mode": "adj",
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
    "solution_max_error": "sol_max_err",
    "solution_rel": "sol_rel",
    "loss_rel": "loss_rel",
    "loss_abs": "loss_abs",
    "grad_cos_q": "grad_q",
    "grad_cos_h": "grad_h",
    "grad_cos_b": "grad_b",
    "cvxpylayers_reference_pair_grad_cos_q": "cxl_scs_cla_q",
    "cvxpylayers_reference_pair_grad_cos_h": "cxl_scs_cla_h",
    "cvxpylayers_reference_pair_grad_cos_b": "cxl_scs_cla_b",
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


def _cosine_similarity(candidate, reference):
    candidate_flat = np.asarray(candidate).reshape(-1)
    reference_flat = np.asarray(reference).reshape(-1)
    denom = float(np.linalg.norm(candidate_flat) * np.linalg.norm(reference_flat))
    if denom == 0.0:
        return np.nan
    return float(np.dot(candidate_flat, reference_flat) / denom)


def _format_float_for_path(value: float) -> str:
    if value == 0:
        return "0"
    if float(value).is_integer():
        return str(int(value))
    return f"{value:g}".replace("+", "").replace(".", "p")


def _parse_layer_result_name(path: pathlib.Path) -> dict:
    """Parse layer_{problem}_{solver}_{matrix}_{data}_{size}[_rkkt][_reg...].npz."""
    parts = path.stem.split("_")
    if len(parts) < 6 or parts[0] != "layer":
        return {
            "problem_type": "unknown",
            "solver": "unknown",
            "matrix_format": "unknown",
            "data_mode": "unknown",
            "size": "unknown",
            "reduced_kkt": False,
            "regularization_eps": 0.0,
            "adjoint_mode": "auto",
        }

    extras = parts[6:]
    regularization_eps = 0.0
    adjoint_mode = "auto"
    for item in extras:
        if item.startswith("reg"):
            regularization_eps = _parse_reg_token(item[3:])
        elif item != "rkkt":
            adjoint_mode = item

    return {
        "problem_type": parts[1],
        "solver": parts[2],
        "matrix_format": parts[3],
        "data_mode": parts[4],
        "size": parts[5],
        "reduced_kkt": "rkkt" in extras,
        "regularization_eps": regularization_eps,
        "adjoint_mode": adjoint_mode,
    }


def _parse_reg_token(token: str) -> float:
    if token == "":
        return 0.0
    return float(token.replace("p", "."))


def _short_data_mode(data_mode: str) -> str:
    return "well" if data_mode == "well_conditioned" else data_mode


def _layer_result_stem(
    problem_type: str,
    solver: str,
    matrix_format: str,
    data_mode: str,
    size: str,
    reduced_kkt: bool,
    regularization_eps: float,
    adjoint_mode: str,
) -> str:
    parts = [
        "layer",
        problem_type,
        solver.lower(),
        matrix_format,
        _short_data_mode(data_mode),
        size,
    ]
    if reduced_kkt:
        parts.append("rkkt")
    if regularization_eps != 0.0:
        parts.append(f"reg{_format_float_for_path(regularization_eps)}")
    if adjoint_mode not in (None, "auto"):
        parts.append(str(adjoint_mode))
    return "_".join(parts)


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
        cold_forward = modes.get("cold", {}).get("forward_time", np.nan)
        row = {
            "status": "success",
            "file": path.name,
            **_parse_layer_result_name(path),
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

        row["best_mode"] = _best_mode(row)
        _add_cvxpylayers_fields(row, data)
        row.update(_reference_metrics_from_data(data))
        return row


def _add_cvxpylayers_fields(row: dict, data) -> None:
    if "cvxpylayers_forward_time" in data:
        row.update(
            {
                "cvxpylayers_forward_time": float(_scalar(data["cvxpylayers_forward_time"])),
                "cvxpylayers_backward_time": float(_scalar(data["cvxpylayers_backward_time"])),
                "cvxpylayers_mean_cores": float(_scalar(data["cvxpylayers_effective_cores_mean"])),
                "cvxpylayers_peak_cores": float(_scalar(data["cvxpylayers_effective_cores_peak"])),
                "cvxpylayers_system_memory_peak_mb": float(
                    _scalar(data["cvxpylayers_system_memory_peak_mb"])
                ),
                "cvxpylayers_system_memory_peak_delta_mb": float(
                    _scalar(data["cvxpylayers_system_memory_peak_delta_mb"])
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
        row.update(_empty_cvxpylayers_metrics())


def _best_mode(row: dict) -> str:
    values = {
        "CS": row.get("cold_forward_time", np.nan),
        "WS": row.get("warm_only_forward_time", np.nan),
        "WU": row.get("warm_update_forward_time", np.nan),
    }
    finite = {key: value for key, value in values.items() if np.isfinite(value)}
    if not finite:
        return "-"
    return min(finite, key=finite.get)


def _empty_cvxpylayers_metrics() -> dict:
    return {
        "cvxpylayers_forward_time": np.nan,
        "cvxpylayers_backward_time": np.nan,
        "cvxpylayers_mean_cores": np.nan,
        "cvxpylayers_peak_cores": np.nan,
        "cvxpylayers_system_memory_peak_mb": np.nan,
        "cvxpylayers_system_memory_peak_delta_mb": np.nan,
        "cvxpylayers_loss_rel": np.nan,
        "cvxpylayers_loss_abs": np.nan,
        "cvxpylayers_solution_rel": np.nan,
        "cvxpylayers_solution_max_error": np.nan,
        "cvxpylayers_grad_cos_q": np.nan,
        "cvxpylayers_grad_cos_h": np.nan,
        "cvxpylayers_grad_cos_b": np.nan,
    }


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
    row["best_mode"] = "-"
    row.update(_empty_cvxpylayers_metrics())
    row.update(_empty_reference_metrics())
    row.update(_empty_reference_pair_metrics())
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


def _reference_pair_metrics(row: dict) -> dict:
    paths = {
        solver: REFERENCE_DIR
        / f"{_reference_stem(row['problem_type'], row['matrix_format'], row['data_mode'], row['size'], solver)}.npz"
        for solver in REFERENCE_SOLVERS
    }
    if not all(path.exists() for path in paths.values()):
        return _empty_reference_pair_metrics()

    try:
        with np.load(paths["scs"], allow_pickle=False) as scs_data, np.load(
            paths["clarabel"], allow_pickle=False
        ) as clarabel_data:
            return {
                "cvxpylayers_reference_pair_grad_cos_q": _cosine_similarity(
                    scs_data["q_grad"], clarabel_data["q_grad"]
                ),
                "cvxpylayers_reference_pair_grad_cos_h": _cosine_similarity(
                    scs_data["h_grad"], clarabel_data["h_grad"]
                ),
                "cvxpylayers_reference_pair_grad_cos_b": _cosine_similarity(
                    scs_data["b_grad"], clarabel_data["b_grad"]
                ),
            }
    except (KeyError, OSError, ValueError):
        return _empty_reference_pair_metrics()


def _reference_stem(
    problem_type: str,
    matrix_format: str,
    data_mode: str,
    size: str,
    solver: str,
) -> str:
    return "_".join(
        [
            "ref",
            problem_type,
            matrix_format,
            _short_data_mode(data_mode),
            size,
            solver,
        ]
    )


def _empty_reference_pair_metrics() -> dict:
    return {
        "cvxpylayers_reference_pair_grad_cos_q": np.nan,
        "cvxpylayers_reference_pair_grad_cos_h": np.nan,
        "cvxpylayers_reference_pair_grad_cos_b": np.nan,
    }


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


def _expected_rows_by_file_for_sizes(sizes: list[str]) -> dict[str, dict]:
    expected_rows = {}
    for size in sizes:
        for group_name, grid in LAYER_EXPERIMENT_GROUPS.items():
            keys = list(grid.keys())
            for combo in itertools.product(*(grid[key] for key in keys)):
                config = dict(zip(keys, combo))
                stem = _layer_result_stem(
                    problem_type=config["problem_type"],
                    solver=config["solver"],
                    matrix_format=config["matrix_format"],
                    data_mode=config["data_mode"],
                    size=size,
                    reduced_kkt=bool(config["reduced_kkt"]),
                    regularization_eps=float(config["regularization_eps"]),
                    adjoint_mode=str(config["adjoint_mode"]),
                )
                file_name = f"{stem}.npz"
                expected_rows[file_name] = {
                    "status": "missing",
                    "file": file_name,
                    "problem_type": config["problem_type"],
                    "solver": config["solver"].lower(),
                    "matrix_format": config["matrix_format"],
                    "data_mode": _short_data_mode(config["data_mode"]),
                    "size": size,
                    "reduced_kkt": bool(config["reduced_kkt"]),
                    "regularization_eps": float(config["regularization_eps"]),
                    "adjoint_mode": str(config["adjoint_mode"]),
                    "group": group_name,
                    **_empty_metrics(),
                }
    return expected_rows


def _missing_rows_from_expected(existing_files: set[str], expected_rows: dict[str, dict]) -> list[dict]:
    missing_rows = []
    for file_name, row in expected_rows.items():
        if file_name not in existing_files:
            missing_rows.append(dict(row))
    return missing_rows


def load_summaries() -> list[dict]:
    paths = sorted(RESULTS_DIR.glob("layer_*.npz"))
    all_rows = [summarize_file(path) for path in paths]
    sizes = sorted({row["size"] for row in all_rows if row["size"] != "unknown"})
    expected_rows = _expected_rows_by_file_for_sizes(sizes)

    rows = []
    for row in all_rows:
        expected = expected_rows.get(row["file"])
        if expected is None:
            continue
        row["group"] = expected["group"]
        rows.append(row)

    existing_files = {row["file"] for row in rows}
    rows.extend(_missing_rows_from_expected(existing_files, expected_rows))
    for row in rows:
        row.update(_reference_pair_metrics(row))
    rows.sort(
        key=lambda row: (
            row["problem_type"],
            row["solver"],
            row["matrix_format"],
            row["data_mode"],
            row["size"],
            row["reduced_kkt"],
            row["regularization_eps"],
            row["adjoint_mode"],
            row["status"],
        )
    )
    return rows


def write_csv(rows: list[dict]):
    if not rows:
        print(f"No layer_*.npz files found in {RESULTS_DIR}")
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

    print("\nLayer time/resource/accuracy summary")
    print(
        "Definitions: CS/WS/WU are Layer modes; WU vs CXL uses end-to-end "
        "forward+backward time."
    )
    print(
        "CXL uses inline cvxpylayers when present, otherwise the saved reference matching the row solver."
    )
    row_fmt = (
        "{prob:<4} {solver:<8} {mat:<3} {data:<6} {size:<4} {kkt:<1} "
        "{adj:<4} {reg:>5} {best:>4} {wu_fwd:>6} {wu_bwd:>6} {cxl_fwd:>6} "
        "{cxl_bwd:>6} {wu_cxl:>7} {cpu_cxl:>7} {mem_cxl:>7} "
        "{loss:>7} {sol:>7} {scs_grad:>14} {cla_grad:>14} {ref_pair:>14}"
    )
    print(
        row_fmt.format(
            prob="prob",
            solver="solver",
            mat="mat",
            data="data",
            size="size",
            kkt="k",
            adj="adj",
            reg="reg",
            best="best",
            wu_fwd="WUfwd",
            wu_bwd="WUbwd",
            cxl_fwd="CXfwd",
            cxl_bwd="CXbwd",
            wu_cxl="WU/CXL",
            cpu_cxl="CPU/CXL",
            mem_cxl="Mem/CXL",
            loss="loss",
            sol="sol",
            scs_grad="scs ref",
            cla_grad="cla ref",
            ref_pair="scs~cla",
        )
    )
    print("-" * 155)
    for row in rows:
        if row["status"] == "success":
            wu_forward = _format_time(row["warm_update_forward_time"])
            wu_backward = _format_time(row["warm_update_backward_time"])
            cxl = _comparison_cxl_metrics(row)
            cxl_forward = _format_time(cxl["forward_time"])
            cxl_backward = _format_time(cxl["backward_time"])
            wu_total = row["warm_update_forward_time"] + row["warm_update_backward_time"]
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
            sol_rel = _format_scientific(cxl["solution_rel"])
            scs_ref_cos = _format_reference_grad_cos(row, "scs")
            clarabel_ref_cos = _format_reference_grad_cos(row, "clarabel")
            reference_pair_cos = _format_reference_pair_grad_cos(row)
            best_mode = row["best_mode"]
        else:
            wu_forward = "miss"
            wu_backward = "miss"
            cxl_forward = "miss"
            cxl_backward = "miss"
            wu_vs_cxl = "miss"
            cpu_vs_cxl = "miss"
            mem_vs_cxl = "miss"
            loss_rel = "miss"
            sol_rel = "miss"
            scs_ref_cos = "miss"
            clarabel_ref_cos = "miss"
            reference_pair_cos = _format_reference_pair_grad_cos(row)
            best_mode = "miss"

        print(
            row_fmt.format(
                prob=row["problem_type"],
                solver=_short_solver(row["solver"]),
                mat=_short_matrix_format(row["matrix_format"]),
                data=row["data_mode"],
                size=_short_size(row["size"]),
                kkt=_format_bool(row["reduced_kkt"]),
                adj=_short_adjoint_mode(row["adjoint_mode"]),
                reg=_format_regularization(row["regularization_eps"]),
                best=best_mode,
                wu_fwd=wu_forward,
                wu_bwd=wu_backward,
                cxl_fwd=cxl_forward,
                cxl_bwd=cxl_backward,
                wu_cxl=wu_vs_cxl,
                cpu_cxl=cpu_vs_cxl,
                mem_cxl=mem_vs_cxl,
                loss=loss_rel,
                sol=sol_rel,
                scs_grad=scs_ref_cos,
                cla_grad=clarabel_ref_cos,
                ref_pair=reference_pair_cos,
            )
        )


def _comparison_cxl_metrics(row: dict) -> dict:
    if np.isfinite(row["cvxpylayers_forward_time"]) and np.isfinite(row["cvxpylayers_backward_time"]):
        return {
            "kind": "inline",
            "solver": None,
            "forward_time": row["cvxpylayers_forward_time"],
            "backward_time": row["cvxpylayers_backward_time"],
            "total_time": row["cvxpylayers_forward_time"] + row["cvxpylayers_backward_time"],
            "mean_cores": row["cvxpylayers_mean_cores"],
            "memory_delta_mb": row["cvxpylayers_system_memory_peak_delta_mb"],
            "loss_rel": row["cvxpylayers_loss_rel"],
            "solution_rel": row["cvxpylayers_solution_rel"],
        }

    solver = row["solver"].lower()
    if solver in REFERENCE_SOLVERS:
        prefix = f"cvxpylayers_{solver}_reference"
        if row.get(f"{prefix}_loaded", False):
            return {
                "kind": "reference",
                "solver": solver,
                "forward_time": row[f"{prefix}_forward_time"],
                "backward_time": row[f"{prefix}_backward_time"],
                "total_time": row[f"{prefix}_forward_time"] + row[f"{prefix}_backward_time"],
                "mean_cores": row.get(f"{prefix}_mean_cores", np.nan),
                "memory_delta_mb": row.get(f"{prefix}_system_memory_peak_delta_mb", np.nan),
                "loss_rel": row[f"{prefix}_loss_rel"],
                "solution_rel": row[f"{prefix}_solution_rel"],
            }

    return {
        "kind": None,
        "solver": None,
        "forward_time": np.nan,
        "backward_time": np.nan,
        "total_time": np.nan,
        "mean_cores": np.nan,
        "memory_delta_mb": np.nan,
        "loss_rel": np.nan,
        "solution_rel": np.nan,
    }


def _format_bool(value: bool) -> str:
    return "Y" if bool(value) else "N"


def _format_regularization(value: float) -> str:
    if not np.isfinite(value):
        return "-"
    return f"{value:g}"


def _short_solver(value: str) -> str:
    return str(value)[:8]


def _short_matrix_format(value: str) -> str:
    return "sp" if value == "sparse" else "den"


def _short_size(value: str) -> str:
    return {"xsmall": "xs", "small": "s", "medium": "m", "large": "l"}.get(value, value)


def _short_adjoint_mode(value: str) -> str:
    return {
        "auto": "auto",
        "spsolve": "sp",
        "lsqr": "lsqr",
        "minres": "mr",
    }.get(str(value), str(value))


def _format_reference_grad_cos(row: dict, solver: str) -> str:
    prefix = f"cvxpylayers_{solver}_reference"
    values = [
        row[f"{prefix}_grad_cos_q"],
        row[f"{prefix}_grad_cos_h"],
        row[f"{prefix}_grad_cos_b"],
    ]
    if not all(np.isfinite(value) for value in values):
        return "-"
    return "/".join(f"{value:.2f}" for value in values)


def _format_reference_pair_grad_cos(row: dict) -> str:
    values = [
        row["cvxpylayers_reference_pair_grad_cos_q"],
        row["cvxpylayers_reference_pair_grad_cos_h"],
        row["cvxpylayers_reference_pair_grad_cos_b"],
    ]
    if not all(np.isfinite(value) for value in values):
        return "-"
    return "/".join(f"{value:.2f}" for value in values)


def _format_percent(value: float) -> str:
    if not np.isfinite(value):
        return "-"
    return f"{value:+.1f}%"


def _format_time(value: float) -> str:
    if not np.isfinite(value):
        return "-"
    return f"{value:.2f}"


def _format_scientific(value: float) -> str:
    if not np.isfinite(value):
        return "-"
    return f"{value:.1e}"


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
