"""Create a CSV summary from saved cvxpylayers reference results."""

from __future__ import annotations

import csv
import itertools
import pathlib
import sys

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmark.experiments_cvxpylayers_references import REFERENCE_EXPERIMENT_GRID


RESULTS_DIR = pathlib.Path("benchmark/results/references")
CSV_PATH = RESULTS_DIR / "reference_summary.csv"
ROUND_DIGITS = 6


def _scalar(data, key, default=np.nan):
    if key not in data:
        return default
    arr = np.asarray(data[key])
    if arr.size == 0:
        return default
    return arr.reshape(-1)[0].item()


def _short_data_mode(data_mode: str) -> str:
    return "well" if data_mode == "well_conditioned" else str(data_mode)


def _reference_stem(problem_type: str, solver: str, matrix_format: str, data_mode: str, size: str) -> str:
    return "_".join(
        [
            "ref",
            problem_type.lower(),
            matrix_format,
            _short_data_mode(data_mode),
            size,
            solver.lower(),
        ]
    )


def _parse_reference_name(path: pathlib.Path) -> dict:
    """Parse ref_{problem}_{matrix}_{data}_{size}_{solver}.npz."""
    parts = path.stem.split("_")
    if len(parts) != 6 or parts[0] != "ref":
        return {
            "problem_type": "unknown",
            "solver": "unknown",
            "matrix_format": "unknown",
            "data_mode": "unknown",
            "size": "unknown",
        }
    return {
        "problem_type": parts[1],
        "matrix_format": parts[2],
        "data_mode": parts[3],
        "size": parts[4],
        "solver": parts[5],
    }


def _norm(data, key):
    if key not in data:
        return np.nan
    return float(np.linalg.norm(np.asarray(data[key])))


def summarize_file(path: pathlib.Path) -> dict:
    with np.load(path, allow_pickle=False) as data:
        loss = np.asarray(data["loss"]) if "loss" in data else np.array([])
        row = {
            "status": "success",
            "file": path.name,
            "group": "",
            **_parse_reference_name(path),
            "problem_type": str(_scalar(data, "problem_type", _parse_reference_name(path)["problem_type"])),
            "solver": str(_scalar(data, "reference_solver", _parse_reference_name(path)["solver"])).lower(),
            "matrix_format": str(_scalar(data, "matrix_format", _parse_reference_name(path)["matrix_format"])),
            "data_mode": _short_data_mode(str(_scalar(data, "data_mode", _parse_reference_name(path)["data_mode"]))),
            "size": str(_scalar(data, "size", _parse_reference_name(path)["size"])),
            "samples": int(_scalar(data, "samples", 0)),
            "n_cores": int(_scalar(data, "n_cores", 0)),
            "forward_time": float(_scalar(data, "forward_time")),
            "backward_time": float(_scalar(data, "backward_time")),
            "total_time": float(_scalar(data, "forward_time")) + float(_scalar(data, "backward_time")),
            "mean_cores": float(_scalar(data, "effective_cores_mean")),
            "peak_cores": float(_scalar(data, "effective_cores_peak")),
            "system_memory_peak_mb": float(_scalar(data, "system_memory_peak_mb")),
            "system_memory_peak_delta_mb": float(_scalar(data, "system_memory_peak_delta_mb")),
            "system_memory_peak_delta_gb": float(_scalar(data, "system_memory_peak_delta_mb")) / 1024.0,
            "loss_mean": float(np.mean(loss)) if loss.size else np.nan,
            "loss_std": float(np.std(loss)) if loss.size else np.nan,
            "solution_norm": _norm(data, "solution"),
            "q_grad_norm": _norm(data, "q_grad"),
            "h_grad_norm": _norm(data, "h_grad"),
            "b_grad_norm": _norm(data, "b_grad"),
        }
        return row


def _empty_metrics() -> dict:
    return {
        "samples": np.nan,
        "n_cores": np.nan,
        "forward_time": np.nan,
        "backward_time": np.nan,
        "total_time": np.nan,
        "mean_cores": np.nan,
        "peak_cores": np.nan,
        "system_memory_peak_mb": np.nan,
        "system_memory_peak_delta_mb": np.nan,
        "system_memory_peak_delta_gb": np.nan,
        "loss_mean": np.nan,
        "loss_std": np.nan,
        "solution_norm": np.nan,
        "q_grad_norm": np.nan,
        "h_grad_norm": np.nan,
        "b_grad_norm": np.nan,
    }


def _expected_rows_for_sizes(existing_rows: list[dict]) -> list[dict]:
    sizes = sorted({row["size"] for row in existing_rows if row["size"] != "unknown"})
    if not sizes:
        return []

    existing_files = {row["file"] for row in existing_rows}
    missing_rows = []
    for size in sizes:
        for group_name, grid in REFERENCE_EXPERIMENT_GRID.items():
            keys = list(grid.keys())
            for combo in itertools.product(*(grid[key] for key in keys)):
                config = dict(zip(keys, combo))
                stem = _reference_stem(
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
    rows = [summarize_file(path) for path in sorted(RESULTS_DIR.glob("ref_*.npz"))]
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


def _round_row(row: dict) -> dict:
    rounded = {}
    for key, value in row.items():
        if isinstance(value, float):
            rounded[key] = round(value, ROUND_DIGITS) if np.isfinite(value) else value
        else:
            rounded[key] = value
    return rounded


def write_csv(rows: list[dict]) -> None:
    if not rows:
        print(f"No ref_*.npz files found in {RESULTS_DIR}")
        return

    CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    output_rows = [_round_row(row) for row in rows]
    fieldnames = list(output_rows[0].keys())
    with CSV_PATH.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(output_rows)
    print(f"Wrote {len(rows)} rows to {CSV_PATH}")


def print_summary(rows: list[dict]) -> None:
    if not rows:
        return

    print("\ncvxpylayers reference summary")
    row_fmt = (
        "{prob:<4} {solver:<8} {mat:<3} {data:<6} {size:<4} {status:<7} "
        "{fwd:>7} {bwd:>7} {total:>7} {cores:>7} {mem:>8} {loss:>10}"
    )
    print(
        row_fmt.format(
            prob="prob",
            solver="solver",
            mat="mat",
            data="data",
            size="size",
            status="status",
            fwd="fwd",
            bwd="bwd",
            total="total",
            cores="cores",
            mem="memGB",
            loss="loss_mean",
        )
    )
    print("-" * 91)
    for row in rows:
        print(
            row_fmt.format(
                prob=row["problem_type"],
                solver=str(row["solver"])[:8],
                mat="sp" if row["matrix_format"] == "sparse" else "den",
                data=row["data_mode"],
                size={"xsmall": "xs", "small": "s", "medium": "m", "large": "l"}.get(
                    row["size"],
                    row["size"],
                ),
                status=row["status"],
                fwd=_format_float(row["forward_time"]),
                bwd=_format_float(row["backward_time"]),
                total=_format_float(row["total_time"]),
                cores=_format_float(row["mean_cores"]),
                mem=_format_float(row["system_memory_peak_delta_gb"]),
                loss=_format_scientific(row["loss_mean"]),
            )
        )


def _format_float(value: float) -> str:
    if not np.isfinite(value):
        return "miss"
    return f"{value:.2f}"


def _format_scientific(value: float) -> str:
    if not np.isfinite(value):
        return "miss"
    return f"{value:.2e}"


def main():
    rows = load_summaries()
    write_csv(rows)
    print_summary(rows)


if __name__ == "__main__":
    main()
