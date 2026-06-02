"""
Experiment-sweep driver for benchmark_value_layer.py.

Expands predefined solver/problem/data grids and runs the single-configuration
ValueFuncLayer benchmark for each selected configuration.
"""

from __future__ import annotations

import argparse
import pathlib
import subprocess
import sys
import time

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

VALUE_LAYER_EXPERIMENT_GROUPS = {
    # "qp_group_1": {
    #     "problem_type": ["qp"],
    #     "solver": ["OSQP", "QPALM", "PROXQP", "GUROBI", "SCS", "CLARABEL"],
    #     "matrix_format": ["dense", "sparse"],
    #     "data_mode": ["well_conditioned", "random"],
    # },
    "lp_group_1": {
        "problem_type": ["lp"],
        "solver": ["OSQP", "QPALM", "PROXQP", "GUROBI", "SCS", "CLARABEL"],
        "matrix_format": ["dense", "sparse"],
        "data_mode": ["well_conditioned", "random"],
    },
}


def _build_experiment_plan(base_args: dict) -> dict[str, list[dict]]:
    from benchmark.benchmark_common import expand_experiment_group

    return {
        group_name: expand_experiment_group(group_name, base_args, grid)
        for group_name, grid in VALUE_LAYER_EXPERIMENT_GROUPS.items()
    }


def _shared_results_dir(results_root: pathlib.Path, args) -> pathlib.Path:
    from benchmark.benchmark_common import shared_experiment_results_dir

    return shared_experiment_results_dir(results_root, args.size, args.samples, args.noise, args.seed, "value_layer")


def _describe_experiment(exp: dict) -> str:
    return (
        f"group={exp['group']} solver={exp['solver']} problem={exp['problem_type']} "
        f"format={exp['matrix_format']} data={exp['data_mode']}"
    )


def _command_for_experiment(exp: dict, results_dir: pathlib.Path) -> list[str]:
    command = [
        sys.executable,
        str(REPO_ROOT / "benchmark" / "benchmark_value_layer.py"),
        "--solver",
        str(exp["solver"]),
        "--samples",
        str(exp["samples"]),
        "--n-cores",
        str(exp["n_cores"]),
        "--size",
        str(exp["size"]),
        "--noise",
        str(exp["noise"]),
        "--seed",
        str(exp["seed"]),
        "--results-dir",
        str(results_dir),
        "--matrix-format",
        str(exp["matrix_format"]),
        "--problem-type",
        str(exp["problem_type"]),
        "--data-mode",
        str(exp["data_mode"]),
        "--reference-dir",
        str(exp["reference_dir"]),
    ]
    if exp["verbose"]:
        command.append("--verbose")
    if exp["save_results"]:
        command.append("--save-results")
    if exp["use_cvxpylayers_references"]:
        command.append("--use-cvxpylayers-references")
    return command


def _run_subprocess_sweep(experiments, results_dir: pathlib.Path, sleep_seconds: float) -> None:
    print(f"Results directory: {results_dir}")
    n_pass = 0
    n_fail = 0
    for idx, exp in enumerate(experiments, start=1):
        experiment_label = _describe_experiment(exp)
        command = _command_for_experiment(exp, results_dir)

        print("\n" + "#" * 90)
        print(f"Running experiment {idx}/{len(experiments)}: {experiment_label}")
        print("#" * 90)
        print(" ".join(command))
        try:
            subprocess.run(command, cwd=REPO_ROOT, check=True)
            n_pass += 1
        except subprocess.CalledProcessError as exc:
            n_fail += 1
            print(f"[ERROR] {experiment_label} failed: returncode={exc.returncode}")

        if idx < len(experiments) and sleep_seconds > 0:
            print(f"Sleeping {sleep_seconds:.1f}s before the next experiment...")
            time.sleep(sleep_seconds)

    print("\n" + "=" * 90)
    print(f"Sweep complete | pass={n_pass} fail={n_fail} | results={results_dir}")
    print("=" * 90)


def main():
    from benchmark.benchmark_common import add_common_runtime_args
    from benchmark.benchmark_common import add_cvxpylayers_reference_args
    from benchmark.benchmark_common import add_sweep_args
    from benchmark.benchmark_common import print_experiment_plan
    from benchmark.benchmark_common import print_shared_experiment_args
    from benchmark.benchmark_value_layer import make_value_layer_benchmark_parser
    
    # Experiment CLI parser
    parser = argparse.ArgumentParser(description="Run all ValueFuncLayer benchmark sweeps.")
    add_common_runtime_args(parser)
    add_sweep_args(parser)
    add_cvxpylayers_reference_args(parser)
    args = parser.parse_args()
    
    # Load the default parser
    base_args = vars(make_value_layer_benchmark_parser().parse_args([]))
    
    # Update the base arguments with the CLI arguments
    base_args.update(vars(args))

    plan = _build_experiment_plan(base_args)
    experiments = [exp for group_exps in plan.values() for exp in group_exps]
    results_dir = _shared_results_dir(pathlib.Path(args.results_dir), args)

    print_shared_experiment_args(base_args, results_dir)
    print_experiment_plan(experiments, _describe_experiment)

    if args.dry_run:
        return

    _run_subprocess_sweep(experiments, results_dir, args.sleep_seconds)


if __name__ == "__main__":
    main()
