"""
Single-configuration benchmark for ValueFuncLayer.

Measures cold, warm-start, update, and warm-start+update modes on base and
perturbed APQP/APLP batches. Optionally compares against cvxpylayers for
supported solvers.
"""

from __future__ import annotations

import argparse
import pathlib
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lapso.diffapqp.value_layer import ValueFuncLayer
from benchmark.benchmark_common import (
    _save_benchmark_results,
    add_common_benchmark_args,
    add_cvxpylayers_reference_args,
    apply_problem_size,
    compare_with_cvxpylayers_references,
    default_benchmark_modes,
    load_cvxpylayers_references,
    prepare_benchmark_inputs,
    print_benchmark_rows,
    print_benchmark_dataset_shapes,
    print_benchmark_problem_setup,
    process_layer_mode_result,
    make_benchmark_row,
    run_base_then_perturbed_streams,
    run_objective_cvxpylayers_comparison,
    supports_cvxpylayers_comparison,
)


def _make_value_layer_forward_adapter(warm_start, update, solver, solver_args):
    # Translate the shared benchmark callback signature into ValueFuncLayer's forward API.
    def forward_adapter(layer, batch_param, batch_sample_idx, verbose):
        value_batch, primal_dict, _, _, _, time_batch = layer(
            param_dict=batch_param,
            idx_list=batch_sample_idx,
            warm_start=warm_start,
            update=update,
            solver=solver,
            solver_args=solver_args,
            verbose=verbose,
        )
        return {
            "value_batch": value_batch,
            "primal_dict": primal_dict,
            "time_batch": time_batch,
        }

    return forward_adapter


def _value_layer_loss_and_solution(forward_payload, batch_param):
    del batch_param
    value_batch = forward_payload["value_batch"]
    # The synthetic benchmark problem has one decision variable.
    solution = next(iter(forward_payload["primal_dict"].values()))
    loss = value_batch.mean()
    return value_batch, loss, solution, forward_payload["time_batch"]


def run_benchmark_value_layer(args):
    batch_size = args.samples

    print("\n" + "=" * 95)
    print(
        f"ValueFuncLayer multi-batch benchmark"
        f"| noise={args.noise} | solver={args.solver.upper()} "
        f"| samples={batch_size} | n_cores={args.n_cores}"
    )
    print("=" * 95)
    prepared = prepare_benchmark_inputs(args)

    prob = prepared["prob"]
    A = prepared["A"]
    G = prepared["G"]
    P_matrix = prepared["P_matrix"]
    base_data = prepared["base_data"]
    pert_data = prepared["pert_data"]
    solver_name = prepared["solver_name"]
    shared_solver_args = prepared["solver_args"]

    print_benchmark_problem_setup(
        problem_type=args.problem_type,
        P_matrix=P_matrix,
        A=A,
        G=G,
        matrix_format=args.matrix_format,
        data_mode=args.data_mode,
    )
    print_benchmark_dataset_shapes(
        prepared["q_base"],
        prepared["q_pert"],
        prepared["h_base"],
        prepared["h_pert"],
        prepared["b_base"],
        prepared["b_pert"],
    )

    modes = default_benchmark_modes()
    cvxpylayers_trigger = supports_cvxpylayers_comparison(solver_name)

    # Printed/saved timing table, one row per benchmark mode.
    rows = []
    # Full per-mode outputs used for cold-baseline checks and optional saving.
    mode_results = {}
    # Running baseline/best-result state for comparing warm/update modes.
    state = {}
    # Optional cvxpylayers comparison summary, populated only for supported solvers.
    cvxpylayers_summary = None
    cvxpylayers_reference_summaries = None

    for mode_name, warm, update in modes:
        print("-" * 60)
        print(f"...Running mode={mode_name}...")

        # Use a fresh layer per mode so warm-start/update state does not leak
        # across benchmark settings.
        layer = ValueFuncLayer(prob, max_n_cores=max(1, args.n_cores))
        forward_adapter = _make_value_layer_forward_adapter(
            warm_start=warm,
            update=update,
            solver=solver_name,
            solver_args=shared_solver_args,
        )

        result = run_base_then_perturbed_streams(
            layer=layer,
            base_data=base_data,
            pert_data=pert_data,
            batch_size=batch_size,
            forward_adapter=forward_adapter,
            loss_and_solution_builder=_value_layer_loss_and_solution,
            verbose=args.verbose,
        )

        # The first mode initializes the cold baseline on the perturbed system.
        state = process_layer_mode_result(mode_name, result, state)
        mode_results[mode_name] = result
        rows.append(make_benchmark_row(mode_name, result, state["baseline_forward_time"]))

    print_benchmark_rows(rows)
    if len(rows) == 0:
        print("[SKIP] No successful ValueFuncLayer runs for this solver/backend setup.")
        return

    best_result = state["best_result"]

    if args.use_cvxpylayers_references:
        references = load_cvxpylayers_references(args, args.reference_dir)
        cvxpylayers_reference_summaries = compare_with_cvxpylayers_references(
            best_result,
            references,
        )
    elif cvxpylayers_trigger:
        cvxpylayers_summary = run_objective_cvxpylayers_comparison(
            prob=prob,
            pert_data=pert_data,
            solver_name=solver_name,
            shared_solver_args=shared_solver_args,
            verbose=args.verbose,
            n_cores=args.n_cores,
            problem_type=args.problem_type,
            P_matrix=P_matrix,
            reference_result=best_result,
        )

    _save_benchmark_results(
        args,
        "benchmark_value_layer",
        mode_results,
        rows,
        cvxpylayers_summary,
        cvxpylayers_reference_summaries,
    )


def make_value_layer_benchmark_parser():
    parser = argparse.ArgumentParser(description="ValueFuncLayer multi-batch benchmark tutorial.")
    add_common_benchmark_args(parser, "Solver name passed to ValueFuncLayer forward.")
    add_cvxpylayers_reference_args(parser)
    parser.set_defaults(results_dir="benchmark/results/value_layer")
    return parser


def main():
    parser = make_value_layer_benchmark_parser()
    args = parser.parse_args()

    apply_problem_size(args)

    if args.noise > 0.2:
        print("Warning: the perturbation noise is too large, the warm-start may not be effective.")

    run_benchmark_value_layer(args)


if __name__ == "__main__":
    main()
