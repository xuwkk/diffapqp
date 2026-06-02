"""
Single-configuration benchmark for Layer.

Measures cold, warm-start, update, and warm-start+update modes on base and
perturbed APQP/APLP batches while differentiating the solution map x*(theta).
Use experiments_layer.py for predefined sweeps.
"""

from __future__ import annotations

import argparse
import pathlib
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lapso.diffapqp.layer import Layer
from benchmark.benchmark_common import (
    _save_benchmark_results,
    add_common_benchmark_args,
    add_cvxpylayers_reference_args,
    apply_problem_size,
    compare_with_cvxpylayers_references,
    default_benchmark_modes,
    load_cvxpylayers_references,
    objective_loss_batch_from_solution,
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


def _make_layer_forward_adapter(warm_start, update, solver, solver_args, reduced_kkt, adjoint_mode):
    # Translate the shared benchmark callback signature into Layer's forward API.
    def forward_adapter(layer, batch_param, batch_sample_idx, verbose):
        primal_dict, _, _, _, time_batch = layer(
            param_dict=batch_param,
            idx_list=batch_sample_idx,
            warm_start=warm_start,
            update=update,
            solver=solver,
            solver_args=solver_args,
            reduced_kkt=reduced_kkt,
            mode=adjoint_mode,
            verbose=verbose,
        )
        return {"primal_dict": primal_dict, "time_batch": time_batch}

    return forward_adapter


def _make_objective_loss_and_solution(problem_type, P_matrix):
    def loss_and_solution(forward_payload, batch_param):
        solution = next(iter(forward_payload["primal_dict"].values()))
        loss_batch = objective_loss_batch_from_solution(
            solution,
            batch_param["q"],
            problem_type,
            P_matrix,
        )
        return loss_batch, loss_batch.mean(), solution, forward_payload["time_batch"]

    return loss_and_solution


def run_benchmark_layer(args):
    batch_size = args.samples

    print("\n" + "=" * 95)
    print(
        f"Layer solution-map multi-batch benchmark"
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
    adjoint_mode = None if args.adjoint_mode in (None, "auto") else args.adjoint_mode
    adjoint_mode_label = "auto" if adjoint_mode is None else adjoint_mode
    print(
        "adjoint:",
        "reduced_kkt=", args.reduced_kkt,
        "| mode=", adjoint_mode_label,
        "| regularization_eps=", args.regularization_eps,
        "| act_ineq_tol=", args.act_ineq_tol,
        "| act_ineq_tol_rel=", args.act_ineq_tol_rel,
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
    if not args.full_mode:
        modes = [modes[-1]] # only consider warm_update mode
        print(">>>>>>>>>> Only considering warm_update mode for full-mode benchmark.")
    else:
        print(">>>>>>>>>> Considering all modes for full-mode benchmark.")
    
    cvxpylayers_trigger = supports_cvxpylayers_comparison(solver_name)  # only when no cvxpylayer results are provided
    objective_loss_and_solution = _make_objective_loss_and_solution(args.problem_type, P_matrix)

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
        layer = Layer(
            prob,
            max_n_cores=max(1, args.n_cores),
            regularization_eps=args.regularization_eps,
            act_ineq_tol=args.act_ineq_tol,
            act_ineq_tol_rel=args.act_ineq_tol_rel,
        )
        forward_adapter = _make_layer_forward_adapter(
            warm_start=warm,
            update=update,
            solver=solver_name,
            solver_args=shared_solver_args,
            reduced_kkt=args.reduced_kkt,
            # When None, Layer chooses the adjoint solver from reduced_kkt.
            adjoint_mode=adjoint_mode,
        )

        result = run_base_then_perturbed_streams(
            layer=layer,
            base_data=base_data,
            pert_data=pert_data,
            batch_size=batch_size,
            forward_adapter=forward_adapter,
            loss_and_solution_builder=objective_loss_and_solution,
            verbose=args.verbose,
        )

        state = process_layer_mode_result(mode_name, result, state)
        mode_results[mode_name] = result
        rows.append(make_benchmark_row(mode_name, result, state["baseline_forward_time"]))

    print_benchmark_rows(rows)
    if len(rows) == 0:
        print("[SKIP] No successful Layer runs for this solver/backend setup.")
        return

    best_result = state["best_result"]
    if args.use_cvxpylayers_references:
        references = load_cvxpylayers_references(args, args.reference_dir)
        cvxpylayers_reference_summaries = compare_with_cvxpylayers_references(
            best_result,
            references,
        )
    elif cvxpylayers_trigger:
        if args.regularization_eps > 0:
            print(
                "cvxpylayers baseline uses the original unregularized problem; "
                "Layer results use regularization_eps="
                f"{args.regularization_eps:g}."
            )
        cvxpylayers_summary = run_objective_cvxpylayers_comparison(
            # Keep cvxpylayers on the original problem so the saved loss/solution
            # differences measure the effect of Layer regularization.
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
        "benchmark_layer",
        mode_results,
        rows,
        cvxpylayers_summary,
        cvxpylayers_reference_summaries,
    )


def add_layer_benchmark_args(parser):
    """Add Layer-only benchmark arguments."""
    parser.add_argument(
        "--reduced-kkt",
        action="store_true",
        help="Use the reduced active-set KKT system for the Layer adjoint solve.",
        default=False,
    )
    parser.add_argument(
        "--adjoint-mode",
        type=str,
        default="auto",
        choices=["auto", "lsqr", "spsolve", "minres"],
        help="Linear solver for the Layer adjoint system. 'auto' uses Layer defaults.",
    )
    parser.add_argument(
        "--regularization-eps",
        type=float,
        default=0.0,
        help="Optional small quadratic regularization added to Layer solves, useful for LP or semidefinite QP solution-map differentiation.",
    )
    parser.add_argument(
        "--act-ineq-tol",
        type=float,
        default=1e-3,
        help="Layer-level absolute active-set tolerance for reduced KKT.",
    )
    parser.add_argument(
        "--act-ineq-tol-rel",
        type=float,
        default=0.0,
        help="Layer-level relative active-set tolerance for reduced KKT.",
    )
    parser.add_argument(
        "--full-mode",
        action="store_true",
        help="Run the benchmark in full mode.",
        default=False,
    )


def make_layer_benchmark_parser():
    parser = argparse.ArgumentParser(description="Layer solution-map multi-batch benchmark.")
    add_common_benchmark_args(parser, "Solver name passed to Layer forward.")
    add_layer_benchmark_args(parser)
    add_cvxpylayers_reference_args(parser)
    parser.set_defaults(results_dir="benchmark/results/layer")
    return parser


def main():
    parser = make_layer_benchmark_parser()
    args = parser.parse_args()

    apply_problem_size(args)

    if args.noise > 0.2:
        print("Warning: the perturbation noise is large, so warm-start may be less effective.")

    run_benchmark_layer(args)


if __name__ == "__main__":
    main()
