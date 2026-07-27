"""
Common CLI utilities for benchmark scripts
"""

import os

def add_custom_cvxpy_parser(parser):
    # arguments change over sweep
    parser.add_argument(
        "--solver",
        type=str,
        default="osqp",
        choices=["osqp", "scs", "qpalm", "proxqp", "gurobi", "clarabel"],
    )
    
    parser.add_argument(
        "--matrix-format",
        type=str, default="dense",
        choices=["dense", "sparse"], help="Constraint matrix storage format for A/G.",
    )
    parser.add_argument(
        "--problem-type",
        type=str, default="qp",
        choices=["qp", "lp"], help="Optimization problem type to benchmark.",
    )
    parser.add_argument(
        "--data-mode",
        type=str,
        default="random", choices=["well_conditioned", "random"],
        help="Benchmark data construction mode. 'well_conditioned' is recommended for cleaner solver/gradient comparisons.",
    )
    
    # arguments are the same (default) for all experiments
    parser.add_argument(
        "--save-results", action="store_true",
        help="Save the printed benchmark timing summary to a compact .npz file.",
        default=False,
    )
    parser.add_argument(
        "--results-dir",
        type=str,
        default="benchmark/results/custom_cvxpy_benchmark",
        help="Directory where custom CVXPY benchmark metrics are saved.",
    )
    parser.add_argument("--verbose", action="store_true", default=False)
    parser.add_argument("--samples", type=int, default=32)
    parser.add_argument(
        "--size", type=str,
        default="large", choices=["large", "medium", "small", "xsmall"],
    )
    parser.add_argument("--noise", type=float, default=0.1, help="Perturbation scale.")
    parser.add_argument("--seed", type=int, default=1, help="Random seed.")
    return parser


def add_cvxpylayers_parser(parser):
    
    parser = add_custom_cvxpy_parser(parser)
    parser.set_defaults(solver="scs")
    parser.set_defaults(results_dir="benchmark/results/cvxpylayers_benchmark")
    return parser

def add_valuefunc_parser(parser):
    parser = add_custom_cvxpy_parser(parser)
    parser.add_argument("--n-cores", type=int, default=32)
    parser.add_argument("--warm-start", action="store_true", default=False)
    parser.add_argument("--update", action="store_true", default=False)
    parser.set_defaults(results_dir="benchmark/results/valuefunc_benchmark")
    return parser

def add_solutionmap_parser(parser):
    parser = add_valuefunc_parser(parser)
    parser.add_argument("--reduced-kkt", action="store_true", default=False)
    parser.add_argument("--regularization-eps", type=float, default=0)
    parser.set_defaults(results_dir="benchmark/results/solutionmap_benchmark")
    return parser
