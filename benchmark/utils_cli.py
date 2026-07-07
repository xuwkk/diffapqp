"""
Common CLI utilities for benchmark scripts
"""

def add_custom_cvxpy_parser(parser):
    parser.add_argument(
        "--solver",
        type=str,
        default="osqp",
        choices=["osqp", "scs", "qpalm", "proxqp", "gurobi", "clarabel"],
    )
    parser.add_argument("--verbose", action="store_true", default=False)
    parser.add_argument("--samples", type=int, default=32)
    parser.add_argument(
        "--size",
        type=str,
        default="large",
        choices=["large", "medium", "small", "xsmall"],
    )

    parser.add_argument("--noise", type=float, default=0.1, help="Perturbation scale.")
    parser.add_argument("--seed", type=int, default=1, help="Random seed.")
    parser.add_argument(
        "--matrix-format",
        type=str,
        default="dense",
        choices=["dense", "sparse"],
        help="Constraint matrix storage format for A/G.",
    )
    parser.add_argument(
        "--problem-type",
        type=str,
        default="qp",
        choices=["qp", "lp"],
        help="Optimization problem type to benchmark.",
    )
    parser.add_argument(
        "--data-mode",
        type=str,
        default="random",
        choices=["well_conditioned", "random"],
        help="Benchmark data construction mode. 'well_conditioned' is recommended for cleaner solver/gradient comparisons.",
    )
    parser.add_argument(
        "--results-dir",
        type=str,
        default="benchmark/results/custom_cvxpy_benchmark",
        help="Directory where custom CVXPY benchmark metrics are saved.",
    )
    return parser
