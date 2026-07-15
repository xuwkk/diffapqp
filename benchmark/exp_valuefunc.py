"""
Sweep over the benchmark_valuefunc.py with different problem and solver settings
For valuelayer benchmark, we always let warm_start=True and update=True
"""

import argparse
import pathlib
import subprocess
import sys
from utils_cli import add_valuefunc_parser
import time
from finalert import notify

if __name__ == "__main__":
    # Load the common arguments
    parser = argparse.ArgumentParser()
    add_valuefunc_parser(parser)
    args = parser.parse_args()

    GRID = {
        "problem_type": ["qp", "lp"],
        "solver": ["osqp", "qpalm", "gurobi", "scs", "clarabel"],
        "matrix_format": ["dense", "sparse"],
        "data_mode": ["well_conditioned", "random"],
        # "warm_start": [True, False],
        # "update": [True, False],
    }
    
    script_path = pathlib.Path(__file__).resolve().parent / "benchmark_valuefunc.py"
    
    success_count, failure_count = 0, 0
    for problem_type in GRID["problem_type"]:
        for solver in GRID["solver"]:
            for matrix_format in GRID["matrix_format"]:
                for data_mode in GRID["data_mode"]:
                    cmd = [
                        sys.executable,
                        str(script_path),
                        "--solver",
                        solver,
                        "--samples",
                        str(args.samples),
                        "--size",
                        str(args.size),
                        "--noise",
                        str(args.noise),
                        "--seed",
                        str(args.seed),
                        "--matrix-format",
                        matrix_format,
                        "--problem-type",
                        problem_type,
                        "--data-mode",
                        data_mode,
                        "--results-dir",
                        str(args.results_dir),
                        "--n-cores",
                        str(args.n_cores),
                        "--warm-start",
                        "--update"
                    ]
                    if args.verbose:
                        cmd.append("--verbose")
                    if args.save_results:
                        cmd.append("--save-results")

                    print(f"Running command: {' '.join(cmd)}")
                    try:
                        subprocess.run(cmd, check=True)
                    except subprocess.CalledProcessError as exc:
                        print(f"FAILED command with exit code {exc.returncode}: {' '.join(cmd)}")
                        failure_count += 1
                        continue
                    success_count += 1
                    time.sleep(3)
                    
                    print()
                    
                    notify(f"Valuefunc benchmark completed for {problem_type} {solver} {matrix_format} {data_mode}")

    print(f"Success count: {success_count}, Failure count: {failure_count}")
    notify(f"Valuefunc benchmark completed with {success_count} successes and {failure_count} failures")