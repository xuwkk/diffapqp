"""
Sweep over the benchmark_cvxpylayers.py with different problem and solver settings
"""

import argparse
import pathlib
import subprocess
import sys
from utils_cli import add_cvxpylayers_parser
from pprint import pprint
import time
from finalert import notify

if __name__ == "__main__":
    # Load the common arguments
    parser = argparse.ArgumentParser()
    add_cvxpylayers_parser(parser)
    args = parser.parse_args()

    GRID = {
        "solver": ["scs", "clarabel"],
        "problem_type": ["qp", "lp"],
        "matrix_format": ["dense", "sparse"],
        "data_mode": ["well_conditioned", "random"],
    }

    script_path = pathlib.Path(__file__).resolve().parent / "benchmark_cvxpylayers.py"

    for solver in GRID["solver"]:
        for problem_type in GRID["problem_type"]:
            for matrix_format in GRID["matrix_format"]:
                for data_mode in GRID["data_mode"]:
                    notify(f"Running: {solver} {problem_type} {matrix_format} {data_mode}")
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
                    ]
                    if args.verbose:
                        cmd.append("--verbose")
                    if args.save_results:
                        cmd.append("--save-results")

                    print(f"\nRunning: {' '.join(cmd)}")
                    subprocess.run(cmd, check=True)
                    time.sleep(3)
               