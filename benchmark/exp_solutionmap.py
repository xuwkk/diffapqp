"""
Sweep over the benchmark_solutionmap.py with different problem and solver settings
"""

import argparse
import pathlib
import subprocess
import sys
from utils_cli import add_solutionmap_parser
import time
from finalert import notify

if __name__ == "__main__":
    # Load the common arguments
    parser = argparse.ArgumentParser()
    add_solutionmap_parser(parser)
    args = parser.parse_args()
    
    GRID = {
        # qp group 1 and lp group 1 have included all metrics for comparing forward pass in diffapqp
        # for the end-to-end time comparison, cosine similarity on gradients, and cpu, memory usage,
        # we only need to run warm-start = True and update = True for qp group 1 and lp group 1.
        "qp_group_1": {
            "problem_type": ["qp"],
            "solver": ["osqp", "qpalm", "gurobi", "scs", "clarabel"],
            "matrix_format": ["dense", "sparse"],
            "data_mode": ["well_conditioned", "random"],
            "reduced_kkt": [True],
            "warm_start": [True, False],
            "update": [True, False],
            "regularization_eps": [0.0]
        },
        "qp_group_2": {
            "problem_type": ["qp"],
            "solver": ["osqp", "qpalm", "gurobi", "scs", "clarabel"],
            "matrix_format": ["dense", "sparse"],
            "data_mode": ["well_conditioned", "random"],
            "reduced_kkt": [False],
            "warm_start": [True],
            "update": [True],
            "regularization_eps": [0.0]
        },
        "lp_group_1": {
            "problem_type": ["lp"],
            "solver": ["osqp", "qpalm", "gurobi", "scs", "clarabel"],
            "matrix_format": ["dense", "sparse"],
            "data_mode": ["well_conditioned", "random"],
            "reduced_kkt": [True],
            "warm_start": [True, False],
            "update": [True, False],
            "regularization_eps": [0.0, 1e-3]
        },
        "lp_group_2": {
            "problem_type": ["lp"],
            "solver": ["osqp", "qpalm", "gurobi", "scs", "clarabel"],
            "matrix_format": ["dense", "sparse"],
            "data_mode": ["well_conditioned", "random"],
            "reduced_kkt": [False],
            "warm_start": [True],
            "update": [True],
            "regularization_eps": [0.0, 1e-3]
        },
    }
    
    script_path = pathlib.Path(__file__).resolve().parent / "benchmark_solutionmap.py"
    
    success_count = 0
    failure_count = 0
    runner_count = 0
    
    for group_name, group_config in GRID.items():
        if group_name not in ["qp_group_1", "qp_group_2", "lp_group_1", "lp_group_2"]:
            continue
        for problem_type in group_config["problem_type"]:
            for solver in group_config["solver"]:
                for matrix_format in group_config["matrix_format"]:
                    for data_mode in group_config["data_mode"]:
                        for reduced_kkt in group_config["reduced_kkt"]:
                            for regularization_eps in group_config["regularization_eps"]:
                                for warm_start in group_config["warm_start"]:
                                    for update in group_config["update"]:
                                        runner_count += 1
                                        print(f"Running runner {runner_count}")
                                        cmd = [
                                            sys.executable,
                                            str(script_path),
                                            "--solver",
                                            solver,
                                            "--problem-type",
                                            problem_type,
                                            "--matrix-format",
                                            matrix_format,
                                            "--data-mode",
                                            data_mode,
                                            "--regularization-eps",
                                            str(regularization_eps),
                                            "--samples",
                                            str(args.samples),
                                            "--size",
                                            str(args.size),
                                            "--results-dir",
                                            str(args.results_dir),
                                            "--n-cores",
                                            str(args.n_cores),
                                        ]
                                        if warm_start:
                                            cmd.append("--warm-start")
                                        if update:
                                            cmd.append("--update")
                                        if reduced_kkt:
                                            cmd.append("--reduced-kkt")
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
                                        time.sleep(10)
                                        
                                        print()
                notify(f"Solutionmap benchmark completed for group {group_name} {problem_type} - {solver}")
        
    print(f"Successfully ran {success_count}")
    print(f"Failed to run {failure_count}")
    notify(f"Solutionmap benchmark completed with {success_count} successes and {failure_count} failures")
