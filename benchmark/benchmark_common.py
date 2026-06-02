"""Shared helpers for tutorial benchmark scripts."""

from __future__ import annotations

import contextlib
import itertools
import os
import pathlib
import sys
import threading
import time

import cvxpy as cp
import numpy as np
import scipy.sparse as sp
import torch
from torch.utils.data import Dataset

RESOURCE_SAMPLE_INTERVAL_SECONDS = 0.05
CVXPYLAYER_REFERENCE_SOLVERS = ("SCS", "CLARABEL")

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lapso.utils import get_default_solver_args

try:
    import psutil
except ImportError:
    psutil = None


class ResourceUsageSampler:
    """Sample process CPU usage and system-wide memory usage."""

    def __init__(self, interval=RESOURCE_SAMPLE_INTERVAL_SECONDS):
        self.interval = interval
        self.cpu_samples = []
        self.memory_samples_mb = []
        self.baseline_memory_mb = np.nan
        self._running = False
        self._thread = None
        self._process = psutil.Process(os.getpid()) if psutil is not None else None

    def _child_processes(self):
        if self._process is None:
            return []
        try:
            return self._process.children(recursive=True)
        except psutil.Error:
            return []

    def _sample_cpu_percent(self):
        if self._process is None:
            return np.nan
        total = 0.0
        try:
            total += self._process.cpu_percent(interval=None)
        except psutil.Error:
            return np.nan
        for child in self._child_processes():
            try:
                total += child.cpu_percent(interval=None)
            except psutil.Error:
                pass
        return total

    def _sample_memory_mb(self):
        if psutil is None:
            return np.nan
        try:
            return psutil.virtual_memory().used / (1024.0 ** 2)
        except psutil.Error:
            return np.nan

    def _run(self):
        while self._running:
            self.cpu_samples.append(self._sample_cpu_percent())
            self.memory_samples_mb.append(self._sample_memory_mb())
            time.sleep(self.interval)

    def __enter__(self):
        if self._process is None:
            return self
        self.baseline_memory_mb = self._sample_memory_mb()
        self._sample_cpu_percent()
        for child in self._child_processes():
            try:
                child.cpu_percent(interval=None)
            except psutil.Error:
                pass
        self._running = True
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc, tb):
        self._running = False
        if self._thread is not None:
            self._thread.join()

    def summary(self):
        cpu_samples = np.asarray(self.cpu_samples, dtype=float)
        cpu_samples = cpu_samples[np.isfinite(cpu_samples)]
        memory_samples = np.asarray(self.memory_samples_mb, dtype=float)
        memory_samples = memory_samples[np.isfinite(memory_samples)]

        mean_percent = float(np.mean(cpu_samples)) if cpu_samples.size > 0 else np.nan
        peak_percent = float(np.max(cpu_samples)) if cpu_samples.size > 0 else np.nan
        memory_mean_mb = float(np.mean(memory_samples)) if memory_samples.size > 0 else np.nan
        memory_peak_mb = float(np.max(memory_samples)) if memory_samples.size > 0 else np.nan
        memory_mean_delta_mb = memory_mean_mb - self.baseline_memory_mb
        memory_peak_delta_mb = memory_peak_mb - self.baseline_memory_mb

        return {
            "cpu_mean_percent": mean_percent,
            "cpu_peak_percent": peak_percent,
            "effective_cores_mean": mean_percent / 100.0,
            "effective_cores_peak": peak_percent / 100.0,
            "system_memory_baseline_mb": float(self.baseline_memory_mb),
            "system_memory_mean_mb": memory_mean_mb,
            "system_memory_peak_mb": memory_peak_mb,
            "system_memory_mean_delta_mb": memory_mean_delta_mb,
            "system_memory_peak_delta_mb": memory_peak_delta_mb,
        }


def cpu_stats_from_sampler(resource_sampler):
    """Extract process CPU statistics from a resource sampler."""
    resource_stats = resource_sampler.summary()
    return {
        "cpu_mean_percent": resource_stats["cpu_mean_percent"],
        "cpu_peak_percent": resource_stats["cpu_peak_percent"],
        "effective_cores_mean": resource_stats["effective_cores_mean"],
        "effective_cores_peak": resource_stats["effective_cores_peak"],
    }


def memory_stats_from_sampler(resource_sampler):
    """Extract system-memory statistics from a resource sampler."""
    resource_stats = resource_sampler.summary()
    return {
        "system_memory_baseline_mb": resource_stats["system_memory_baseline_mb"],
        "system_memory_mean_mb": resource_stats["system_memory_mean_mb"],
        "system_memory_peak_mb": resource_stats["system_memory_peak_mb"],
        "system_memory_mean_delta_mb": resource_stats["system_memory_mean_delta_mb"],
        "system_memory_peak_delta_mb": resource_stats["system_memory_peak_delta_mb"],
    }


@contextlib.contextmanager
def capture_cvxpylayers_solver_kwargs():
    """Capture kwargs forwarded from cvxpylayers to diffcp backend."""
    captured = {}
    try:
        from cvxpylayers.interfaces import diffcp_if
    except Exception:
        yield captured
        return

    original = diffcp_if.diffcp.solve_and_derivative_batch

    def wrapped(*args, **kwargs):
        captured.update(kwargs)
        return original(*args, **kwargs)

    diffcp_if.diffcp.solve_and_derivative_batch = wrapped
    try:
        yield captured
    finally:
        diffcp_if.diffcp.solve_and_derivative_batch = original


def _random_matrix(rng, rows, cols, matrix_format="dense", density=0.10):
    if matrix_format == "sparse":
        return sp.random(
            rows,
            cols,
            density=density,
            format="csc",
            random_state=rng,
            data_rvs=rng.standard_normal,
        )
    return rng.standard_normal((rows, cols))


def _normalize_rows(matrix, eps=1e-12):
    # Normalize each row to unit norm.
    row_norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    row_norms = np.maximum(row_norms, eps)
    return matrix / row_norms


def _well_conditioned_equality_matrix(rng, rows, cols):
    raw = rng.standard_normal((cols, rows))
    q, _ = np.linalg.qr(raw)  # q is an orthonormal matrix
    return q.T


def _well_conditioned_inequality_matrix(rng, rows, cols):
    return _normalize_rows(rng.standard_normal((rows, cols)))


def _well_conditioned_spd(rng, n, eig_min=1.0, eig_max=10.0):
    raw = rng.standard_normal((n, n))
    q, _ = np.linalg.qr(raw)
    eigvals = np.linspace(eig_min, eig_max, n)
    return q @ np.diag(eigvals) @ q.T


def _diagonal_psd_matrix(rng, n, data_mode="well_conditioned"):
    if data_mode == "well_conditioned":
        diag = np.linspace(1.0, 10.0, n)
    else:
        diag = 0.5 + np.abs(rng.standard_normal(n))
    return np.diag(diag)


def _matrix_to_format(matrix, matrix_format="dense", density=0.10):
    # Density is the probability of a nonzero element in the matrix.
    if matrix_format == "sparse":
        mask = np.random.default_rng(0).random(matrix.shape) < density
        masked = matrix * mask
        return sp.csc_matrix(masked)
    return matrix


def build_problem(
    seed=1,
    m=300,
    n=200,
    p=60,
    matrix_format="dense",
    problem_type="qp",
    data_mode="well_conditioned",
):
    rng = np.random.default_rng(seed)
    P_matrix = None
    if problem_type == "qp":
        if matrix_format == "sparse":
            P_matrix = _diagonal_psd_matrix(rng, n, data_mode=data_mode)
            P = cp.psd_wrap(sp.diags(np.diag(P_matrix), format="csc"))
        elif matrix_format == "dense":
            if data_mode == "well_conditioned":
                P_matrix = _well_conditioned_spd(rng, n)
            else:
                P_matrix = rng.standard_normal((n, n))
                P_matrix = P_matrix.T @ P_matrix + np.eye(n) * 1e-4
            P = cp.psd_wrap(P_matrix)
        else:
            raise ValueError(f"Unsupported matrix_format={matrix_format}. Choose from ['sparse', 'dense'].")

    if data_mode == "well_conditioned":
        A_dense = _well_conditioned_equality_matrix(rng, p, n)
        G_dense = _well_conditioned_inequality_matrix(rng, m, n)
        A = _matrix_to_format(A_dense, matrix_format=matrix_format)
        G = _matrix_to_format(G_dense, matrix_format=matrix_format)
    else:
        A = _random_matrix(rng, p, n, matrix_format=matrix_format)
        G = _random_matrix(rng, m, n, matrix_format=matrix_format)

    q_param = cp.Parameter(n, name="q")
    h_param = cp.Parameter(m, name="h")
    b_param = cp.Parameter(p, name="b")

    x = cp.Variable(n)
    if problem_type == "qp":
        objective = cp.Minimize(0.5 * cp.quad_form(x, P) + q_param.T @ x)
    elif problem_type == "lp":
        objective = cp.Minimize(q_param.T @ x)
    else:
        raise ValueError(f"Unsupported problem_type={problem_type}. Choose from ['qp', 'lp'].")

    prob = cp.Problem(objective, [G @ x <= h_param, A @ x == b_param])
    return prob, A, G, P_matrix


def build_dataset(
    A,
    G,
    n,
    p,
    n_samples=256,
    noise_scale=0.2,
    seed=7,
    problem_type="qp",
    data_mode="well_conditioned",
):
    rng = np.random.default_rng(seed)

    A_dense = A.toarray() if sp.issparse(A) else np.asarray(A)
    G_dense = G.toarray() if sp.issparse(G) else np.asarray(G)

    if problem_type == "qp":
        q_base = rng.standard_normal((n_samples, n))
        x_ref = rng.standard_normal((n_samples, n))

        # Construct feasible base parameters from a reference x.
        b_base = np.asarray((A_dense @ x_ref.T).T)
        slack_base = 0.5 + 0.2 * np.abs(
            rng.standard_normal((n_samples, G_dense.shape[0]))
        )
        h_base = np.asarray((G_dense @ x_ref.T).T) + slack_base

        x_pert = x_ref + noise_scale * rng.standard_normal((n_samples, n))
        q_pert = q_base.copy()
        b_pert = np.asarray((A_dense @ x_pert.T).T)
        if data_mode == "well_conditioned":
            h_pert = np.asarray((G_dense @ x_pert.T).T) + slack_base
        else:
            h_pert = np.asarray((G_dense @ x_pert.T).T) + 0.5 + 0.2 * np.abs(
                rng.standard_normal((n_samples, G_dense.shape[0]))
            )
        return (q_base, h_base, b_base), (q_pert, h_pert, b_pert)

    if problem_type == "lp":
        m = G_dense.shape[0]

        def make_lp_batch():
            # Build bounded LP samples from a primal-dual KKT certificate:
            # choose feasible x_ref, duals lambda >= 0 and nu, then set
            # q = -(A^T nu + G^T lambda). With complementarity enforced through
            # the active mask/slack construction below, x_ref is optimal.
            x_ref = rng.standard_normal((n_samples, n))
            b = np.asarray((A_dense @ x_ref.T).T)

            active_mask = rng.random((n_samples, m)) < (0.2 if data_mode == "well_conditioned" else 0.25)
            slack = 0.5 + 0.2 * np.abs(rng.standard_normal((n_samples, m)))
            # Active inequalities have zero slack so Gx = h.
            slack[active_mask] = 0.0
            h = np.asarray((G_dense @ x_ref.T).T) + slack

            lam = np.abs(rng.standard_normal((n_samples, m)))
            lam[~active_mask] = 0.0
            nu = rng.standard_normal((n_samples, p))
            q = -(nu @ A_dense + lam @ G_dense)
            return q, h, b, x_ref, slack

        q_base, h_base, b_base, x_ref, slack_base = make_lp_batch()
        x_pert = x_ref + noise_scale * rng.standard_normal((n_samples, n))

        # Reuse the base slack/active-set pattern so the same dual certificate
        # remains complementary after perturbing the primal reference point.
        q_pert = q_base.copy()
        b_pert = np.asarray((A_dense @ x_pert.T).T)
        h_pert = np.asarray((G_dense @ x_pert.T).T) + slack_base

        return (q_base, h_base, b_base), (q_pert, h_pert, b_pert)

    raise ValueError(f"Unsupported problem_type={problem_type}. Choose from ['qp', 'lp'].")


def prepare_benchmark_inputs(args):
    """Build the optimization problem, synthetic dataset, and default solver inputs once."""
    prob, A, G, P_matrix = build_problem(
        seed=args.seed,
        m=args.m,
        n=args.n,
        p=args.p,
        matrix_format=args.matrix_format,
        problem_type=args.problem_type,
        data_mode=args.data_mode,
    )

    (q_base, h_base, b_base), (q_pert, h_pert, b_pert) = build_dataset(
        A,
        G,
        n=args.n,
        p=args.p,
        n_samples=args.samples,
        noise_scale=args.noise,
        seed=args.seed + 1,
        problem_type=args.problem_type,
        data_mode=args.data_mode,
    )

    base_data = to_param_dict_torch(q_base, h_base, b_base, requires_grad=True)
    pert_data = to_param_dict_torch(q_pert, h_pert, b_pert, requires_grad=True)

    solver_name = args.solver.upper()
    solver_args = get_default_solver_args(solver_name)

    return {
        "prob": prob,
        "A": A,
        "G": G,
        "P_matrix": P_matrix,
        "q_base": q_base,
        "q_pert": q_pert,
        "h_base": h_base,
        "h_pert": h_pert,
        "b_base": b_base,
        "b_pert": b_pert,
        "base_data": base_data,
        "pert_data": pert_data,
        "solver_name": solver_name,
        "solver_args": solver_args,
    }


def to_param_dict_torch(q, h, b, requires_grad=False):
    return {
        "q": torch.tensor(q, dtype=torch.float32, requires_grad=requires_grad),
        "h": torch.tensor(h, dtype=torch.float32, requires_grad=requires_grad),
        "b": torch.tensor(b, dtype=torch.float32, requires_grad=requires_grad),
    }


class ParamSampleDataset(Dataset):
    """Dataset that returns (q, h, b, sample_idx) per sample."""

    def __init__(self, param_dict):
        self.q = param_dict["q"]
        self.h = param_dict["h"]
        self.b = param_dict["b"]
        self.sample_idx = torch.arange(self.q.shape[0], dtype=torch.long)

    def __len__(self):
        return self.q.shape[0]

    def __getitem__(self, idx):
        return self.q[idx], self.h[idx], self.b[idx], self.sample_idx[idx]


def run_benchmark_stream(
    layer,
    param_dict,
    batch_size,
    forward_adapter,
    loss_and_solution_builder,
    verbose=False,
    run_backward=True,
):
    """Run one benchmark stream with shared batching, timing, and backward logic.

    The caller supplies two lightweight hooks:
    - ``forward_adapter``: performs the layer-specific forward call.
    - ``loss_and_solution_builder``: extracts the benchmark loss and solution.

    The current benchmark entrypoints run each stream as one full batch.
    Set ``run_backward=False`` for setup/cache streams whose gradients are not
    used in the reported benchmark result.
    """
    dataset = ParamSampleDataset(param_dict)
    if batch_size < len(dataset):
        raise ValueError(
            "run_benchmark_stream currently expects one full-batch solve. "
            "Pass batch_size >= number of samples."
        )
    data_loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=False)

    stream_start = time.time()

    q_batch, h_batch, b_batch, sample_idx_batch = next(iter(data_loader))
    batch_sample_idx = sample_idx_batch.detach().cpu().tolist()
    # Recreate per-batch leaf tensors so gradients are collected on the current batch only.
    batch_param = {
        "q": q_batch.detach().clone().requires_grad_(param_dict["q"].requires_grad),
        "h": h_batch.detach().clone().requires_grad_(param_dict["h"].requires_grad),
        "b": b_batch.detach().clone().requires_grad_(param_dict["b"].requires_grad),
    }

    t_forward = time.time()
    with torch.enable_grad():
        forward_payload = forward_adapter(
            layer=layer,
            batch_param=batch_param,
            batch_sample_idx=batch_sample_idx,
            verbose=verbose,
        )
        loss_batch, loss, solution_batch, time_batch = loss_and_solution_builder(
            forward_payload=forward_payload,
            batch_param=batch_param,
        )
    forward_time = time.time() - t_forward

    if run_backward:
        t_backward = time.time()
        loss.backward()
        backward_time = time.time() - t_backward
        q_grad = batch_param["q"].grad.detach().cpu().numpy()
        h_grad = batch_param["h"].grad.detach().cpu().numpy()
        b_grad = batch_param["b"].grad.detach().cpu().numpy()
    else:
        backward_time = 0.0
        q_grad = None
        h_grad = None
        b_grad = None

    return {
        "loss_batch": np.atleast_1d(loss_batch.detach().cpu().numpy()),
        "solution_batch": np.asarray(solution_batch.detach().cpu().numpy()),
        "wall_time": time.time() - stream_start,
        # Internal timing from the layer.
        "canon_time": time_batch["canon_time"],
        "solve_time": time_batch["solve_time"],
        # External timing around the PyTorch forward/backward calls.
        "forward_time": forward_time,
        "backward_time": backward_time,
        "q_grad": q_grad,
        "h_grad": h_grad,
        "b_grad": b_grad,
    }


def run_base_then_perturbed_streams(
    *,
    layer,
    base_data,
    pert_data,
    batch_size,
    forward_adapter,
    loss_and_solution_builder,
    verbose,
):
    """Run base setup and timed perturbed solve with consistent resources.

    CPU usage is sampled only for the perturbed stream, matching the timing
    row. System memory is sampled over both streams so cache/workspace
    allocation during the base run is included.
    """
    with ResourceUsageSampler() as memory_sampler:
        print("> Running base data...")
        _ = run_benchmark_stream(
            layer,
            base_data,
            batch_size=batch_size,
            forward_adapter=forward_adapter,
            loss_and_solution_builder=loss_and_solution_builder,
            verbose=False,
            run_backward=False,
        )

        print("> Running perturbed data...")
        with ResourceUsageSampler() as cpu_sampler:
            result = run_benchmark_stream(
                layer,
                pert_data,
                batch_size=batch_size,
                forward_adapter=forward_adapter,
                loss_and_solution_builder=loss_and_solution_builder,
                verbose=verbose,
            )

    result.update(cpu_stats_from_sampler(cpu_sampler))
    result.update(memory_stats_from_sampler(memory_sampler))
    return result


def default_benchmark_modes():
    """Common forward-cache benchmark modes used by both benchmarks."""
    return [
        ("cold", False, False),
        ("warm_only", True, False),
        # ("update_only", False, True),
        ("warm_update", True, True),
    ]


def supports_cvxpylayers_comparison(solver_name):
    return solver_name in {"SCS", "CLARABEL"}


def cvxpylayers_reference_stem(args, solver_name: str) -> str:
    return "_".join(
        [
            "ref",
            args.problem_type.lower(),
            args.matrix_format,
            _short_data_mode(args.data_mode),
            args.size,
            solver_name.lower(),
        ]
    )


def objective_loss_batch_from_solution(solution, q_batch, problem_type, P_matrix):
    """Evaluate the benchmark QP/LP objective for a batch of primal solutions."""
    if problem_type == "qp":
        P_tensor = torch.as_tensor(P_matrix, dtype=solution.dtype, device=solution.device)
        return 0.5 * torch.einsum(
            "bi,ij,bj->b",
            solution,
            P_tensor,
            solution,
        ) + torch.einsum("bi,bi->b", q_batch, solution)
    return torch.einsum("bi,bi->b", q_batch, solution)


def print_benchmark_problem_setup(*, problem_type, P_matrix, A, G, matrix_format, data_mode):
    print(
        "problem_type:", problem_type,
        "| P_dense shape:", None if P_matrix is None else P_matrix.shape,
        "A shape:", A.shape,
        "G shape:", G.shape,
        "| matrix_format:", matrix_format,
        "| data_mode:", data_mode,
    )


def print_benchmark_dataset_shapes(q_base, q_pert, h_base, h_pert, b_base, b_pert):
    print("q_base shape:", q_base.shape, "q_pert shape:", q_pert.shape)
    print("h_base shape:", h_base.shape, "h_pert shape:", h_pert.shape)
    print("b_base shape:", b_base.shape, "b_pert shape:", b_pert.shape)


def make_benchmark_row(mode_name, result, baseline_forward_time):
    # Speedup is always reported relative to the cold baseline forward pass.
    speedup = (1 - result["forward_time"] / baseline_forward_time) * 100 if baseline_forward_time > 0 else 0.0
    return (
        mode_name,
        result["wall_time"],
        speedup,
        result["forward_time"],
        result["canon_time"],
        result["solve_time"],
        result["backward_time"],
        result["effective_cores_mean"],
        result["effective_cores_peak"],
        result["system_memory_peak_mb"],
        result["system_memory_peak_delta_mb"],
    )


def print_benchmark_rows(rows):
    print(
        f"{'mode':28s} {'wall(s)':>11s} {'speedup(%)':>9s} "
        f"{'forward_time(s)':>14s} {'canon_time(s)':>14s} "
        f"{'solve_time(s)':>14s} {'backward_time(s)':>14s} "
        f"{'mean_cores':>11s} {'peak_cores':>11s} "
        f"{'sys_mem(MB)':>13s} {'sys_delta(MB)':>13s}"
    )
    for (
        mode_name,
        wall,
        speedup,
        forward_time,
        canon_time,
        solve_time,
        backward_time,
        mean_cores,
        peak_cores,
        system_memory_peak_mb,
        system_memory_peak_delta_mb,
    ) in rows:
        print(
            f"{mode_name:28s} {wall:11.4f} {speedup:9.3f}% "
            f"{forward_time:14.4f} {canon_time:14.4f} "
            f"{solve_time:14.4f} {backward_time:14.4f} "
            f"{mean_cores:11.3f} {peak_cores:11.3f} "
            f"{system_memory_peak_mb:13.1f} {system_memory_peak_delta_mb:13.1f}"
        )

def process_layer_mode_result(
    mode_name,
    result,
    state,
    *,
    warn_solution_rel=1e-2,
    warn_solution_abs=1e-2,
    warn_loss_rel=1e-2,
    warn_loss_abs=1e-2,
    warn_grad_q=0.15,
    warn_grad_h=0.35,
    warn_grad_b=0.15,
):
    """Compare the perturbed-system result against the cold baseline."""
    if state.get("baseline_solution") is None:
        state["baseline_solution"] = result["solution_batch"].copy()
        state["baseline_loss"] = result["loss_batch"].copy()
        state["baseline_forward_time"] = result["forward_time"]
        state["baseline_q_grads"] = result["q_grad"].copy()
        state["baseline_h_grads"] = result["h_grad"].copy()
        state["baseline_b_grads"] = result["b_grad"].copy()
        state["best_result"] = result
        return state

    rel_x = relative_error(result["solution_batch"], state["baseline_solution"])
    rel_loss = relative_error(result["loss_batch"], state["baseline_loss"])
    abs_x = max_abs_error(result["solution_batch"], state["baseline_solution"])
    abs_loss = max_abs_error(result["loss_batch"], state["baseline_loss"])
    if (
        rel_x > warn_solution_rel
        or abs_x > warn_solution_abs
        or rel_loss > warn_loss_rel
        or abs_loss > warn_loss_abs
    ):
        print(
            f"[WARN] mode={mode_name} solution/loss drift vs cold "
            f"(rel_err x={rel_x:.3e}, abs_max x={abs_x:.3e}, "
            f"rel_err loss={rel_loss:.3e}, abs_max loss={abs_loss:.3e})"
        )

    rel_q = relative_error(result["q_grad"], state["baseline_q_grads"])
    rel_h = relative_error(result["h_grad"], state["baseline_h_grads"])
    rel_b = relative_error(result["b_grad"], state["baseline_b_grads"])
    if rel_q > warn_grad_q or rel_h > warn_grad_h or rel_b > warn_grad_b:
        print(
            f"[WARN] mode={mode_name} solution-gradient drift vs cold "
            f"(rel_err q={rel_q:.3e}, h={rel_h:.3e}, b={rel_b:.3e})"
        )

    if result["wall_time"] < state["best_result"]["wall_time"]:
        state["best_result"] = result
    return state


def relative_error(candidate, reference):
    return float(np.linalg.norm(candidate - reference) / (1.0 + np.linalg.norm(reference)))


def max_abs_error(candidate, reference):
    return float(np.max(np.abs(candidate - reference)))


def cosine_similarity(candidate, reference):
    candidate_flat = candidate.reshape(-1)
    reference_flat = reference.reshape(-1)
    denom = float(np.linalg.norm(candidate_flat) * np.linalg.norm(reference_flat))
    return float(np.dot(candidate_flat, reference_flat) / (denom + 1e-12))


def print_cvxpylayers_comparison_summary(
    candidate_loss,
    reference_loss,
    candidate_grads,
    reference_grads,
    candidate_solution,
    reference_solution,
):
    """Print compact cvxpylayers-vs-LAPSO loss difference and gradient cosines."""

    loss_rel = relative_error(np.atleast_1d(candidate_loss), np.atleast_1d(reference_loss))
    loss_abs = max_abs_error(candidate_loss, reference_loss)
    solution_rel = relative_error(candidate_solution, reference_solution)
    solution_max_error = max_abs_error(candidate_solution, reference_solution)
    cos_q = cosine_similarity(candidate_grads["q"], reference_grads["q"])
    cos_h = cosine_similarity(candidate_grads["h"], reference_grads["h"])
    cos_b = cosine_similarity(candidate_grads["b"], reference_grads["b"])

    print(
        "cvxpylayers comparison summary "
        f"| loss: rel={loss_rel:.3e}, abs={loss_abs:.3e} "
        f"| soln: rel={solution_rel:.3e}, max_error={solution_max_error:.3e} "
        f"| grad_cos_sim: q={cos_q:.6f}, h={cos_h:.6f}, b={cos_b:.6f}"
    )
    return {
        "loss_rel": loss_rel,
        "loss_abs": loss_abs,
        "solution_rel": solution_rel,
        "solution_max_error": solution_max_error,
        "grad_cos_q": cos_q,
        "grad_cos_h": cos_h,
        "grad_cos_b": cos_b,
    }


def load_cvxpylayers_references(args, reference_dir):
    """Load saved SCS and Clarabel cvxpylayers references for this benchmark case."""
    reference_dir = pathlib.Path(reference_dir)
    references = {}
    for solver_name in CVXPYLAYER_REFERENCE_SOLVERS:
        path = reference_dir / f"{cvxpylayers_reference_stem(args, solver_name)}.npz"
        if not path.exists():
            print(f"[WARN] Missing cvxpylayers reference: {path}")
            continue
        print(f"Loaded cvxpylayers reference ({solver_name}): {path}")
        with np.load(path, allow_pickle=False) as data:
            references[solver_name.lower()] = {
                "solver": solver_name,
                "path": str(path),
                "loss": np.array(data["loss"], copy=True),
                "solution": np.array(data["solution"], copy=True),
                "q_grad": np.array(data["q_grad"], copy=True),
                "h_grad": np.array(data["h_grad"], copy=True),
                "b_grad": np.array(data["b_grad"], copy=True),
                "forward_time": float(data["forward_time"][0]),
                "backward_time": float(data["backward_time"][0]),
                "cpu_mean_percent": float(data["cpu_mean_percent"][0]),
                "cpu_peak_percent": float(data["cpu_peak_percent"][0]),
                "effective_cores_mean": float(data["effective_cores_mean"][0]),
                "effective_cores_peak": float(data["effective_cores_peak"][0]),
                "system_memory_peak_mb": float(data["system_memory_peak_mb"][0]),
                "system_memory_peak_delta_mb": float(data["system_memory_peak_delta_mb"][0]),
            }
    return references


def compare_with_cvxpylayers_references(reference_result, references):
    """Compare one DiffAPQP result against each loaded cvxpylayers reference."""
    summaries = {}
    for key, reference in references.items():
        print("\n" + "=" * 95)
        print(f"loaded cvxpylayers reference comparison | solver={reference['solver']}")
        print("=" * 95)
        summary = print_cvxpylayers_comparison_summary(
            reference["loss"],
            reference_result["loss_batch"],
            {
                "q": reference["q_grad"],
                "h": reference["h_grad"],
                "b": reference["b_grad"],
            },
            {
                "q": reference_result["q_grad"],
                "h": reference_result["h_grad"],
                "b": reference_result["b_grad"],
            },
            reference["solution"],
            reference_result["solution_batch"],
        )
        summaries[key] = {
            "solver": reference["solver"],
            "path": reference["path"],
            "forward_time": reference["forward_time"],
            "backward_time": reference["backward_time"],
            "cpu_mean_percent": reference["cpu_mean_percent"],
            "cpu_peak_percent": reference["cpu_peak_percent"],
            "effective_cores_mean": reference["effective_cores_mean"],
            "effective_cores_peak": reference["effective_cores_peak"],
            "system_memory_peak_mb": reference["system_memory_peak_mb"],
            "system_memory_peak_delta_mb": reference["system_memory_peak_delta_mb"],
            "summary": summary,
        }
    return summaries


def run_cvxpylayers_comparison(
    *,
    prob,
    pert_data,
    solver_name,
    shared_solver_args,
    verbose,
    n_cores,
    make_loss_and_solution,
    reference_loss,
    reference_grads,
    reference_solution,
):
    """Run shared cvxpylayers plumbing; caller supplies loss/solution construction."""
    print("\n" + "=" * 95)
    print(f"cvxpylayers comparison | solver={solver_name}")
    print("=" * 95)

    try:
        from cvxpylayers.torch import CvxpyLayer
    except Exception:
        print("[SKIP] cvxpylayers is not installed.")
        return None

    q_param = prob.param_dict["q"]
    h_param = prob.param_dict["h"]
    b_param = prob.param_dict["b"]
    x_var = prob.variables()[0]

    cxl = CvxpyLayer(prob, parameters=[q_param, h_param, b_param], variables=[x_var])
    # `n_jobs_forward/backward` control diffcp's batch worker count; they are
    # not OS-level CPU affinity controls.
    cxl_solver_args = {
        "solve_method": solver_name,
        "verbose": verbose,
        "n_jobs_forward": max(1, n_cores),
        "n_jobs_backward": max(1, n_cores),
        **shared_solver_args,
    }

    q_cxl = pert_data["q"].detach().clone().to(dtype=torch.float64).requires_grad_(True)
    h_cxl = pert_data["h"].detach().clone().to(dtype=torch.float64).requires_grad_(True)
    b_cxl = pert_data["b"].detach().clone().to(dtype=torch.float64).requires_grad_(True)

    with ResourceUsageSampler() as resource_sampler:
        t0 = time.time()
        with capture_cvxpylayers_solver_kwargs() as forwarded_kwargs:
            x_sol, = cxl(q_cxl, h_cxl, b_cxl, solver_args=cxl_solver_args)
        loss_batch, loss = make_loss_and_solution(x_sol, q_cxl, h_cxl, b_cxl)
        forward_wall = time.time() - t0

        t1 = time.time()
        loss.backward()
        backward_wall = time.time() - t1
    resource_stats = resource_sampler.summary()

    candidate_grads = {
        "q": q_cxl.grad.detach().cpu().numpy(),
        "h": h_cxl.grad.detach().cpu().numpy(),
        "b": b_cxl.grad.detach().cpu().numpy(),
    }

    print(
        f"{'backend':24s} {'forward(s)':>12s} {'backward(s)':>12s} "
        f"{'mean_cores':>11s} {'peak_cores':>11s} "
        f"{'sys_mem(MB)':>13s} {'sys_delta(MB)':>13s}"
    )
    print(
        f"{'cvxpylayers':24s} {forward_wall:12.6f} {backward_wall:12.6f} "
        f"{resource_stats['effective_cores_mean']:11.3f} "
        f"{resource_stats['effective_cores_peak']:11.3f} "
        f"{resource_stats['system_memory_peak_mb']:13.1f} "
        f"{resource_stats['system_memory_peak_delta_mb']:13.1f}"
    )
    print(f"cvxpylayers solver_args (input): {cxl_solver_args}")
    if len(forwarded_kwargs) > 0:
        print(f"cvxpylayers solver kwargs (forwarded to diffcp): {forwarded_kwargs}")
    else:
        print("cvxpylayers solver kwargs (forwarded to diffcp): unavailable")

    summary = print_cvxpylayers_comparison_summary(
        loss_batch.detach().cpu().numpy(),
        reference_loss,
        candidate_grads,
        reference_grads,
        x_sol.detach().cpu().numpy(),
        reference_solution,
    )
    return {
        "solver": solver_name,
        "supported_comparison": True,
        "loss": np.array(loss_batch.detach().cpu().numpy(), copy=True),
        "solution": x_sol.detach().cpu().numpy(),
        "q_grad": candidate_grads["q"],
        "h_grad": candidate_grads["h"],
        "b_grad": candidate_grads["b"],
        "forward_time": float(forward_wall),
        "backward_time": float(backward_wall),
        **resource_stats,
        "solver_args_input": _to_serializable(cxl_solver_args),
        "solver_args_forwarded": _to_serializable(forwarded_kwargs) if len(forwarded_kwargs) > 0 else None,
        "summary": _to_serializable(summary),
    }


def run_objective_cvxpylayers_comparison(
    *,
    prob,
    pert_data,
    solver_name,
    shared_solver_args,
    verbose,
    n_cores,
    problem_type,
    P_matrix,
    reference_result,
):
    """Compare cvxpylayers against a DiffAPQP result using the QP/LP objective."""
    # cvxpylayers does not expose the same SCS/Clarabel warm-start/update path,
    # so the baseline solves only the perturbed batch once.
    def make_objective_loss_and_solution(x_sol, q_cxl, h_cxl, b_cxl):
        del h_cxl, b_cxl
        # cvxpylayers returns x*, so reconstruct the per-sample objective value.
        loss_batch = objective_loss_batch_from_solution(
            x_sol,
            q_cxl,
            problem_type,
            P_matrix,
        )
        return loss_batch, loss_batch.mean()

    return run_cvxpylayers_comparison(
        prob=prob,
        pert_data=pert_data,
        solver_name=solver_name,
        shared_solver_args=shared_solver_args,
        verbose=verbose,
        n_cores=n_cores,
        make_loss_and_solution=make_objective_loss_and_solution,
        reference_loss=reference_result["loss_batch"],
        reference_grads={
            "q": reference_result["q_grad"],
            "h": reference_result["h_grad"],
            "b": reference_result["b_grad"],
        },
        reference_solution=reference_result["solution_batch"],
    )


def add_common_runtime_args(parser):
    parser.add_argument("--samples", type=int, default=32, help="Number of dataset samples.")
    parser.add_argument("--n-cores", type=int, default=20, help="Number of parallel worker slots.")
    parser.add_argument("--size", type=str, default="large", help="Size of the problem.")
    parser.add_argument("--noise", type=float, default=0.1, help="Perturbation scale.")
    parser.add_argument("--seed", type=int, default=1, help="Random seed.")
    parser.add_argument("--verbose", action="store_true", help="Verbose mode.", default=False)
    parser.add_argument(
        "--save-results",
        action="store_true",
        help="Save the printed benchmark timing summary to a compact .npz file.",
        default=False,
    )
    parser.add_argument(
        "--results-dir",
        type=str,
        default="benchmark/results",
        help="Directory used when --save-results is enabled.",
    )


def add_common_benchmark_args(parser, solver_help):
    parser.add_argument("--solver", type=str, default="OSQP", help=solver_help)
    add_common_runtime_args(parser)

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
        default="well_conditioned",
        choices=["well_conditioned", "random"],
        help="Benchmark data construction mode. 'well_conditioned' is recommended for cleaner solver/gradient comparisons.",
    )


def add_cvxpylayers_reference_args(parser):
    parser.add_argument(
        "--use-cvxpylayers-references",
        action="store_true",
        default=False,
        help="Load saved SCS/Clarabel cvxpylayers references instead of rerunning cvxpylayers.",
    )
    parser.add_argument(
        "--reference-dir",
        type=str,
        default="benchmark/results/references",
        help="Directory containing ref_* cvxpylayers reference files.",
    )


def add_sweep_args(parser):
    parser.add_argument("--dry-run", action="store_true", default=False, help="Print the experiment plan and exit.")
    parser.add_argument(
        "--sleep-seconds",
        type=float,
        default=3.0,
        help="Seconds to sleep between experiments.",
    )


def print_shared_experiment_args(base_args: dict, results_dir: pathlib.Path):
    print(
        "Shared benchmark args: "
        f"samples={base_args['samples']} "
        f"n_cores={base_args['n_cores']} "
        f"size={base_args['size']} "
        f"noise={base_args['noise']} "
        f"seed={base_args['seed']} "
        f"verbose={base_args['verbose']} "
        f"save_results={base_args['save_results']} "
        f"sleep_seconds={base_args['sleep_seconds']} "
        f"results_dir={results_dir}"
    )


def apply_problem_size(args):
    if args.size == "large":
        # number of inequality constraints (m), number of variables (n), number of equality constraints (p)
        args.m, args.n, args.p = 1000, 700, 400
    elif args.size == "medium":
        args.m, args.n, args.p = 700, 490, 280
    elif args.size == "small":
        args.m, args.n, args.p = 250, 175, 100
    elif args.size == "xsmall":
        args.m, args.n, args.p = 100, 70, 40
    else:
        raise ValueError(f"Invalid size: {args.size}. Choose from {['large', 'medium', 'small', 'xsmall']}")


def format_float_for_path(value: float) -> str:
    if value == 0:
        return "0"
    if float(value).is_integer():
        return str(int(value))
    return f"{value:g}".replace("+", "").replace(".", "p")


def expand_experiment_group(group_name: str, base: dict, grid: dict) -> list[dict]:
    keys = list(grid.keys())
    values = [grid[key] for key in keys]
    experiments = []
    for combo in itertools.product(*values):
        cfg = dict(base)
        cfg.update(dict(zip(keys, combo)))
        cfg["group"] = group_name
        experiments.append(cfg)
    return experiments


def print_experiment_plan(experiments, describe_experiment):
    print(f"Planned experiments: {len(experiments)}")
    for idx, exp in enumerate(experiments, start=1):
        print(f"[{idx:03d}] {describe_experiment(exp)}")


def run_experiment_sweep(experiments, make_namespace, run_single, results_dir, describe_experiment, sleep_seconds=0.0):
    print(f"Results directory: {results_dir}")

    n_pass = 0
    n_fail = 0

    for idx, exp in enumerate(experiments, start=1):
        run_args = make_namespace(exp, results_dir)
        experiment_label = describe_experiment(exp)

        print("\n" + "#" * 90)
        print(f"Running experiment {idx}/{len(experiments)}: {experiment_label}")
        print("#" * 90)
        try:
            run_single(run_args)
            n_pass += 1
        except Exception as exc:
            n_fail += 1
            print(f"[ERROR] {experiment_label} failed: {repr(exc)}")

        if idx < len(experiments) and sleep_seconds > 0:
            print(f"Sleeping {sleep_seconds:.1f}s before the next experiment...")
            time.sleep(sleep_seconds)

    print("\n" + "=" * 90)
    print(f"Sweep complete | pass={n_pass} fail={n_fail} | results={results_dir}")
    print("=" * 90)


def shared_experiment_results_dir(results_root: pathlib.Path, size: str, samples: int, noise: float, seed: int, subdir: str) -> pathlib.Path:
    del size, samples, noise, seed
    shared_dir = results_root / subdir
    shared_dir.mkdir(parents=True, exist_ok=True)
    return shared_dir


def _short_data_mode(data_mode: str) -> str:
    if data_mode == "well_conditioned":
        return "well"
    return str(data_mode)


def benchmark_result_stem(args, benchmark_type: str) -> str:
    """Build a compact filename stem from the experiment-defining settings."""
    bench_name = {
        "benchmark_value_layer": "value",
        "benchmark_layer": "layer",
    }.get(benchmark_type, benchmark_type)
    parts = [
        bench_name,
        args.problem_type.lower(),
        args.solver.lower(),
        args.matrix_format,
        _short_data_mode(args.data_mode),
        args.size,
    ]

    if benchmark_type == "benchmark_layer":
        if bool(getattr(args, "reduced_kkt", False)):
            parts.append("rkkt")
        regularization_eps = float(getattr(args, "regularization_eps", 0.0))
        if regularization_eps != 0.0:
            parts.append(f"reg{format_float_for_path(regularization_eps)}")
        adjoint_mode = getattr(args, "adjoint_mode", None)
        if adjoint_mode not in (None, "auto"):
            parts.append(str(adjoint_mode))

    return "_".join(parts)


def _to_serializable(value):
    if isinstance(value, dict):
        return {str(k): _to_serializable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_serializable(v) for v in value]
    if isinstance(value, pathlib.Path):
        return str(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value

def _save_benchmark_results(
    args,
    benchmark_type,
    mode_results,
    rows,
    cvxpylayers_summary,
    cvxpylayers_reference_summaries=None,
):
    if not args.save_results:
        return

    summary_arrays = {
        "mode": np.array([row[0] for row in rows]),
        "wall_time": np.array([row[1] for row in rows], dtype=float),
        "speedup_percent": np.array([row[2] for row in rows], dtype=float),
        "forward_time": np.array([row[3] for row in rows], dtype=float),
        "canon_time": np.array([row[4] for row in rows], dtype=float),
        "solve_time": np.array([row[5] for row in rows], dtype=float),
        "backward_time": np.array([row[6] for row in rows], dtype=float),
        "effective_cores_mean": np.array([row[7] for row in rows], dtype=float),
        "effective_cores_peak": np.array([row[8] for row in rows], dtype=float),
        "system_memory_peak_mb": np.array([row[9] for row in rows], dtype=float),
        "system_memory_peak_delta_mb": np.array([row[10] for row in rows], dtype=float),
    }

    for mode_name, result in mode_results.items():
        summary_arrays[f"{mode_name}_loss"] = result["loss_batch"]
        summary_arrays[f"{mode_name}_solution"] = result["solution_batch"]
        summary_arrays[f"{mode_name}_q_grad"] = result["q_grad"]
        summary_arrays[f"{mode_name}_h_grad"] = result["h_grad"]
        summary_arrays[f"{mode_name}_b_grad"] = result["b_grad"]
        summary_arrays[f"{mode_name}_cpu_mean_percent"] = np.array(
            [result["cpu_mean_percent"]], dtype=float
        )
        summary_arrays[f"{mode_name}_cpu_peak_percent"] = np.array(
            [result["cpu_peak_percent"]], dtype=float
        )
        summary_arrays[f"{mode_name}_system_memory_baseline_mb"] = np.array(
            [result["system_memory_baseline_mb"]], dtype=float
        )
        summary_arrays[f"{mode_name}_system_memory_mean_mb"] = np.array(
            [result["system_memory_mean_mb"]], dtype=float
        )
        summary_arrays[f"{mode_name}_system_memory_peak_mb"] = np.array(
            [result["system_memory_peak_mb"]], dtype=float
        )
        summary_arrays[f"{mode_name}_system_memory_mean_delta_mb"] = np.array(
            [result["system_memory_mean_delta_mb"]], dtype=float
        )
        summary_arrays[f"{mode_name}_system_memory_peak_delta_mb"] = np.array(
            [result["system_memory_peak_delta_mb"]], dtype=float
        )

    if cvxpylayers_summary is not None:
        summary_arrays["cvxpylayers_forward_time"] = np.array(
            [cvxpylayers_summary["forward_time"]], dtype=float
        )
        summary_arrays["cvxpylayers_backward_time"] = np.array(
            [cvxpylayers_summary["backward_time"]], dtype=float
        )
        summary_arrays["cvxpylayers_cpu_mean_percent"] = np.array(
            [cvxpylayers_summary["cpu_mean_percent"]], dtype=float
        )
        summary_arrays["cvxpylayers_cpu_peak_percent"] = np.array(
            [cvxpylayers_summary["cpu_peak_percent"]], dtype=float
        )
        summary_arrays["cvxpylayers_effective_cores_mean"] = np.array(
            [cvxpylayers_summary["effective_cores_mean"]], dtype=float
        )
        summary_arrays["cvxpylayers_effective_cores_peak"] = np.array(
            [cvxpylayers_summary["effective_cores_peak"]], dtype=float
        )
        summary_arrays["cvxpylayers_system_memory_baseline_mb"] = np.array(
            [cvxpylayers_summary["system_memory_baseline_mb"]], dtype=float
        )
        summary_arrays["cvxpylayers_system_memory_mean_mb"] = np.array(
            [cvxpylayers_summary["system_memory_mean_mb"]], dtype=float
        )
        summary_arrays["cvxpylayers_system_memory_peak_mb"] = np.array(
            [cvxpylayers_summary["system_memory_peak_mb"]], dtype=float
        )
        summary_arrays["cvxpylayers_system_memory_mean_delta_mb"] = np.array(
            [cvxpylayers_summary["system_memory_mean_delta_mb"]], dtype=float
        )
        summary_arrays["cvxpylayers_system_memory_peak_delta_mb"] = np.array(
            [cvxpylayers_summary["system_memory_peak_delta_mb"]], dtype=float
        )
        summary_arrays["cvxpylayers_loss"] = cvxpylayers_summary["loss"]
        summary_arrays["cvxpylayers_solution"] = cvxpylayers_summary["solution"]
        summary_arrays["cvxpylayers_q_grad"] = cvxpylayers_summary["q_grad"]
        summary_arrays["cvxpylayers_h_grad"] = cvxpylayers_summary["h_grad"]
        summary_arrays["cvxpylayers_b_grad"] = cvxpylayers_summary["b_grad"]
        for key, value in cvxpylayers_summary.get("summary", {}).items():
            summary_arrays[f"cvxpylayers_{key}"] = np.array([value], dtype=float)

    if cvxpylayers_reference_summaries is not None:
        for solver_name in CVXPYLAYER_REFERENCE_SOLVERS:
            reference_key = solver_name.lower()
            summary_arrays[f"cvxpylayers_{reference_key}_reference_loaded"] = np.array(
                [reference_key in cvxpylayers_reference_summaries],
                dtype=bool,
            )

    for reference_key, reference_summary in (cvxpylayers_reference_summaries or {}).items():
        prefix = f"cvxpylayers_{reference_key}_reference"
        summary_arrays[f"{prefix}_forward_time"] = np.array(
            [reference_summary["forward_time"]], dtype=float
        )
        summary_arrays[f"{prefix}_backward_time"] = np.array(
            [reference_summary["backward_time"]], dtype=float
        )
        summary_arrays[f"{prefix}_cpu_mean_percent"] = np.array(
            [reference_summary["cpu_mean_percent"]], dtype=float
        )
        summary_arrays[f"{prefix}_cpu_peak_percent"] = np.array(
            [reference_summary["cpu_peak_percent"]], dtype=float
        )
        summary_arrays[f"{prefix}_effective_cores_mean"] = np.array(
            [reference_summary["effective_cores_mean"]], dtype=float
        )
        summary_arrays[f"{prefix}_effective_cores_peak"] = np.array(
            [reference_summary["effective_cores_peak"]], dtype=float
        )
        summary_arrays[f"{prefix}_system_memory_peak_mb"] = np.array(
            [reference_summary["system_memory_peak_mb"]], dtype=float
        )
        summary_arrays[f"{prefix}_system_memory_peak_delta_mb"] = np.array(
            [reference_summary["system_memory_peak_delta_mb"]], dtype=float
        )
        summary_arrays[f"{prefix}_path"] = np.array([reference_summary["path"]])
        for key, value in reference_summary.get("summary", {}).items():
            summary_arrays[f"{prefix}_{key}"] = np.array([value], dtype=float)

    output_dir = pathlib.Path(args.results_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    result_path = output_dir / f"{benchmark_result_stem(args, benchmark_type)}.npz"
    np.savez_compressed(result_path, **summary_arrays)
    print(f"Saved benchmark summary to {result_path}")
