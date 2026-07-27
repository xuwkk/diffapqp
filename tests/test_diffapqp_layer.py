import os
import pathlib
import subprocess
import sys

import cvxpy as cp
import numpy as np
import pytest

torch = pytest.importorskip("torch")

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lao.diffapqp import value_layer as value_layer_module
from lao.diffapqp.layer import Layer
from lao.diffapqp.value_layer import ValueFuncLayer
from diffapqp_test_helpers import (
    central_difference,
    cvxpy_solution_sum_fn,
    make_box_lp,
    make_box_qp,
    make_matrix_box_qp,
)


def test_solution_layer_gradient_matches_finite_difference_vector_qp_full_kkt():
    prob, q = make_box_qp()
    q_np = np.array([[-1.0, -2.0]], dtype=np.float64)
    direction = np.array([0.25, -0.75], dtype=np.float64)
    q_t = torch.tensor(q_np, dtype=torch.double, requires_grad=True)

    layer = Layer(prob, max_n_cores=1)
    primal, *_ = layer({"q": q_t}, solver="OSQP", reduced_kkt=False, mode="spsolve")
    primal["x"].sum().backward()

    autograd_directional = float(q_t.grad.detach().numpy()[0] @ direction)
    finite_difference = central_difference(cvxpy_solution_sum_fn(prob, q, "x"), q_np[0], direction)

    np.testing.assert_allclose(autograd_directional, finite_difference, rtol=1e-4, atol=1e-5)


def test_solution_layer_gradient_matches_finite_difference_vector_qp_reduced_kkt():
    prob, q = make_box_qp()
    q_np = np.array([[-1.0, -2.0]], dtype=np.float64)
    direction = np.array([0.25, -0.75], dtype=np.float64)
    q_t = torch.tensor(q_np, dtype=torch.double, requires_grad=True)

    layer = Layer(prob, max_n_cores=1)
    primal, *_ = layer({"q": q_t}, solver="OSQP", reduced_kkt=True)
    primal["x"].sum().backward()

    autograd_directional = float(q_t.grad.detach().numpy()[0] @ direction)
    finite_difference = central_difference(cvxpy_solution_sum_fn(prob, q, "x"), q_np[0], direction)

    np.testing.assert_allclose(autograd_directional, finite_difference, rtol=1e-4, atol=1e-5)


def test_solution_layer_gradient_matches_finite_difference_matrix_qp_reduced_kkt():
    prob, Q = make_matrix_box_qp()
    Q_np = np.array(
        [[[-1.0, -2.0], [-0.5, -1.5]]],
        dtype=np.float64,
    )
    direction = np.array([[0.25, -0.75], [0.5, -0.125]], dtype=np.float64)
    Q_t = torch.tensor(Q_np, dtype=torch.double, requires_grad=True)

    layer = Layer(prob, max_n_cores=1)
    primal, *_ = layer({"Q": Q_t}, solver="OSQP", reduced_kkt=True)
    primal["X"].sum().backward()

    autograd_directional = float(np.sum(Q_t.grad.detach().numpy()[0] * direction))
    finite_difference = central_difference(cvxpy_solution_sum_fn(prob, Q, "X"), Q_np[0], direction)

    np.testing.assert_allclose(autograd_directional, finite_difference, rtol=1e-4, atol=1e-5)


def test_solution_layer_lp_reduced_kkt_runs_and_matches_piecewise_constant_solution():
    prob, _ = make_box_lp()
    q_np = np.array([[-1.0, -2.0]], dtype=np.float64)
    q_t = torch.tensor(q_np, dtype=torch.double, requires_grad=True)

    layer = Layer(prob, max_n_cores=1)
    primal, *_ = layer({"q": q_t}, solver="OSQP", reduced_kkt=True)
    primal["x"].sum().backward()

    np.testing.assert_allclose(primal["x"].detach().numpy(), np.ones((1, 2)), rtol=1e-6, atol=1e-6)
    assert tuple(q_t.grad.shape) == (1, 2)
    assert torch.isfinite(q_t.grad).all()


def test_warm_update_cache_empty_then_reused_no_crash():
    prob, _ = make_box_qp()
    q_t = torch.tensor(
        [[-1.0, -2.0], [-1.5, -0.5]],
        dtype=torch.double,
        requires_grad=True,
    )

    layer = ValueFuncLayer(prob, max_n_cores=1)
    value_first, primal_first, *_ = layer(
        {"q": q_t},
        idx_list=[0, 1],
        warm_start=True,
        update=True,
        solver="OSQP",
    )
    value_second, primal_second, *_ = layer(
        {"q": q_t},
        idx_list=[0, 1],
        warm_start=True,
        update=True,
        solver="OSQP",
    )

    np.testing.assert_allclose(
        value_first.detach().numpy(),
        value_second.detach().numpy(),
        rtol=1e-6,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        primal_first["x"].detach().numpy(),
        primal_second["x"].detach().numpy(),
        rtol=1e-6,
        atol=1e-6,
    )


def test_solution_layer_preserves_matrix_variable_and_parameter_gradient_shapes():
    X = cp.Variable((2, 2), name="X")
    Q = cp.Parameter((2, 2), name="Q")
    prob = cp.Problem(
        cp.Minimize(0.5 * cp.sum_squares(X) + cp.sum(cp.multiply(Q, X))),
        [X >= 0],
    )
    Q_t = torch.tensor(
        [
            [[1.0, -2.0], [0.5, -1.5]],
            [[0.25, -0.75], [1.25, -1.0]],
        ],
        dtype=torch.double,
        requires_grad=True,
    )

    layer = Layer(prob, max_n_cores=1)
    primal, *_ = layer({"Q": Q_t}, solver="OSQP")
    primal["X"].sum().backward()

    assert tuple(primal["X"].shape) == (2, 2, 2)
    assert tuple(Q_t.grad.shape) == (2, 2, 2)


@pytest.mark.parametrize("reduced_kkt", [False, True])
def test_solution_layer_thread_parallel_gradients_match_serial(
    monkeypatch,
    reduced_kkt,
):
    prob, _ = make_box_qp()
    q_np = np.array(
        [[-1.0, -2.0], [-1.5, -0.5]],
        dtype=np.float64,
    )

    q_serial = torch.tensor(q_np, dtype=torch.double, requires_grad=True)
    serial_layer = Layer(prob, max_n_cores=1)
    primal_serial, *_ = serial_layer(
        {"q": q_serial},
        solver="OSQP",
        reduced_kkt=reduced_kkt,
        mode="spsolve",
    )
    primal_serial["x"].sum().backward()

    monkeypatch.setattr(
        value_layer_module,
        "_should_use_fork_backward_pool",
        lambda: False,
    )
    q_parallel = torch.tensor(q_np, dtype=torch.double, requires_grad=True)
    parallel_layer = Layer(prob, max_n_cores=2)
    try:
        assert parallel_layer.backward_pool is not None
        assert parallel_layer.backward_pool_start_method == "thread"

        primal_parallel, *_ = parallel_layer(
            {"q": q_parallel},
            solver="OSQP",
            reduced_kkt=reduced_kkt,
            mode="spsolve",
        )
        primal_parallel["x"].sum().backward()

        np.testing.assert_allclose(
            primal_parallel["x"].detach().numpy(),
            primal_serial["x"].detach().numpy(),
            rtol=1e-7,
            atol=1e-8,
        )
        np.testing.assert_allclose(
            q_parallel.grad.detach().numpy(),
            q_serial.grad.detach().numpy(),
            rtol=1e-7,
            atol=1e-8,
        )
    finally:
        parallel_layer.close()
        serial_layer.close()

    assert parallel_layer.forward_pool is None
    assert parallel_layer.backward_pool is None


def test_solution_layer_thread_pool_runs_without_main_guard(tmp_path):
    script_path = tmp_path / "thread_pool_without_main_guard.py"
    script_path.write_text(
        """
import os

import cvxpy as cp
import torch

from lao.diffapqp import value_layer as value_layer_module
from lao.diffapqp.layer import Layer

value_layer_module._should_use_fork_backward_pool = lambda: False

x = cp.Variable(2, name="x")
q = cp.Parameter(2, name="q")
problem = cp.Problem(
    cp.Minimize(0.5 * cp.sum_squares(x) + q @ x),
    [x >= 0, x <= 10],
)
q_tensor = torch.tensor(
    [[-1.0, -2.0], [-1.5, -0.5]],
    dtype=torch.double,
    requires_grad=True,
)

layer = Layer(problem, max_n_cores=2)
try:
    assert layer.backward_pool_start_method == "thread"
    worker_pid = layer.backward_pool.apply(os.getpid)
    assert worker_pid == os.getpid()

    primal, *_ = layer(
        {"q": q_tensor},
        solver="OSQP",
        reduced_kkt=True,
        mode="spsolve",
    )
    primal["x"].sum().backward()
    assert torch.isfinite(q_tensor.grad).all()
finally:
    layer.close()

print("thread-pool-no-guard-ok")
""".lstrip(),
        encoding="utf-8",
    )

    env = os.environ.copy()
    existing_pythonpath = env.get("PYTHONPATH")
    env["PYTHONPATH"] = (
        str(REPO_ROOT)
        if not existing_pythonpath
        else os.pathsep.join((str(REPO_ROOT), existing_pythonpath))
    )
    result = subprocess.run(
        [sys.executable, str(script_path)],
        cwd=REPO_ROOT,
        env=env,
        text=True,
        capture_output=True,
        timeout=60,
        check=False,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert "thread-pool-no-guard-ok" in result.stdout


@pytest.mark.skipif(
    not sys.platform.startswith("linux"),
    reason="Linux-specific fork compatibility check",
)
def test_solution_layer_parallel_linux_keeps_fork_pool():
    prob, _ = make_box_qp()
    q_t = torch.tensor(
        [[-1.0, -2.0], [-1.5, -0.5]],
        dtype=torch.double,
        requires_grad=True,
    )

    layer = Layer(prob, max_n_cores=2)
    try:
        assert layer.backward_pool_start_method == "fork"
        primal, *_ = layer(
            {"q": q_t},
            solver="OSQP",
            reduced_kkt=True,
            mode="spsolve",
        )
        primal["x"].sum().backward()
        assert torch.isfinite(q_t.grad).all()
    finally:
        layer.close()
