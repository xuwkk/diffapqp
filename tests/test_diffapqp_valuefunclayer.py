import pathlib
import sys

import cvxpy as cp
import numpy as np
import pytest

torch = pytest.importorskip("torch")

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lao.diffapqp import value_layer as value_layer_module
from lao.diffapqp.value_layer import ValueFuncLayer
from diffapqp_test_helpers import (
    central_difference,
    cvxpy_value_fn,
    make_box_qp,
    make_matrix_box_qp,
)


# Purpose: ensure the public forward API preserves original matrix variable and
# parameter shapes when the layer is called on a batch.
def test_valuefunc_layer_preserves_matrix_variable_shape():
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

    layer = ValueFuncLayer(prob, max_n_cores=1)
    value, primal, *_ = layer({"Q": Q_t}, solver="OSQP")
    value.sum().backward()

    assert tuple(value.shape) == (2,)
    assert tuple(primal["X"].shape) == (2, 2, 2)
    assert tuple(Q_t.grad.shape) == (2, 2, 2)


# Purpose: compare the returned value batch against directly solving the
# original CVXPY problem sample by sample.
def test_valuefunc_layer_matches_cvxpy_value_batch():
    prob, q = make_box_qp()
    q_batch = np.array(
        [
            [-1.0, -2.0],
            [0.5, -1.5],
        ],
        dtype=np.float64,
    )
    q_t = torch.tensor(q_batch, dtype=torch.double, requires_grad=True)

    layer = ValueFuncLayer(prob, max_n_cores=1)
    value_batch, *_ = layer({"q": q_t}, solver="OSQP")

    expected_values = []
    for i in range(q_batch.shape[0]):
        q.value = q_batch[i]
        expected_values.append(
            prob.solve(solver=cp.OSQP, eps_abs=1e-9, eps_rel=1e-9, polishing=True)
        )

    np.testing.assert_allclose(
        value_batch.detach().numpy(),
        np.asarray(expected_values),
        rtol=1e-6,
        atol=1e-7,
    )


# Purpose: verify value-function gradients for a simple vector QP against a
# central finite-difference directional derivative.
def test_valuefunc_layer_gradient_matches_finite_difference_vector_qp():
    x = cp.Variable(2, name="x")
    q = cp.Parameter(2, name="q")
    c = cp.Parameter(name="c")
    prob = cp.Problem(
        cp.Minimize(0.5 * cp.sum_squares(x) + q @ x + c),
        [x >= 0, x <= 10],
    )
    q_np = np.array([[-1.0, -2.0]], dtype=np.float64)
    c_np = np.array([0.7], dtype=np.float64)
    direction = np.array([0.25, -0.75], dtype=np.float64)
    q_t = torch.tensor(q_np, dtype=torch.double, requires_grad=True)
    c_t = torch.tensor(c_np, dtype=torch.double, requires_grad=True)

    layer = ValueFuncLayer(prob, max_n_cores=1)
    value, *_ = layer({"q": q_t, "c": c_t}, solver="OSQP")
    value.sum().backward()

    autograd_directional = float(q_t.grad.detach().numpy()[0] @ direction)
    q.value = q_np[0]
    c.value = c_np[0]
    finite_difference = central_difference(cvxpy_value_fn(prob, q), q_np[0], direction)

    np.testing.assert_allclose(autograd_directional, finite_difference, rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(c_t.grad.detach().numpy(), np.ones_like(c_np), rtol=1e-8, atol=1e-8)


# Purpose: verify the matrix-parameter flatten/unflatten path by checking a
# matrix-shaped QP gradient against finite differences.
def test_valuefunc_layer_gradient_matches_finite_difference_matrix_qp():
    prob, Q = make_matrix_box_qp()
    Q_np = np.array(
        [[[-1.0, -2.0], [-0.5, -1.5]]],
        dtype=np.float64,
    )
    direction = np.array([[0.25, -0.75], [0.5, -0.125]], dtype=np.float64)
    Q_t = torch.tensor(Q_np, dtype=torch.double, requires_grad=True)

    layer = ValueFuncLayer(prob, max_n_cores=1)
    value, *_ = layer({"Q": Q_t}, solver="OSQP")
    value.sum().backward()

    autograd_directional = float(np.sum(Q_t.grad.detach().numpy()[0] * direction))
    finite_difference = central_difference(cvxpy_value_fn(prob, Q), Q_np[0], direction)

    np.testing.assert_allclose(autograd_directional, finite_difference, rtol=1e-4, atol=1e-5)


def test_valuefunc_parallel_nonfork_platform_uses_threads_only(monkeypatch):
    monkeypatch.setattr(
        value_layer_module,
        "_should_use_fork_backward_pool",
        lambda: False,
    )
    prob, _ = make_box_qp()
    q_t = torch.tensor(
        [[-1.0, -2.0], [-1.5, -0.5]],
        dtype=torch.double,
        requires_grad=True,
    )

    layer = ValueFuncLayer(prob, max_n_cores=2)
    try:
        assert layer.forward_pool is not None
        assert layer.backward_pool is None
        assert layer.backward_pool_start_method is None

        value, *_ = layer({"q": q_t}, solver="OSQP")
        value.sum().backward()

        assert torch.isfinite(value).all()
        assert torch.isfinite(q_t.grad).all()
    finally:
        layer.close()

    assert layer.forward_pool is None


@pytest.mark.skipif(
    not sys.platform.startswith("linux"),
    reason="Linux-specific fork compatibility check",
)
def test_valuefunc_parallel_linux_keeps_fork_pool():
    prob, _ = make_box_qp()
    layer = ValueFuncLayer(prob, max_n_cores=2)
    try:
        assert layer.forward_pool is not None
        assert layer.backward_pool is not None
        assert layer.backward_pool_start_method == "fork"
    finally:
        layer.close()
