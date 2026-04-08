import cvxpy as cp
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from lapso.diffapqp.layer import Layer
from lapso.diffapqp.value_layer import ValueFuncLayer


def _make_box_qp():
    x = cp.Variable(2, name="x")
    q = cp.Parameter(2, name="q")
    prob = cp.Problem(
        cp.Minimize(0.5 * cp.sum_squares(x) + q @ x),
        [x >= 0, x <= 10],
    )
    return prob, q


def _make_box_lp():
    x = cp.Variable(2, name="x")
    q = cp.Parameter(2, name="q")
    prob = cp.Problem(
        cp.Minimize(q @ x),
        [x >= 0, x <= 1],
    )
    return prob, q


def _make_matrix_box_qp():
    X = cp.Variable((2, 2), name="X")
    Q = cp.Parameter((2, 2), name="Q")
    prob = cp.Problem(
        cp.Minimize(0.5 * cp.sum_squares(X) + cp.sum(cp.multiply(Q, X))),
        [X >= 0, X <= 10],
    )
    return prob, Q


def _central_difference(fn, point, direction, eps=1e-5):
    return (fn(point + eps * direction) - fn(point - eps * direction)) / (2 * eps)


def _cvxpy_value_fn(prob, q_param, solver="OSQP"):
    def value_fn(q_value):
        q_param.value = q_value
        return prob.solve(solver=solver, eps_abs=1e-9, eps_rel=1e-9, polishing=True)

    return value_fn


def _cvxpy_solution_loss_fn(prob, q_param, solver="OSQP"):
    def solution_loss_fn(q_value):
        q_param.value = q_value
        prob.solve(solver=solver, eps_abs=1e-9, eps_rel=1e-9, polishing=True)
        return float(np.sum(prob.var_dict["x"].value))

    return solution_loss_fn


def _cvxpy_matrix_value_fn(prob, q_param, solver="OSQP"):
    def value_fn(q_value):
        q_param.value = q_value
        return prob.solve(solver=solver, eps_abs=1e-9, eps_rel=1e-9, polishing=True)

    return value_fn


def _cvxpy_matrix_solution_loss_fn(prob, q_param, solver="OSQP"):
    def solution_loss_fn(q_value):
        q_param.value = q_value
        prob.solve(solver=solver, eps_abs=1e-9, eps_rel=1e-9, polishing=True)
        return float(np.sum(prob.var_dict["X"].value))

    return solution_loss_fn


def test_value_layer_preserves_matrix_variable_shape():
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


def test_value_layer_gradient_matches_finite_difference_vector_qp():
    prob, q = _make_box_qp()
    q_np = np.array([[-1.0, -2.0]], dtype=np.float64)
    direction = np.array([0.25, -0.75], dtype=np.float64)
    q_t = torch.tensor(q_np, dtype=torch.double, requires_grad=True)

    layer = ValueFuncLayer(prob, max_n_cores=1)
    value, *_ = layer({"q": q_t}, solver="OSQP")
    value.sum().backward()

    autograd_directional = float(q_t.grad.detach().numpy()[0] @ direction)
    finite_difference = _central_difference(_cvxpy_value_fn(prob, q), q_np[0], direction)

    np.testing.assert_allclose(autograd_directional, finite_difference, rtol=1e-4, atol=1e-5)


def test_value_layer_gradient_matches_finite_difference_vector_lp():
    prob, q = _make_box_lp()
    q_np = np.array([[-1.0, -2.0]], dtype=np.float64)
    direction = np.array([0.25, -0.75], dtype=np.float64)
    q_t = torch.tensor(q_np, dtype=torch.double, requires_grad=True)

    layer = ValueFuncLayer(prob, max_n_cores=1)
    value, primal, *_ = layer({"q": q_t}, solver="OSQP")
    value.sum().backward()

    autograd_directional = float(q_t.grad.detach().numpy()[0] @ direction)
    finite_difference = _central_difference(_cvxpy_value_fn(prob, q), q_np[0], direction)

    np.testing.assert_allclose(primal["x"].detach().numpy(), np.ones((1, 2)), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(autograd_directional, finite_difference, rtol=1e-4, atol=1e-5)


def test_value_layer_gradient_matches_finite_difference_matrix_qp():
    prob, Q = _make_matrix_box_qp()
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
    finite_difference = _central_difference(_cvxpy_matrix_value_fn(prob, Q), Q_np[0], direction)

    np.testing.assert_allclose(autograd_directional, finite_difference, rtol=1e-4, atol=1e-5)


def test_solution_layer_gradient_matches_finite_difference_vector_qp_full_kkt():
    prob, q = _make_box_qp()
    q_np = np.array([[-1.0, -2.0]], dtype=np.float64)
    direction = np.array([0.25, -0.75], dtype=np.float64)
    q_t = torch.tensor(q_np, dtype=torch.double, requires_grad=True)

    layer = Layer(prob, max_n_cores=1)
    primal, *_ = layer({"q": q_t}, solver="OSQP", reduced_kkt=False, mode="spsolve")
    primal["x"].sum().backward()

    autograd_directional = float(q_t.grad.detach().numpy()[0] @ direction)
    finite_difference = _central_difference(_cvxpy_solution_loss_fn(prob, q), q_np[0], direction)

    np.testing.assert_allclose(autograd_directional, finite_difference, rtol=1e-4, atol=1e-5)


def test_solution_layer_gradient_matches_finite_difference_vector_qp_reduced_kkt():
    prob, q = _make_box_qp()
    q_np = np.array([[-1.0, -2.0]], dtype=np.float64)
    direction = np.array([0.25, -0.75], dtype=np.float64)
    q_t = torch.tensor(q_np, dtype=torch.double, requires_grad=True)

    layer = Layer(prob, max_n_cores=1)
    primal, *_ = layer({"q": q_t}, solver="OSQP", reduced_kkt=True)
    primal["x"].sum().backward()

    autograd_directional = float(q_t.grad.detach().numpy()[0] @ direction)
    finite_difference = _central_difference(_cvxpy_solution_loss_fn(prob, q), q_np[0], direction)

    np.testing.assert_allclose(autograd_directional, finite_difference, rtol=1e-4, atol=1e-5)


def test_solution_layer_gradient_matches_finite_difference_matrix_qp_reduced_kkt():
    prob, Q = _make_matrix_box_qp()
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
    finite_difference = _central_difference(_cvxpy_matrix_solution_loss_fn(prob, Q), Q_np[0], direction)

    np.testing.assert_allclose(autograd_directional, finite_difference, rtol=1e-4, atol=1e-5)


def test_solution_layer_lp_reduced_kkt_runs_and_matches_piecewise_constant_solution():
    prob, _ = _make_box_lp()
    q_np = np.array([[-1.0, -2.0]], dtype=np.float64)
    q_t = torch.tensor(q_np, dtype=torch.double, requires_grad=True)

    layer = Layer(prob, max_n_cores=1)
    primal, *_ = layer({"q": q_t}, solver="OSQP", reduced_kkt=True)
    primal["x"].sum().backward()

    np.testing.assert_allclose(primal["x"].detach().numpy(), np.ones((1, 2)), rtol=1e-6, atol=1e-6)
    assert tuple(q_t.grad.shape) == (1, 2)
    assert torch.isfinite(q_t.grad).all()


def test_warm_update_cache_empty_then_reused_no_crash():
    prob, _ = _make_box_qp()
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
