import importlib.util
import pathlib
import sys

import cvxpy as cp
import numpy as np
import scipy.sparse as ssparse
import pytest

# Require a real cvxpy installation for this test module.
pytest.importorskip("cvxpy")

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
UTILS_PATH = REPO_ROOT / "lao" / "utils.py"
spec = importlib.util.spec_from_file_location("lao_utils", UTILS_PATH)
utils = importlib.util.module_from_spec(spec)
sys.modules["lao_utils"] = utils
spec.loader.exec_module(utils)


class _FakeMatrix:
    def __init__(self, array):
        self._array = np.asarray(array)

    @property
    def shape(self):
        return self._array.shape

    def __getitem__(self, key):
        return _FakeMatrix(self._array[key])

    def __array__(self, dtype=None):
        return np.asarray(self._array, dtype=dtype)

    def toarray(self):
        return self._array


class _FakeReducedA:
    def __init__(self, var_len):
        self.var_len = var_len


class _FakeVar:
    def __init__(self, name, shape):
        self._name = name
        self.shape = shape

    def name(self):
        return self._name


class _FakeParamQPProg:
    def __init__(
        self,
        constr_size,
        var_len,
        p_array,
        q_array,
        a_array,
        param_id_to_col,
        param_id_to_size,
        variables,
    ):
        self.constr_size = constr_size
        self.reduced_A = _FakeReducedA(var_len)
        self.P = _FakeMatrix(p_array)
        self.q = _FakeMatrix(q_array)
        self.A = _FakeMatrix(a_array)
        self.param_id_to_col = param_id_to_col
        self.param_id_to_size = param_id_to_size
        self.variables = variables


def _to_std_param_value(value):
    arr = np.asarray(value)
    if arr.ndim == 0:
        # Scalar parameters are represented as length-1 vectors in standard form.
        return np.array([arr.item()])
    if arr.ndim == 1:
        return arr
    # CVXPY canonicalization vectorizes matrix parameters in column-major order.
    return arr.reshape(-1, order="F")


def _solve_pair_and_compare(prob, param_values, rtol=1e-4, atol=1e-5):
    # Convert the original problem into the extracted and reconstructed standard form.
    std_prob, _, _ = utils.return_standard_form_in_cvxpy(
        prob, sparse=False, canonicalize_solver="OSQP"
    )
    
    # assign parameter
    for name, value in param_values.items():
        prob.param_dict[name].value = value
        # Standard-form parameters are flattened vectors.
        std_prob.param_dict[name].value = _to_std_param_value(value)

    solve_kwargs = {"solver": cp.OSQP, "eps_abs": 1e-7, "eps_rel": 1e-7, "max_iter": 20000}
    prob.solve(**solve_kwargs)        # solve original problem
    std_prob.solve(**solve_kwargs)    # solve standard form problem

    assert prob.status in ("optimal", "optimal_inaccurate")
    assert std_prob.status in ("optimal", "optimal_inaccurate")
    # Objective-value equivalence is the core end-to-end correctness check.
    np.testing.assert_allclose(prob.value, std_prob.value, rtol=rtol, atol=atol)


# -----------------------------------------------------------------------------
# APQP/APLP form validation tests
# -----------------------------------------------------------------------------


# Purpose: confirm a standard affine-parametric QP with RHS-only parameter dependence is accepted.
def test_validate_apqp_problem_accepts_rhs_parametric_qp():
    x = cp.Variable(2)
    q = cp.Parameter(2, name="q")
    b = cp.Parameter(1, name="b")
    h = cp.Parameter(2, name="h")

    prob = cp.Problem(
        cp.Minimize(0.5 * cp.sum_squares(x) + q @ x),
        [np.array([[1.0, -1.0]]) @ x == b, x <= h],
    )

    utils.validate_apqp_problem(prob)
    assert utils.is_apqp_problem(prob)


# Purpose: accept affine constraints even when parameters are syntactically on the left-hand side.
def test_validate_apqp_problem_accepts_rewritable_lhs_parameters():
    x = cp.Variable(2)
    p = cp.Parameter(2, name="p")
    c = np.array([1.0, 2.0])

    prob = cp.Problem(cp.Minimize(cp.sum_squares(x)), [p + x <= c])

    utils.validate_apqp_problem(prob)
    assert utils.is_apqp_problem(prob)


# Purpose: accept constant matrix multiplication of a variable-plus-parameter expression.
def test_validate_apqp_problem_accepts_constant_matrix_times_variable_plus_parameter():
    x = cp.Variable(2)
    p = cp.Parameter(2, name="p")
    b = cp.Parameter(1, name="b")
    A = np.array([[1.0, -2.0]])

    prob = cp.Problem(cp.Minimize(cp.sum_squares(x)), [A @ (x + p) == b])

    utils.validate_apqp_problem(prob)
    assert utils.is_apqp_problem(prob)


# Purpose: accept lower-bound inequalities written as x - p >= 0.
def test_validate_apqp_problem_accepts_parameterized_lower_bound():
    x = cp.Variable(2)
    p = cp.Parameter(2, name="p")

    prob = cp.Problem(cp.Minimize(cp.sum_squares(x)), [x - p >= 0])

    utils.validate_apqp_problem(prob)
    assert utils.is_apqp_problem(prob)


# Purpose: reject parameterized constraint matrices, e.g. G(theta) x <= h.
def test_validate_apqp_problem_rejects_parameterized_inequality_matrix():
    x = cp.Variable(2)
    a = cp.Parameter(2, name="a")
    prob = cp.Problem(cp.Minimize(cp.sum_squares(x)), [a @ x <= 1])

    with pytest.raises(ValueError, match="parameterized constraint matrices"):
        utils.validate_apqp_problem(prob)
    assert not utils.is_apqp_problem(prob)


# Purpose: reject non-affine constraints.
def test_validate_apqp_problem_rejects_nonaffine_constraints():
    x = cp.Variable(2)
    h = cp.Parameter(2, name="h")
    prob = cp.Problem(cp.Minimize(cp.sum_squares(x)), [cp.square(x) <= h])

    with pytest.raises(ValueError, match="QP/LP|not affine"):
        utils.validate_apqp_problem(prob)
    assert not utils.is_apqp_problem(prob)


# Purpose: reject parameterized quadratic matrices P(theta) in the objective.
def test_validate_apqp_problem_rejects_parameterized_quadratic_matrix():
    x = cp.Variable(2)
    P = cp.Parameter((2, 2), PSD=True, name="P")
    P.value = np.eye(2)
    prob = cp.Problem(cp.Minimize(0.5 * cp.quad_form(x, P)), [x <= 1])

    with pytest.raises(ValueError, match="parameterized quadratic matrices"):
        utils.validate_apqp_problem(prob, require_dpp=False)
    assert not utils.is_apqp_problem(prob, require_dpp=False)


# Purpose: reject mixed-integer problems for differentiable-layer use.
def test_validate_apqp_problem_rejects_discrete_variables():
    x = cp.Variable(integer=True)
    prob = cp.Problem(cp.Minimize(cp.square(x)), [x >= 0])

    with pytest.raises(ValueError, match="continuous problems"):
        utils.validate_apqp_problem(prob)
    assert not utils.is_apqp_problem(prob)


# -----------------------------------------------------------------------------
# Low-level extraction and bookkeeping tests for return_standard_form
# -----------------------------------------------------------------------------


# Purpose: confirm flattened-size bookkeeping matches scalar, vector, and matrix inputs.
def test_flattened_size_supports_scalar_vector_matrix():
    assert utils._flattened_size(()) == 1
    assert utils._flattened_size((3,)) == 3
    assert utils._flattened_size((2, 4)) == 8


# Purpose: verify unconstrained problems still return correctly sized objective and parameter blocks.
def test_return_standard_form_unconstrained_multi_var_multi_param(monkeypatch):
    no_var = 7  # x(2) + X(2x2) + s(scalar)
    total_param_cols = 7  # p1(1) + p2(2) + pmat(4)
    fake_prog = _FakeParamQPProg(
        constr_size=0,
        var_len=no_var,
        p_array=np.arange(no_var * no_var, dtype=float).reshape(no_var * no_var, 1),
        q_array=np.arange((no_var + 1) * (total_param_cols + 1), dtype=float).reshape(
            no_var + 1, total_param_cols + 1
        ),
        a_array=np.zeros((0, total_param_cols + 1)),
        param_id_to_col={1: 0, 2: 1, 3: 3},
        param_id_to_size={1: 1, 2: 2, 3: 4},
        variables=[_FakeVar("x", (2,)), _FakeVar("X", (2, 2)), _FakeVar("s", ())],
    )

    def _fake_return_compiler(_, **kwargs):
        return fake_prog, {1: "p1", 2: "p2", 3: "pmat"}, 0, [], []

    monkeypatch.setattr(utils, "return_compiler", _fake_return_compiler)

    P, q, Q, c, d, A, G, b, h, B, H, var_name_to_size, int_dim, bool_dim = utils.return_standard_form(
        prob=None
    )

    assert P.shape == (no_var, no_var)
    assert q.shape == (no_var,)
    assert c == fake_prog.q.toarray()[-1, -1]
    assert A.shape == (0, no_var)
    assert G.shape == (0, no_var)
    assert b.shape == (0,)
    assert h.shape == (0,)
    assert B["p1"].shape == (0, 1)
    assert H["p1"].shape == (0, 1)
    assert B["p2"].shape == (0, 2)
    assert H["p2"].shape == (0, 2)
    assert B["pmat"].shape == (0, 4)
    assert H["pmat"].shape == (0, 4)
    assert Q["p1"].shape == (no_var, 1)
    assert Q["p2"].shape == (no_var, 2)
    assert Q["pmat"].shape == (no_var, 4)
    assert d["p1"].shape == (1,)
    assert d["p2"].shape == (2,)
    assert d["pmat"].shape == (4,)
    assert var_name_to_size == {"x": 2, "X": 4, "s": 1}
    assert int_dim == []
    assert bool_dim == []


# Purpose: ensure the sentinel parameter id -1 is skipped without dropping later real parameters.
def test_return_standard_form_skips_only_sentinel_minus_one(monkeypatch):
    no_var = 2
    no_cons = 1

    fake_prog = _FakeParamQPProg(
        constr_size=no_cons,
        var_len=no_var,
        p_array=np.array([[1.0], [0.0], [0.0], [1.0]]),
        q_array=np.array(
            [
                [7.0, 17.0, 1.0],
                [11.0, 19.0, 2.0],
                [0.0, 0.0, 0.0],
            ]
        ),
        a_array=np.array(
            [
                [0.0, 0.0, 3.0],
                [0.0, 0.0, -2.0],
                [5.0, 6.0, -4.0],
            ]
        ),
        param_id_to_col={-1: 0, 10: 1},
        param_id_to_size={10: 1},
        variables=[_FakeVar("X", (2, 3)), _FakeVar("s", ())],
    )

    def _fake_return_compiler(_, **kwargs):
        return fake_prog, {10: "theta"}, 1, [0], []

    monkeypatch.setattr(utils, "return_compiler", _fake_return_compiler)

    P, q, Q, c, d, A, G, b, h, B, H, var_name_to_size, int_dim, bool_dim = utils.return_standard_form(
        prob=None
    )

    assert "theta" in Q
    assert "theta" in d
    assert "theta" in B
    assert "theta" in H
    assert Q["theta"].shape == (2, 1)
    assert d["theta"].shape == (1,)
    assert B["theta"].shape == (1, 1)
    assert H["theta"].shape == (0, 1)
    assert var_name_to_size == {"X": 6, "s": 1}
    assert int_dim == [0]
    assert bool_dim == []


# Purpose: check that equality/inequality blocks and parameter slices are split with the right signs.
def test_return_standard_form_constrained_multi_parameter_blocks(monkeypatch):
    no_var = 3
    no_cons = 4
    zero_dim = 2
    n_param_cols = 4

    a_tilde_expected = np.array(
        [
            [1.0, 2.0, 3.0],
            [4.0, 5.0, 6.0],
            [7.0, 8.0, 9.0],
            [10.0, 11.0, 12.0],
        ]
    )
    b_tilde_expected = np.array([13.0, 14.0, 15.0, 16.0])
    b_tilde_params = np.array(
        [
            [101.0, 102.0, 103.0, 104.0],
            [201.0, 202.0, 203.0, 204.0],
            [301.0, 302.0, 303.0, 304.0],
            [401.0, 402.0, 403.0, 404.0],
        ]
    )

    a_vectorized = a_tilde_expected.T.reshape(-1)
    a_raw = np.zeros((no_var * no_cons + no_cons, n_param_cols + 1))
    a_raw[: no_var * no_cons, -1] = a_vectorized
    a_raw[-no_cons:, :-1] = b_tilde_params
    a_raw[-no_cons:, -1] = b_tilde_expected

    q_tilde = np.array(
        [
            [11.0, 12.0, 13.0, 14.0],
            [21.0, 22.0, 23.0, 24.0],
            [31.0, 32.0, 33.0, 34.0],
        ]
    )
    q_raw = np.vstack(
        [np.hstack([q_tilde, np.array([[1.0], [2.0], [3.0]])]), np.zeros((1, n_param_cols + 1))]
    )

    fake_prog = _FakeParamQPProg(
        constr_size=no_cons,
        var_len=no_var,
        p_array=np.arange(no_var * no_var, dtype=float).reshape(no_var * no_var, 1),
        q_array=q_raw,
        a_array=a_raw,
        param_id_to_col={1: 0, -1: 1, 2: 2},
        param_id_to_size={1: 1, 2: 2},
        variables=[_FakeVar("x", (3,))],
    )

    def _fake_return_compiler(_, **kwargs):
        return fake_prog, {1: "alpha", 2: "beta"}, zero_dim, [], []

    monkeypatch.setattr(utils, "return_compiler", _fake_return_compiler)
    _, _, Q, c, d, A, G, b, h, B, H, _, _, _ = utils.return_standard_form(prob=None)

    np.testing.assert_allclose(A, a_tilde_expected[:zero_dim, :])
    np.testing.assert_allclose(G, -a_tilde_expected[zero_dim:, :])
    np.testing.assert_allclose(b, -b_tilde_expected[:zero_dim])
    np.testing.assert_allclose(h, b_tilde_expected[zero_dim:])

    np.testing.assert_allclose(B["alpha"], -b_tilde_params[:zero_dim, 0:1])
    np.testing.assert_allclose(H["alpha"], b_tilde_params[zero_dim:, 0:1])
    np.testing.assert_allclose(B["beta"], -b_tilde_params[:zero_dim, 2:4])
    np.testing.assert_allclose(H["beta"], b_tilde_params[zero_dim:, 2:4])
    np.testing.assert_allclose(Q["alpha"], q_tilde[:, 0:1])
    np.testing.assert_allclose(Q["beta"], q_tilde[:, 2:4])
    assert c == 0.0
    np.testing.assert_allclose(d["alpha"], np.array([0.0]))
    np.testing.assert_allclose(d["beta"], np.array([0.0, 0.0]))


# Purpose: verify the constant quadratic matrix is extracted correctly from a sparse CVXPY P map.
def test_return_standard_form_extracts_constant_p_from_sparse_map(monkeypatch):
    no_var = 3
    no_cons = 1
    p_map = np.zeros((no_var * no_var, 3))
    p_map[:, -1] = np.eye(no_var).reshape(-1)
    a_raw = np.zeros((no_var * no_cons + no_cons, 2))
    a_raw[: no_var * no_cons, -1] = np.array([1.0, 2.0, 3.0])
    a_raw[-no_cons:, -1] = 4.0

    fake_prog = _FakeParamQPProg(
        constr_size=no_cons,
        var_len=no_var,
        p_array=np.zeros((1, 1)),
        q_array=np.zeros((no_var + 1, 2)),
        a_array=a_raw,
        param_id_to_col={-1: 0},
        param_id_to_size={},
        variables=[_FakeVar("x", (3,))],
    )
    fake_prog.P = ssparse.csc_matrix(p_map)

    def _fake_return_compiler(_, **kwargs):
        return fake_prog, {}, 1, [], []

    monkeypatch.setattr(utils, "return_compiler", _fake_return_compiler)
    P, *_ = utils.return_standard_form(prob=None)

    np.testing.assert_allclose(P, np.eye(no_var))


# Purpose: verify empty parameter dictionaries are returned cleanly when the user model has no parameters.
def test_return_standard_form_handles_no_user_parameters(monkeypatch):
    no_var = 2
    no_cons = 1
    a_raw = np.array(
        [
            [0.0, 2.0],
            [0.0, -3.0],
            [0.0, 7.0],
        ]
    )
    fake_prog = _FakeParamQPProg(
        constr_size=no_cons,
        var_len=no_var,
        p_array=np.array([[1.0], [0.0], [0.0], [1.0]]),
        q_array=np.array([[0.0, 1.0], [0.0, 2.0], [0.0, 0.0]]),
        a_array=a_raw,
        param_id_to_col={-1: 0},
        param_id_to_size={},
        variables=[_FakeVar("x", (2,))],
    )

    def _fake_return_compiler(_, **kwargs):
        return fake_prog, {}, 1, [], []

    monkeypatch.setattr(utils, "return_compiler", _fake_return_compiler)
    _, _, Q, c, d, _, _, _, _, B, H, _, _, _ = utils.return_standard_form(prob=None)
    assert Q == {}
    assert d == {}
    assert B == {}
    assert H == {}


# Purpose: confirm sparse=True converts the extracted dense arrays and parameter blocks to CSC matrices.
def test_return_standard_form_sparse_flag_returns_csc(monkeypatch):
    no_var = 2
    no_cons = 1
    fake_prog = _FakeParamQPProg(
        constr_size=no_cons,
        var_len=no_var,
        p_array=np.array([[2.0], [0.0], [0.0], [3.0]]),
        q_array=np.array(
            [
                [10.0, 1.0],
                [20.0, 2.0],
                [0.0, 0.0],
            ]
        ),
        a_array=np.array(
            [
                [0.0, 1.0],
                [0.0, -1.0],
                [5.0, 4.0],
            ]
        ),
        param_id_to_col={1: 0},
        param_id_to_size={1: 1},
        variables=[_FakeVar("x", (2,))],
    )

    def _fake_return_compiler(_, **kwargs):
        return fake_prog, {1: "p"}, 1, [], []

    monkeypatch.setattr(utils, "return_compiler", _fake_return_compiler)
    P, _, _, _, _, A, G, _, _, B, H, _, _, _ = utils.return_standard_form(prob=None, sparse=True)

    assert ssparse.isspmatrix_csc(P)
    assert ssparse.isspmatrix_csc(A)
    assert ssparse.isspmatrix_csc(G)
    assert ssparse.isspmatrix_csc(B["p"])
    assert ssparse.isspmatrix_csc(H["p"])


# -----------------------------------------------------------------------------
# End-to-end canonicalization tests for return_standard_form_in_cvxpy
# -----------------------------------------------------------------------------


# Purpose: ensure objective-only parameters survive extraction and reconstruction unchanged.
def test_canonicalization_unconstrained_objective_only_parameters():
    x = cp.Variable(3)
    q = cp.Parameter(3, name="q")
    s = cp.Parameter(name="s")
    r = cp.Parameter(name="r")
    objective = cp.Minimize(0.5 * cp.sum_squares(x) + q @ x + s * cp.sum(x) + r)
    prob = cp.Problem(objective, [])

    _solve_pair_and_compare(prob, {"q": np.array([1.0, -2.0, 0.3]), "s": 0.7, "r": -1.25})


# Purpose: check a mixed equality/inequality problem with vector parameters reconstructs the same objective value.
def test_canonicalization_eq_and_ineq_constraints_with_vector_parameters():
    x = cp.Variable(3)
    q = cp.Parameter(3, name="q")
    b = cp.Parameter(1, name="b")
    h = cp.Parameter(3, name="h")

    A = np.array([[1.0, 2.0, -1.0]])
    objective = cp.Minimize(0.5 * cp.sum_squares(x) + q @ x)
    constraints = [A @ x == b, x <= h]
    prob = cp.Problem(objective, constraints)

    _solve_pair_and_compare(
        prob,
        {"q": np.array([0.2, -0.4, 0.1]), "b": np.array([0.5]), "h": np.array([1.2, 1.5, 2.0])},
    )


# Purpose: check syntactic LHS parameters reconstruct to the same standard-form problem.
def test_canonicalization_rewritable_lhs_parameters():
    x = cp.Variable(2)
    p = cp.Parameter(2, name="p")
    b = cp.Parameter(1, name="b")
    A = np.array([[1.0, -2.0]])
    objective = cp.Minimize(0.5 * cp.sum_squares(x))
    constraints = [
        p + x <= np.array([2.0, 3.0]),
        A @ (x + p) == b,
        x - p >= 0,
    ]
    prob = cp.Problem(objective, constraints)

    _solve_pair_and_compare(
        prob,
        {"p": np.array([0.4, -0.2]), "b": np.array([0.7])},
    )


# Purpose: verify multiple variables and multiple parameter blocks are all preserved through reconstruction.
def test_canonicalization_multiple_variables_multiple_parameters():
    x = cp.Variable(2)
    y = cp.Variable(2)
    p = cp.Parameter(2, name="p")
    q = cp.Parameter(2, name="q")
    d = cp.Parameter(2, name="d")
    u = cp.Parameter(2, name="u")

    objective = cp.Minimize(0.5 * cp.sum_squares(x) + 0.5 * cp.sum_squares(y) + p @ x + q @ y)
    constraints = [x + y == d, x - y <= u]
    prob = cp.Problem(objective, constraints)

    _solve_pair_and_compare(
        prob,
        {
            "p": np.array([0.3, -0.1]),
            "q": np.array([-0.2, 0.6]),
            "d": np.array([1.0, -0.5]),
            "u": np.array([0.4, 0.8]),
        },
    )


# Purpose: confirm matrix-shaped variables and objective parameters use the expected column-major vectorization.
def test_canonicalization_2d_variable_and_2d_parameter_objective():
    X = cp.Variable((2, 2))
    C = cp.Parameter((2, 2), name="C")
    r = cp.Parameter(2, name="r")
    c = cp.Parameter(2, name="c")

    objective = cp.Minimize(0.5 * cp.sum_squares(X) + cp.sum(cp.multiply(C, X)))
    constraints = [cp.sum(X, axis=1) <= r, cp.sum(X, axis=0) == c]
    prob = cp.Problem(objective, constraints)

    _solve_pair_and_compare(
        prob,
        {
            "C": np.array([[0.1, -0.3], [0.7, 0.2]]),
            "r": np.array([1.2, 0.8]),
            "c": np.array([0.6, 0.5]),
        },
    )


# Purpose: verify matrix-shaped inequality parameters are reconstructed into the correct H blocks.
def test_canonicalization_2d_parameter_in_constraints():
    X = cp.Variable((2, 2))
    H = cp.Parameter((2, 2), name="H")
    W = cp.Parameter((2, 2), name="W")

    objective = cp.Minimize(0.5 * cp.sum_squares(X) + cp.sum(cp.multiply(W, X)))
    constraints = [X <= H, X >= -1.0]
    prob = cp.Problem(objective, constraints)

    _solve_pair_and_compare(
        prob,
        {"H": np.array([[0.5, 1.0], [0.2, 0.8]]), "W": np.array([[0.4, -0.2], [0.1, 0.3]])},
    )
