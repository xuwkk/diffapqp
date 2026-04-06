import importlib.util
import pathlib
import sys

import numpy as np
import scipy.sparse as ssparse
import pytest

# Require a real cvxpy installation for this test module.
pytest.importorskip("cvxpy")

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
UTILS_PATH = REPO_ROOT / "lapso" / "utils.py"
spec = importlib.util.spec_from_file_location("lapso_utils", UTILS_PATH)
utils = importlib.util.module_from_spec(spec)
sys.modules["lapso_utils"] = utils
spec.loader.exec_module(utils)


class _FakeMatrix:
    def __init__(self, array):
        self._array = np.asarray(array)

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


def test_flattened_size_supports_scalar_vector_matrix():
    assert utils._flattened_size(()) == 1
    assert utils._flattened_size((3,)) == 3
    assert utils._flattened_size((2, 4)) == 8


def test_return_standard_form_unconstrained_multi_var_multi_param(monkeypatch):
    no_var = 7  # x(2) + X(2x2) + s(scalar)
    total_param_cols = 7  # p1(1) + p2(2) + pmat(4)
    fake_prog = _FakeParamQPProg(
        constr_size=0,
        var_len=no_var,
        p_array=np.arange(no_var * no_var, dtype=float).reshape(no_var * no_var, 1),
        # q_tilde rows = no_var + 1, cols = n_param_cols + 1
        q_array=np.arange((no_var + 1) * (total_param_cols + 1), dtype=float).reshape(
            no_var + 1, total_param_cols + 1
        ),
        # no constraints => no rows, but keep at least one column
        a_array=np.zeros((0, total_param_cols + 1)),
        param_id_to_col={1: 0, 2: 1, 3: 3},
        param_id_to_size={1: 1, 2: 2, 3: 4},
        variables=[_FakeVar("x", (2,)), _FakeVar("X", (2, 2)), _FakeVar("s", ())],
    )

    def _fake_return_compiler(_, **kwargs):
        return fake_prog, {1: "p1", 2: "p2", 3: "pmat"}, 0, [], []

    monkeypatch.setattr(utils, "return_compiler", _fake_return_compiler)

    P, q, Q, A, G, b, h, B, H, var_name_to_size, int_dim, bool_dim = utils.return_standard_form(
        prob=None
    )

    assert P.shape == (no_var, no_var)
    assert q.shape == (no_var,)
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
    assert var_name_to_size == {"x": 2, "X": 4, "s": 1}
    assert int_dim == []
    assert bool_dim == []


def test_return_standard_form_skips_only_sentinel_minus_one(monkeypatch):
    no_var = 2
    no_cons = 1

    # Layout expected by utils.return_standard_form:
    # - first no_var * no_cons rows in last column encode A_tilde entries
    # - last no_cons rows encode b_tilde and B_tilde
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
                [0.0, 0.0, 3.0],   # A_tilde[0,0]
                [0.0, 0.0, -2.0],  # A_tilde[0,1]
                [5.0, 6.0, -4.0],  # B_tilde row and b_tilde
            ]
        ),
        # Put -1 first to verify we continue (not break)
        param_id_to_col={-1: 0, 10: 1},
        param_id_to_size={10: 1},
        variables=[_FakeVar("X", (2, 3)), _FakeVar("s", ())],
    )

    def _fake_return_compiler(_, **kwargs):
        return fake_prog, {10: "theta"}, 1, [0], []

    monkeypatch.setattr(utils, "return_compiler", _fake_return_compiler)

    P, q, Q, A, G, b, h, B, H, var_name_to_size, int_dim, bool_dim = utils.return_standard_form(
        prob=None
    )

    # Sentinel -1 should be skipped, but parameter 10 should still be processed.
    assert "theta" in Q
    assert "theta" in B
    assert "theta" in H
    assert Q["theta"].shape == (2, 1)
    assert B["theta"].shape == (1, 1)
    assert H["theta"].shape == (0, 1)

    # 2D and scalar flattened sizes.
    assert var_name_to_size == {"X": 6, "s": 1}
    assert int_dim == [0]
    assert bool_dim == []


def test_return_standard_form_constrained_multi_parameter_blocks(monkeypatch):
    no_var = 3
    no_cons = 4
    zero_dim = 2
    n_param_cols = 4

    # Desired A_tilde in shape (no_cons, no_var):
    # first 2 rows -> equality, last 2 rows -> inequality (later negated into G).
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

    # Build raw A matrix expected by current extraction logic.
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
    q_raw = np.vstack([np.hstack([q_tilde, np.array([[1.0], [2.0], [3.0]])]), np.zeros((1, n_param_cols + 1))])

    fake_prog = _FakeParamQPProg(
        constr_size=no_cons,
        var_len=no_var,
        p_array=np.arange(no_var * no_var, dtype=float).reshape(no_var * no_var, 1),
        q_array=q_raw,
        a_array=a_raw,
        # Put sentinel in the middle to validate continue behavior.
        param_id_to_col={1: 0, -1: 1, 2: 2},
        param_id_to_size={1: 1, 2: 2},
        variables=[_FakeVar("x", (3,))],
    )

    def _fake_return_compiler(_, **kwargs):
        return fake_prog, {1: "alpha", 2: "beta"}, zero_dim, [], []

    monkeypatch.setattr(utils, "return_compiler", _fake_return_compiler)
    _, _, Q, A, G, b, h, B, H, _, _, _ = utils.return_standard_form(prob=None)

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
    _, _, Q, _, _, _, _, B, H, _, _, _ = utils.return_standard_form(prob=None)
    assert Q == {}
    assert B == {}
    assert H == {}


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
    P, _, _, A, G, _, _, B, H, _, _, _ = utils.return_standard_form(prob=None, sparse=True)

    assert ssparse.isspmatrix_csc(P)
    assert ssparse.isspmatrix_csc(A)
    assert ssparse.isspmatrix_csc(G)
    assert ssparse.isspmatrix_csc(B["p"])
    assert ssparse.isspmatrix_csc(H["p"])

