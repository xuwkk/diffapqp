"""Detect whether the DiffAPQP CVXPY fork is installed."""

from __future__ import annotations

import importlib.metadata as importlib_metadata
import warnings

_FORK_MARKERS = ("lapso", "lao")
_FORK_REPO_FRAGMENT = "github.com/xuwkk/cvxpy"
_MODIFIED_SOLVERS = frozenset({"SCS", "OSQP", "QPALM", "PROXQP"})


def has_cvxpy_fork() -> bool:
    """Return True when cvxpy appears to be the xuwkk fork (not stock PyPI)."""
    try:
        import cvxpy as cp

        version = str(getattr(cp, "__version__", "")).lower()
        if any(marker in version for marker in _FORK_MARKERS):
            return True
    except Exception:
        pass

    try:
        dist_version = str(importlib_metadata.version("cvxpy")).lower()
        if any(marker in dist_version for marker in _FORK_MARKERS):
            return True
    except importlib_metadata.PackageNotFoundError:
        return False

    try:
        direct_url = importlib_metadata.distribution("cvxpy").read_text("direct_url.json")
    except (importlib_metadata.PackageNotFoundError, FileNotFoundError, OSError):
        return False
    if not direct_url:
        return False
    return _FORK_REPO_FRAGMENT in direct_url


def warn_missing_cvxpy_fork(
    solver: str,
    *,
    warm_start: bool,
    update: bool,
    warm_start_solution_dict_list: list | None = None,
) -> None:
    """Warn when DiffAPQP warm-start/update paths need the custom CVXPY fork."""
    solver_upper = str(solver).upper()
    if solver_upper not in _MODIFIED_SOLVERS or has_cvxpy_fork():
        return

    has_warm_dict = False
    if warm_start_solution_dict_list:
        has_warm_dict = any(bool(d) for d in warm_start_solution_dict_list)

    needs_fork = update or (warm_start and has_warm_dict)
    if not needs_fork:
        return

    warnings.warn(
        (
            f"Solver {solver_upper} with warm_start={warm_start} and update={update} "
            "relies on DiffAPQP-specific CVXPY hooks. Install the fork with: "
            'pip install "cvxpy @ '
            'git+https://github.com/xuwkk/cvxpy.git@v1.9.0-lapso.7"'
        ),
        UserWarning,
        stacklevel=3,
    )
