# Development Plan

1. Add support for differentiation along the dual variables in `SolMapLayer`.
    - Allow each constraint to be named.
    - Return dual variables in a dictionary, for example,
      `{"eq_cons": dual_eq, "ineq_cons": dual_ineq}`.

2. Make parallel execution portable across multiprocessing start methods.
    - Remove the unused backward process pool from `ValueFuncLayer`; its
      parallel forward pass requires only the existing thread pool.
    - Create the backward process pool only in `SolMapLayer`.
    - Add an optional multiprocessing start-method setting and use the
      platform default (`fork`, `spawn`, or `forkserver`) when it is not set.
    - Add `spawn`-mode tests to cover Windows and macOS behavior, and document
      the required `if __name__ == "__main__":` entry-point guard.
