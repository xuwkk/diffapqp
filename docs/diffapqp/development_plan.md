# Development Plan

1. Add support for differentiation along the dual variables in `SolMapLayer`.
    - Allow each constraint to be named.
    - Return dual variables in a dictionary, for example,
      `{"eq_cons": dual_eq, "ineq_cons": dual_ineq}`.

2. Further refine portable parallel execution.
    - The cross-platform compatibility path is implemented: Linux retains the
      tested `fork` behavior, while Windows and macOS omit the unused
      value-function process pool and use Loky for solution-map backward
      workers without requiring an entry-point guard.
    - Forced-Loky tests cover full- and reduced-KKT gradients and standalone
      script execution without an `if __name__ == "__main__":` guard.
    - A future cleanup can remove the unused Linux backward process pool from
      `ValueFuncLayer` and expose an optional multiprocessing-context setting.
