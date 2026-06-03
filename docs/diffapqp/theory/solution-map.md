# Solution-Map Differentiation

The solution-map layer differentiates quantities that depend on optimizer
outputs \(x^*(\theta)\), not only on optimal objective values.

## Target quantity

`Layer` supports losses of the form:

\[
\mathcal{L}\big(x^*(\theta)\big),
\]

where \(x^*(\theta)\) is the optimal primal solution map.

## Adjoint-system view

Backward gradients are computed by solving an adjoint linear system derived from
KKT conditions.

DiffAPQP provides two options:

- **Full KKT**: includes complementarity structure explicitly
- **Reduced KKT**: uses active-set reduction for potentially faster/stabler
  solves in many QP settings

## Trade-offs

- full KKT can be more direct but may be less stable in some regimes
- reduced KKT can be faster and better-conditioned when active sets are cleanly
  identified
- active-set tolerances matter for reduced-KKT quality

## Adjoint linear solver choices

`Layer` exposes multiple linear solve modes (`lsqr`, `spsolve`, `minres`) so
you can balance speed, robustness, and numerical behavior for your workload.
