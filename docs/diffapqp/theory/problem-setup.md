# Problem Setup and Assumptions

DiffAPQP supports continuous APQP/APLP problems in CVXPY with named parameters
and variables.

## Supported structure

The intended structure is:

\[
\min_x \ \tfrac{1}{2}x^\top P x + q(\theta)^\top x
\quad\text{s.t.}\quad
A x = b(\theta),\;
G x \le h(\theta).
\]

Equivalent multi-variable/matrix-variable formulations are supported, as long as
they canonicalize to this pattern.

## Parameter placement

Parameters are supported in:

- linear objective term(s)
- equality right-hand side(s)
- inequality right-hand side(s)

Parameters are not intended for:

- quadratic matrix \(P\)
- constraint matrices \(A, G\)
- discrete variable declarations

## Regularity assumptions (practical)

For reliable differentiation in practice, you usually want:

- feasible and bounded instances in the region visited during training
- stable active-set behavior (especially for LP or near-degenerate points)
- solver convergence under selected tolerances

When these assumptions are stressed (e.g., LP degeneracy), use the numerical
stabilization options described in [Numerical notes](numerical-notes.md).

## Batch interpretation

Each batch row corresponds to one parameterized problem instance, solved with a
shared symbolic problem structure and per-sample parameter values.
