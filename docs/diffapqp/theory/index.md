# Theory Overview

This section summarizes the mathematical background behind DiffAPQP.

## Scope

DiffAPQP focuses on continuous affine-parametric QP/LP families of the form:

\[
\min_x \ \tfrac{1}{2}x^\top P x + q(\theta)^\top x
\quad\text{s.t.}\quad
A x = b(\theta),\;
G x \le h(\theta).
\]

where:

- \(P, A, G\) are fixed matrices across samples
- parameters appear in linear objective terms and constraint right-hand sides
- each sample corresponds to one parameter value \(\theta\)

## Two differentiation targets

- **Value map**: \(V(\theta)\), handled by `ValueFuncLayer`
- **Solution map**: \(x^*(\theta)\), handled by `Layer`

## Page guide

- [Problem setup and assumptions](problem-setup.md)
- [Standard-form transformation](standard-form.md)
- [Value-map differentiation](value-map.md)
- [Solution-map differentiation](solution-map.md)
- [Numerical notes](numerical-notes.md)
