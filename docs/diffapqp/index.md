# DiffAPQP Documentation

This documentation site is currently being built and expanded.

DiffAPQP is the differentiable optimization core in LAO for continuous
affine-parametric QP/LP models built with CVXPY and used from PyTorch.

## What DiffAPQP provides

- `ValueFuncLayer` (value-map layer): differentiates optimal objective values
- `Layer` (solution-map layer): differentiates optimal primal solutions
- batched solves with named CVXPY parameter dictionaries
- warm-start/update pathways for repeated sequential solves

## Documentation map

- Start at [API Overview](api_overview.md) for interface-level orientation.
- Read [Theory](theory/index.md) for mathematical background and numerical notes.
- Use implementation pages for full argument/return references:
  - [Solution-Map Layer](implementation/layer.md)
  - [Value-Map Layer](implementation/valuelayer.md)

## Scope

The current implementation targets continuous APQP/APLP settings and emphasizes
reproducible batch behavior for both training and benchmarking workflows.

