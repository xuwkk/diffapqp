# API Overview

DiffAPQP exposes two differentiable layers built on top of CVXPY problems.

## Layer Types

### Value-Map Layer (`ValueFuncLayer`)

- maps parameters \\(\\theta\\) to optimal value \\(V(\\theta)\\)
- ideal when your training loss depends on objective value
- backward pass uses value-function structure (envelope-theorem style)

### Solution-Map Layer (`Layer`)

- maps parameters \\(\\theta\\) to optimizer solution \\(x^*(\\theta)\\)
- ideal when your loss depends on the optimizer output itself
- backward pass solves an adjoint system (full KKT or reduced KKT)

## Shared Input Pattern

Both layers accept named batched parameter dictionaries:

```python
{"q": q_batch, "h": h_batch, "b": b_batch}
```

Keys must match CVXPY parameter names in the original problem.

## Warm-Start and Update

Both layers expose:

- `warm_start`: reuse solver-native iterates
- `update`: use solver data-update path when available

For modified solver update behavior, use the custom CVXPY fork and stable
sample indices (`idx_list`) across successive calls.

## Theory primer

For mathematical background and practical stability notes:

- [Theory Overview](theory/index.md)
- [Value-Map Differentiation](theory/value-map.md)
- [Solution-Map Differentiation](theory/solution-map.md)
- [Numerical Notes](theory/numerical-notes.md)

## See also

- [Value-Map Layer](implementation/valuelayer.md)
- [Solution-Map Layer](implementation/layer.md)
