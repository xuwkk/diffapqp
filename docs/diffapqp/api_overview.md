# API Overview

DiffAPQP exposes two differentiable layers built on top of CVXPY problems.
In a decision-focused learning pipeline, a forecaster produces optimization
parameters $\hat y=f(x,\theta)$ from contextual input $x$ and trainable weights
$\theta$; DiffAPQP consumes $\hat y$ and propagates gradients back through that
forecaster.

```python
from diffapqp import SolMapLayer, ValueFuncLayer
```

Pass the original `cvxpy.Problem` directly to either layer. Users do not need to
derive or construct the APQP matrices manually; DiffAPQP validates and
canonicalizes a compatible CVXPY formulation internally.

## Layer Types

### Value-Function Layer (`ValueFuncLayer`)

- maps optimization parameters $\hat y$ to the value
  $\alpha(\hat y)=f_0(\hat z^\star,\hat y)$
- ideal when your training loss depends on objective value
- backward pass uses value-function structure (envelope-theorem style)

### Solution-Map Layer (`SolMapLayer`)

- maps optimization parameters $\hat y$ to optimal decisions
  $\hat z^\star=\mathcal{O}(\hat y)$
- ideal when your loss depends on the optimizer output itself
- backward pass solves an adjoint system (full KKT or reduced KKT)

`Layer` remains an exact alias of `SolMapLayer` for backward compatibility.

## Shared Input Pattern

Both layers accept named batched parameter dictionaries:

```python
{"q": q_batch, "h": h_batch, "b": b_batch}
```

Keys must match CVXPY parameter names in the original problem. Mathematically,
each batch row supplies one value of $\hat y$.

## Warm-Start and Update

Both layers expose:

- `warm_start`: reuse solver-native iterates
- `update`: use solver data-update path when available

For modified solver update behavior, use the custom CVXPY fork and stable
sample indices (`idx_list`) across successive calls. See
[Installation](installation.md#custom-cvxpy-update-support).

## Theory primer

For mathematical background and practical stability notes:

- [Theory Overview](theory/index.md)
- [Decision-Focused Learning](theory/dfl-background.md)
- [APQP and Canonicalization](theory/problem-setup.md)
- [Efficient Forward Pass](theory/forward-pass.md)
- [Solution-Map Differentiation](theory/solution-map.md)
- [Value-Function Differentiation](theory/value-function.md)
- [Numerical Considerations](theory/numerical-notes.md)

## See also

- [Installation](installation.md)
- [Solvers and Default Arguments](solvers.md)
- [Value-Function Layer](implementation/value-function-layer.md)
- [Solution-Map Layer](implementation/solution-map-layer.md)
