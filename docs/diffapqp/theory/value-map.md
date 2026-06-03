# Value-Map Differentiation

The value-map layer computes gradients of the optimal value:

\[
V(\theta) = \min_x f(x,\theta)\ \text{subject to constraints}.
\]

## Target quantity

`ValueFuncLayer` is designed for losses where the optimization objective value
itself participates in training.

## Core idea

Under standard regularity conditions, derivatives of \(V(\theta)\) can be
expressed from primal/dual optimal solutions without differentiating a full
solution-map Jacobian.

This is why value-map differentiation is typically more stable and cheaper than
full solution-map differentiation for the same problem family.

## Practical behavior

- forward: solve each sample and return `value_batch`
- backward: propagate gradients through value-map structure
- optional warm-start/update can reduce repeated-solve overhead in sequential
  batches

## When to prefer value-map layer

Use `ValueFuncLayer` when:

- your loss directly uses objective values
- you do not need derivatives of full primal solutions
- you want lower backward complexity than solution-map adjoint solves
