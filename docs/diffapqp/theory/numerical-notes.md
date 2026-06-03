# Numerical Notes

This page summarizes practical stability considerations for DiffAPQP training
and benchmarking.

## Warm-start and update

- Warm-start can reduce solve time when successive samples are close.
- Update paths can reduce repeated setup overhead on supported solver backends.
- Keep `idx_list` stable across calls to reuse per-sample cached state.

## Active-set sensitivity

Reduced-KKT mode depends on active inequality detection; tolerances can change:

- which constraints are treated as active
- conditioning of the reduced system
- gradient agreement quality

Tune `act_ineq_tol` and `act_ineq_tol_rel` when gradients are noisy.

## LP degeneracy

LP solution maps can be set-valued or highly sensitive near degenerate points.
This may cause unstable solution-map gradients.

A small quadratic regularization (`regularization_eps > 0`) often improves
stability by selecting a nearby strongly-convex surrogate.

## Solver tolerance interaction

Solver tolerances affect:

- primal/dual residual quality
- active-set decisions
- downstream gradient consistency

Use stricter tolerances when gradient fidelity matters more than speed.

## Practical checklist

1. start with `well_conditioned` benchmark data
2. validate with small/xsmall cases
3. compare full vs reduced KKT for your setting
4. add regularization for sensitive LP cases
5. only then scale sample count and cores
