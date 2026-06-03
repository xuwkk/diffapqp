# Standard-Form Transformation

DiffAPQP internally converts user CVXPY models into a standardized APQP/APLP
representation used for batched solving and differentiation.

## Why standardize?

Standardization gives:

- a consistent linear-algebra interface across modeling variants
- predictable parameter-to-data mappings
- stable batch handling and timing instrumentation

## High-level mapping

Given user parameters \(\theta\), canonicalization builds:

- objective components \(P, q(\theta)\)
- equality components \(A, b(\theta)\)
- inequality components \(G, h(\theta)\)

The mapping from original named parameters to standardized vectors is tracked so
forward values and backward gradients can be mapped consistently.

## Shape conventions

- matrix-shaped parameters/variables are vectorized in column-major (Fortran) order
- batched tensors use leading batch dimension:
  - vector parameter \((n,)\) becomes \((B, n)\)
  - matrix parameter \((m,n)\) becomes \((B, m, n)\)

## Practical implication

Users still pass **named parameters in original shapes**; DiffAPQP handles the
internal standard-form conversion and recovery of original variable shapes.
