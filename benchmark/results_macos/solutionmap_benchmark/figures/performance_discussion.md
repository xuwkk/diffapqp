# Performance Discussion

## Scope

This note summarizes the large-problem macOS results in the [end-to-end comparison](solutionmap_end_to_end_with_value_large.pdf) and the [forward-pass solver-mode comparison](solutionmap_mode_comparison_rkkt_lp_reg0_large.pdf).

## Forward Pass: DiffAPQP and CvxpyLayers

- With SCS, DiffAPQP's unregularized forward pass is consistently faster, particularly for sparse problems. For example, the sparse well-conditioned QP takes approximately 0.09 s with DiffAPQP and 1.69 s with CvxpyLayers.
- With Clarabel, DiffAPQP also has a clear forward advantage for QPs: approximately 0.45–2.8 s, compared with 1.14–35.9 s for CvxpyLayers.
- For dense LPs solved with Clarabel, the advantage is much smaller. DiffAPQP takes approximately 25–30 s, while CvxpyLayers takes approximately 28–34 s. The forward solve remains the main bottleneck in these cases.

DiffAPQP's end-to-end advantage therefore often originates in its forward pass, but the size of that advantage depends strongly on the solver and problem structure.

## Backward Pass: Full-KKT, Reduced-KKT, and Value

### Full-KKT

Full-KKT solves the larger adjoint system, and its backward pass often dominates the end-to-end runtime:

- QP backward times range from approximately 2.3 s to 53.5 s.
- SCS LP backward times range from approximately 1.1 s to 6.6 s.
- Full-KKT is generally slower than the corresponding CvxpyLayers backward pass, even when DiffAPQP remains faster end to end because of its forward-pass advantage.
- The dense random LP is an exception in which Full-KKT can outperform the CvxpyLayers backward pass.

### Reduced-KKT

Reduced-KKT solves a smaller adjoint system and substantially lowers backward time:

| Problem group | Approximate speedup over Full-KKT |
|---|---:|
| QP, dense | 5–25× |
| QP, sparse | 2–14× |
| LP, dense | 8–12× |
| LP, sparse | 2–3× |

The largest gains occur when the full adjoint system is expensive, particularly for dense or well-conditioned problems. In smaller sparse or random cases, the two adjoint solves are cheaper and parallel-management overhead represents a larger fraction of the backward time.

### Value layer

The Value layer has the smallest backward time, typically 0.02–0.11 s, because it differentiates the optimal value rather than solving the full solution-map adjoint. It is applicable only when the loss depends on the optimal value; it is not a replacement when derivatives of the full primal-dual solution are required.

## Forward-Pass Solver Modes

The solver-mode comparison uses four configurations:

- **CS:** cold start
- **WS:** warm start only
- **UP:** problem-data update only
- **WU:** warm start and problem-data update

There is no universally optimal mode. Performance depends on how efficiently a solver reuses its internal problem representation and whether the previous solution is a useful initialization for the next problem.

The table reports the best measured mode and its approximate reduction in forward time relative to CS. Each cell lists the well-conditioned case first and the random case second. Differences below approximately 2–3% are reported as equivalent to CS because they may reflect measurement variation rather than a meaningful mode advantage.

| Solver | QP, dense | QP, sparse | LP, dense | LP, sparse |
|---|---|---|---|---|
| OSQP | well: WU (93%)<br>random: UP (54%) | well: WU (87%)<br>random: WU (71%) | well: UP (59%)<br>random: WU (43%) | well: WU (38%)<br>random: WU (21%) |
| QPALM | well: ≈ CS<br>random: WU (46%) | well: CS<br>random: UP (10%) | well: ≈ CS<br>random: CS | well: CS<br>random: ≈ CS |
| Gurobi | well: unavailable<br>random: unavailable | well: unavailable<br>random: unavailable | well: ≈ CS<br>random: CS | well: CS<br>random: CS |
| SCS | well: UP (83%)<br>random: WU (22%) | well: WU (55%)<br>random: WU (28%) | well: WU (95%)<br>random: WU (96%) | well: WU (96%)<br>random: WU (95%) |
| Clarabel | well: WU (15%)<br>random: WS (16%) | well: WS (29%)<br>random: WU (23%) | well: ≈ CS<br>random: ≈ CS | well: unavailable<br>random: WU (24%) |

### OSQP: updates provide most of the benefit

UP or WU substantially reduces OSQP forward time across nearly all tested QPs and LPs. For example, WU reduces the dense well-conditioned QP from approximately 7.49 s to 0.49 s and the sparse well-conditioned QP from 0.49 s to 0.063 s.

Warm starting is not always beneficial. For the dense random QP, UP reduces the time from 9.70 s to 4.42 s, whereas WU takes 6.79 s and WS is slower than CS. These results support using UP as the starting configuration and adding warm starting only when consecutive problems are sufficiently similar.

### QPALM: the preferred mode is problem-dependent

WU performs well for the dense random QP, reducing the time from 15.61 s to 8.45 s. In contrast, warm starting is consistently detrimental for the tested LPs. For example, WS increases the sparse well-conditioned LP time from 0.80 s to 3.43 s.

For these benchmarks, WU is useful for the dense random QP, whereas CS or UP is preferable for LPs and most sparse QPs.

### SCS: warm starting and updates are strongly complementary for LPs

WU reduces SCS LP forward time by approximately 95–96% in every tested dense and sparse case. For example, the sparse well-conditioned LP decreases from approximately 0.85 s to 0.031 s. The combined WU improvement is substantially larger than either WS or UP alone, indicating a strong complementary effect in these LP experiments.

The QP results are less uniform. UP is fastest for the dense well-conditioned QP, while WU performs better in the other tested QP cases. WU is therefore a strong starting point for SCS LPs, while both UP and WU should be evaluated for QPs.

### Gurobi: external reuse modes show no material benefit

The tested LP results show little benefit from WS, UP, or WU. Differences are generally small, and the alternative modes are sometimes slightly slower than CS. CS is therefore the most conservative choice for Gurobi in this benchmark. This is because the Gurobi's update is not supported and warm-start is using the default CVXPY's warm-start.

All Gurobi QP results are unavailable, so this figure does not support a conclusion about its QP mode performance.

### Clarabel: warm starting matters more than updates

WS or WU reduces Clarabel QP forward time by approximately 15–29%, while UP alone is usually neutral or slightly slower. This is mainly because the Clarabel's update is not supported. The dense LP results differ by less than approximately 2%, so they do not show a material mode-dependent improvement. WU provides a clearer reduction of approximately 24% for the sparse random LP.
