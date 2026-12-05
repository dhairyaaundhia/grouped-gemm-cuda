# Grouped GEMM + Bias + ReLU — Optimized CUDA Kernels

Six progressively optimized CUDA implementations of a **grouped FP32 GEMM with fused bias and ReLU**:

$$Y_g = \mathrm{ReLU}(X_g W_g + b_g), \quad 0 \le g < G$$

Each group has its own weights and bias, and groups can have very different row counts (including zero). This is the same pattern as the expert layers of a Mixture-of-Experts (MoE) model.

**Result:** the final single-launch kernel (V5) is **9.4–46.4× faster** than the baseline on six standard workloads, reaching up to **3.67 TFLOP/s** on an RTX 2080 Ti. All 231 correctness checks passed.

> Course project for **E0 243 High Performance Computer Architecture, IISc Bengaluru (2026)**.
> The benchmark harness, baseline, CPU reference and input generator were provided by the course staff (see [COURSE_README.md](COURSE_README.md) and [ASSIGNMENT.md](ASSIGNMENT.md)).
> **My work:** all kernels in [`src/grouped_gemm_kernels.cu`](src/grouped_gemm_kernels.cu) and the performance analysis in [`docs/report.pdf`](docs/report.pdf).

---

## Variants

| Variant | Idea | Launches (H non-empty groups) |
|---|---|---|
| Baseline | One thread per output column, rows along lanes (course-provided) | 2H |
| **V1** | Memory coalescing: adjacent threads write adjacent outputs | 2H |
| **V2** | Shared-memory tiling (16×16 tiles, K processed in chunks of 16) | 2H |
| **V3** | Register tiling: 2 or 4 outputs per thread, chosen by shape | 2H |
| **V4** | Epilogue fusion: bias + ReLU applied in registers, no intermediate Z | H |
| **V5** | One grouped launch over all groups with shape-adaptive tiles (16×16, 32×16, 64×64) | 1 |
| Bonus | Compact grid: launches only useful CTAs, using prefix sums + binary search | 1 |

## Results (RTX 2080 Ti, median GPU-event time in ms)

| Workload | Baseline | V1 | V2 | V3 | V4 | **V5** | Bonus |
|---|---|---|---|---|---|---|---|
| small | 2.2278 | 0.9482 | 0.9945 | 0.9138 | 0.7695 | **0.1085** | 0.1178 |
| balanced | 2.2829 | 0.4014 | 0.3052 | 0.2662 | 0.2169 | **0.0863** | 0.0916 |
| skewed | 2.7765 | 0.5962 | 0.5194 | 0.4497 | 0.3867 | **0.0826** | 0.0858 |
| boundary | 0.0877 | 0.0851 | 0.0769 | 0.0727 | 0.0492 | **0.0093** | 0.0093 |
| wide | 7.4015 | 0.9149 | 0.6029 | 0.3953 | 0.3561 | 0.1594 | **0.1562** |
| many-tiny | 1.9830 | 1.8698 | 1.9648 | 1.8376 | 1.4393 | **0.0621** | 0.0669 |

**V5 speedup over baseline: 9.4× (boundary) to 46.4× (wide).**

### Key observations
- **Coalescing (Baseline → V1):** global-load sectors fell 6.6× and store sectors 8× on the balanced case (Nsight Compute), reducing the first GEMM from 104 µs to 20 µs.
- **One grouped launch (V4 → V5):** on the many-tiny case (204 non-empty groups), total kernel time dropped from **1.31 ms (204 launches) to 62 µs (1 launch)** in Nsight Systems.
- **Not every optimization wins everywhere:** V2 is slightly slower than V1 on small and many-tiny groups, where tile padding outweighs the extra reuse.
- **Bonus trade-off:** the compact grid removed 90.8% of CTAs on a highly imbalanced input and was 8.8% faster there, but it is slower on regular shapes because the per-block lookup costs more than the inactive CTAs it removes.

## Correctness
Every variant is checked against a double-precision CPU reference with tolerance `|Y_gpu − Y_ref| ≤ 1e-3 + 1e-3·|Y_ref|`, and the output buffer is pre-filled with invalid values to catch missing writes.
**231/231 pre-stress checks and 112/112 visible stress checks passed.**

## Build and run
Requires an NVIDIA GPU and the CUDA toolkit (tested with CUDA 11.5, SM 7.5).

```bash
make ARCH=75
./grouped_gemm --impl=v5 --case=balanced --verify --warmup=10 --iters=50
./grouped_gemm --help        # all cases and implementations
```

## Limitations
- Timings are from a shared server; GPU clocks and other users can affect results.
- The tile-selection rules were tuned on these workloads and are not optimal for every shape.
- FP32 CUDA cores only (no Tensor Cores), as required by the assignment.

See [`docs/report.pdf`](docs/report.pdf) for the full methodology, profiler analysis and trade-offs.

**Author:** Dhairya Aundhia — M.Tech CSA, IISc Bengaluru
