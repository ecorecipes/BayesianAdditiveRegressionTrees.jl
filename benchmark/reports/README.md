# Benchmark reports

The reports behind every benchmark number quoted in the README, the
documentation and the vignettes (decision 0020). Each names its machine,
its software and the load it ran under, and says what its numbers do and do
not support. The raw output each report is built from is under
`benchmark/results/`; the scripts that produce it are in `benchmark/` (see
its README).

All runs were made on one development machine (Apple M3 Pro, macOS, Julia
1.13.4), shared with other work. None was made on the reference runner, and
none is a ranking of engines beyond what the report itself states.

| Report | Date | What it measured | Raw output |
| :---- | :---- | :---- | :---- |
| [Baseline](baseline-2026-11-28.md) | 2026-11-28 | First run of the M6 apparatus: the package, dbarts 0.9-34 and StochTree 0.4.5 on Friedman 1 (n = 1,000) and Concrete; phase times, ESS per second, peak memory, kernel micro-suite. A baseline, not a comparison. | `results/2026-11-28-baseline/`, `results/micro-2026-11-28.txt` |
| [M6 gate benchmark](m6-2026-11-28.md) | 2026-11-28 | The package after the M6 optimisations against dbarts (grow and prune only, the matched target) and StochTree on Friedman 1 at n = 1,000 and 10,000 and Concrete, plans `m6` and `m6-long`. No engine passes the readiness gates; the package's sampling takes 1.6 to 2 times as long as dbarts'. | `results/2026-11-28-m6-*/`, `results/memory-2026-11-28.md` |
| [M9 GPU benchmark](m9-gpu-2026-11-28.md) | 2026-11-28 | The fixed-depth model on the Apple M3 Pro GPU through Metal against its host loops at 10,000 to 1,000,000 rows; transfer and compilation separate. | `results/2026-11-28-m9-gpu/` |
| [Within-chain threading](row-threads-2026-11-30.md) | 2026-11-30 | `row_block` on 1, 2, 4 and 6 threads, Friedman 1 with 200 trees, n = 10,000 to 1,000,000. | `results/row-threads-2026-11-30.md` |
| [Split-prior cost](split-prior-2026-11-30.md) | 2026-11-30 | The Dirichlet sparse split prior against the uniform prior at p = 10, 100 and 500 and on vignette 05's data, before and after the lazy legal-rule enumeration. | `results/split-prior-2026-11-30-*.md` |
| [bcf ratio direction](bcf-ratio-direction-2026-12-09.md) | 2026-12-09 | `bcf` under adaptive coding: the cost of the subspace translation of the coding shift (B3) against the shift move (B2), and the mixing of `b0`, `b1`, the prognostic forest's level and the identified functionals with each, n = 1,000, 5 and 50 groups, 4 x 20,000 draws. | `results/bcf-ratio-direction-2026-12-09/` |
| [Random-effects scale move](rfx-scale-move-2026-12-11.md) | 2026-12-11 | `bart_random_effects` and `bcf`: the mixing of the random effects' working parameter, variance component, group variance and intercepts without the scale move, with each half and with R-1 then R-2, n = 1,000, 5 and 50 groups, 4 x 10,000 draws. | `results/rfx-scale-move-2026-12-11/` |

The reports are copies of the project's development notes, made on
1 December 2026 (later reports in the change that adds them). Their numbers and text are as recorded; links to notes that
are not in the repository were replaced by plain text or repository paths,
and each report's header gives the public commit that corresponds to the
commit identifier it cites.

Where they are cited:

- `README.md` (speed against dbarts): the M6 gate benchmark.
- `docs/src/threading.md` (measured speedups): within-chain threading.
- `docs/src/fixed_depth.md` (GPU cost): the M9 GPU benchmark.
- `docs/src/causal_forests.md` (the slow mixing of `b0`, `b1` and the
  prognostic forest under adaptive coding): bcf ratio direction.
- Vignette 05 (sparse prior): split-prior cost.
- Vignette 15 (GPU sampling): the M9 GPU benchmark.
- Vignette 16 (performance and memory): the M6 gate benchmark.
- `benchmark/README.md`: the baseline and the M6 gate benchmark.
