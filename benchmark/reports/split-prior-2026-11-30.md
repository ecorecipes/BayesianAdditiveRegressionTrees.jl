# Split-prior cost, 30 November 2026: the Dirichlet update before and after the lazy enumeration

Time and allocations per sweep under the Dirichlet sparse split prior against the uniform prior at n = 1,000 with p = 10, 100 and 500 (200 trees), and one chain of 400 sweeps on the data of vignette 05, before and after the update of the split probabilities switched to the lazy legal-rule enumeration (commit 5d5723f). Draws unchanged. One machine, under load from other processes.

*Copied on 1 December 2026 from the project's development notes, where it was written on the date in its title (decision 0020). The numbers and the text are as recorded; links to notes that are not in the repository were replaced by plain text or by repository paths. Commit identifiers in the text are those of the development history before `lab/` was removed from it on 1 December 2026; outside `lab/` the trees are identical: `5d5723f` is public commit `83bcffd`.*

Sources: the script `benchmark/split_prior.jl`; its output before, `benchmark/results/split-prior-2026-11-30-before.md` (5d5723f with `src/splitupdates.jl` of its parent), and after, `benchmark/results/split-prior-2026-11-30-after.md` (5d5723f); the specification of the Dirichlet split prior and its update (development notes, not in the repository).

## What was measured

`benchmark/split_prior.jl`, run twice on 30 November 2026 in the benchmark
environment on the development Mac (Apple M3 Pro, 12 logical CPUs, 18 GiB,
macOS 27.2.1, Julia 1.13.4, one Julia thread, default bounds checking):
once at commit `5d5723f` ("after") and once with `src/splitupdates.jl`
replaced by its parent's version ("before"); the script's output records the
replacement as "src/ modified". Other agents' processes were running: the
load average (1 minute) was between 8.3 and 10.9 on 12 cores during both
runs and is printed beside every row.

Sampler sweeps: a Friedman-type response on the first five of p uniform
predictors (n = 1,000, `StableRNG(2026113001)`), 200 trees, seed 1. After
200 burn-in sweeps, 7 blocks of 50 sweeps; the median and the minimum block,
the median allocation per sweep, and, separately, the time of the update's
Metropolis-Hastings ratio (`_log_normalizer_ratio`, the factor
`Π_u W_u(s) / W_u(s')` over every internal node of the ensemble), evaluated
on the same state without drawing. Vignette 05: its data (n = 500, p = 100),
`bart(X, y; nburn = 200, nsave = 200, seed = 5)` with each prior, as the
vignette times it; median and minimum of 5 calls after a warm-up call.

## Results

Sampler sweeps, ms per sweep (median of 7 blocks):

| p | uniform before | Dirichlet before | ratio alone before | uniform after | Dirichlet after | ratio alone after |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10 | 0.997 | 2.441 | 1.453 | 1.052 | 1.058 | 0.031 |
| 100 | 1.203 | 16.298 | 15.891 | 1.077 | 1.310 | 0.171 |
| 500 | 1.186 | 76.766 | 74.901 | 1.213 | 2.462 | 0.822 |

Allocations: 0 bytes per sweep in every row, before and after. The number of
internal nodes in the ensemble at the end was 256 to 291 in every row.

Vignette 05 data, one chain of 400 sweeps, seconds (median of 5):

| | uniform | Dirichlet | Dirichlet / uniform |
| :---- | ---: | ---: | ---: |
| before | 0.312 | 3.492 | 11.2 |
| after | 0.321 | 0.395 | 1.23 |

## What the numbers support

- The cause of the slowdown: before the change the ratio of the update took
  about 97% of a Dirichlet sweep at p = 100 and 500 (60% at p = 10), and its cost grew
  linearly with p (1.45, 15.9 and 74.9 ms at p = 10, 100, 500, with about
  the same number of internal nodes). A flat profile of a Dirichlet chain
  at p = 100 (in the session, not checked in) put 2247 of 2425 samples in
  `_log_normalizer_ratio` → `_enumerate_legal!` → `_legal_cut_range`. JET's
  optimisation analysis of the Dirichlet sweep and of the update reported
  nothing, and no row allocates: the cost was work, not type instability or
  allocation. The full enumeration scans every row of a node for every
  variable to find the legal cut range, and the ratio needs only which
  variables have a legal rule.
- After the change a Dirichlet sweep took 1.0, 1.2 and 2.0 times the
  uniform sweep at p = 10, 100 and 500, and the vignette's chain 1.23
  times. What is left at p = 500 is the ratio (0.82 ms) and the weighted
  totals of the proposals (an `exp` per legal variable per enumeration);
  removing either would change floating-point operations and so the draws.
- These are medians on one loaded machine. They show the size of the
  change, not a precise per-sweep cost.

Bit identity: 45 fits (p = 3, 20, 100; seeds 1, 7, 42; learned, fixed and
grouped concentration, `min_leaf_n = 5`, `ngfr = 3`; two chains each) gave
identical SHA-256 digests of sigma, the fitted draws and means, tree sizes,
variable counts, split probabilities, concentration and move counts before
and after, under `JULIA_NUM_THREADS=1` and `2`. The pinned digests of
`test/test_pinned_draws.jl` (which include a Dirichlet sampler) and
`test/test_fingerprints.jl` did not move.
