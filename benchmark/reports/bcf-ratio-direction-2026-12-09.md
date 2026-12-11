# bcf ratio direction, 9 December 2026: the cost and the mixing of the subspace translation of the coding shift

The cost and the mixing of move B3 of `bcf` under adaptive coding, which
translates `(b0, b1)` together with the prognostic leaves along eight
directions, against B2, the shift move `bcf` uses (`(b0, b1)` with the
prognostic forest's level only). The question was the adoption rule of the
move's specification: adopt B3 as the default only if one B3 step costs at
most about one sweep and the effective samples per second of `b0` and of the
forest's level at least double over B2 in both workloads. The cost condition
holds (0.62 of a sweep); the mixing condition holds for the forest's level
in both workloads and for `b0` with 50 groups, but not for `b0` with 5
groups (1.94 times). B2 stays the default. One machine, under load from
other processes.

*Written in the project's development notes on the date in its title and
copied here in the same change (decision 0020).*

Sources: the scripts `benchmark/bcf_ratio_direction_mixing.jl` and
`benchmark/bcf_ratio_direction_timing.jl`; their output,
`benchmark/results/bcf-ratio-direction-2026-12-09/` (`mixing_G5.out`,
`mixing_G5.json`, `mixing_G50.out`, `mixing_G50.json`, `timing.out`); the
specification of the move and its review (development notes, not in the
repository).

## What was measured

Both scripts were run on 9 December 2026 on the development Mac (Apple M3
Pro, 12 logical CPUs, 18 GiB, macOS 27.2.1, Julia 1.13.4, default bounds
checking) with the package at the commit that adds the move (fit format 16,
unpublished), in the package's test environment rather than the benchmark
environment (the computation is the same). The full test suite and other
processes were running: the load average (1 minute) was between 7 and 8 on
12 cores during the cost measurement and the mixing runs.

Data: n = 1,000 rows, five uniform covariates, `mu(x) = 1 + 2 sin(pi x1) +
x2^2`, `tau(x) = 1 + x3`, propensity `0.3 + 0.4 x1`, random intercepts
`N(0, 0.5^2)` in G = 5 or G = 50 groups, noise sd 1 (seed 20261205).
`bcf` with the propensity, groups, adaptive coding, fixed leaf scales and
the default 200 and 50 trees, through its internal entry points with the
internal switch `_coding_update = :scale_shift` (B2, the default) or
`:scale_subspace` (B3).

- **Cost** (`bcf_ratio_direction_timing.jl`, one thread, G = 5): five
  repeats; in each, a fresh chain per arm, 300 sweeps of warm-up, then the
  median of 1,000 timed sweeps; and the B2 and B3 moves alone, timed in turn
  at the same site of 200 sweeps of the B3 chain.
- **Mixing** (`bcf_ratio_direction_mixing.jl`, two threads): 4 chains of
  20,000 kept sweeps after 1,000, two chains at a time, the functionals
  recorded from the chain state at every kept sweep. Bulk effective sample
  size per 1,000 draws of a chain (MCMCDiagnosticTools, rank-normalised,
  split), its mean and minimum over chains, the 4-chain rank R-hat, the
  lag-1 autocorrelation (mean over chains), and effective samples per second
  = the sum over chains of the per-chain bulk ESS divided by the arm's wall
  time. One seed per workload (`1000 G + 1`).

## Results

**Cost** (median over the 5 repeats, with the range):

| | ms |
| :-- | :-- |
| sweep with B2 | 1.965 [1.953, 1.978] |
| sweep with B3 | 3.165 [3.150, 3.221] |
| B3 move alone | 1.219 [1.215, 1.247] |
| B2 move alone | 0.030 [0.029, 0.030] |

One B3 move costs 0.62 [0.61, 0.64] of a sweep with B2; a sweep with B3
costs 1.62 [1.59, 1.63] times one with B2.

**Mixing**: bulk ESS per 1,000 draws (mean over chains, minimum in
brackets), lag-1 autocorrelation, and effective samples per second. The
wall time of the B3 arm was 1.64 (G = 5) and 1.74 (G = 50) times that of
the B2 arm.

| G = 5 | B2 ESS/1k | B2 lag 1 | B2 ESS/s | B3 ESS/1k | B3 lag 1 | B3 ESS/s | ESS/s ratio |
| :-- | :-- | :-- | :-- | :-- | :-- | :-- | :-- |
| `b0` | 33.4 (30.2) | 0.824 | 30.2 | 106.3 (87.0) | 0.540 | 58.6 | **1.94** |
| `b1` | 34.4 (30.1) | 0.848 | 31.1 | 121.1 (98.3) | 0.548 | 66.7 | 2.14 |
| forest level | 39.0 (33.5) | 0.712 | 35.3 | 151.9 (127.8) | 0.422 | 83.6 | 2.37 |
| `b1 - b0` | 113.3 (108.0) | 0.560 | 102.5 | 130.6 (114.7) | 0.556 | 71.9 | 0.70 |
| ATE | 434.6 (365.3) | 0.166 | 393.2 | 414.5 (328.8) | 0.172 | 228.3 | 0.58 |
| sigma | 172.3 (152.8) | 0.243 | 155.9 | 179.1 (165.1) | 0.249 | 98.6 | 0.63 |

| G = 50 | B2 ESS/1k | B2 lag 1 | B2 ESS/s | B3 ESS/1k | B3 lag 1 | B3 ESS/s | ESS/s ratio |
| :-- | :-- | :-- | :-- | :-- | :-- | :-- | :-- |
| `b0` | 29.5 (26.8) | 0.838 | 30.2 | 126.5 (118.2) | 0.503 | 74.7 | 2.47 |
| `b1` | 29.5 (25.6) | 0.859 | 30.2 | 116.8 (92.9) | 0.524 | 68.9 | 2.28 |
| forest level | 26.0 (23.7) | 0.932 | 26.6 | 119.9 (104.1) | 0.524 | 70.7 | 2.66 |
| `b1 - b0` | 146.9 (134.6) | 0.534 | 150.4 | 182.0 (177.7) | 0.524 | 107.4 | 0.71 |
| ATE | 400.4 (358.9) | 0.207 | 410.0 | 417.9 (369.7) | 0.205 | 246.5 | 0.60 |
| sigma | 184.9 (146.6) | 0.271 | 189.3 | 199.5 (176.2) | 0.261 | 117.7 | 0.62 |

R-hat was at most 1.0022 in every row. The means agree between the arms
(G = 5: `b0` -0.3749 and -0.3715, ATE 1.5417 and 1.5426; G = 50: `b0`
-0.3105 and -0.3107, ATE 1.4899 and 1.4892).

## What the numbers support

- With B2, `b0`, `b1` and the prognostic forest's level reach 26 to 39
  effective draws per 1,000 (lag-1 autocorrelation 0.71 to 0.93), against
  more than 400 for the average treatment effect. These coordinates are not
  identified; the identified functionals mix well.
- B3 raises them 3.2 to 4.6 times per draw, to 106 to 152 per 1,000, at
  1.6 times the cost of a sweep. Per second, the forest's level
  gains 2.37 and 2.66 times and `b0` 1.94 and 2.47 times; the identified
  functionals lose about 40 percent per second, since B3 does not move them.
- The adoption rule needed both `b0` and the forest's level to at least
  double in effective samples per second. `b0` with 5 groups gained 1.94
  times, so the rule was not met and B2 stays the default. The shortfall is
  small, and the runs were not repeated with other seeds: one seed per
  workload, a loaded machine, one data-generating process.
- Not supported: any statement about other data, other tree counts, or the
  cost on an idle machine.
