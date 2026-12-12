# Random-effects scale move, 11 December 2026: the mixing of the working parameter, the variance component and the group variance

The mixing of the random effects' functionals in `bart_random_effects` and
`bcf` under each form of the scale move of the parameter-expanded random
effects (`b_g = alpha .* xi_g`): none (the kernel before the move), R-1
alone (`alpha` and `xi` rescaled with the variance component `s` held), R-2
alone (`s` rescaled too) and R-1 then R-2, the form the package now runs.
An observation, not a test: the exactness of the move is shown by the test
suite (`test/test_rfx_scale_move.jl`), not here. One machine, one seed per
workload, under load from other processes.

*Written in the project's development notes on the date in its title and
copied here in the same change (decision 0020).*

Sources: the script `benchmark/rfx_scale_move_mixing.jl`; its output,
`benchmark/results/rfx-scale-move-2026-12-11/` (`mixing_rfx_G5.out`,
`mixing_rfx_G50.out`, `mixing_bcf_G5.out`, `mixing_bcf_G50.out` and the
matching `.json`); the specification of the move and its review
(development notes, not in the repository).

## What was measured

The script was run on 11 December 2026 on the development Mac (Apple M3
Pro, 12 logical CPUs, 18 GiB, macOS 27.2.1, Julia 1.13.4, default bounds
checking, two threads) in the benchmark environment, with the package at
the commit that adds the move (fit format 16, unpublished). The load
average (1 minute) was about 6 on 12 cores.

Data: n = 1,000 rows, five uniform covariates, `mu(x) = 1 + 2 sin(pi x1) +
x2^2`, `tau(x) = 1 + x3`, propensity `0.3 + 0.4 x1`, random intercepts
`N(0, 0.5^2)` in G = 5 or G = 50 groups, noise sd 1 (seed 20261205).
`bart_random_effects` with the covariates and the treatment as predictors,
200 trees and random intercepts (the level translation runs);
`bcf` with the propensity, groups, fixed coding and the default 200 and 50
trees. Both through their internal entry points with the internal switch
`_rfx_scale_move` at `:none`, `:held` (R-1), `:with_variance` (R-2) or
`:composed` (R-1 then R-2, the default). 4 chains of 10,000 kept sweeps
after 2,000, two chains at a time; seed `1000 G + 5`.

Functionals, from the chain state at every kept sweep: `log|alpha|` (no
form of the move changes the sign of `alpha`, so the chains cannot see it),
`log s`, `log(alpha^2 s)` (the log of the recorded group variance up to the
constant `log scale^2`), the intercepts of groups 1 and 2 and their mean
(original units), `sigma`, and the mean at training rows 1 and 2. Per
functional: bulk and tail effective sample size per 1,000 draws of a chain
(MCMCDiagnosticTools, rank-normalised, split), mean over chains with the
minimum, and the 4-chain rank R-hat.

## Results

Bulk ESS per 1,000 draws, mean over the 4 chains (tail ESS for the
intercepts' mean); R-hat of `log|alpha|`.

`bart_random_effects`:

| G | functional | none | R-1 | R-2 | R-1 then R-2 |
| --: | :-- | --: | --: | --: | --: |
| 5 | `log\|alpha\|` | 5.0 | 229 | 271 | 744 |
| 5 | `log s` | 11.0 | 226 | 1003 | 1008 |
| 5 | `log(alpha^2 s)` | 9.8 | 637 | 241 | 601 |
| 5 | intercepts' mean, tail ESS | 160 | 764 | 600 | 750 |
| 5 | `sigma` | 201 | 169 | 165 | 178 |
| 5 | R-hat of `log\|alpha\|` | 1.0204 | 1.0001 | 1.0003 | 1.0001 |
| 50 | `log\|alpha\|` | 7.7 | 23.5 | 859 | 957 |
| 50 | `log s` | 8.0 | 23.3 | 961 | 981 |
| 50 | `log(alpha^2 s)` | 245 | 696 | 602 | 684 |
| 50 | intercept 1 | 567 | 537 | 590 | 572 |
| 50 | `sigma` | 195 | 197 | 223 | 230 |
| 50 | R-hat of `log\|alpha\|` | 1.0140 | 1.0070 | 1.0001 | 1.0000 |

`bcf`:

| G | functional | none | R-1 | R-2 | R-1 then R-2 |
| --: | :-- | --: | --: | --: | --: |
| 5 | `log\|alpha\|` | 4.6 | 215 | 269 | 724 |
| 5 | `log s` | 9.6 | 218 | 991 | 993 |
| 5 | `log(alpha^2 s)` | 9.1 | 583 | 242 | 586 |
| 5 | intercepts' mean, tail ESS | 92 | 642 | 487 | 673 |
| 5 | intercept 1, bulk (minimum over chains) | 547 (57) | 849 (797) | 734 (703) | 831 (790) |
| 5 | `sigma` | 200 | 165 | 193 | 169 |
| 5 | R-hat of `log\|alpha\|` | 1.0194 | 1.0006 | 1.0004 | 1.0001 |
| 50 | `log\|alpha\|` | 8.1 | 22.0 | 883 | 966 |
| 50 | `log s` | 8.5 | 21.8 | 999 | 974 |
| 50 | `log(alpha^2 s)` | 242 | 607 | 666 | 687 |
| 50 | intercept 1 | 507 | 528 | 509 | 522 |
| 50 | `sigma` | 215 | 161 | 249 | 192 |
| 50 | R-hat of `log\|alpha\|` | 1.0057 | 1.0032 | 1.0001 | 1.0000 |

Wall time per arm: `bart_random_effects` 28.8 to 29.2 s without the move
and 25.2 to 26.1 s with any form of it; `bcf` 44.3 and 45.2 s without,
38.3 to 39.1 s with (the arm without the move ran first in each workload;
not a cost measurement).

## What the numbers support

- Without the move, `alpha`, `s` and (at G = 5) the recorded group variance
  mix at 5 to 11 effective draws per 1,000 in both models, and the tails of
  the intercepts' mean at G = 5 at 92 to 160.
- R-1 then R-2 raises `log|alpha|` and `log s` to 724 to 1,008 per 1,000 in
  both models at both G, `log(alpha^2 s)` to 586 to 687, and the tail ESS
  of the intercepts' mean at G = 5 to 673 to 750, with R-hat of
  `log|alpha|` at most 1.0001.
- R-1 alone stays slow at G = 50 (22 to 24 per 1,000 for `alpha` and `s`);
  R-2 alone is weaker than the composition for `log(alpha^2 s)` at G = 5
  (241 and 242 against 601 and 586).
- `sigma`, the individual intercepts at G = 50 and the predictions move in
  both directions between forms (for example `bcf` at G = 50, `sigma` 161
  to 249 per 1,000), within the variation expected from one seed per
  workload; this run does not establish an effect of the move on them.

These are one seed per workload on a loaded machine; the ESS estimates of
10,000 draws per chain carry a relative error of about 10 percent.
