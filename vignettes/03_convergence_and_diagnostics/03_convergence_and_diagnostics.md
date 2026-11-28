# Convergence and diagnostics
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [A short run](#a-short-run)
- [Several chains](#several-chains)
- [Chains](#chains)
- [Acceptance](#acceptance)
- [Which variables are used](#which-variables-are-used)
- [Partial dependence](#partial-dependence)
- [Summary](#summary)

## Overview

A BART fit is a finite Markov chain, and nothing guarantees that it has
explored the posterior. This vignette runs several chains, reads the
convergence diagnostics the package reports, looks at traces of the
quantities that can be compared across draws, and then summarizes the
fitted function: which variables the trees use, and how the prediction
depends on one variable at a time.

The R-hat and effective sample sizes come from MCMCDiagnosticTools.jl,
and the `Chains` object from MCMCChains.jl. Both are package extensions:
loading them is what switches the features on.

## Setup

``` julia
using BayesianAdditiveRegressionTrees
using CSV
using DataFrames
using MCMCChains
using MCMCDiagnosticTools
using Plots
using Printf
using Random
using Statistics
```

## Data

Friedman’s test function on ten independent uniform predictors, of which
the first five matter, with unit Gaussian noise and 300 rows:

$$f(x) = 10 \sin(\pi x_1 x_2) + 20 (x_3 - 0.5)^2 + 10 x_4 + 5 x_5, \qquad
y_i = f(x_i) + \varepsilon_i, \quad \varepsilon_i \sim \mathcal{N}(0, 1).$$

``` julia
df = CSV.read("data.csv", DataFrame)
names_x = ["x$j" for j in 1:10]
X = Matrix(df[:, names_x])
y = df.y
size(X)
```

    (300, 10)

## A short run

A run that is too short is the most common failure. One chain of 100
saved draws after 20 burn-in sweeps:

``` julia
short = bart(X, y; nburn = 20, nsave = 100, seed = 1, feature_names = names_x)
```

    BARTFit{Float64}: Gaussian BART, 300 observations, 10 predictors
      trees: 200, chains: 1, saved draws per chain: 100 (burn-in 20, thinning 1)
      retained: trees
      noise calibration: sigest = 2.679 (ols)
      posterior mean of sigma: 0.8691
      acceptance: grow 31.7% prune 34.8%
      sigma: R-hat 1.503, bulk ESS 2.0, tail ESS 28.6
      WARNING: R-hat of sigma is 1.503, above 1.01: the chains disagree or have not mixed; run longer chains or more of them before using the fit.
      WARNING: The bulk effective sample size of sigma is 2.0, below 400.0: posterior means and intervals are imprecise; save more draws.
      WARNING: The tail effective sample size of sigma is 28.6, below 400.0: interval endpoints are imprecise; save more draws.

The display reports the acceptance rates of the tree moves, the R-hat
and effective sample sizes of the noise standard deviation `sigma`, and
a warning for each check that fails. The thresholds are those of Vehtari
et al. (2021): R-hat below 1.01, bulk and tail effective sample sizes
above 400. The same numbers are returned by `convergence_diagnostics`:

``` julia
convergence_diagnostics(short)
```

    (computed = true, rhat = 1.5034376948670565, ess_bulk = 1.9839800445960547, ess_tail = 28.599444353652704, acceptance = (grow = [0.316923666315487], prune = [0.3484674129093001], change = [NaN], swap = [NaN], overall = [0.332]), warnings = ["R-hat of sigma is 1.503, above 1.01: the chains disagree or have not mixed; run longer chains or more of them before using the fit.", "The bulk effective sample size of sigma is 2.0, below 400.0: posterior means and intervals are imprecise; save more draws.", "The tail effective sample size of sigma is 28.6, below 400.0: interval endpoints are imprecise; save more draws."])

## Several chains

Four chains, each with 1000 burn-in sweeps and 1000 saved draws. The fit
also keeps the draws of the regression function at five fixed rows
(`probes`), which are quantities that can be compared across draws and
chains, unlike the trees themselves.

``` julia
probes = X[1:5, :]
fit = bart(X, y; nburn = 1000, nsave = 1000, nchains = 4, seed = 2,
    feature_names = names_x, retain = (:trees, :probes), probes = probes)
```

    BARTFit{Float64}: Gaussian BART, 300 observations, 10 predictors
      trees: 200, chains: 4, saved draws per chain: 1000 (burn-in 1000, thinning 1)
      retained: trees, probes
      noise calibration: sigest = 2.679 (ols)
      posterior mean of sigma: 0.6335
      acceptance: grow 27.6% prune 30.9%
      sigma: R-hat 1.107, bulk ESS 33.8, tail ESS 163.3
      WARNING: R-hat of sigma is 1.107, above 1.01: the chains disagree or have not mixed; run longer chains or more of them before using the fit.
      WARNING: The bulk effective sample size of sigma is 33.8, below 400.0: posterior means and intervals are imprecise; save more draws.
      WARNING: The tail effective sample size of sigma is 163.3, below 400.0: interval endpoints are imprecise; save more draws.

The display warns again. On these data the checks on `sigma` fail even
for four chains of 1000 saved draws after 1000 burn-in sweeps. The
traces show why:

``` julia
plot(fit; xlabel = "saved draw", ylabel = "sigma")
```

![](03_convergence_and_diagnostics_files/figure-commonmark/cell-7-output-1.svg)

The four chains cover the same range, but each wanders through it
slowly: successive draws of `sigma` are strongly correlated, so the 4000
draws carry the information of far fewer independent ones, and the
chains have not yet visited the range in the same proportions. Posterior
means and intervals for `sigma` from this run are imprecise, and the
warnings say so.

The remedy is a longer run. Ten times as many sweeps, keeping every
tenth:

``` julia
long = bart(X, y; nburn = 1000, nsave = 1000, nthin = 10, nchains = 4, seed = 2,
    feature_names = names_x)
diagnostics = convergence_diagnostics(long)
(rhat = diagnostics.rhat, ess_bulk = diagnostics.ess_bulk, ess_tail = diagnostics.ess_tail)
```

    (rhat = 1.0664970095925794, ess_bulk = 67.23770532175237, ess_tail = 480.89008947857997)

``` julia
diagnostics.warnings
```

    2-element Vector{String}:
     "R-hat of sigma is 1.066, above " ⋯ 70 bytes ⋯ " of them before using the fit."
     "The bulk effective sample size " ⋯ 62 bytes ⋯ "re imprecise; save more draws."

The effective sample sizes grow with the run, but on this problem the
slow drift of `sigma` under the grow and prune moves needs longer runs
still before the thresholds are met. This is a property of the sampler
on these data, which the checks expose; it is the reason for running
them. Adding change and swap moves to grow and prune did not raise the
effective sample size of the noise variance per sweep in the package’s
own comparison on data of this kind (recorded on its milestone M5 page),
so a longer run remains the remedy.

The first sweeps of a chain, before burn-in ends, are not kept. To see
what burn-in removes, a chain can be run sweep by sweep with
`BARTSampler` and its noise variance recorded:

``` julia
sampler = BARTSampler(X, y; seed = 3)
s = sampler.data.transform.scale
trace = Float64[]
for _ in 1:300
    sample!(sampler, 1)
    push!(trace, s * sqrt(sampler.sigma2))
end
plot(trace; xlabel = "sweep", ylabel = "sigma", label = "one chain from its start",
    legend = :topright)
hline!([mean(sigma(fit))]; linestyle = :dash, label = "posterior mean (4 chains)")
```

![](03_convergence_and_diagnostics_files/figure-commonmark/cell-10-output-1.svg)

## Chains

`Chains(fit)` gives MCMCChains the scalar functionals of the fit, with
the four chains kept separate: `sigma`, the regression function at the
probes, and, as internals, the mean tree size and depth and the total
number of leaves.

``` julia
chains = Chains(fit)
summarystats(chains)
```

    Summary Statistics

      parameters      mean       std      mcse   ess_bulk   ess_tail      rhat   e ⋯
          Symbol   Float64   Float64   Float64    Float64    Float64   Float64     ⋯

           sigma    0.6335    0.0758    0.0131    33.7703   163.2828    1.1065     ⋯
      f_probe[1]   15.4959    0.5845    0.0642    82.7885   375.9529    1.0608     ⋯
      f_probe[2]   14.7426    0.5814    0.0370   246.2394   920.1681    1.0055     ⋯
      f_probe[3]   10.1562    0.5692    0.0474   143.8482   645.1599    1.0195     ⋯
      f_probe[4]    1.5849    0.5886    0.0345   292.3331   710.2289    1.0192     ⋯
      f_probe[5]    8.5735    0.5981    0.0403   223.7030   681.6344    1.0256     ⋯

                                                                    1 column omitted

``` julia
summarystats(chains[:, [:mean_tree_size, :mean_tree_depth], :]; sections = :internals)
```

    Summary Statistics

           parameters      mean       std      mcse   ess_bulk   ess_tail      rha ⋯
               Symbol   Float64   Float64   Float64    Float64    Float64   Float6 ⋯

       mean_tree_size    2.4740    0.0557    0.0051   117.8864   344.1939    1.055 ⋯
      mean_tree_depth    1.4170    0.0491    0.0042   136.3180   523.2453    1.046 ⋯

                                                                   2 columns omitted

The probes are the most direct check that the chains agree on the
function:

``` julia
plot(chains[:, [Symbol("f_probe[1]"), Symbol("f_probe[2]")], :]; seriestype = :traceplot)
```

![](03_convergence_and_diagnostics_files/figure-commonmark/cell-13-output-1.svg)

R-hat on `sigma` and on the probes is a necessary condition for
convergence, not a sufficient one: the ensemble of trees can still be
stuck in one region while these look settled. Agreement of independent
chains on several functionals is the evidence available.

## Acceptance

``` julia
acceptance_rates(fit)
```

    (grow = [0.27261517448092043, 0.27214462101076364, 0.2829625559008565, 0.27607356156474494], prune = [0.3038605098706819, 0.3072458520585291, 0.3161260269331752, 0.3092414173211655], change = [NaN, NaN, NaN, NaN], swap = [NaN, NaN, NaN, NaN], overall = [0.28739, 0.288625, 0.298625, 0.29172])

Most proposals are rejected, which is typical: a tree that already fits
its partial residual rarely gains from a random change. A rate near zero
would mean that the trees have stopped moving.

## Which variables are used

`variable_inclusion` counts, at each saved draw, the split rules that
use each variable, and summarizes them over the draws and chains.

``` julia
inclusion = variable_inclusion(fit)
DataFrame(variable = inclusion.names,
    mean_count = round.(inclusion.mean_count; digits = 1),
    mean_proportion = round.(inclusion.mean_proportion; digits = 3),
    used_in_draws = round.(inclusion.inclusion_probability; digits = 3))
```

<div><div style = "float: left;"><span>10×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | variable | mean_count | mean_proportion | used_in_draws |
|----:|:---------|-----------:|----------------:|--------------:|
|     | String   |    Float64 |         Float64 |       Float64 |
|   1 | x1       |       39.1 |           0.133 |           1.0 |
|   2 | x2       |       38.0 |           0.129 |           1.0 |
|   3 | x3       |       33.2 |           0.113 |           1.0 |
|   4 | x4       |       32.3 |            0.11 |           1.0 |
|   5 | x5       |       28.9 |           0.098 |           1.0 |
|   6 | x6       |       26.1 |           0.088 |           1.0 |
|   7 | x7       |       23.9 |           0.081 |           1.0 |
|   8 | x8       |       23.8 |           0.081 |           1.0 |
|   9 | x9       |       23.8 |           0.081 |           1.0 |
|  10 | x10      |       25.7 |           0.087 |           1.0 |

</div>

``` julia
plot(fit; kind = :inclusion)
```

![](03_convergence_and_diagnostics_files/figure-commonmark/cell-16-output-1.svg)

The five variables that enter $f$ are used more than the five that do
not, but the irrelevant ones are not ignored: with 200 trees and a
uniform prior on the split variable, every variable is chosen now and
then. Split counts measure use, not importance.

## Partial dependence

The partial dependence of $f$ on one variable is the average prediction
over the training rows with that variable set to a grid value and the
others left as observed, computed for every posterior draw. It averages
over the empirical distribution of the other predictors, which here are
independent of each other by construction. For $x_4$ the truth is linear
with slope 10; for $x_3$ it is a parabola with its minimum at 0.5.

``` julia
grid = collect(0.05:0.05:0.95)
pd4 = partial_dependence(fit, "x4"; grid = grid)
pd3 = partial_dependence(fit, "x3"; grid = grid, ice = true, rows = 1:60)
p4 = plot(grid, pd4.mean; ribbon = (pd4.mean .- pd4.lower, pd4.upper .- pd4.mean),
    label = "partial dependence", xlabel = "x4", ylabel = "f")
plot!(p4, grid, 10 .* grid .+ (mean(pd4.mean) - 10 * mean(grid)); linestyle = :dash,
    label = "slope 10")
p3 = plot(fit; kind = :partial_dependence, variable = "x3", pd_grid = grid, ice = true,
    rows = 1:60, ylabel = "f")
plot(p4, p3; layout = (1, 2), size = (800, 350))
```

![](03_convergence_and_diagnostics_files/figure-commonmark/cell-17-output-1.svg)

The truth curve for $x_4$ is drawn with an arbitrary vertical position,
because a partial dependence curve includes the average contribution of
the other variables. The grey curves for $x_3$ are individual
conditional expectations, one per row of the first 60: parallel curves
mean that $x_3$ acts additively, which it does in $f$.

## Summary

Run several chains, check R-hat and effective sample sizes on `sigma`
and on the function at a few fixed points, and read a passing check as
necessary rather than sufficient. The companion in `R/` runs the same
analysis with the R package BART, computing the convergence diagnostics
with coda.
