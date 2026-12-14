# Grow-from-root warm starts
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [Two ways to start a chain](#two-ways-to-start-a-chain)
- [Traces](#traces)
- [Averages over the later sweeps](#averages-over-the-later-sweeps)
- [What to keep](#what-to-keep)
- [Notes](#notes)
- [Reference](#reference)

## Overview

A BART chain usually starts from an ensemble of root-only trees, and its
first sweeps are spent growing them. Grow-from-root, the tree sampler of
XBART (He and Hahn, 2023), regrows every tree from the root in one pass,
choosing at each node between stopping and each possible split in
proportion to its weight under the tree prior and the data. A few such
sweeps put the ensemble near where a long burn-in would.

Grow-from-root is an **approximate** sampler: its sweeps do not leave
the posterior invariant, and its draws are not posterior draws. This
vignette uses it the way it is meant to be used, as a warm start for the
exact sampler, and compares chains started that way with chains started
from root-only trees.

## Setup

``` julia
using BayesianAdditiveRegressionTrees
using CSV
using DataFrames
using Plots
using Printf
using Statistics
```

## Data

Friedman’s test function on ten independent uniform predictors, of which
the first five matter, with unit Gaussian noise; 1000 training rows and
a test set of 500 rows with the true function:

$$
f(x) = 10 \sin(\pi x_1 x_2) + 20 (x_3 - 0.5)^2 + 10 x_4 + 5 x_5, \qquad
y_i = f(x_i) + \varepsilon_i, \quad \varepsilon_i \sim \mathcal{N}(0, 1).
$$

``` julia
df = CSV.read("data.csv", DataFrame)
test = CSV.read("data_test.csv", DataFrame)
names_x = ["x$j" for j in 1:10]
X = Matrix(df[:, names_x]); y = df.y
Xtest = Matrix(test[:, names_x]); ftest = test.f
size(X), size(Xtest)
```

    ((1000, 10), (500, 10))

## Two ways to start a chain

Grow-from-root works on a `BARTSampler`, the package’s chain object.
Four chains start from root-only trees and run the exact sampler; four
more run five grow-from-root sweeps first and then the same exact
sampler. After every exact sweep the noise standard deviation (in the
units of `y`) and the root mean squared error of the current fit against
the true function on the test set are recorded.

``` julia
function run_chain(seed; ngfr, nsweeps = 300)
    sampler = BARTSampler(X, y; ntrees = 200, seed = seed)
    ngfr > 0 && grow_from_root!(sampler, ngfr)
    sigma_path = Float64[]
    rmse_path = Float64[]
    for _ in 1:nsweeps
        sample!(sampler, 1)
        push!(sigma_path, sigma_to_original(sampler.data.transform, sqrt(sampler.sigma2)))
        push!(rmse_path, sqrt(mean(abs2, predict(sampler, Xtest) .- ftest)))
    end
    return (; sigma = sigma_path, rmse = rmse_path)
end

cold = [run_chain(seed; ngfr = 0) for seed in 1:4]
warm = [run_chain(seed; ngfr = 5) for seed in 11:14]
nothing
```

## Traces

The first exact sweeps of each chain:

``` julia
p1 = plot(xlabel = "exact sweep", ylabel = "sigma", title = "Noise standard deviation",
    legend = :topright)
for (k, run) in enumerate(cold)
    plot!(p1, run.sigma; color = :gray, alpha = 0.7, label = k == 1 ? "from root" : "")
end
for (k, run) in enumerate(warm)
    plot!(p1, run.sigma; color = :steelblue, alpha = 0.8,
        label = k == 1 ? "after 5 grow-from-root sweeps" : "")
end
hline!(p1, [1.0]; color = :black, linestyle = :dash, label = "true sigma")
p2 = plot(xlabel = "exact sweep", ylabel = "RMSE", title = "Test error against f",
    legend = :topright)
for (k, run) in enumerate(cold)
    plot!(p2, run.rmse; color = :gray, alpha = 0.7, label = k == 1 ? "from root" : "")
end
for (k, run) in enumerate(warm)
    plot!(p2, run.rmse; color = :steelblue, alpha = 0.8,
        label = k == 1 ? "after 5 grow-from-root sweeps" : "")
end
plot(p1, p2; layout = (1, 2), size = (900, 350))
```

![](08_grow_from_root_files/figure-commonmark/cell-5-output-1.svg)

The chains started from root-only trees begin with a noise standard
deviation and a test error about twice their later values, because the
ensemble does not yet explain the response, and need several tens of
sweeps to come down. The warm-started chains begin close to where the
others arrive. After that the test errors of the two groups overlap. The
noise standard deviation keeps drifting slowly downward in both groups
over the 300 sweeps, the warm-started chains a little lower: 300 sweeps
are not a converged run, whatever the start, and the vignette
“Convergence and diagnostics” shows how to check one. The exact sweeps
target the same posterior from either start; the warm start only changes
where they begin.

## Averages over the later sweeps

Means over exact sweeps 101 to 300 of each chain:

``` julia
summary_of(runs) = (sigma = mean(mean(r.sigma[101:end]) for r in runs),
    rmse = mean(mean(r.rmse[101:end]) for r in runs))
for (label, runs) in (("from root", cold), ("after grow-from-root", warm))
    s = summary_of(runs)
    @printf("%-22s mean sigma %.3f   mean test RMSE %.3f\n", label, s.sigma, s.rmse)
end
```

    from root              mean sigma 0.926   mean test RMSE 0.992
    after grow-from-root   mean sigma 0.884   mean test RMSE 0.997

and over the first 20 exact sweeps:

``` julia
early(runs) = (sigma = mean(mean(r.sigma[1:20]) for r in runs),
    rmse = mean(mean(r.rmse[1:20]) for r in runs))
for (label, runs) in (("from root", cold), ("after grow-from-root", warm))
    s = early(runs)
    @printf("%-22s mean sigma %.3f   mean test RMSE %.3f\n", label, s.sigma, s.rmse)
end
```

    from root              mean sigma 1.512   mean test RMSE 1.556
    after grow-from-root   mean sigma 0.989   mean test RMSE 1.081

## What to keep

Draws are kept only from the exact sweeps, after a burn-in that the warm
start shortens but does not remove. `bart` accepts `ngfr` directly to
run grow-from-root warm-start sweeps before the `nburn` exact burn-in
sweeps (with optional `num_features_subsample` and `nosplit_penalty`
keywords):

``` julia
fit = bart(X, y; ntrees = 200, ngfr = 5, nburn = 100, nsave = 200, seed = 99)
posterior_mean = predict(fit, Xtest)
@printf("RMSE of the posterior mean against f: %.3f\n",
    sqrt(mean(abs2, posterior_mean .- ftest)))
```

    RMSE of the posterior mean against f: 0.761

For explicit step-by-step control over the schedule, the low-level
`BARTSampler` + `grow_from_root!` interface remains available
(`grow_from_root!(sampler, 5)` followed by `sample!(sampler, 100)`).

## Notes

- Grow-from-root uses the same tree prior as the exact sampler, so a
  node that has no legal rule, or is at the depth limit, stays a leaf,
  and the split probability at depth $d$ is the prior’s.
- StochTree’s grow-from-root sampler weighs candidate splits differently
  (every predictor-cutpoint pair equally) and, in nodes larger than its
  cutpoint grid, offers few candidates when the predictor has ties. The
  package’s compatibility mode reproduces it exactly for comparison; see
  the documentation page “Compatibility Mode”.

## Reference

He, J. and Hahn, P. R. (2023). Stochastic tree ensembles for regularized
nonlinear regression. *Journal of the American Statistical Association*
118(541), 551-570.
