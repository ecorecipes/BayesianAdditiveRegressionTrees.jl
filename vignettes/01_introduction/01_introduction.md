# Introduction to BART with BayesianAdditiveRegressionTrees.jl
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [Fitting](#fitting)
- [Prediction](#prediction)
- [Credible and predictive
  intervals](#credible-and-predictive-intervals)
- [The noise standard deviation](#the-noise-standard-deviation)
- [Which predictors are used](#which-predictors-are-used)
- [What the sampler did](#what-the-sampler-did)
- [Summary](#summary)

## Overview

**Bayesian additive regression trees (BART)** model a response as a sum
of many small regression trees:

$$y_i = \sum_{j=1}^{m} g(x_i; T_j, M_j) + \varepsilon_i, \qquad
\varepsilon_i \sim \mathcal{N}(0, \sigma^2),$$

where $T_j$ is a binary tree whose internal nodes carry rules of the
form $x_v \le c$, $M_j$ holds one value for each leaf of $T_j$, and
$g(x; T_j, M_j)$ is the value of the leaf that $x$ falls in. Priors keep
each tree small and each leaf value modest, so that every tree explains
only a little and the sum does the work. The posterior is explored by
Markov chain Monte Carlo, one tree at a time, and every prediction comes
with a posterior distribution.

This vignette fits the model to simulated data with a known truth,
predicts at new points, compares the two kinds of interval, looks at the
trace of the noise standard deviation, and counts how often each
predictor is used in a split. The model and the sampler are stated
precisely on the documentation page “The BART Model”.

## Setup

``` julia
using BayesianAdditiveRegressionTrees
using CSV
using DataFrames
using Plots
using Printf
using Random
using Statistics
```

## Data

The data are simulated from Friedman’s test function on ten independent
uniform predictors, of which only the first five matter:

$$f(x) = 10 \sin(\pi x_1 x_2) + 20 (x_3 - 0.5)^2 + 10 x_4 + 5 x_5, \qquad
y_i = f(x_i) + \varepsilon_i, \quad \varepsilon_i \sim \mathcal{N}(0, 1).$$

There are 500 training rows and 500 test rows. Both files were written
by `vignettes/generate_data.jl` with a fixed seed and also hold the true
$f$, which a real analysis would not have.

``` julia
train = CSV.read("data.csv", DataFrame)
test = CSV.read("data_test.csv", DataFrame)
predictors = ["x$j" for j in 1:10]
X = Matrix(train[:, predictors])
y = train.y
Xtest = Matrix(test[:, predictors])
first(train[:, ["x1", "x2", "x3", "y", "f"]], 5)
```

<div><div style = "float: left;"><span>5×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row |       x1 |       x2 |        x3 |       y |       f |
|----:|---------:|---------:|----------:|--------:|--------:|
|     |  Float64 |  Float64 |   Float64 | Float64 | Float64 |
|   1 | 0.439606 |  0.69212 |  0.432853 | 10.3453 | 10.7105 |
|   2 | 0.946748 | 0.147588 |  0.817553 | 20.6177 | 19.7211 |
|   3 | 0.291377 | 0.063912 | 0.0505765 | 8.21962 | 7.00639 |
|   4 | 0.699976 | 0.996542 |  0.893166 | 24.1742 | 22.4052 |
|   5 | 0.630678 | 0.910214 |  0.782131 | 21.3103 | 21.6807 |

</div>

The function values span a wide range compared with the noise:

``` julia
@printf("standard deviation of f: %.2f   noise: %.2f\n", std(train.f), std(train.y .- train.f))
```

    standard deviation of f: 4.91   noise: 0.97

## Fitting

`bart` takes a matrix with observations in rows and a response vector.
The defaults are 200 trees, 1000 burn-in sweeps and 1000 saved sweeps
per chain. We run four chains; `seed` determines all of them, whatever
the number of threads.

``` julia
fit = bart(X, y; nchains = 4, seed = 20261127)
```

    BARTFit{Float64}: Gaussian BART, 500 observations, 10 predictors
      trees: 200, chains: 4, saved draws per chain: 1000 (burn-in 1000, thinning 1)
      retained: trees
      noise calibration: sigest = 2.422 (ols)
      posterior mean of sigma: 0.6655

The line “noise calibration” reports the noise scale used to set the
prior of $\sigma$. None was supplied, so it is the residual standard
deviation of a least-squares fit of `y` on the predictors
(`noise_scale_estimate`).

## Prediction

`predict` returns the posterior mean of $f$ at new rows, in the units of
`y`.

``` julia
fhat = predict(fit, Xtest)
rmse = sqrt(mean(abs2, fhat .- test.f))
rmse_mean = sqrt(mean(abs2, mean(y) .- test.f))
@printf("test RMSE against the true f: %.3f   (predicting the training mean: %.3f)\n",
    rmse, rmse_mean)
```

    test RMSE against the true f: 0.791   (predicting the training mean: 4.679)

With `draws = true` it returns every retained draw of $f$, with the draw
index first and the chain index second:

``` julia
draws = predict(fit, Xtest; draws = true)
size(draws)
```

    (1000, 4, 500)

## Credible and predictive intervals

A **credible interval** is for the regression function $f(x)$. A
**predictive interval** is for a new observation at $x$ and includes the
noise. They are different functions.

``` julia
credible = credible_interval(fit, Xtest; level = 0.95)
predictive = predictive_interval(fit, Xtest; level = 0.95, rng = Xoshiro(1))
@printf("mean width: credible %.2f, predictive %.2f\n",
    mean(credible.upper .- credible.lower), mean(predictive.upper .- predictive.lower))
@printf("share of test points whose true f lies in the credible interval: %.3f\n",
    mean(credible.lower .<= test.f .<= credible.upper))
```

    mean width: credible 3.92, predictive 4.73
    share of test points whose true f lies in the credible interval: 0.980

The next figure plots the posterior mean against the truth for the test
rows, with the credible intervals as vertical bars.

``` julia
order = sortperm(test.f)
scatter(test.f[order], fhat[order];
    yerror = (fhat[order] .- credible.lower[order], credible.upper[order] .- fhat[order]),
    markersize = 2, markerstrokewidth = 0.5, color = :steelblue, alpha = 0.6,
    label = "posterior mean with 95% credible interval",
    xlabel = "true f(x)", ylabel = "predicted f(x)",
    title = "Test rows: prediction against truth", legend = :topleft)
plot!([extrema(test.f)...], [extrema(test.f)...];
    color = :red, linestyle = :dash, linewidth = 2, label = "identity")
```

![](01_introduction_files/figure-commonmark/cell-9-output-1.svg)

## The noise standard deviation

`sigma` returns the draws of $\sigma$ in the units of `y`, one column
per chain. The data were simulated with $\sigma = 1$.

``` julia
s = sigma(fit)
@printf("posterior mean %.3f, central 95%% interval (%.3f, %.3f)\n",
    mean(s), quantile(vec(s), 0.025), quantile(vec(s), 0.975))
println("mean by chain: ", round.(vec(mean(s; dims = 1)); digits = 3))
```

    posterior mean 0.666, central 95% interval (0.527, 0.786)
    mean by chain: [0.708, 0.665, 0.697, 0.593]

``` julia
plot(s; xlabel = "saved draw", ylabel = "sigma", linewidth = 0.7,
    label = permutedims(["chain $c" for c in 1:4]),
    title = "Trace of sigma, default prior (200 trees, k = 2)")
hline!([1.0]; color = :black, linestyle = :dash, linewidth = 2, label = "value used to simulate")
```

![](01_introduction_files/figure-commonmark/cell-11-output-1.svg)

Two things stand out. The chains do not agree closely, which says that
1000 burn-in sweeps is short for this quantity. And the posterior sits
well below the value that generated the data. The second is not a
failure of the sampler. The prior of $f$ is set from the *range* of the
response, and here the signal is large compared with the noise, so with
200 trees and the default $k = 2$ the ensemble is free enough to fit
part of the noise: the residual standard deviation of the posterior mean
at the training rows is far below one.

``` julia
@printf("standard deviation of training residuals: %.3f\n", std(residuals(fit)))
```

    standard deviation of training residuals: 0.359

The hyperparameter $k$ sets the prior standard deviation of a leaf
value, $0.5 / (k \sqrt{m})$ on the scaled response, and a larger $k$
shrinks the trees harder. With fewer trees and $k = 3$:

``` julia
fit3 = bart(X, y; ntrees = 50, k = 3.0, nchains = 4, seed = 20261127)
s3 = sigma(fit3)
fhat3 = predict(fit3, Xtest)
credible3 = credible_interval(fit3, Xtest)
@printf("sigma: posterior mean %.3f, central 95%% interval (%.3f, %.3f)\n",
    mean(s3), quantile(vec(s3), 0.025), quantile(vec(s3), 0.975))
@printf("test RMSE against the true f: %.3f\n", sqrt(mean(abs2, fhat3 .- test.f)))
@printf("share of test points whose true f lies in the credible interval: %.3f\n",
    mean(credible3.lower .<= test.f .<= credible3.upper))
```

    sigma: posterior mean 0.928, central 95% interval (0.824, 1.024)
    test RMSE against the true f: 0.727
    share of test points whose true f lies in the credible interval: 0.954

``` julia
plot(s3; xlabel = "saved draw", ylabel = "sigma", linewidth = 0.7,
    label = permutedims(["chain $c" for c in 1:4]),
    title = "Trace of sigma, 50 trees and k = 3")
hline!([1.0]; color = :black, linestyle = :dash, linewidth = 2, label = "value used to simulate")
```

![](01_introduction_files/figure-commonmark/cell-14-output-1.svg)

This is one simulated data set, so it shows that the prior matters here,
not which setting is better in general. Choosing $k$ and the number of
trees is the subject of a later vignette.

## Which predictors are used

`varcount` gives, for each saved draw, the number of split rules in the
ensemble that use each predictor. Averaged over draws and chains for the
default fit:

``` julia
counts = vec(mean(varcount(fit); dims = (1, 2)))
bar(predictors, counts; legend = false, xlabel = "predictor",
    ylabel = "mean number of split rules per draw",
    title = "Split counts (x1 to x5 enter the true function)",
    color = [fill(:steelblue, 5); fill(:gray, 5)])
```

![](01_introduction_files/figure-commonmark/cell-15-output-1.svg)

The predictors $x_1$ to $x_4$ are used most. $x_5$, whose effect is the
weakest, is used about as often as the irrelevant predictors, and those
are far from unused: with 200 trees there are many rules to place, and a
split on an irrelevant predictor costs little. Split counts measure use,
not effect.

## What the sampler did

``` julia
rates = acceptance_rates(fit)
println("acceptance rate by chain: ", round.(rates.overall; digits = 3))
@printf("mean leaves per tree: %.2f   mean tree depth: %.2f\n",
    mean(tree_sizes(fit)), mean(tree_depths(fit)))
```

    acceptance rate by chain: [0.284, 0.277, 0.282, 0.257]
    mean leaves per tree: 2.48   mean tree depth: 1.42

The trees are small, as the prior intends: about two and a half leaves
each on average.

Every fit records what was sampled and how. The model fingerprint
identifies the posterior target (data preparation, priors, calibration),
and the transition fingerprint identifies the run (kernel, schedule,
seed):

``` julia
println(fit.model_fingerprint[1:16], "…  ", fit.transition_fingerprint[1:16], "…")
fit == bart(X, y; nchains = 4, seed = 20261127)
```

    0f81ce11b58f29d5…  7dc41f7872e3b29d…

    true

## Summary

In this vignette we:

1.  Fitted a Gaussian BART model with `bart` and read the summary of the
    fit
2.  Predicted the regression function at new rows with `predict`
3.  Distinguished credible intervals for $f$ from predictive intervals
    for new observations
4.  Looked at the trace of $\sigma$, saw that the default prior left it
    below the simulated value on these data, and saw that with fewer
    trees and a stronger leaf prior its interval contained that value
5.  Counted the split rules that use each predictor with `varcount`
6.  Checked acceptance rates, tree sizes and the reproducibility of a
    seeded run

The companion in `R/` runs a comparable analysis on the same files with
the R package dbarts. The two engines do not sample the same posterior
by default (their default cutpoint grids differ, and other details of
the two priors have not been compared), so the two sets of numbers are
not expected to match, and no equivalence is claimed. Matched
comparisons are planned for a later milestone.
