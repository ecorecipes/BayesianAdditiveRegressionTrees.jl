# Ordinal and binary outcomes with the complementary log-log link
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [Fitting](#fitting)
- [Category probabilities](#category-probabilities)
- [The cutpoints](#the-cutpoints)
- [A binary outcome](#a-binary-outcome)
- [Notes](#notes)

## Overview

`bart_cloglog` fits BART to an ordered categorical outcome as a grouped
proportional-hazards model: category $k$ “happens” with the discrete
hazard $1 - \exp(-\exp(g_k + \eta(x)))$ given that no earlier category
did, so that

$$P(Y \le k \mid x) = 1 - \exp\bigl(-e^{\eta(x)} c_k\bigr), \qquad
c_k = e^{g_1} + \dots + e^{g_k}, \quad g_1 = 0,$$

with $\eta$ a sum of trees. With two categories it is binary regression
with the complementary log-log link. This vignette fits a four-category
outcome simulated from the model, compares the estimated probabilities
and cutpoints with the truth, and fits the binary outcome “first
category or not” with the cloglog link and with probit BART.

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

Four independent uniform predictors, of which two enter

$$\eta(x) = 1.5 \sin(\pi x_1) + 2 (x_2 - 0.5) - 2,$$

and four categories, labelled 1 to 4, with increments
$(g_1, g_2, g_3) = (0,
0.5, 1)$. There are 800 training rows and 500 test rows with their true
category probabilities.

``` julia
df = CSV.read("data.csv", DataFrame)
test = CSV.read("data_test.csv", DataFrame)
names_x = ["x$j" for j in 1:4]
X = Matrix(df[:, names_x]); y = df.y
Xtest = Matrix(test[:, names_x])
truth = Matrix(test[:, ["p1", "p2", "p3", "p4"]])
[k => count(==(k), y) for k in 1:4]
```

    4-element Vector{Pair{Int64, Int64}}:
     1 => 269
     2 => 222
     3 => 150
     4 => 159

## Fitting

50 trees; 1000 draws after 1000 burn-in sweeps. The leaves’ prior is
calibrated to the number of trees, so that $\eta$ starts with prior mean
near zero and standard deviation near 1.5.

``` julia
fit = bart_cloglog(X, y; ntrees = 50, nsave = 1000, nburn = 1000, seed = 2026)
```

    CloglogFit(1000 draws, 50 trees, 4 categories)

## Category probabilities

`predict(fit, X)` returns the posterior mean probability of every
category (rows by categories, column $k$ is `fit.labels[k]`), and
`class_probabilities` adds credible intervals.

``` julia
P = predict(fit, Xtest)
plots = map(1:4) do k
    p = scatter(truth[:, k], P[:, k]; markersize = 2, alpha = 0.5, legend = false,
        xlabel = "true P(Y = $k)", ylabel = "estimate", title = "category $k")
    plot!(p, [0, 1], [0, 1]; color = :black)
end
plot(plots...; layout = (2, 2), size = (700, 600))
```

![](18_cloglog_files/figure-commonmark/cell-5-output-1.svg)

``` julia
s = class_probabilities(fit, Xtest)
@printf("mean absolute error of the probabilities %.3f; 95%% intervals cover %.2f of the true ones\n",
    mean(abs.(P .- truth)), mean(s.lower .<= truth .<= s.upper))
```

    mean absolute error of the probabilities 0.026; 95% intervals cover 1.00 of the true ones

The estimates lie along the diagonal for every category.

## The cutpoints

`fit.gamma` holds the draws of the increments $g_k$ (rows) with
$g_1 = 0$ fixed:

``` julia
for k in 2:3
    g = fit.gamma[k, :]
    @printf("g_%d: posterior mean %.2f, 95%% interval [%.2f, %.2f]; truth %.1f\n", k,
        mean(g), quantile(g, 0.025), quantile(g, 0.975), (k - 1) / 2)
end
```

    g_2: posterior mean 0.58, 95% interval [0.39, 0.78]; truth 0.5
    g_3: posterior mean 1.05, 95% interval [0.84, 1.26]; truth 1.0

Both intervals contain the true increments.

## A binary outcome

“The first category or not” follows a binary cloglog model with the same
$\eta$: $P(Y = 1 \mid x) = 1 - \exp(-e^{\eta(x)})$. `bart_cloglog`
models the probability of the first label, so the event is coded 0 here.
Probit BART fits the same indicator with the wrong link.

``` julia
event = Int.(y .== 1)
binary = bart_cloglog(X, 1 .- event; ntrees = 50, nsave = 1000, nburn = 1000, seed = 2026)
probit = bart(X, event; outcome = ProbitOutcome(), ntrees = 50, nsave = 1000, nburn = 1000,
    seed = 2026)
p_cloglog = predict(binary, Xtest)[:, 1]
p_probit = class_probabilities(probit, Xtest).probability
@printf("mean absolute error of P(Y = 1): cloglog %.3f, probit %.3f\n",
    mean(abs.(p_cloglog .- test.p1)), mean(abs.(p_probit .- test.p1)))
```

    mean absolute error of P(Y = 1): cloglog 0.053, probit 0.057

Here the cloglog fit, whose link is the true one, has the slightly
smaller error.

## Notes

- Labels must be integers whose distinct values are consecutive; any
  starting value is allowed (here 1).
- StochTree’s cloglog model fixes the leaves’ prior at shape and rate 2
  whatever the number of trees; `leaf_shape = 2, leaf_rate = 2`
  reproduces it. The documentation page “Complementary Log-Log Outcomes”
  gives the sampler; the R companion runs StochTree on the same files.
