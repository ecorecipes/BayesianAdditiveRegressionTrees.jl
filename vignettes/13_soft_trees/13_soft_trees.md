# Soft BART: smooth trees with learned bandwidths
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [Fitting](#fitting)
- [Accuracy](#accuracy)
- [Smoothness](#smoothness)
- [Bandwidths](#bandwidths)
- [Sparsity](#sparsity)
- [Convergence](#convergence)
- [Notes](#notes)

## Overview

A BART tree routes each observation down one branch at every split, so a
sum of trees is a step function. A *soft* tree routes it down both
branches, with the probability of going left given by a logistic gate,

$$\psi_b(x) = \operatorname{logistic}\!\left(\frac{c_b - x_{j_b}}{\tau}\right),$$

and every tree has its own bandwidth $\tau$, which is learned (Linero
and Yang 2018). A small $\tau$ gives back a hard split; a large one a
gentle ramp. `soft_bart` fits this model with the sparse Dirichlet prior
on the split proportions, which lets the ensemble leave out predictors
that do not matter. This vignette fits it to a smooth function of three
out of ten predictors and compares it with ordinary BART.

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

Ten independent uniform predictors, of which three enter the mean:

$$f(x) = \sin(2\pi x_1) + 2 x_2^2 + x_3, \qquad y = f(x) + 0.3\,\varepsilon,
\quad \varepsilon \sim \mathcal{N}(0, 1).$$

There are 300 training rows and 500 test rows.

``` julia
df = CSV.read("data.csv", DataFrame)
test = CSV.read("data_test.csv", DataFrame)
names_x = ["x$j" for j in 1:10]
X = Matrix(df[:, names_x]); y = df.y
Xtest = Matrix(test[:, names_x])
size(X), size(Xtest)
```

    ((300, 10), (500, 10))

## Fitting

Soft BART with its default 20 trees, and ordinary BART with its default
200, each with 1000 draws after 1000 burn-in sweeps.

``` julia
soft = soft_bart(X, y; nburn = 1000, nsave = 1000, seed = 2026)
```

    SoftBARTFit(gaussian, 1000 draws x 1 chain, 20 soft trees)

``` julia
hard = bart(X, y; nburn = 1000, nsave = 1000, seed = 2026)
```

    BARTFit{Float64}: Gaussian BART, 300 observations, 10 predictors
      trees: 200, chains: 1, saved draws per chain: 1000 (burn-in 1000, thinning 1)
      retained: trees
      noise calibration: sigest = 0.5468 (ols)
      posterior mean of sigma: 0.1988
      acceptance: grow 33.5% prune 37.4%
      note: R-hat and effective sample sizes were not computed: load MCMCDiagnosticTools (`using MCMCDiagnosticTools`) to compute them.

## Accuracy

The error of each posterior mean against the true $f$ on the test rows:

``` julia
soft_mean = predict(soft, Xtest)
hard_mean = vec(mean(predict(hard, Xtest); dims = 2))
@printf("test RMSE against f: soft BART %.3f, BART %.3f\n",
    sqrt(mean(abs2, soft_mean .- test.f)), sqrt(mean(abs2, hard_mean .- test.f)))
```

    test RMSE against f: soft BART 0.101, BART 0.183

On this smooth function the soft ensemble’s error is the smaller of the
two, with a tenth as many trees.

## Smoothness

The fitted function along $x_1$, with every other predictor at $0.5$:

``` julia
grid = range(0, 1; length = 201)
G = fill(0.5, length(grid), 10)
G[:, 1] = grid
truth = sin.(2pi .* grid) .+ 2 * 0.5^2 .+ 0.5
p1 = plot(grid, truth; color = :black, linewidth = 2, label = "truth",
    xlabel = "x1", ylabel = "f", title = "Fitted function along x1")
plot!(p1, grid, predict(soft, G); linewidth = 2, label = "soft BART")
plot!(p1, grid, vec(mean(predict(hard, G); dims = 2)); linewidth = 1, label = "BART")
p1
```

![](13_soft_trees_files/figure-commonmark/cell-7-output-1.svg)

Both follow the sine. The hard fit, an average of step functions, shows
its steps; the soft fit’s steps are rounded off, though it is not
perfectly smooth either, because some trees learn small bandwidths and
with 300 rows spread over ten dimensions the data constrain the curve
only loosely.

## Bandwidths

The posterior draws of the bandwidths of all trees:

``` julia
histogram(vec(soft.bandwidths); bins = 60, normalize = :pdf, label = nothing,
    xlabel = "bandwidth tau", title = "Posterior of the bandwidths")
```

![](13_soft_trees_files/figure-commonmark/cell-8-output-1.svg)

``` julia
@printf("posterior mean bandwidth %.3f (prior mean 0.1)\n", mean(soft.bandwidths))
```

    posterior mean bandwidth 0.111 (prior mean 0.1)

## Sparsity

The posterior probability that each predictor is used by some tree:

``` julia
pip = posterior_inclusion_probabilities(soft)
DataFrame(predictor = names_x, inclusion = round.(pip; digits = 3))
```

<div><div style = "float: left;"><span>10×2 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | predictor | inclusion |
|----:|:----------|----------:|
|     | String    |   Float64 |
|   1 | x1        |       1.0 |
|   2 | x2        |       1.0 |
|   3 | x3        |       1.0 |
|   4 | x4        |     0.047 |
|   5 | x5        |     0.026 |
|   6 | x6        |     0.079 |
|   7 | x7        |     0.029 |
|   8 | x8        |     0.049 |
|   9 | x9        |     0.175 |
|  10 | x10       |      0.67 |

</div>

The three predictors that enter $f$ are used in every draw, and most of
the other seven in few. Inclusion is a posterior probability, not a
test: a split on an irrelevant predictor costs little once the trend is
fitted, and one of them is used in a substantial share of the draws
here. The Dirichlet prior concentrates the split proportions on the
predictors the data support:

``` julia
bar(names_x, vec(mean(soft.split_proportions; dims = (1, 2))); label = nothing,
    ylabel = "posterior mean of s", title = "Split proportions")
```

![](13_soft_trees_files/figure-commonmark/cell-11-output-1.svg)

## Convergence

The noise standard deviation by draw, with the true $0.3$; the draws
scatter around it with no trend:

``` julia
p2 = plot(vec(soft.sigma); label = "soft BART", xlabel = "draw", ylabel = "sigma")
hline!(p2, [0.3]; color = :black, linestyle = :dash, label = "truth")
p2
```

![](13_soft_trees_files/figure-commonmark/cell-12-output-1.svg)

## Notes

- The package’s sampler is exact for the stated prior at every step. The
  SoftBart R package differs in four steps of its chain; the
  documentation page “Soft Trees” lists them, and the parity report in
  the repository measures their effect.
- Predictors are mapped to $[0, 1]$ by their training empirical
  distribution functions, and the response is standardized; predictions
  are returned in the original units.
