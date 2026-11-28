# Priors and calibration
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The response transform](#the-response-transform)
- [The noise prior](#the-noise-prior)
- [The tree prior](#the-tree-prior)
- [The leaf prior and k](#the-leaf-prior-and-k)
- [The number of trees](#the-number-of-trees)
- [The cutpoint grid](#the-cutpoint-grid)
- [Summary](#summary)

## Overview

BART works because of its priors. Three of them carry the model:

- the **tree prior**, under which a node at depth $d$ splits with
  probability $\alpha (1 + d)^{-\beta}$, so trees stay small;
- the **leaf prior**, $\mu \sim \mathcal{N}(0, \tau^2)$ with
  $\tau = 0.5 / (k \sqrt{m})$ on the transformed response scale, so that
  a sum of $m$ leaf values stays within the range of the data with high
  probability;
- the **noise prior**,
  $\sigma^2 \sim \mathrm{InverseGamma}(\nu/2, \nu\lambda/2)$, with
  $\lambda$ chosen so that $P(\sigma < \hat\sigma) = q$ for a rough
  estimate $\hat\sigma$ of the noise level.

This vignette shows how each is set from the data and from the keywords
of `bart`, and what changing it does to the fit. The definitions are on
the documentation page “The BART Model”; the package’s defaults are
$m = 200$, $\alpha = 0.95$, $\beta = 2$, $k = 2$, $\nu = 3$ and
$q = 0.9$.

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

One predictor, so that fits can be drawn as curves:

$$f(x) = \sin(2\pi x) + 2 x^2, \qquad y_i = f(x_i) + \varepsilon_i, \quad
\varepsilon_i \sim \mathcal{N}(0, 0.3^2), \qquad x_i \sim U(0, 1),$$

with 150 rows, simulated by `vignettes/generate_data.jl`.

``` julia
df = CSV.read("data.csv", DataFrame)
X = reshape(df.x, :, 1)
y = df.y
grid = reshape(collect(range(0, 1; length = 201)), :, 1)
truth = sin.(2pi .* vec(grid)) .+ 2 .* vec(grid) .^ 2
scatter(df.x, y; markersize = 2, label = "data", xlabel = "x", ylabel = "y")
plot!(vec(grid), truth; linewidth = 2, label = "f(x)")
```

![](02_priors_and_calibration_files/figure-commonmark/cell-3-output-1.svg)

## The response transform

Every prior is stated on a transformed response, $y^* = (y - c)/s$,
which maps the training range of $y$ to $[-1/2, 1/2]$. The transform is
fitted once, recorded, and undone for every reported quantity.

``` julia
data = BARTData(X, y)
data.transform
```

    ResponseTransform{Float64}(offset = 0.8578491512584949, scale = 2.6569960033440996, kind = :training_range_half_unit)

## The noise prior

The rough noise estimate $\hat\sigma$ is, by default, the residual
standard deviation of a least-squares fit of $y$ on the predictors. It
is deliberately pessimistic when $f$ is not linear: here the straight
line misses the curve, so $\hat\sigma$ is larger than the true 0.3.

``` julia
estimate = noise_scale_estimate(X, y)
```

    (sigest = 0.5666863406282744, method = :ols, rank = 2, residual_df = 148)

With $\nu = 3$ and $q = 0.9$, $\lambda$ puts 90% of the prior mass of
$\sigma$ below $\hat\sigma$ (on the transformed scale):

``` julia
sigest_star = estimate.sigest / data.transform.scale
lambda = calibrate_lambda(sigest_star, 3.0, 0.9)
config = gaussian_model_config(data; sigest = estimate.sigest)
(lambda = lambda, recorded = config.lambda, sigest_transformed = config.sigest_transformed)
```

    (lambda = 0.008860813489284233, recorded = 0.008860813489284233, sigest_transformed = 0.21328084043598183)

The prior of $\sigma$ in original units can be simulated directly: for
an integer $\nu$, $\sigma^2 = s^2 \nu\lambda / \chi^2_\nu$. Larger $\nu$
concentrates it; larger $q$ moves it down.

``` julia
function prior_sigma(rng, nu, q, n)
    lam = calibrate_lambda(sigest_star, Float64(nu), q)
    return [data.transform.scale * sqrt(nu * lam / sum(abs2, randn(rng, nu))) for _ in 1:n]
end
rng = Xoshiro(2)
p = plot(; xlabel = "sigma (original units)", ylabel = "prior density", xlims = (0, 1.5))
for (nu, q) in ((3, 0.9), (3, 0.99), (10, 0.75))
    draws = prior_sigma(rng, nu, q, 20_000)
    stephist!(p, draws; normalize = :pdf, bins = range(0, 1.5; length = 61),
        label = "nu = $nu, q = $q")
end
vline!(p, [estimate.sigest]; linestyle = :dash, color = :black, label = "sigest")
vline!(p, [0.3]; color = :gray, label = "true sigma")
p
```

![](02_priors_and_calibration_files/figure-commonmark/cell-7-output-1.svg)

By construction the default prior puts 90% of its mass below
$\hat\sigma$, with its mode well below it, so a pessimistic $\hat\sigma$
does not hold the posterior up. The likelihood then moves the posterior;
with 150 rows the default prior is dominated:

``` julia
fit = bart(X, y; nburn = 1000, nsave = 1000, seed = 1)
@printf("posterior mean of sigma %.3f, 95%% interval (%.3f, %.3f)\n",
    mean(sigma(fit)), quantile(vec(sigma(fit)), 0.025), quantile(vec(sigma(fit)), 0.975))
```

    posterior mean of sigma 0.305, 95% interval (0.268, 0.347)

A different $\hat\sigma$ can be passed as `sigest`; it changes the
prior, and therefore the model fingerprint.

``` julia
supplied = bart(X, y; sigest = 0.3, nburn = 1000, nsave = 1000, seed = 1)
(supplied.sigest_method, supplied.model_fingerprint == fit.model_fingerprint)
```

    (:supplied, false)

## The tree prior

The probability that a node splits falls with its depth:

``` julia
priors = [(0.95, 2.0), (0.95, 1.0), (0.5, 2.0)]
rows = [[split_probability(TreePrior(; alpha = a, beta = b), d) for d in 0:4] for (a, b) in priors]
DataFrame(depth = 0:4, a095_b2 = rows[1], a095_b1 = rows[2], a05_b2 = rows[3])
```

<div><div style = "float: left;"><span>5×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | depth |  a095_b2 |  a095_b1 |    a05_b2 |
|----:|------:|---------:|---------:|----------:|
|     | Int64 |  Float64 |  Float64 |   Float64 |
|   1 |     0 |     0.95 |     0.95 |       0.5 |
|   2 |     1 |   0.2375 |    0.475 |     0.125 |
|   3 |     2 | 0.105556 | 0.316667 | 0.0555556 |
|   4 |     3 | 0.059375 |   0.2375 |   0.03125 |
|   5 |     4 |    0.038 |     0.19 |      0.02 |

</div>

A node with no legal rule, one that would leave a child without training
rows, cannot split, so the prior over whole trees depends on the design.
`draw_tree` samples a tree from it for these data:

``` julia
rng = Xoshiro(3)
p = plot(; xlabel = "leaves per tree", ylabel = "prior probability")
for (a, b) in priors
    prior = TreePrior(; alpha = a, beta = b)
    sizes = [draw_tree(rng, data, prior).tree.nleaves for _ in 1:20_000]
    counts = [count(==(k), sizes) / length(sizes) for k in 1:8]
    plot!(p, 1:8, counts; marker = :circle, label = "alpha = $a, beta = $b")
end
p
```

![](02_priors_and_calibration_files/figure-commonmark/cell-11-output-1.svg)

Under the default most trees have two or three leaves. Each tree is a
weak learner; the sum of 200 of them is not.

## The leaf prior and k

$k$ sets how far the sum of leaf values can move from the centre of the
data a priori: the prior standard deviation of $f(x)$ on the transformed
scale is $0.5 / k$. A small $k$ lets the trees fit more of the data; a
large $k$ shrinks the fit towards the mean.

``` julia
p = scatter(df.x, y; markersize = 1.5, color = :gray, label = "data",
    xlabel = "x", ylabel = "posterior mean of f")
plot!(p, vec(grid), truth; color = :black, linewidth = 2, label = "f(x)")
rmse = Dict{Float64,Float64}()
for k in (0.5, 2.0, 6.0)
    fit_k = bart(X, y; k = k, nburn = 1000, nsave = 1000, seed = 1)
    curve = predict(fit_k, grid)
    rmse[k] = sqrt(mean(abs2, curve .- truth))
    plot!(p, vec(grid), curve; linewidth = 1.5, label = "k = $k")
end
p
```

![](02_priors_and_calibration_files/figure-commonmark/cell-12-output-1.svg)

``` julia
for k in (0.5, 2.0, 6.0)
    @printf("k = %.1f: root mean squared distance to f on the grid %.3f\n", k, rmse[k])
end
```

    k = 0.5: root mean squared distance to f on the grid 0.187
    k = 2.0: root mean squared distance to f on the grid 0.086
    k = 6.0: root mean squared distance to f on the grid 0.186

## The number of trees

With one tree the posterior mean is close to a single coarse step
function. With more trees each tree contributes a small step, and the
posterior mean follows the curve in many small steps.

``` julia
p = scatter(df.x, y; markersize = 1.5, color = :gray, label = "data",
    xlabel = "x", ylabel = "posterior mean of f")
plot!(p, vec(grid), truth; color = :black, linewidth = 2, label = "f(x)")
for m in (1, 20, 200)
    fit_m = bart(X, y; ntrees = m, nburn = 1000, nsave = 1000, seed = 1)
    plot!(p, vec(grid), predict(fit_m, grid); linewidth = 1.5, label = "ntrees = $m")
end
p
```

![](02_priors_and_calibration_files/figure-commonmark/cell-14-output-1.svg)

## The cutpoint grid

Rules split at cutpoints fixed before sampling. By default there is one
between each pair of adjacent distinct training values; `QuantileGrid`
and `UniformGrid` cap the number per predictor. A coarse grid is a
different model: the fitted function can change only at the cutpoints.

``` julia
p = plot(vec(grid), truth; color = :black, linewidth = 2, label = "f(x)",
    xlabel = "x", ylabel = "posterior mean of f")
for (label, rule) in (("midpoints ($(length(data.cutpoints[1])))", nothing), ("QuantileGrid(8)", QuantileGrid(8)),
    ("UniformGrid(8)", UniformGrid(8)))
    fit_g = bart(X, y; cutpoints = rule, nburn = 1000, nsave = 1000, seed = 1)
    plot!(p, vec(grid), predict(fit_g, grid); linewidth = 1.5, label = label)
end
p
```

![](02_priors_and_calibration_files/figure-commonmark/cell-15-output-1.svg)

## Summary

The priors are set from the data in a recorded, reproducible way: the
response transform from its range, the noise prior from a rough noise
estimate, the leaf prior from $k$ and the number of trees. Each keyword
that changes them changes the model fingerprint. The defaults are the
package’s own choice and are not claimed to equal any other
implementation’s; the companion in `R/` runs the corresponding settings
of the R package BART.
