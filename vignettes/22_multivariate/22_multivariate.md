# Multivariate and mixed outcomes
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [Two continuous outcomes](#two-continuous-outcomes)
- [Adding a binary outcome](#adding-a-binary-outcome)
- [What is not here](#what-is-not-here)

## Overview

`fixed_depth_mvbart` fits several outcomes at once with one forest whose
leaves hold a vector, one value per outcome. Each outcome is continuous
or binary (probit). The model is a port of bartz 0.14.0 and uses its
fixed-depth trees: every tree has a hard maximum depth, which is part of
the model. When every outcome is continuous the errors have a full
covariance matrix with a Wishart prior; with a binary outcome among them
the error covariance is diagonal, as in bartz, and the outcomes are
linked only through the shared trees and the covariance of the leaves.

This vignette fits two correlated continuous outcomes jointly and then
adds a binary one.

## Setup

``` julia
using BayesianAdditiveRegressionTrees
using CSV
using DataFrames
using Plots
using Printf
using SpecialFunctions: erfc
using Statistics
```

## Data

Four independent uniform predictors. Two continuous outcomes,
$y_1 = 2 \sin(\pi x_1) + x_3 + e_1$ and $y_2 = x_2 + [x_1 > 0.5] + e_2$,
whose errors have variances 0.25 and 0.36 and correlation 0.5, and a
binary outcome $y_3 = [f_3 + e_3 > 0]$ with
$f_3 = 1.5 [x_4 > 0.5] - 0.75 +
(x_1 - 0.5)$ and $e_3 \sim \mathcal{N}(0, 1)$. 300 training rows and 500
test rows with the true $f_1, f_2, f_3$.

``` julia
df = CSV.read("data.csv", DataFrame)
test = CSV.read("data_test.csv", DataFrame)
names_x = ["x$j" for j in 1:4]
X = Matrix(df[:, names_x])
Xtest = Matrix(test[:, names_x])
size(X), size(Xtest)
```

    ((300, 4), (500, 4))

## Two continuous outcomes

`Y` has one column per outcome. The priors follow bartz’s defaults: the
offset is the mean of each outcome, the leaf scale comes from each
outcome’s range, and the error precision has a Wishart prior centred on
the variances of the outcomes.

``` julia
Y = Matrix(df[:, [:y1, :y2]])
fit = fixed_depth_mvbart(X, Y; ntrees = 50, max_depth = 4, nburn = 1000, nsave = 1000,
    nchains = 2, seed = 22)
```

    MultivariateFixedDepthFit(1000 draws x 2 chains, 2 components [continuous, continuous], 50 trees of maximum depth 4, Float64)

The draws of the error covariance give the error correlation:

``` julia
C = error_covariance(fit)                      # 2 x 2 x nsave x nchains
rho = vec(C[1, 2, :, :] ./ sqrt.(C[1, 1, :, :] .* C[2, 2, :, :]))
(mean_covariance = round.(dropdims(mean(C; dims = (3, 4)); dims = (3, 4)); digits = 3),
    correlation = round(mean(rho); digits = 3),
    interval = round.(quantile(rho, [0.025, 0.975]); digits = 3))
```

    (mean_covariance = [0.274 0.149; 0.149 0.313], correlation = 0.508, interval = [0.407, 0.601])

``` julia
histogram(rho; bins = 40, normalize = :pdf, label = "posterior draws",
    xlabel = "error correlation", ylabel = "density")
vline!([0.5]; label = "true value", linewidth = 2)
```

![](22_multivariate_files/figure-commonmark/cell-6-output-1.svg)

Predictions at the test rows against the true means, next to separate
univariate fixed-depth fits of each outcome with the same trees and
depth:

``` julia
rmse(a, b) = sqrt(mean(abs2, a .- b))
p = predict(fit, Xtest)                        # 500 x 2
sep1 = fixed_depth_bart(X, df.y1; ntrees = 50, max_depth = 4, nburn = 1000, nsave = 1000,
    nchains = 2, seed = 22)
sep2 = fixed_depth_bart(X, df.y2; ntrees = 50, max_depth = 4, nburn = 1000, nsave = 1000,
    nchains = 2, seed = 23)
DataFrame(outcome = ["y1", "y2"],
    joint = round.([rmse(p[:, 1], test.f1), rmse(p[:, 2], test.f2)]; digits = 3),
    separate = round.([rmse(predict(sep1, Xtest), test.f1),
        rmse(predict(sep2, Xtest), test.f2)]; digits = 3))
```

<div><div style = "float: left;"><span>2×3 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | outcome |   joint | separate |
|----:|:--------|--------:|---------:|
|     | String  | Float64 |  Float64 |
|   1 | y1      |   0.148 |    0.159 |
|   2 | y2      |   0.207 |    0.211 |

</div>

The joint model shares one set of tree structures between the outcomes,
so a split that helps one outcome is also a split for the other. Here
$y_1$ and $y_2$ depend on partly different predictors, and the table
shows how the shared trees compare with one forest per outcome on this
sample.

``` julia
plot(scatter(test.f1, p[:, 1]; markersize = 2, label = "", xlabel = "true f1",
        ylabel = "posterior mean"),
    scatter(test.f2, p[:, 2]; markersize = 2, label = "", xlabel = "true f2",
        ylabel = "posterior mean"); layout = (1, 2), size = (800, 350))
```

![](22_multivariate_files/figure-commonmark/cell-8-output-1.svg)

## Adding a binary outcome

`outcome_types` names the kind of each column. A binary column holds 0
and 1; its offset is $\Phi^{-1}$ of the proportion of ones and its leaf
scale uses 3 in place of the range. With `sigma_mu_df` the leaf
precision has a Wishart prior and is sampled, so the posterior can learn
how the leaves of different outcomes covary.

``` julia
Y3 = Matrix(df[:, [:y1, :y2, :y3]])
mixed = fixed_depth_mvbart(X, Y3; outcome_types = [:continuous, :continuous, :binary],
    ntrees = 50, max_depth = 4, sigma_mu_df = 5.0, nburn = 1000, nsave = 1000,
    nchains = 2, seed = 24)
```

    MultivariateFixedDepthFit(1000 draws x 2 chains, 3 components [continuous, continuous, binary], 50 trees of maximum depth 4, Float64)

With mixed kinds the error covariance is diagonal and the latent error
variance of the binary outcome is fixed at one:

``` julia
round.(dropdims(mean(error_covariance(mixed); dims = (3, 4)); dims = (3, 4)); digits = 3)
```

    3×3 Matrix{Float64}:
     0.256  0.0    0.0
     0.0    0.297  0.0
     0.0    0.0    1.0

The leaf covariance, here as correlations:

``` julia
Lc = dropdims(mean(leaf_covariance(mixed); dims = (3, 4)); dims = (3, 4))
d = [Lc[i, i] for i in 1:3]
round.(Lc ./ sqrt.(d * d'); digits = 2)
```

    3×3 Matrix{Float64}:
      1.0   0.45  -0.15
      0.45  1.0    0.07
     -0.15  0.07   1.0

`predict` returns the probability of a one for the binary outcome.
Against the true probabilities $\Phi(f_3)$:

``` julia
normal_cdf(x) = 0.5 * erfc(-x / sqrt(2))
pm = predict(mixed, Xtest)
truth = normal_cdf.(test.f3)
(rmse_probability = round(rmse(pm[:, 3], truth); digits = 3),
    brier = round(mean(abs2, pm[:, 3] .- test.y3); digits = 3),
    brier_true_probability = round(mean(abs2, truth .- test.y3); digits = 3))
```

    (rmse_probability = 0.11, brier = 0.167, brier_true_probability = 0.149)

``` julia
scatter(truth, pm[:, 3]; markersize = 2, label = "", xlabel = "true probability",
    ylabel = "posterior mean probability", xlims = (0, 1), ylims = (0, 1))
plot!([0, 1], [0, 1]; label = "", linestyle = :dash)
```

![](22_multivariate_files/figure-commonmark/cell-13-output-1.svg)

`scale = :latent` gives the probit-scale function, and `draws = true`
the posterior draws, for every outcome:

``` julia
size(predict(mixed, Xtest; scale = :latent, draws = true))   # nsave x nchains x rows x outcomes
```

    (1000, 2, 500, 3)

## What is not here

bartz’s error scales, missing responses and sparse variable selection
are not ported, nor its minimum of ten rows per decision node; this
model constrains leaves only (`min_leaf_n`). Vector leaves exist only on
the fixed-depth trees. The package’s checks of this model, and its
comparison with bartz, are described in the documentation page
“Multivariate and Mixed Outcomes”.
