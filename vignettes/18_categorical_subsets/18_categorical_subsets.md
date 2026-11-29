# Categorical subsets, networks and varying coefficients
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [A varying-coefficient model](#a-varying-coefficient-model)
- [Levels on a graph](#levels-on-a-graph)
- [Nested predictors](#nested-predictors)
- [Notes](#notes)

## Overview

A tree that sees an unordered categorical predictor through one
indicator per level can only split one level off at a time. `bart_flex`
splits it by a subset of its levels instead (Deshpande’s flexBART
prior), so that any grouping of the levels is one rule away. The same
function fits varying-coefficient models,

$$y = \beta_0(x) + \beta_1(x)\, z + \varepsilon, \qquad
\varepsilon \sim \mathcal{N}(0, \sigma^2),$$

with a sum of trees for each coefficient function, and takes two kinds
of structure among the levels into account: a graph whose cuts the rules
must follow, and the nesting of one categorical predictor in another.
This vignette fits a varying-coefficient model with a categorical
modifier that has missing values, then a predictor whose levels are the
cells of a grid.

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

`data.csv` has a categorical predictor `g` with levels `g1` to `g8`,
missing in about one row in ten, and a numeric modifier `z`:

$$y = b_0(g) + b_1(g)\, z + 0.5\, \varepsilon, \qquad \varepsilon \sim \mathcal{N}(0, 1),$$

with $b_0 = (1, 1, 1, -1, -1, 0, 0, 2)$ and
$b_1 = (1, 1, 0, 0, -1, -1, 0.5, 0.5)$ by level, and $b_0 = 0.5$,
$b_1 = 0$ when `g` is missing. The levels fall into three groups for the
intercept and four for the slope, and the two groupings differ.

``` julia
df = CSV.read("data.csv", DataFrame; missingstring = "")
first(df, 5)
```

<div><div style = "float: left;"><span>5×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | g          |          z |        y |      b0 |      b1 |
|----:|:-----------|-----------:|---------:|--------:|--------:|
|     | DataStri…? |    Float64 |  Float64 | Float64 | Float64 |
|   1 | g8         |  -0.370701 |  1.38527 |     2.0 |     0.5 |
|   2 | g2         |  -0.219949 |  1.98501 |     1.0 |     1.0 |
|   3 | g5         |  0.0859773 | -1.20983 |    -1.0 |    -1.0 |
|   4 | g3         |  -0.225074 |  1.74063 |     1.0 |     0.0 |
|   5 | missing    | -0.0847163 | 0.605775 |     0.5 |     0.0 |

</div>

``` julia
(rows = nrow(df), missing_g = count(ismissing, df.g))
```

    (rows = 400, missing_g = 38)

## A varying-coefficient model

The intercept and the slope of `z` each get 50 trees that split on `g`.
`missing_level = true` gives the missing values a level of their own.

``` julia
fit = bart_flex(df[:, [:g]], df.y; Z = df.z, missing_level = true, ntrees = 50,
    nburn = 1000, nsave = 1000, nchains = 2, seed = 18)
```

    FlexFit(1 predictors, 2 ensemble(s), 1000 draws × 2 chain(s))

``` julia
fit.levels[1]
```

    9-element Vector{String}:
     "g1"
     "g2"
     "g3"
     "g4"
     "g5"
     "g6"
     "g7"
     "g8"
     "missing"

`varying_coefficients` returns the draws of both functions at given
rows, in the units of the response: the intercept in `[:, :, 1]`, the
slope in `[:, :, 2]`.

``` julia
levels_g = vcat(["g$k" for k in 1:8], [missing])
beta = varying_coefficients(fit, (g = levels_g,))
truth0 = vcat([1.0, 1, 1, -1, -1, 0, 0, 2], 0.5)
truth1 = vcat([1.0, 1, 0, 0, -1, -1, 0.5, 0.5], 0.0)
interval(x) = (quantile(x, 0.025), quantile(x, 0.975))
coefs = DataFrame(level = [ismissing(l) ? "missing" : l for l in levels_g],
    b0 = truth0, b0_mean = vec(mean(beta[:, :, 1]; dims = 1)),
    b0_interval = [interval(beta[:, k, 1]) for k in 1:9],
    b1 = truth1, b1_mean = vec(mean(beta[:, :, 2]; dims = 1)),
    b1_interval = [interval(beta[:, k, 2]) for k in 1:9])
transform(coefs, [:b0_mean, :b1_mean] .=> ByRow(x -> round(x; digits = 2));
    renamecols = false)
```

<div><div style = "float: left;"><span>9×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | level | b0 | b0_mean | b0_interval | b1 | b1_mean | b1_interval |
|---:|:---|---:|---:|:---|---:|---:|:---|
|  | String | Float64 | Float64 | Tuple… | Float64 | Float64 | Tuple… |
| 1 | g1 | 1.0 | 1.01 | (0.859919, 1.15852) | 1.0 | 1.02 | (0.870221, 1.18682) |
| 2 | g2 | 1.0 | 1.0 | (0.854024, 1.15568) | 1.0 | 1.03 | (0.907166, 1.1535) |
| 3 | g3 | 1.0 | 1.01 | (0.857838, 1.15397) | 0.0 | -0.09 | (-0.211832, 0.0354361) |
| 4 | g4 | -1.0 | -0.9 | (-1.04608, -0.754525) | 0.0 | -0.05 | (-0.218503, 0.108641) |
| 5 | g5 | -1.0 | -0.93 | (-1.08747, -0.787479) | -1.0 | -0.98 | (-1.13805, -0.812844) |
| 6 | g6 | 0.0 | -0.03 | (-0.193384, 0.140313) | -1.0 | -0.81 | (-0.977063, -0.653441) |
| 7 | g7 | 0.0 | 0.08 | (-0.0771388, 0.241675) | 0.5 | 0.36 | (0.196783, 0.535172) |
| 8 | g8 | 2.0 | 2.02 | (1.89295, 2.1472) | 0.5 | 0.41 | (0.272463, 0.548598) |
| 9 | missing | 0.5 | 0.33 | (0.174624, 0.490697) | 0.0 | 0.0 | (-0.17107, 0.176415) |

</div>

``` julia
p = plot(layout = (1, 2), size = (800, 320), legend = false)
for (j, (name, truth)) in enumerate((("intercept", truth0), ("slope of z", truth1)))
    m = vec(mean(beta[:, :, j]; dims = 1))
    lo = [quantile(beta[:, k, j], 0.025) for k in 1:9]
    hi = [quantile(beta[:, k, j], 0.975) for k in 1:9]
    scatter!(p[j], 1:9, m; yerror = (m .- lo, hi .- m), title = name,
        xticks = (1:9, coefs.level), xrotation = 45, color = 1)
    scatter!(p[j], 1:9, truth; marker = :x, color = :black, markersize = 6)
end
p
```

![](18_categorical_subsets_files/figure-commonmark/cell-8-output-1.svg)

The crosses are the true coefficients, the points the posterior means
with 95% intervals. The row of the missing level is estimated like any
other level, from the rows whose `g` is missing.

The posterior of the noise standard deviation (the true value is 0.5):

``` julia
s = vec(sigma(fit))
@printf("posterior mean %.3f, 95%% interval (%.3f, %.3f)\n", mean(s), quantile(s, 0.025),
    quantile(s, 0.975))
```

    posterior mean 0.499, 95% interval (0.465, 0.537)

## Levels on a graph

`network.csv` has a predictor `v` whose twelve levels are the cells of a
3 by 4 grid, `v01` to `v04` in the first row; the mean
$f = 0.8\,(r - 2) + 0.6 \sin(c)$ of the cell in row $r$ and column $c$
changes smoothly across the grid. To see what the graph adds, the fits
use only three rows per level.

``` julia
net = CSV.read("network.csv", DataFrame)
small = net[1:36, :]
combine(groupby(small, :v), nrow => :rows)[1:3, :]
```

<div><div style = "float: left;"><span>3×2 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | v         |  rows |
|----:|:----------|------:|
|     | DataStri… | Int64 |
|   1 | v01       |     3 |
|   2 | v02       |     3 |
|   3 | v03       |     3 |

</div>

The adjacency matrix joins grid neighbours; its rows and columns follow
the levels in `fit.levels` (sorted, so `v01` to `v12`).

``` julia
cell(r, c) = (r - 1) * 4 + c
A = zeros(Int, 12, 12)
for r in 1:3, c in 1:4
    r < 3 && (A[cell(r, c), cell(r + 1, c)] = A[cell(r + 1, c), cell(r, c)] = 1)
    c < 4 && (A[cell(r, c), cell(r, c + 1)] = A[cell(r, c + 1), cell(r, c)] = 1)
end
fit_graph = bart_flex(small[:, [:v]], small.y; adjacency = Dict("v" => A), ntrees = 50,
    nburn = 1000, nsave = 1000, nchains = 2, seed = 19)
fit_plain = bart_flex(small[:, [:v]], small.y; ntrees = 50, nburn = 1000, nsave = 1000,
    nchains = 2, seed = 19)
nothing
```

With the graph, every rule sends a connected set of cells each way, so a
leaf pools neighbouring cells; without it, any two groups are allowed.
The posterior means of the cell means, against the truth and against the
cell averages of the three rows:

``` julia
levels_v = [string("v", lpad(k, 2, '0')) for k in 1:12]
truth_v = [0.8 * (cld(k, 4) - 2) + 0.6 * sin(k - 4 * (cld(k, 4) - 1)) for k in 1:12]
graph_mean = vec(mean(predict(fit_graph, (v = levels_v,)); dims = 1))
plain_mean = vec(mean(predict(fit_plain, (v = levels_v,)); dims = 1))
raw_mean = [mean(small.y[small.v .== l]) for l in levels_v]
rmse(x) = sqrt(mean(abs2, x .- truth_v))
DataFrame(estimate = ["cell averages", "subset rules", "subset rules on the grid"],
    rmse = round.([rmse(raw_mean), rmse(plain_mean), rmse(graph_mean)]; digits = 3))
```

<div><div style = "float: left;"><span>3×2 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | estimate                 |    rmse |
|----:|:-------------------------|--------:|
|     | String                   | Float64 |
|   1 | cell averages            |   0.391 |
|   2 | subset rules             |   0.315 |
|   3 | subset rules on the grid |   0.297 |

</div>

``` julia
scatter(truth_v, raw_mean; label = "cell averages", xlabel = "true cell mean",
    ylabel = "estimate", legend = :topleft, size = (500, 400))
scatter!(truth_v, plain_mean; label = "subset rules")
scatter!(truth_v, graph_mean; label = "subset rules on the grid")
plot!(identity, -1.2, 1.4; color = :black, label = "")
```

![](18_categorical_subsets_files/figure-commonmark/cell-13-output-1.svg)

On these data both fits are closer to the truth than the cell averages,
and the fit on the grid slightly closer than the one without it. One
data set is an illustration, not a comparison of the two priors.

## Nested predictors

When each level of one categorical predictor lies within one level of
another (counties in states), `nest_variables = true` and
`nest_levels = true` use that nesting in the variable choice and in the
levels available at a node. `fit.nesting` reports the pairs detected in
the training rows. Option 3, flexBART’s default when it detects nesting,
never splits a pair of nested predictors that are alone in their group
at a node without a categorical split directly above it; with only two
such predictors, `nest_option = 0` is the useful choice.

## Notes

- The model’s prior differs from flexBART’s in a few points, listed on
  the package’s documentation page “Categorical Subsets and Varying
  Coefficients”: numeric predictors use cutpoint grids, a categorical
  predictor with fewer than two available levels has no rule, and the
  sparse Dirichlet prior is not available.
- A fit is reproducible from its seed, also with several chains on
  several threads.
