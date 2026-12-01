# Variable selection with the sparse prior
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [Fitting](#fitting)
- [Accuracy](#accuracy)
- [Posterior inclusion
  probabilities](#posterior-inclusion-probabilities)
- [Split proportions](#split-proportions)
- [The split probabilities and the
  concentration](#the-split-probabilities-and-the-concentration)
- [Cost](#cost)
- [Notes](#notes)

## Overview

In BART the variable of each split rule is drawn uniformly from the
predictors. With many predictors of which few matter, the trees then
spend most of their splits on noise, and the split counts of the
irrelevant predictors are not small. Linero (2018) replaced the uniform
choice with split probabilities $s = (s_1, \dots, s_p)$ that are
themselves unknown,

$$s \sim \operatorname{Dirichlet}(\alpha / p, \dots, \alpha / p), \qquad
\frac{\alpha}{\alpha + \rho} \sim \operatorname{Beta}(a, b),$$

with $\rho = p$, $a = 0.5$ and $b = 1$ by default. A small concentration
$\alpha$ puts most of the mass of $s$ on a few predictors, and the
sampler learns $s$ and $\alpha$ from the trees. In the package this is
`split_prior = DirichletSplitPrior()`. This vignette fits a problem with
100 predictors, five of which matter, under the uniform and the sparse
prior and compares their fits and their posterior inclusion
probabilities.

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

One hundred independent uniform predictors, of which the first five
enter the mean through Friedman’s function, with unit Gaussian noise:

$$f(x) = 10 \sin(\pi x_1 x_2) + 20 (x_3 - 0.5)^2 + 10 x_4 + 5 x_5, \qquad
y = f(x) + \varepsilon, \quad \varepsilon \sim \mathcal{N}(0, 1).$$

There are 500 training rows and 500 test rows (with the true $f$).

``` julia
df = CSV.read("data.csv", DataFrame)
test = CSV.read("data_test.csv", DataFrame)
names_x = ["x$j" for j in 1:100]
X = Matrix(df[:, names_x]); y = df.y
Xtest = Matrix(test[:, names_x])
size(X), size(Xtest)
```

    ((500, 100), (500, 100))

## Fitting

The same model and run under the two split priors: 200 trees, two chains
of 1000 draws after 1000 burn-in sweeps each, and the same seed.

``` julia
uniform = bart(X, y; nburn = 1000, nsave = 1000, nchains = 2, seed = 5,
    feature_names = names_x)
```

    BARTFit{Float64}: Gaussian BART, 500 observations, 100 predictors
      trees: 200, chains: 2, saved draws per chain: 1000 (burn-in 1000, thinning 1)
      retained: trees
      noise calibration: sigest = 2.476 (ols)
      posterior mean of sigma: 0.7344
      acceptance: grow 29.0% prune 33.8%
      note: R-hat and effective sample sizes were not computed: load MCMCDiagnosticTools (`using MCMCDiagnosticTools`) to compute them.

``` julia
sparse = bart(X, y; nburn = 1000, nsave = 1000, nchains = 2, seed = 5,
    feature_names = names_x, split_prior = DirichletSplitPrior())
```

    BARTFit{Float64}: Gaussian BART, 500 observations, 100 predictors
      trees: 200, chains: 2, saved draws per chain: 1000 (burn-in 1000, thinning 1)
      retained: trees
      noise calibration: sigest = 2.476 (ols)
      posterior mean of sigma: 0.7605
      acceptance: grow 26.9% prune 30.0%
      note: R-hat and effective sample sizes were not computed: load MCMCDiagnosticTools (`using MCMCDiagnosticTools`) to compute them.

## Accuracy

The error of each posterior mean against the true $f$ on the test rows:

``` julia
rmse(fit) = sqrt(mean(abs2, vec(mean(predict(fit, Xtest); dims = 2)) .- test.f))
@printf("test RMSE against f: uniform %.3f, sparse %.3f\n", rmse(uniform), rmse(sparse))
@printf("posterior mean of sigma: uniform %.3f, sparse %.3f (truth 1)\n",
    mean(sigma(uniform)), mean(sigma(sparse)))
```

    test RMSE against f: uniform 1.435, sparse 0.712
    posterior mean of sigma: uniform 0.734, sparse 0.760 (truth 1)

The sparse fit’s error is about half the uniform fit’s. Both estimate a
noise standard deviation below the true 1; with 200 trees and 500 rows
the ensemble absorbs some of the noise.

## Posterior inclusion probabilities

`posterior_inclusion_probabilities` gives, for each predictor, the
fraction of draws in which at least one split rule of the ensemble uses
it:

``` julia
pip_uniform = posterior_inclusion_probabilities(uniform)
pip_sparse = posterior_inclusion_probabilities(sparse)
p1 = scatter(1:100, pip_uniform; label = "uniform", markersize = 3,
    xlabel = "predictor", ylabel = "inclusion probability", legend = :right)
scatter!(p1, 1:100, pip_sparse; label = "sparse", markersize = 3)
vline!(p1, [5.5]; color = :black, linestyle = :dash, label = nothing)
p1
```

![](05_sparse_prior_files/figure-commonmark/cell-7-output-1.svg)

The dashed line separates the five predictors that enter $f$ from the 95
that do not.

``` julia
summary_row(pip) = (relevant_min = minimum(pip[1:5]),
    irrelevant_median = median(pip[6:end]), irrelevant_max = maximum(pip[6:end]),
    irrelevant_above_half = count(>(0.5), pip[6:end]))
DataFrame([(prior = "uniform", summary_row(pip_uniform)...),
    (prior = "sparse", summary_row(pip_sparse)...)])
```

<div><div style = "float: left;"><span>2×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | prior | relevant_min | irrelevant_median | irrelevant_max | irrelevant_above_half |
|---:|:---|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Int64 |
| 1 | uniform | 1.0 | 0.895 | 0.991 | 95 |
| 2 | sparse | 1.0 | 0.0105 | 0.517 | 1 |

</div>

Under the uniform prior almost every predictor is used in most draws:
200 trees have room for many splits, and a split on noise costs little.
The inclusion probability does not separate the relevant predictors from
the others. Under the sparse prior the five relevant predictors are used
in every draw, and the typical irrelevant one in a small fraction of the
draws, though a few come close to one half. The rule that selects the
predictors with an inclusion probability above one half (the median
probability model) picks the five relevant ones and the irrelevant
predictors counted in the last column, here one that is just above the
threshold:

``` julia
names_x[pip_sparse .> 0.5]
```

    6-element Vector{String}:
     "x1"
     "x2"
     "x3"
     "x4"
     "x5"
     "x90"

An inclusion probability is a posterior probability under the model, not
a test with a guaranteed error rate. A predictor near one half is one
the data neither clearly need nor clearly exclude.

## Split proportions

`variable_inclusion` gives the split counts and, per draw, the
proportion of all split rules that use each predictor (Chipman, George
and McCulloch 2010). The ten largest mean proportions under each prior:

``` julia
function top10(fit)
    v = variable_inclusion(fit)
    order = sortperm(v.mean_proportion; rev = true)[1:10]
    return DataFrame(predictor = v.names[order],
        mean_proportion = round.(v.mean_proportion[order]; digits = 3),
        inclusion = round.(v.inclusion_probability[order]; digits = 3))
end
hcat(rename(top10(uniform), [:uniform, :proportion_u, :inclusion_u]),
    rename(top10(sparse), [:sparse, :proportion_s, :inclusion_s]))
```

<div><div style = "float: left;"><span>10×6 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | uniform | proportion_u | inclusion_u | sparse | proportion_s | inclusion_s |
|----:|:--------|-------------:|------------:|:-------|-------------:|------------:|
|     | String  |      Float64 |     Float64 | String |      Float64 |     Float64 |
|   1 | x4      |        0.042 |         1.0 | x1     |        0.346 |         1.0 |
|   2 | x1      |        0.038 |         1.0 | x2     |        0.334 |         1.0 |
|   3 | x2      |        0.038 |         1.0 | x3     |        0.118 |         1.0 |
|   4 | x3      |        0.036 |         1.0 | x4     |        0.112 |         1.0 |
|   5 | x5      |        0.026 |         1.0 | x5     |         0.06 |         1.0 |
|   6 | x12     |        0.015 |       0.982 | x70    |        0.006 |       0.298 |
|   7 | x72     |        0.013 |       0.986 | x69    |        0.005 |       0.435 |
|   8 | x85     |        0.012 |        0.94 | x90    |        0.004 |       0.517 |
|   9 | x39     |        0.012 |        0.99 | x45    |        0.003 |       0.496 |
|  10 | x36     |        0.012 |        0.92 | x59    |        0.002 |       0.264 |

</div>

Under the uniform prior the five relevant predictors have the largest
proportions, but each takes only a few per cent of the splits, and the
proportions of the noise predictors are not far behind. Under the sparse
prior the relevant predictors take almost all the splits.

## The split probabilities and the concentration

A fit with the sparse prior keeps the draws of $s$
(`split_probabilities`, draws × chains × predictors) and of $\alpha$
(`fit.concentration`):

``` julia
s = split_probabilities(sparse)
s_mean = vec(mean(s; dims = (1, 2)))
bar(1:100, s_mean; label = nothing, xlabel = "predictor",
    ylabel = "posterior mean of s", title = "Split probabilities")
```

![](05_sparse_prior_files/figure-commonmark/cell-11-output-1.svg)

``` julia
round.(s_mean[1:5]; digits = 3), round(sum(s_mean[6:end]); digits = 3)
```

    ([0.344, 0.332, 0.117, 0.111, 0.06], 0.037)

The posterior mean of $s$ puts almost all its mass on the first five
predictors (the second number is the total over the other 95), and the
most on $x_1$ and $x_2$, which interact in $\sin(\pi x_1 x_2)$ and need
many splits to represent.

``` julia
alpha = vec(sparse.concentration)
histogram(alpha; bins = 40, normalize = :pdf, label = nothing,
    xlabel = "concentration alpha", title = "Posterior of the concentration")
```

![](05_sparse_prior_files/figure-commonmark/cell-13-output-1.svg)

``` julia
@printf("posterior mean of alpha %.2f, 95%% interval (%.2f, %.2f)\n",
    mean(alpha), quantile(alpha, 0.025), quantile(alpha, 0.975))
```

    posterior mean of alpha 1.91, 95% interval (0.68, 3.82)

The concentration is small compared with $p = 100$: the data favour a
sparse $s$. `DirichletSplitPrior(; concentration = α0)` fixes it instead
of learning it, and `groups` makes the dummy columns of a categorical
predictor, or any other set of columns, share one probability (see the
docstring of `DirichletSplitPrior`).

## Cost

The sparse prior adds work to every sweep: the update of $s$ and
$\alpha$, and the weighted choice of the split variable. One more run of
each, one chain of 400 sweeps, with the code already compiled, on the
machine that rendered this page (an Apple M3 Pro, one thread):

``` julia
t_uniform = @elapsed bart(X, y; nburn = 200, nsave = 200, seed = 5)
t_sparse = @elapsed bart(X, y; nburn = 200, nsave = 200, seed = 5,
    split_prior = DirichletSplitPrior())
@printf("400 sweeps, one chain: uniform %.2f s, sparse %.2f s\n", t_uniform, t_sparse)
@printf("load average at the time: %.1f (12 cores)\n", Sys.loadavg()[1])
```

    400 sweeps, one chain: uniform 0.31 s, sparse 0.41 s
    load average at the time: 11.7 (12 cores)

Here the sparse chain takes a little longer than the uniform one. These
are single timings on one machine with 100 predictors, not a benchmark;
the recorded comparison over 10, 100 and 500 predictors is the
split-prior benchmark report of 2026-11-30 in the project’s wiki
(`lab/wiki/benchmarks/split-prior-2026-11-30.md`).

## Notes

- `DirichletSplitPrior` is supported with the package’s default tree
  prior only; with `constraint_policy = :globally_conditioned_prior`
  (and so with the fixed-depth model) it raises an error, because the
  update of $s$ would need a normalizing constant the package cannot
  compute.
- The R companion fits the same data with `wbart(..., sparse = TRUE)` of
  the BART package. Its model differs (its cutpoint grid and its tree
  prior), so its numbers are not expected to match these.
