# Heteroskedastic regression
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [Fitting](#fitting)
- [The learned standard deviation](#the-learned-standard-deviation)
- [Predictive intervals](#predictive-intervals)
- [Notes](#notes)

## Overview

Ordinary BART has one noise variance. When the spread of the response
changes with the predictors, its predictive intervals are too wide where
the noise is small and too narrow where it is large.
`bart_heteroskedastic` adds a second sum of trees for the log of the
noise variance,

$$y_i = f(x_i) + \varepsilon_i, \qquad
\varepsilon_i \sim \mathcal{N}\bigl(0,\; \sigma^2 \exp(g(x_i))\bigr),$$

the model of StochTree’s `variance_forest_params`. This vignette fits it
to data whose standard deviation is known, compares the learned standard
deviation with the truth, and compares predictive intervals with those
of ordinary BART.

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

Five independent uniform predictors, with

$$f(x) = 4 \sin(\pi x_1) + 2 x_2, \qquad s(x) = 0.1 + 1.4\, x_3^2, \qquad
y = f(x) + s(x)\, \varepsilon, \quad \varepsilon \sim \mathcal{N}(0, 1):$$

the standard deviation rises fifteen-fold from $x_3 = 0$ to $x_3 = 1$,
and $x_3$ does not enter the mean. There are 800 training rows and 500
test rows with a fresh response.

``` julia
df = CSV.read("data.csv", DataFrame)
test = CSV.read("data_test.csv", DataFrame)
names_x = ["x$j" for j in 1:5]
X = Matrix(df[:, names_x]); y = df.y
Xtest = Matrix(test[:, names_x])
size(X), size(Xtest)
```

    ((800, 5), (500, 5))

## Fitting

100 trees for the mean and 50 for the log variance; 1000 draws after
1000 burn-in sweeps. Ordinary BART with the same mean ensemble, for
comparison.

``` julia
fit = bart_heteroskedastic(X, y; ntrees = 100, ntrees_variance = 50, nsave = 1000,
    nburn = 1000, seed = 2026)
```

    HeteroskedasticFit(1000 draws, 100 mean trees, 50 variance trees)

``` julia
plain = bart(X, y; ntrees = 100, nsave = 1000, nburn = 1000, seed = 2026)
```

    BARTFit{Float64}: Gaussian BART, 800 observations, 5 predictors
      trees: 100, chains: 1, saved draws per chain: 1000 (burn-in 1000, thinning 1)
      retained: trees
      noise calibration: sigest = 1.404 (ols)
      posterior mean of sigma: 0.5339
      acceptance: grow 28.7% prune 32.8%
      note: R-hat and effective sample sizes were not computed: load MCMCDiagnosticTools (`using MCMCDiagnosticTools`) to compute them.

## The learned standard deviation

`conditional_variance(fit, X)` returns the draws of the variance at the
given rows; the posterior mean of its square root estimates $s(x)$.

``` julia
sd_draws = sqrt.(conditional_variance(fit, Xtest))
sd_hat = vec(mean(sd_draws; dims = 2))
p1 = scatter(test.x3, sd_hat; markersize = 2, alpha = 0.6, label = "posterior mean",
    xlabel = "x3", ylabel = "standard deviation", title = "Noise standard deviation")
xs = range(0, 1; length = 100)
plot!(p1, xs, 0.1 .+ 1.4 .* xs .^ 2; color = :black, linewidth = 2, label = "truth")
hline!(p1, [mean(sigma(plain))]; color = :red, linestyle = :dash, label = "ordinary BART")
p1
```

![](17_heteroskedastic_files/figure-commonmark/cell-6-output-1.svg)

The estimates follow the curve $0.1 + 1.4 x_3^2$, and ordinary BART’s
single standard deviation lies between its low and high ends.

``` julia
@printf("standard deviation: RMSE %.3f, correlation with the truth %.3f\n",
    sqrt(mean(abs2, sd_hat .- test.s)), cor(sd_hat, test.s))
@printf("ordinary BART's sigma: %.3f\n", mean(sigma(plain)))
```

    standard deviation: RMSE 0.078, correlation with the truth 0.984
    ordinary BART's sigma: 0.534

The mean function is estimated too; the heteroskedastic fit down-weights
the noisy rows, and its error against the true $f$ is smaller here:

``` julia
@printf("test RMSE of the mean: heteroskedastic %.3f, ordinary BART %.3f\n",
    sqrt(mean(abs2, predict(fit, Xtest) .- test.f)),
    sqrt(mean(abs2, vec(mean(predict(plain, Xtest); dims = 2)) .- test.f)))
```

    test RMSE of the mean: heteroskedastic 0.162, ordinary BART 0.342

## Predictive intervals

90% predictive intervals for the fresh test responses, from
`posterior_predictive` for the heteroskedastic fit and from
`predictive_interval` for ordinary BART, split by whether the noise is
small ($x_3 < 0.5$) or large.

``` julia
draws = posterior_predictive(fit, Xtest; rng = Xoshiro(1))
lo = [quantile(view(draws, i, :), 0.05) for i in axes(draws, 1)]
hi = [quantile(view(draws, i, :), 0.95) for i in axes(draws, 1)]
plain_pi = predictive_interval(plain, Xtest; level = 0.9)
low = test.x3 .< 0.5
for (label, l, h) in (("heteroskedastic", lo, hi), ("ordinary BART", plain_pi.lower, plain_pi.upper))
    inside = l .<= test.y .<= h
    @printf("%-16s coverage %.2f / %.2f, mean width %.2f / %.2f (x3 < 0.5 / x3 >= 0.5)\n",
        label, mean(inside[low]), mean(inside[.!low]), mean((h .- l)[low]),
        mean((h .- l)[.!low]))
end
```

    heteroskedastic  coverage 0.88 / 0.89, mean width 0.80 / 3.06 (x3 < 0.5 / x3 >= 0.5)
    ordinary BART    coverage 1.00 / 0.74, mean width 1.94 / 2.15 (x3 < 0.5 / x3 >= 0.5)

Ordinary BART’s intervals have one width everywhere: they cover nearly
every response where the noise is small and too few where it is large.
The heteroskedastic intervals are narrow where the noise is small and
wide where it is large, with coverage close to the nominal 90% in both
halves.

## Notes

- The scale $\sigma^2$ and the level of $g$ trade off against each
  other; only their product, the conditional variance, is identified,
  and that is what `conditional_variance` reports.
- StochTree fixes $\sigma^2$ when it fits a variance forest; this
  package samples it under the prior of `bart`. The documentation page
  “Heteroskedastic Regression” gives the model, the prior and the sweep.
