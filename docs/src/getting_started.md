# Getting Started

This page fits a first regression, predicts at new points and reads the two
kinds of interval. The model behind it is described on
[The BART Model](model.md).

## A first fit

Data are a matrix with observations in rows and predictors in columns, and a
vector with one continuous response per row. The example uses a curve with
noise of standard deviation 0.2.

```@example start
using BayesianAdditiveRegressionTrees
using Random

rng = Xoshiro(2026)
n = 200
X = rand(rng, n, 2)                       # the second predictor is irrelevant
f(x) = sin(2pi * x)
y = f.(X[:, 1]) .+ 0.2 .* randn(rng, n)

fit = bart(X, y; ntrees = 50, nburn = 500, nsave = 500, nchains = 2, seed = 1)
```

[`bart`](@ref) runs `nburn` sweeps that are discarded and then
`nthin * nsave` sweeps per chain, keeping every `nthin`-th. The `seed`
determines every chain, whatever the number of threads; without one the run
is unseeded and the seed that was drawn is recorded in `fit.transition.seed`.

The summary line "noise calibration" reports the noise scale used to set the
prior of the noise variance. None was supplied, so it was estimated by least
squares ([`noise_scale_estimate`](@ref)); pass `sigest` to supply it.

## Prediction

[`predict`](@ref predict(::BARTFit, ::Any)) returns the posterior mean of the
regression function at new rows, in the units of `y`. With `draws = true` it
returns every retained draw, with the draw index first and the chain index
second.

```@example start
Xnew = hcat(collect(0.05:0.1:0.95), fill(0.5, 10))
mean_function = predict(fit, Xnew)
draws = predict(fit, Xnew; draws = true)
size(mean_function), size(draws)
```

```@example start
round.(hcat(f.(Xnew[:, 1]), mean_function); digits = 2)
```

New rows are placed on the cutpoints fixed at training and routed by the
training rule, `x <= c` to the left. A value outside the training range is
routed like any other: the prediction there is that of the outermost leaves.

## Known offsets

A known per-row offset, such as an exposure or a prior prediction, enters
the model as `y_i = offset_i + c + s f(x_i) + ε_i` through `bart(X, y;
offset)`; the trees fit `y - offset`. The fitted values include the
offsets, and a prediction at new rows must be given theirs (zeros give the
tree ensemble alone).

```@example start
offset = 2 .* X[:, 2]
with_offset = bart(X, y .+ offset; offset = offset, ntrees = 50, nburn = 200,
    nsave = 200, seed = 2)
round.(predict(with_offset, Xnew; offset = 2 .* Xnew[:, 2])[1:3] .-
       predict(with_offset, Xnew; offset = zeros(10))[1:3]; digits = 2)
```

## Two kinds of interval

A credible interval describes uncertainty about the regression function. A
predictive interval describes where a new observation would fall, and
includes the noise.

```@example start
credible = credible_interval(fit, Xnew; level = 0.9)
predictive = predictive_interval(fit, Xnew; level = 0.9, rng = Xoshiro(1))
round.(hcat(credible.lower, credible.upper, predictive.lower, predictive.upper); digits = 2)
```

[`posterior_predictive`](@ref) returns the outcome draws themselves.

## The noise standard deviation

[`sigma`](@ref) returns its draws, in the units of `y`, one column per chain.

```@example start
s = sigma(fit)
size(s), round(sum(s) / length(s); digits = 3)
```

## What the sampler did

```@example start
acceptance_rates(fit).overall
```

```@example start
counts = varcount(fit)                    # draws × chains × predictors
vec(sum(counts; dims = (1, 2))) ./ (size(counts, 1) * size(counts, 2))
```

The second line is the mean number of split rules per draw that use each
predictor. It says how often a predictor is split on, which is not a measure
of its effect.

## Memory: what a fit keeps

By default a fit keeps every tree of every saved draw in a compact form,
which is what prediction at new points needs. `retain` changes that:

| `retain` | Kept per saved draw | New-data prediction |
| :---- | :---- | :---- |
| `:trees` (default) | The trees: predictor index, cutpoint index and leaf values | Yes |
| `:fitted` | The regression function at the training rows | No |
| `:probes` | The regression function at the rows of `probes` | No |
| `:summary` | Nothing | No |

Several can be combined in a tuple, except `:summary`. Every fit keeps the
draws of the noise standard deviation, the posterior mean and standard
deviation at the training rows ([`fitted`](@ref fitted(::BARTFit))) and the
tree statistics. A fit without trees refuses prediction at new points with an
error that says what it retained.

```@example start
small = bart(X, y; ntrees = 50, nburn = 100, nsave = 100, seed = 1, retain = :summary)
length(fitted(small)), small.retain
```

## A sampler you can advance yourself

[`BARTSampler`](@ref) is one chain as a mutable object. It keeps no draws;
[`sample!`](@ref) advances it and its fields hold the current state.

```@example start
sampler = BARTSampler(X, y; ntrees = 50, seed = 1)
sample!(sampler, 200)
sampler.nsweeps, round(sqrt(sampler.sigma2) * sampler.data.transform.scale; digits = 3)
```
