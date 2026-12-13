# BART inside a Turing model
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The model](#the-model)
- [The dispersion](#the-dispersion)
- [The regression function](#the-regression-function)
- [Notes](#notes)

## Overview

The other vignettes fit BART models whose likelihood the package knows.
With particle Gibbs (Lakshminarayanan, Roy and Teh 2015) a sum of trees
needs only evaluations of a likelihood, so it can be one variable of any
probabilistic model. This vignette writes a negative binomial regression
with an unknown dispersion in [Turing](https://turinglang.org), puts a
BART prior on the log mean, and samples the trees with `PGBART` and the
dispersion with Turing’s own Metropolis-Hastings, inside Turing’s
`Gibbs`.

## Setup

``` julia
using BayesianAdditiveRegressionTrees
using CSV
using DataFrames
using Plots
using Printf
using Random
using Statistics
using Turing
```

## Data

Two uniform predictors and overdispersed counts:

$$
f(x) = 1 + \sin(2\pi x_1) + 0.5\,x_2, \qquad
y \mid x \sim \text{NegativeBinomial}(\text{mean } e^{f(x)},\ \text{size } r = 3),
$$

so that $\operatorname{Var}(y \mid x) = \mu + \mu^2 / r$. There are 300
training rows and 200 test rows.

``` julia
df = CSV.read("data.csv", DataFrame)
test = CSV.read("data_test.csv", DataFrame)
X = Matrix(df[:, [:x1, :x2]]); y = df.y
Xtest = Matrix(test[:, [:x1, :x2]])
n, ntest = size(X, 1), size(Xtest, 1)
@printf("mean count %.2f, variance %.2f\n", mean(y), var(y))
```

    mean count 4.77, variance 29.54

The variance is several times the mean: a Poisson model would be too
confident.

## The model

`bart_prior(X; ...)` is a distribution for the vector of the sum of
trees at the rows of `X`. To predict at the test rows they are added as
rows of the prior’s matrix and left out of the likelihood. The trees
model the log mean around an offset, the log of the mean count;
`leaf_sd = 0.15` with 20 trees gives the function a prior standard
deviation of $0.15\sqrt{20} \approx 0.67$ on the log scale.

``` julia
offset = log(mean(y))
prior = bart_prior(vcat(X, Xtest); leaf_sd = 0.15, ntrees = 20)

@model function negbin_bart(y, prior, offset)
    r ~ Gamma(2, 2)
    f ~ prior
    for i in eachindex(y)
        mu = exp(offset + f[i])
        y[i] ~ NegativeBinomial(r, r / (r + mu))
    end
end

model = negbin_bart(y, prior, offset);
```

`PGBART(prior)` is an AbstractMCMC sampler for the tree variable, which
Turing runs through `externalsampler`; Turing’s `Gibbs` alternates it
with a Metropolis-Hastings step for $r$. One step of `PGBART` regrows
every tree by conditional sequential Monte Carlo with 10 particles.

``` julia
sampler = Gibbs(:f => externalsampler(PGBART(prior)), :r => MH())
chain = sample(Xoshiro(2026), model, sampler, 2500; progress = false)
burn = 500
rs = vec(chain[@varname(r)])[burn+1:end]
F = reduce(hcat, vec(chain[@varname(f)])[burn+1:end])    # rows by draws
size(F)
```

    (500, 2000)

## The dispersion

``` julia
@printf("posterior mean of r %.2f, 90%% interval (%.2f, %.2f); true r = 3\n",
    mean(rs), quantile(rs, 0.05), quantile(rs, 0.95))
p1 = plot(rs; label = nothing, xlabel = "draw", ylabel = "r", title = "Trace of r")
hline!(p1, [3.0]; color = :black, linestyle = :dash, label = "truth")
p1
```

    posterior mean of r 3.24, 90% interval (2.40, 4.33); true r = 3

![](14_bart_in_turing_files/figure-commonmark/cell-6-output-2.svg)

## The regression function

The posterior of the log mean at the test rows against the truth:

``` julia
Ftest = offset .+ F[n+1:end, :]
fhat = vec(mean(Ftest; dims = 2))
lo = [quantile(Ftest[i, :], 0.05) for i in 1:ntest]
hi = [quantile(Ftest[i, :], 0.95) for i in 1:ntest]
@printf("test RMSE of the log mean %.3f; 90%% intervals cover the truth at %.0f%% of rows\n",
    sqrt(mean(abs2, fhat .- test.f)), 100 * mean(lo .<= test.f .<= hi))
order = sortperm(test.f)
p2 = scatter(test.f[order], fhat[order]; yerror = (fhat[order] .- lo[order],
        hi[order] .- fhat[order]), markersize = 2, label = "posterior mean, 90% interval",
    xlabel = "true log mean", ylabel = "estimate", title = "Test rows")
plot!(p2, [0, 2.6], [0, 2.6]; color = :black, label = "y = x")
p2
```

    test RMSE of the log mean 0.182; 90% intervals cover the truth at 96% of rows

![](14_bart_in_turing_files/figure-commonmark/cell-7-output-2.svg)

Along $x_1$ at $x_2 = 0.5$ the function is a sine; a second prior with
these grid points as its rows would give the curve directly, but the
test rows near $x_2 = 0.5$ already show its shape:

``` julia
near = abs.(Xtest[:, 2] .- 0.5) .< 0.15
grid = range(0, 1; length = 101)
p3 = plot(grid, 1 .+ sin.(2pi .* grid) .+ 0.25; color = :black, linewidth = 2,
    label = "truth at x2 = 0.5", xlabel = "x1", ylabel = "log mean")
scatter!(p3, Xtest[near, 1], fhat[near]; label = "posterior mean, |x2 - 0.5| < 0.15")
p3
```

![](14_bart_in_turing_files/figure-commonmark/cell-8-output-1.svg)

## Notes

- `bart_prior` has no density with respect to Lebesgue measure; its
  `logpdf` is zero (the density of the prior with respect to itself), so
  the log density Turing reports excludes it, and only `PGBART` may
  update `f`.
- Particle Gibbs needs only the likelihood: here every evaluation is a
  run of the Turing model with `r` fixed, about three per particle per
  node grown.
- The new values of a node are proposed from a Gaussian fitted to the
  likelihood and the proposal’s density enters the particle weights, so
  the chain targets the stated posterior. The documentation page
  “Particle Gibbs and Turing” describes the step, and the parity report
  in the repository compares it with PyMC-BART.
