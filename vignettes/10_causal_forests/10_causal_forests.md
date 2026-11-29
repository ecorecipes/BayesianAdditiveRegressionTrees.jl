# Causal inference with Bayesian causal forests
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The propensity score](#the-propensity-score)
- [Fitting](#fitting)
- [Average effects](#average-effects)
- [Heterogeneous effects](#heterogeneous-effects)
- [A single forest with the treatment as a
  predictor](#a-single-forest-with-the-treatment-as-a-predictor)
- [Notes](#notes)

## Overview

A Bayesian causal forest (Hahn, Murray and Carvalho 2020) estimates how
the effect of a treatment $z$ varies with covariates $x$. It writes the
response as a prognostic function plus a treatment effect times the
treatment,

$$y_i = \mu(x_i, \hat\pi_i) + \tau(x_i)\, z_i + \varepsilon_i, \qquad
\varepsilon_i \sim \mathcal{N}(0, \sigma^2),$$

with one sum of trees for $\mu$, which also sees an estimate $\hat\pi$
of the propensity score, and a smaller, more strongly regularized one
for the conditional average treatment effect (CATE) $\tau(x)$. This
vignette estimates the propensity with probit BART, fits `bcf`, and
compares the estimated effects with the truth and with a single forest
that has the treatment as one more predictor.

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

Five independent uniform covariates. The treatment is assigned with
probability $\pi(x) = 0.1 + 0.8\, x_1$, and $x_1$ also raises the
prognosis, so the treated rows have better outcomes even without
treatment (confounding):

$$\mu(x) = 1 + 3 x_1 + \sin(\pi x_2), \qquad \tau(x) = 0.5 + 2 x_3, \qquad
y = \mu(x) + \tau(x) z + \varepsilon, \quad \varepsilon \sim \mathcal{N}(0, 0.5^2).$$

There are 600 training rows (with the true $\pi$, $\mu$ and $\tau$ for
checking) and 400 test rows with their true $\tau$.

``` julia
df = CSV.read("data.csv", DataFrame)
test = CSV.read("data_test.csv", DataFrame)
names_x = ["x$j" for j in 1:5]
X = Matrix(df[:, names_x]); z = df.z; y = df.y
Xtest = Matrix(test[:, names_x])
@printf("%d training rows, %d treated; %d test rows\n", nrow(df), sum(z), nrow(test))
```

    600 training rows, 310 treated; 400 test rows

The raw difference of means between treated and untreated rows mixes the
effect with the difference in prognosis:

``` julia
@printf("difference of means %.3f, true average effect %.3f\n",
    mean(y[z .== 1]) - mean(y[z .== 0]), mean(df.tau))
```

    difference of means 2.231, true average effect 1.488

## The propensity score

`bcf` does not fit a propensity model; it takes one. Here it is the
posterior mean of a probit BART fit of the treatment on the covariates.

``` julia
pfit = bart(X, z; outcome = ProbitOutcome(), ntrees = 50, nsave = 1000, nburn = 1000,
    seed = 2026)
pihat = class_probabilities(pfit, X).probability
@printf("estimated propensity: correlation with the truth %.3f\n", cor(pihat, df.pi))
```

    estimated propensity: correlation with the truth 0.928

## Fitting

The defaults: 200 prognostic trees and 50 treatment trees with the
stronger depth penalty $0.25 (1 + d)^{-3}$; 1000 draws after 1000
burn-in sweeps.

``` julia
fit = bcf(X, z, y; propensity = pihat, nsave = 1000, nburn = 1000, seed = 2026)
```

    BCFFit(1000 draws, 200 prognostic trees, 50 treatment trees)

## Average effects

`ate(fit)` returns the draws of the mean of $\tau$ over the training
rows (the sample average treatment effect); with `rows` it averages over
a subset, here the treated rows (the effect on the treated).

``` julia
interval(d) = (mean(d), quantile(d, 0.025), quantile(d, 0.975))
treated = findall(==(1.0), z)
@printf("ATE %.3f, 95%% interval [%.3f, %.3f]; truth %.3f\n", interval(ate(fit))...,
    mean(df.tau))
@printf("ATT %.3f, 95%% interval [%.3f, %.3f]; truth %.3f\n",
    interval(ate(fit; rows = treated))..., mean(df.tau[treated]))
```

    ATE 1.491, 95% interval [1.380, 1.599]; truth 1.488
    ATT 1.490, 95% interval [1.383, 1.596]; truth 1.478

Both intervals contain the true values, unlike the raw difference of
means.

## Heterogeneous effects

`cate(fit, X)` returns the draws of $\tau(x)$ at new rows. The effect
depends on $x_3$ only:

``` julia
draws = cate(fit, Xtest)
tau_hat = vec(mean(draws; dims = 2))
lo = [quantile(view(draws, i, :), 0.05) for i in axes(draws, 1)]
hi = [quantile(view(draws, i, :), 0.95) for i in axes(draws, 1)]
order = sortperm(test.x3)
p1 = plot(test.x3[order], tau_hat[order]; ribbon = (tau_hat[order] .- lo[order],
        hi[order] .- tau_hat[order]), fillalpha = 0.2, label = "posterior mean, 90% band",
    xlabel = "x3", ylabel = "treatment effect", title = "Conditional average treatment effect")
plot!(p1, [0, 1], [0.5, 2.5]; color = :black, linewidth = 2, label = "truth")
p1
```

![](10_causal_forests_files/figure-commonmark/cell-8-output-1.svg)

``` julia
@printf("CATE on the test rows: RMSE %.3f, correlation %.3f, 90%% band coverage %.2f\n",
    sqrt(mean(abs2, tau_hat .- test.tau)), cor(tau_hat, test.tau),
    mean(lo .<= test.tau .<= hi))
```

    CATE on the test rows: RMSE 0.147, correlation 0.979, 90% band coverage 0.94

## A single forest with the treatment as a predictor

A single BART fit on $[x, z]$ also estimates an effect, as the
difference of its predictions with $z = 1$ and $z = 0$. It has no
separate prior for the effect, so the effect is shrunk with everything
else.

``` julia
plain = bart(hcat(X, z), y; nsave = 1000, nburn = 1000, seed = 2026)
n = size(Xtest, 1)
diff = predict(plain, hcat(Xtest, ones(n))) .- predict(plain, hcat(Xtest, zeros(n)))
single_hat = vec(mean(diff; dims = 2))
@printf("CATE RMSE: causal forest %.3f, single forest %.3f\n",
    sqrt(mean(abs2, tau_hat .- test.tau)), sqrt(mean(abs2, single_hat .- test.tau)))
```

    CATE RMSE: causal forest 0.147, single forest 0.167

On these data the causal forest’s effect estimates are closer to the
truth.

## Notes

- The propensity enters the prognostic forest only;
  `propensity = nothing` states that no estimate is used.
- For a continuous treatment `Z` holds its values and $\tau(x)$ is the
  effect of one unit; the propensity is then an estimate of
  $E[z \mid x]$.
- The documentation page “Bayesian Causal Forests” gives the prior and
  the sweep. StochTree’s `bcf()` fits the same model with its own
  defaults (it also samples a treatment intercept and, for a binary
  treatment, adaptive codings); the R companion runs it on the same
  files.
