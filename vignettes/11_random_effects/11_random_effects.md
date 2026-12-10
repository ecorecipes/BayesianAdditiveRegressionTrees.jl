# Random effects
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [Fitting](#fitting)
- [The school effects](#the-school-effects)
- [Against ordinary BART](#against-ordinary-bart)
- [Notes](#notes)

## Overview

When observations come in groups, such as pupils in schools, the groups
often differ in ways the predictors do not record. A random effect per
group absorbs that difference: here each school has its own intercept
and its own slope on a covariate $z$,

$$y_i = f(x_i) + u_{0,s(i)} + u_{1,s(i)}\, z_i + \varepsilon_i,$$

with $f$ fitted by BART and the school effects $(u_0, u_1)$ drawn from a
common distribution whose variances are learned from the data. This is
the model of StochTree’s `rfx_group_ids_train` and `rfx_basis_train`.

This vignette fits it to simulated data whose school effects are known,
compares the estimated effects with the truth, and compares the fit with
ordinary BART that is given $z$ but not the school.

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

Twenty schools; five independent uniform predictors and an independent
standard normal $z$; school intercepts $u_0 \sim \mathcal{N}(0, 0.8^2)$
and slopes $u_1 \sim \mathcal{N}(0, 0.5^2)$; and

$$f(x) = 2 \sin(\pi x_1) + 8 (x_2 - 0.5)^2 - x_3, \qquad
y = f(x) + u_{0,s} + u_{1,s}\, z + \varepsilon, \quad
\varepsilon \sim \mathcal{N}(0, 0.5^2).$$

There are 600 training rows (30 per school) and 400 test rows (20 per
school, the same schools), each with the true $f$ and school effects.

``` julia
df = CSV.read("data.csv", DataFrame)
test = CSV.read("data_test.csv", DataFrame)
names_x = ["x$j" for j in 1:5]
X = Matrix(df[:, names_x]); z = df.z; y = df.y
Xtest = Matrix(test[:, names_x])
size(X), size(Xtest), length(unique(df.school))
```

    ((600, 5), (400, 5), 20)

## Fitting

The random-effects basis has a column of ones (the intercepts) and the
column $z$ (the slopes). `bart_random_effects` runs one chain; here 1000
draws after 1000 burn-in sweeps, with 50 trees.

``` julia
basis = hcat(ones(length(z)), z)
fit = bart_random_effects(X, y, df.school; basis, ntrees = 50, nsave = 1000,
    nburn = 1000, seed = 2026)
```

    RandomEffectsFit(1000 draws, 50 trees, 20 groups, 2 basis columns)

`random_effects(fit)` returns the draws of the school effects, indexed
by component (intercept, slope), school and draw, with the schools in
the sorted order of their labels, `fit.labels`.

``` julia
b = random_effects(fit)
b_hat = dropdims(mean(b; dims = 3); dims = 3)
truth = combine(groupby(df, :school), :u0 => first => :u0, :u1 => first => :u1)
fit.labels == truth.school
```

    true

## The school effects

The forest and the random intercepts share the overall level: adding a
constant to every intercept and subtracting it from $f$ leaves the model
unchanged. The sampler moves the two together along this direction at
every sweep (`fit.level_translation` records how the direction was
found), so the intercepts’ common level mixes, but where it sits is set
by the priors. Intercepts are therefore compared after removing their
mean across schools; slopes are compared directly.

``` julia
q(draws, p) = [quantile(view(draws, g, :), p) for g in axes(draws, 1)]
u0_draws = b[1, :, :] .- mean(b[1, :, :]; dims = 1)
u1_draws = b[2, :, :]
u0_true = truth.u0 .- mean(truth.u0)
p1 = scatter(u0_true, vec(mean(u0_draws; dims = 2));
    yerror = (vec(mean(u0_draws; dims = 2)) .- q(u0_draws, 0.05),
        q(u0_draws, 0.95) .- vec(mean(u0_draws; dims = 2))),
    label = "", xlabel = "true intercept (centred)", ylabel = "posterior mean, 90% interval",
    title = "School intercepts")
plot!(p1, [-2, 2], [-2, 2]; color = :black, linestyle = :dash, label = "")
p2 = scatter(truth.u1, vec(mean(u1_draws; dims = 2));
    yerror = (vec(mean(u1_draws; dims = 2)) .- q(u1_draws, 0.05),
        q(u1_draws, 0.95) .- vec(mean(u1_draws; dims = 2))),
    label = "", xlabel = "true slope", ylabel = "posterior mean, 90% interval",
    title = "School slopes on z")
plot!(p2, [-1.2, 1.2], [-1.2, 1.2]; color = :black, linestyle = :dash, label = "")
plot(p1, p2; layout = (1, 2), size = (900, 380))
```

![](11_random_effects_files/figure-commonmark/cell-6-output-1.svg)

Both sets of estimates lie close to the diagonal. How close, and how
many of the 90% intervals contain the true value:

``` julia
@printf("intercepts: correlation %.3f, RMSE %.3f, intervals covering %d of 20\n",
    cor(vec(mean(u0_draws; dims = 2)), u0_true),
    sqrt(mean(abs2, vec(mean(u0_draws; dims = 2)) .- u0_true)),
    count(q(u0_draws, 0.05) .<= u0_true .<= q(u0_draws, 0.95)))
@printf("slopes:     correlation %.3f, RMSE %.3f, intervals covering %d of 20\n",
    cor(vec(mean(u1_draws; dims = 2)), truth.u1),
    sqrt(mean(abs2, vec(mean(u1_draws; dims = 2)) .- truth.u1)),
    count(q(u1_draws, 0.05) .<= truth.u1 .<= q(u1_draws, 0.95)))
```

    intercepts: correlation 0.992, RMSE 0.094, intervals covering 18 of 20
    slopes:     correlation 0.995, RMSE 0.059, intervals covering 19 of 20

The fit also returns the draws of the variance of each component of the
school effects; the data were simulated with variances 0.64 and 0.25,
and twenty schools carry limited information about them.

``` julia
@printf("posterior mean variance: intercepts %.2f, slopes %.2f\n",
    mean(fit.group_variance[1, :]), mean(fit.group_variance[2, :]))
```

    posterior mean variance: intercepts 0.64, slopes 0.35

## Against ordinary BART

Ordinary BART given $x$ and $z$ but not the school has no way to
represent the school-specific intercepts and slopes. The test-set error
of the mean, against the true $f(x) + u_0 + u_1 z$, and the posterior
mean of the noise standard deviation (the truth is 0.5):

``` julia
truth_mean = test.f .+ test.u0 .+ test.u1 .* test.z
pred_rfx = predict(fit, Xtest, test.school; basis = hcat(ones(nrow(test)), test.z))
plain = bart(hcat(X, z), y; ntrees = 50, nsave = 1000, nburn = 1000, seed = 2026)
pred_plain = vec(mean(predict(plain, hcat(Xtest, test.z)); dims = 2))
@printf("with random effects: test RMSE %.3f, sigma %.3f\n",
    sqrt(mean(abs2, pred_rfx .- truth_mean)), mean(sigma(fit)))
@printf("ordinary BART:       test RMSE %.3f, sigma %.3f\n",
    sqrt(mean(abs2, pred_plain .- truth_mean)), mean(vec(sigma(plain))))
```

    with random effects: test RMSE 0.246, sigma 0.470
    ordinary BART:       test RMSE 0.982, sigma 0.966

Without the school, the differences between schools end up in the noise:
ordinary BART’s noise standard deviation is about twice the true one,
and its predictions of the mean are much further from the truth.

## Notes

- A prediction for a school that was not in the training data is an
  error: its effect would be a draw from the fitted distribution of
  school effects, which `predict` does not make on the caller’s behalf.
- The prior on the effects is StochTree’s parameter-expanded one: each
  effect is the product of a group-level normal and a shared working
  parameter, with an inverse-gamma prior on the group-level variances.
  The documentation page “Random Effects” gives the model and the
  conditionals, and where StochTree’s own update differs from them.
