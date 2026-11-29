# Leaf regression on a basis
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [Fitting](#fitting)
- [The coefficient functions](#the-coefficient-functions)
- [Against ordinary BART](#against-ordinary-bart)
- [Notes](#notes)

## Overview

Ordinary BART puts one number in each leaf. With leaf regression each
leaf holds coefficients on a basis supplied with the data, so the forest
fits a regression on that basis whose coefficients vary with the
predictors. With the basis $(1, z)$ the model is

$$y_i = a(x_i) + b(x_i)\, z_i + \varepsilon_i,$$

where the trees split on $x$ only and $a$ and $b$ are sums of the leaf
coefficients of all trees. This is the varying-coefficient model behind
StochTree’s `leaf_basis_train`, and the building block of Bayesian
causal forests, where $z$ is a treatment and $b(x)$ its effect.

This vignette fits it to data whose intercept and slope are known, reads
the two coefficient functions off the fit, and compares the fit of the
mean with that of ordinary BART given $z$ as one more predictor.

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

Five independent uniform predictors and an independent standard normal
$z$, with

$$a(x) = 2 \sin(\pi x_1), \qquad b(x) = 1 + 2\,[x_2 > 0.5] - x_3, \qquad
y = a(x) + b(x)\, z + \varepsilon, \quad \varepsilon \sim \mathcal{N}(0, 0.5^2);$$

600 training rows, and 400 test rows with the true $a$ and $b$.

``` julia
df = CSV.read("data.csv", DataFrame)
test = CSV.read("data_test.csv", DataFrame)
names_x = ["x$j" for j in 1:5]
X = Matrix(df[:, names_x]); z = df.z; y = df.y
Xtest = Matrix(test[:, names_x]); ztest = test.z
size(X), size(Xtest)
```

    ((600, 5), (400, 5))

## Fitting

The basis has a column of ones and the column $z$. `basis_bart` runs one
chain and keeps its draws; here 1000 draws after 1000 burn-in sweeps of
50 trees.

``` julia
fit = basis_bart(X, y, hcat(ones(length(z)), z); ntrees = 50, nsave = 1000,
    nburn = 1000, seed = 2026)
```

    BasisBARTFit(1000 draws, 50 trees, 2 basis columns)

`basis_coefficients(fit, X)` returns the draws of the coefficient
function, an array indexed by coefficient, row and draw, in the units of
the response. The response’s offset is a constant outside the basis, so
the intercept function is the offset plus the first coefficient.

``` julia
beta = basis_coefficients(fit, Xtest)
offset = fit.data.transform.offset
a_draws = offset .+ beta[1, :, :]
b_draws = beta[2, :, :]
a_hat = vec(mean(a_draws; dims = 2))
b_hat = vec(mean(b_draws; dims = 2))
q(draws, p) = [quantile(view(draws, i, :), p) for i in axes(draws, 1)]
@printf("test RMSE of the intercept a(x): %.3f\n", sqrt(mean(abs2, a_hat .- test.a)))
@printf("test RMSE of the slope b(x):     %.3f\n", sqrt(mean(abs2, b_hat .- test.b)))
```

    test RMSE of the intercept a(x): 0.172
    test RMSE of the slope b(x):     0.160

## The coefficient functions

``` julia
p1 = scatter(test.a, a_hat; markersize = 2, alpha = 0.6, label = "",
    xlabel = "true a(x)", ylabel = "posterior mean", title = "Intercept")
plot!(p1, [-0.5, 2.5], [-0.5, 2.5]; color = :black, linestyle = :dash, label = "")
p2 = scatter(test.b, b_hat; markersize = 2, alpha = 0.6, label = "",
    xlabel = "true b(x)", ylabel = "posterior mean", title = "Slope on z")
plot!(p2, [-0.5, 3.5], [-0.5, 3.5]; color = :black, linestyle = :dash, label = "")
plot(p1, p2; layout = (1, 2), size = (900, 380))
```

![](09_leaf_regression_files/figure-commonmark/cell-6-output-1.svg)

The estimated slope falls into the two groups that $[x_2 > 0.5]$
creates, and within each group it follows the decline in $x_3$,
scattered about the diagonal. The intercept follows $2 \sin(\pi x_1)$;
near its maximum of 2 most estimates lie below the true value.

Pointwise 90% credible intervals for the slope at the test rows, and how
many contain the true value:

``` julia
lo, hi = q(b_draws, 0.05), q(b_draws, 0.95)
@printf("intervals containing b(x): %d of %d; mean width %.3f\n",
    count(lo .<= test.b .<= hi), length(lo), mean(hi .- lo))
```

    intervals containing b(x): 377 of 400; mean width 0.597

That count is a property of this one dataset and fit, not a calibration
claim.

## Against ordinary BART

Ordinary BART can fit the same mean by treating $z$ as one more
predictor, but it must then learn the product $b(x)\,z$ by splitting on
$z$. The test error of the fitted mean $a(x) + b(x)\,z$:

``` julia
f_test = test.a .+ test.b .* ztest
mean_basis = predict(fit, Xtest, hcat(ones(length(ztest)), ztest))
plain = bart(hcat(X, z), y; ntrees = 200, nsave = 1000, nburn = 1000, seed = 2026)
mean_plain = predict(plain, hcat(Xtest, ztest))
@printf("leaf regression on (1, z):        %.3f\n", sqrt(mean(abs2, mean_basis .- f_test)))
@printf("ordinary BART with z a predictor: %.3f\n", sqrt(mean(abs2, mean_plain .- f_test)))
```

    leaf regression on (1, z):        0.236
    ordinary BART with z a predictor: 0.387

When the mean is known to be linear in a variable, putting that variable
in the basis encodes the knowledge, and the fit of the mean is better
here. Ordinary BART makes no such assumption, which is what is wanted
when the dependence on $z$ is unknown.

## Notes

- The default prior on a leaf’s coefficients is the package’s leaf
  variance times the identity, which suits basis columns of order one;
  rescale the basis or pass `leaf_covariance` otherwise.
- `BasisBARTSampler` is the chain object, advanced with `sample!`, for
  schemes that need the state between sweeps.
- The package’s compatibility mode reproduces StochTree 0.4.5’s leaf
  regression, with one and with two basis columns, bit for bit; see the
  documentation page “Compatibility Mode”.
