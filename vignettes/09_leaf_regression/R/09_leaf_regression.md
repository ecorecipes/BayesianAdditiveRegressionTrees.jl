# Leaf regression on a basis with StochTree
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [Fitting](#fitting)
- [The coefficient functions](#the-coefficient-functions)
- [The fitted mean](#the-fitted-mean)

## Overview

This is the R companion of the vignette “Leaf regression on a basis”. It
fits the vignette’s CSV files with `stochtree::bart`, passing the basis
$(1, z)$ as `leaf_basis_train`, and reads the intercept and slope
functions off the fit.

StochTree’s model is not the Julia package’s: it standardizes the
response, uses an improper prior on the noise variance and a different
grid of candidate splits, and with two basis columns it fixes the prior
covariance of the leaf coefficients instead of sampling a scale. The
numbers are therefore not expected to agree with the Julia vignette, and
no equivalence is claimed. The port of StochTree’s leaf regression in
the Julia package’s compatibility mode was checked against this engine
separately, bit for bit.

## Setup

StochTree is installed in the project’s reference environment
(`test/reference/setup.sh`); its library is added when present.

``` r
lib <- normalizePath("../../../test/reference/.env/r-lib", mustWork = FALSE)
if (dir.exists(lib)) .libPaths(c(lib, .libPaths()))
suppressPackageStartupMessages(library(stochtree))
as.character(packageVersion("stochtree"))
```

    [1] "0.4.5"

## Data

``` r
df <- read.csv("../data.csv")
test <- read.csv("../data_test.csv")
x <- as.matrix(df[, paste0("x", 1:5)])
x_test <- as.matrix(test[, paste0("x", 1:5)])
basis <- cbind(1, df$z)
```

## Fitting

One chain of 1000 retained MCMC draws of 50 trees after the engine’s
default five grow-from-root sweeps and 1000 burn-in sweeps. With two
basis columns StochTree does not sample the leaf scale and says so; the
option is switched off here to state it.

``` r
fit <- stochtree::bart(
  X_train = x, y_train = df$y, leaf_basis_train = basis,
  num_gfr = 5, num_burnin = 1000, num_mcmc = 1000,
  general_params = list(random_seed = 2026, num_threads = 1),
  mean_forest_params = list(num_trees = 50, sample_sigma2_leaf = FALSE)
)
```

## The coefficient functions

The fitted mean at a basis row $w$ is linear in $w$, so the intercept is
the prediction with $w = (1, 0)$ and the slope the difference between
the predictions with $w = (0, 1)$ and $w = (0, 0)$, draw by draw.

``` r
n_test <- nrow(x_test)
pred_at <- function(w) predict(fit, X = x_test,
  leaf_basis = matrix(w, n_test, 2, byrow = TRUE))$y_hat
a_draws <- pred_at(c(1, 0))
b_draws <- pred_at(c(0, 1)) - pred_at(c(0, 0))
a_hat <- rowMeans(a_draws)
b_hat <- rowMeans(b_draws)
round(c(rmse_a = sqrt(mean((a_hat - test$a)^2)), rmse_b = sqrt(mean((b_hat - test$b)^2))), 3)
```

    rmse_a rmse_b 
     0.170  0.169 

``` r
op <- par(mfrow = c(1, 2))
plot(test$a, a_hat, pch = 16, cex = 0.5, xlab = "true a(x)", ylab = "posterior mean",
     main = "Intercept")
abline(0, 1, lty = 2)
plot(test$b, b_hat, pch = 16, cex = 0.5, xlab = "true b(x)", ylab = "posterior mean",
     main = "Slope on z")
abline(0, 1, lty = 2)
```

![](09_leaf_regression_files/figure-commonmark/unnamed-chunk-5-1.png)

``` r
par(op)
```

Pointwise 90% intervals for the slope:

``` r
lo <- apply(b_draws, 1, quantile, 0.05)
hi <- apply(b_draws, 1, quantile, 0.95)
c(contain = sum(lo <= test$b & test$b <= hi), of = n_test, mean_width = round(mean(hi - lo), 3))
```

       contain         of mean_width 
       356.000    400.000      0.595 

## The fitted mean

The test error of the fitted mean $a(x) + b(x)\,z$:

``` r
f_test <- test$a + test$b * test$z
mean_basis <- rowMeans(predict(fit, X = x_test, leaf_basis = cbind(1, test$z))$y_hat)
round(sqrt(mean((mean_basis - f_test)^2)), 3)
```

    [1] 0.246
