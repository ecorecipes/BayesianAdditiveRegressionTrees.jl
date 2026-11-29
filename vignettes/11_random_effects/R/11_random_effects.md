# Random effects with StochTree
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [Fitting](#fitting)
- [The school effects](#the-school-effects)
- [Test-set error](#test-set-error)

## Overview

This is the R companion of the vignette “Random effects”. It fits the
vignette’s CSV files with `stochtree::bart`, passing the school as
`rfx_group_ids_train` and the basis $(1, z)$ as `rfx_basis_train`, and
reads the school intercepts and slopes off the fit.

StochTree’s model is not the Julia package’s: it standardizes the
response, uses an improper prior on the noise variance, a different grid
of candidate splits and, for the variance of the random effects, an
update that differs from the one in the Julia package (see the
documentation page “Random Effects”). The numbers are therefore not
expected to agree with the Julia vignette, and no equivalence is
claimed. The port of StochTree’s random effects in the Julia package’s
compatibility mode was checked against this engine separately, bit for
bit.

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
group <- as.integer(factor(df$school))
group_test <- as.integer(factor(test$school, levels = levels(factor(df$school))))
basis <- cbind(1, df$z)
basis_test <- cbind(1, test$z)
```

## Fitting

One chain of 1000 retained MCMC draws of 50 trees after the engine’s
default five grow-from-root sweeps and 1000 burn-in sweeps.

``` r
fit <- stochtree::bart(
  X_train = x, y_train = df$y,
  rfx_group_ids_train = group, rfx_basis_train = basis,
  num_gfr = 5, num_burnin = 1000, num_mcmc = 1000,
  general_params = list(random_seed = 2026, num_threads = 1),
  mean_forest_params = list(num_trees = 50)
)
```

## The school effects

`extract_parameter_samples()` returns the draws of the random effects on
the engine’s standardized scale (component, group, draw); they are
scaled back by the standard deviation of the response. As in the Julia
vignette, intercepts are compared after removing their mean across
schools.

``` r
samples <- fit$rfx_samples$extract_parameter_samples()
beta <- samples$beta_samples * fit$model_params$outcome_scale
truth <- aggregate(cbind(u0, u1) ~ school, data = df, FUN = function(v) v[1])
u0_draws <- sweep(beta[1, , ], 2, colMeans(beta[1, , ]))
u1_draws <- beta[2, , ]
u0_true <- truth$u0 - mean(truth$u0)
summarize <- function(draws, true) {
  est <- rowMeans(draws)
  lo <- apply(draws, 1, quantile, 0.05)
  hi <- apply(draws, 1, quantile, 0.95)
  c(correlation = cor(est, true), rmse = sqrt(mean((est - true)^2)),
    covering = sum(lo <= true & true <= hi))
}
round(rbind(intercepts = summarize(u0_draws, u0_true),
            slopes = summarize(u1_draws, truth$u1)), 3)
```

               correlation  rmse covering
    intercepts       0.993 0.091       18
    slopes           0.996 0.057       20

``` r
par(mfrow = c(1, 2))
plot(u0_true, rowMeans(u0_draws), pch = 19, xlab = "true intercept (centred)",
     ylab = "posterior mean", main = "School intercepts")
abline(0, 1, lty = 2)
plot(truth$u1, rowMeans(u1_draws), pch = 19, xlab = "true slope",
     ylab = "posterior mean", main = "School slopes on z")
abline(0, 1, lty = 2)
```

![](11_random_effects_files/figure-commonmark/unnamed-chunk-5-1.png)

## Test-set error

``` r
pred <- predict(fit, X = x_test, rfx_group_ids = group_test, rfx_basis = basis_test)
truth_mean <- test$f + test$u0 + test$u1 * test$z
c(test_rmse = sqrt(mean((rowMeans(pred$y_hat) - truth_mean)^2)),
  sigma = mean(sqrt(fit$sigma2_global_samples)))
```

    test_rmse     sigma 
    0.2505670 0.4710415 
