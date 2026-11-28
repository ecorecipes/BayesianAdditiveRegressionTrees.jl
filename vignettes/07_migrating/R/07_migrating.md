# The same data with dbarts, BART and StochTree
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [dbarts](#dbarts)
- [BART::wbart](#bartwbart)
- [stochtree::bart](#stochtreebart)
- [Results](#results)
- [Summary](#summary)

## Overview

This is the R companion of the vignette “Migrating from R and Python”.
It fits the vignette’s CSV file with `dbarts::bart`, `BART::wbart` and
`stochtree::bart`, setting each documented argument to the value that
the argument tables of the Julia vignette pair with the Julia call
`bart(X, y; ntrees = 200, k = 2.0, nu = 3.0, calibration_q = 0.9, alpha = 0.95, beta = 2.0, nburn = 1000, nsave = 1000, seed = 1)`,
where an argument with that role exists.

The fits are of different models: each engine keeps its own cutpoint
grid, response transform, leaf prior and tree-prior conventions, and
StochTree’s defaults for the noise prior and the minimum leaf size
differ from the others’. The results are therefore not expected to agree
with each other or with the Julia vignette, and no equivalence is
claimed; the comparisons that were matched and recorded are in the Julia
package’s parity reports.

## Setup

BART and StochTree are installed in the project’s reference environment
(`test/reference/setup.sh`); its library is added when present.

``` r
lib <- normalizePath("../../../test/reference/.env/r-lib", mustWork = FALSE)
if (dir.exists(lib)) .libPaths(c(lib, .libPaths()))
suppressPackageStartupMessages({
  library(dbarts)
  library(BART)
  library(stochtree)
})
sapply(c("dbarts", "BART", "stochtree"), function(p) as.character(packageVersion(p)))
```

       dbarts      BART stochtree 
     "0.9.34"  "2.9.10"   "0.4.5" 

## Data

``` r
df <- read.csv("../data.csv")
x <- as.matrix(df[, paste0("x", 1:5)])
y <- df$y
```

## dbarts

``` r
set.seed(1)
fit_dbarts <- dbarts::bart(x, y, sigdf = 3, sigquant = 0.9, k = 2, power = 2, base = 0.95,
                           ntree = 200, ndpost = 1000, nskip = 1000, keepevery = 1,
                           verbose = FALSE, seed = 1)
```

## BART::wbart

``` r
set.seed(1)
invisible(capture.output(
  fit_wbart <- wbart(x, y, sigdf = 3, sigquant = 0.9, k = 2, power = 2, base = 0.95,
                     ntree = 200, ndpost = 1000, nskip = 1000, keepevery = 1)))
```

## stochtree::bart

StochTree runs five grow-from-root sweeps before its MCMC by default;
the Julia package has none, so `num_gfr = 0`. Its noise prior is set
through a shape and a scale; here they are given the values that the
calibration of the other two engines uses ($\nu/2$ and $\nu\lambda/2$
with $\lambda$ from $\hat\sigma$ and $q$), on StochTree’s standardized
response scale.

``` r
y_sd <- sd(y)
sigest_std <- summary(lm(y ~ x))$sigma / y_sd
lambda <- sigest_std^2 * qchisq(1 - 0.9, 3) / 3
fit_stochtree <- stochtree::bart(
  X_train = x, y_train = y, num_gfr = 0, num_burnin = 1000, num_mcmc = 1000,
  general_params = list(random_seed = 1, sigma2_global_shape = 3 / 2,
                        sigma2_global_scale = 3 * lambda / 2),
  mean_forest_params = list(num_trees = 200, alpha = 0.95, beta = 2))
```

## Results

``` r
rmse <- function(estimate) sqrt(mean((estimate - df$f)^2))
data.frame(
  engine = c("dbarts", "BART::wbart", "stochtree"),
  mean_sigma = round(c(mean(fit_dbarts$sigma), mean(fit_wbart$sigma),
                       mean(sqrt(fit_stochtree$sigma2_global_samples))), 3),
  rmse_to_f = round(c(rmse(fit_dbarts$yhat.train.mean), rmse(fit_wbart$yhat.train.mean),
                      rmse(rowMeans(fit_stochtree$y_hat_train))), 3))
```

           engine mean_sigma rmse_to_f
    1      dbarts      0.833     0.662
    2 BART::wbart      0.912     0.646
    3   stochtree      0.844     0.662

The `sigma` column is the posterior mean of each engine’s noise standard
deviation as returned by its documented output (`sigma`, or the square
root of `sigma2_global_samples`).

## Summary

The calls differ in their spelling and in the models they define. The
argument tables of the Julia vignette say which argument plays which
role.
