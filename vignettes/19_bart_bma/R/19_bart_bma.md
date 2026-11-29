# BART-BMA with bartBMA
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [Fitting](#fitting)
- [Predictions](#predictions)
- [Prediction intervals](#prediction-intervals)
- [Variable importance](#variable-importance)

## Overview

This is the R companion of the vignette “BART-BMA: model averaging of
sums of trees (approximate)”. It fits the vignette’s CSV files with
bartBMA 1.0 (archived on CRAN) and computes its exact prediction
intervals.

The Julia package reimplements the method from its paper and a
functional specification; the two searches differ in details (recorded
in the repository’s parity report), so the numbers are not expected to
agree, and no equivalence is claimed.

## Setup

``` r
lib <- normalizePath("../../../test/reference/.env/r-lib", mustWork = FALSE)
if (dir.exists(lib)) .libPaths(c(lib, .libPaths()))
suppressPackageStartupMessages(library(bartBMA))
as.character(packageVersion("bartBMA"))
```

    [1] "1.0"

## Data

``` r
df <- read.csv("../data.csv")
test <- read.csv("../data_test.csv")
names_x <- paste0("x", 1:5)
X <- as.matrix(df[, names_x]); y <- df$y
Xtest <- as.matrix(test[, names_x])
dim(X)
```

    [1] 300   5

## Fitting

``` r
bma_time <- system.time(fit <- bartBMA(x.train = X, y.train = y, x.test = Xtest))
```

    Warning in BART_BMA_sumLikelihood(less_greedy, spike_tree, s_t_hyperprior, :
    subscript out of bounds (index 0 >= vector size 0)

``` r
length(fit$bic)
```

    [1] 2

``` r
bma_time[["elapsed"]]
```

    [1] 0.047

## Predictions

``` r
rmse <- function(a, b) sqrt(mean((a - b)^2))
sprintf("test RMSE against the true mean: %.3f", rmse(fit$test.preds, test$f))
```

    [1] "test RMSE against the true mean: 2.093"

## Prediction intervals

``` r
ints <- pred_ints_exact(fit, l_quant = 0.025, u_quant = 0.975, newdata = Xtest)$PI
sprintf("coverage %.3f, mean width %.2f",
        mean(ints[1, ] <= test$y & test$y <= ints[3, ]), mean(ints[3, ] - ints[1, ]))
```

    [1] "coverage 0.932, mean width 8.53"

## Variable importance

``` r
varImpScores(fit)
```

    [1] 0.1739130 0.2608696 0.1739130 0.2173913 0.1739130
    attr(,"class")
    [1] "varImpScores.bartBMA"
