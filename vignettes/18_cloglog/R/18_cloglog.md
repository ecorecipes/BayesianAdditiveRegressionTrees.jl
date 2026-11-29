# Ordinal and binary outcomes with StochTree’s cloglog link
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [Fitting](#fitting)
- [Category probabilities](#category-probabilities)
- [The cutpoints](#the-cutpoints)
- [A binary outcome](#a-binary-outcome)

## Overview

This is the R companion of the vignette “Ordinal and binary outcomes
with the complementary log-log link”. It fits the vignette’s CSV files
with `stochtree::bart` and `OutcomeModel(link = "cloglog")`, and
compares the estimated category probabilities with the truth.

StochTree’s model is not the Julia package’s: its leaves’ prior is fixed
at shape and rate 2 whatever the number of trees (the Julia package
calibrates it by default), and it uses a different grid of candidate
splits and starts from grow-from-root sweeps. The numbers are therefore
not expected to agree with the Julia vignette, and no equivalence is
claimed. The port of StochTree’s cloglog model in the Julia package’s
compatibility mode was checked against this engine separately, bit for
bit.

## Setup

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
x <- as.matrix(df[, paste0("x", 1:4)])
x_test <- as.matrix(test[, paste0("x", 1:4)])
truth <- as.matrix(test[, paste0("p", 1:4)])
table(df$y)
```


      1   2   3   4 
    269 222 150 159 

## Fitting

50 trees, as in the engine’s ordinal vignette; one chain of 1000
retained draws after five grow-from-root sweeps and 1000 burn-in sweeps.

``` r
fit <- stochtree::bart(
  X_train = x, y_train = df$y,
  num_gfr = 5, num_burnin = 1000, num_mcmc = 1000,
  general_params = list(random_seed = 2026, num_threads = 1, sample_sigma2_global = FALSE,
                        outcome_model = OutcomeModel(outcome = "ordinal", link = "cloglog")),
  mean_forest_params = list(num_trees = 50, sample_sigma2_leaf = FALSE)
)
```

## Category probabilities

``` r
p <- predict(fit, X = x_test, scale = "probability", terms = "y_hat", type = "mean")
par(mfrow = c(2, 2))
for (k in 1:4) {
  plot(truth[, k], p[, k], pch = 16, cex = 0.4, xlab = paste0("true P(Y = ", k, ")"),
       ylab = "estimate", main = paste("category", k))
  abline(0, 1)
}
```

![](18_cloglog_files/figure-commonmark/unnamed-chunk-4-1.png)

``` r
mean(abs(p - truth))
```

    [1] 0.04299504

## The cutpoints

The engine’s cutpoint draws, first fixed at zero (truth 0, 0.5, 1):

``` r
rowMeans(fit$cloglog_cutpoint_samples)
```

    [1] 0.0000000 0.6707831 1.2092651

## A binary outcome

The indicator of the first category with the binary cloglog link. In the
engine’s model the lowest label has probability `1 - exp(-exp(f(x)))`,
so the event is coded 0; `predict` returns the probability of the other
label, `exp(-exp(f(x)))`.

``` r
event <- as.integer(df$y == 1)
binary <- stochtree::bart(
  X_train = x, y_train = 1 - event,
  num_gfr = 5, num_burnin = 1000, num_mcmc = 1000,
  general_params = list(random_seed = 2026, num_threads = 1, sample_sigma2_global = FALSE,
                        outcome_model = OutcomeModel(outcome = "binary", link = "cloglog")),
  mean_forest_params = list(num_trees = 50, sample_sigma2_leaf = FALSE)
)
pb <- predict(binary, X = x_test, scale = "probability", terms = "y_hat", type = "mean")
mean(abs((1 - pb) - test$p1))
```

    [1] 0.08639005
