# Grow-from-root warm starts with StochTree
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [Two schedules](#two-schedules)
- [Traces](#traces)
- [Averages](#averages)

## Overview

This is the R companion of the vignette “Grow-from-root warm starts”. It
fits the vignette’s CSV files with `stochtree::bart`, whose default
schedule runs five grow-from-root sweeps before its MCMC chain
(`num_gfr = 5`), and compares that with a chain started from root-only
trees (`num_gfr = 0`).

StochTree’s model is not the Julia package’s: it standardizes the
response, uses an improper prior on the noise variance, samples the leaf
scale, and its grow-from-root sampler weighs candidate splits
differently. The numbers are therefore not expected to agree with the
Julia vignette, and no equivalence is claimed. The port of StochTree’s
grow-from-root sampler in the Julia package’s compatibility mode was
checked against this engine separately, bit for bit.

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
x <- as.matrix(df[, paste0("x", 1:10)])
y <- df$y
x_test <- as.matrix(test[, paste0("x", 1:10)])
```

## Two schedules

Each fit keeps every MCMC sweep (300 of them, no burn-in) so that the
start of the chain is visible; the grow-from-root sweeps themselves are
not kept.

``` r
fit_schedule <- function(num_gfr, seed) {
  stochtree::bart(
    X_train = x, y_train = y, X_test = x_test,
    num_gfr = num_gfr, num_burnin = 0, num_mcmc = 300,
    general_params = list(random_seed = seed, num_threads = 1),
    mean_forest_params = list(num_trees = 200)
  )
}
cold <- lapply(1:4, function(s) fit_schedule(0, s))
warm <- lapply(11:14, function(s) fit_schedule(5, s))
```

## Traces

``` r
sigma_of <- function(fit) sqrt(fit$sigma2_global_samples)
rmse_of <- function(fit) sqrt(colMeans((fit$y_hat_test - test$f)^2))
op <- par(mfrow = c(1, 2))
plot(NULL, xlim = c(1, 300), ylim = range(sapply(c(cold, warm), sigma_of)),
     xlab = "MCMC sweep", ylab = "sigma", main = "Noise standard deviation")
for (f in cold) lines(sigma_of(f), col = "gray50")
for (f in warm) lines(sigma_of(f), col = "steelblue")
abline(h = 1, lty = 2)
legend("topright", c("num_gfr = 0", "num_gfr = 5"), col = c("gray50", "steelblue"), lty = 1)
plot(NULL, xlim = c(1, 300), ylim = range(sapply(c(cold, warm), rmse_of)),
     xlab = "MCMC sweep", ylab = "RMSE", main = "Test error against f")
for (f in cold) lines(rmse_of(f), col = "gray50")
for (f in warm) lines(rmse_of(f), col = "steelblue")
```

![](08_grow_from_root_files/figure-commonmark/unnamed-chunk-4-1.png)

``` r
par(op)
```

## Averages

Means over sweeps 101 to 300 and over the first 20 sweeps:

``` r
summarise <- function(fits, idx) c(
  sigma = mean(sapply(fits, function(f) mean(sigma_of(f)[idx]))),
  rmse = mean(sapply(fits, function(f) mean(rmse_of(f)[idx]))))
round(rbind(`num_gfr = 0, sweeps 101-300` = summarise(cold, 101:300),
            `num_gfr = 5, sweeps 101-300` = summarise(warm, 101:300),
            `num_gfr = 0, sweeps 1-20` = summarise(cold, 1:20),
            `num_gfr = 5, sweeps 1-20` = summarise(warm, 1:20)), 3)
```

                                sigma  rmse
    num_gfr = 0, sweeps 101-300 0.932 0.898
    num_gfr = 5, sweeps 101-300 0.910 0.892
    num_gfr = 0, sweeps 1-20    1.522 1.481
    num_gfr = 5, sweeps 1-20    1.025 1.060
