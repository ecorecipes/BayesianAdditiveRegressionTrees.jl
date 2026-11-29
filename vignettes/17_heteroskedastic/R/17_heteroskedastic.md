# Heteroskedastic regression with StochTree
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [Fitting](#fitting)
- [The learned standard deviation](#the-learned-standard-deviation)
- [Predictive intervals](#predictive-intervals)

## Overview

This is the R companion of the vignette “Heteroskedastic regression”. It
fits the vignette’s CSV files with `stochtree::bart` and a variance
forest (`variance_forest_params`), and compares the learned standard
deviation and the predictive intervals with the truth.

StochTree’s model is not the Julia package’s: it standardizes the
response, fixes the global variance when a variance forest is present
(the Julia package samples it), and uses a different grid of candidate
splits. The numbers are therefore not expected to agree with the Julia
vignette, and no equivalence is claimed. The port of StochTree’s
variance forest in the Julia package’s compatibility mode was checked
against this engine separately, bit for bit.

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
x <- as.matrix(df[, paste0("x", 1:5)])
x_test <- as.matrix(test[, paste0("x", 1:5)])
```

## Fitting

100 mean trees and 50 variance trees; one chain of 1000 retained draws
after the engine’s default five grow-from-root sweeps and 1000 burn-in
sweeps. The global variance is not sampled with a variance forest; the
option is switched off here to state it.

``` r
fit <- stochtree::bart(
  X_train = x, y_train = df$y, X_test = x_test,
  num_gfr = 5, num_burnin = 1000, num_mcmc = 1000,
  general_params = list(random_seed = 2026, num_threads = 1, sample_sigma2_global = FALSE),
  mean_forest_params = list(num_trees = 100),
  variance_forest_params = list(num_trees = 50)
)
```

## The learned standard deviation

`sigma2_x_hat_test` holds the draws of the conditional variance at the
test rows.

``` r
sd_hat <- rowMeans(sqrt(fit$sigma2_x_hat_test))
plot(test$x3, sd_hat, pch = 19, cex = 0.4, xlab = "x3", ylab = "standard deviation",
     main = "Noise standard deviation")
curve(0.1 + 1.4 * x^2, add = TRUE, lwd = 2)
```

![](17_heteroskedastic_files/figure-commonmark/unnamed-chunk-4-1.png)

``` r
c(rmse = sqrt(mean((sd_hat - test$s)^2)), correlation = cor(sd_hat, test$s))
```

           rmse correlation 
     0.08300873  0.98144217 

## Predictive intervals

``` r
set.seed(1)
draws <- fit$y_hat_test + sqrt(fit$sigma2_x_hat_test) *
  matrix(rnorm(length(fit$y_hat_test)), nrow(fit$y_hat_test))
lo <- apply(draws, 1, quantile, 0.05)
hi <- apply(draws, 1, quantile, 0.95)
inside <- lo <= test$y & test$y <= hi
low <- test$x3 < 0.5
round(c(coverage_low = mean(inside[low]), coverage_high = mean(inside[!low]),
        width_low = mean((hi - lo)[low]), width_high = mean((hi - lo)[!low])), 2)
```

     coverage_low coverage_high     width_low    width_high 
             0.91          0.89          0.82          3.00 
