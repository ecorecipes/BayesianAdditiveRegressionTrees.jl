# Causal inference with StochTree’s bcf
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The propensity score](#the-propensity-score)
- [Fitting](#fitting)
- [Average effects](#average-effects)
- [Heterogeneous effects](#heterogeneous-effects)

## Overview

This is the R companion of the vignette “Causal inference with Bayesian
causal forests”. It fits the vignette’s CSV files with `stochtree::bcf`,
with the propensity estimated by `stochtree::bart` with a probit link,
and compares the average and conditional treatment effects with the
truth.

StochTree’s model is not the Julia package’s: with its defaults `bcf()`
standardizes the response, samples a treatment intercept, uses its own
leaf scales and grid of candidate splits, and starts from grow-from-root
sweeps. The numbers are therefore not expected to agree with the Julia
vignette, and no equivalence is claimed. The port of `bcf()` in the
Julia package’s compatibility mode was checked against this engine
separately, bit for bit, with the intercept and adaptive coding switched
off.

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
c(rows = nrow(df), treated = sum(df$z), test_rows = nrow(test))
```

         rows   treated test_rows 
          600       310       400 

## The propensity score

``` r
pfit <- stochtree::bart(
  X_train = x, y_train = df$z, X_test = x_test,
  num_gfr = 5, num_burnin = 1000, num_mcmc = 1000,
  general_params = list(random_seed = 2026, num_threads = 1, sample_sigma2_global = FALSE,
                        outcome_model = OutcomeModel(outcome = "binary", link = "probit")),
  mean_forest_params = list(num_trees = 50)
)
pi_hat <- rowMeans(pnorm(pfit$y_hat_train))
pi_hat_test <- rowMeans(pnorm(pfit$y_hat_test))
cor(pi_hat, df$pi)
```

    [1] 0.9600955

## Fitting

The engine’s defaults (250 prognostic trees, 100 treatment trees, a
sampled treatment intercept), one chain of 1000 retained draws after
five grow-from-root sweeps and 1000 burn-in sweeps.

``` r
fit <- stochtree::bcf(
  X_train = x, Z_train = df$z, y_train = df$y, propensity_train = pi_hat,
  X_test = x_test, Z_test = rep(1, nrow(test)), propensity_test = pi_hat_test,
  num_gfr = 5, num_burnin = 1000, num_mcmc = 1000,
  general_params = list(random_seed = 2026, num_threads = 1)
)
```

## Average effects

`tau_hat_train` holds the draws of the CATE at the training rows
(intercept included); their mean over rows is the sample average
treatment effect.

``` r
ate <- colMeans(fit$tau_hat_train)
att <- colMeans(fit$tau_hat_train[df$z == 1, ])
rbind(
  ATE = c(mean = mean(ate), quantile(ate, c(0.025, 0.975)), truth = mean(df$tau)),
  ATT = c(mean = mean(att), quantile(att, c(0.025, 0.975)), truth = mean(df$tau[df$z == 1]))
)
```

            mean     2.5%    97.5%    truth
    ATE 1.497032 1.401819 1.595261 1.488233
    ATT 1.492639 1.390760 1.595793 1.477812

## Heterogeneous effects

``` r
tau_hat <- rowMeans(fit$tau_hat_test)
band <- apply(fit$tau_hat_test, 1, quantile, c(0.05, 0.95))
o <- order(test$x3)
plot(test$x3[o], tau_hat[o], type = "l", xlab = "x3", ylab = "treatment effect",
     ylim = range(band), main = "Conditional average treatment effect")
polygon(c(test$x3[o], rev(test$x3[o])), c(band[1, o], rev(band[2, o])),
        col = adjustcolor("steelblue", 0.2), border = NA)
abline(0.5, 2, lwd = 2)
```

![](10_causal_forests_files/figure-commonmark/unnamed-chunk-6-1.png)

``` r
c(rmse = sqrt(mean((tau_hat - test$tau)^2)), correlation = cor(tau_hat, test$tau),
  coverage_90 = mean(band[1, ] <= test$tau & test$tau <= band[2, ]))
```

           rmse correlation coverage_90 
      0.1645816   0.9739045   0.9325000 
