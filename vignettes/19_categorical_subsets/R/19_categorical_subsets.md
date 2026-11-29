# Categorical subsets, networks and varying coefficients with flexBART
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [A varying-coefficient model](#a-varying-coefficient-model)
- [Levels on a graph](#levels-on-a-graph)
- [Nested predictors](#nested-predictors)

## Overview

This is the R companion of the vignette “Categorical subsets, networks
and varying coefficients”. It fits the vignette’s CSV files with
flexBART, the R package whose prior over categorical decision rules the
Julia package’s `bart_flex` follows: a varying-coefficient model whose
categorical modifier has missing values, then a predictor whose levels
are the cells of a grid.

flexBART’s defaults differ from the Julia vignette’s settings: it places
the sparse Dirichlet prior on the splitting variables, estimates the
noise scale by a cross-validated lasso, runs four chains, and its prior
over rules differs from the Julia package’s in a few points (an
exhausted set of levels is reset to all levels, for example). The
numbers are therefore not expected to agree with the Julia vignette, and
no equivalence is claimed. A matched statistical comparison of the two
engines is recorded in the Julia repository separately.

## Setup

``` r
lib <- normalizePath("../../../test/reference/.env/r-lib", mustWork = FALSE)
if (dir.exists(lib)) .libPaths(c(lib, .libPaths()))
suppressPackageStartupMessages(library(flexBART))
as.character(packageVersion("flexBART"))
```

    [1] "2.0.6"

## Data

The same `data.csv`: a categorical `g` with levels `g1` to `g8`, missing
in about one row in ten, a numeric modifier `z`, and
$y = b_0(g) + b_1(g)\, z + 0.5\, \varepsilon$.

``` r
df <- read.csv("../data.csv", na.strings = "")
df$g <- factor(df$g, levels = paste0("g", 1:8))
c(rows = nrow(df), missing_g = sum(is.na(df$g)))
```

         rows missing_g 
          400        38 

## A varying-coefficient model

`y ~ bart(g) + z * bart(g)` gives the intercept and the slope of `z` an
ensemble each, both splitting on `g`. flexBART gives the missing values
of `g` a level of their own automatically and says so in a message.

``` r
set.seed(18)
probes <- data.frame(g = factor(c(paste0("g", 1:8), NA), levels = paste0("g", 1:8)),
                     z = 0)
fit <- flexBART(y ~ bart(g) + z * bart(g), train_data = df[, c("y", "g", "z")],
                test_data = probes, n.chains = 2, nd = 1000, burn = 1000,
                verbose = FALSE)
```

    [prepare_data]: Using both training & testing data to get covariate information

    NA detected in g. Creating a new level for missing values.

    If you wish to impute missing values, you should do so before calling flexBART.

    [preprocess]: Using training & testing to detect nesting structure among categorical variables

    no initial estimate of sigma provided. Initializing using LASSO.

`beta.test` holds the draws of the two coefficient functions at the test
rows, in the units of the response.

``` r
truth0 <- c(1, 1, 1, -1, -1, 0, 0, 2, 0.5)
truth1 <- c(1, 1, 0, 0, -1, -1, 0.5, 0.5, 0)
b <- fit$beta.test
coefs <- data.frame(level = c(paste0("g", 1:8), "missing"),
  b0 = truth0, b0_mean = round(colMeans(b[, , 1]), 2),
  b0_lo = round(apply(b[, , 1], 2, quantile, 0.025), 2),
  b0_hi = round(apply(b[, , 1], 2, quantile, 0.975), 2),
  b1 = truth1, b1_mean = round(colMeans(b[, , 2]), 2),
  b1_lo = round(apply(b[, , 2], 2, quantile, 0.025), 2),
  b1_hi = round(apply(b[, , 2], 2, quantile, 0.975), 2))
coefs
```

        level   b0 b0_mean b0_lo b0_hi   b1 b1_mean b1_lo b1_hi
    1      g1  1.0    1.01  0.86  1.16  1.0    1.03  0.87  1.19
    2      g2  1.0    1.00  0.86  1.15  1.0    1.03  0.91  1.15
    3      g3  1.0    1.00  0.86  1.14  0.0   -0.09 -0.21  0.03
    4      g4 -1.0   -0.90 -1.05 -0.75  0.0   -0.05 -0.21  0.10
    5      g5 -1.0   -0.93 -1.08 -0.79 -1.0   -0.98 -1.14 -0.81
    6      g6  0.0   -0.03 -0.20  0.13 -1.0   -0.81 -0.97 -0.65
    7      g7  0.0    0.08 -0.08  0.25  0.5    0.36  0.20  0.52
    8      g8  2.0    2.02  1.89  2.15  0.5    0.41  0.28  0.55
    9 missing  0.5    0.34  0.17  0.49  0.0    0.00 -0.17  0.18

``` r
op <- par(mfrow = c(1, 2), mar = c(4, 3, 2, 1))
for (j in 1:2) {
  m <- colMeans(b[, , j])
  lo <- apply(b[, , j], 2, quantile, 0.025)
  hi <- apply(b[, , j], 2, quantile, 0.975)
  truth <- if (j == 1) truth0 else truth1
  plot(1:9, m, ylim = range(lo, hi, truth), pch = 16, xaxt = "n", xlab = "",
       ylab = "", main = c("intercept", "slope of z")[j])
  arrows(1:9, lo, 1:9, hi, angle = 90, code = 3, length = 0.03)
  points(1:9, truth, pch = 4, cex = 1.5)
  axis(1, at = 1:9, labels = coefs$level, las = 2)
}
```

![](19_categorical_subsets_files/figure-commonmark/unnamed-chunk-5-1.png)

``` r
par(op)
```

The crosses are the true coefficients, the points the posterior means
with 95% intervals.

The posterior of the noise standard deviation (the true value is 0.5):

``` r
round(c(mean = mean(fit$sigma), quantile(fit$sigma, c(0.025, 0.975))), 3)
```

     mean  2.5% 97.5% 
    0.499 0.466 0.537 

## Levels on a graph

The first 36 rows of `network.csv`, three per cell of the 3 by 4 grid,
and the adjacency matrix of grid neighbours, whose row and column names
are the levels.

``` r
net <- read.csv("../network.csv")[1:36, ]
lev <- sprintf("v%02d", 1:12)
net$v <- factor(net$v, levels = lev)
cell <- function(r, c) (r - 1) * 4 + c
A <- matrix(0, 12, 12, dimnames = list(lev, lev))
for (r in 1:3) for (c in 1:4) {
  if (r < 3) A[cell(r, c), cell(r + 1, c)] <- A[cell(r + 1, c), cell(r, c)] <- 1
  if (c < 4) A[cell(r, c), cell(r, c + 1)] <- A[cell(r, c + 1), cell(r, c)] <- 1
}
test_v <- data.frame(v = factor(lev, levels = lev))
set.seed(19)
fit_graph <- flexBART(y ~ bart(v), train_data = net[, c("y", "v")], test_data = test_v,
                      adjacency_list = list(v = A), n.chains = 2, nd = 1000,
                      burn = 1000, verbose = FALSE)
```

    [prepare_data]: Using both training & testing data to get covariate information

    [preprocess]: Using training & testing to detect nesting structure among categorical variables

    no initial estimate of sigma provided. Initializing using LASSO.

``` r
fit_plain <- flexBART(y ~ bart(v), train_data = net[, c("y", "v")], test_data = test_v,
                      n.chains = 2, nd = 1000, burn = 1000, verbose = FALSE)
```

    [prepare_data]: Using both training & testing data to get covariate information

    [preprocess]: Using training & testing to detect nesting structure among categorical variables

    no initial estimate of sigma provided. Initializing using LASSO.

``` r
truth_v <- sapply(1:12, function(k) {
  r <- ceiling(k / 4); c <- k - 4 * (r - 1); 0.8 * (r - 2) + 0.6 * sin(c)
})
raw_mean <- tapply(net$y, net$v, mean)
rmse <- function(x) sqrt(mean((x - truth_v)^2))
data.frame(estimate = c("cell averages", "subset rules", "subset rules on the grid"),
           rmse = round(c(rmse(raw_mean), rmse(fit_plain$yhat.test.mean),
                          rmse(fit_graph$yhat.test.mean)), 3))
```

                      estimate  rmse
    1            cell averages 0.391
    2             subset rules 0.317
    3 subset rules on the grid 0.298

``` r
plot(truth_v, raw_mean, pch = 1, xlab = "true cell mean", ylab = "estimate")
points(truth_v, fit_plain$yhat.test.mean, pch = 16, col = 2)
points(truth_v, fit_graph$yhat.test.mean, pch = 17, col = 4)
abline(0, 1)
legend("topleft", c("cell averages", "subset rules", "subset rules on the grid"),
       pch = c(1, 16, 17), col = c(1, 2, 4), bty = "n")
```

![](19_categorical_subsets_files/figure-commonmark/unnamed-chunk-9-1.png)

## Nested predictors

flexBART detects nesting among the categorical predictors (in the
training and test rows together) and, when it finds some, turns on its
nesting-aware variable choice (`nest_v`, `nest_v_option = 3`) and level
sets (`nest_c`), with a warning for each default taken.
