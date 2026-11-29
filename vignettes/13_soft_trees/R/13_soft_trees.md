# Soft BART with SoftBart
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [Fitting](#fitting)
- [Accuracy](#accuracy)
- [Smoothness](#smoothness)
- [Sparsity](#sparsity)
- [Convergence](#convergence)

## Overview

This is the R companion of the vignette “Soft BART: smooth trees with
learned bandwidths”. It fits the vignette’s CSV files with
`SoftBart::softbart_regression` and makes the same comparisons: the
error against the true function, the fitted curve along $x_1$ and the
posterior inclusion probabilities.

The two are not expected to agree number for number. Their seeds and
random streams differ, SoftBart’s default noise-scale guess is a
cross-validated lasso where the Julia package uses its least-squares
estimate, and four steps of SoftBart’s chain differ from the Julia
package’s (the documentation page “Soft Trees”). No equivalence is
claimed here; the matched comparison is the parity report in the
repository.

## Setup

``` r
lib <- normalizePath("../../../test/reference/.env/r-lib", mustWork = FALSE)
if (dir.exists(lib)) .libPaths(c(lib, .libPaths()))
suppressPackageStartupMessages(library(SoftBart))
as.character(packageVersion("SoftBart"))
```

    [1] "1.0.3"

## Data

``` r
df <- read.csv("../data.csv")
test <- read.csv("../data_test.csv")
vars <- paste0("x", 1:10)
train <- df[, c(vars, "y")]
newdata <- test[, c(vars, "y")]
```

## Fitting

The default 20 trees, 1000 draws after 1000 burn-in iterations.

``` r
set.seed(2026)
fit <- softbart_regression(y ~ ., data = train, test_data = newdata,
                           opts = Opts(num_burn = 1000, num_save = 1000),
                           verbose = FALSE)
```

## Accuracy

``` r
sprintf("test RMSE against f: %.3f", sqrt(mean((fit$mu_test_mean - test$f)^2)))
```

    [1] "test RMSE against f: 0.110"

## Smoothness

``` r
grid <- seq(0, 1, length.out = 201)
G <- as.data.frame(matrix(0.5, length(grid), 10, dimnames = list(NULL, vars)))
G$x1 <- grid
G$y <- 0
curve <- predict(fit, G)$mu_mean
truth <- sin(2 * pi * grid) + 2 * 0.5^2 + 0.5
plot(grid, truth, type = "l", lwd = 2, xlab = "x1", ylab = "f",
     main = "Fitted function along x1")
lines(grid, curve, col = "red", lwd = 2)
legend("topright", c("truth", "SoftBart"), col = c("black", "red"), lwd = 2)
```

![](13_soft_trees_files/figure-commonmark/unnamed-chunk-5-1.png)

## Sparsity

``` r
probs <- posterior_probs(fit)
data.frame(predictor = vars, inclusion = round(probs$post_probs, 3))
```

        predictor inclusion
    x1         x1     1.000
    x2         x2     1.000
    x3         x3     1.000
    x4         x4     0.038
    x5         x5     0.074
    x6         x6     0.105
    x7         x7     0.062
    x8         x8     0.076
    x9         x9     0.104
    x10       x10     0.602

## Convergence

``` r
plot(fit$sigma, type = "l", xlab = "draw", ylab = "sigma")
abline(h = 0.3, lty = 2)
```

![](13_soft_trees_files/figure-commonmark/unnamed-chunk-7-1.png)
