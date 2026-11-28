# Priors and calibration with BART
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The noise prior](#the-noise-prior)
- [The leaf prior and k](#the-leaf-prior-and-k)
- [The number of trees](#the-number-of-trees)
- [The cutpoint grid](#the-cutpoint-grid)
- [Summary](#summary)

## Overview

This is the R companion of the vignette “Priors and calibration”. It
varies the same prior settings on the same CSV file with the function
`wbart` of the R package **BART**, through its documented arguments:
`sigest`, `sigdf` and `sigquant` for the noise prior, `k` for the leaf
prior, `power` and `base` for the tree prior, `ntree`, and `numcut` and
`usequants` for the cutpoint grid.

The two packages do not fit the same model. Among the documented
differences: `wbart` centres the response at its mean (`fmean`) where
the Julia package maps its range to $[-1/2, 1/2]$; its default grid is
100 equally spaced cutpoints per predictor (`numcut = 100`); and its
tree prior counts rules from the grid alone. The package’s comparisons
also found that `wbart` does not sample the target its specification
describes (see the Julia package’s documentation page “Comparison with
Other Engines”). The numbers here are therefore not expected to match
the Julia vignette’s, and no equivalence is claimed.

## Setup

BART is installed in the project’s reference environment
(`test/reference/setup.sh`); the library is added to the search path
when it is present.

``` r
lib <- normalizePath("../../../test/reference/.env/r-lib", mustWork = FALSE)
if (dir.exists(lib)) .libPaths(c(lib, .libPaths()))
library(BART)
packageVersion("BART")
```

    [1] '2.9.10'

``` r
# wbart prints its settings and progress; keep the output for the results.
quiet_wbart <- function(...) {
  fit <- NULL
  invisible(capture.output(fit <- wbart(...)))
  fit
}
```

## Data

``` r
df <- read.csv("../data.csv")
x <- matrix(df$x, ncol = 1)
grid <- matrix(seq(0, 1, length.out = 201), ncol = 1)
truth <- sin(2 * pi * grid[, 1]) + 2 * grid[, 1]^2
plot(df$x, df$y, pch = 16, cex = 0.5, xlab = "x", ylab = "y")
lines(grid[, 1], truth, lwd = 2)
```

![](02_priors_and_calibration_files/figure-commonmark/unnamed-chunk-2-1.png)

## The noise prior

`wbart` takes `sigest` (by default the residual standard deviation of a
linear fit), `sigdf` ($\nu$) and `sigquant` ($q$), and calibrates the
scale $\lambda$ of the inverse-gamma prior so that
$P(\sigma < \hat\sigma) = q$. The least-squares estimate:

``` r
sigest <- summary(lm(y ~ x, data = df))$sigma
sigest
```

    [1] 0.5666863

The prior of $\sigma$ for three settings, simulated as
$\sigma^2 = \nu \lambda / \chi^2_\nu$ with $\lambda$ from the documented
calibration:

``` r
prior_sigma <- function(nu, q, n = 20000) {
  lambda <- sigest^2 * qchisq(1 - q, nu) / nu
  sqrt(nu * lambda / rchisq(n, nu))
}
set.seed(2)
breaks <- seq(0, 50, by = 0.025)
plot(NULL, xlim = c(0, 1.5), ylim = c(0, 9), xlab = "sigma", ylab = "prior density")
settings <- list(c(3, 0.9), c(3, 0.99), c(10, 0.75))
for (i in seq_along(settings)) {
  s <- settings[[i]]
  h <- hist(prior_sigma(s[1], s[2]), breaks = breaks, plot = FALSE)
  lines(h$mids, h$density, type = "s", col = i)
}
abline(v = sigest, lty = 2)
abline(v = 0.3, col = "gray")
legend("topright", legend = c("nu = 3, q = 0.9", "nu = 3, q = 0.99", "nu = 10, q = 0.75"),
       col = 1:3, lty = 1, bty = "n")
```

![](02_priors_and_calibration_files/figure-commonmark/unnamed-chunk-4-1.png)

The posterior of $\sigma$ under the default prior:

``` r
set.seed(1)
fit <- quiet_wbart(x, df$y, x.test = grid, ndpost = 1000, nskip = 1000, printevery = 10000)
c(mean = mean(fit$sigma), quantile(fit$sigma, c(0.025, 0.975)))
```

         mean      2.5%     97.5% 
    0.3096320 0.2739604 0.3502226 

## The leaf prior and k

``` r
plot(df$x, df$y, pch = 16, cex = 0.4, col = "gray", xlab = "x", ylab = "posterior mean of f")
lines(grid[, 1], truth, lwd = 2)
ks <- c(0.5, 2, 6)
rmse <- numeric(length(ks))
for (i in seq_along(ks)) {
  set.seed(1)
  fit_k <- quiet_wbart(x, df$y, x.test = grid, k = ks[i], ndpost = 1000, nskip = 1000,
                 printevery = 10000)
  lines(grid[, 1], fit_k$yhat.test.mean, col = i + 1)
  rmse[i] <- sqrt(mean((fit_k$yhat.test.mean - truth)^2))
}
legend("topleft", legend = paste("k =", ks), col = 2:4, lty = 1, bty = "n")
```

![](02_priors_and_calibration_files/figure-commonmark/unnamed-chunk-6-1.png)

``` r
data.frame(k = ks, rmse_to_f = round(rmse, 3))
```

        k rmse_to_f
    1 0.5     0.161
    2 2.0     0.076
    3 6.0     0.200

## The number of trees

``` r
plot(df$x, df$y, pch = 16, cex = 0.4, col = "gray", xlab = "x", ylab = "posterior mean of f")
lines(grid[, 1], truth, lwd = 2)
ms <- c(1, 20, 200)
for (i in seq_along(ms)) {
  set.seed(1)
  fit_m <- quiet_wbart(x, df$y, x.test = grid, ntree = ms[i], ndpost = 1000, nskip = 1000,
                 printevery = 10000)
  lines(grid[, 1], fit_m$yhat.test.mean, col = i + 1)
}
legend("topleft", legend = paste("ntree =", ms), col = 2:4, lty = 1, bty = "n")
```

![](02_priors_and_calibration_files/figure-commonmark/unnamed-chunk-7-1.png)

## The cutpoint grid

`numcut` caps the number of cutpoints per predictor; `usequants = TRUE`
places them at quantiles of the training values instead of evenly over
their range.

``` r
plot(grid[, 1], truth, type = "l", lwd = 2, xlab = "x", ylab = "posterior mean of f")
grids <- list(list(numcut = 100, usequants = FALSE), list(numcut = 8, usequants = TRUE),
              list(numcut = 8, usequants = FALSE))
for (i in seq_along(grids)) {
  set.seed(1)
  fit_g <- quiet_wbart(x, df$y, x.test = grid, numcut = grids[[i]]$numcut,
                 usequants = grids[[i]]$usequants, ndpost = 1000, nskip = 1000,
                 printevery = 10000)
  lines(grid[, 1], fit_g$yhat.test.mean, col = i + 1)
}
legend("topleft", legend = c("numcut = 100 (default)", "numcut = 8, quantiles",
                             "numcut = 8, uniform"), col = 2:4, lty = 1, bty = "n")
```

![](02_priors_and_calibration_files/figure-commonmark/unnamed-chunk-8-1.png)

## Summary

The same keywords exist on both sides and play the same roles; the
models they define are not the same, for the reasons in the overview.
