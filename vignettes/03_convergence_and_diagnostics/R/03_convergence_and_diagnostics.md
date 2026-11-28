# Convergence and diagnostics with BART
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [A short run](#a-short-run)
- [Four chains](#four-chains)
- [Which variables are used](#which-variables-are-used)
- [Partial dependence](#partial-dependence)
- [Summary](#summary)

## Overview

This is the R companion of the vignette “Convergence and diagnostics”.
It runs four chains of `wbart` from the R package **BART** on the same
CSV file, computes R-hat and effective sample sizes of `sigma` with the
R package **coda**, and summarizes split counts and a partial dependence
curve. `wbart` has no argument for several chains, so each chain is a
separate call with its own seed.

The models differ from the Julia vignette’s (see the overview of the
companion “Priors and calibration with BART”; in particular `wbart` uses
100 equally spaced cutpoints per predictor and was found by the Julia
package’s comparisons not to sample the target its specification
describes). coda’s `gelman.diag` computes the original potential scale
reduction factor of Gelman and Rubin, not the rank-normalized split
R-hat that the Julia package reports, so the two numbers are not the
same statistic either.

## Setup

``` r
lib <- normalizePath("../../../test/reference/.env/r-lib", mustWork = FALSE)
if (dir.exists(lib)) .libPaths(c(lib, .libPaths()))
library(BART)
library(coda)
packageVersion("BART")
```

    [1] '2.9.10'

``` r
packageVersion("coda")
```

    [1] '0.19.4.1'

``` r
quiet_wbart <- function(...) {
  fit <- NULL
  invisible(capture.output(fit <- wbart(...)))
  fit
}
```

## Data

``` r
df <- read.csv("../data.csv")
x <- as.matrix(df[, paste0("x", 1:10)])
y <- df$y
dim(x)
```

    [1] 300  10

## A short run

``` r
set.seed(1)
short <- quiet_wbart(x, y, nskip = 20, ndpost = 100)
effectiveSize(mcmc(short$sigma))
```

        var1 
    5.525224 

## Four chains

``` r
chains <- lapply(1:4, function(chain) {
  set.seed(100 + chain)
  quiet_wbart(x, y, x.test = x[1:5, ], nskip = 1000, ndpost = 1000)
})
sigma_chains <- mcmc.list(lapply(chains, function(fit) mcmc(fit$sigma)))
gelman.diag(sigma_chains)
```

    Potential scale reduction factors:

         Point est. Upper C.I.
    [1,]       1.05       1.15

``` r
effectiveSize(sigma_chains)
```

        var1 
    120.6458 

``` r
matplot(sapply(chains, function(fit) fit$sigma), type = "l", lty = 1,
        xlab = "saved draw", ylab = "sigma")
```

![](03_convergence_and_diagnostics_files/figure-commonmark/unnamed-chunk-5-1.png)

The fitted function at the first probe row, by chain:

``` r
probe_chains <- mcmc.list(lapply(chains, function(fit) mcmc(fit$yhat.test[, 1])))
gelman.diag(probe_chains)
```

    Potential scale reduction factors:

         Point est. Upper C.I.
    [1,]       1.08       1.22

``` r
effectiveSize(probe_chains)
```

        var1 
    405.6703 

## Which variables are used

`varcount` holds, for each saved draw, the number of rules that split on
each variable; `varprob` the proportions.

``` r
counts <- do.call(rbind, lapply(chains, function(fit) fit$varcount))
proportions <- counts / rowSums(counts)
data.frame(variable = colnames(x), mean_count = round(colMeans(counts), 1),
           mean_proportion = round(colMeans(proportions), 3))
```

        variable mean_count mean_proportion
    x1        x1       33.9           0.135
    x2        x2       34.5           0.138
    x3        x3       28.0           0.112
    x4        x4       26.9           0.108
    x5        x5       23.9           0.095
    x6        x6       22.3           0.089
    x7        x7       21.7           0.087
    x8        x8       20.7           0.083
    x9        x9       19.6           0.078
    x10      x10       18.8           0.075

## Partial dependence

Partial dependence on $x_4$, by brute force: the training rows with
$x_4$ set to each grid value, predicted for every saved draw of the
first chain and averaged over the rows.

``` r
grid <- seq(0.05, 0.95, by = 0.05)
fit <- chains[[1]]
pd <- sapply(grid, function(value) {
  modified <- x
  modified[, 4] <- value
  draws <- NULL
  invisible(capture.output(draws <- predict(fit, modified)))
  rowMeans(draws)
})
band <- apply(pd, 2, quantile, c(0.025, 0.975))
plot(grid, colMeans(pd), type = "l", lwd = 2, ylim = range(band), xlab = "x4",
     ylab = "partial dependence")
lines(grid, band[1, ], lty = 2)
lines(grid, band[2, ], lty = 2)
```

![](03_convergence_and_diagnostics_files/figure-commonmark/unnamed-chunk-8-1.png)

## Summary

The same checks are run here with coda and by hand. They are not
computed the same way as in the Julia package and the models differ, so
only the procedure, not the numbers, is comparable.
