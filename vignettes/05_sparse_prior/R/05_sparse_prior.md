# Variable selection with the sparse prior: BART companion
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [Fitting](#fitting)
- [Accuracy](#accuracy)
- [Posterior inclusion
  probabilities](#posterior-inclusion-probabilities)
- [Split probabilities](#split-probabilities)

## Overview

This is the R companion of the vignette “Variable selection with the
sparse prior”. It fits the same CSV files with the function `wbart` of
the R package **BART**, with the uniform split prior (the default) and
with the Dirichlet sparse prior of Linero (2018) (`sparse = TRUE`),
through their documented arguments.

The two packages do not fit the same model. Among the documented
differences: `wbart` uses 100 equally spaced cutpoints per predictor by
default (`numcut = 100`), centres the response at its mean, and counts
the rules of its tree prior from the grid alone; its sparse prior has
the defaults `a = 0.5`, `b = 1` and `rho = p`, as the Julia call does.
The package’s comparisons also found that `wbart` does not sample the
target its specification describes (see the Julia package’s
documentation page “Comparison with Other Engines”). The numbers here
are therefore not expected to match the Julia vignette’s, and no
equivalence is claimed.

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
test <- read.csv("../data_test.csv")
names_x <- paste0("x", 1:100)
x <- as.matrix(df[, names_x])
xtest <- as.matrix(test[, names_x])
dim(x)
```

    [1] 500 100

## Fitting

200 trees, 1000 draws after 1000 burn-in sweeps, one chain each.

``` r
set.seed(5)
uniform <- quiet_wbart(x, df$y, x.test = xtest, ntree = 200, nskip = 1000,
                       ndpost = 1000)
set.seed(5)
sparse <- quiet_wbart(x, df$y, x.test = xtest, ntree = 200, nskip = 1000,
                      ndpost = 1000, sparse = TRUE)
```

## Accuracy

``` r
rmse <- function(fit) sqrt(mean((fit$yhat.test.mean - test$f)^2))
c(uniform = rmse(uniform), sparse = rmse(sparse))
```

      uniform    sparse 
    1.5865588 0.8176753 

``` r
c(uniform = mean(uniform$sigma[-(1:1000)]), sparse = mean(sparse$sigma[-(1:1000)]))
```

      uniform    sparse 
    0.6581730 0.7991803 

## Posterior inclusion probabilities

`varcount` holds the number of split rules on each predictor at each
draw; the fraction of draws in which it is positive estimates the
posterior inclusion probability.

``` r
pip <- function(fit) colMeans(fit$varcount > 0)
pip_uniform <- pip(uniform)
pip_sparse <- pip(sparse)
plot(1:100, pip_uniform, pch = 16, cex = 0.6, ylim = c(0, 1),
     xlab = "predictor", ylab = "inclusion probability")
points(1:100, pip_sparse, pch = 17, cex = 0.6, col = "red")
abline(v = 5.5, lty = 2)
legend("right", c("uniform", "sparse"), pch = c(16, 17), col = c("black", "red"))
```

![](05_sparse_prior_files/figure-commonmark/unnamed-chunk-5-1.png)

``` r
summary_row <- function(p) c(relevant_min = min(p[1:5]),
  irrelevant_median = median(p[6:100]), irrelevant_max = max(p[6:100]),
  irrelevant_above_half = sum(p[6:100] > 0.5))
rbind(uniform = summary_row(pip_uniform), sparse = summary_row(pip_sparse))
```

            relevant_min irrelevant_median irrelevant_max irrelevant_above_half
    uniform            1             0.860              1                    95
    sparse             1             0.008              1                     4

``` r
names_x[pip_sparse > 0.5]
```

    [1] "x1"  "x2"  "x3"  "x4"  "x5"  "x27" "x39" "x59" "x69"

## Split probabilities

With `sparse = TRUE`, `varprob` holds the draws of the split
probabilities:

``` r
s_mean <- colMeans(sparse$varprob)
barplot(s_mean, names.arg = 1:100, xlab = "predictor",
        ylab = "posterior mean of s")
```

![](05_sparse_prior_files/figure-commonmark/unnamed-chunk-7-1.png)

``` r
round(s_mean[1:5], 3)
```

       x1    x2    x3    x4    x5 
    0.307 0.314 0.096 0.131 0.063 

``` r
round(sum(s_mean[6:100]), 3)
```

    [1] 0.089
