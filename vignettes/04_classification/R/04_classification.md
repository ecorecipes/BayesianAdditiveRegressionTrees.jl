# Classification with BART
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Binary data](#binary-data)
- [Probit and logit fits](#probit-and-logit-fits)
- [Several classes](#several-classes)
- [Summary](#summary)

## Overview

This is the R companion of the vignette “Classification: probit, logit
and several classes”. It fits the same CSV files with the R package
**BART** through its documented functions: `pbart` (probit), `lbart`
(logit), `mbart` (sequential classes) and `mbart2` (one class against
the rest).

The two packages do not fit identical models. BART’s defaults differ
(for example its cutpoint grid of 100 equally spaced points per
predictor, and `lbart`’s leaf scale), and the Julia package’s
comparisons found that BART 2.9.10’s logit sampler and its tree moves do
not sample exactly the posteriors its documentation states (see the
Julia package’s manual pages “Binary, Categorical and Time-to-Event
Outcomes” and “Comparison with Other Engines”). The numbers here are
therefore not expected to match the Julia vignette’s, and no equivalence
is claimed.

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
# The fitting functions print their settings and progress.
quiet <- function(expr) {
  invisible(capture.output(value <- expr))
  value
}
```

## Binary data

``` r
train <- read.csv("../binary.csv")
test <- read.csv("../binary_test.csv")
x <- as.matrix(train[, paste0("x", 1:5)])
xtest <- as.matrix(test[, paste0("x", 1:5)])
cat(nrow(x), "training rows,", sum(train$y), "with y = 1\n")
```

    500 training rows, 236 with y = 1

## Probit and logit fits

``` r
set.seed(1)
probit <- quiet(pbart(x, train$y, x.test = xtest, nskip = 1000, ndpost = 1000))
set.seed(2)
logit <- quiet(lbart(x, train$y, x.test = xtest, nskip = 1000, ndpost = 1000))
```

The scores of the vignette: the root mean squared error of the posterior
mean probability against the truth, the expected log loss and Brier
score when the outcome is drawn from the true probability, and the share
of test rows whose true probability lies in the 95% credible interval.

``` r
scores <- function(draws, truth) {
  p <- colMeans(draws)
  lower <- apply(draws, 2, quantile, 0.025)
  upper <- apply(draws, 2, quantile, 0.975)
  c(rmse = sqrt(mean((p - truth)^2)),
    logloss = -mean(truth * log(p) + (1 - truth) * log(1 - p)),
    brier = mean(truth * (1 - p)^2 + (1 - truth) * p^2),
    coverage = mean(lower <= truth & truth <= upper))
}
truth_scores <- c(rmse = 0,
  logloss = -mean(test$p * log(test$p) + (1 - test$p) * log(1 - test$p)),
  brier = mean(test$p * (1 - test$p)), coverage = 1)
round(rbind(pbart = scores(probit$prob.test, test$p),
  lbart = scores(logit$prob.test, test$p), truth = truth_scores), 4)
```

            rmse logloss  brier coverage
    pbart 0.1068  0.5160 0.1728    0.988
    lbart 0.1035  0.5137 0.1721    0.974
    truth 0.0000  0.4868 0.1614    1.000

``` r
plot(test$p, probit$prob.test.mean, pch = 16, cex = 0.4, col = "steelblue",
  xlab = "true probability", ylab = "posterior mean")
points(test$p, logit$prob.test.mean, pch = 16, cex = 0.4, col = "darkorange")
abline(0, 1)
legend("topleft", c("pbart", "lbart"), col = c("steelblue", "darkorange"), pch = 16)
```

![](04_classification_files/figure-commonmark/unnamed-chunk-5-1.png)

Variable use, as the proportion of splits on each predictor:

``` r
round(colMeans(probit$varprob), 3)
```

     x1  x2  x3  x4  x5 
    0.2 0.2 0.2 0.2 0.2 

## Several classes

`mbart` and `mbart2` take the classes as the integers 1 to K, here A, B,
C.

``` r
classes <- read.csv("../classes.csv")
classes_test <- read.csv("../classes_test.csv")
z <- as.matrix(classes[, paste0("x", 1:3)])
ztest <- as.matrix(classes_test[, paste0("x", 1:3)])
label <- match(classes$class, c("A", "B", "C"))
truth <- as.matrix(classes_test[, c("pA", "pB", "pC")])
table(classes$class)
```


      A   B   C 
    181 192 227 

``` r
set.seed(3)
sequential <- quiet(mbart(z, label, x.test = ztest, type = "pbart", nskip = 1000,
  ndpost = 1000))
set.seed(4)
one_vs_rest <- quiet(mbart2(z, label, x.test = ztest, type = "lbart", nskip = 1000,
  ndpost = 1000))
```

The class probabilities of test row `i` are columns `3(i - 1) + 1` to
`3i` of `prob.test`.

``` r
class_scores <- function(fit, truth) {
  P <- matrix(fit$prob.test.mean, ncol = 3, byrow = TRUE)
  c(rmse = sqrt(mean((P - truth)^2)),
    logloss = -mean(rowSums(truth * log(P))),
    agrees_with_truth = mean(max.col(P) == max.col(truth)))
}
round(rbind(mbart = class_scores(sequential, truth),
  mbart2 = class_scores(one_vs_rest, truth),
  truth = c(0, -mean(rowSums(truth * log(truth))), 1)), 4)
```

             rmse logloss agrees_with_truth
    mbart  0.0648  0.9965            0.8133
    mbart2 0.1255  1.0737            0.7967
    truth  0.0000  0.9773            1.0000

The probabilities along $x_1$ with $x_2$ and $x_3$ at 0.5, from `mbart`,
with the truth dashed:

``` r
grid <- seq(0.02, 0.98, length.out = 49)
g <- cbind(grid, 0.5, 0.5)
along <- predict(sequential, g)
```

    *****In main of C++ for bart prediction
    tc (threadcount): 1
    number of bart draws: 1000
    number of trees in bart sum: 50
    number of x columns: 3
    from x,np,p: 3, 49
    ***using serial code
    *****In main of C++ for bart prediction
    tc (threadcount): 1
    number of bart draws: 1000
    number of trees in bart sum: 50
    number of x columns: 3
    from x,np,p: 3, 49
    ***using serial code

``` r
P <- matrix(along$prob.test.mean, ncol = 3, byrow = TRUE)
eta <- cbind(0, 3 * (grid - 0.5), 2.5 * sin(pi * 0.5) - 1.5)
Ptrue <- exp(eta) / rowSums(exp(eta))
matplot(grid, P, type = "l", lty = 1, col = c("steelblue", "darkorange", "seagreen"),
  xlab = "x1", ylab = "probability", ylim = c(0, 1))
matlines(grid, Ptrue, lty = 2, col = "black")
legend("right", c("A", "B", "C"), col = c("steelblue", "darkorange", "seagreen"), lty = 1)
```

![](04_classification_files/figure-commonmark/unnamed-chunk-10-1.png)

## Summary

BART’s `pbart`, `lbart`, `mbart` and `mbart2` fit the same data; the
Julia vignette’s `bart` with `ProbitOutcome()` or `LogitOutcome()` and
`bart_multinomial` with `construction = :sequential` or `:one_vs_rest`
correspond to them. The two packages’ numbers differ for the reasons
given in the overview.
