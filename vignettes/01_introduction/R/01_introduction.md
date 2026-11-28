# Introduction to BART with dbarts
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [Fitting](#fitting)
- [Prediction](#prediction)
- [Credible and predictive
  intervals](#credible-and-predictive-intervals)
- [The noise standard deviation](#the-noise-standard-deviation)
- [Which predictors are used](#which-predictors-are-used)
- [Summary](#summary)

## Overview

This is the R companion of the vignette “Introduction to BART with
BayesianAdditiveRegressionTrees.jl”. It runs a comparable analysis on
the same CSV files with the R package **dbarts**, through its documented
interface: a Gaussian sum-of-trees model

$$y_i = \sum_{j=1}^{m} g(x_i; T_j, M_j) + \varepsilon_i, \qquad
\varepsilon_i \sim \mathcal{N}(0, \sigma^2),$$

fitted by Markov chain Monte Carlo.

The two engines do not sample the same posterior by default. As its help
page documents, dbarts by default places 100 equally spaced cutpoints on
each predictor (`numcut = 100`, `usequants = FALSE`), where the Julia
package uses every midpoint between adjacent training values, and other
details of the two priors have not been compared. dbarts also proposes
change and swap moves in addition to birth and death, which affects how
the chain moves but not what it targets. The numbers below are therefore
not expected to match the Julia vignette’s, and no equivalence is
claimed. Matched comparisons are planned for a later milestone of the
Julia package.

## Setup

``` r
library(dbarts)
packageVersion("dbarts")
```

    [1] '0.9.34'

## Data

Friedman’s test function on ten uniform predictors, of which the first
five matter, with unit Gaussian noise:

$$f(x) = 10 \sin(\pi x_1 x_2) + 20 (x_3 - 0.5)^2 + 10 x_4 + 5 x_5, \qquad
y_i = f(x_i) + \varepsilon_i, \quad \varepsilon_i \sim \mathcal{N}(0, 1).$$

``` r
train <- read.csv("../data.csv")
test <- read.csv("../data_test.csv")
predictors <- paste0("x", 1:10)
X <- as.matrix(train[, predictors])
y <- train$y
Xtest <- as.matrix(test[, predictors])
head(train[, c("x1", "x2", "x3", "y", "f")], 5)
```

             x1         x2        x3         y         f
    1 0.4396062 0.69212015 0.4328534 10.345275 10.710474
    2 0.9467481 0.14758824 0.8175530 20.617718 19.721137
    3 0.2913774 0.06391204 0.0505765  8.219624  7.006387
    4 0.6999763 0.99654202 0.8931659 24.174156 22.405158
    5 0.6306779 0.91021382 0.7821309 21.310342 21.680661

``` r
cat(sprintf("standard deviation of f: %.2f   noise: %.2f\n", sd(train$f), sd(train$y - train$f)))
```

    standard deviation of f: 4.91   noise: 0.97

## Fitting

Four chains of 1000 burn-in and 1000 saved iterations with 200 trees,
the same schedule as the Julia vignette. The test rows are supplied to
the fit, and `combinechains = FALSE` keeps the chains separate in the
output.

``` r
set.seed(20261127)
fit <- bart(X, y, Xtest, ntree = 200, k = 2, ndpost = 1000, nskip = 1000,
            nchain = 4, nthread = 1, combinechains = FALSE, verbose = FALSE)
cat(sprintf("noise scale used for calibration (sigest): %.6f\n", fit$sigest))
```

    noise scale used for calibration (sigest): 2.422305

## Prediction

`yhat.test` holds the draws of $f$ at the test rows (chains by draws by
rows) and `yhat.test.mean` their mean.

``` r
fhat <- fit$yhat.test.mean
rmse <- sqrt(mean((fhat - test$f)^2))
rmse_mean <- sqrt(mean((mean(y) - test$f)^2))
cat(sprintf("test RMSE against the true f: %.3f   (predicting the training mean: %.3f)\n",
            rmse, rmse_mean))
```

    test RMSE against the true f: 0.773   (predicting the training mean: 4.679)

``` r
draws <- fit$yhat.test
if (length(dim(draws)) == 3) draws <- matrix(draws, ncol = dim(draws)[3])
dim(draws)
```

    [1] 4000  500

## Credible and predictive intervals

The credible interval is for $f(x)$; the predictive interval adds a
noise draw to every draw of $f$.

``` r
sigma_draws <- as.vector(fit$sigma)
credible <- apply(draws, 2, quantile, probs = c(0.025, 0.975))
set.seed(1)
outcome_draws <- draws + sigma_draws * matrix(rnorm(length(draws)), nrow = nrow(draws))
predictive <- apply(outcome_draws, 2, quantile, probs = c(0.025, 0.975))
cat(sprintf("mean width: credible %.2f, predictive %.2f\n",
            mean(credible[2, ] - credible[1, ]), mean(predictive[2, ] - predictive[1, ])))
```

    mean width: credible 4.00, predictive 4.88

``` r
cat(sprintf("share of test points whose true f lies in the credible interval: %.3f\n",
            mean(credible[1, ] <= test$f & test$f <= credible[2, ])))
```

    share of test points whose true f lies in the credible interval: 0.986

``` r
ord <- order(test$f)
plot(test$f[ord], fhat[ord], pch = 16, cex = 0.4, col = "steelblue",
     xlab = "true f(x)", ylab = "predicted f(x)",
     main = "Test rows: prediction against truth")
segments(test$f[ord], credible[1, ord], test$f[ord], credible[2, ord],
         col = adjustcolor("steelblue", 0.4))
abline(0, 1, col = "red", lty = 2, lwd = 2)
```

![](01_introduction_files/figure-commonmark/unnamed-chunk-8-1.png)

## The noise standard deviation

``` r
sigma_by_chain <- if (is.matrix(fit$sigma)) t(fit$sigma) else matrix(fit$sigma, ncol = 1)
cat(sprintf("posterior mean %.3f, central 95%% interval (%.3f, %.3f)\n",
            mean(sigma_draws), quantile(sigma_draws, 0.025), quantile(sigma_draws, 0.975)))
```

    posterior mean 0.704, central 95% interval (0.597, 0.829)

``` r
cat("mean by chain:", round(colMeans(sigma_by_chain), 3), "\n")
```

    mean by chain: 0.703 0.731 0.658 0.724 

``` r
matplot(sigma_by_chain, type = "l", lty = 1, lwd = 0.7,
        ylim = range(c(sigma_by_chain, 1)),
        xlab = "saved draw", ylab = "sigma",
        main = "Trace of sigma, 200 trees and k = 2")
abline(h = 1, lty = 2, lwd = 2)
```

![](01_introduction_files/figure-commonmark/unnamed-chunk-10-1.png)

As in the Julia vignette, the posterior of $\sigma$ sits below the value
used to simulate the data, and the residuals of the posterior mean at
the training rows are small:

``` r
cat(sprintf("standard deviation of training residuals: %.3f\n", sd(y - fit$yhat.train.mean)))
```

    standard deviation of training residuals: 0.399

With fewer trees and a stronger leaf prior:

``` r
set.seed(20261127)
fit3 <- bart(X, y, Xtest, ntree = 50, k = 3, ndpost = 1000, nskip = 1000,
             nchain = 4, nthread = 1, combinechains = FALSE, verbose = FALSE)
sigma3 <- as.vector(fit3$sigma)
draws3 <- fit3$yhat.test
if (length(dim(draws3)) == 3) draws3 <- matrix(draws3, ncol = dim(draws3)[3])
credible3 <- apply(draws3, 2, quantile, probs = c(0.025, 0.975))
cat(sprintf("sigma: posterior mean %.3f, central 95%% interval (%.3f, %.3f)\n",
            mean(sigma3), quantile(sigma3, 0.025), quantile(sigma3, 0.975)))
```

    sigma: posterior mean 0.920, central 95% interval (0.839, 1.003)

``` r
cat(sprintf("test RMSE against the true f: %.3f\n",
            sqrt(mean((fit3$yhat.test.mean - test$f)^2))))
```

    test RMSE against the true f: 0.705

``` r
cat(sprintf("share of test points whose true f lies in the credible interval: %.3f\n",
            mean(credible3[1, ] <= test$f & test$f <= credible3[2, ])))
```

    share of test points whose true f lies in the credible interval: 0.960

## Which predictors are used

`varcount` holds the number of split rules that use each predictor at
each saved draw.

``` r
varcount <- fit$varcount
if (length(dim(varcount)) == 3) varcount <- matrix(varcount, ncol = dim(varcount)[3])
counts <- colMeans(varcount)
barplot(counts, names.arg = predictors, col = rep(c("steelblue", "gray"), each = 5),
        xlab = "predictor", ylab = "mean number of split rules per draw",
        main = "Split counts (x1 to x5 enter the true function)")
```

![](01_introduction_files/figure-commonmark/unnamed-chunk-13-1.png)

``` r
round(counts, 1)
```

     [1] 41.8 40.0 32.6 32.9 28.0 22.9 23.2 25.3 22.5 21.3

## Summary

In this vignette we:

1.  Fitted a Gaussian BART model with `dbarts::bart` on the same data as
    the Julia vignette
2.  Computed the test error of the posterior mean against the true
    function
3.  Built credible intervals for $f$ and predictive intervals for new
    observations from the draws
4.  Looked at the trace of $\sigma$ under two settings of the prior
5.  Counted the split rules that use each predictor
