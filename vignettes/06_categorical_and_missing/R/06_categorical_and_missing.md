# Categorical predictors and missing data with dbarts
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [Encoding, fitted on the training
  rows](#encoding-fitted-on-the-training-rows)
- [Fits and test error](#fits-and-test-error)
- [Effect of the colour](#effect-of-the-colour)
- [Split counts](#split-counts)
- [Summary](#summary)

## Overview

This is the R companion of the vignette “Categorical predictors and
missing data”. It fits the same CSV files with `bart` from the R package
**dbarts**. dbarts accepts a data frame and, as its documentation of
`makeModelMatrixFromDataFrame` describes, codes a factor with two levels
as one indicator and a factor with more levels as one indicator per
level. It does not accept missing predictors, so the two strategies of
the Julia vignette (train-fitted median imputation, with or without a
missingness indicator) are built here by hand from the training rows.
The size is passed as its integer code, as the Julia package does for an
ordered categorical.

The engines’ default models differ (dbarts places 100 equally spaced
cutpoints per predictor, among other differences), so the numbers are
not expected to match the Julia vignette’s and no equivalence is
claimed.

## Setup

``` r
library(dbarts)
packageVersion("dbarts")
```

    [1] '0.9.34'

## Data

``` r
train <- read.csv("../data.csv", na.strings = "")
test <- read.csv("../data_test.csv", na.strings = "")
head(train)
```

              x colour size          w          z          y          f
    1 0.9871257  green    M 0.96893333 0.14699809  2.8458416  2.5262597
    2 0.6636622    red    M 0.09203531 0.48193467  0.5823572  0.7212050
    3 0.1750466    red    L         NA 0.08774367  4.5480314  4.9525332
    4 0.6113456   blue    M         NA 0.91274038 -1.3799308 -0.7341606
    5 0.7798573    red    S 0.78173523 0.46655100  0.6937621  1.0985607
    6 0.3039467   blue    S         NA 0.79699777  2.9944022  2.2369047

``` r
aggregate(is.na(w) ~ colour, data = train, FUN = mean)
```

      colour   is.na(w)
    1   blue 0.57894737
    2  green 0.05147059
    3    red 0.08510638

## Encoding, fitted on the training rows

``` r
size_levels <- c("S", "M", "L")
w_median <- median(train$w, na.rm = TRUE)
encode <- function(d, indicator) {
  out <- data.frame(x = d$x,
                    colour = factor(d$colour, levels = sort(unique(train$colour))),
                    size = match(d$size, size_levels),
                    w = ifelse(is.na(d$w), w_median, d$w),
                    z = d$z)
  if (indicator) out$w_missing <- as.numeric(is.na(d$w))
  out
}
x_indicator <- encode(train, TRUE)
head(makeModelMatrixFromDataFrame(x_indicator))
```

                 x colour.blue colour.green colour.red size          w          z
    [1,] 0.9871257           0            1          0    2 0.96893333 0.14699809
    [2,] 0.6636622           0            0          1    2 0.09203531 0.48193467
    [3,] 0.1750466           0            0          1    3 0.46138064 0.08774367
    [4,] 0.6113456           1            0          0    2 0.46138064 0.91274038
    [5,] 0.7798573           0            0          1    1 0.78173523 0.46655100
    [6,] 0.3039467           1            0          0    1 0.46138064 0.79699777
         w_missing
    [1,]         0
    [2,]         0
    [3,]         1
    [4,]         1
    [5,]         0
    [6,]         1

## Fits and test error

``` r
fit_one <- function(indicator) {
  set.seed(1)
  bart(encode(train, indicator), train$y, x.test = encode(test, indicator),
       ndpost = 1000, nskip = 1000, verbose = FALSE, keeptrees = TRUE)
}
fits <- list(indicator = fit_one(TRUE), impute = fit_one(FALSE))
missing_rows <- is.na(test$w)
sapply(fits, function(fit) c(
  all_rows = sqrt(mean((fit$yhat.test.mean - test$f)^2)),
  w_observed = sqrt(mean((fit$yhat.test.mean[!missing_rows] - test$f[!missing_rows])^2)),
  w_missing = sqrt(mean((fit$yhat.test.mean[missing_rows] - test$f[missing_rows])^2))))
```

               indicator    impute
    all_rows   0.3369307 0.3120004
    w_observed 0.1873583 0.2097058
    w_missing  0.7144025 0.6061495

## Effect of the colour

Partial dependence on the colour, by brute force: all training rows set
to each colour, predicted for each saved draw and averaged over rows.

``` r
fit <- fits$indicator
colours <- sort(unique(train$colour))
pd <- sapply(colours, function(level) {
  modified <- x_indicator
  modified$colour <- factor(rep(level, nrow(modified)), levels = colours)
  rowMeans(predict(fit, modified))
})
summary_pd <- rbind(mean = colMeans(pd), apply(pd, 2, quantile, c(0.025, 0.975)))
round(summary_pd - summary_pd["mean", "green"], 2)
```

           blue green  red
    mean  -1.06  0.00 1.40
    2.5%  -1.25 -0.10 1.31
    97.5% -0.90  0.11 1.48

## Split counts

``` r
round(colMeans(fit$varcount / rowSums(fit$varcount)), 3)
```

               x  colour.blue colour.green   colour.red         size            w 
           0.187        0.114        0.109        0.110        0.124        0.118 
               z    w_missing 
           0.114        0.125 

## Summary

dbarts dummy codes the factor in the same convention, and the
missing-value strategies are reproduced by hand. The Julia package
records the same choices in its preprocessing map and in the model
fingerprint.
