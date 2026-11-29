# Survival analysis with BART
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [Discrete-time survival](#discrete-time-survival)
- [Accelerated failure time](#accelerated-failure-time)
- [Competing risks](#competing-risks)
- [Summary](#summary)

## Overview

This is the R companion of the vignette “Survival analysis: discrete
time, competing risks and accelerated failure time”. It fits the same
CSV files with the R package **BART** through its documented functions:
`surv.bart` (discrete-time survival), `abart` (accelerated failure
time), `crisk.bart` and `crisk2.bart` (competing risks).

The two packages do not fit identical models. BART’s defaults differ
(for example its cutpoint grid of 100 equally spaced points per
predictor), its tree moves and its `abart` noise-variance update do not
sample exactly the posteriors its documentation states, and `crisk.bart`
overwrites the time cutpoints of its second model (see the Julia
package’s manual page “Binary, Categorical and Time-to-Event Outcomes”
and its equivalence report for BART 2.9.10). The numbers here are
therefore not expected to match the Julia vignette’s, and no equivalence
is claimed.

## Setup

``` r
lib <- normalizePath("../../../test/reference/.env/r-lib", mustWork = FALSE)
if (dir.exists(lib)) .libPaths(c(lib, .libPaths()))
library(BART)
packageVersion("BART")
```

    [1] '2.9.10'

``` r
quiet <- function(expr) {
  invisible(capture.output(value <- expr))
  value
}
true_survival <- function(t, x1, x2)
  1 - pnorm((log(t) - (0.5 + sin(pi * x1) - 0.6 * x2)) / 0.5)
```

## Data

``` r
data <- read.csv("../data.csv")
x <- as.matrix(data[, c("x1", "x2", "x3")])
cat(nrow(data), "subjects,", sum(data$status), "events\n")
```

    300 subjects, 193 events

``` r
profiles <- rbind(c(0.2, 0, 0.5), c(0.2, 1, 0.5), c(0.5, 0, 0.5), c(0.5, 1, 0.5))
colnames(profiles) <- colnames(x)
```

## Discrete-time survival

`surv.bart` expands the data into person-time rows on a grid of `K`
quantiles of the times and fits a probit model. `surv.test` holds, for
each test row, the survival probability at every grid time (columns
`(h - 1) K + j`).

``` r
set.seed(1)
surv <- quiet(surv.bart(x.train = x, times = data$time, delta = data$status,
  x.test = profiles, K = 20, nskip = 1000, ndpost = 1000, keepevery = 1))
grid <- surv$times
K <- length(grid)
S <- matrix(surv$surv.test.mean, nrow = 4, byrow = TRUE)
c(grid_times = K, person_time_rows = nrow(surv$tx.train))
```

          grid_times person_time_rows 
                  20             3150 

``` r
fine <- seq(0.05, max(grid), length.out = 200)
colours <- c("steelblue", "darkorange", "seagreen", "purple")
plot(NULL, xlim = c(0, max(grid)), ylim = c(0, 1), xlab = "time", ylab = "survival")
for (h in 1:4) {
  lines(c(0, grid), c(1, S[h, ]), type = "s", col = colours[h])
  lines(fine, true_survival(fine, profiles[h, 1], profiles[h, 2]), col = colours[h], lty = 2)
}
legend("topright", sprintf("x1 = %.1f, x2 = %d", profiles[, 1], profiles[, 2]),
  col = colours, lty = 1)
```

![](12_survival_files/figure-commonmark/unnamed-chunk-4-1.png)

At four grid times for the first profile, with the truth:

``` r
picks <- c(5, 10, 15, 20)
draws <- surv$surv.test[, picks]
round(data.frame(time = grid[picks], estimate = colMeans(draws),
  lower = apply(draws, 2, quantile, 0.025), upper = apply(draws, 2, quantile, 0.975),
  truth = true_survival(grid[picks], 0.2, 0)), 3)
```

       time estimate lower upper truth
    1 1.083    0.927 0.839 0.985 0.978
    2 1.730    0.709 0.474 0.888 0.860
    3 2.672    0.382 0.134 0.631 0.583
    4 6.933    0.049 0.002 0.181 0.045

The difference between treated and untreated at $x_1 = 0.5$ and the
tenth grid time, draw by draw:

``` r
j <- 10
difference <- surv$surv.test[, 3 * K + j] - surv$surv.test[, 2 * K + j]
round(c(time = grid[j], mean = mean(difference), quantile(difference, c(0.025, 0.975)),
  truth = true_survival(grid[j], 0.5, 1) - true_survival(grid[j], 0.5, 0)), 3)
```

      time   mean   2.5%  97.5%  truth 
     1.730 -0.215 -0.370 -0.081 -0.212 

## Accelerated failure time

`abart` fits the log-normal model with censored latents. Its `sigma`
holds every iteration, burn-in included.

``` r
set.seed(2)
aft <- quiet(abart(x.train = x, times = data$time, delta = data$status, x.test = profiles,
  nskip = 2000, ndpost = 2000))
sigma <- aft$sigma[-(1:2000)]
round(c(mean = mean(sigma), quantile(sigma, c(0.025, 0.975))), 3)
```

     mean  2.5% 97.5% 
    1.000 0.896 1.117 

The survival function at the discrete-time grid, computed from the draws
of the mean log time and `sigma`, and the root mean squared errors of
the two models against the truth over the four profiles and the grid:

``` r
S_aft <- t(sapply(1:4, function(h)
  sapply(grid, function(t) mean(1 - pnorm((log(t) - aft$yhat.test[, h]) / sigma)))))
truth <- t(sapply(1:4, function(h) true_survival(grid, profiles[h, 1], profiles[h, 2])))
round(c(surv.bart = sqrt(mean((S - truth)^2)), abart = sqrt(mean((S_aft - truth)^2))), 4)
```

    surv.bart     abart 
       0.0823    0.1228 

## Competing risks

``` r
crisk <- read.csv("../crisk.csv")
table(crisk$status)
```


      0   1   2 
     61 154  85 

``` r
xs <- matrix(c(0.2, 0.8), ncol = 1, dimnames = list(NULL, "x"))
xc <- matrix(crisk$x, ncol = 1, dimnames = list(NULL, "x"))
true_incidence <- function(t, x, k) {
  l1 <- 0.3 * exp(x); l2 <- 0.25 * exp(1 - 2 * x)
  c(l1, l2)[k] / (l1 + l2) * (1 - exp(-(l1 + l2) * t))
}
```

``` r
set.seed(3)
specific <- quiet(crisk.bart(x.train = xc, times = crisk$time, delta = crisk$status,
  x.test = xs, K = 15, nskip = 1000, ndpost = 1000, keepevery = 1))
set.seed(4)
any_cause <- quiet(crisk2.bart(x.train = xc, times = crisk$time, delta = crisk$status,
  x.test = xs, K = 15, nskip = 1000, ndpost = 1000, keepevery = 1))
tg <- specific$times
K2 <- length(tg)
```

`cif.test` and `cif.test2` hold the cumulative incidence of causes 1 and
2 for each test row at every grid time.

``` r
cif <- function(fit, k) matrix(if (k == 1) fit$cif.test.mean else fit$cif.test2.mean,
  nrow = 2, byrow = TRUE)
plot(NULL, xlim = c(0, max(tg)), ylim = c(0, 1), xlab = "time",
  ylab = "cumulative incidence")
for (h in 1:2) for (k in 1:2) {
  lines(c(0, tg), c(0, cif(specific, k)[h, ]), type = "s", col = colours[h], lty = k)
  lines(fine, true_incidence(fine, xs[h], k), col = "black", lty = k)
}
legend("topleft", c("x = 0.2", "x = 0.8", "cause 1", "cause 2"),
  col = c(colours[1:2], "black", "black"), lty = c(1, 1, 1, 2))
```

![](12_survival_files/figure-commonmark/unnamed-chunk-11-1.png)

At the last grid time:

``` r
rows <- expand.grid(cause = 1:2, x = c(0.2, 0.8))
rows$crisk.bart <- mapply(function(k, h) cif(specific, k)[h, K2], rows$cause,
  match(rows$x, c(0.2, 0.8)))
rows$crisk2.bart <- mapply(function(k, h) cif(any_cause, k)[h, K2], rows$cause,
  match(rows$x, c(0.2, 0.8)))
rows$truth <- mapply(function(k, x) true_incidence(tg[K2], x, k), rows$cause, rows$x)
rows[, 3:5] <- round(rows[, 3:5], 3)
rows
```

      cause   x crisk.bart crisk2.bart truth
    1     1 0.2      0.529       0.533 0.437
    2     2 0.2      0.402       0.401 0.543
    3     1 0.8      0.739       0.729 0.811
    4     2 0.8      0.206       0.215 0.167

## Summary

BART’s `surv.bart`, `abart`, `crisk.bart` and `crisk2.bart` fit the same
data; the Julia vignette’s `bart_survival`, `bart_aft` and
`bart_competing_risks` with `construction = :cause_specific` or
`:any_cause` correspond to them. The two packages’ numbers differ for
the reasons given in the overview.
