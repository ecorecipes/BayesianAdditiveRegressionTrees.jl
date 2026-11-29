# BART-BMA: model averaging of sums of trees (approximate)
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [Fitting](#fitting)
- [Predictions](#predictions)
- [Prediction intervals](#prediction-intervals)
- [Variable importance](#variable-importance)

## Overview

`bart_bma` is BART-BMA (Hernández et al. 2018), the method of the R
package bartBMA: a deterministic greedy search for a set of sums of
trees, averaged with their posterior model probabilities renormalised
over Occam’s window. **It is approximate.** It samples nothing, its
answer depends on the search heuristics, and its intervals come from a
mixture of the models’ predictive distributions rather than from
posterior draws. This vignette fits it next to ordinary BART on Friedman
data and compares predictions and prediction intervals.

## Setup

``` julia
using BayesianAdditiveRegressionTrees
using CSV
using DataFrames
using Plots
using Printf
using Random
using Statistics
```

## Data

Five independent uniform predictors, $y = f(x) + \varepsilon$ with
Friedman’s function and $\varepsilon \sim \mathcal{N}(0, 1)$; 300
training rows and 500 test rows with a fresh response and the true mean.

``` julia
df = CSV.read("data.csv", DataFrame)
test = CSV.read("data_test.csv", DataFrame)
names_x = ["x$j" for j in 1:5]
X = Matrix(df[:, names_x]); y = df.y
Xtest = Matrix(test[:, names_x])
size(X), size(Xtest)
```

    ((300, 5), (500, 5))

## Fitting

The defaults are bartBMA’s: five trees per model, candidate rules from
changepoints of the residuals, Occam’s window of `log(1000)`, at most
100 models.

``` julia
bma_time = @elapsed bma = bart_bma(X, y)
bma
```

    BMAFit(88 models in Occam's window, up to 5 trees, approximate)

``` julia
(models = length(bma.weights), largest_weights = round.(sort(bma.weights; rev = true)[1:5]; digits = 3),
    seconds = round(bma_time; digits = 2))
```

    (models = 88, largest_weights = [0.086, 0.071, 0.043, 0.035, 0.032], seconds = 1.17)

For comparison, ordinary BART with 200 trees:

``` julia
bart_time = @elapsed fit = bart(X, y; ntrees = 200, nburn = 1000, nsave = 1000, seed = 19)
round(bart_time; digits = 2)
```

    1.85

## Predictions

``` julia
rmse(a, b) = sqrt(mean(abs2, a .- b))
p_bma = predict(bma, Xtest)
p_bart = predict(fit, Xtest)
@printf("test RMSE against the true mean: BART-BMA %.3f, BART %.3f\n",
    rmse(p_bma, test.f), rmse(p_bart, test.f))
```

    test RMSE against the true mean: BART-BMA 2.130, BART 0.840

``` julia
scatter(test.f, p_bma; label = "BART-BMA", markersize = 3, xlabel = "true mean",
    ylabel = "prediction", legend = :topleft)
scatter!(test.f, p_bart; label = "BART", markersize = 3)
plot!(identity; color = :black, label = "")
```

![](21_bart_bma_files/figure-commonmark/cell-8-output-1.svg)

On these data ordinary BART, with its 200 trees and a posterior sampled
by MCMC, predicts the mean much better than the five-tree models
BART-BMA averages.

## Prediction intervals

`predictive_interval` gives the quantiles of the mixture of Student t
predictive distributions of the models in the window. The coverage of a
fresh response at the 95% level, and the mean width:

``` julia
ci = predictive_interval(bma, Xtest)
pi_bart = predictive_interval(fit, Xtest; rng = Xoshiro(1))
cover(lo, hi) = mean(lo .<= test.y .<= hi)
@printf("BART-BMA: coverage %.3f, mean width %.2f\n", cover(ci.lower, ci.upper), mean(ci.upper .- ci.lower))
@printf("BART:     coverage %.3f, mean width %.2f\n", cover(pi_bart.lower, pi_bart.upper),
    mean(pi_bart.upper .- pi_bart.lower))
```

    BART-BMA: coverage 0.928, mean width 8.30
    BART:     coverage 0.950, mean width 5.11

Both intervals cover close to the nominal fraction here; BART-BMA’s are
wider. The BART-BMA interval conditions on the models found by the
search; it does not reflect uncertainty about trees the search did not
visit.

## Variable importance

bartBMA’s summaries: the weighted share of splits on each predictor, and
the weighted probability that a predictor is used at all.

``` julia
vi = variable_inclusion(bma)
DataFrame(variable = vi.names, importance = round.(vi.pooled_proportion; digits = 3),
    inclusion = round.(vi.inclusion_probability; digits = 3))
```

<div><div style = "float: left;"><span>5×3 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | variable | importance | inclusion |
|----:|:---------|-----------:|----------:|
|     | String   |    Float64 |   Float64 |
|   1 | x1       |      0.098 |       1.0 |
|   2 | x2       |      0.199 |       1.0 |
|   3 | x3       |      0.147 |       1.0 |
|   4 | x4       |      0.344 |       1.0 |
|   5 | x5       |       0.21 |       1.0 |

</div>
