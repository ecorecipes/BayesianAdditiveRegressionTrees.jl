# Categorical predictors and missing data
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [Fitting a table](#fitting-a-table)
- [Prediction on new rows](#prediction-on-new-rows)
- [Effects of the categorical
  variables](#effects-of-the-categorical-variables)
- [Levels not seen in training](#levels-not-seen-in-training)
- [Missing values in a column that had
  none](#missing-values-in-a-column-that-had-none)
- [Summary](#summary)

## Overview

Trees split numeric columns. A table with categorical columns or missing
values has to be turned into numeric columns first, and the way it is
done changes the model. This vignette fits a table with an unordered and
an ordered categorical and a numeric predictor with missing values,
through the package’s preprocessing map: dummy coding of unordered
categoricals, integer codes for ordered ones, and two explicit
strategies for missing values. The map is fitted on the training rows
and applied unchanged at prediction, and it is recorded in the fit and
in its model fingerprint.

This vignette covers the preprocessing path in `bart`: dummy and ordered
coding and train-fitted imputation with or without missingness
indicators (per-chain hot-deck imputation is also available via
`missing_values = :hotdeck`). Native subset rules on categorical levels
(`bart_flex`) and routing missing values inside each split (`bart_mia`,
missingness incorporated in attributes) are covered in [vignette 19
(Categorical subsets, networks and varying
coefficients)](../19_categorical_subsets/19_categorical_subsets.md) and
[vignette 20 (Missing data, variable selection and
interactions)](../20_missing_data_selection/20_missing_data_selection.md).

## Setup

``` julia
using BayesianAdditiveRegressionTrees
using CSV
using DataFrames
using Plots
using Printf
using Random
using Statistics
using StatsModels
```

## Data

The predictors are $x \sim U(0, 1)$, a colour (red, green or blue with
probabilities 0.5, 0.3 and 0.2), an ordered size (S, M or L, equally
likely), $w \sim U(0, 1)$ and an irrelevant $z \sim U(0, 1)$:

$$
f = 2 \sin(2\pi x) + 1.5\,[\text{red}] - [\text{blue}]
    + 0.75\,(\text{code(size)} - 1) + 2 w, \qquad
y = f + \varepsilon, \quad \varepsilon \sim \mathcal{N}(0, 0.5^2),
$$

with code(S, M, L) = 1, 2, 3. Then $w$ is hidden: with probability 0.5
when the colour is blue and 0.1 otherwise. Whether $w$ is missing
therefore depends on the colour (missing at random given the colour),
and a blue row has a missing $w$ much more often. 400 training rows and
200 test rows are simulated by `vignettes/generate_data.jl`; the test
rows carry the true $f$.

``` julia
train = CSV.read("data.csv", DataFrame)
test = CSV.read("data_test.csv", DataFrame)
first(train, 5)
```

<div><div style = "float: left;"><span>5×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row |        x | colour    | size      |         w |         z |        y |         f |
|----:|---------:|:----------|:----------|----------:|----------:|---------:|----------:|
|     |  Float64 | DataStri… | DataStri… |  Float64? |   Float64 |  Float64 |   Float64 |
|   1 | 0.987126 | green     | M         |  0.968933 |  0.146998 |  2.84584 |   2.52626 |
|   2 | 0.663662 | red       | M         | 0.0920353 |  0.481935 | 0.582357 |  0.721205 |
|   3 | 0.175047 | red       | L         |   missing | 0.0877437 |  4.54803 |   4.95253 |
|   4 | 0.611346 | blue      | M         |   missing |   0.91274 | -1.37993 | -0.734161 |
|   5 | 0.779857 | red       | S         |  0.781735 |  0.466551 | 0.693762 |   1.09856 |

</div>

``` julia
combine(groupby(train, :colour), nrow => :rows, :w => (w -> mean(ismissing, w)) => :share_w_missing)
```

<div><div style = "float: left;"><span>3×3 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | colour    |  rows | share_w_missing |
|----:|:----------|------:|----------------:|
|     | DataStri… | Int64 |         Float64 |
|   1 | green     |   136 |       0.0514706 |
|   2 | red       |   188 |       0.0851064 |
|   3 | blue      |    76 |        0.578947 |

</div>

## Fitting a table

`bart` takes the table of predictors directly. Missing values are an
error unless a strategy is named. (A column of strings is an unordered
categorical unless its levels are given in order through `ordered`.)

``` julia
predictors = select(train, :x, :colour, :size, :w, :z)
try
    bart(predictors, train.y)
catch err
    println(sprint(showerror, err))
end
```

    ArgumentError: column w has 67 missing value(s) and missing_values = :error; pass missing_values = :impute or :indicator to model them

With missing values flagged by an indicator:

``` julia
fit = bart(predictors, train.y; missing_values = :indicator,
    ordered = [:size => ["S", "M", "L"]], nburn = 1000, nsave = 1000, seed = 1)
```

    BARTFit{Float64}: Gaussian BART, 400 observations, 8 predictors
      trees: 200, chains: 1, saved draws per chain: 1000 (burn-in 1000, thinning 1)
      retained: trees
      noise calibration: sigest = 1.066 (ols)
      posterior mean of sigma: 0.5019
      predictors: 5 input variables encoded as 8 model columns (missing_values = :indicator)
      acceptance: grow 34.4% prune 37.9%
      note: R-hat and effective sample sizes were not computed: load MCMCDiagnosticTools (`using MCMCDiagnosticTools`) to compute them.

The fit’s preprocessing map records what was done. The colour has three
levels and gets one indicator column each; the size becomes one column
of codes; $w$ is imputed with its training median where it is missing,
and a column `w[missing]` records where:

``` julia
map = fit.data.preprocessing
DataFrame(column = fit.data.feature_names, variable = predictor_groups(fit),
    role = map.column_role)
```

<div><div style = "float: left;"><span>8×3 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | column          | variable | role              |
|----:|:----------------|---------:|:------------------|
|     | String          |    Int64 | Symbol            |
|   1 | x               |        1 | numeric           |
|   2 | colour\[blue\]  |        2 | dummy             |
|   3 | colour\[green\] |        2 | dummy             |
|   4 | colour\[red\]   |        2 | dummy             |
|   5 | size            |        3 | ordered           |
|   6 | w               |        4 | numeric           |
|   7 | w\[missing\]    |        4 | missing_indicator |
|   8 | z               |        5 | numeric           |

</div>

``` julia
[(v.name, v.kind, v.levels, v.impute_value) for v in map.variables]
```

    5-element Vector{Tuple{String, Symbol, Vector{String}, Float64}}:
     ("x", :numeric, [], NaN)
     ("colour", :unordered, ["blue", "green", "red"], NaN)
     ("size", :ordered, ["S", "M", "L"], NaN)
     ("w", :numeric, [], 0.46138064386893574)
     ("z", :numeric, [], NaN)

The same fit is available through a formula; the formula only selects
the columns, and the options are the same keywords:

``` julia
formula_fit = bart(@formula(y ~ x + colour + size + w + z), train;
    missing_values = :indicator, ordered = [:size => ["S", "M", "L"]],
    nburn = 1000, nsave = 1000, seed = 1)
formula_fit == fit
```

    true

## Prediction on new rows

`predict` takes a table with the same columns and encodes it with the
training map: the training levels, the training median of $w$ and the
indicator column, whatever the new rows contain.

``` julia
test_predictors = select(test, :x, :colour, :size, :w, :z)
estimate = predict(fit, test_predictors)
@printf("root mean squared error against the true f on the test rows: %.3f\n",
    sqrt(mean(abs2, estimate .- test.f)))
```

    root mean squared error against the true f on the test rows: 0.348

The other strategy imputes without an indicator. The imputed rows are
then treated as if $w$ had been observed at its median:

``` julia
imputed = bart(predictors, train.y; missing_values = :impute,
    ordered = [:size => ["S", "M", "L"]], nburn = 1000, nsave = 1000, seed = 1)
imputed_estimate = predict(imputed, test_predictors)
missing_rows = ismissing.(test.w)
for (label, est) in (("indicator", estimate), ("impute", imputed_estimate))
    @printf("%-9s  rows with w observed %.3f   rows with w missing %.3f\n", label,
        sqrt(mean(abs2, est[.!missing_rows] .- test.f[.!missing_rows])),
        sqrt(mean(abs2, est[missing_rows] .- test.f[missing_rows])))
end
```

    indicator  rows with w observed 0.214   rows with w missing 0.709
    impute     rows with w observed 0.210   rows with w missing 0.616

Neither strategy can recover the hidden $w$: for both, the error against
the true $f$ is larger on the rows where $w$ is missing than on the
others. The comparison between the two strategies on these rows is one
data set and one seed, not a general ranking. The two maps are different
models, with different fingerprints:

``` julia
(fit.model.missing_predictors, imputed.model.missing_predictors,
    fit.model_fingerprint == imputed.model_fingerprint)
```

    (:indicator_and_impute_train_fitted, :impute_train_fitted, false)

## Effects of the categorical variables

Partial dependence on a categorical variable sets all of its indicator
columns at once. The truth is +1.5 for red and -1 for blue relative to
green, and +0.75 per size step:

``` julia
pd_colour = partial_dependence(fit, :colour)
pd_size = partial_dependence(fit, :size)
p1 = plot(fit; kind = :partial_dependence, variable = :colour, ylabel = "partial dependence",
    title = "colour")
p2 = plot(fit; kind = :partial_dependence, variable = :size, title = "size")
plot(p1, p2; layout = (1, 2), size = (800, 330))
```

![](06_categorical_and_missing_files/figure-commonmark/cell-13-output-1.svg)

``` julia
green = pd_colour.mean[findfirst(==("green"), pd_colour.grid)]
DataFrame(level = pd_colour.grid, relative_to_green = round.(pd_colour.mean .- green; digits = 2),
    truth = [l == "red" ? 1.5 : l == "blue" ? -1.0 : 0.0 for l in pd_colour.grid])
```

<div><div style = "float: left;"><span>3×3 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | level  | relative_to_green |   truth |
|----:|:-------|------------------:|--------:|
|     | String |           Float64 | Float64 |
|   1 | blue   |             -1.07 |    -1.0 |
|   2 | green  |               0.0 |     0.0 |
|   3 | red    |              1.38 |     1.5 |

</div>

Variable inclusion counts a factor once, summing over its columns,
unless `by = :column` is asked for. $z$ enters $f$ nowhere, yet the
trees split on it about as often as on the size, which does: split
counts measure use, not importance, and the colour’s count is the sum
over its three columns.

``` julia
inclusion = variable_inclusion(fit)
DataFrame(variable = inclusion.names, mean_proportion = round.(inclusion.mean_proportion; digits = 3))
```

<div><div style = "float: left;"><span>5×2 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | variable | mean_proportion |
|----:|:---------|----------------:|
|     | String   |         Float64 |
|   1 | x        |           0.175 |
|   2 | colour   |            0.34 |
|   3 | size     |           0.128 |
|   4 | w        |           0.239 |
|   5 | z        |           0.117 |

</div>

## Levels not seen in training

A level that the training rows did not contain is an error by default,
because the trees have no information about it:

``` julia
new_row = DataFrame(x = [0.5], colour = ["purple"], size = ["M"], w = [0.5], z = [0.5])
try
    predict(fit, new_row)
catch err
    println(sprint(showerror, err))
end
```

    ArgumentError: column colour has the level "purple" at row 1, which was not seen in training (levels ["blue", "green", "red"]); fit with unseen_levels = :other to map unseen levels to an OTHER level

With `unseen_levels = :other`, such a level is coded as zero in every
colour indicator. Its prediction is what the trees give a row that is in
none of the training colours; it is not learned from any purple row.

``` julia
other = bart(predictors, train.y; missing_values = :indicator, unseen_levels = :other,
    ordered = [:size => ["S", "M", "L"]], nburn = 1000, nsave = 1000, seed = 1)
credible_interval(other, new_row)
```

    (lower = [0.6167146028978722], upper = [3.4094388803476394])

## Missing values in a column that had none

Under the indicator strategy a column without missing values in training
has no indicator, so a missing value there at prediction is an error
rather than a silent imputation:

``` julia
try
    predict(fit, DataFrame(x = [missing], colour = ["red"], size = ["M"], w = [0.5], z = [0.5]))
catch err
    println(sprint(showerror, err))
end
```

    ArgumentError: column x has a missing value at row 1, but the column had no missing value in training, so the fit has no indicator for it (missing_values = :indicator)

## Summary

Categorical and missing columns are handled by a train-fitted map that
is stored in the fit and applied unchanged to new tables. Dummy coding,
ordered codes, imputation and indicators are explicit options, recorded
in the model fingerprint; nothing is chosen silently. The companion in
`R/` fits the same data with the R package dbarts, whose data-frame
interface dummy codes factors, with the imputation and indicator built
by hand because dbarts does not accept missing predictors.
