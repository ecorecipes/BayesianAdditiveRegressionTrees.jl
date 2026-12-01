# Predictors

This page covers what happens to predictors before the sampler sees them:
table input, categorical predictors, missing values and cutpoint grids. The
sampler itself works on a numeric matrix binned on fixed cutpoint grids
([The BART Model](model.md)); everything here produces that matrix, and is
recorded in the fit so that new data are prepared exactly as the training
data were.

## Matrices and tables

[`bart`](@ref) accepts a real matrix with observations in rows, or any
[Tables.jl](https://github.com/JuliaData/Tables.jl) table (a `DataFrame`, a
named tuple of vectors, a CSV file, ...). With a table every column is a
predictor, so select the columns first. A table of numeric columns gives the
same model as the matrix of its columns, with the same
[`model_fingerprint`](@ref); the only difference is that the column names
are carried into the fit as feature names.

```@example predictors
using BayesianAdditiveRegressionTrees
using Random

rng = Xoshiro(1)
n = 200
x = rand(rng, n)
colour = rand(rng, ["red", "green", "blue"], n)
size_class = rand(rng, ["S", "M", "L"], n)
y = sin.(2pi .* x) .+ (colour .== "red") .+ 0.5 .* (size_class .== "L") .+
    0.2 .* randn(rng, n)

table = (x = x, colour = colour, size = size_class)
fit = bart(table, y; ordered = [:size => ["S", "M", "L"]],
           ntrees = 50, nburn = 300, nsave = 300, seed = 1)
fit.data.feature_names
```

Prediction takes a table with the same columns, in any order; extra columns
are ignored and a missing one is an error.

```@example predictors
predict(fit, (size = ["S", "L"], colour = ["red", "blue"], x = [0.25, 0.25]))
```

## The preprocessing map

A table is turned into the model matrix by a [`PredictorMap`](@ref), fitted
on the training rows only and stored in the fit as
`fit.data.preprocessing`. It records the kind of each input variable, its
training levels, the model columns derived from it and its imputation
values. [`encode_predictors`](@ref) applies it to any table, and every
prediction function applies it to a table it is given. Nothing is refitted
on new data: a level, an imputation value or an indicator column is the one
of the training table.

```@example predictors
map = fit.data.preprocessing
[(v.name, v.kind, v.levels, collect(v.columns)) for v in map.variables]
```

When the map encodes a categorical or missing value, it enters the model
fingerprint: through the feature digest (`features_sha256`), which hashes
the variables, levels, imputation values and model columns, and through the
configuration fields `categorical_predictors` and `missing_predictors`. The
training percentiles the map keeps for display do not enter it.

```@example predictors
fit.model.categorical_predictors, fit.model.missing_predictors
```

## Categorical predictors

A column of strings, symbols, characters or `Bool`, a `CategoricalArray`
(with the CategoricalArrays extension), or a real column named in
`categorical`, is an **unordered** categorical. It is dummy coded:

| Levels | Model columns |
| :---- | :---- |
| 2 | one indicator, for the second level (`name[level2]`) |
| 1, or more than 2 | one indicator per level (`name[level]`) |

Levels are the sorted distinct training values (the declared levels of a
`CategoricalArray`, used or not; `false` then `true` for `Bool`) and are
matched by their string representation. A tree splits an indicator at 0.5,
so one split separates any single level from all the others. This is the
convention the manuals of R's dbarts and BART packages describe for their
model-matrix builders; it differs from regression contrasts, which drop a
reference level.

A column named in `ordered`, with its levels in order, or an ordered
`CategoricalArray`, is an **ordered** categorical: one model column holding
the integer code `1, ..., K` of the level, so that every split respects the
order.

A level at prediction that was not seen in training is an error, by
default. With `unseen_levels = :other` an unordered variable maps it to an
implicit OTHER level, zero in every indicator (a two-level variable then gets
two indicators, so that OTHER differs from both levels). The prediction for
OTHER is whatever the trees give rows that are in none of the training
levels; it is not an estimate learned from data, because no training row had
that level. An unseen level of an ordered variable is always an error.

```@example predictors
other = bart(table, y; unseen_levels = :other, ntrees = 50, nburn = 300,
             nsave = 300, seed = 1)
predict(other, (x = [0.25], colour = ["purple"], size = ["M"]))
```

### Groups

The model columns derived from one input variable form a group.
[`predictor_groups`](@ref) returns the input variable of each model column;
[`variable_inclusion`](@ref) uses it to report a factor as one variable, and
a split prior that shares one variable's mass across its columns can use it
too.

```@example predictors
predictor_groups(fit)
```

## Missing values

A `missing` in a predictor is an error unless `missing_values` names a
strategy. The choice is recorded in the fit and in the model fingerprint.

| `missing_values` | Effect |
| :---- | :---- |
| `:error` (default) | Reject the table. |
| `:impute` | Replace a missing value with a statistic of the training rows: the median (or, with `impute = :mean`, the mean) of a numeric variable, the lower median code of an ordered variable, the most frequent level of an unordered variable. Every variable gets an imputation value, so a missing value at prediction is imputed even in a column that had none in training. |
| `:indicator` | For each variable with a missing value in the training rows, add an indicator column `name[missing]` that is 1 where the value was missing; a numeric or ordered variable also receives its imputation value there, and for an unordered variable the indicator is a level of its own. A missing value at prediction in a variable that had none in training is an error. |

Imputation does not model the uncertainty of the missing value: the
imputed rows are treated as if they had been observed at the imputed value.
The indicator strategy lets the trees treat missingness as information,
which is appropriate when values are missing for a reason related to the
response; it is not a model of the missing-data mechanism either. Neither
strategy is the missing-data handling of BARTm (Kapelner and Bleich 2015),
which routes missing values inside each split and is planned for a later
milestone.

```@example predictors
w = [rand(rng) < 0.15 ? missing : v for v in x]
with_missing = (x = w, colour = colour)
fit_missing = bart(with_missing, y; missing_values = :indicator, ntrees = 50,
                   nburn = 300, nsave = 300, seed = 1)
fit_missing.data.feature_names
```

A matrix cannot carry these options; wrap it with `Tables.table` to give its
columns names and pass it as a table. A matrix with `missing` or `NaN`
entries can instead be fitted with `bart(X, y; missing_values = :hotdeck)`,
R BART's hot deck, once per chain (see [`bart`](@ref)).

## Cutpoint grids

Each model column has a fixed grid of cutpoints; a rule sends `x <= c` to
the left. The grid is chosen with the `cutpoints` keyword of
[`bart`](@ref) or [`BARTData`](@ref):

| `cutpoints` | Grid | Recorded as |
| :---- | :---- | :---- |
| `nothing` or [`MidpointGrid`](@ref)`()` | the midpoint between each pair of adjacent distinct training values | `:training_midpoints` |
| [`QuantileGrid`](@ref)`(m)` | at most `m` of those midpoints, chosen at evenly spaced ranks of the training values | `:training_quantiles` |
| [`UniformGrid`](@ref)`(m)` | at most `m` cutpoints evenly spaced over the training range | `:training_uniform` |
| a vector of vectors | one strictly increasing grid per model column, supplied by the caller | `:supplied_grid` |

The two capped rules fall back to the midpoint grid when a column has no
more than `m` midpoints, so a dummy or a short ordered code keeps its
natural grid. The grid, and with it the rule and the cap, enters the model
fingerprint through the cutpoint digest. A coarser grid is a different
model: fewer rules, and a regression function that can change only at the
cutpoints.

```@example predictors
Xm = hcat(x, rand(rng, n))
[length(bart(Xm, y; cutpoints = rule, ntrees = 10, nburn = 10, nsave = 10,
             seed = 1).data.cutpoints[1]) for rule in (nothing, QuantileGrid(20), UniformGrid(20))]
```

A uniform grid follows the convention the R packages BART and dbarts
describe for their `numcut` argument; their exact grids differ in detail and
are not reproduced here.

## API

```@docs
PredictorMap
PredictorVariable
encode_predictors
predictor_groups
MidpointGrid
QuantileGrid
UniformGrid
bart(::Any, ::Any)
```
