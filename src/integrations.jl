# Entry points whose methods live in package extensions (ext/). The core
# declares them so that they can be documented and exported, and so that a
# call without the extension loaded raises an error saying which package to
# load instead of a `MethodError`.

# ─── MLJ ────────────────────────────────────────────────────────────────────
# The model types are defined in the MLJModelInterface extension, which
# registers them here when it loads. They cannot be bindings of this module,
# because an extension cannot add bindings to its parent; MLJ finds them
# through the load path `BayesianAdditiveRegressionTrees._mlj_model_type(:Name)`.

const _MLJ_MODEL_TYPES = Dict{Symbol, Type}()

function _mlj_model_type(name::Symbol)
    haskey(_MLJ_MODEL_TYPES, name) || throw(
        ArgumentError(
            "the MLJ model $name needs the MLJModelInterface package: run " *
                "`using MLJModelInterface` (or `using MLJ`) first"
        )
    )
    return _MLJ_MODEL_TYPES[name]
end

"""
    BARTRegressor(; ntrees = 200, k = 2.0, nu = 3.0, calibration_q = 0.9,
                  alpha = 0.95, beta = 2.0, nburn = 1000, nsave = 1000,
                  nthin = 1, nchains = 1, seed = nothing,
                  missing_values = :error, impute = :median,
                  unseen_levels = :error)

An MLJ model for Gaussian BART regression: a deterministic regressor whose
prediction is the posterior mean of the regression function. It needs the
MLJModelInterface package (`using MLJ` loads it); the model type is defined
in the package's MLJModelInterface extension and this function constructs
it. The hyperparameters are keywords of [`bart`](@ref) with the same
meaning; `missing_values`, `impute` and `unseen_levels` are those of
[`PredictorMap`](@ref).

`fit` takes any Tables.jl table of features, with numeric (`Continuous`,
`Count`), unordered (`Multiclass`) and ordered (`OrderedFactor`) columns and,
with `missing_values` other than `:error`, missing values; the target is a
vector of reals. The fitted parameters are `(; fit)`, the [`BARTFit`](@ref),
and the report holds the acceptance rates and the noise calibration.
Training is unseeded unless `seed` is set. For classification see
[`BARTClassifier`](@ref).

# Example

```julia
using MLJ, BayesianAdditiveRegressionTrees
model = BARTRegressor(ntrees = 50, nburn = 200, nsave = 200, seed = 1)
mach = machine(model, X, y)   # X a table, y a vector
fit!(mach)
predict(mach, Xnew)
```
"""
BARTRegressor(; kwargs...) = _mlj_model_type(:BARTRegressor)(; kwargs...)

"""
    BARTClassifier(; link = :probit, construction = :sequential, ntrees = 50,
                   k = 2.0, alpha = 0.95, beta = 2.0, nburn = 1000, nsave = 1000,
                   nthin = 1, nchains = 1, seed = nothing,
                   missing_values = :error, impute = :median,
                   unseen_levels = :error)

An MLJ model for BART classification: a probabilistic classifier whose
prediction for each row is a `UnivariateFinite` distribution over the
target's classes, with the posterior means of the class probabilities. It
needs the MLJModelInterface package (`using MLJ` loads it), like
[`BARTRegressor`](@ref).

- Two classes: one binary fit of the second class of the target's pool
  against the first, with [`ProbitOutcome`](@ref) (`link = :probit`) or
  [`LogitOutcome`](@ref) (`link = :logit`) and their default offsets.
- More classes: [`bart_multinomial`](@ref) with `link` and `construction`
  (`:sequential`, R BART's `mbart`, or `:one_vs_rest`, `mbart2`), the classes
  taken in the order of the pool.

Every class of the target's pool must occur in the training rows; otherwise
`fit` raises an error naming the absent classes. The target is a vector of
`Multiclass` or `OrderedFactor` values; the features are as for
[`BARTRegressor`](@ref), encoded by a [`PredictorMap`](@ref) fitted on the
training table. The fitted parameters are `(; fit, preprocessing)`: the
[`BARTFit`](@ref) or [`MultinomialFit`](@ref), which take encoded matrices
([`encode_predictors`](@ref)), and the map. The report holds the realized
seed and the number of classes. Training is unseeded unless `seed` is set.

# Example

```julia
using MLJ, BayesianAdditiveRegressionTrees
model = BARTClassifier(link = :logit, nburn = 200, nsave = 200, seed = 1)
mach = machine(model, X, y)   # X a table, y a categorical vector
fit!(mach)
predict(mach, Xnew)           # UnivariateFinite distributions
predict_mode(mach, Xnew)      # the most probable class
```
"""
BARTClassifier(; kwargs...) = _mlj_model_type(:BARTClassifier)(; kwargs...)

"""
    MIARegressor(; ntrees = 50, k = 2.0, nu = 3.0, calibration_q = 0.9,
                 alpha = 0.95, beta = 2.0, nburn = 250, nsave = 1000, nthin = 1,
                 nchains = 1, seed = nothing, missing_indicators = false,
                 impute_mean = false, impute_forest = false,
                 interaction_constraints = nothing)

An MLJ model for the missing-data model [`bart_mia`](@ref) (bartMachine's
regression model): a deterministic regressor whose prediction is the
posterior mean. It needs the MLJModelInterface package (`using MLJ` loads
it), like [`BARTRegressor`](@ref). The hyperparameters are keywords of
[`bart_mia`](@ref) with the same meaning and defaults; `impute_forest` also
needs `import DecisionTree`.

`fit` takes a Tables.jl table of numeric (`Continuous`, `Count`) columns,
which may hold `missing` values (routed by the rules, imputed, or both, as
the hyperparameters say); the target is a vector of reals. Prediction takes
a table with the same columns in the same order. The fitted parameters are
`(; fit)`, the [`MIAFit`](@ref); the report holds the acceptance rates, the
model-matrix column names and the realized seed. Training is unseeded unless
`seed` is set.

# Example

```julia
using MLJ, BayesianAdditiveRegressionTrees
model = MIARegressor(ntrees = 20, nsave = 200, seed = 1, missing_indicators = true)
mach = machine(model, X, y)   # X a table with missing values, y a vector
fit!(mach)
predict(mach, Xnew)
```
"""
MIARegressor(; kwargs...) = _mlj_model_type(:MIARegressor)(; kwargs...)
