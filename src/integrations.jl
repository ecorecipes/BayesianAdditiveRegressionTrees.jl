# Entry points whose methods live in package extensions (ext/). The core
# declares them so that they can be documented and exported, and so that a
# call without the extension loaded raises an error saying which package to
# load instead of a `MethodError`.

# ─── MLJ ────────────────────────────────────────────────────────────────────
# The model types are defined in the MLJModelInterface extension, which
# registers them here when it loads. They cannot be bindings of this module,
# because an extension cannot add bindings to its parent; MLJ finds them
# through the load path `BayesianAdditiveRegressionTrees._mlj_model_type(:Name)`.

const _MLJ_MODEL_TYPES = Dict{Symbol,Type}()

function _mlj_model_type(name::Symbol)
    haskey(_MLJ_MODEL_TYPES, name) || throw(ArgumentError(
        "the MLJ model $name needs the MLJModelInterface package: run " *
        "`using MLJModelInterface` (or `using MLJ`) first"))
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
Training is unseeded unless `seed` is set. The interface is structured so
that a classifier can be added with the probit outcome (roadmap M5).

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
