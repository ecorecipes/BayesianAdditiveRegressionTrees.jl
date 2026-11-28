# StatsAPI methods for a fitted model. `predict` and `predict!` are in
# predict.jl.

"""
    fit(BARTFit, X, y; kwargs...) -> BARTFit

The StatsAPI spelling of [`bart`](@ref): `StatsAPI.fit(BARTFit, X, y; kwargs...)`
is `bart(X, y; kwargs...)`. The package extends `StatsAPI.fit` but does not
export the name `fit`, so that `fit = bart(X, y)` stays an ordinary
assignment; call it as `StatsAPI.fit` or through a package that exports it.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.0:0.05:1.95), 40, 1);

julia> y = sin.(3 .* vec(X));

julia> const StatsAPI = BayesianAdditiveRegressionTrees.StatsAPI;

julia> StatsAPI.fit(BARTFit, X, y; ntrees = 5, nburn = 10, nsave = 10, seed = 1) ==
           bart(X, y; ntrees = 5, nburn = 10, nsave = 10, seed = 1)
true
```
"""
StatsAPI.fit(::Type{<:BARTFit}, X, y; kwargs...) = bart(X, y; kwargs...)

"""
    nobs(fit::BARTFit) -> Int

Return the number of training observations.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.0:0.05:1.95), 40, 1);

julia> nobs(bart(X, sin.(3 .* vec(X)); ntrees = 5, nburn = 10, nsave = 10, seed = 1))
40
```
"""
nobs(fit::BARTFit) = length(fit.y)

"""
    response(fit::BARTFit) -> Vector

Return the training response in its original units (a copy).

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.0:0.05:1.95), 40, 1);

julia> y = sin.(3 .* vec(X));

julia> response(bart(X, y; ntrees = 5, nburn = 10, nsave = 10, seed = 1)) == y
true
```
"""
response(fit::BARTFit) = copy(fit.y)

"""
    fitted(fit::BARTFit) -> Vector

Return the posterior mean of the regression function at each training row,
in the original units of the response, pooled over chains and retained
draws. Every fit keeps it, whatever its retention policy; the matching
posterior standard deviation is `fit.fitted_sd`.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.0:0.05:1.95), 40, 1);

julia> fit = bart(X, sin.(3 .* vec(X)); ntrees = 10, nburn = 50, nsave = 50, seed = 1,
           retain = :summary);

julia> length(fitted(fit)), fitted(fit) ≈ predict(fit)
(40, true)
```
"""
fitted(fit::BARTFit) = copy(fit.fitted_mean)

"""
    residuals(fit::BARTFit) -> Vector

Return the training response minus the posterior mean of the regression
function at each training row, `response(fit) .- fitted(fit)`, in original
units.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.0:0.05:1.95), 40, 1);

julia> fit = bart(X, sin.(3 .* vec(X)); ntrees = 10, nburn = 50, nsave = 50, seed = 1);

julia> residuals(fit) == response(fit) .- fitted(fit)
true
```
"""
residuals(fit::BARTFit) = fit.y .- fit.fitted_mean
