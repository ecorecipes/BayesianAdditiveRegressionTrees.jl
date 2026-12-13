# The StochTree 0.4.5 reference profile: its type and its model conventions.
#
# PORTED FILE. The defaults and the calibration below are translated from
#
#   StochTree, https://github.com/StochasticTree/stochtree
#   tag v0.4.5, commit 1c289728d3410b6c97f2991a9c8e3a4b6ae3325b
#   files R/bart.R (function `bart`, continuous outcome with identity link)
#   and src/R_utils.cpp (`mean_cpp`, `var_cpp`, `sd_cpp`)
#   Copyright (c) 2023-2025 stochtree authors, MIT License
#
# The upstream notice is reproduced in THIRD_PARTY_NOTICES.md and the
# provenance record is design note provenance/stochtree-gaussian-mcmc-port.

"""
    Compat.StochTree(version = v"0.4.5"; math = JuliaMath())

The reference profile for StochTree's Gaussian BART: constant leaves,
numeric predictors, one chain, MCMC sweeps optionally preceded by
grow-from-root sweeps (milestone M7), no variance forest, no random effects
and no leaf regression. Only release `0.4.5` is supported; any other version
is an error.

`math` is the [`MathProvider`](@ref) the kernels call `log` and `pow`
through: [`JuliaMath`](@ref) (the default), [`SystemLibm`](@ref) (the C
library of the running system, which is what an engine built on the same
system calls) or a [`ReplayMath`](@ref).

A profile makes a parity claim, checked against the engine's fixtures in
the test suite; it reproduces the engine's
defects too, which [`divergences`](@ref) lists. It is not a recommended way
to fit a model.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> profile = BayesianAdditiveRegressionTrees.Compat.StochTree(v"0.4.5");

julia> BayesianAdditiveRegressionTrees.Compat.profile_id(profile)
"stochtree-0.4.5-gaussian-mcmc"
```
"""
struct StochTree{M <: MathProvider} <: AbstractProfile
    version::VersionNumber
    math::M
    function StochTree(version::VersionNumber = v"0.4.5"; math::MathProvider = JuliaMath())
        version == v"0.4.5" || throw(
            ArgumentError(
                "Compat.StochTree reproduces release 0.4.5 only, got $(repr(version))"
            )
        )
        return new{typeof(math)}(version, math)
    end
end

profile_id(::StochTree) = "stochtree-0.4.5-gaussian-mcmc"
engine_version(profile::StochTree) = profile.version
math_provider(profile::StochTree) = profile.math

"The upstream commit the StochTree profile was ported from (tag `v0.4.5`)."
const STOCHTREE_COMMIT = "1c289728d3410b6c97f2991a9c8e3a4b6ae3325b"

"""
    StochTreeConfig(; kwargs...)

The options of StochTree's `bart()` that the profile covers, with the
engine's defaults.

# Arguments

- `num_trees = 200`, `alpha = 0.95`, `beta = 2.0`: the ensemble size and the
  depth prior `alpha * (1 + depth)^(-beta)`.
- `min_samples_leaf = 5`, `max_depth = 10`: the leaf-size and depth limits
  (`max_depth = -1` means none).
- `standardize = true`: centre and scale the response before sampling.
- `sample_sigma2_global = true`, `sigma2_global_shape = 0.0`,
  `sigma2_global_scale = 0.0`: the inverse-gamma update of the error
  variance.
- `sample_sigma2_leaf = true`, `sigma2_leaf_shape = 3.0`: the inverse-gamma
  update of the leaf scale. Its scale and both starting values are
  calibrated from the response; see [`stochtree_calibrate`](@ref).
- `variable_weights = nothing`: split-variable weights; `nothing` means
  `1 / p` each, which is what `bart()` passes.

The engine's own default for `num_gfr` is 5 grow-from-root sweeps; the
profile's `Compat.sample` takes `num_gfr` (default 0) and the options of
those sweeps, [`StochTreeGFRConfig`](@ref), separately.
"""
struct StochTreeConfig
    num_trees::Int
    alpha::Float64
    beta::Float64
    min_samples_leaf::Int
    max_depth::Int
    standardize::Bool
    sample_sigma2_global::Bool
    sigma2_global_shape::Float64
    sigma2_global_scale::Float64
    sample_sigma2_leaf::Bool
    sigma2_leaf_shape::Float64
    variable_weights::Union{Nothing, Vector{Float64}}
end

function StochTreeConfig(;
        num_trees::Integer = 200, alpha::Real = 0.95, beta::Real = 2.0,
        min_samples_leaf::Integer = 5, max_depth::Integer = 10, standardize::Bool = true,
        sample_sigma2_global::Bool = true, sigma2_global_shape::Real = 0.0,
        sigma2_global_scale::Real = 0.0, sample_sigma2_leaf::Bool = true,
        sigma2_leaf_shape::Real = 3.0, variable_weights = nothing
    )
    num_trees >= 1 || throw(ArgumentError("num_trees must be at least 1, got $num_trees"))
    (0 < alpha < 1) || throw(ArgumentError("alpha must satisfy 0 < alpha < 1, got $alpha"))
    (isfinite(beta) && beta >= 0) ||
        throw(ArgumentError("beta must be finite and nonnegative, got $beta"))
    min_samples_leaf >= 1 ||
        throw(ArgumentError("min_samples_leaf must be at least 1, got $min_samples_leaf"))
    (max_depth == -1 || max_depth >= 1) ||
        throw(ArgumentError("max_depth must be -1 (no limit) or at least 1, got $max_depth"))
    (isfinite(sigma2_global_shape) && sigma2_global_shape >= 0) || throw(
        ArgumentError(
            "sigma2_global_shape must be finite and nonnegative, got $sigma2_global_shape"
        )
    )
    (isfinite(sigma2_global_scale) && sigma2_global_scale >= 0) || throw(
        ArgumentError(
            "sigma2_global_scale must be finite and nonnegative, got $sigma2_global_scale"
        )
    )
    (isfinite(sigma2_leaf_shape) && sigma2_leaf_shape > 0) || throw(
        ArgumentError(
            "sigma2_leaf_shape must be finite and positive, got $sigma2_leaf_shape"
        )
    )
    weights = variable_weights === nothing ? nothing : collect(Float64, variable_weights)
    if weights !== nothing
        (all(w -> isfinite(w) && w >= 0, weights) && any(>(0), weights)) || throw(
            ArgumentError(
                "variable_weights must be finite and nonnegative with a positive entry, " *
                    "got $(repr(weights))"
            )
        )
    end
    return StochTreeConfig(
        Int(num_trees), Float64(alpha), Float64(beta),
        Int(min_samples_leaf), Int(max_depth), standardize, sample_sigma2_global,
        Float64(sigma2_global_shape), Float64(sigma2_global_scale), sample_sigma2_leaf,
        Float64(sigma2_leaf_shape), weights
    )
end

"""
    StochTreeCalibration

What [`stochtree_calibrate`](@ref) returns: `outcome_mean` and
`outcome_scale` (0 and 1 without standardization), the standardized response
`resid`, the starting forest mean `init_value` (the mean of `resid`, which is
rounding noise after standardization), the starting error variance
`sigma2_init`, the starting leaf scale `sigma2_leaf_init`, and the leaf-scale
prior `a_leaf` and `b_leaf`.
"""
struct StochTreeCalibration
    outcome_mean::Float64
    outcome_scale::Float64
    resid::Vector{Float64}
    init_value::Float64
    sigma2_init::Float64
    sigma2_leaf_init::Float64
    a_leaf::Float64
    b_leaf::Float64
end

# `mean_cpp` and `var_cpp` of src/R_utils.cpp: plain left-to-right loops.
_stochtree_mean(x::AbstractVector{Float64}) = strict_sum(x) / length(x)

function _stochtree_var(x::AbstractVector{Float64})
    mean = _stochtree_mean(x)
    total = 0.0
    for i in eachindex(x)
        total += (x[i] - mean) * (x[i] - mean)
    end
    return total / (length(x) - 1)
end

"""
    stochtree_calibrate(profile::StochTree, config, y)

The response scaling and prior calibration of `bart()` for a continuous
outcome, as a [`StochTreeCalibration`](@ref). With `standardize` the response
becomes `(y - mean(y)) / sd(y)` with the `n - 1` standard deviation; the
error variance starts at the sample variance `v` of that, the leaf scale at
`2v / num_trees`, and the leaf-scale prior is inverse-gamma with shape
`sigma2_leaf_shape` and scale `v / (2 num_trees)`.
"""
function stochtree_calibrate(::StochTree, config::StochTreeConfig, y::AbstractVector{<:Real})
    length(y) >= 2 || throw(ArgumentError("y must have at least 2 elements, got $(length(y))"))
    all(isfinite, y) || throw(ArgumentError("y must be finite"))
    yv = collect(Float64, y)
    outcome_mean = config.standardize ? _stochtree_mean(yv) : 0.0
    outcome_scale = config.standardize ? sqrt(_stochtree_var(yv)) : 1.0
    resid = Vector{Float64}(undef, length(yv))
    for i in eachindex(yv)
        resid[i] = (yv[i] - outcome_mean) / outcome_scale
    end
    init_value = _stochtree_mean(resid)
    variance = _stochtree_var(resid)
    sigma2_init = 1.0 * variance
    b_leaf = variance / (2 * config.num_trees)
    sigma2_leaf_init = 2 * variance / config.num_trees
    return StochTreeCalibration(
        outcome_mean, outcome_scale, resid, init_value, sigma2_init,
        sigma2_leaf_init, config.sigma2_leaf_shape, b_leaf
    )
end
