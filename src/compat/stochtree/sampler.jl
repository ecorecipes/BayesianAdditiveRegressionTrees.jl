# The sweep of StochTree 0.4.5's Gaussian BART by pure MCMC and the loop
# around it.
#
# PORTED FILE. Translated from
#
#   StochTree, https://github.com/StochasticTree/stochtree
#   tag v0.4.5, commit 1c289728d3410b6c97f2991a9c8e3a4b6ae3325b
#   files R/bart.R (the MCMC loop of `bart` for one chain with `num_gfr = 0`),
#   src/sampler.cpp (`sample_mcmc_one_iteration_cpp`,
#   `sample_sigma2_one_iteration_cpp`, `sample_tau_one_iteration_cpp`),
#   src/forest.cpp (`initialize_forest_model_active_forest_cpp`) and
#   include/stochtree/tree_sampler.h (`MCMCSampleOneIter`,
#   `UpdateResidualEntireForest`)
#   Copyright (c) 2023-2025 stochtree authors, MIT License
#
# The upstream notice is reproduced in THIRD_PARTY_NOTICES.md and the
# provenance record is lab/wiki/provenance/stochtree-gaussian-mcmc-port.md.

"""
    StochTreeState

The state of the StochTree profile's sampler on the standardized scale: the
predictors `X`, the `residual` (the standardized response minus the forest),
the `trees`, each tree's prediction per observation (`tree_prediction`, one
column per tree), the engine's running sum of those (`forest_prediction`),
the error variance `sigma2` and the leaf scale `tau`.

`forest_prediction` is updated by adding differences, as the engine does, so
it is not bit for bit the sum of the columns of `tree_prediction`. The
engine returns it as the fitted values, which is why it is kept.
"""
mutable struct StochTreeState
    const X::Matrix{Float64}
    const residual::Vector{Float64}
    const trees::Vector{StochTreeTree}
    const tree_prediction::Matrix{Float64}
    const forest_prediction::Vector{Float64}
    const weights::Vector{Float64}
    sigma2::Float64
    tau::Float64
end

"""
    stochtree_initial_residual!(residual, leaf_value, num_trees)

The engine's adjustment of the residual for the starting forest, in place.
Every tree starts as a root with value `leaf_value`, so the intended
adjustment is to subtract `num_trees * leaf_value` from every element. The
engine's loop does not reset its two accumulators between trees or between
observations, so what it subtracts from observation `i` (one-based) is the
sum of `k * leaf_value` for `k` from 1 to `i * num_trees`, built by repeated
addition. After standardization `leaf_value` is rounding noise and so is the
error; without standardization it is not. See the divergence register.
"""
function stochtree_initial_residual!(residual::Vector{Float64}, leaf_value::Float64,
    num_trees::Integer)
    tree_sum = 0.0
    total = 0.0
    for i in eachindex(residual)
        for _ in 1:num_trees
            tree_sum += leaf_value
            total += tree_sum
        end
        residual[i] = residual[i] - total
    end
    return residual
end

"""
    stochtree_initial_state(profile, config, calibration, X)

The sampler state after the engine's initialization: root-only trees with
value `init_value / num_trees`, the residual as
[`stochtree_initial_residual!`](@ref) leaves it, the predictions recomputed
from the trees, and the starting variances of the calibration.
"""
function stochtree_initial_state(::StochTree, config::StochTreeConfig,
    calibration::StochTreeCalibration, X::AbstractMatrix{<:Real})
    n, p = size(X)
    n == length(calibration.resid) || throw(ArgumentError(
        "X has $n rows but the response has $(length(calibration.resid)) elements"))
    p >= 1 || throw(ArgumentError("X must have at least one column"))
    weights = config.variable_weights === nothing ? fill(1 / p, p) :
              copy(config.variable_weights)
    length(weights) == p || throw(ArgumentError(
        "variable_weights has $(length(weights)) entries for $p predictors"))
    m = config.num_trees
    leaf_value = calibration.init_value / Float64(m)
    residual = copy(calibration.resid)
    stochtree_initial_residual!(residual, leaf_value, m)
    trees = StochTreeTree[StochTreeTree(n) for _ in 1:m]
    for t in trees
        t.tree.value[ROOT_NODE] = leaf_value
    end
    tree_prediction = fill(leaf_value, n, m)
    forest_prediction = Vector{Float64}(undef, n)
    for i in 1:n
        total = 0.0
        for _ in 1:m
            total += leaf_value
        end
        forest_prediction[i] = total
    end
    return StochTreeState(collect(Float64, X), residual, trees, tree_prediction,
        forest_prediction, weights, calibration.sigma2_init, calibration.sigma2_leaf_init)
end

"""
    StochTreeSweepTrace

What one sweep did: the [`StochTreeTreeTrace`](@ref) of every tree, and the
shape and scale of the two inverse-gamma conditionals (`NaN` for one that is
not sampled).
"""
struct StochTreeSweepTrace
    trees::Vector{StochTreeTreeTrace}
    sigma2_shape::Float64
    sigma2_scale::Float64
    tau_shape::Float64
    tau_scale::Float64
end

"""
    stochtree_tree_sweep!(profile, config, state, source)

The tree part of a sweep: [`stochtree_tree_update!`](@ref) for every tree in
turn, all under the error variance and leaf scale the state holds. Returns
the vector of [`StochTreeTreeTrace`](@ref).
"""
function stochtree_tree_sweep!(profile::StochTree, config::StochTreeConfig,
    state::StochTreeState, source::VariateSource)
    sigma2, tau = state.sigma2, state.tau
    traces = Vector{StochTreeTreeTrace}(undef, length(state.trees))
    for j in eachindex(state.trees)
        traces[j] = stochtree_tree_update!(profile, config, state.trees[j], state.X,
            state.residual, view(state.tree_prediction, :, j), state.forest_prediction,
            state.weights, sigma2, tau, source)
    end
    return traces
end

"""
    stochtree_variance_updates!(profile, config, calibration, state, source)

The end of a sweep: the error variance from the residual, then the leaf
scale from the leaves, each an inverse-gamma draw and each only if the
configuration samples it. Returns the shapes and scales of the two
conditionals as `(sigma2_shape, sigma2_scale, tau_shape, tau_scale)`, `NaN`
for one that is not sampled.
"""
function stochtree_variance_updates!(::StochTree, config::StochTreeConfig,
    calibration::StochTreeCalibration, state::StochTreeState, source::VariateSource)
    sigma2_shape = sigma2_scale = tau_shape = tau_scale = NaN
    if config.sample_sigma2_global
        sigma2_shape, sigma2_scale = stochtree_global_variance_parameters(state.residual,
            config.sigma2_global_shape, config.sigma2_global_scale)
        state.sigma2 = stochtree_inverse_gamma(source, sigma2_shape, sigma2_scale)
    end
    if config.sample_sigma2_leaf
        tau_shape, tau_scale, _, _ = stochtree_leaf_scale_parameters(
            (_leaf_values(t) for t in state.trees), calibration.a_leaf, calibration.b_leaf)
        state.tau = stochtree_inverse_gamma(source, tau_shape, tau_scale)
    end
    return (sigma2_shape, sigma2_scale, tau_shape, tau_scale)
end

"""
    stochtree_sweep!(profile, config, calibration, state, source)

One sweep of the sampler, in the engine's order:
[`stochtree_tree_sweep!`](@ref), then
[`stochtree_variance_updates!`](@ref). Returns a
[`StochTreeSweepTrace`](@ref).

The engine builds a new leaf model for every sweep, which discards the
normal variate its polar method had in hand; the sweep says so to the source
with [`begin_block!`](@ref).
"""
function stochtree_sweep!(profile::StochTree, config::StochTreeConfig,
    calibration::StochTreeCalibration, state::StochTreeState, source::VariateSource)
    begin_block!(source)
    traces = stochtree_tree_sweep!(profile, config, state, source)
    return StochTreeSweepTrace(traces,
        stochtree_variance_updates!(profile, config, calibration, state, source)...)
end

"""
    StochTreeChain

The result of [`sample`](@ref) for the StochTree profile.

- `calibration`, `state`: the calibration and the final state.
- `num_gfr`: the number of grow-from-root sweeps that came first (zero for
  a run of pure MCMC). Every per-sweep record below covers those sweeps
  first, as `bart(..., general_params = list(keep_gfr = TRUE))` returns
  them, and then the MCMC sweeps.
- `sigma2`, `sigma2_leaf`: per sweep, the error variance in the units of the
  response (the standardized value times the squared outcome scale) and the
  leaf scale on the standardized scale, as `bart()` returns them. A quantity
  that is not sampled keeps its starting value.
- `y_hat`: fitted values per sweep in the units of the response, one column
  per sweep.
- `traces`: one [`StochTreeSweepTrace`](@ref) per MCMC sweep.
- `gfr_traces`: one [`StochTreeGFRSweepTrace`](@ref) per grow-from-root
  sweep.
"""
struct StochTreeChain
    calibration::StochTreeCalibration
    state::StochTreeState
    sigma2::Vector{Float64}
    sigma2_leaf::Vector{Float64}
    y_hat::Matrix{Float64}
    traces::Vector{StochTreeSweepTrace}
    num_gfr::Int
    gfr_traces::Vector{StochTreeGFRSweepTrace}
end

"""
    Compat.sample(profile::StochTree, X, y; num_mcmc, source, config = StochTreeConfig(),
                  num_gfr = 0, gfr = StochTreeGFRConfig(), callback = nothing)

Run the StochTree 0.4.5 Gaussian sampler from the engine's starting state and
return a [`StochTreeChain`](@ref): `num_gfr` grow-from-root sweeps
([`stochtree_gfr_sweep!`](@ref)), then, from the last of them
([`stochtree_warm_start!`](@ref)), `num_mcmc` MCMC sweeps. This is
`bart(X_train = X, y_train = y, num_gfr = ..., num_burnin = 0, num_mcmc = ...)`
of the engine for one chain with `keep_gfr = TRUE`, so that every sweep is
kept; a burn-in is the same transition with its sweeps discarded.
Grow-from-root sweeps are an approximate sampler: the chain samples the
model's posterior only through the MCMC sweeps that follow them.

`source` is the [`VariateSource`](@ref): a
[`StochTreeGenerator`](@ref)`(seed)` reproduces the engine's run for that
`random_seed`, a [`TapeSource`](@ref) replays recorded variates, and an
[`RNGSource`](@ref) gives an ordinary chain. `callback(sweep, state, trace)`,
if given, is called after every sweep.

`X` must be a numeric matrix without missing values; the profile covers no
categorical predictors.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> const C = BayesianAdditiveRegressionTrees.Compat;

julia> X = reshape(collect(0.0:0.125:4.875), 20, 2); y = X[:, 1] .- X[:, 2] ./ 2;

julia> chain = C.sample(C.StochTree(v"0.4.5"), X, y; num_mcmc = 3,
           source = C.StochTreeGenerator(7), config = C.StochTreeConfig(num_trees = 4));

julia> size(chain.y_hat), length(chain.sigma2)
((20, 3), 3)
```
"""
function sample(profile::StochTree, X::AbstractMatrix{<:Real}, y::AbstractVector{<:Real};
    num_mcmc::Integer, source::VariateSource, config::StochTreeConfig = StochTreeConfig(),
    num_gfr::Integer = 0, gfr::StochTreeGFRConfig = StochTreeGFRConfig(), callback = nothing)
    num_mcmc >= 0 || throw(ArgumentError("num_mcmc must be nonnegative, got $num_mcmc"))
    num_gfr >= 0 || throw(ArgumentError("num_gfr must be nonnegative, got $num_gfr"))
    all(isfinite, X) || throw(ArgumentError("X must be finite"))
    calibration = stochtree_calibrate(profile, config, y)
    state = stochtree_initial_state(profile, config, calibration, X)
    n = length(y)
    total = num_gfr + num_mcmc
    sigma2 = Vector{Float64}(undef, total)
    sigma2_leaf = Vector{Float64}(undef, total)
    y_hat = Matrix{Float64}(undef, n, total)
    traces = Vector{StochTreeSweepTrace}(undef, num_mcmc)
    gfr_traces = Vector{StochTreeGFRSweepTrace}(undef, num_gfr)
    scale = calibration.outcome_scale
    function record!(sweep)
        sigma2[sweep] = state.sigma2 * (scale * scale)
        sigma2_leaf[sweep] = state.tau
        for i in 1:n
            y_hat[i, sweep] = state.forest_prediction[i] * scale + calibration.outcome_mean
        end
    end
    if num_gfr > 0
        presort = StochTreePresort(state.X)
        for sweep in 1:num_gfr
            gfr_traces[sweep] = stochtree_gfr_sweep!(profile, config, gfr, calibration, state,
                presort, source)
            record!(sweep)
            callback === nothing || callback(sweep, state, gfr_traces[sweep])
        end
        num_mcmc > 0 && stochtree_warm_start!(state)
    end
    for sweep in 1:num_mcmc
        traces[sweep] = stochtree_sweep!(profile, config, calibration, state, source)
        record!(num_gfr + sweep)
        callback === nothing || callback(num_gfr + sweep, state, traces[sweep])
    end
    return StochTreeChain(calibration, state, sigma2, sigma2_leaf, y_hat, traces, num_gfr,
        gfr_traces)
end
