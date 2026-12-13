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
# provenance record is design note provenance/stochtree-gaussian-mcmc-port.

"""
    StochTreeState

The state of the StochTree profile's sampler on the standardized scale: the
predictors `X`, the `residual` (the standardized response minus the forest),
the `trees`, each tree's prediction per observation (`tree_prediction`, one
column per tree), the engine's running sum of those (`forest_prediction`),
the error variance `sigma2` and the leaf scale `tau`, and the leaf `model`
([`StochTreeLeafModel`](@ref)). For multivariate leaf regression `tau` is
`NaN`: the prior covariance is the model's and is not sampled.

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
    const model::StochTreeLeafModel
end

StochTreeState(X, residual, trees, tree_prediction, forest_prediction, weights, sigma2, tau) =
    StochTreeState(
    X, residual, trees, tree_prediction, forest_prediction, weights, sigma2,
    tau, StochTreeConstantLeaf()
)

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
function stochtree_initial_residual!(
        residual::Vector{Float64}, leaf_value::Float64,
        num_trees::Integer
    )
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

# The same adjustment for a leaf model with a basis: what the engine
# subtracts from observation i is the running sum, never reset, of the
# running sum of the trees' predictions.
function _stochtree_initial_residual!(
        residual::Vector{Float64}, model::StochTreeLeafModel,
        trees::Vector{StochTreeTree}
    )
    tree_sum = 0.0
    total = 0.0
    for i in eachindex(residual)
        for t in trees
            tree_sum += _stochtree_leaf_prediction(t, model, ROOT_NODE, i)
            total += tree_sum
        end
        residual[i] = residual[i] - total
    end
    return residual
end

"""
    stochtree_initial_state(profile, config, calibration, X; model = StochTreeConstantLeaf())

The sampler state after the engine's initialization: root-only trees with
value `init_value / num_trees` (every coefficient, for leaf regression), the
residual as [`stochtree_initial_residual!`](@ref) leaves it, the predictions
recomputed from the trees, and the starting variances of the calibration.
With a basis the engine fits the starting value by least squares when it
exceeds `1e-5` in magnitude; the profile does not reproduce R's `lm` and
raises an error then (with `standardize = true` the value is rounding noise).
"""
function stochtree_initial_state(
        ::StochTree, config::StochTreeConfig,
        calibration::StochTreeCalibration, X::AbstractMatrix{<:Real};
        model::StochTreeLeafModel = StochTreeConstantLeaf()
    )
    n, p = size(X)
    n == length(calibration.resid) || throw(
        ArgumentError(
            "X has $n rows but the response has $(length(calibration.resid)) elements"
        )
    )
    p >= 1 || throw(ArgumentError("X must have at least one column"))
    weights = config.variable_weights === nothing ? fill(1 / p, p) :
        copy(config.variable_weights)
    length(weights) == p || throw(
        ArgumentError(
            "variable_weights has $(length(weights)) entries for $p predictors"
        )
    )
    m = config.num_trees
    leaf_value = calibration.init_value / Float64(m)
    residual = copy(calibration.resid)
    if model isa StochTreeConstantLeaf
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
        return StochTreeState(
            collect(Float64, X), residual, trees, tree_prediction,
            forest_prediction, weights, calibration.sigma2_init, calibration.sigma2_leaf_init
        )
    end
    size(_stochtree_basis(model), 1) == n || throw(
        ArgumentError(
            "the basis has $(size(_stochtree_basis(model), 1)) rows for $n observations"
        )
    )
    abs(calibration.init_value) > 0.00001 && throw(
        ArgumentError(
            "the starting value of the leaf regression is $(calibration.init_value); the engine " *
                "then fits it with R's lm, which the profile does not reproduce (use standardize = true)"
        )
    )
    trees = StochTreeTree[StochTreeTree(n; leaf_dimension = leaf_dimension(model)) for _ in 1:m]
    foreach(t -> _stochtree_set_root!(t, model, leaf_value), trees)
    _stochtree_initial_residual!(residual, model, trees)
    tree_prediction = Matrix{Float64}(undef, n, m)
    forest_prediction = Vector{Float64}(undef, n)
    for i in 1:n
        total = 0.0
        for j in 1:m
            tree_prediction[i, j] = _stochtree_leaf_prediction(trees[j], model, ROOT_NODE, i)
            total += tree_prediction[i, j]
        end
        forest_prediction[i] = total
    end
    tau = model isa StochTreeMultivariateLeaf ? NaN : calibration.sigma2_leaf_init
    return StochTreeState(
        collect(Float64, X), residual, trees, tree_prediction,
        forest_prediction, weights, calibration.sigma2_init, tau, model
    )
end

_stochtree_basis(model::StochTreeUnivariateLeaf) = reshape(model.basis, :, 1)
_stochtree_basis(model::StochTreeMultivariateLeaf) = model.basis

"""
    stochtree_root_reset!(state)

What `bart()` does to its starting forest before an MCMC chain that has no
grow-from-root sweeps before it (`resetActiveForest`, `set_root_leaves` and
`resetForestModel`): the trees are set to the same root values, and each
residual `r` is replaced, tree by tree, by `(r - new) + old` with `new` and
`old` the same prediction, and the running forest prediction by a fresh sum.
"""
function stochtree_root_reset!(state::StochTreeState)
    n, m = size(state.tree_prediction)
    for i in 1:n
        total = 0.0
        for j in 1:m
            new = _stochtree_leaf_prediction(state.trees[j], state.model, ROOT_NODE, i)
            old = state.tree_prediction[i, j]
            state.residual[i] = (state.residual[i] - new) + old
            state.tree_prediction[i, j] = new
            total += new
        end
        state.forest_prediction[i] = total
    end
    return state
end

"""
    stochtree_leaf_model(config, calibration, basis; eigen_fma = Sys.ARCH === :aarch64)

The [`StochTreeLeafModel`](@ref) `bart()` builds for `leaf_basis_train =
basis`: constant leaves for `nothing`, leaf regression on one column for a
vector or a one-column matrix, multivariate leaf regression with prior
covariance `diag(calibration.sigma2_leaf_init, 2)` for two columns. Basis
values must be finite.
"""
function stochtree_leaf_model(
        config::StochTreeConfig, calibration::StochTreeCalibration,
        basis; eigen_fma::Bool = Sys.ARCH === :aarch64
    )
    basis === nothing && return StochTreeConstantLeaf()
    B = basis isa AbstractVector ? reshape(collect(Float64, basis), :, 1) :
        collect(Float64, basis)
    all(isfinite, B) || throw(ArgumentError("the basis must be finite"))
    size(B, 1) == length(calibration.resid) || throw(
        ArgumentError(
            "the basis has $(size(B, 1)) rows for $(length(calibration.resid)) observations"
        )
    )
    size(B, 2) == 1 && return StochTreeUnivariateLeaf(vec(B))
    config.sample_sigma2_leaf && throw(
        ArgumentError(
            "the engine does not sample the leaf scale of multivariate leaf regression (it " *
                "warns and switches it off); set sample_sigma2_leaf = false"
        )
    )
    k = size(B, 2)
    sigma0 = zeros(k, k)
    for i in 1:k
        sigma0[i, i] = calibration.sigma2_leaf_init
    end
    return StochTreeMultivariateLeaf(B, sigma0; fused = eigen_fma)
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
function stochtree_tree_sweep!(
        profile::StochTree, config::StochTreeConfig,
        state::StochTreeState, source::VariateSource
    )
    sigma2, tau = state.sigma2, state.tau
    traces = Vector{StochTreeTreeTrace}(undef, length(state.trees))
    for j in eachindex(state.trees)
        traces[j] = stochtree_tree_update!(
            profile, config, state.trees[j], state.X,
            state.residual, view(state.tree_prediction, :, j), state.forest_prediction,
            state.weights, sigma2, tau, source; model = state.model
        )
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
function stochtree_variance_updates!(
        ::StochTree, config::StochTreeConfig,
        calibration::StochTreeCalibration, state::StochTreeState, source::VariateSource
    )
    sigma2_shape = sigma2_scale = tau_shape = tau_scale = NaN
    config.sample_sigma2_leaf && state.model isa StochTreeMultivariateLeaf && throw(
        ArgumentError(
            "the engine does not sample the leaf scale of multivariate leaf regression; " *
                "set sample_sigma2_leaf = false"
        )
    )
    if config.sample_sigma2_global
        sigma2_shape, sigma2_scale = stochtree_global_variance_parameters(
            state.residual,
            config.sigma2_global_shape, config.sigma2_global_scale
        )
        state.sigma2 = stochtree_inverse_gamma(source, sigma2_shape, sigma2_scale)
    end
    if config.sample_sigma2_leaf
        tau_shape, tau_scale, _, _ = stochtree_leaf_scale_parameters(
            (_leaf_values(t) for t in state.trees), calibration.a_leaf, calibration.b_leaf
        )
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
function stochtree_sweep!(
        profile::StochTree, config::StochTreeConfig,
        calibration::StochTreeCalibration, state::StochTreeState, source::VariateSource
    )
    begin_block!(source)
    traces = stochtree_tree_sweep!(profile, config, state, source)
    return StochTreeSweepTrace(
        traces,
        stochtree_variance_updates!(profile, config, calibration, state, source)...
    )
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
- `rfx`: the [`StochTreeRandomEffects`](@ref) of the run in its final state,
  or `nothing`; then per sweep `rfx_beta` (components x groups x sweeps, the
  random effects `alpha .* xi` on the standardized scale as the engine stores
  them), `rfx_alpha`, `rfx_xi` and `rfx_sigma` (the diagonal of `Sigma_xi`).
  With random effects `y_hat` includes their prediction, as `bart()`'s
  `y_hat_train` does.
- `variance`: the [`StochTreeVarianceForest`](@ref) in its final state, or
  `nothing`; then `sigma2_x` holds per sweep the conditional variance of every
  observation in the units of the response (`bart()`'s `sigma2_x_hat_train`:
  `exp(g(x)) * sigma2_init * scale^2`), and `variance_traces` the variance
  forest's tree traces per MCMC sweep.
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
    rfx::Union{Nothing, StochTreeRandomEffects}
    rfx_beta::Array{Float64, 3}
    rfx_alpha::Matrix{Float64}
    rfx_xi::Array{Float64, 3}
    rfx_sigma::Matrix{Float64}
    variance::Union{Nothing, StochTreeVarianceForest}
    sigma2_x::Matrix{Float64}
    variance_traces::Vector{Vector{StochTreeTreeTrace}}
end

StochTreeChain(calibration, state, sigma2, sigma2_leaf, y_hat, traces, num_gfr, gfr_traces) =
    StochTreeChain(
    calibration, state, sigma2, sigma2_leaf, y_hat, traces, num_gfr, gfr_traces,
    nothing, zeros(0, 0, 0), zeros(0, 0), zeros(0, 0, 0), zeros(0, 0), nothing,
    zeros(0, 0), Vector{StochTreeTreeTrace}[]
)

"""
    Compat.sample(profile::StochTree, X, y; num_mcmc, source, config = StochTreeConfig(),
                  num_gfr = 0, gfr = StochTreeGFRConfig(), basis = nothing,
                  rfx = nothing, variance = nothing, eigen_fma = Sys.ARCH === :aarch64,
                  callback = nothing, variance_callback = nothing)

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

`basis` (milestone M7) is the engine's `leaf_basis_train`: a vector or a
one-column matrix gives leaf regression on one basis column
([`StochTreeUnivariateLeaf`](@ref)), a two-column matrix multivariate leaf
regression ([`StochTreeMultivariateLeaf`](@ref)) with the engine's prior
covariance `diag(2 v / num_trees)`, `v` the variance of the standardized
response. The engine does not sample the leaf scale of the multivariate model,
so `config.sample_sigma2_leaf` must then be `false`. `eigen_fma` says whether
the engine's Eigen fused its packet multiply-add (it does on 64-bit ARM); it
matters for the multivariate model only.

`rfx` (milestone M7) is a [`StochTreeRandomEffects`](@ref), the engine's
`rfx_group_ids_train` and `rfx_basis_train`: an additive random-effects term
updated at the end of every sweep, after the variance draws and with the
error variance just drawn, as `bart()` orders it. The object is updated in
place and returned in the chain. Before a chain without grow-from-root sweeps
its parameters return to their starting values; after grow-from-root sweeps
its predictions are recomputed from the last of them, as the engine resets
its tracker.

`variance` (milestone M7) is a [`StochTreeVarianceForestConfig`](@ref), the
engine's `variance_forest_params`: a forest for the log of the conditional
variance ([`StochTreeVarianceForest`](@ref)), updated after the mean forest in
every sweep, whose exponential weights the mean forest's sufficient
statistics ([`StochTreeWeightedLeaf`](@ref)). The engine then does not sample
the global error variance, so `config.sample_sigma2_global` must be `false`;
the profile covers it with constant mean leaves and pure MCMC (`num_gfr = 0`).
`variance_callback(sweep, forest)`, if given, is called after every sweep
with the [`StochTreeVarianceForest`](@ref).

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
function sample(
        profile::StochTree, X::AbstractMatrix{<:Real}, y::AbstractVector{<:Real};
        num_mcmc::Integer, source::VariateSource, config::StochTreeConfig = StochTreeConfig(),
        num_gfr::Integer = 0, gfr::StochTreeGFRConfig = StochTreeGFRConfig(), basis = nothing,
        rfx::Union{Nothing, StochTreeRandomEffects} = nothing,
        variance::Union{Nothing, StochTreeVarianceForestConfig} = nothing,
        eigen_fma::Bool = Sys.ARCH === :aarch64, callback = nothing, variance_callback = nothing
    )
    num_mcmc >= 0 || throw(ArgumentError("num_mcmc must be nonnegative, got $num_mcmc"))
    num_gfr >= 0 || throw(ArgumentError("num_gfr must be nonnegative, got $num_gfr"))
    all(isfinite, X) || throw(ArgumentError("X must be finite"))
    if variance !== nothing
        num_gfr == 0 || throw(
            ArgumentError(
                "the profile's variance forest covers pure MCMC (num_gfr = 0), got num_gfr = $num_gfr"
            )
        )
        basis === nothing || throw(
            ArgumentError(
                "the profile's variance forest covers constant mean leaves (basis = nothing)"
            )
        )
        config.sample_sigma2_global && throw(
            ArgumentError(
                "the engine does not sample the global error variance with a variance forest (it " *
                    "warns and switches it off); set sample_sigma2_global = false"
            )
        )
    end
    calibration = stochtree_calibrate(profile, config, y)
    model = stochtree_leaf_model(config, calibration, basis; eigen_fma)
    state = stochtree_initial_state(profile, config, calibration, X; model)
    vforest = nothing
    if variance !== nothing
        vforest = stochtree_variance_forest(profile, variance, calibration, size(X)...)
        state = StochTreeState(
            state.X, state.residual, state.trees, state.tree_prediction,
            state.forest_prediction, state.weights, state.sigma2, state.tau,
            StochTreeWeightedLeaf(vforest.var_weights)
        )
    end
    n = length(y)
    total = num_gfr + num_mcmc
    sigma2 = Vector{Float64}(undef, total)
    sigma2_leaf = Vector{Float64}(undef, total)
    y_hat = Matrix{Float64}(undef, n, total)
    traces = Vector{StochTreeSweepTrace}(undef, num_mcmc)
    gfr_traces = Vector{StochTreeGFRSweepTrace}(undef, num_gfr)
    scale = calibration.outcome_scale
    if rfx !== nothing
        length(rfx.prediction) == n || throw(
            ArgumentError(
                "the random effects have $(length(rfx.prediction)) observations for $n"
            )
        )
        all(iszero, rfx.prediction) || throw(
            ArgumentError(
                "the random effects must be in their starting state (a new StochTreeRandomEffects)"
            )
        )
    end
    k, G = rfx === nothing ? (0, 0) : (num_components(rfx), num_groups(rfx))
    rfx_beta = zeros(k, G, rfx === nothing ? 0 : total)
    rfx_xi = zeros(k, G, rfx === nothing ? 0 : total)
    rfx_alpha = zeros(k, rfx === nothing ? 0 : total)
    rfx_sigma = zeros(k, rfx === nothing ? 0 : total)
    sigma2_x = zeros(n, vforest === nothing ? 0 : total)
    variance_traces = Vector{Vector{StochTreeTreeTrace}}(undef, vforest === nothing ? 0 : num_mcmc)
    function record!(sweep)
        sigma2[sweep] = state.sigma2 * (scale * scale)
        sigma2_leaf[sweep] = state.tau
        for i in 1:n
            y_hat[i, sweep] = state.forest_prediction[i] * scale + calibration.outcome_mean
        end
        if vforest !== nothing
            for i in 1:n
                sigma2_x[i, sweep] = strict_exp(profile.math, vforest.forest_prediction[i]) *
                    calibration.sigma2_init * scale * scale
            end
        end
        rfx === nothing && return
        stored = stochtree_rfx_stored_prediction(rfx)
        for i in 1:n
            y_hat[i, sweep] = y_hat[i, sweep] + stored[i] * scale
        end
        rfx_beta[:, :, sweep] = stochtree_rfx_coefficients(rfx)
        rfx_xi[:, :, sweep] = rfx.xi
        rfx_alpha[:, sweep] = rfx.alpha
        for c in 1:k
            rfx_sigma[c, sweep] = rfx.group_cov[c, c]
        end
        return
    end
    rfx_update!() = rfx === nothing ||
        stochtree_rfx_sample!(rfx, state.residual, state.sigma2, source)
    if num_gfr > 0
        presort = StochTreePresort(state.X)
        for sweep in 1:num_gfr
            gfr_traces[sweep] = stochtree_gfr_sweep!(
                profile, config, gfr, calibration, state,
                presort, source
            )
            rfx_update!()
            record!(sweep)
            callback === nothing || callback(sweep, state, gfr_traces[sweep])
        end
        if num_mcmc > 0
            stochtree_warm_start!(state)
            rfx === nothing || stochtree_rfx_warm_reset!(rfx, state.residual)
        end
    else
        stochtree_root_reset!(state)
        vforest === nothing || stochtree_variance_root_reset!(profile, vforest)
        rfx === nothing || stochtree_rfx_root_reset!(rfx, state.residual)
    end
    for sweep in 1:num_mcmc
        if vforest === nothing
            traces[sweep] = stochtree_sweep!(profile, config, calibration, state, source)
        else
            # The mean forest, then the variance forest, then the variance updates.
            begin_block!(source)
            mean_traces = stochtree_tree_sweep!(profile, config, state, source)
            variance_traces[sweep] = stochtree_variance_sweep!(
                profile, vforest, state.X,
                state.residual, state.sigma2, source
            )
            traces[sweep] = StochTreeSweepTrace(
                mean_traces,
                stochtree_variance_updates!(profile, config, calibration, state, source)...
            )
        end
        rfx_update!()
        record!(num_gfr + sweep)
        callback === nothing || callback(num_gfr + sweep, state, traces[sweep])
        variance_callback === nothing || vforest === nothing ||
            variance_callback(num_gfr + sweep, vforest)
    end
    return StochTreeChain(
        calibration, state, sigma2, sigma2_leaf, y_hat, traces, num_gfr,
        gfr_traces, rfx, rfx_beta, rfx_alpha, rfx_xi, rfx_sigma, vforest, sigma2_x,
        variance_traces
    )
end
