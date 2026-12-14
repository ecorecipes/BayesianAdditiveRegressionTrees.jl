# StochTree 0.4.5's Bayesian causal forest (`bcf()`) in the StochTree
# profile, for a continuous outcome, one treatment column, a supplied
# propensity and the engine's generator only.
#
# PORTED FILE. Translated from
#
#   StochTree, https://github.com/StochasticTree/stochtree
#   tag v0.4.5, commit 1c289728d3410b6c97f2991a9c8e3a4b6ae3325b
#   files R/bcf.R (`bcf`: defaults, variable weights with the propensity,
#   calibration of the two forests, initialization, the grow-from-root and
#   MCMC loops, the reset between them, and the returned mu_hat_train,
#   tau_hat_train, y_hat_train and variance samples), src/forest.cpp
#   (`initialize_forest_model_active_forest_cpp`,
#   `adjust_residual_active_forest_cpp`) and include/stochtree/ensemble.h
#   (`PredictRawInplace`)
#   Copyright (c) 2023-2025 stochtree authors, MIT License
#
# The upstream notice is reproduced in THIRD_PARTY_NOTICES.md and the
# provenance record is design note provenance/stochtree-bcf-port.

"""
    StochTreeBCFConfig(; kwargs...)

The options of StochTree's `bcf()` that the profile covers, with the engine's
defaults. The prognostic forest (`_mu`) and the treatment-effect forest
(`_tau`) have their own tree prior and leaf-scale options:

- `num_trees_mu = 250`, `alpha_mu = 0.95`, `beta_mu = 2.0`,
  `min_samples_leaf_mu = 5`, `max_depth_mu = 10`, `sample_sigma2_leaf_mu = true`,
  `sigma2_leaf_shape_mu = 3.0`;
- `num_trees_tau = 100`, `alpha_tau = 0.25`, `beta_tau = 3.0`,
  `min_samples_leaf_tau = 5`, `max_depth_tau = 5`, `sample_sigma2_leaf_tau = false`,
  `sigma2_leaf_shape_tau = 3.0`;
- `standardize = true`, `sample_sigma2_global = true`, `sigma2_global_shape = 0.0`,
  `sigma2_global_scale = 0.0`;
- `propensity_covariate = :prognostic` (the supplied propensity is a predictor of
  the prognostic forest only) or `:none`.

The engine's own defaults `sample_intercept = TRUE` and `adaptive_coding`
(for a binary treatment) draw with R's generator, which the profile does not
reproduce: `sample_intercept` and `adaptive_coding` must be `false`, and the
cases of the profile set them so. `propensity_covariate = :treatment_effect`
or `:both` are not covered.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> c = BayesianAdditiveRegressionTrees.Compat.StochTreeBCFConfig(num_trees_mu = 10, num_trees_tau = 5);

julia> c.mu.num_trees, c.tau.num_trees, c.tau.alpha
(10, 5, 0.25)
```
"""
struct StochTreeBCFConfig
    mu::StochTreeConfig
    tau::StochTreeConfig
    propensity_covariate::Symbol
end

function StochTreeBCFConfig(;
        num_trees_mu::Integer = 250, alpha_mu::Real = 0.95,
        beta_mu::Real = 2.0, min_samples_leaf_mu::Integer = 5, max_depth_mu::Integer = 10,
        sample_sigma2_leaf_mu::Bool = true, sigma2_leaf_shape_mu::Real = 3.0,
        num_trees_tau::Integer = 100, alpha_tau::Real = 0.25, beta_tau::Real = 3.0,
        min_samples_leaf_tau::Integer = 5, max_depth_tau::Integer = 5,
        sample_sigma2_leaf_tau::Bool = false, sigma2_leaf_shape_tau::Real = 3.0,
        standardize::Bool = true, sample_sigma2_global::Bool = true,
        sigma2_global_shape::Real = 0.0, sigma2_global_scale::Real = 0.0,
        propensity_covariate::Symbol = :prognostic, sample_intercept::Bool = false,
        adaptive_coding::Bool = false
    )
    sample_intercept && throw(
        ArgumentError(
            "the profile covers sample_intercept = FALSE only: the engine draws the treatment " *
                "intercept with R's rnorm, which the profile does not reproduce"
        )
    )
    adaptive_coding && throw(
        ArgumentError(
            "the profile covers adaptive_coding = FALSE only: the engine draws the codings with " *
                "R's rnorm, which the profile does not reproduce"
        )
    )
    propensity_covariate in (:prognostic, :none) || throw(
        ArgumentError(
            "the profile covers propensity_covariate = :prognostic or :none, got " *
                "$(repr(propensity_covariate))"
        )
    )
    general = (; standardize, sample_sigma2_global, sigma2_global_shape, sigma2_global_scale)
    mu = StochTreeConfig(;
        num_trees = num_trees_mu, alpha = alpha_mu, beta = beta_mu,
        min_samples_leaf = min_samples_leaf_mu, max_depth = max_depth_mu,
        sample_sigma2_leaf = sample_sigma2_leaf_mu, sigma2_leaf_shape = sigma2_leaf_shape_mu,
        general...
    )
    tau = StochTreeConfig(;
        num_trees = num_trees_tau, alpha = alpha_tau, beta = beta_tau,
        min_samples_leaf = min_samples_leaf_tau, max_depth = max_depth_tau,
        sample_sigma2_leaf = sample_sigma2_leaf_tau, sigma2_leaf_shape = sigma2_leaf_shape_tau,
        general...
    )
    return StochTreeBCFConfig(mu, tau, propensity_covariate)
end

# The forest's configuration with its variable weights.
_with_weights(c::StochTreeConfig, w::Vector{Float64}) = StochTreeConfig(
    num_trees = c.num_trees, alpha = c.alpha, beta = c.beta,
    min_samples_leaf = c.min_samples_leaf, max_depth = c.max_depth,
    standardize = c.standardize, sample_sigma2_global = c.sample_sigma2_global,
    sigma2_global_shape = c.sigma2_global_shape, sigma2_global_scale = c.sigma2_global_scale,
    sample_sigma2_leaf = c.sample_sigma2_leaf, sigma2_leaf_shape = c.sigma2_leaf_shape,
    variable_weights = w
)

"""
    stochtree_bcf_variable_weights(p, propensity_covariate)

The split-variable weights `bcf()` gives its two forests for `p` predictors:
`1/p` each, and with `propensity_covariate = :prognostic` one more column,
the propensity, weighted `1/p` in the prognostic forest and `0` in the
treatment-effect forest; each vector is then divided by its sum (taken left
to right, as R's `sum` does where `long double` is `double`).
"""
function stochtree_bcf_variable_weights(p::Integer, propensity_covariate::Symbol)
    base = fill(1 / p, p)
    mu, tau = if propensity_covariate === :prognostic
        (vcat(base, 1.0 / p), vcat(base, 0.0))
    else
        (copy(base), copy(base))
    end
    total_mu = strict_sum(mu)
    total_tau = strict_sum(tau)
    return (mu ./ total_mu, tau ./ total_tau)
end

"""
    stochtree_bcf_calibrate(profile, config, y) -> (mu, tau)

The response scaling and prior calibration of `bcf()` for a continuous
outcome, as one [`StochTreeCalibration`](@ref) per forest. Both share the
standardized response, its mean as the prognostic forest's starting value,
and the starting error variance `v`, the sample variance of the standardized
response. The prognostic forest's leaf scale starts at `2v / m_mu` with prior
scale `v / m_mu`; the treatment forest's at `0.5 v / m_tau` with prior scale
`v / (2 m_tau)`; its starting value is zero.
"""
function stochtree_bcf_calibrate(
        profile::StochTree, config::StochTreeBCFConfig,
        y::AbstractVector{<:Real}
    )
    base = stochtree_calibrate(profile, config.mu, y)
    v = _stochtree_var(base.resid)
    m_mu = config.mu.num_trees
    m_tau = config.tau.num_trees
    mu = StochTreeCalibration(
        base.outcome_mean, base.outcome_scale, base.resid,
        base.init_value, 1.0 * v, 2.0 * v / m_mu, config.mu.sigma2_leaf_shape, v / m_mu
    )
    tau = StochTreeCalibration(
        base.outcome_mean, base.outcome_scale, base.resid, 0.0,
        1.0 * v, 0.5 * v / m_tau, config.tau.sigma2_leaf_shape, v / (2 * m_tau)
    )
    return (mu, tau)
end

"""
    StochTreeBCFChain

The result of [`sample_bcf`](@ref).

- `mu_calibration`, `tau_calibration`: the two [`StochTreeCalibration`](@ref)s.
- `mu`, `tau`: the final [`StochTreeState`](@ref)s of the prognostic forest
  (constant leaves) and the treatment-effect forest (leaf regression on the
  treatment); they share one residual vector.
- `num_gfr`: the number of grow-from-root sweeps that came first.
- Per sweep, as `bcf(..., keep_gfr = TRUE)` returns them: `sigma2` (the error
  variance in the units of the response, `NaN` when not sampled),
  `sigma2_leaf_mu` and `sigma2_leaf_tau` (the leaf scales drawn, `NaN` when not
  sampled), and the `n` by sweeps matrices `mu_hat` (prognostic function),
  `tau_hat` (treatment effect) and `y_hat = mu_hat + tau_hat .* Z`, in the
  units of the response.
"""
struct StochTreeBCFChain
    mu_calibration::StochTreeCalibration
    tau_calibration::StochTreeCalibration
    mu::StochTreeState
    tau::StochTreeState
    num_gfr::Int
    sigma2::Vector{Float64}
    sigma2_leaf_mu::Vector{Float64}
    sigma2_leaf_tau::Vector{Float64}
    mu_hat::Matrix{Float64}
    tau_hat::Matrix{Float64}
    y_hat::Matrix{Float64}
end

# The sum, started at zero, of the raw leaf values of the trees at every
# observation (`PredictRawInplace`).
function _stochtree_raw_forest(trees::Vector{StochTreeTree}, n::Int)
    leaf_value = Matrix{Float64}(undef, n, length(trees))
    for (j, t) in enumerate(trees), leaf in t.leaves, position in _node_range(t, leaf)
        leaf_value[t.indices[position], j] = t.tree.value[leaf]
    end
    out = Vector{Float64}(undef, n)
    for i in 1:n
        total = 0.0
        for j in eachindex(trees)
            total += leaf_value[i, j]
        end
        out[i] = total
    end
    return out
end

"""
    stochtree_adjust_residual!(state)

`adjust_residual(..., add = FALSE)` of an active forest
(`UpdateResidualEntireForest` with subtraction), which `bcf()` calls on each
forest right after initializing it, so that the starting forest is
subtracted twice. Its accumulators are never reset: the prediction it
stores for tree `j` at observation `i` is the running sum of every tree
prediction visited so far, and what it subtracts from observation `i` is the
running sum of those. It leaves the stored predictions in that state and the
forest prediction their fresh sum (`SyncPredictions`); the reset before the
chain then adds the stored values back.
"""
function stochtree_adjust_residual!(state::StochTreeState)
    n, m = size(state.tree_prediction)
    tree_sum = 0.0
    total = 0.0
    for i in 1:n
        for j in 1:m
            tree_sum += _stochtree_leaf_prediction(state.trees[j], state.model, ROOT_NODE, i)
            state.tree_prediction[i, j] = tree_sum
            total += tree_sum
        end
        state.residual[i] = state.residual[i] - total
    end
    for i in 1:n
        s = 0.0
        for j in 1:m
            s += state.tree_prediction[i, j]
        end
        state.forest_prediction[i] = s
    end
    return state
end

function _stochtree_gfr_trees!(
        profile::StochTree, config::StochTreeConfig,
        gfr::StochTreeGFRConfig, state::StochTreeState, presort::StochTreePresort,
        source::VariateSource
    )
    begin_block!(source)
    for j in eachindex(state.trees)
        tree, _ = stochtree_gfr_tree_update!(
            profile, config, gfr, state.X, presort,
            state.residual, view(state.tree_prediction, :, j), state.forest_prediction,
            state.weights, state.sigma2, state.tau, source; model = state.model
        )
        state.trees[j] = tree
    end
    return state
end

function _stochtree_leaf_scale!(
        state::StochTreeState, calibration::StochTreeCalibration,
        source::VariateSource
    )
    shape, scale, _, _ = stochtree_leaf_scale_parameters(
        (_leaf_values(t) for t in state.trees),
        calibration.a_leaf, calibration.b_leaf
    )
    return stochtree_inverse_gamma(source, shape, scale)
end

"""
    Compat.sample_bcf(profile::StochTree, X, Z, y; propensity, num_mcmc, source,
                      config = StochTreeBCFConfig(), num_gfr = 0,
                      gfr = StochTreeGFRConfig(), callback = nothing)

Run StochTree 0.4.5's Bayesian causal forest from the engine's starting state
and return a [`StochTreeBCFChain`](@ref): the model `y = mu(x) + tau(x) z + e`
with a prognostic forest `mu` (constant leaves, on `X` and the propensity) and
a treatment-effect forest `tau` (leaf regression on the treatment `Z`), as
`bcf(X_train = X, Z_train = Z, y_train = y, propensity_train = propensity,
num_gfr, num_burnin = 0, num_mcmc)` runs it for one chain with
`keep_gfr = TRUE`, `sample_intercept = FALSE` and `adaptive_coding = FALSE`.

A sweep, in the engine's order: the prognostic forest, the error variance,
the prognostic leaf scale, the treatment-effect forest, the error variance
again, the treatment leaf scale (each variance only if sampled). In a
grow-from-root sweep the engine draws the treatment forest's leaf scale but
leaves its forest on the old value (it updates the prognostic forest's
configuration instead); the profile reproduces that, and the drawn value takes
effect at the warm start of the MCMC chain (divergence `bcf_gfr_tau_leaf_scale`).

`Z` is one treatment column, binary or continuous; `propensity` is the
supplied propensity (any finite vector) when
`config.propensity_covariate == :prognostic` and must be `nothing` with
`:none`. `X` is a finite numeric matrix. `callback(sweep, mu, tau)`, if given,
is called after every sweep with the two [`StochTreeState`](@ref)s.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> const C = BayesianAdditiveRegressionTrees.Compat;

julia> X = reshape(collect(0.0:0.025:0.975), 20, 2); z = repeat([0.0, 1.0], 10);

julia> y = X[:, 1] .+ z .* (1 .+ X[:, 2]);

julia> chain = C.sample_bcf(C.StochTree(v"0.4.5"), X, z, y; propensity = fill(0.5, 20),
           num_mcmc = 3, source = C.StochTreeGenerator(7),
           config = C.StochTreeBCFConfig(num_trees_mu = 4, num_trees_tau = 2));

julia> size(chain.tau_hat), length(chain.sigma2)
((20, 3), 3)
```
"""
function sample_bcf(
        profile::StochTree, X::AbstractMatrix{<:Real}, Z::AbstractVector{<:Real},
        y::AbstractVector{<:Real}; propensity, num_mcmc::Integer, source::VariateSource,
        config::StochTreeBCFConfig = StochTreeBCFConfig(), num_gfr::Integer = 0,
        gfr::StochTreeGFRConfig = StochTreeGFRConfig(), callback = nothing
    )
    num_mcmc >= 0 || throw(ArgumentError("num_mcmc must be nonnegative, got $num_mcmc"))
    num_gfr >= 0 || throw(ArgumentError("num_gfr must be nonnegative, got $num_gfr"))
    n, p = size(X)
    all(isfinite, X) || throw(ArgumentError("X must be finite"))
    length(Z) == n || throw(ArgumentError("Z has $(length(Z)) elements for $n rows"))
    all(isfinite, Z) || throw(ArgumentError("Z must be finite"))
    z = collect(Float64, Z)
    Xf = if config.propensity_covariate === :prognostic
        propensity === nothing && throw(
            ArgumentError(
                "propensity_covariate = :prognostic needs the propensity: the engine would fit " *
                    "it with an internal bart(), which the profile does not reproduce"
            )
        )
        length(propensity) == n || throw(
            ArgumentError(
                "propensity has $(length(propensity)) elements for $n rows"
            )
        )
        all(isfinite, propensity) || throw(ArgumentError("propensity must be finite"))
        hcat(collect(Float64, X), collect(Float64, propensity))
    else
        propensity === nothing || throw(
            ArgumentError(
                "propensity_covariate = :none takes no propensity (propensity = nothing)"
            )
        )
        collect(Float64, X)
    end
    w_mu, w_tau = stochtree_bcf_variable_weights(p, config.propensity_covariate)
    cmu = _with_weights(config.mu, w_mu)
    ctau = _with_weights(config.tau, w_tau)
    cal_mu, cal_tau = stochtree_bcf_calibrate(profile, config, y)

    # The prognostic forest: the engine subtracts its starting forest from the
    # residual when it initializes it and again in `adjust_residual`.
    mu = stochtree_initial_state(profile, cmu, cal_mu, Xf)
    stochtree_adjust_residual!(mu)
    # The treatment forest: roots at zero on the same residual.
    m_tau = ctau.num_trees
    model_tau = StochTreeUnivariateLeaf(z)
    trees_tau = StochTreeTree[StochTreeTree(n) for _ in 1:m_tau]
    foreach(t -> _stochtree_set_root!(t, model_tau, 0.0 / m_tau), trees_tau)
    _stochtree_initial_residual!(mu.residual, model_tau, trees_tau)
    tree_prediction = Matrix{Float64}(undef, n, m_tau)
    forest_prediction = Vector{Float64}(undef, n)
    for i in 1:n
        total = 0.0
        for j in 1:m_tau
            tree_prediction[i, j] = _stochtree_leaf_prediction(
                trees_tau[j], model_tau,
                ROOT_NODE, i
            )
            total += tree_prediction[i, j]
        end
        forest_prediction[i] = total
    end
    tau = StochTreeState(
        Xf, mu.residual, trees_tau, tree_prediction, forest_prediction,
        copy(w_tau), cal_mu.sigma2_init, cal_tau.sigma2_leaf_init, model_tau
    )
    stochtree_adjust_residual!(tau)

    total = num_gfr + num_mcmc
    sigma2 = fill(NaN, total)
    leaf_mu = fill(NaN, total)
    leaf_tau = fill(NaN, total)
    mu_hat = Matrix{Float64}(undef, n, total)
    tau_hat = Matrix{Float64}(undef, n, total)
    y_hat = Matrix{Float64}(undef, n, total)
    scale = cal_mu.outcome_scale
    a_global, b_global = config.mu.sigma2_global_shape, config.mu.sigma2_global_scale
    function sigma2_draw!()
        shape, rate = stochtree_global_variance_parameters(mu.residual, a_global, b_global)
        return mu.sigma2 = tau.sigma2 = stochtree_inverse_gamma(source, shape, rate)
    end
    function record!(sweep)
        cmu.sample_sigma2_global && (sigma2[sweep] = mu.sigma2 * (scale * scale))
        raw = _stochtree_raw_forest(tau.trees, n)
        for i in 1:n
            mu_hat[i, sweep] = mu.forest_prediction[i] * scale + cal_mu.outcome_mean
            tau_hat[i, sweep] = raw[i] * scale
            y_hat[i, sweep] = mu_hat[i, sweep] + tau_hat[i, sweep] * z[i]
        end
        return
    end
    if num_gfr > 0
        presort = StochTreePresort(Xf)
        for sweep in 1:num_gfr
            _stochtree_gfr_trees!(profile, cmu, gfr, mu, presort, source)
            cmu.sample_sigma2_global && sigma2_draw!()
            if cmu.sample_sigma2_leaf
                mu.tau = _stochtree_leaf_scale!(mu, cal_mu, source)
                leaf_mu[sweep] = mu.tau
            end
            _stochtree_gfr_trees!(profile, ctau, gfr, tau, presort, source)
            cmu.sample_sigma2_global && sigma2_draw!()
            # The engine records the draw but does not give it to the treatment
            # forest during the grow-from-root sweeps.
            ctau.sample_sigma2_leaf && (leaf_tau[sweep] = _stochtree_leaf_scale!(tau, cal_tau, source))
            record!(sweep)
            callback === nothing || callback(sweep, mu, tau)
        end
        if num_mcmc > 0
            stochtree_warm_start!(mu)
            stochtree_warm_start!(tau)
            ctau.sample_sigma2_leaf && (tau.tau = leaf_tau[num_gfr])
        end
    else
        stochtree_root_reset!(mu)
        stochtree_root_reset!(tau)
    end
    for sweep in 1:num_mcmc
        begin_block!(source)
        stochtree_tree_sweep!(profile, cmu, mu, source)
        cmu.sample_sigma2_global && sigma2_draw!()
        if cmu.sample_sigma2_leaf
            mu.tau = _stochtree_leaf_scale!(mu, cal_mu, source)
            leaf_mu[num_gfr + sweep] = mu.tau
        end
        begin_block!(source)
        stochtree_tree_sweep!(profile, ctau, tau, source)
        cmu.sample_sigma2_global && sigma2_draw!()
        if ctau.sample_sigma2_leaf
            tau.tau = _stochtree_leaf_scale!(tau, cal_tau, source)
            leaf_tau[num_gfr + sweep] = tau.tau
        end
        record!(num_gfr + sweep)
        callback === nothing || callback(num_gfr + sweep, mu, tau)
    end
    return StochTreeBCFChain(
        cal_mu, cal_tau, mu, tau, num_gfr, sigma2, leaf_mu, leaf_tau,
        mu_hat, tau_hat, y_hat
    )
end
