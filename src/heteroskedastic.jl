# Heteroskedastic BART with a learned variance forest (milestone M7, part 3):
# the native model.
#
# Written for this package from the log-linear variance forest of Murray
# (2021), "Log-linear Bayesian additive regression trees for multinomial
# logistic and count regression models", J. Amer. Statist. Assoc. 116(534),
# 756-769, and Pratola, Chipman, George and McCulloch (2020), "Heteroscedastic
# BART via multiplicative regression trees", J. Comput. Graph. Statist.
# 29(2), 405-417: the conditional variance is `sigma2 * exp(g(x))`, `g` a sum
# of trees whose leaves `mu` have `exp(mu) ~ InvGamma(a, b)`, which is
# conjugate to a normal likelihood with that variance. The model is the one
# StochTree 0.4.5 fits with `variance_forest_params` (its default calibration
# of `a` and `b` is used). The provenance record is
# design note provenance/native-heteroskedastic.
#
# On the transformed scale, with `f` the mean ensemble and `g` the variance
# ensemble,
#
#     y*_i = f(x_i) + e_i,   e_i ~ N(0, sigma2 exp(g(x_i))).
#
# A sweep: the mean ensemble and `sigma2` by a sweep of an ordinary
# `BARTSampler` with precision weights `exp(-g(x_i))` (`set_weights!`), then
# every tree of `g` in turn. For tree `t` of `g` with the others fixed, let
# `s_i = r_i^2 exp(-g_{-t}(x_i)) / sigma2` with `r = y* - f`. A leaf with rows
# `S`, `n` of them, has `theta = exp(mu)` and likelihood
# `prod_S N(r_i; 0, sigma2 exp(g_{-t}) theta)`, so `theta | . ~ InvGamma(a + n/2,
# b + sum_S s_i / 2)` and, up to factors that do not depend on the partition,
# the integrated likelihood is
#
#     a log b - lgamma(a) + lgamma(a + n/2) - (a + n/2) log(b + sum_S s_i / 2).
#
# The structure of tree `t` is updated by the package's grow and prune
# Metropolis-Hastings step with that likelihood, then its leaves drawn.

# The variance ensemble: trees over the mean sampler's binned predictors.
mutable struct _VarianceEnsemble
    const data::BARTData{Float64}
    const prior::TreePrior
    const proposal::GrowPruneProposal
    const trees::Vector{TreeState{Float64}}
    const workspace::ProposalWorkspace{Float64}
    const zero_residual::Vector{Float64}
    const shape::Float64
    const scale::Float64
    const g::Vector{Float64}
    const s::Vector{Float64}
end

function _VarianceEnsemble(
        data::BARTData{Float64}, prior::TreePrior, ntrees::Int,
        shape::Float64, scale::Float64
    )
    n = length(data.y)
    zero_residual = zeros(n)
    trees = [TreeState(data, prior) for _ in 1:ntrees]
    foreach(t -> refresh_leaf_stats!(t, zero_residual), trees)
    return _VarianceEnsemble(
        data, prior, GrowPruneProposal(), trees,
        ProposalWorkspace(data), zero_residual, shape, scale, zeros(n), zeros(n)
    )
end

#     _variance_leaf_log_marginal(ve, rows)
#
# `a log b - lgamma(a) + lgamma(a + n/2) - (a + n/2) log(b + S/2)` with
# `S = sum(ve.s[rows])`: the integrated likelihood of a leaf of the variance
# ensemble, up to factors that cancel between partitions of the same rows.
function _variance_leaf_log_marginal(ve::_VarianceEnsemble, rows)
    a, b = ve.shape, ve.scale
    n = 0
    S = 0.0
    for i in rows
        n += 1
        S += ve.s[i]
    end
    return a * log(b) - loggamma(a) + loggamma(a + n / 2) - (a + n / 2) * log(b + S / 2)
end

# Add (sign = +1) or subtract (sign = -1) tree t's values to g.
function _variance_apply!(ve::_VarianceEnsemble, t::Int, sign::Float64)
    state = ve.trees[t]
    for leaf in leaves(state.tree)
        mu = state.tree.value[leaf]
        for i in _node_rows(state, leaf)
            ve.g[i] += sign * mu
        end
    end
    return nothing
end

function _variance_structure_step!(rng::AbstractRNG, ve::_VarianceEnsemble, t::Int)
    state = ve.trees[t]
    ws = ve.workspace
    trace = propose!(
        rng, state, ws, ve.data, ve.prior, ve.proposal, ve.zero_residual, 1.0,
        1.0
    )
    trace.move === :none && return false
    node = trace.node
    if trace.move === :grow
        count = Int(state.count[node])
        nleft = ws.nleft
        from = _variance_leaf_log_marginal(ve, _node_rows(state, node))
        to = _variance_leaf_log_marginal(ve, view(ws.scratch, 1:nleft)) +
            _variance_leaf_log_marginal(ve, view(ws.scratch, (nleft + 1):count))
    else
        tree = state.tree
        from = _variance_leaf_log_marginal(ve, _node_rows(state, tree.left[node])) +
            _variance_leaf_log_marginal(ve, _node_rows(state, tree.right[node]))
        to = _variance_leaf_log_marginal(ve, _node_rows(state, node))
    end
    log_accept = (to - from) + trace.log_prior_ratio + trace.log_q_reverse - trace.log_q_forward
    isnan(log_accept) && throw(
        NumericalStateError(
            "the log acceptance ratio of a $(trace.move) of the variance ensemble is NaN"
        )
    )
    accepted = log(rand(rng)) < min(0.0, log_accept)
    accepted ? commit!(state, ws) : rollback!(state, ws)
    return accepted
end

# Draw every leaf of tree t: theta ~ InvGamma(a + n/2, b + S/2), mu = log(theta).
function _variance_draw_leaves!(rng::AbstractRNG, ve::_VarianceEnsemble, t::Int)
    state = ve.trees[t]
    for leaf in leaves(state.tree)
        n = 0
        S = 0.0
        for i in _node_rows(state, leaf)
            n += 1
            S += ve.s[i]
        end
        rate = ve.scale + S / 2
        state.tree.value[leaf] = log(rate) - log(_rand_gamma(rng, ve.shape + n / 2))
    end
    return nothing
end

#     _variance_sweep!(rng, ve, r, sigma2, omega = Float64[])
#
# One sweep of the variance ensemble given the mean residual `r` and `sigma2`
# (transformed scale): for every tree, remove it from `g`, set
# `s_i = r_i^2 exp(-g_i) / sigma2`, update its structure and leaves, add it back.
# With known precisions `omega` (noise variance `sigma2 exp(g_i) / omega_i`),
# `s_i` is multiplied by `omega_i`; nothing else changes
# (design note specs/observation-weights-models).
function _variance_sweep!(
        rng::AbstractRNG, ve::_VarianceEnsemble, r::AbstractVector,
        sigma2::Real, omega::Vector{Float64} = Float64[]
    )
    for t in eachindex(ve.trees)
        _variance_apply!(ve, t, -1.0)
        if isempty(omega)
            for i in eachindex(ve.s)
                ve.s[i] = Float64(r[i])^2 * exp(-ve.g[i]) / sigma2
            end
        else
            for i in eachindex(ve.s)
                ve.s[i] = omega[i] * (Float64(r[i])^2 * exp(-ve.g[i]) / sigma2)
            end
        end
        _variance_structure_step!(rng, ve, t)
        _variance_draw_leaves!(rng, ve, t)
        _variance_apply!(ve, t, 1.0)
    end
    return ve
end

# Grow-from-root sweep of the variance ensemble (backlog gap 11; derivation
# in design note provenance/grow-from-root-models): as `_variance_sweep!`,
# with every tree regrown from the root, the split weights using the
# integrated likelihood of `_variance_leaf_log_marginal` (a `_GFRGammaKernel`
# with x_i = 1, y_i = s_i and both scales 1/2), then its leaves drawn from
# their inverse-gamma conditionals.
function _variance_gfr_sweep!(
        rng::AbstractRNG, ve::_VarianceEnsemble, r::AbstractVector,
        sigma2::Real, omega::Vector{Float64}, workspace::_GFRKernelWorkspace,
        subsample::Union{Nothing, Int}, ones_::Vector{Float64}
    )
    for t in eachindex(ve.trees)
        _variance_apply!(ve, t, -1.0)
        if isempty(omega)
            for i in eachindex(ve.s)
                ve.s[i] = Float64(r[i])^2 * exp(-ve.g[i]) / sigma2
            end
        else
            for i in eachindex(ve.s)
                ve.s[i] = omega[i] * (Float64(r[i])^2 * exp(-ve.g[i]) / sigma2)
            end
        end
        kernel = _GFRGammaKernel(ones_, ve.s, 0.5, 0.5, ve.shape, ve.scale)
        ve.trees[t] = _gfr_model_tree(
            rng, ve.data, ve.prior, kernel, workspace, subsample,
            ve.zero_residual
        )
        _variance_draw_leaves!(rng, ve, t)
        _variance_apply!(ve, t, 1.0)
    end
    return ve
end

"""
    HeteroskedasticFit

The result of [`bart_heteroskedastic`](@ref): posterior draws of the mean
ensemble, of the variance ensemble and of the scale `sigma2`.

- `data`: the [`BARTData`](@ref) both ensembles were fitted on.
- `trees`, `variance_trees`: one vector of trees per kept draw (the
  variance trees' leaf values are on the log scale).
  The draws of chain `c` are `(c - 1) * nsave + 1` to `c * nsave`.
- `sigma2`: `sigma2` per draw, in squared original units, `nsave × nchains`.
- `shape`, `scale`: the prior of `exp(mu)` for a leaf of the variance
  ensemble.
- `weights`, `weight_convention`: the observation weights as supplied (empty
  and `:none` without weights).
- `seed`, `nsave`, `nburn`, `nthin`, `nchains`.
- `ngfr`, `num_features_subsample`, `variance_num_features_subsample`: the
  grow-from-root warm-start sweeps per chain and the feature subsamples of
  the mean and the variance ensembles (`0` and `nothing` without them).
- `nosplit_penalty`, `variance_nosplit_penalty`: XBART's multipliers of the
  "no split" weight in those sweeps of either ensemble (`1.0` without them).

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.01:0.02:0.99), 50, 1);

julia> fit = bart_heteroskedastic(X, vec(X); ntrees = 5, ntrees_variance = 3, nsave = 10,
           nburn = 10, seed = 6);

julia> fit isa HeteroskedasticFit, length(fit.sigma2), length(fit.variance_trees[1])
(true, 10, 3)
```
"""
struct HeteroskedasticFit
    data::BARTData{Float64}
    trees::Vector{Vector{Tree{Float64}}}
    variance_trees::Vector{Vector{Tree{Float64}}}
    sigma2::Matrix{Float64}
    shape::Float64
    scale::Float64
    weights::Vector{Float64}
    weight_convention::Symbol
    seed::Union{Nothing, UInt64}
    nsave::Int
    nburn::Int
    nthin::Int
    nchains::Int
    # Grow-from-root warm-start sweeps per chain and the feature subsamples
    # of the two ensembles (fit format 5).
    ngfr::Int
    num_features_subsample::Union{Nothing, Int}
    variance_num_features_subsample::Union{Nothing, Int}
    # XBART's no-split multipliers of those sweeps (fit format 11).
    nosplit_penalty::Float64
    variance_nosplit_penalty::Float64
end

function Base.show(io::IO, fit::HeteroskedasticFit)
    print(
        io, "HeteroskedasticFit(", _draws_label(fit.nsave, fit.nchains), ", ",
        length(first(fit.trees)),
        " mean trees, ", length(first(fit.variance_trees)), " variance trees)"
    )
    return nothing
end

const _HETERO_REFUSED = (:prior_only, :outcome, :float_type, :chain, :sample_leaf_scale)

"""
    bart_heteroskedastic(X, y; ntrees = 200, ntrees_variance = 50, nsave = 1000,
                         nburn = 1000, nthin = 1, nchains = 1, seed = nothing,
                         rng = nothing, weights = nothing,
                         weight_convention = :precision, variance_calibration = 1.5,
                         variance_shape = nothing, variance_scale = nothing,
                         variance_alpha = 0.95, variance_beta = 2.0,
                         variance_min_leaf_n = 5, variance_max_depth = nothing,
                         ngfr = 0, num_features_subsample = nothing,
                         variance_num_features_subsample = nothing,
                         nosplit_penalty = 1.0, variance_nosplit_penalty = 1.0,
                         kwargs...) -> HeteroskedasticFit

Fit BART with a learned conditional variance:

    y_i = c + s f(x_i) + e_i,   e_i ~ N(0, s^2 sigma2 exp(g(x_i))),

where `f` is the mean ensemble of [`bart`](@ref) (`ntrees` trees, its prior
and keywords, `c` and `s` the response transform) and `g` a second ensemble
of `ntrees_variance` trees whose leaves `mu` have
`exp(mu) ~ InvGamma(shape, scale)`, by default `shape = m/c^2 + 1/2` and
`scale = m/c^2` with `m = ntrees_variance` and `c = variance_calibration`
(StochTree's calibration). The variance trees have their own tree prior
(`variance_alpha`, `variance_beta`, `variance_min_leaf_n`,
`variance_max_depth`) on the same cutpoint grid. `sigma2` has the noise
prior of `bart` and is sampled.

A sweep is a sweep of a [`BARTSampler`](@ref) with precision weights
`exp(-g(x_i))`, then every tree of `g` by the package's grow and prune step
with its leaves integrated, then its leaves from their inverse-gamma
conditionals. With `ngfr > 0` each chain first runs `ngfr` grow-from-root
sweeps ([`grow_from_root!`](@ref)): the mean trees are regrown from the root
with the precision weights `exp(-g(x_i))`, then every variance tree with its
leaves' inverse-gamma prior integrated out of the split weights, as
StochTree grows its variance forest. They are an approximate warm start and
are never kept; `num_features_subsample` and
`variance_num_features_subsample` subsample the predictors of each regrown
tree of either ensemble, and `nosplit_penalty` and `variance_nosplit_penalty`
multiply the weight of "no split" in those sweeps of either ensemble
(XBART's no-split penalty; see [`grow_from_root!`](@ref)), changing the warm
start, not the posterior; given other than one without `ngfr > 0` they raise
`ArgumentError`. Known observation weights (`weights`, `weight_convention`, as
for [`bart`](@ref)) divide the variance of observation `i`:
`e_i ~ N(0, s^2 sigma2 exp(g(x_i)) / w_i)` for precision weights; both
ensembles' conditionals are weighted accordingly. They are precision
weights, not frequency weights: the conditional of `sigma2` has shape
`(nu + n)/2` and a variance leaf's has shape `shape + n_leaf/2`, with `n`
and `n_leaf` numbers of rows, so integer weights do not reproduce a fit to
rows repeated that many times. A binary outcome,
`prior_only` and single precision are not supported. `nchains` chains are
run, in parallel when Julia has several threads, each with `nburn` sweeps
discarded and `nsave` kept, one every `nthin`; a seed alone reproduces the
run. Without `seed` or `rng` the run is unseeded and the drawn seed
recorded.

Read the fit with `predict(fit, X)` (the posterior mean of the mean function,
or its draws with `draws = true`), [`conditional_variance`](@ref) (draws of
the variance at given rows), `fitted(fit)`, `credible_interval`,
`posterior_predictive` and `predictive_interval`.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.005:0.01:0.995), 100, 1);

julia> y = sin.(6 .* vec(X)) .+ (0.05 .+ vec(X)) .* cos.(97 .* (1:100));   # noise grows with x

julia> fit = bart_heteroskedastic(X, y; ntrees = 20, ntrees_variance = 10, nsave = 200,
           nburn = 200, seed = 1)
HeteroskedasticFit(200 draws, 20 mean trees, 10 variance trees)

julia> v = vec(sum(conditional_variance(fit, [0.1; 0.9;;]); dims = 2)) ./ 200;

julia> v[2] > 4 * v[1]
true
```
"""
function bart_heteroskedastic(
        X::AbstractMatrix, y::AbstractVector; ntrees = 200,
        ntrees_variance = 50, nsave = 1000, nburn = 1000, nthin = 1, nchains = 1, seed = nothing,
        rng = nothing, weights = nothing, weight_convention = :precision,
        variance_calibration::Real = 1.5, variance_shape = nothing, variance_scale = nothing,
        variance_alpha::Real = 0.95, variance_beta::Real = 2.0, variance_min_leaf_n = 5,
        variance_max_depth = nothing, ngfr = 0, num_features_subsample = nothing,
        variance_num_features_subsample = nothing, nosplit_penalty = 1.0,
        variance_nosplit_penalty = 1.0, kwargs...
    )
    draws = _check_integer("nsave", nsave; min = 1)
    warmup = _check_integer("nburn", nburn; min = 0)
    step = _check_integer("nthin", nthin; min = 1)
    chains = _check_integer("nchains", nchains; min = 1)
    m = _check_integer("ntrees_variance", ntrees_variance; min = 1)
    for key in _HETERO_REFUSED
        haskey(kwargs, key) && throw(
            NotImplementedError(
                String(key), repr(kwargs[key]),
                "no $(key) with a variance ensemble (Gaussian outcome, Float64, one sampler per chain)"
            )
        )
    end
    _check_forwarded_keywords(
        kwargs, (:sigest, _DATA_KEYWORDS..., _SAMPLER_KEYWORDS...),
        "bart_heteroskedastic"
    )
    (isfinite(variance_calibration) && variance_calibration > 0) || throw(
        ArgumentError(
            "variance_calibration must be positive and finite, got $variance_calibration"
        )
    )
    a = variance_shape === nothing ? m / variance_calibration^2 + 0.5 :
        _check_positive("variance_shape", variance_shape)
    b = variance_scale === nothing ? m / variance_calibration^2 :
        _check_positive("variance_scale", variance_scale)
    convention = _check_weight_convention(weight_convention)
    n = length(y)
    raw = weights === nothing ? Float64[] : _check_precision_weights(Float64, weights, n)
    omega = weights === nothing ? Float64[] : _precision_weights!(Float64[], raw, convention)
    # Unit precisions are the unweighted model and take its code path.
    all(==(1.0), omega) && empty!(omega)
    streams, realized = _chain_streams(seed, rng, chains)
    first_sampler = BARTSampler(X, y; ntrees = ntrees, rng = streams[1], kwargs...)
    vprior = TreePrior(;
        alpha = variance_alpha, beta = variance_beta,
        min_leaf_n = variance_min_leaf_n, max_depth = variance_max_depth
    )
    warm = _check_integer("ngfr", ngfr; min = 0)
    _check_subsample_needs_gfr("num_features_subsample", num_features_subsample, warm)
    _check_subsample_needs_gfr(
        "variance_num_features_subsample",
        variance_num_features_subsample, warm
    )
    penalty = _check_nosplit_penalty("nosplit_penalty", nosplit_penalty)
    vpenalty = _check_nosplit_penalty("variance_nosplit_penalty", variance_nosplit_penalty)
    _check_penalty_needs_gfr("nosplit_penalty", penalty, warm)
    _check_penalty_needs_gfr("variance_nosplit_penalty", vpenalty, warm)
    p = size(first_sampler.data.bins, 2)
    subsample = _check_features_subsample("num_features_subsample", num_features_subsample, p)
    vsubsample = _check_features_subsample(
        "variance_num_features_subsample",
        variance_num_features_subsample, p
    )
    warm > 0 && _check_gfr_sampler(first_sampler)
    function run_chain(c)
        sampler = c == 1 ? first_sampler :
            BARTSampler(X, y; ntrees = ntrees, rng = streams[c], kwargs...)
        ve = _VarianceEnsemble(sampler.data, vprior, m, Float64(a), Float64(b))
        precision = ones(length(ve.g))
        mean_ws = warm > 0 ? _GFRWorkspace(sampler.data; nosplit_penalty = penalty) : nothing
        var_ws = warm > 0 ? _GFRKernelWorkspace(sampler.data, 2; nosplit_penalty = vpenalty) :
            nothing
        ones_ = warm > 0 ? ones(length(ve.g)) : Float64[]
        # One sweep: the mean ensemble and sigma2 given g, then g; exact, or
        # grow-from-root with `gfr = true`.
        function sweep!(gfr::Bool = false)
            if isempty(omega)
                for i in eachindex(precision)
                    precision[i] = exp(-ve.g[i])
                end
            else
                for i in eachindex(precision)
                    precision[i] = omega[i] * exp(-ve.g[i])
                end
            end
            set_weights!(sampler, precision; weight_convention = :precision)
            if gfr
                _gfr_sweep!(sampler, mean_ws, subsample)
                _variance_gfr_sweep!(
                    sampler.rng, ve, sampler.residual, sampler.sigma2, omega,
                    var_ws, vsubsample, ones_
                )
            else
                sample!(sampler, 1)
                _variance_sweep!(sampler.rng, ve, sampler.residual, sampler.sigma2, omega)
            end
            return nothing
        end
        for _ in 1:warm
            sweep!(true)
        end
        for _ in 1:warmup
            sweep!()
        end
        scale2 = Float64(sampler.data.transform.scale)^2
        trees = Vector{Vector{Tree{Float64}}}(undef, draws)
        vtrees = Vector{Vector{Tree{Float64}}}(undef, draws)
        sigma2 = Vector{Float64}(undef, draws)
        for d in 1:draws
            for _ in 1:step
                sweep!()
            end
            trees[d] = [deepcopy(t.tree) for t in sampler.trees]
            vtrees[d] = [deepcopy(t.tree) for t in ve.trees]
            sigma2[d] = Float64(sampler.sigma2) * scale2
        end
        return (trees = trees, vtrees = vtrees, sigma2 = sigma2)
    end
    parts = _run_chains(run_chain, chains)
    return HeteroskedasticFit(
        first_sampler.data, _pool_chains([p.trees for p in parts]),
        _pool_chains([p.vtrees for p in parts]), _chain_matrix([p.sigma2 for p in parts]),
        Float64(a), Float64(b), raw, weights === nothing ? :none : convention, realized,
        draws, warmup, step, chains, warm, subsample, vsubsample, penalty, vpenalty
    )
end

function _hetero_sum(trees::Vector{Tree{Float64}}, bins::AbstractMatrix, i::Int)
    total = 0.0
    for tree in trees
        total += tree.value[leaf_node(tree, bins, i)]
    end
    return total
end

"""
    conditional_variance(fit::HeteroskedasticFit, X) -> Matrix{Float64}

The draws of the conditional variance `s^2 sigma2 exp(g(x))` at the rows of
`X`, in squared original units, one column per draw (`nsave * nchains`
columns; chain `c` holds columns `(c - 1) * nsave + 1` to `c * nsave`). For
a fit with observation weights it is the variance of an observation of
weight one.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.01:0.02:0.99), 50, 1);

julia> fit = bart_heteroskedastic(X, vec(X); ntrees = 5, ntrees_variance = 3, nsave = 10,
           nburn = 10, seed = 2);

julia> size(conditional_variance(fit, X)), all(>(0), conditional_variance(fit, X))
((50, 10), true)
```
"""
function conditional_variance(fit::HeteroskedasticFit, X::AbstractMatrix)
    bins = bin_predictors(fit.data, X)
    out = Matrix{Float64}(undef, size(bins, 1), length(fit.trees))
    for d in eachindex(fit.trees), i in axes(bins, 1)
        out[i, d] = fit.sigma2[d] * exp(_hetero_sum(fit.variance_trees[d], bins, i))
    end
    return out
end

"""
    predict(fit::HeteroskedasticFit, X; draws = false)

The posterior mean of the mean function `c + s f(x)` at the rows of `X`, in
original units; with `draws = true` its draws, of size `(nsave, nchains, nrows)`.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.01:0.02:0.99), 50, 1);

julia> fit = bart_heteroskedastic(X, vec(X); ntrees = 5, ntrees_variance = 3, nsave = 10,
           nburn = 10, seed = 3);

julia> length(predict(fit, X[1:4, :])), size(predict(fit, X[1:4, :]; draws = true))
(4, (10, 1, 4))
```
"""
function predict(fit::HeteroskedasticFit, X::AbstractMatrix; draws::Bool = false)
    bins = bin_predictors(fit.data, X)
    draws && return _hetero_mean_draws(fit, bins)
    return _hetero_mean(fit, bins)
end

function _hetero_mean(fit::HeteroskedasticFit, bins::AbstractMatrix)
    total = length(fit.trees)
    out = zeros(size(bins, 1))
    for d in 1:total, i in axes(bins, 1)
        out[i] += mean_to_original(fit.data.transform, _hetero_sum(fit.trees[d], bins, i)) /
            total
    end
    return out
end

function _hetero_mean_draws(fit::HeteroskedasticFit, bins::AbstractMatrix)
    out = Array{Float64, 3}(undef, fit.nsave, fit.nchains, size(bins, 1))
    for i in axes(bins, 1), c in 1:fit.nchains, d in 1:fit.nsave
        k = (c - 1) * fit.nsave + d
        out[d, c, i] = mean_to_original(fit.data.transform, _hetero_sum(fit.trees[k], bins, i))
    end
    return out
end

"""
    fitted(fit::HeteroskedasticFit)

The posterior mean of the mean function at the training rows, in original
units.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.01:0.02:0.99), 50, 1);

julia> fit = bart_heteroskedastic(X, vec(X); ntrees = 5, ntrees_variance = 3, nsave = 10,
           nburn = 10, seed = 4);

julia> length(fitted(fit))
50
```
"""
fitted(fit::HeteroskedasticFit) = _hetero_mean(fit, fit.data.bins)

"""
    posterior_predictive(fit::HeteroskedasticFit, X; rng = default_rng()) -> Matrix{Float64}

Draws from the posterior predictive distribution at the rows of `X`, in
original units, of size `(nrows, nsave * nchains)` (rows first, draws last,
as [`conditional_variance`](@ref); not the `(nsave, nchains, nrows)` of the
other fit types): for every kept draw, the mean `c + s f(x)` plus a normal
error with that draw's variance `s^2 sigma2 exp(g(x))` (an observation of
weight one). The normal errors come from `rng`.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees, Random

julia> X = reshape(collect(0.01:0.02:0.99), 50, 1);

julia> fit = bart_heteroskedastic(X, vec(X); ntrees = 5, ntrees_variance = 3, nsave = 10,
           nburn = 10, seed = 5);

julia> size(posterior_predictive(fit, X[1:3, :]; rng = Xoshiro(1)))
(3, 10)
```
"""
function posterior_predictive(
        fit::HeteroskedasticFit, X::AbstractMatrix;
        rng::AbstractRNG = default_rng()
    )
    bins = bin_predictors(fit.data, X)
    out = Matrix{Float64}(undef, size(bins, 1), length(fit.trees))
    transform = fit.data.transform
    for d in eachindex(fit.trees), i in axes(bins, 1)
        mean = mean_to_original(transform, _hetero_sum(fit.trees[d], bins, i))
        variance = fit.sigma2[d] * exp(_hetero_sum(fit.variance_trees[d], bins, i))
        out[i, d] = mean + sqrt(variance) * randn(rng)
    end
    return out
end

"""
    credible_interval(fit::HeteroskedasticFit, X; level = 0.95) -> (; lower, upper)

The equal-tailed `level` credible interval of the mean function `c + s f(x)`
at the rows of `X`, from the draws pooled over chains.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.01:0.02:0.99), 50, 1);

julia> fit = bart_heteroskedastic(X, vec(X); ntrees = 5, ntrees_variance = 3, nsave = 20,
           nburn = 10, seed = 5);

julia> ci = credible_interval(fit, X[1:3, :]); all(ci.lower .<= ci.upper)
true
```
"""
credible_interval(fit::HeteroskedasticFit, X::AbstractMatrix; level = 0.95) =
    _draws_interval(_hetero_mean_draws(fit, bin_predictors(fit.data, X)), level)

"""
    predictive_interval(fit::HeteroskedasticFit, X; level = 0.95,
                        rng = Random.default_rng()) -> (; lower, upper)

The equal-tailed `level` interval of the [`posterior_predictive`](@ref
posterior_predictive(::HeteroskedasticFit, ::AbstractMatrix)) draws at each
row: each draw's mean plus a normal error with that draw's conditional
variance at the row.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees, Random

julia> X = reshape(collect(0.01:0.02:0.99), 50, 1);

julia> fit = bart_heteroskedastic(X, vec(X); ntrees = 5, ntrees_variance = 3, nsave = 20,
           nburn = 10, seed = 5);

julia> band = predictive_interval(fit, X[1:3, :]; rng = Xoshiro(1));

julia> all(band.lower .< band.upper)
true
```
"""
function predictive_interval(
        fit::HeteroskedasticFit, X::AbstractMatrix; level = 0.95,
        rng::AbstractRNG = default_rng()
    )
    draws = posterior_predictive(fit, X; rng = rng)
    return _draws_interval(
        reshape(permutedims(draws), size(draws, 2), 1, size(draws, 1)),
        level
    )
end
