# Complementary log-log BART for binary and ordinal outcomes (milestone M7,
# part 4): the native model.
#
# Written for this package from the grouped proportional-hazards (sequential
# complementary log-log) model of ordinal regression and the log-linear tree
# ensemble of Murray (2021), "Log-linear Bayesian additive regression trees
# for multinomial logistic and count regression models", J. Amer. Statist.
# Assoc. 116(534), 756-769, whose leaves `lambda` have `exp(lambda) ~ Gamma`;
# StochTree 0.4.5 fits the same model (`OutcomeModel(link = "cloglog")`,
# after Alam et al. 2025). The provenance record is
# design note provenance/native-cloglog.
#
# Labels y in {0, ..., K-1}. With eta(x) = sum_t lambda_t(x) and cutpoint
# increments gamma_0 = 0, gamma_1, ..., gamma_{K-2},
#
#     P(Y > k | Y >= k, x) = exp(-exp(gamma_k + eta(x))),   k = 0 .. K-2,
#
# so P(Y <= k | x) = 1 - exp(-exp(eta) c_k) with c_k = sum_{j <= k} exp(gamma_j):
# cloglog(P(Y <= k | x)) = log c_k + eta(x). Priors: exp(lambda) ~ Gamma(a,
# rate b) for every leaf, exp(gamma_k) ~ Gamma(a_g, rate b_g) for k >= 1.
#
# Data augmentation. For y < K-1, 1 - exp(-r) = int_0^1 r exp(-r z) dz with
# r = exp(gamma_y + eta), so with seg_y = sum_{j < y} exp(gamma_j) the
# complete-data likelihood of observation i is
#
#     [y < K-1] exp(gamma_y + eta) exp(-exp(eta) z exp(gamma_y)) * exp(-exp(eta) seg_y),
#
# 0 < z < 1, and integrating z gives P(Y = y | x) back. Hence the
# conditionals of one Gibbs sweep:
#
#   z_i | . ~ Exp(rate exp(gamma_y + eta_i)) truncated to (0, 1)   (y_i < K-1);
#   for tree t with the others fixed, w_i = exp(eta_{-t}(x_i)) ([y<K-1] z_i
#     exp(gamma_y) + seg_y) and s_i = [y_i < K-1]: a leaf with rows S has
#     theta = exp(lambda) with likelihood theta^{S_s} exp(-theta S_w), so
#     theta | . ~ Gamma(a + S_s, rate b + S_w) and, up to factors that do not
#     depend on the partition, its integrated likelihood is
#       a log b - lgamma(a) + lgamma(a + S_s) - (a + S_s) log(b + S_w);
#   exp(gamma_k) | . ~ Gamma(a_g + A_k, rate b_g + B_k), A_k = #{y = k},
#     B_k = sum_{y = k} z exp(eta) + sum_{y > k} exp(eta)   (k >= 1).
#
# The tree structure is updated by the package's grow and prune
# Metropolis-Hastings step with that integrated likelihood, then its leaves
# drawn. Every block is an exact conditional, so the chain leaves the
# posterior invariant.

"""
    CloglogFit

The result of [`bart_cloglog`](@ref): posterior draws of a complementary
log-log model for a binary or ordinal outcome.

- `data`: the [`BARTData`](@ref) of the predictors.
- `trees`: one vector of trees per kept draw; leaf values are the log-scale
  `lambda`. The draws of chain `c` are `(c - 1) * nsave + 1` to `c * nsave`.
- `gamma`: the cutpoint increments per draw, `(K - 1) × (nsave * nchains)`;
  the first row is zero.
- `labels`: the `K` category labels, in order (column `k` of
  [`class_probabilities`](@ref) is `labels[k]`).
- `leaf_shape`, `leaf_rate`, `cutpoint_shape`, `cutpoint_rate`: the priors.
- `seed`, `nsave`, `nburn`, `nthin`, `nchains`.
- `ngfr`, `num_features_subsample`: the grow-from-root warm-start sweeps per
  chain and their feature subsample (`0` and `nothing` without them).
- `nosplit_penalty`: XBART's multiplier of the "no split" weight in those
  sweeps (`1.0` without it).

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.01:0.02:0.99), 50, 1); y = Int.(vec(X) .> 0.5);

julia> fit = bart_cloglog(X, y; ntrees = 5, nsave = 10, nburn = 10, seed = 1);

julia> fit isa CloglogFit, fit.labels, size(fit.gamma)
(true, [0, 1], (1, 10))
```
"""
struct CloglogFit
    data::BARTData{Float64}
    trees::Vector{Vector{Tree{Float64}}}
    gamma::Matrix{Float64}
    labels::Vector{Int}
    leaf_shape::Float64
    leaf_rate::Float64
    cutpoint_shape::Float64
    cutpoint_rate::Float64
    seed::Union{Nothing, UInt64}
    nsave::Int
    nburn::Int
    nthin::Int
    nchains::Int
    # Grow-from-root warm-start sweeps per chain and their feature subsample
    # (fit format 5).
    ngfr::Int
    num_features_subsample::Union{Nothing, Int}
    # XBART's no-split multiplier of those sweeps (fit format 11).
    nosplit_penalty::Float64
end

function Base.show(io::IO, fit::CloglogFit)
    print(
        io, "CloglogFit(", _draws_label(fit.nsave, fit.nchains), ", ",
        length(first(fit.trees)), " trees, ",
        length(fit.labels), " categories)"
    )
    return nothing
end

# Integer labels with consecutive distinct values: the zero-based codes and
# the labels themselves.
function _cloglog_labels(y)
    y isa AbstractVector || throw(
        ArgumentError(
            "y must be a vector of integer labels, got $(typeof(y))"
        )
    )
    values = Vector{Int}(undef, length(y))
    for (i, v) in enumerate(y)
        (v isa Real && !(v isa Bool) && isfinite(v) && isinteger(v)) || throw(
            ArgumentError(
                "a cloglog response must hold integer labels, got $(repr(v)) at $i"
            )
        )
        values[i] = Int(v)
    end
    distinct = sort!(unique(values))
    length(distinct) >= 2 || throw(
        ArgumentError(
            "a cloglog response needs at least two categories, got $(repr(distinct))"
        )
    )
    all(==(1), diff(distinct)) || throw(
        ArgumentError(
            "the labels of a cloglog response must be consecutive integers, got $(repr(distinct))"
        )
    )
    low = first(distinct)
    return (values .- low, distinct)
end

# The sampler's state: trees, the linear predictor eta at the training rows,
# the latents, the cutpoint increments and their cumulative sums seg
# (seg[k + 1] = sum_{j < k} exp(gamma_j)), and the per-row terms w and s of the
# tree update.
mutable struct _CloglogState{R <: AbstractRNG}
    const data::BARTData{Float64}
    const prior::TreePrior
    const proposal::GrowPruneProposal
    const trees::Vector{TreeState{Float64}}
    const workspace::ProposalWorkspace{Float64}
    const zero_residual::Vector{Float64}
    const codes::Vector{Int}
    const K::Int
    const a::Float64
    const b::Float64
    const ag::Float64
    const bg::Float64
    const eta::Vector{Float64}
    const z::Vector{Float64}
    const gamma::Vector{Float64}
    const seg::Vector{Float64}
    const w::Vector{Float64}
    const s::Vector{Float64}
    const rng::R
end

function _cloglog_seg!(st::_CloglogState)
    st.seg[1] = 0.0
    for k in 2:st.K
        st.seg[k] = st.seg[k - 1] + exp(st.gamma[k - 1])
    end
    return st
end

# Exp(rate) truncated to (0, 1), by inversion.
@inline function _rand_truncated_exponential(rng::AbstractRNG, rate::Float64)
    (isfinite(rate) && rate > 0) || throw(
        NumericalStateError(
            "the rate of a latent variable of the cloglog model is $rate"
        )
    )
    return -log1p(rand(rng) * expm1(-rate)) / rate
end

function _cloglog_latents!(st::_CloglogState)
    for i in eachindex(st.z)
        y = st.codes[i]
        st.z[i] = y == st.K - 1 ? 1.0 :
            _rand_truncated_exponential(st.rng, exp(st.gamma[y + 1] + st.eta[i]))
    end
    return st
end

function _cloglog_leaf_terms(st::_CloglogState, rows)
    S_s = 0.0
    S_w = 0.0
    for i in rows
        S_s += st.s[i]
        S_w += st.w[i]
    end
    return (S_s, S_w)
end

function _cloglog_leaf_log_marginal(st::_CloglogState, rows)
    S_s, S_w = _cloglog_leaf_terms(st, rows)
    a, b = st.a, st.b
    return a * log(b) - loggamma(a) + loggamma(a + S_s) - (a + S_s) * log(b + S_w)
end

function _cloglog_apply!(st::_CloglogState, t::Int, sign::Float64)
    state = st.trees[t]
    for leaf in leaves(state.tree)
        lambda = state.tree.value[leaf]
        for i in _node_rows(state, leaf)
            st.eta[i] += sign * lambda
        end
    end
    return nothing
end

function _cloglog_structure_step!(st::_CloglogState, t::Int)
    state = st.trees[t]
    ws = st.workspace
    trace = propose!(
        st.rng, state, ws, st.data, st.prior, st.proposal, st.zero_residual,
        1.0, 1.0
    )
    trace.move === :none && return false
    node = trace.node
    if trace.move === :grow
        count = Int(state.count[node])
        nleft = ws.nleft
        from = _cloglog_leaf_log_marginal(st, _node_rows(state, node))
        to = _cloglog_leaf_log_marginal(st, view(ws.scratch, 1:nleft)) +
            _cloglog_leaf_log_marginal(st, view(ws.scratch, (nleft + 1):count))
    else
        tree = state.tree
        from = _cloglog_leaf_log_marginal(st, _node_rows(state, tree.left[node])) +
            _cloglog_leaf_log_marginal(st, _node_rows(state, tree.right[node]))
        to = _cloglog_leaf_log_marginal(st, _node_rows(state, node))
    end
    log_accept = (to - from) + trace.log_prior_ratio + trace.log_q_reverse - trace.log_q_forward
    isnan(log_accept) && throw(
        NumericalStateError(
            "the log acceptance ratio of a $(trace.move) of the cloglog model is NaN"
        )
    )
    accepted = log(rand(st.rng)) < min(0.0, log_accept)
    accepted ? commit!(state, ws) : rollback!(state, ws)
    return accepted
end

function _cloglog_draw_leaves!(st::_CloglogState, t::Int)
    state = st.trees[t]
    for leaf in leaves(state.tree)
        S_s, S_w = _cloglog_leaf_terms(st, _node_rows(state, leaf))
        state.tree.value[leaf] = log(_rand_gamma(st.rng, st.a + S_s)) - log(st.b + S_w)
    end
    return nothing
end

function _cloglog_trees!(st::_CloglogState)
    for t in eachindex(st.trees)
        _cloglog_apply!(st, t, -1.0)
        for i in eachindex(st.w)
            y = st.codes[i]
            below = y < st.K - 1
            st.s[i] = below ? 1.0 : 0.0
            st.w[i] = exp(st.eta[i]) * (
                (below ? st.z[i] * exp(st.gamma[y + 1]) : 0.0) +
                    st.seg[y + 1]
            )
        end
        _cloglog_structure_step!(st, t)
        _cloglog_draw_leaves!(st, t)
        _cloglog_apply!(st, t, 1.0)
    end
    return st
end

function _cloglog_cutpoints!(st::_CloglogState)
    K = st.K
    K == 2 && return st
    A = zeros(K - 1)
    B = zeros(K - 1)
    for i in eachindex(st.codes)
        y = st.codes[i]
        e = exp(st.eta[i])
        y < K - 1 && (A[y + 1] += 1.0; B[y + 1] += st.z[i] * e)
        for k in 1:y
            B[k] += e
        end
    end
    for k in 2:(K - 1)
        st.gamma[k] = log(_rand_gamma(st.rng, st.ag + A[k])) - log(st.bg + B[k])
    end
    return _cloglog_seg!(st)
end

# One sweep: latents, trees, cutpoints.
function _cloglog_sweep!(st::_CloglogState)
    _cloglog_latents!(st)
    _cloglog_trees!(st)
    _cloglog_cutpoints!(st)
    return st
end

# The per-row terms w and s of tree t's update, with tree t removed from eta.
function _cloglog_tree_terms!(st::_CloglogState, t::Int)
    _cloglog_apply!(st, t, -1.0)
    for i in eachindex(st.w)
        y = st.codes[i]
        below = y < st.K - 1
        st.s[i] = below ? 1.0 : 0.0
        st.w[i] = exp(st.eta[i]) * (
            (below ? st.z[i] * exp(st.gamma[y + 1]) : 0.0) +
                st.seg[y + 1]
        )
    end
    return st
end

# A grow-from-root sweep (backlog gap 11; derivation in
# design note provenance/grow-from-root-models): the latents, then every tree
# regrown from the root given the latents and the other trees, the split
# weights using the integrated likelihood of `_cloglog_leaf_log_marginal` (a
# `_GFRGammaKernel` with x = s, y = w and both scales 1) and its leaves drawn
# from their gamma conditionals, then the cutpoints, as in `_cloglog_sweep!`.
function _cloglog_gfr_sweep!(
        st::_CloglogState, workspace::_GFRKernelWorkspace,
        subsample::Union{Nothing, Int}
    )
    _cloglog_latents!(st)
    for t in eachindex(st.trees)
        _cloglog_tree_terms!(st, t)
        kernel = _GFRGammaKernel(st.s, st.w, 1.0, 1.0, st.a, st.b)
        st.trees[t] = _gfr_model_tree(
            st.rng, st.data, st.prior, kernel, workspace, subsample,
            st.zero_residual
        )
        _cloglog_draw_leaves!(st, t)
        _cloglog_apply!(st, t, 1.0)
    end
    _cloglog_cutpoints!(st)
    return st
end

"""
    bart_cloglog(X, y; ntrees = 50, nsave = 1000, nburn = 1000, nthin = 1,
                 alpha = 0.95, beta = 2.0, min_leaf_n = 1, max_depth = nothing,
                 leaf_prior_calibration = 1.5, leaf_shape = nothing, leaf_rate = nothing,
                 cutpoint_shape = 2.0, cutpoint_rate = 2.0, cutpoints = nothing,
                 ngfr = 0, num_features_subsample = nothing, nosplit_penalty = 1.0,
                 seed = nothing, rng = nothing) -> CloglogFit

Fit BART with a complementary log-log link to a binary or ordinal outcome.
`y` holds integer labels whose distinct values are consecutive (for example
0 and 1, or 1 to 5); with the `K` categories in order,

    P(Y <= k-th category | x) = 1 - exp(-exp(eta(x)) c_k),   c_k = exp(g_1) + ... + exp(g_k),

for `k = 1 .. K - 1`, where `eta(x)` is a sum of `ntrees` trees and `g_1 = 0`:
category `k` has the discrete hazard `1 - exp(-exp(g_k + eta(x)))`, a grouped
proportional-hazards model, and `cloglog(P(Y <= k-th | x)) = log c_k + eta(x)`.
For two categories, `P(Y = first label | x) = 1 - exp(-exp(eta(x)))`. A leaf `lambda` has the
prior `exp(lambda) ~ Gamma(leaf_shape, rate leaf_rate)` and each free
increment `exp(g_k) ~ Gamma(cutpoint_shape, rate cutpoint_rate)`. By default
`leaf_shape = m / c^2 + 1/2` and `leaf_rate = m / c^2` with `m = ntrees` and
`c = leaf_prior_calibration`: then `eta` has prior mean close to zero and
prior standard deviation close to `c` (the moments of a sum of `m` log-gamma
variables, `m trigamma(shape) ≈ c^2`, the calibration StochTree uses for its
variance forest). StochTree's cloglog model fixes `leaf_shape = leaf_rate = 2`
whatever the number of trees, which gives `eta` the prior mean
`m (digamma(2) - log 2) ≈ -0.27 m`; pass those values to reproduce its prior.
The increments' default prior, shape and rate 2, is StochTree's.

The sampler is exact data augmentation (see the file header of
`src/cloglog.jl` and the documentation page): each sweep draws truncated
exponential latent variables, then every tree by the package's grow and
prune step with its leaves integrated and then its leaves from their gamma
conditionals, then the free increments. `nburn` sweeps are discarded and
`nsave` kept, one every `nthin`, in each of `nchains` chains (run in
parallel when Julia has several threads; a seed alone reproduces the run).
Without `seed` or `rng` the run is unseeded and the drawn seed recorded.
With `ngfr > 0` each chain first runs `ngfr` grow-from-root sweeps
([`grow_from_root!`](@ref)): the latent variables, then every tree regrown
from the root with its leaves' gamma prior integrated out of the split
weights given the latents, then the increments. They are an approximate
warm start and are never kept; `num_features_subsample` subsamples the
predictors of each regrown tree, and `nosplit_penalty` multiplies the weight
of "no split" in those sweeps (XBART's no-split penalty; see
[`grow_from_root!`](@ref)), changing the warm start, not the posterior;
given other than one without `ngfr > 0` it raises `ArgumentError`.
Observation weights and change and swap moves are not offered: the model
has no noise variance for a weight to scale. Passing `weights` or
`weight_convention` other than `nothing` raises a `NotImplementedError`
naming the keyword.

Read the fit with [`class_probabilities`](@ref), `predict(fit, X)` (the
posterior mean class probabilities) and `fitted(fit)`.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.005:0.01:0.995), 100, 1);

julia> y = [x < 0.3 ? 1 : x < 0.7 ? 2 : 3 for x in vec(X)];

julia> fit = bart_cloglog(X, y; ntrees = 10, nsave = 200, nburn = 200, seed = 1)
CloglogFit(200 draws, 10 trees, 3 categories)

julia> p = predict(fit, [0.1; 0.9;;]);

julia> p[1, 1] > 0.5, p[2, 3] > 0.5
(true, true)
```
"""
function bart_cloglog(
        X::AbstractMatrix, y::AbstractVector; ntrees = 50, nsave = 1000,
        nburn = 1000, nthin = 1, nchains = 1, alpha = 0.95, beta = 2.0, min_leaf_n = 1, max_depth = nothing,
        leaf_prior_calibration::Real = 1.5, leaf_shape = nothing, leaf_rate = nothing,
        cutpoint_shape = 2.0, cutpoint_rate = 2.0, cutpoints = nothing, ngfr = 0,
        num_features_subsample = nothing, nosplit_penalty = 1.0, seed = nothing,
        rng = nothing, weights = nothing, weight_convention = nothing
    )
    _refuse_observation_weights(
        "bart_cloglog", weights, weight_convention; planned = true,
        reason = "the model has no noise variance for a weight to scale"
    )
    draws = _check_integer("nsave", nsave; min = 1)
    warmup = _check_integer("nburn", nburn; min = 0)
    step = _check_integer("nthin", nthin; min = 1)
    m = _check_integer("ntrees", ntrees; min = 1)
    (isfinite(leaf_prior_calibration) && leaf_prior_calibration > 0) || throw(
        ArgumentError(
            "leaf_prior_calibration must be positive and finite, got $leaf_prior_calibration"
        )
    )
    a = leaf_shape === nothing ? m / leaf_prior_calibration^2 + 0.5 :
        Float64(_check_positive("leaf_shape", leaf_shape))
    b = leaf_rate === nothing ? m / leaf_prior_calibration^2 :
        Float64(_check_positive("leaf_rate", leaf_rate))
    ag = Float64(_check_positive("cutpoint_shape", cutpoint_shape))
    bg = Float64(_check_positive("cutpoint_rate", cutpoint_rate))
    codes, labels = _cloglog_labels(y)
    K = length(labels)
    data = BARTData(X, Float64.(codes); cutpoints = cutpoints)
    prior = TreePrior(;
        alpha = alpha, beta = beta, min_leaf_n = min_leaf_n,
        max_depth = max_depth
    )
    chains = _check_integer("nchains", nchains; min = 1)
    warm = _check_integer("ngfr", ngfr; min = 0)
    _check_subsample_needs_gfr("num_features_subsample", num_features_subsample, warm)
    penalty = _check_nosplit_penalty("nosplit_penalty", nosplit_penalty)
    _check_penalty_needs_gfr("nosplit_penalty", penalty, warm)
    subsample = _check_features_subsample(
        "num_features_subsample", num_features_subsample,
        size(data.bins, 2)
    )
    streams, realized_seed = _chain_streams(seed, rng, chains)
    n = length(codes)
    function run_chain(c)
        zero_residual = zeros(n)
        trees = [TreeState(data, prior) for _ in 1:m]
        foreach(t -> refresh_leaf_stats!(t, zero_residual), trees)
        st = _CloglogState(
            data, prior, GrowPruneProposal(), trees, ProposalWorkspace(data),
            zero_residual, codes, K, a, b, ag, bg, zeros(n), zeros(n), zeros(K - 1), zeros(K),
            zeros(n), zeros(n), streams[c]
        )
        _cloglog_seg!(st)
        if warm > 0
            workspace = _GFRKernelWorkspace(data, 2; nosplit_penalty = penalty)
            for _ in 1:warm
                _cloglog_gfr_sweep!(st, workspace, subsample)
            end
        end
        for _ in 1:warmup
            _cloglog_sweep!(st)
        end
        kept = Vector{Vector{Tree{Float64}}}(undef, draws)
        gamma = Matrix{Float64}(undef, K - 1, draws)
        for d in 1:draws
            for _ in 1:step
                _cloglog_sweep!(st)
            end
            kept[d] = [deepcopy(t.tree) for t in st.trees]
            gamma[:, d] = st.gamma
        end
        return (trees = kept, gamma = gamma)
    end
    parts = _run_chains(run_chain, chains)
    return CloglogFit(
        data, _pool_chains([p.trees for p in parts]),
        _pool_chains_last([p.gamma for p in parts]), labels, a, b, ag, bg, realized_seed, draws,
        warmup, step, chains, warm, subsample, penalty
    )
end

# Class probabilities of draw d for the linear predictor eta, into out[1:K].
function _cloglog_probabilities!(
        out::AbstractVector{Float64}, gamma::AbstractVector{Float64},
        eta::Float64
    )
    K = length(gamma) + 1
    e = exp(eta)
    cumulative = 0.0
    survival = 1.0
    for k in 1:(K - 1)
        cumulative += exp(gamma[k])
        next = exp(-e * cumulative)
        out[k] = survival - next
        survival = next
    end
    out[K] = survival
    return out
end

function _cloglog_draws(fit::CloglogFit, bins::AbstractMatrix)
    nrows = size(bins, 1)
    K = length(fit.labels)
    out = Array{Float64}(undef, nrows, K, length(fit.trees))
    for d in eachindex(fit.trees), i in 1:nrows
        eta = 0.0
        for tree in fit.trees[d]
            eta += tree.value[leaf_node(tree, bins, i)]
        end
        _cloglog_probabilities!(view(out, i, :, d), view(fit.gamma, :, d), eta)
    end
    return out
end

"""
    class_probabilities(fit::CloglogFit, Xnew; level = 0.95) -> (; probability, lower, upper)

For a cloglog fit, the posterior mean and equal-tailed `level` credible
interval of each category's probability at each row of `Xnew`, as
`nrows × K` matrices (column `k` is `fit.labels[k]`).

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.01:0.02:0.99), 50, 1); y = Int.(vec(X) .> 0.5);

julia> fit = bart_cloglog(X, y; ntrees = 5, nsave = 20, nburn = 20, seed = 2);

julia> s = class_probabilities(fit, [0.2; 0.8;;]);

julia> size(s.probability), all(s.lower .<= s.probability .<= s.upper)
((2, 2), true)
```
"""
function class_probabilities(fit::CloglogFit, Xnew; level = 0.95)
    probability = _check_level(level)
    out = _cloglog_draws(fit, bin_predictors(fit.data, Xnew))
    nrows, K, _ = size(out)
    mean = zeros(nrows, K)
    lower = zeros(nrows, K)
    upper = zeros(nrows, K)
    tail = (1 - probability) / 2
    for i in 1:nrows, k in 1:K
        column = sort!(vec(out[i, k, :]))
        mean[i, k] = sum(column) / length(column)
        lower[i, k] = _sorted_quantile(column, tail)
        upper[i, k] = _sorted_quantile(column, 1 - tail)
    end
    return (probability = mean, lower = lower, upper = upper)
end

"""
    predict(fit::CloglogFit, Xnew; draws = false)

The posterior mean probability of each category at each row of `Xnew`, a
`nrows × K` matrix whose column `k` is `fit.labels[k]`; each row sums to one.
With `draws = true`, the draws of the probabilities, an array of size
`(nsave, nchains, nrows, K)`.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.01:0.02:0.99), 50, 1); y = Int.(vec(X) .> 0.5);

julia> fit = bart_cloglog(X, y; ntrees = 5, nsave = 20, nburn = 20, seed = 3);

julia> sum(predict(fit, [0.3;;])) ≈ 1
true

julia> size(predict(fit, [0.3;;]; draws = true))
(20, 1, 1, 2)
```
"""
function predict(fit::CloglogFit, Xnew::AbstractMatrix; draws::Bool = false)
    out = _cloglog_draws(fit, bin_predictors(fit.data, Xnew))
    draws || return dropdims(sum(out; dims = 3); dims = 3) ./ length(fit.trees)
    nrows, K, _ = size(out)
    # (nrows, K, nsave * nchains) -> (nsave, nchains, nrows, K)
    return permutedims(reshape(out, nrows, K, fit.nsave, fit.nchains), (3, 4, 1, 2))
end

"""
    fitted(fit::CloglogFit) -> Matrix{Float64}

The posterior mean category probabilities at the training rows, `n × K`.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.01:0.02:0.99), 50, 1); y = Int.(vec(X) .> 0.5);

julia> fit = bart_cloglog(X, y; ntrees = 5, nsave = 20, nburn = 20, seed = 4);

julia> size(fitted(fit))
(50, 2)
```
"""
fitted(fit::CloglogFit) =
    dropdims(sum(_cloglog_draws(fit, fit.data.bins); dims = 3); dims = 3) ./ length(fit.trees)
