# Split-variable priors and a sampled leaf variance on the fixed-depth
# (heap-layout) model (backlog gap 7 of the feature-superset audit).
#
# The update of the Dirichlet split probabilities is ported from bartz 0.14.0
# (https://github.com/bartz-org/bartz, PyPI sdist bartz-0.14.0.tar.gz,
# SHA-256 6739c7db0e73407ab978bea747025a2929d6c04cd872ffbbe80241a16741bae4),
# Copyright (c) 2024-2026 The Bartz Contributors, MIT License (notice in
# THIRD_PARTY_NOTICES.md): the data augmentation of bartz/mcmcstep/_step.py
# (`sample_s_augmentation`, `log_blocked_mass_tree`, `step_s` with
# `SparseConfig(augment = True)`, bartz's default), which accounts exactly for
# the variables that have no cutpoint left at a node, and the weighted choice
# of the split variable (bartz/mcmcstep/_moves.py: `choose_variable` with
# `log_s`). Changed: the eligible mass of every node is computed directly in
# Float64 logarithms instead of bartz's float32 top-k bookkeeping; predictors
# with no cutpoint at all are blocked at every node (bartz normalizes its
# probabilities over the predictors with a cutpoint, which drops their factor
# from the conditional; recorded as a divergence); predictor groups (the
# package's `DirichletSplitPrior(; groups)`) are supported; the concentration
# is drawn by the package's exact slice sampler (src/splitupdates.jl) instead
# of bartz's gridded approximation of its conditional (`step_theta`); the
# split probabilities are updated from the first sweep (bartz starts at half
# the burn-in). The Poisson variates are the package's own (Knuth's exact
# gamma-binomial recursion). Provenance:
# design note provenance/fixed-depth-split-priors; the derivation is the
# addendum of design note specs/dirichlet-split-prior.
#
# The model is that of `FixedDepthSampler` with `min_leaf_n = 0`: the grid
# prior, whose rule mass at node `u` is `w_v / e_u(w) / K_uv` with `e_u` the
# total weight of the predictors that have a cutpoint left at `u`. It is
# normalized for every weight vector, so the conditional of the group
# probabilities `s` given the trees is
#
#     p(s | T) ∝ Dir(s; α/G) prod_u w_{v_u}(s) / e_u(s).
#
# Writing `1 / e_u = sum_k (1 - e_u)^k` (the number of draws from the whole
# weight vector rejected before an eligible one) and splitting each rejected
# draw over the blocked predictors, the rejected draws at node `u` on
# predictor `v` are Poisson with mean `lambda_u w_v / e_u` given
# `lambda_u ~ Exp(1)`; given those counts `A`, `s ~ Dir(α/G + c + A_g)`.
# The two steps are a Gibbs scan on `(s, A, lambda)` that leaves the exact
# conditional of `s` invariant.

mutable struct _FDSplit
    kind::Symbol                     # :uniform, :fixed or :dirichlet
    log_weights::Vector{Float64}     # per predictor (empty for :uniform)
    state::Union{Nothing, _SplitState}
    log_blocked::Vector{Float64}     # scratch: per predictor
    eligible::Vector{Bool}           # scratch: per predictor
    log_shape::Vector{Float64}       # scratch: per group
end

function _FDSplit(prior::UniformSplitPrior, p::Int)
    return _FDSplit(:uniform, Float64[], nothing, Float64[], Bool[], Float64[])
end
function _FDSplit(prior::FixedSplitPrior, p::Int)
    return _FDSplit(
        :fixed, Float64[log(w) for w in prior.weights], nothing, Float64[],
        Bool[], Float64[]
    )
end
function _FDSplit(prior::DirichletSplitPrior, p::Int)
    state = _SplitState(prior, p)
    # The proposal's log weights share the state's vector: an update changes
    # the weights the proposal reads.
    return _FDSplit(
        :dirichlet, state.log_weights, state, fill(-Inf, p), zeros(Bool, p),
        zeros(length(state.log_s))
    )
end

#     _fd_weighted_available(rng, log_w, var, cut, ncuts, node) -> (v, l, r)
#
# A predictor with an eligible cutpoint at `node`, chosen with probability
# proportional to `exp(log_w[v])` among them, and its eligible range `l:(r -
# 1)`. One uniform variate; the masses are summed in index order from the
# largest, so that tiny weights neither underflow nor overflow.
function _fd_weighted_available(
        rng::AbstractRNG, log_w::Vector{Float64},
        var::AbstractVector, cut::AbstractVector, ncuts::AbstractVector, node::Integer
    )
    top = -Inf
    for v in eachindex(ncuts)
        l, r = _fd_split_range(var, cut, ncuts, node, v)
        l < r && (top = max(top, log_w[v]))
    end
    total = 0.0
    for v in eachindex(ncuts)
        l, r = _fd_split_range(var, cut, ncuts, node, v)
        l < r && (total += exp(log_w[v] - top))
    end
    target = rand(rng) * total
    cumulative = 0.0
    chosen = (0, Int32(0), Int32(0))
    for v in eachindex(ncuts)
        l, r = _fd_split_range(var, cut, ncuts, node, v)
        l < r || continue
        cumulative += exp(log_w[v] - top)
        chosen = (v, l, r)
        cumulative > target && return chosen
    end
    chosen[1] == 0 && error("internal error: no eligible variable at node $node")
    return chosen
end

# ─── Poisson variates ───────────────────────────────────────────────────────
#
# Exact methods (Knuth, The Art of Computer Programming, vol. 2, 3rd ed.,
# section 3.4.1, algorithms for the Poisson and binomial distributions by
# gamma and beta variates, after Ahrens and Dieter 1974): the count is kept
# as a Float64, exact up to 2^53. The augmentation counts can be far larger
# (a node whose eligible mass is tiny), so they are carried as logarithms, as
# bartz does: above a mean of 2^52 the count is drawn from its normal
# approximation (its relative spread is below 2^-26 and its skewness below
# that), and above 2^106 it is its mean, whose relative spread 2^-53 is below
# the resolution of a Float64 (bartz: float32 and 10^20). The same bound
# makes a gamma variate of a larger shape equal to its shape.

const _FD_POISSON_NORMAL = 2.0^52
const _FD_LOG_HUGE = 106 * log(2.0)

# Poisson(mu) by sequential inversion, for a small mean.
function _fd_poisson_small(rng::AbstractRNG, mu::Float64)
    u = rand(rng)
    k = 0
    p = exp(-mu)
    total = p
    while u > total
        k += 1
        p *= mu / k
        total += p
        # Guard against the tail lost to rounding: the remaining mass is
        # below the spacing of `total` near one.
        p == 0 && break
    end
    return Float64(k)
end

# Binomial(n, p) for an integer `n >= 0` (as a Float64) by the beta recursion.
function _fd_binomial(rng::AbstractRNG, n::Float64, p::Float64)
    count = 0.0
    while n > 32
        a = floor(n / 2) + 1
        b = n + 1 - a
        ga = _rand_gamma(rng, a)
        x = ga / (ga + _rand_gamma(rng, b))
        if x >= p
            n = a - 1
            p = p / x
        else
            count += a
            n = b - 1
            p = (p - x) / (1 - x)
        end
    end
    for _ in 1:Int(n)
        count += rand(rng) < p
    end
    return count
end

function _fd_poisson(rng::AbstractRNG, mu::Float64)
    (isfinite(mu) && mu >= 0) || throw(
        NumericalStateError(
            "Poisson mean is not a nonnegative finite number: $mu"
        )
    )
    mu == 0 && return 0.0
    count = 0.0
    while mu > 16
        m = floor(7 * mu / 8)
        x = _rand_gamma(rng, m)
        if x < mu
            count += m
            mu -= x
        else
            return count + _fd_binomial(rng, m - 1, mu / x)
        end
    end
    return count + _fd_poisson_small(rng, mu)
end

# log of a Poisson(exp(log_mu)) variate (-Inf for zero), for any finite
# `log_mu`.
function _fd_log_poisson(rng::AbstractRNG, log_mu::Float64)
    isnan(log_mu) && throw(NumericalStateError("Poisson log mean is NaN"))
    log_mu > _FD_LOG_HUGE && return log_mu
    mu = exp(log_mu)
    mu > _FD_POISSON_NORMAL && return log(mu + sqrt(mu) * randn(rng))
    return log(_fd_poisson(rng, mu))
end

_fd_logaddexp(a::Float64, b::Float64) =
    a == -Inf ? b : b == -Inf ? a : max(a, b) + log1p(exp(-abs(a - b)))

# A Dirichlet draw in logarithms from log shapes: log s_g = log G_g - log(sum
# exp(log G)), with G_g ~ Gamma(shape_g), equal to its shape above 2^106.
function _fd_log_rand_dirichlet!(
        rng::AbstractRNG, log_s::Vector{Float64},
        log_shape::Vector{Float64}
    )
    top = -Inf
    for g in eachindex(log_shape)
        log_s[g] = log_shape[g] > _FD_LOG_HUGE ? log_shape[g] :
            _log_rand_gamma(rng, exp(log_shape[g]))
        top = max(top, log_s[g])
    end
    total = 0.0
    for g in eachindex(log_shape)
        total += exp(log_s[g] - top)
    end
    normalizer = top + log(total)
    for g in eachindex(log_shape)
        log_s[g] -= normalizer
    end
    return log_s
end

# ─── The update of the Dirichlet split probabilities ───────────────────────

#     _fd_log_eligible!(eligible, log_w, var, cut, ncuts, node) -> (log_e, all)
#
# Marks in `eligible` the predictors with a cutpoint left at `node` and
# returns the log of their total weight `e_u` and whether every predictor is
# eligible (then `log_e` is not computed and is 0).
function _fd_log_eligible!(
        eligible::Vector{Bool}, log_w::Vector{Float64},
        var::AbstractVector, cut::AbstractVector, ncuts::AbstractVector, node::Integer
    )
    top = -Inf
    all_eligible = true
    for v in eachindex(ncuts)
        l, r = _fd_split_range(var, cut, ncuts, node, v)
        eligible[v] = l < r
        all_eligible &= eligible[v]
        eligible[v] && (top = max(top, log_w[v]))
    end
    all_eligible && return (0.0, true)
    total = 0.0
    for v in eachindex(ncuts)
        eligible[v] && (total += exp(log_w[v] - top))
    end
    return (top + log(total), false)
end

#     _fd_update_split!(rng, s)
#
# One update of the split probabilities of a heap sampler `s` (fields `split`,
# `var`, `cut`, `ncuts`, `max_depth`) given its trees, by the augmentation of
# bartz `sample_s_augmentation` and `step_s`, then of the concentration by
# slice sampling. Does nothing without a Dirichlet split prior.
function _fd_update_split!(rng::AbstractRNG, s)
    split = s.split
    split.kind === :dirichlet || return nothing
    state = split.state
    p = length(s.ncuts)
    G = length(state.log_s)
    ninternal = _fd_ninternal(s.max_depth)
    lw = state.log_weights
    blocked = split.log_blocked
    eligible = split.eligible
    fill!(state.counts, 0)
    fill!(blocked, -Inf)
    for t in axes(s.cut, 2)
        var = view(s.var, :, t)
        cut = view(s.cut, :, t)
        for u in 1:ninternal
            cut[u] == 0 && continue
            state.counts[state.group[var[u]]] += 1
            # A node where every predictor is eligible has e_u = 1 and blocks
            # nothing.
            log_e, all_eligible = _fd_log_eligible!(eligible, lw, var, cut, s.ncuts, u)
            all_eligible && continue
            # bartz `log_blocked_mass_tree`: lambda_u / e_u, lambda_u ~ Exp(1),
            # added to every blocked predictor.
            weight = log(randexp(rng)) - log_e
            for v in 1:p
                eligible[v] && continue
                blocked[v] = _fd_logaddexp(blocked[v], weight)
            end
        end
    end
    # The rejected draws of group g are Poisson with mean
    # (s_g / n_g) sum_{v in g} blocked_v (bartz: `s.log_s + log_blocked_mass`),
    # added to the conjugate shape in logarithms.
    log_shape = split.log_shape
    for g in 1:G
        log_shape[g] = log(state.concentration / G + state.counts[g])
    end
    for g in 1:G
        top = -Inf
        for v in 1:p
            state.group[v] == g && (top = max(top, blocked[v]))
        end
        top == -Inf && continue
        total = 0.0
        for v in 1:p
            state.group[v] == g && (total += exp(blocked[v] - top))
        end
        log_rate = state.log_s[g] - log(state.group_size[g]) + top + log(total)
        log_shape[g] = _fd_logaddexp(log_shape[g], _fd_log_poisson(rng, log_rate))
    end
    _fd_log_rand_dirichlet!(rng, state.log_s, log_shape)
    for v in 1:p
        g = state.group[v]
        lw[v] = state.log_s[g] - log(state.group_size[g])
    end
    state.proposed += 1
    state.accepted += 1
    _update_concentration!(rng, state)
    return nothing
end

# ─── A sampled leaf variance ────────────────────────────────────────────────

# The number of leaves of the heap trees `cut` (with `leaf` the values, the
# first index the node) and the sum of their squared values, in Float64.
function _fd_leaf_sumsq(cut::AbstractMatrix, leaf::AbstractMatrix, max_depth::Int)
    ninternal = _fd_ninternal(max_depth)
    count = 0
    total = 0.0
    for t in axes(cut, 2), node in 1:_fd_nnodes(max_depth)
        (node == 1 || cut[node >> 1, t] != 0) || continue
        (node <= ninternal && cut[node, t] != 0) && continue
        count += 1
        x = Float64(leaf[node, t])
        total += x * x
    end
    return count, total
end

# tau2 | leaves ~ InverseGamma(a + L / 2, b + S / 2) (src/leafscale.jl; bartz
# `step_leaf_prior_cov_inv` in the univariate case, whose Gamma prior on the
# leaf precision with `sigma_mu_df` degrees of freedom is the inverse gamma
# with shape `sigma_mu_df / 2`).
function _fd_step_leaf_variance!(s)
    s.leaf_prior === nothing && return nothing
    shape, scale = s.leaf_prior
    count, sumsq = _fd_leaf_sumsq(s.cut, s.leaf, s.max_depth)
    tau2 = draw_leaf_variance(s.rng, shape, scale, count, sumsq)
    T = typeof(s.leaf_precision)
    precision = T(inv(tau2))
    (isfinite(precision) && precision > 0) || throw(
        NumericalStateError(
            "leaf precision $precision from the leaf variance draw $tau2 is not positive and " *
                "finite in $T"
        )
    )
    s.leaf_variance = tau2
    s.leaf_precision = precision
    return nothing
end
