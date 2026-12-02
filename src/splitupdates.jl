# The state of a sampler's split prior and the conditional updates of the
# Dirichlet sparse prior. The types are in splitpriors.jl; the derivation is
# summarized there and given in full in design note specs/dirichlet-split-prior.

# ─── The state of a sampler's split prior ───────────────────────────────────

mutable struct _SplitState
    dirichlet::Bool
    # Per predictor: the log weights the tree prior reads (shared with the
    # sampler's `TreePrior`), the group, and the proposal's log weights.
    log_weights::Vector{Float64}
    proposal_log_weights::Vector{Float64}
    group::Vector{Int}
    # Per group: its size, log s, the proposal's log s, the split counts and
    # the Dirichlet shapes of the proposal.
    group_size::Vector{Int}
    log_s::Vector{Float64}
    proposal_log_s::Vector{Float64}
    counts::Vector{Int}
    shape::Vector{Float64}
    concentration::Float64
    update_concentration::Bool
    a::Float64
    b::Float64
    rho::Float64
    proposed::Int
    accepted::Int
    # Backlog gap 24: update s by the data augmentation of Linero (2018,
    # supplement, Algorithm 1). Scratch per group for it: the latent counts
    # (exact integers in Float64, and the log of those drawn in logarithms),
    # and a node's blocked mass and its tail sums.
    augment::Bool
    latent::Vector{Float64}
    log_latent::Vector{Float64}
    node_log_mass::Vector{Float64}
    node_log_tail::Vector{Float64}
end

function _SplitState(prior::DirichletSplitPrior, p::Int)
    groups = prior.groups
    G = maximum(groups)
    sizes = zeros(Int, G)
    for g in groups
        sizes[g] += 1
    end
    log_s = fill(-log(G), G)
    log_weights = Float64[log_s[groups[v]] - log(sizes[groups[v]]) for v in 1:p]
    # Without a fixed concentration the chain starts at alpha = rho a / b,
    # the value at which alpha / (alpha + rho) equals its prior mean
    # a / (a + b).
    alpha = prior.concentration === nothing ? prior.rho * prior.a / prior.b :
            prior.concentration
    return _SplitState(true, log_weights, copy(log_weights), copy(groups), sizes, log_s,
        copy(log_s), zeros(Int, G), zeros(G), alpha, prior.concentration === nothing,
        prior.a, prior.b, prior.rho, 0, 0, prior.augment, zeros(G), fill(-Inf, G),
        fill(-Inf, G), fill(-Inf, G))
end

# A state for the deterministic priors: nothing is updated.
_SplitState(p::Int) = _SplitState(false, Float64[], Float64[], Int[], Int[], Float64[],
    Float64[], Int[], Float64[], 0.0, false, 0.0, 0.0, 0.0, 0, 0, false, Float64[],
    Float64[], Float64[], Float64[])

# The tree prior a sampler uses for a split prior: the base prior with the
# split weights. For the Dirichlet prior the log weights are the state's own
# vector, so an update changes the tree prior in place.
function _tree_prior_with(base::TreePrior, prior::UniformSplitPrior, state::_SplitState)
    return base
end
function _tree_prior_with(base::TreePrior, prior::FixedSplitPrior, state::_SplitState)
    return _tree_prior_unchecked(base, copy(prior.weights), Float64[log(w) for w in prior.weights])
end
function _tree_prior_with(base::TreePrior, prior::DirichletSplitPrior, state::_SplitState)
    base.grid && throw(NotImplementedError("split_prior",
        "DirichletSplitPrior with constraint_policy = :globally_conditioned_prior",
        "DirichletSplitPrior with constraint_policy = :local_legal_rule_prior"))
    return _tree_prior_unchecked(base, nothing, state.log_weights)
end

# log Gamma(shape, 1) variate without underflow: for shape < 1, the boost of
# `_rand_gamma` taken in logarithms, log G(shape + 1) - E / shape.
function _log_rand_gamma(rng::AbstractRNG, shape::Float64)
    shape >= 1 && return log(_rand_gamma(rng, shape))
    return log(_rand_gamma(rng, shape + 1.0)) - randexp(rng) / shape
end

# A Dirichlet draw in logarithms: log s_g = log G_g - log(sum exp(log G)).
function _log_rand_dirichlet!(rng::AbstractRNG, log_s::Vector{Float64}, shape::Vector{Float64})
    top = -Inf
    for g in eachindex(shape)
        log_s[g] = _log_rand_gamma(rng, shape[g])
        top = max(top, log_s[g])
    end
    total = 0.0
    for g in eachindex(shape)
        total += exp(log_s[g] - top)
    end
    normalizer = top + log(total)
    for g in eachindex(shape)
        log_s[g] -= normalizer
    end
    return log_s
end

# The log density of lambda = alpha / (alpha + rho) given log s, up to a
# constant: Beta(a, b) times Dir(s; alpha/G) with alpha = rho lambda / (1 - lambda).
function _log_lambda_density(lambda::Float64, a::Float64, b::Float64, rho::Float64, G::Int,
    sum_log_s::Float64)
    (0 < lambda < 1) || return -Inf
    alpha = rho * lambda / (1 - lambda)
    (isfinite(alpha) && alpha > 0) || return -Inf
    value = (a - 1) * log(lambda) + (b - 1) * log1p(-lambda) + loggamma(alpha) -
            G * loggamma(alpha / G) + (alpha / G - 1) * sum_log_s
    return isnan(value) ? -Inf : value
end

# One slice-sampling update of lambda on (0, 1) by the shrinkage procedure:
# the interval starts as (0, 1) and shrinks toward the current point, which
# is always inside the slice, so the loop ends.
function _slice_lambda(rng::AbstractRNG, lambda0::Float64, a::Float64, b::Float64,
    rho::Float64, G::Int, sum_log_s::Float64)
    level = _log_lambda_density(lambda0, a, b, rho, G, sum_log_s) - randexp(rng)
    lo, hi = 0.0, 1.0
    while true
        lambda = lo + rand(rng) * (hi - lo)
        _log_lambda_density(lambda, a, b, rho, G, sum_log_s) > level && return lambda
        if lambda < lambda0
            lo = lambda
        else
            hi = lambda
        end
        # The interval has shrunk to the current point in floating point.
        hi - lo <= 4 * eps(lambda0) && return lambda0
    end
end

function _update_concentration!(rng::AbstractRNG, state::_SplitState)
    state.update_concentration || return state
    G = length(state.log_s)
    lambda0 = state.concentration / (state.concentration + state.rho)
    lambda = _slice_lambda(rng, lambda0, state.a, state.b, state.rho, G, sum(state.log_s))
    state.concentration = state.rho * lambda / (1 - lambda)
    return state
end

# The split counts of the ensemble by group.
function _split_counts!(state::_SplitState, trees)
    fill!(state.counts, 0)
    for tree_state in trees
        tree = tree_state.tree
        for node in _node_ids(tree)
            (tree.used[node] && !_is_leaf(tree, node)) || continue
            state.counts[state.group[tree.variable[node]]] += 1
        end
    end
    return state.counts
end

# log of prod_u W_u(s) / W_u(s'), over the internal nodes of every tree, with
# W_u the total weight of the variables that have a legal rule at u. A node
# at which every variable has a legal rule contributes zero exactly (both
# totals are one), and is skipped.
#
# Only which variables have a legal rule matters here, never the ranges, so
# the lazy enumeration is used: under `min_leaf_n = 1` it decides each
# variable by `_two_distinct`, which usually stops after a few rows, where
# the full enumeration scans every row of the node for every variable. Both
# give the same mask, count and total weight (and `_enumerate_legal_lazy!`
# falls back to the full enumeration under `min_leaf_n > 1`), so the
# acceptance ratio is the same float. The ranges left unresolved in
# `legal_first` are scratch: every proposal enumerates its node again.
function _log_normalizer_ratio(state::_SplitState, trees, bins::AbstractMatrix,
    prior::TreePrior, legal_first::Vector{Int32}, legal_count::Vector{Int32},
    hist::Vector{Int32})
    p = length(state.log_weights)
    total = 0.0
    for tree_state in trees
        tree = tree_state.tree
        for node in _node_ids(tree)
            (tree.used[node] && !_is_leaf(tree, node)) || continue
            nvariables, current = _enumerate_legal_lazy!(legal_first, legal_count, hist,
                bins, _node_rows(tree_state, node), prior, tree.depth[node])
            nvariables == p && continue
            total += current - _log_sum_weights(state.proposal_log_weights, legal_count)
        end
    end
    return total
end

# One update of the Dirichlet split prior given the trees: the group
# probabilities by the independence Metropolis-Hastings step, then the
# concentration. `prior` is the sampler's tree prior, whose log weights are
# `state.log_weights`.
function _update_split_state!(rng::AbstractRNG, state::_SplitState, trees,
    bins::AbstractMatrix, prior::TreePrior, legal_first::Vector{Int32},
    legal_count::Vector{Int32}, hist::Vector{Int32})
    state.dirichlet || return state
    state.augment && return _augment_split_state!(rng, state, trees, bins, prior,
        legal_first, legal_count, hist)
    G = length(state.log_s)
    counts = _split_counts!(state, trees)
    for g in 1:G
        state.shape[g] = state.concentration / G + counts[g]
    end
    _log_rand_dirichlet!(rng, state.proposal_log_s, state.shape)
    for v in eachindex(state.proposal_log_weights)
        g = state.group[v]
        state.proposal_log_weights[v] = state.proposal_log_s[g] - log(state.group_size[g])
    end
    log_accept = _log_normalizer_ratio(state, trees, bins, prior, legal_first, legal_count,
        hist)
    state.proposed += 1
    if log(rand(rng)) < min(0.0, log_accept)
        copyto!(state.log_s, state.proposal_log_s)
        copyto!(state.log_weights, state.proposal_log_weights)
        state.accepted += 1
    end
    _update_concentration!(rng, state)
    return state
end

# ─── The data augmentation of Linero (2018), backlog gap 24 ─────────────────
#
# Linero (2018, supplement, section S.2, Algorithm 1). Under the package's
# tree prior the rule at internal node `u` takes predictor `v` with mass
# `w_v / P_u`, `P_u` the total weight of the predictors with a legal rule at
# `u` (`V_u`) and `w_v = s_g / n_g` for `v` in group `g`; the conditional of
# `s` is therefore `Dir(s; α/G + c) prod_u 1 / P_u(s)` (design note
# specs/dirichlet-split-prior). Read the rule draw as draws from the whole
# weight vector repeated until one lands in `V_u`: the attempts at `u`
# number `W_u ~ Geometric(P_u)`, and each of the `W_u - 1` failed ones is a
# predictor outside `V_u`, `v` with probability `w_v / Q_u`, `Q_u = 1 - P_u`.
# Summed over those histories the joint of `s` and the failed attempts has
# `s`-marginal the conditional above, and given the failed attempts `A_g` of
# each group, `s ~ Dir(α/G + c + A)`. Drawing the attempts given `s` and the
# trees, then `s` given them, is a Gibbs scan whose `s`-marginal is the exact
# conditional; the attempts are drawn afresh at every update and discarded.
# Eligibility is the package's `V_u` (a legal rule given the rows at `u`
# and `min_leaf_n`), the set over which the tree prior normalizes, so the
# scan targets the package's own conditional (design note
# provenance/dart-augment).
#
# Numbers of failed attempts are kept exactly (integers in Float64) up to
# `_FD_POISSON_NORMAL = 2^52`. When the eligible mass `P_u` is so small that
# a node's count exceeds it, the count is carried as a logarithm and each
# group's share is drawn from the Poisson law of the same mean (with the
# normal and mean-value limits of `_fd_log_poisson`); the relative spread of
# such a count is below 2^-26, as in the fixed-depth model.

# log(-log(1 - P)) for P = exp(log_p) in (0, 1], accurately at both ends:
# -log1p(-P) when P is not close to 1 (equal to P to double precision once P
# is below 2^-60), and -log(Q) from the blocked mass otherwise.
function _log_geometric_rate(log_p::Float64, log_q::Float64)
    log_q == -Inf && return Inf
    log_p < -60 * log(2.0) && return log_p
    log_p < -log(2.0) && return log(-log1p(-exp(log_p)))
    return log(-log_q)
end

# The failed attempts at one internal node: their number given `s`, then
# their split over the groups, added to `state.latent` (exact counts) or
# `state.log_latent` (logarithms). `blocked[v]` is true for the predictors
# without a legal rule at the node; `log_p` and `log_q` are the logs of the
# eligible and blocked weight.
function _draw_failed_attempts!(rng::AbstractRNG, state::_SplitState, blocked,
    log_p::Float64, log_q::Float64)
    G = length(state.log_s)
    log_rate = _log_geometric_rate(log_p, log_q)
    log_rate == Inf && return state
    # Failures before the first success: floor(E / rate), E ~ Exp(1).
    log_failures = log(randexp(rng)) - log_rate
    exact = log_failures < log(_FD_POISSON_NORMAL)
    failures = exact ? floor(exp(log_failures)) : NaN
    exact && failures == 0 && return state
    # Each group's blocked weight at the node, and the tail sums over the
    # groups from g on, in logarithms.
    mass = state.node_log_mass
    fill!(mass, -Inf)
    for v in eachindex(state.log_weights)
        blocked[v] || continue
        g = state.group[v]
        mass[g] = _fd_logaddexp(mass[g], state.log_weights[v])
    end
    if !exact
        for g in 1:G
            mass[g] == -Inf && continue
            draw = _fd_log_poisson(rng, log_failures + mass[g] - log_q)
            state.log_latent[g] = _fd_logaddexp(state.log_latent[g], draw)
        end
        return state
    end
    tail = state.node_log_tail
    running = -Inf
    for g in G:-1:1
        running = _fd_logaddexp(running, mass[g])
        tail[g] = running
    end
    # The multinomial split by successive binomials; the last group with
    # blocked weight takes what remains.
    remaining = failures
    for g in 1:G
        (mass[g] == -Inf || remaining == 0) && continue
        share = mass[g] == tail[g] ? 1.0 : min(1.0, exp(mass[g] - tail[g]))
        count = share >= 1.0 ? remaining : _fd_binomial(rng, remaining, share)
        state.latent[g] += count
        remaining -= count
    end
    return state
end

# One update of the Dirichlet split prior by the data augmentation, then of
# the concentration. Every internal node at which some predictor has no
# legal rule contributes failed attempts; the others contribute none
# (`Q_u = 0`). The draw of `s` is always kept (`accepted == proposed`).
function _augment_split_state!(rng::AbstractRNG, state::_SplitState, trees,
    bins::AbstractMatrix, prior::TreePrior, legal_first::Vector{Int32},
    legal_count::Vector{Int32}, hist::Vector{Int32})
    G = length(state.log_s)
    p = length(state.log_weights)
    counts = _split_counts!(state, trees)
    fill!(state.latent, 0.0)
    fill!(state.log_latent, -Inf)
    blocked = _BlockedMask(legal_count)
    for tree_state in trees
        tree = tree_state.tree
        for node in _node_ids(tree)
            (tree.used[node] && !_is_leaf(tree, node)) || continue
            nvariables, log_p = _enumerate_legal_lazy!(legal_first, legal_count, hist,
                bins, _node_rows(tree_state, node), prior, tree.depth[node])
            nvariables == p && continue
            log_q = _log_sum_weights(state.log_weights, blocked)
            _draw_failed_attempts!(rng, state, blocked, log_p, log_q)
        end
    end
    if all(==(-Inf), state.log_latent)
        for g in 1:G
            state.shape[g] = state.concentration / G + counts[g] + state.latent[g]
        end
        _log_rand_dirichlet!(rng, state.log_s, state.shape)
    else
        # Some count was drawn in logarithms: the shapes in logarithms.
        log_shape = state.proposal_log_s
        for g in 1:G
            log_shape[g] = _fd_logaddexp(
                log(state.concentration / G + counts[g] + state.latent[g]),
                state.log_latent[g])
        end
        _fd_log_rand_dirichlet!(rng, state.log_s, log_shape)
    end
    for v in eachindex(state.log_weights)
        g = state.group[v]
        state.log_weights[v] = state.log_s[g] - log(state.group_size[g])
    end
    copyto!(state.proposal_log_s, state.log_s)
    copyto!(state.proposal_log_weights, state.log_weights)
    state.proposed += 1
    state.accepted += 1
    _update_concentration!(rng, state)
    return state
end

# The predictors without a legal rule at a node, read from the enumeration's
# counts without a copy: `mask[v] > 0` and `mask[v]` (as a Bool) are true
# exactly when `legal_count[v] == 0`.
struct _BlockedMask <: AbstractVector{Bool}
    legal_count::Vector{Int32}
end
Base.size(m::_BlockedMask) = size(m.legal_count)
Base.@propagate_inbounds Base.getindex(m::_BlockedMask, v::Int) = m.legal_count[v] == 0
