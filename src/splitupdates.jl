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
        prior.a, prior.b, prior.rho, 0, 0)
end

# A state for the deterministic priors: nothing is updated.
_SplitState(p::Int) = _SplitState(false, Float64[], Float64[], Int[], Int[], Float64[],
    Float64[], Int[], Float64[], 0.0, false, 0.0, 0.0, 0.0, 0, 0)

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
