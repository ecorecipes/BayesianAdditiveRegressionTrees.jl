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
    # (exact integers, in Float64 while their sum is at most 2^53 and in
    # BigInt beyond, decision 0020), and a node's blocked mass and its tail
    # sums.
    augment::Bool
    latent::Vector{Float64}
    big_latent::Vector{BigInt}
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
    return _SplitState(
        true, log_weights, copy(log_weights), copy(groups), sizes, log_s,
        copy(log_s), zeros(Int, G), zeros(G), alpha, prior.concentration === nothing,
        prior.a, prior.b, prior.rho, 0, 0, prior.augment, zeros(G), [BigInt(0) for _ in 1:G],
        fill(-Inf, G), fill(-Inf, G)
    )
end

# A state for the deterministic priors: nothing is updated.
_SplitState(p::Int) = _SplitState(
    false, Float64[], Float64[], Int[], Int[], Float64[],
    Float64[], Int[], Float64[], 0.0, false, 0.0, 0.0, 0.0, 0, 0, false, Float64[],
    BigInt[], Float64[], Float64[]
)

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
    base.grid && throw(
        NotImplementedError(
            "split_prior",
            "DirichletSplitPrior with constraint_policy = :globally_conditioned_prior",
            "DirichletSplitPrior with constraint_policy = :local_legal_rule_prior"
        )
    )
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
function _log_lambda_density(
        lambda::Float64, a::Float64, b::Float64, rho::Float64, G::Int,
        sum_log_s::Float64
    )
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
function _slice_lambda(
        rng::AbstractRNG, lambda0::Float64, a::Float64, b::Float64,
        rho::Float64, G::Int, sum_log_s::Float64
    )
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
    return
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
function _log_normalizer_ratio(
        state::_SplitState, trees, bins::AbstractMatrix,
        prior::TreePrior, legal_first::Vector{Int32}, legal_count::Vector{Int32},
        hist::Vector{Int32}
    )
    p = length(state.log_weights)
    total = 0.0
    for tree_state in trees
        tree = tree_state.tree
        for node in _node_ids(tree)
            (tree.used[node] && !_is_leaf(tree, node)) || continue
            nvariables, current = _enumerate_legal_lazy!(
                legal_first, legal_count, hist,
                bins, _node_rows(tree_state, node), prior, tree.depth[node]
            )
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
function _update_split_state!(
        rng::AbstractRNG, state::_SplitState, trees,
        bins::AbstractMatrix, prior::TreePrior, legal_first::Vector{Int32},
        legal_count::Vector{Int32}, hist::Vector{Int32}
    )
    state.dirichlet || return state
    state.augment && return _augment_split_state!(
        rng, state, trees, bins, prior,
        legal_first, legal_count, hist
    )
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
    log_accept = _log_normalizer_ratio(
        state, trees, bins, prior, legal_first, legal_count,
        hist
    )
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
# Numbers of failed attempts are exact integers (decision 0020). A node's
# count is drawn in Float64 while it is below `_AUGMENT_FLOAT_LIMIT = 2^52`,
# and split over the groups by successive Float64 binomials. When the
# eligible mass `P_u` is so small that the count reaches the limit, the count
# and its split are drawn exactly in BigInt by the samplers of the next
# section; a group's running sum moves to BigInt once it would pass 2^53,
# beyond which a Float64 does not hold every integer.

const _AUGMENT_FLOAT_LIMIT = 2.0^52
const _AUGMENT_SUM_LIMIT = 2.0^53

# log(-log(1 - P)) for P = exp(log_p) in (0, 1], accurately at both ends:
# -log1p(-P) when P is not close to 1 (equal to P to double precision once P
# is below 2^-60), and -log(Q) from the blocked mass otherwise.
function _log_geometric_rate(log_p::Float64, log_q::Float64)
    log_q == -Inf && return Inf
    log_p < -60 * log(2.0) && return log_p
    log_p < -log(2.0) && return log(-log1p(-exp(log_p)))
    return log(-log_q)
end

# Adds `count` failed attempts to group `g`, exactly: in Float64 while the
# sum stays at most 2^53 (every term is then exact), in BigInt otherwise.
function _add_latent!(state::_SplitState, g::Int, count::Float64)
    if state.latent[g] <= _AUGMENT_SUM_LIMIT - count
        state.latent[g] += count
    else
        state.big_latent[g] += BigInt(state.latent[g]) + BigInt(count)
        state.latent[g] = 0.0
    end
    return state
end

# The failed attempts at one internal node: their number given `s`, then
# their split over the groups, added to `state.latent` and
# `state.big_latent`. `blocked[v]` is true for the predictors without a
# legal rule at the node; `log_p` and `log_q` are the logs of the eligible
# and blocked weight. `limit` is `_AUGMENT_FLOAT_LIMIT` except in the tests,
# which lower it to run the BigInt path on small counts.
function _draw_failed_attempts!(
        rng::AbstractRNG, state::_SplitState, blocked,
        log_p::Float64, log_q::Float64; limit::Float64 = _AUGMENT_FLOAT_LIMIT
    )
    G = length(state.log_s)
    log_rate = _log_geometric_rate(log_p, log_q)
    log_rate == Inf && return state
    # Failures before the first success: floor(E / rate), E ~ Exp(1).
    log_failures = log(randexp(rng)) - log_rate
    exact = log_failures < log(limit)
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
    tail = state.node_log_tail
    running = -Inf
    for g in G:-1:1
        running = _fd_logaddexp(running, mass[g])
        tail[g] = running
    end
    if exact
        # The multinomial split by successive binomials; the last group with
        # blocked weight takes what remains.
        remaining = failures
        for g in 1:G
            (mass[g] == -Inf || remaining == 0) && continue
            share = mass[g] == tail[g] ? 1.0 : min(1.0, exp(mass[g] - tail[g]))
            count = share >= 1.0 ? remaining : _fd_binomial(rng, remaining, share)
            _add_latent!(state, g, count)
            remaining -= count
        end
        return state
    end
    # The count reached the limit: given E / rate >= limit, E - limit * rate
    # is again Exp(1) (the exponential law is memoryless), so the count is
    # the limit plus a fresh geometric count of the same rate, drawn exactly.
    remaining = BigInt(limit) + _big_geometric(rng, log_rate)
    # The same successive binomials in BigInt. Group g takes Binomial(rest,
    # w_g / T_g), T_g the blocked weight of the groups from g on; of that
    # probability and its complement T_(g+1) / T_g the smaller is the one
    # drawn, so that both are accurate to double precision in relative terms
    # however small they are.
    for g in 1:G
        (mass[g] == -Inf || iszero(remaining)) && continue
        rest = g == G ? -Inf : tail[g + 1]
        count = if rest == -Inf
            remaining
        elseif mass[g] <= rest
            _big_binomial(rng, remaining, exp(mass[g] - tail[g]))
        else
            remaining - _big_binomial(rng, remaining, exp(rest - tail[g]))
        end
        state.big_latent[g] += count
        remaining -= count
    end
    return state
end

# One update of the Dirichlet split prior by the data augmentation, then of
# the concentration. Every internal node at which some predictor has no
# legal rule contributes failed attempts; the others contribute none
# (`Q_u = 0`). The draw of `s` is always kept (`accepted == proposed`).
function _augment_split_state!(
        rng::AbstractRNG, state::_SplitState, trees,
        bins::AbstractMatrix, prior::TreePrior, legal_first::Vector{Int32},
        legal_count::Vector{Int32}, hist::Vector{Int32}
    )
    G = length(state.log_s)
    p = length(state.log_weights)
    counts = _split_counts!(state, trees)
    fill!(state.latent, 0.0)
    for g in 1:G
        iszero(state.big_latent[g]) || (state.big_latent[g] = BigInt(0))
    end
    blocked = _BlockedMask(legal_count)
    for tree_state in trees
        tree = tree_state.tree
        for node in _node_ids(tree)
            (tree.used[node] && !_is_leaf(tree, node)) || continue
            nvariables, log_p = _enumerate_legal_lazy!(
                legal_first, legal_count, hist,
                bins, _node_rows(tree_state, node), prior, tree.depth[node]
            )
            nvariables == p && continue
            log_q = _log_sum_weights(state.log_weights, blocked)
            _draw_failed_attempts!(rng, state, blocked, log_p, log_q)
        end
    end
    if all(iszero, state.big_latent)
        for g in 1:G
            state.shape[g] = state.concentration / G + counts[g] + state.latent[g]
        end
        _log_rand_dirichlet!(rng, state.log_s, state.shape)
    else
        # Some group's count is a BigInt: each shape, α/G plus an exact
        # integer, is rounded once to the Float64 of its logarithm (it may be
        # beyond the Float64 range), and the Dirichlet is drawn from the log
        # shapes.
        log_shape = state.proposal_log_s
        for g in 1:G
            total = state.big_latent[g] + BigInt(state.latent[g]) + counts[g]
            log_shape[g] = setprecision(BigFloat, 128) do
                Float64(log(BigFloat(state.concentration / G) + total))
            end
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

# ─── Exact draws of large counts (decision 0020) ────────────────────────────
#
# Three samplers for counts beyond the Float64 integers. Each compares
# uniform variates with probabilities; every comparison is exact, and every
# probability is computed in BigFloat with at least 100 correct bits (the
# Float64 samplers above have 53). No surrogate law is used (no Poisson or
# normal approximation), and the parts of a multinomial sum to its total.
#
# `_exact_bernoulli(rng, p)`: U < p for U uniform on [0, 1), compared digit
# by digit in base 2^64 with the finite binary expansion of p (a Float64 or
# a BigFloat), a digit of U drawn only while the previous ones tie; the
# probability is p exactly.
#
# `_big_geometric(rng, λ)`: F with P(F >= k) = q^k, q = exp(-λ), from its
# binary digits, which are independent. With k = sum_j b_j 2^j,
# P(F = k) = (1 - q) q^k = (1 - q) prod_j (q^(2^j))^(b_j), and
# prod_{j >= 0} (1 + q^(2^j)) = 1 / (1 - q) (every k >= 0 has exactly one
# binary expansion), so P(F = k) = prod_j (q^(2^j))^(b_j) / (1 + q^(2^j)):
# the digits are independent, b_j ~ Bernoulli(1 / (1 + exp(2^j λ))). A digit
# with 2^j λ < 2^-129 has probability within 2^-130 of 1/2 and is drawn as a
# fair bit (all of them at once, uniform on 0:2^j0 - 1); the digits with
# 2^j λ > 150 are all zero with probability above 1 - 2^-200 and are not
# drawn. F costs O(log2(1 / λ)) operations.
#
# `_big_binomial(rng, n, p)`: Binomial(n, p) for a BigInt n, by rejection
# from an envelope that the log-concavity of the binomial makes valid (the
# construction for log-concave laws of Devroye 1986, Non-Uniform Random
# Variate Generation, chapter VII, in a discrete form). With m the mode,
# floor((n + 1) p) computed exactly, and g(j) = log f(m + j) - log f(m),
# concave in j with maximum g(0) = 0: g(j) <= 0, and for j >= t >= 1,
# g(j) <= (j / t) g(t) (a concave function lies below the extension of its
# chord from 0 to t); the same holds on the left. The envelope is f(m) for
# |j| < t and f(m) exp(-λ± |j|) beyond, λ± = -g(±t) / t lowered by a factor
# 1 - 2^-64 so that rounding cannot put it below f; t = max(2, ceil(sd)),
# so that λ± > 0 even when two modes tie, and about two proposals in five
# are accepted. A proposal is uniform on the flat part, or t plus a
# `_big_geometric` of rate λ± on a tail, accepted with probability
# f(k) / envelope(k); log f comes from `loggamma` in BigFloat with
# log2(n) + 160 bits, which leaves more than 100 correct bits after the
# cancellation of terms of size n log n.

const _BIG_GEOMETRIC_PRECISION = 192
const _BIG_BINOMIAL_EXTRA_BITS = 160

function _exact_bernoulli(rng::AbstractRNG, p::Union{Float64, BigFloat})
    isnan(p) && throw(NumericalStateError("Bernoulli probability is NaN"))
    p > 0 || return false
    p < 1 || return true
    # p = numerator * 2^power exactly (power < 0), as base-2^64 digits.
    numerator, power, _ = Base.decompose(p)
    ndigits64 = cld(-power, 64)
    scaled = BigInt(numerator) << (64 * ndigits64 + power)
    for i in (ndigits64 - 1):-1:0
        digit = UInt64(scaled >> (64 * i) & typemax(UInt64))
        u = rand(rng, UInt64)
        u == digit || return u < digit
    end
    return false
end

function _big_geometric(rng::AbstractRNG, log_rate::Float64)
    isfinite(log_rate) || throw(
        NumericalStateError(
            "geometric log rate is not finite: $log_rate"
        )
    )
    rate = setprecision(BigFloat, _BIG_GEOMETRIC_PRECISION) do
        exp(BigFloat(log_rate))
    end
    return _big_geometric(rng, rate)
end

function _big_geometric(rng::AbstractRNG, rate::BigFloat)
    (isfinite(rate) && rate > 0) || throw(
        NumericalStateError(
            "geometric rate is not a positive finite number: $rate"
        )
    )
    return setprecision(BigFloat, _BIG_GEOMETRIC_PRECISION) do
        # rate is in [2^e, 2^(e + 1)), so 2^j rate < 2^-129 for j < j0.
        j0 = max(0, -129 - exponent(rate))
        count = j0 == 0 ? BigInt(0) : rand(rng, BigInt(0):((BigInt(1) << j0) - 1))
        j = j0
        while true
            x = ldexp(rate, j)
            x > 150 && break
            _exact_bernoulli(rng, 1 / (1 + exp(x))) && (count += BigInt(1) << j)
            j += 1
        end
        return count
    end
end

function _big_binomial(rng::AbstractRNG, n::BigInt, p::Float64)
    n >= 0 || throw(NumericalStateError("binomial size is negative: $n"))
    0 <= p <= 1 || throw(
        NumericalStateError(
            "binomial probability is not in [0, 1]: $p"
        )
    )
    (iszero(n) || p == 0) && return BigInt(0)
    p == 1 && return n
    return setprecision(BigFloat, ndigits(n; base = 2) + _BIG_BINOMIAL_EXTRA_BITS) do
        _big_binomial_rejection(rng, n, p)
    end
end

# The rejection step of `_big_binomial`, at the precision it sets.
function _big_binomial_rejection(rng::AbstractRNG, n::BigInt, p::Float64)
    exact_p = Rational{BigInt}(p)
    m = min(n, fld((n + 1) * numerator(exact_p), denominator(exact_p)))
    big_p = BigFloat(p)
    logit = log(big_p) - log1p(-big_p)
    log_fm = loggamma(BigFloat(m + 1)) + loggamma(BigFloat(n - m + 1))
    # log f(k) - log f(m).
    log_ratio(k) = log_fm - loggamma(BigFloat(k + 1)) - loggamma(BigFloat(n - k + 1)) +
        (k - m) * logit
    t = max(BigInt(2), BigInt(ceil(sqrt(n * big_p * (1 - big_p)))))
    lo = max(BigInt(0), m - t + 1)
    hi = min(n, m + t - 1)
    flat = BigFloat(hi - lo + 1)
    lower = 1 - BigFloat(2)^-64
    rate_right = m + t <= n ? -log_ratio(m + t) / t * lower : BigFloat(Inf)
    rate_left = m - t >= 0 ? -log_ratio(m - t) / t * lower : BigFloat(Inf)
    # The envelope's mass on a tail relative to f(m): sum_{j >= t} exp(-λ j).
    tail_mass(rate) = isinf(rate) ? BigFloat(0) : exp(-rate * t) / -expm1(-rate)
    mass_right = tail_mass(rate_right)
    total = flat + mass_right + tail_mass(rate_left)
    while true
        u = rand(rng, BigFloat) * total
        if u < flat
            k = rand(rng, lo:hi)
            log_envelope = BigFloat(0)
        else
            right = u < flat + mass_right
            rate = right ? rate_right : rate_left
            j = t + _big_geometric(rng, rate)
            k = right ? m + j : m - j
            0 <= k <= n || continue
            log_envelope = -rate * j
        end
        log(rand(rng, BigFloat)) < log_ratio(k) - log_envelope && return k
    end
    return
end

# The predictors without a legal rule at a node, read from the enumeration's
# counts without a copy: `mask[v] > 0` and `mask[v]` (as a Bool) are true
# exactly when `legal_count[v] == 0`.
struct _BlockedMask <: AbstractVector{Bool}
    legal_count::Vector{Int32}
end
Base.size(m::_BlockedMask) = size(m.legal_count)
Base.@propagate_inbounds Base.getindex(m::_BlockedMask, v::Int) = m.legal_count[v] == 0
