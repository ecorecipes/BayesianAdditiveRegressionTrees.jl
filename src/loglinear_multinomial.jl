# Log-linear multinomial logistic BART (decision 0021, item 2; backlog gap 22,
# item 3).
#
# Written for this package from Murray, J. S. (2021), "Log-linear Bayesian
# additive regression trees for multinomial logistic and count regression
# models", J. Amer. Statist. Assoc. 116(534), 756-769 (sections 2.1, 3, 4.1 to
# 4.3) and its supplement (sections S.1.1 and S.1.2). No implementation of the
# model was read. The provenance record is
# design note provenance/loglinear-multinomial.
#
# Model. Row i (a distinct covariate value x_i) has y_ij observations in
# category j, n_i = sum_j y_ij >= 1, and
#
#     P(category j | x) = f_j(x) / sum_l f_l(x),   log f_j(x) = sum_h mu_jh(x),
#
# a sum of m trees per category, every category with its own trees. The
# model is left unidentified (no reference category; supplement S.1.1):
# only the ratios f_j / f_l are identified, and every summary is of those.
#
# Leaf prior (section 4.1). lambda = exp(mu) ~ P(c, d), the equal mixture of
# W and 1/W with W ~ Gamma(c, rate d):
#
#     p(lambda) = [GIG(lambda | -c, 2d, 0) + GIG(lambda | c, 0, 2d)] / 2,
#
# with GIG(lambda | eta, chi, psi) ∝ lambda^(eta - 1) exp(-(chi / lambda +
# psi lambda) / 2) and normaliser
#
#     Z(eta, chi, psi) = 2 (chi / psi)^(eta / 2) K_eta(sqrt(chi psi))   (chi, psi > 0),
#     Z(eta, 0, psi)   = Gamma(eta) (2 / psi)^eta,   Z(-c, chi, 0) = Gamma(c) (2 / chi)^c.
#
# (The extracted text of the paper loses the minus signs; the first
# component must have index -c for its stochastic representation 1/W to
# hold, and then both components have normaliser Gamma(c) d^(-c).) log mu is
# symmetric about 0, E(log lambda) = psi0(c) - log d and Var(log lambda) =
# psi1(c) + (psi0(c) - log d)^2 (supplement, proof of Proposition 4.1, psi0
# and psi1 the digamma and trigamma functions). Calibration (Proposition
# 4.1 with the root that minimises d): psi1(c) = a0^2 / m and d =
# exp(psi0(c)), so each tree contributes variance a0^2 / m and log f_j(x) is
# approximately N(0, a0^2); the log odds between two categories are then
# approximately N(0, 2 a0^2) (section 4.3, default a0 = 3.5 / sqrt(2)).
#
# Data augmentation (section 3.1, equation (8)). With phi_i | y, f ~
# Gamma(n_i, rate sum_j f_j(x_i)) the augmented likelihood is, up to factors
# free of f,
#
#     prod_i phi_i^(n_i - 1) / Gamma(n_i) prod_j f_j(x_i)^(y_ij) exp(-phi_i f_j(x_i)),
#
# and integrating phi_i gives the multinomial likelihood back. Given phi the
# categories are independent, each with a likelihood of the form (4).
#
# Tree update (Algorithm 1, section 4.2). For tree h of category j with
# the other trees fixed, f_(h)(x_i) = exp(sum_{l != h} mu_jl(x_i)), and a leaf
# with rows A has r = sum_A y_ij and s = sum_A phi_i f_(h)(x_i). The leaf
# likelihood is lambda^r exp(-s lambda), so integrating the P(c, d) prior
# (equation (16), each factor derived here from the mixture):
#
#     M(r, s) = [Z(r - c, 2d, 2s) + Z(r + c, 0, 2(d + s))] / (2 Gamma(c) d^(-c)),
#
# and the leaf's conditional is the mixture
#
#     pi GIG(r - c, 2d, 2s) + (1 - pi) Gamma(c + r, rate d + s),
#     pi = Z(r - c, 2d, 2s) / [Z(r - c, 2d, 2s) + Z(r + c, 0, 2(d + s))].
#
# The structure is updated by the package's grow, prune, change and swap
# Metropolis-Hastings moves (Chipman, George and McCulloch 1998, as the
# paper says) with the integrated likelihood prod over leaves of M(r, s),
# then every leaf is drawn from its conditional. A sweep draws every phi_i,
# then every tree of every category in turn. Every block is an exact
# conditional or an exact Metropolis-Hastings step.
#
# Numerical methods, this package's own (the paper does not state them):
#
# - log K_nu(x) by the trapezoidal rule on K_nu(x) = int_0^inf exp(-x cosh t)
#   cosh(nu t) dt (DLMF 10.32.9), an entire even integrand, for which the
#   rule on a grid through 0 converges geometrically; the step is halved
#   until two successive sums agree to 64 ulps.
# - GIG draws on the log scale, u = log lambda, whose density
#   exp(eta u - a e^(-u) - b e^u) is strictly log-concave: rejection from
#   the envelope of three tangents (at the mode and at the mode +- sqrt(2)
#   times the curvature scale), which bounds a concave function from above,
#   so the accepted draws are exact.
# - c from psi1(c) = a0^2 / m by bisection on log c (psi1 is decreasing).

"""
    LogLinearMultinomialFit

The result of [`bart_loglinear_multinomial`](@ref): posterior draws of
Murray's (2021) log-linear multinomial logistic BART model.

- `data`: the [`BARTData`](@ref) of the predictors.
- `trees`: one entry per kept draw; `trees[d][j]` holds the `ntrees` trees
  of category `j`, whose leaf values are `mu = log(lambda)`. The draws of
  chain `c` are `(c - 1) * nsave + 1` to `c * nsave`.
- `categories`: the `K` category labels; column `k` of
  [`class_probabilities`](@ref) and `predict` is `categories[k]`.
- `ntrees`: the trees per category.
- `a0`: the prior scale of each category's log function, and `leaf_shape`
  and `leaf_rate`: the parameters `c` and `d` of the leaf prior calibrated
  from it.
- `alpha`, `beta`: the tree prior's split probability parameters.
- `move_weights`: the weights of the grow, prune, change and swap moves.
- `acceptance`: proposed and accepted moves of each type, pooled over
  categories, chains and all sweeps (burn-in included).
- `seed`, `nsave`, `nburn`, `nthin`, `nchains`.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.01:0.02:0.99), 50, 1); y = Int.(vec(X) .> 0.5);

julia> fit = bart_loglinear_multinomial(X, y; ntrees = 5, nsave = 10, nburn = 10, seed = 1);

julia> fit isa LogLinearMultinomialFit, fit.categories, length(fit.trees[1])
(true, [0, 1], 2)
```
"""
struct LogLinearMultinomialFit
    data::BARTData{Float64}
    trees::Vector{Vector{Vector{Tree{Float64}}}}
    categories::Vector
    ntrees::Int
    a0::Float64
    leaf_shape::Float64
    leaf_rate::Float64
    alpha::Float64
    beta::Float64
    move_weights::NTuple{4,Float64}
    acceptance::NamedTuple{(:grow_proposed, :grow_accepted, :prune_proposed,
            :prune_accepted, :change_proposed, :change_accepted, :swap_proposed,
            :swap_accepted),NTuple{8,Int}}
    seed::Union{Nothing,UInt64}
    nsave::Int
    nburn::Int
    nthin::Int
    nchains::Int
end

function Base.show(io::IO, fit::LogLinearMultinomialFit)
    print(io, "LogLinearMultinomialFit(", _draws_label(fit.nsave, fit.nchains), ", ",
        fit.ntrees, " trees per category, ", length(fit.categories), " categories)")
    return nothing
end

# ─── Special functions ──────────────────────────────────────────────────────

# log(cosh(y)) for y >= 0 without overflow.
@inline _llm_log_cosh(y::Float64) = y + log1p(exp(-2y)) - log(2.0)

# g(t) - g(tm) for the log integrand g(t) = -z cosh(t) + log cosh(v t) of
# log K_v(z), negated (a drop, >= 0 near the mode), without cancellation
# between the two large -z cosh terms: cosh t - cosh tm = 2 sinh((t + tm) / 2)
# sinh((t - tm) / 2).
@inline _llm_drop(t::Float64, tm::Float64, v::Float64, z::Float64) =
    2z * sinh((t + tm) / 2) * sinh((t - tm) / 2) - v * (t - tm) -
    log1p(exp(-2v * t)) + log1p(exp(-2v * tm))

# The trapezoidal sum with step h over the grid points k h in [lo, hi] of
# exp(g - g(tm)) for the even extension of g: the point t = 0 has weight 1/2.
function _llm_trapezoid(h::Float64, lo::Float64, hi::Float64, tm::Float64, v::Float64,
    z::Float64)
    k0 = max(0, floor(Int, lo / h))
    k1 = ceil(Int, hi / h)
    total = 0.0
    for k in k0:k1
        term = exp(-_llm_drop(k * h, tm, v, z))
        total += k == 0 ? term / 2 : term
    end
    return total * h
end

# log K_nu(x), the modified Bessel function of the second kind, for real `nu`
# and `x > 0`, by the trapezoidal rule on DLMF 10.32.9 (see the file header).
function _llm_log_besselk(nu::Real, x::Real)
    v = abs(Float64(nu))
    z = Float64(x)
    (isfinite(v) && isfinite(z) && z > 0) || throw(ArgumentError(
        "log K_nu(x) needs a finite order and a positive finite argument, got nu = $nu, " *
        "x = $x"))
    # The mode of the integrand on t >= 0: 0 when nu^2 <= x (then g is
    # decreasing), else the root of nu tanh(nu t) = x sinh(t), bracketed by
    # [0, asinh(nu / x)].
    tm = 0.0
    if v * v > z
        lo, hi = 0.0, asinh(v / z)
        for _ in 1:2000
            mid = (lo + hi) / 2
            (mid <= lo || mid >= hi) && break
            if v * tanh(v * mid) - z * sinh(mid) > 0
                lo = mid
            else
                hi = mid
            end
        end
        tm = (lo + hi) / 2
    end
    gm = -z * cosh(tm) + _llm_log_cosh(v * tm)
    # A width over which the integrand falls by a factor between e and e^4.
    curvature = z * cosh(tm) - v * v / cosh(v * tm)^2
    w = curvature > 0 ? clamp(1 / sqrt(curvature), 1e-12, 1e3) : 1.0
    while _llm_drop(tm + w, tm, v, z) < 1 && w < 1e3
        w *= 2
    end
    while _llm_drop(tm + w, tm, v, z) > 4 && w > 1e-12
        w /= 2
    end
    # The range outside which every term is below exp(-60) of the largest.
    right = w
    while _llm_drop(tm + right, tm, v, z) < 60
        right *= 2
    end
    left = 0.0
    if tm > 0
        left = w
        while left < tm && _llm_drop(tm - left, tm, v, z) < 60
            left *= 2
        end
        left = min(left, tm)
    end
    lo, hi = tm - left, tm + right
    h = w / 4
    previous = _llm_trapezoid(h, lo, hi, tm, v, z)
    for _ in 1:12
        h /= 2
        current = _llm_trapezoid(h, lo, hi, tm, v, z)
        abs(current - previous) <= 64 * eps(current) && return gm + log(current)
        previous = current
    end
    throw(NumericalStateError(
        "the trapezoidal rule for log K_$nu($x) did not converge"))
end

# log Z(r - c, 2d, 2s) and log Z(r + c, 0, 2(d + s)) of the leaf conditional
# (file header), for s > 0.
@inline function _llm_log_z_pair(r::Float64, s::Float64, c::Float64, d::Float64)
    eta = r - c
    log_z1 = log(2.0) + eta / 2 * (log(d) - log(s)) + _llm_log_besselk(eta, 2 * sqrt(d * s))
    log_z2 = loggamma(c + r) - (c + r) * log(d + s)
    return (log_z1, log_z2)
end

@inline _llm_logaddexp(a::Float64, b::Float64) =
    a > b ? a + log1p(exp(b - a)) : b + log1p(exp(a - b))

# log M(r, s) = log int lambda^r exp(-s lambda) p(lambda | c, d) dlambda, the
# integrated likelihood of a leaf with count `r` and rate `s` under the P(c, d)
# prior (equation (16) of Murray 2021 without its tree-free factor). A leaf
# with no rows (`r = s = 0`) has log M = 0.
function _llm_leaf_log_marginal(r::Float64, s::Float64, c::Float64, d::Float64)
    if s == 0
        r == 0 || throw(NumericalStateError(
            "a leaf of the log-linear multinomial model has count $r and rate 0"))
        return 0.0
    end
    log_z1, log_z2 = _llm_log_z_pair(r, s, c, d)
    return _llm_logaddexp(log_z1, log_z2) - log(2.0) - (loggamma(c) - c * log(d))
end

# A draw of `u = log(lambda)` for `lambda ~ GIG(eta, 2a, 2b)`, `a, b > 0`: `u` has
# the strictly log-concave density proportional to `exp(eta u - a e^(-u) - b e^u)`,
# sampled by rejection from a three-tangent envelope (file header).
function _llm_rand_log_gig(rng::AbstractRNG, eta::Float64, a::Float64, b::Float64)
    (a > 0 && b > 0 && isfinite(a) && isfinite(b) && isfinite(eta)) || throw(
        NumericalStateError("a GIG draw needs a, b > 0, got eta = $eta, a = $a, b = $b"))
    h(u) = eta * u - a * exp(-u) - b * exp(u)
    dh(u) = eta + a * exp(-u) - b * exp(u)
    root = sqrt(eta * eta + 4 * a * b)
    m = eta >= 0 ? log((eta + root) / (2 * b)) : log(2 * a / (root - eta))
    sigma = 1 / sqrt(a * exp(-m) + b * exp(m))
    delta = sqrt(2.0) * sigma
    u1, u3 = m - delta, m + delta
    g1, g3 = dh(u1), dh(u3)
    (g1 > 0 && g3 < 0) || throw(NumericalStateError(
        "the GIG envelope is degenerate (eta = $eta, a = $a, b = $b)"))
    hm = h(m)
    z1 = u1 + (hm - h(u1)) / g1
    z2 = u3 + (hm - h(u3)) / g3
    mass_left = 1 / g1
    mass_mid = z2 - z1
    mass_right = -1 / g3
    total = mass_left + mass_mid + mass_right
    while true
        p = rand(rng) * total
        if p < mass_left
            u = z1 - randexp(rng) / g1
            envelope = hm + g1 * (u - z1)
        elseif p < mass_left + mass_mid
            u = z1 + rand(rng) * mass_mid
            envelope = hm
        else
            u = z2 + randexp(rng) / (-g3)
            envelope = hm + g3 * (u - z2)
        end
        -randexp(rng) <= h(u) - envelope && return u
    end
end

# A draw of mu = log(lambda) from the P(c, d) prior.
_llm_rand_prior_leaf(rng::AbstractRNG, c::Float64, d::Float64) =
    (rand(rng) < 0.5 ? 1.0 : -1.0) * (log(_rand_gamma(rng, c)) - log(d))

# A draw of mu = log(lambda) from the conditional of a leaf with count `r` and
# rate `s`: the mixture of GIG(r - c, 2d, 2s) and Gamma(c + r, d + s) of the file
# header.
function _llm_draw_leaf(rng::AbstractRNG, r::Float64, s::Float64, c::Float64, d::Float64)
    s == 0 && return _llm_rand_prior_leaf(rng, c, d)
    log_z1, log_z2 = _llm_log_z_pair(r, s, c, d)
    log_pi = log_z1 - _llm_logaddexp(log_z1, log_z2)
    -randexp(rng) < log_pi && return _llm_rand_log_gig(rng, r - c, d, s)
    return log(_rand_gamma(rng, c + r)) - log(d + s)
end

# The leaf prior P(c, d) with Var(log lambda) = a0^2 / m (Murray 2021,
# Proposition 4.1 with the root that minimises d): trigamma(c) = a0^2 / m and
# d = exp(digamma(c)).
function _llm_calibrate(a0::Float64, m::Int)
    v = a0^2 / m
    (isfinite(v) && v > 0) || throw(ArgumentError(
        "a0^2 / ntrees must be positive and finite, got $v"))
    lo, hi = -50.0, 50.0           # log c; trigamma(exp(-50)) and trigamma(exp(50)) bracket
    trigamma(exp(lo)) > v > trigamma(exp(hi)) || throw(ArgumentError(
        "a0^2 / ntrees = $v is outside the range of the leaf prior's calibration"))
    for _ in 1:2000
        mid = (lo + hi) / 2
        (mid <= lo || mid >= hi) && break
        trigamma(exp(mid)) > v ? (lo = mid) : (hi = mid)
    end
    c = exp((lo + hi) / 2)
    return (c, exp(digamma(c)))
end

# ─── Inputs ─────────────────────────────────────────────────────────────────

# Labels: one observation per row. The categories are the sorted distinct
# labels; the counts have one 1 per row.
function _llm_counts(y::AbstractVector, categories)
    categories === nothing || throw(ArgumentError(
        "categories is a keyword of the count-matrix form only; with a vector of labels " *
        "the categories are its sorted distinct values, got categories = $(repr(categories))"))
    isempty(y) && throw(ArgumentError("y must not be empty"))
    for (i, v) in enumerate(y)
        (v === missing || v === nothing || (v isa AbstractFloat && isnan(v))) &&
            throw(ArgumentError("y must not hold missing, nothing or NaN, got $(repr(v)) at $i"))
    end
    labels = sort!(unique(y))
    length(labels) >= 2 || throw(ArgumentError(
        "a multinomial response needs at least two categories, got $(repr(labels))"))
    index = Dict(label => k for (k, label) in enumerate(labels))
    counts = zeros(Float64, length(y), length(labels))
    for (i, v) in enumerate(y)
        counts[i, index[v]] = 1.0
    end
    return counts, collect(labels)
end

# Counts: row i holds the counts of the K categories at x_i.
function _llm_counts(Y::AbstractMatrix, categories)
    n, K = size(Y)
    n >= 1 || throw(ArgumentError("the count matrix must have at least one row"))
    K >= 2 || throw(ArgumentError(
        "a multinomial response needs at least two categories (columns), got $K"))
    counts = zeros(Float64, n, K)
    for j in 1:K, i in 1:n
        v = Y[i, j]
        (v isa Real && !(v isa Bool) && isfinite(v) && isinteger(v) && v >= 0) ||
            throw(ArgumentError("the counts must be nonnegative integers, got " *
                                "$(repr(v)) at row $i, column $j"))
        counts[i, j] = Float64(v)
    end
    for i in 1:n
        sum(view(counts, i, :)) >= 1 || throw(ArgumentError(
            "every row must hold at least one observation, got all-zero counts at row $i"))
    end
    labels = categories === nothing ? collect(1:K) : collect(categories)
    length(labels) == K || throw(ArgumentError(
        "categories must name the $K columns, got $(length(labels)) labels"))
    allunique(labels) || throw(ArgumentError("categories must be distinct, got $(repr(labels))"))
    return counts, labels
end

# ─── The sampler ────────────────────────────────────────────────────────────

# The state of one chain. `trees[j][h]` is tree h of category j and
# `eta[i, j] = log f_j(x_i)`; `w` is the per-row rate of the tree being
# updated, phi_i f_(h)(x_i). `moves` counts the proposed and accepted moves in
# the order of `LogLinearMultinomialFit.acceptance`.
mutable struct _LLMState{R<:AbstractRNG}
    const data::BARTData{Float64}
    const prior::TreePrior
    const proposal::MoveProposal
    const trees::Vector{Vector{TreeState{Float64}}}
    const workspace::ProposalWorkspace{Float64}
    const zero_residual::Vector{Float64}
    const counts::Matrix{Float64}
    const trials::Vector{Float64}
    const c::Float64
    const d::Float64
    const eta::Matrix{Float64}
    const phi::Vector{Float64}
    const w::Vector{Float64}
    const moves::Vector{Int}
    const rng::R
end

function _LLMState(data::BARTData{Float64}, prior::TreePrior, proposal::MoveProposal,
    counts::Matrix{Float64}, m::Int, c::Float64, d::Float64, rng::AbstractRNG)
    n, K = size(counts)
    zero_residual = zeros(n)
    trees = [[TreeState(data, prior) for _ in 1:m] for _ in 1:K]
    for category in trees, t in category
        refresh_leaf_stats!(t, zero_residual)
        t.tree.value[1] = 0.0
    end
    trials = vec(sum(counts; dims = 2))
    return _LLMState(data, prior, proposal, trees, ProposalWorkspace(data), zero_residual,
        counts, trials, c, d, zeros(n, K), zeros(n), zeros(n), zeros(Int, 8), rng)
end

# phi_i | y, f ~ Gamma(n_i, rate sum_j f_j(x_i)) (section 4.3, step 1).
function _llm_latents!(st::_LLMState)
    K = size(st.eta, 2)
    for i in eachindex(st.phi)
        rate = 0.0
        for j in 1:K
            rate += exp(st.eta[i, j])
        end
        (isfinite(rate) && rate > 0) || throw(NumericalStateError(
            "the rate of the latent variable of row $i of the log-linear multinomial " *
            "model is $rate"))
        st.phi[i] = _rand_gamma(st.rng, st.trials[i]) / rate
    end
    return st
end

function _llm_leaf_terms(st::_LLMState, j::Int, rows)
    r = 0.0
    s = 0.0
    for i in rows
        r += st.counts[i, j]
        s += st.w[i]
    end
    return (r, s)
end

_llm_rows_log_marginal(st::_LLMState, j::Int, rows) =
    _llm_leaf_log_marginal(_llm_leaf_terms(st, j, rows)..., st.c, st.d)

# The summed log marginal of the leaves below `node`: in the current tree
# (`proposed = false`) or with the rows of a pending change or swap, routed
# into the workspace (`proposed = true`; `base` is the position before the
# subtree root's first row).
function _llm_subtree_log_marginal(st::_LLMState, j::Int, state::TreeState, node::Int32,
    proposed::Bool, base::Int)
    tree = state.tree
    if _is_leaf(tree, node)
        proposed || return _llm_rows_log_marginal(st, j, _node_rows(state, node))
        ws = st.workspace
        a = Int(ws.proposed_first[node]) - base
        return _llm_rows_log_marginal(st, j,
            view(ws.scratch, a:a+Int(ws.proposed_count[node])-1))
    end
    return _llm_subtree_log_marginal(st, j, state, tree.left[node], proposed, base) +
           _llm_subtree_log_marginal(st, j, state, tree.right[node], proposed, base)
end

const _LLM_MOVE_SLOT = Dict(:grow => 1, :prune => 3, :change => 5, :swap => 7)

# One Metropolis-Hastings step on the structure of tree h of category j, with
# the leaves integrated out (Algorithm 1, steps 1 to 3).
function _llm_structure_step!(st::_LLMState, j::Int, h::Int)
    state = st.trees[j][h]
    ws = st.workspace
    trace = propose!(st.rng, state, ws, st.data, st.prior, st.proposal, st.zero_residual,
        1.0, 1.0)
    trace.move === :none && return false
    node = trace.node
    if trace.move === :grow
        count = Int(state.count[node])
        nleft = ws.nleft
        from = _llm_rows_log_marginal(st, j, _node_rows(state, node))
        to = _llm_rows_log_marginal(st, j, view(ws.scratch, 1:nleft)) +
             _llm_rows_log_marginal(st, j, view(ws.scratch, nleft+1:count))
    elseif trace.move === :prune
        tree = state.tree
        from = _llm_rows_log_marginal(st, j, _node_rows(state, tree.left[node])) +
               _llm_rows_log_marginal(st, j, _node_rows(state, tree.right[node]))
        to = _llm_rows_log_marginal(st, j, _node_rows(state, node))
    elseif trace.log_prior_ratio == -Inf
        # A change or swap outside the support of the tree prior.
        from, to = 0.0, -Inf
    else
        base = Int(state.first[node]) - 1
        from = _llm_subtree_log_marginal(st, j, state, node, false, base)
        to = _llm_subtree_log_marginal(st, j, state, node, true, base)
    end
    log_accept = (to - from) + trace.log_prior_ratio + trace.log_q_reverse - trace.log_q_forward
    isnan(log_accept) && throw(NumericalStateError(
        "the log acceptance ratio of a $(trace.move) of the log-linear multinomial model " *
        "is NaN"))
    accepted = -randexp(st.rng) < min(0.0, log_accept)
    accepted ? commit!(state, ws) : rollback!(state, ws)
    slot = _LLM_MOVE_SLOT[trace.move]
    st.moves[slot] += 1
    st.moves[slot+1] += accepted
    return accepted
end

# Step 4 of Algorithm 1: every leaf of the tree from its conditional.
function _llm_draw_leaves!(st::_LLMState, j::Int, h::Int)
    state = st.trees[j][h]
    for leaf in leaves(state.tree)
        r, s = _llm_leaf_terms(st, j, _node_rows(state, leaf))
        state.tree.value[leaf] = _llm_draw_leaf(st.rng, r, s, st.c, st.d)
    end
    return nothing
end

function _llm_apply!(st::_LLMState, j::Int, h::Int, sign::Float64)
    state = st.trees[j][h]
    for leaf in leaves(state.tree)
        mu = state.tree.value[leaf]
        for i in _node_rows(state, leaf)
            st.eta[i, j] += sign * mu
        end
    end
    return nothing
end

# The per-row rates phi_i f_(h)(x_i) of tree h of category j, with the tree
# removed from eta.
function _llm_tree_terms!(st::_LLMState, j::Int, h::Int)
    _llm_apply!(st, j, h, -1.0)
    for i in eachindex(st.w)
        st.w[i] = st.phi[i] * exp(st.eta[i, j])
    end
    return st
end

function _llm_update_tree!(st::_LLMState, j::Int, h::Int)
    _llm_tree_terms!(st, j, h)
    _llm_structure_step!(st, j, h)
    _llm_draw_leaves!(st, j, h)
    _llm_apply!(st, j, h, 1.0)
    return st
end

# One sweep (section 4.3): the latents, then every tree of every category.
function _llm_sweep!(st::_LLMState)
    _llm_latents!(st)
    for j in eachindex(st.trees), h in eachindex(st.trees[j])
        _llm_update_tree!(st, j, h)
    end
    return st
end

const _LLM_DEFAULT_A0 = 3.5 / sqrt(2.0)

"""
    bart_loglinear_multinomial(X, y; ntrees = 100, nsave = 1000, nburn = 1000,
                               nthin = 1, nchains = 1, a0 = 3.5 / sqrt(2),
                               alpha = 0.95, beta = 2.0, min_leaf_n = 1,
                               max_depth = nothing, grow_weight = 0.25,
                               prune_weight = 0.25, change_weight = 0.4,
                               swap_weight = 0.1, cutpoints = nothing,
                               seed = nothing, rng = nothing)
                               -> LogLinearMultinomialFit
    bart_loglinear_multinomial(X, Y::AbstractMatrix; categories = nothing, kwargs...)

Fit Murray's (2021) log-linear multinomial logistic BART model to a
categorical outcome. With `K` categories,

    P(category j | x) = f_j(x) / (f_1(x) + ... + f_K(x)),   log f_j(x) = sum of ntrees trees,

every category with its own `ntrees` trees and no reference category (the
model is left unidentified, as the paper recommends; class probabilities and
odds ratios are identified). `y` is a vector of labels, one observation per
row, whose categories are its sorted distinct values; or `Y` is an
`n × K` matrix of nonnegative integer counts, row `i` holding the number of
observations in each category at `X[i, :]` (at least one per row), with
columns named by `categories` (default `1:K`).

Each leaf `mu = log(lambda)` has the paper's symmetric conjugate prior:
`lambda` is `W` or `1 / W` with equal probability, `W ~ Gamma(c, rate d)`,
calibrated so that each tree's leaf has variance `a0^2 / ntrees` on the log
scale (`trigamma(c) = a0^2 / ntrees`, `d = exp(digamma(c))`): each `log f_j(x)`
is then approximately `N(0, a0^2)` and each log odds `N(0, 2 a0^2)` a priori.
The default `a0 = 3.5 / sqrt(2)` puts the log odds in `(-7, 7)` with
probability about 0.95 (the paper's default), and `ntrees = 100` per category
is one of the paper's two defaults (the other is about 200 trees in all,
`ntrees = round(Int, 200 / K)`). The tree prior is Chipman, George and
McCulloch's (`alpha`, `beta`, `min_leaf_n`, `max_depth`, as for
[`TreePrior`](@ref)).

The sampler is the paper's exact data augmentation: each sweep draws a
latent `phi_i ~ Gamma(n_i, rate sum_j f_j(x_i))` per row, after which the
categories are conditionally independent; then every tree of every category
in turn, its structure by a grow, prune, change or swap Metropolis-Hastings
move (weights `grow_weight` and so on; the paper names the moves but not
their probabilities, so these defaults are this package's) with its leaves
integrated out in closed form, then its leaves from their conditionals, a
mixture of a generalized inverse Gaussian and a gamma distribution. `nburn`
sweeps are discarded and `nsave` kept, one every `nthin`, in each of
`nchains` chains (run in parallel when Julia has several threads; a seed
alone reproduces the run). Without `seed` or `rng` the run is unseeded and
the drawn seed recorded.

Not offered: observation weights (`weights` or `weight_convention` other
than `nothing` raises an `ArgumentError` naming the keyword: counts are the
model's own replication) and grow-from-root sweeps. The paper's count models
(Poisson, negative binomial, zero inflation) are
[`bart_loglinear_count`](@ref).

Read the fit with [`class_probabilities`](@ref), `predict(fit, X)` (the
posterior mean class probabilities), `fitted(fit)`,
[`posterior_predictive`](@ref) and [`credible_interval`](@ref).

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.005:0.01:0.995), 100, 1);

julia> y = [x < 0.3 ? "a" : x < 0.7 ? "b" : "c" for x in vec(X)];

julia> fit = bart_loglinear_multinomial(X, y; ntrees = 10, nsave = 200, nburn = 200, seed = 1)
LogLinearMultinomialFit(200 draws, 10 trees per category, 3 categories)

julia> p = predict(fit, [0.1; 0.5; 0.9;;]);

julia> p[1, 1] > 0.5, p[2, 2] > 0.5, p[3, 3] > 0.5
(true, true, true)
```
"""
function bart_loglinear_multinomial(X::AbstractMatrix, y::AbstractVecOrMat;
    categories = nothing, ntrees = 100, nsave = 1000, nburn = 1000, nthin = 1, nchains = 1,
    a0::Real = _LLM_DEFAULT_A0, alpha = 0.95, beta = 2.0, min_leaf_n = 1,
    max_depth = nothing, grow_weight = 0.25, prune_weight = 0.25, change_weight = 0.4,
    swap_weight = 0.1, cutpoints = nothing, seed = nothing, rng = nothing,
    weights = nothing, weight_convention = nothing)
    _refuse_observation_weights("bart_loglinear_multinomial", weights, weight_convention;
        planned = false, reason = "a row's counts are the model's own replication")
    draws = _check_integer("nsave", nsave; min = 1)
    warmup = _check_integer("nburn", nburn; min = 0)
    step = _check_integer("nthin", nthin; min = 1)
    chains = _check_integer("nchains", nchains; min = 1)
    m = _check_integer("ntrees", ntrees; min = 1)
    scale = _check_positive("a0", a0)
    counts, labels = _llm_counts(y, categories)
    n, K = size(counts)
    size(X, 1) == n || throw(DimensionMismatch(
        "X has $(size(X, 1)) rows and the response $n"))
    c, d = _llm_calibrate(scale, m)
    proposal = MoveProposal(; grow_weight = grow_weight, prune_weight = prune_weight,
        change_weight = change_weight, swap_weight = swap_weight)
    data = BARTData(X, vec(sum(counts; dims = 2)); cutpoints = cutpoints)
    prior = TreePrior(; alpha = alpha, beta = beta, min_leaf_n = min_leaf_n,
        max_depth = max_depth)
    streams, realized_seed = _chain_streams(seed, rng, chains)
    function run_chain(chain)
        st = _LLMState(data, prior, proposal, counts, m, c, d, streams[chain])
        for _ in 1:warmup
            _llm_sweep!(st)
        end
        kept = Vector{Vector{Vector{Tree{Float64}}}}(undef, draws)
        for k in 1:draws
            for _ in 1:step
                _llm_sweep!(st)
            end
            kept[k] = [[deepcopy(t.tree) for t in category] for category in st.trees]
        end
        return (trees = kept, moves = copy(st.moves))
    end
    parts = _run_chains(run_chain, chains)
    moves = reduce(+, [p.moves for p in parts])
    acceptance = NamedTuple{(:grow_proposed, :grow_accepted, :prune_proposed,
        :prune_accepted, :change_proposed, :change_accepted, :swap_proposed,
        :swap_accepted)}(Tuple(moves))
    return LogLinearMultinomialFit(data, _pool_chains([p.trees for p in parts]), labels, m,
        scale, c, d, prior.alpha, prior.beta,
        (proposal.grow_weight, proposal.prune_weight, proposal.change_weight,
            proposal.swap_weight), acceptance, realized_seed, draws, warmup, step, chains)
end

# ─── Reading the fit ────────────────────────────────────────────────────────

# Class probabilities `(nrows, K, ndraws)` from the log functions of each draw,
# by the softmax with the largest log term subtracted.
function _llm_draws(fit::LogLinearMultinomialFit, bins::AbstractMatrix)
    nrows = size(bins, 1)
    K = length(fit.categories)
    out = Array{Float64}(undef, nrows, K, length(fit.trees))
    logf = zeros(K)
    for d in eachindex(fit.trees), i in 1:nrows
        for j in 1:K
            total = 0.0
            for tree in fit.trees[d][j]
                total += tree.value[leaf_node(tree, bins, i)]
            end
            logf[j] = total
        end
        top = maximum(logf)
        norm = 0.0
        for j in 1:K
            norm += exp(logf[j] - top)
        end
        for j in 1:K
            out[i, j, d] = exp(logf[j] - top) / norm
        end
    end
    return out
end

"""
    class_probabilities(fit::LogLinearMultinomialFit, Xnew; level = 0.95)
        -> (; probability, lower, upper)

For a log-linear multinomial fit, the posterior mean and equal-tailed `level`
credible interval of each category's probability at each row of `Xnew`, as
`nrows × K` matrices (column `k` is `fit.categories[k]`).

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.01:0.02:0.99), 50, 1); y = Int.(vec(X) .> 0.5);

julia> fit = bart_loglinear_multinomial(X, y; ntrees = 5, nsave = 20, nburn = 20, seed = 2);

julia> s = class_probabilities(fit, [0.2; 0.8;;]);

julia> size(s.probability), all(s.lower .<= s.probability .<= s.upper)
((2, 2), true)
```
"""
function class_probabilities(fit::LogLinearMultinomialFit, Xnew; level = 0.95)
    probability = _check_level(level)
    out = _llm_draws(fit, bin_predictors(fit.data, Xnew))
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
    predict(fit::LogLinearMultinomialFit, Xnew; draws = false)

The posterior mean probability of each category at each row of `Xnew`, a
`nrows × K` matrix whose column `k` is `fit.categories[k]`; each row sums to
one. With `draws = true`, the draws of the probabilities, an array of size
`(nsave, nchains, nrows, K)`.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.01:0.02:0.99), 50, 1); y = Int.(vec(X) .> 0.5);

julia> fit = bart_loglinear_multinomial(X, y; ntrees = 5, nsave = 20, nburn = 20, seed = 3);

julia> sum(predict(fit, [0.3;;])) ≈ 1
true

julia> size(predict(fit, [0.3;;]; draws = true))
(20, 1, 1, 2)
```
"""
function predict(fit::LogLinearMultinomialFit, Xnew::AbstractMatrix; draws::Bool = false)
    out = _llm_draws(fit, bin_predictors(fit.data, Xnew))
    draws || return dropdims(sum(out; dims = 3); dims = 3) ./ length(fit.trees)
    nrows, K, _ = size(out)
    # (nrows, K, nsave * nchains) -> (nsave, nchains, nrows, K)
    return permutedims(reshape(out, nrows, K, fit.nsave, fit.nchains), (3, 4, 1, 2))
end

"""
    fitted(fit::LogLinearMultinomialFit) -> Matrix{Float64}

The posterior mean category probabilities at the training rows, `n × K`.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.01:0.02:0.99), 50, 1); y = Int.(vec(X) .> 0.5);

julia> fit = bart_loglinear_multinomial(X, y; ntrees = 5, nsave = 20, nburn = 20, seed = 4);

julia> size(fitted(fit))
(50, 2)
```
"""
fitted(fit::LogLinearMultinomialFit) =
    dropdims(sum(_llm_draws(fit, fit.data.bins); dims = 3); dims = 3) ./ length(fit.trees)

# Split counts per draw, `nsave × nchains × p`, summed over the trees of every
# category.
function _llm_varcounts(fit::LogLinearMultinomialFit)
    counts = zeros(Int, fit.nsave, fit.nchains, size(fit.data.bins, 2))
    for (k, forest) in enumerate(fit.trees)
        c, d = divrem(k - 1, fit.nsave)
        for category in forest, tree in category, node in internal_nodes(tree)
            counts[d+1, c+1, tree.variable[node]] += 1
        end
    end
    return counts
end
