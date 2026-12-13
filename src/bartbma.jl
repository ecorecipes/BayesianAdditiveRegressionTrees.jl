# BART-BMA: Bayesian model averaging of sums of trees found by a greedy
# search (Hernández, Raftery, Pennington and Parnell 2018, Statistics and
# Computing 28; arXiv:1507.00181), as bartBMA 1.0 computes it. An APPROXIMATE
# method: a deterministic search returns a set of models and their posterior
# model probabilities renormalised over the set; nothing is sampled.
#
# Written by the implementer role from the approved functional specification
# design note specs/bartbma (verified 2026-11-29), its addendum
# design note specs/bartbma-addendum-1 (verified 2026-12-01; the calibration
# of lambda, probit, the post-hoc Gibbs samplers, the treatment effects, the
# spike-and-tree prior and the search options) and the arXiv paper they cite.
# No source of bartBMA was read. Provenance: design note provenance/bart-bma.
#
# Model (on y* = (y - min y) / (max y - min y) - 1/2): y* | S, O, sigma2 ~
# N(W O, sigma2 I), O ~ N(0, sigma2 / a I), 1 / sigma2 ~ Gamma(nu / 2, rate
# nu lambda / 2). With M = W'W + a I the log marginal likelihood is, up to a
# constant common to all models,
#
#     l(S) = omega / 2 log a - 1/2 log det M - (n + nu) / 2 log(nu lambda + y'y - y'W M^-1 W'y),
#
# and the score is BIC(S) = -2 (l(S) + sum_j log p(T_j)), with the
# Chipman-George-McCulloch tree prior and no parameter-count penalty.

using LinearAlgebra: cholesky, Symmetric, logdet
using SpecialFunctions: beta_inc, logbeta
using Random: randn, randperm

# ─── Trees ──────────────────────────────────────────────────────────────────

# A tree with its training partition: `leaf[i]` is the node id of row i's
# leaf. Extensions copy; trees are small.
struct _BMATree
    var::Vector{Int32}
    cut::Vector{Float64}
    left::Vector{Int32}
    right::Vector{Int32}
    depth::Vector{Int32}
    leaf::Vector{Int32}
end

_bma_stump(n::Int) = _BMATree(Int32[0], [NaN], Int32[0], Int32[0], Int32[0], ones(Int32, n))
_bma_leaves(t::_BMATree) = [Int32(v) for v in eachindex(t.var) if t.left[v] == 0]

function _bma_grow(t::_BMATree, node::Integer, v::Integer, c::Float64, X::Matrix{Float64})
    var, cut, left, right, depth = copy(t.var), copy(t.cut), copy(t.left), copy(t.right),
        copy(t.depth)
    l = Int32(length(var) + 1)
    r = Int32(l + 1)
    append!(var, (0, 0)); append!(cut, (NaN, NaN)); append!(left, (0, 0))
    append!(right, (0, 0)); append!(depth, (depth[node] + 1, depth[node] + 1))
    var[node] = v; cut[node] = c; left[node] = l; right[node] = r
    leaf = copy(t.leaf)
    for i in eachindex(leaf)
        leaf[i] == node && (leaf[i] = X[i, v] <= c ? l : r)
    end
    return _BMATree(var, cut, left, right, depth, leaf)
end

function _bma_key(t::_BMATree, node::Integer = 1)
    t.left[node] == 0 && return "."
    return string(
        "(", t.var[node], ":", t.cut[node], " ", _bma_key(t, t.left[node]), " ",
        _bma_key(t, t.right[node]), ")"
    )
end
_bma_model_key(trees) = join(sort!([_bma_key(t) for t in trees]), "+")

function _bma_route(t::_BMATree, x::AbstractVector)
    node = Int32(1)
    while t.left[node] != 0
        node = x[t.var[node]] <= t.cut[node] ? t.left[node] : t.right[node]
    end
    return node
end

# log p(T): alpha (1 + d)^-beta at every internal node, one minus that at
# every leaf.
function _bma_tree_logprior(t::_BMATree, alpha::Float64, beta::Float64)
    lp = 0.0
    for v in eachindex(t.var)
        p = alpha * (1 + t.depth[v])^(-beta)
        lp += t.left[v] == 0 ? log1p(-p) : log(p)
    end
    return lp
end

# log of the Stirling number of the second kind S(m, q), by the recurrence
# S(m, q) = q S(m - 1, q) + S(m - 1, q - 1) on the log scale (internal).
function _bma_log_stirling2(m::Int, q::Int)
    (m < 0 || q < 0) && return -Inf
    m == 0 && return q == 0 ? 0.0 : -Inf
    q == 0 && return -Inf
    q > m && return -Inf
    row = fill(-Inf, q + 1)            # row[j + 1] = log S(i, j)
    row[1] = 0.0                       # S(0, 0) = 1
    for i in 1:m
        for j in min(i, q):-1:1
            a = log(j) + row[j + 1]
            b = row[j]
            hi, lo = a >= b ? (a, b) : (b, a)
            row[j + 1] = hi == -Inf ? -Inf : hi + log1p(exp(lo - hi))
        end
        row[1] = -Inf
    end
    return row[q + 1]
end

# The spike-and-tree prior of a tree with `k` leaves and `q` distinct split
# variables, from the components the specification names (design note
# specs/bartbma, "Spike-and-tree prior"; addendum 1): the probability of the set
# of split variables (beta-binomial, or independent inclusion with
# probability `p`), a Poisson number of leaves truncated to `q < k <= n` and
# normalised by `D = P(q < K <= n)` (a tree without split variables is a
# stump, so for `q = 0` the leaf count is 1 with probability one), and a
# uniform choice among the `(n - 1)! S(k - 1, q) q! / (n - k)!`
# constructions (one for a stump). It is a proper distribution over
# (variable set, leaf count, construction); the features of bartBMA 1.0's
# formula that make it improper (a binomial coefficient, `D` subtracted
# instead of `log D`, the beta-binomial without `1 / B(a, b)`, the exchanged
# inclusion prior of a stump and the Poisson term of a stump) are recorded
# as divergences (design note parity/bartbma) and not copied.
function _bma_spike_logprior(t::_BMATree, s::NamedTuple, n::Int, p::Int)
    k = count(==(0), t.left)
    vars = Set{Int32}(t.var[v] for v in eachindex(t.var) if t.left[v] != 0)
    q = length(vars)
    lpi = s.hyperprior === :beta ? logbeta(q + s.a, p - q + s.b) - logbeta(s.a, s.b) :
        q * log(s.p) + (p - q) * log1p(-s.p)
    q == 0 && return lpi
    lam = s.poisson
    D = gamma_inc(q + 1, lam)[1] - gamma_inc(n + 1, lam)[1]
    lcount = loggamma(n) + _bma_log_stirling2(k - 1, q) + loggamma(q + 1) - loggamma(n - k + 1)
    return lpi + k * log(lam) - lam - loggamma(k + 1) - log(D) - lcount
end

# ─── Calibration of lambda ──────────────────────────────────────────────────

# Distribution function of the non-central chi-squared distribution with `nu`
# degrees of freedom and non-centrality `ncp`, as the Poisson(ncp / 2) mixture
# of central chi-squared distributions with `nu + 2j` degrees of freedom;
# returns (lower, upper) tail probabilities at `x` (internal).
function _bma_nchisq_tails(x::Float64, nu::Float64, ncp::Float64)
    x <= 0 && return (0.0, 1.0)
    h = ncp / 2
    lower = 0.0
    upper = 0.0
    mass = 0.0
    j = 0
    while true
        w = exp(-h + j * log(h) - loggamma(j + 1.0))
        P, Q = gamma_inc(nu / 2 + j, x / 2)
        lower += w * P
        upper += w * Q
        mass += w
        (j > h && 1 - mass < 1.0e-17) && break
        j += 1
        j > 100_000 && error("non-central chi-squared series did not converge (ncp = $ncp)")
    end
    return lower, upper
end

# The lower-tail `prob` quantile of that distribution, by bisection to the
# resolution of Float64 on the tail that is the smaller (internal).
function _bma_nchisq_quantile(prob::Float64, nu::Float64, ncp::Float64)
    small_upper = prob > 0.5
    target = small_upper ? 1 - prob : prob
    tail(x) = (t = _bma_nchisq_tails(x, nu, ncp); small_upper ? t[2] : t[1])
    lo, hi = 0.0, nu + ncp + 1.0
    while (small_upper ? tail(hi) > target : tail(hi) < target)
        lo = hi
        hi *= 2
    end
    for _ in 1:2000
        mid = (lo + hi) / 2
        (mid == lo || mid == hi) && break
        below = small_upper ? tail(mid) > target : tail(mid) < target
        below ? (lo = mid) : (hi = mid)
    end
    return (lo + hi) / 2
end

const _BMA_CALIBRATIONS = (:noncentral, :central)

# `lambda` of the noise prior from `sigma_hat` (the standard deviation of y*).
# `:noncentral` is bartBMA 1.0's calibration (addendum 1, "Calibration of
# lambda"): `sigma_hat^2 q / nu` with `q` the lower-tail `calibration_q`
# quantile of the non-central chi-squared distribution with `nu` degrees of
# freedom and non-centrality 1. `:central` is the calibration of Chipman,
# George and McCulloch ([`calibrate_lambda`](@ref)): prior probability
# `calibration_q` that `sigma < sigma_hat`.
function _bma_lambda(sigma_hat::Float64, nu::Float64, q::Float64, calibration::Symbol)
    calibration === :central && return calibrate_lambda(sigma_hat, nu, q)
    lambda = sigma_hat^2 * _bma_nchisq_quantile(q, nu, 1.0) / nu
    (isfinite(lambda) && lambda > 0) || throw(
        ArgumentError(
            "sigma_hat = $sigma_hat, nu = $nu and calibration_q = $q give lambda = $lambda"
        )
    )
    return lambda
end

# ─── Scores ─────────────────────────────────────────────────────────────────

const _BMA_SPIKE_DEFAULTS = (hyperprior = :beta, p = 0.5, a = 1.0, b = 3.0, poisson = 10.0)

struct _BMAHyper
    a::Float64
    nu::Float64
    lambda::Float64
    alpha::Float64
    beta::Float64
    prior::Symbol                      # :cgm or :spike_and_tree
    spike::Union{Nothing, NamedTuple}   # the spike-and-tree hyperparameters
    n::Int
    p::Int
end
_BMAHyper(a, nu, lambda, alpha, beta) =
    _BMAHyper(a, nu, lambda, alpha, beta, :cgm, nothing, 0, 0)

_bma_tree_logprior(t::_BMATree, h::_BMAHyper) = h.prior === :cgm ?
    _bma_tree_logprior(t, h.alpha, h.beta) : _bma_spike_logprior(t, h.spike, h.n, h.p)

# Column of each leaf of each tree in W, and the number of columns.
function _bma_columns(trees)
    maps = Vector{Dict{Int32, Int}}(undef, length(trees))
    omega = 0
    for (k, t) in enumerate(trees)
        d = Dict{Int32, Int}()
        for v in _bma_leaves(t)
            omega += 1
            d[v] = omega
        end
        maps[k] = d
    end
    return maps, omega
end

# M = W'W + a I, W'y*, and the columns of each row.
function _bma_system(trees, ystar::Vector{Float64}, a::Float64)
    maps, omega = _bma_columns(trees)
    M = zeros(omega, omega)
    Wy = zeros(omega)
    cols = zeros(Int, length(trees))
    for i in eachindex(ystar)
        for k in eachindex(trees)
            cols[k] = maps[k][trees[k].leaf[i]]
        end
        for p in cols
            Wy[p] += ystar[i]
            for q in cols
                M[p, q] += 1
            end
        end
    end
    for p in 1:omega
        M[p, p] += a
    end
    return M, Wy, maps
end

# The log marginal likelihood `l(S)` of a model, up to a constant common to
# all models with the same `n`, `nu` and `lambda` (internal; the tests check it
# against the multivariate normal density).
function _bma_loglik(trees, ystar::Vector{Float64}, h::_BMAHyper)
    M, Wy, _ = _bma_system(trees, ystar, h.a)
    C = cholesky(Symmetric(M))
    q = Wy' * (C \ Wy)
    omega = size(M, 1)
    n = length(ystar)
    return omega / 2 * log(h.a) - logdet(C) / 2 -
        (n + h.nu) / 2 * log(h.nu * h.lambda + sum(abs2, ystar) - q)
end

_bma_bic(trees, ystar, h::_BMAHyper) =
    -2 * (
    _bma_loglik(trees, ystar, h) +
        sum(t -> _bma_tree_logprior(t, h), trees; init = 0.0)
)

# The posterior mean of the sum of trees at the training rows.
function _bma_fitted(trees, ystar::Vector{Float64}, a::Float64)
    M, Wy, maps = _bma_system(trees, ystar, a)
    coef = cholesky(Symmetric(M)) \ Wy
    out = zeros(length(ystar))
    for i in eachindex(out), k in eachindex(trees)
        out[i] += coef[maps[k][trees[k].leaf[i]]]
    end
    return out
end

# ─── Candidate rules ────────────────────────────────────────────────────────

# The cost of a segment of m residuals with sum s1 and sum of squares s2 under
# a normal model with its own mean and variance (maximum likelihood, the
# variance floored at 1e-11).
@inline function _bma_segment_cost(m::Int, s1::Float64, s2::Float64)
    v = max((s2 - s1 * s1 / m) / m, 1.0e-11)
    return m * (log(2pi) + log(v) + 1)
end

# Changepoints of a sequence for changes in mean and variance under the normal
# segment cost, a penalty `pen` per changepoint and segments of at least two
# values: the exact minimiser of the penalised cost (optimal partitioning,
# which PELT computes with pruning). Returns the ends of all segments but the
# last, in increasing order (internal).
function _bma_changepoints(z::AbstractVector{Float64}, pen::Float64)
    n = length(z)
    n < 4 && return Int[]
    c1 = zeros(n + 1)
    c2 = zeros(n + 1)
    for t in 1:n
        c1[t + 1] = c1[t] + z[t]
        c2[t + 1] = c2[t] + z[t]^2
    end
    F = fill(Inf, n + 1)           # F[t + 1]: best cost of z[1:t]
    last = zeros(Int, n + 1)
    F[1] = -pen
    for t in 2:n
        best = Inf
        arg = -1
        for tau in 0:(t - 2)
            (tau == 1) && continue
            isfinite(F[tau + 1]) || continue
            cost = F[tau + 1] + _bma_segment_cost(
                t - tau, c1[t + 1] - c1[tau + 1],
                c2[t + 1] - c2[tau + 1]
            ) + pen
            if cost < best
                best = cost
                arg = tau
            end
        end
        F[t + 1] = best
        last[t + 1] = arg
    end
    cps = Int[]
    t = n
    while last[t + 1] > 0
        t = last[t + 1]
        pushfirst!(cps, t)
    end
    return cps
end

# The candidate rules `(v, s)` from a residual vector over all training rows:
# per predictor the PELT changepoints of the residuals ordered by the predictor
# (or `gridsize - 2` interior grid values); a rule is kept when more than two
# rows fall on each side; rules are ranked by the residual sum of squares of a
# two-mean fit over the whole sample, and the first `round(N percent / 100)`
# of the `N` pooled rules are kept (all of them if that is zero) (internal).
function _bma_candidate_rules(
        X::Matrix{Float64}, r::Vector{Float64}; rules::Symbol,
        penalty::Float64, gridsize::Int, percent::Float64, allow_empty::Bool = false
    )
    n, p = size(X)
    pooled = Tuple{Int32, Float64, Float64}[]
    total = sum(r)
    total2 = sum(abs2, r)
    for v in 1:p
        col = view(X, :, v)
        values = Float64[]
        if rules === :pelt
            order = sortperm(col)          # stable
            z = r[order]
            for tau in _bma_changepoints(z, penalty)
                push!(values, col[order[tau]])
            end
        else
            lo, hi = extrema(col)
            for h in 1:(gridsize - 2)
                push!(values, lo + h * (hi - lo) / (gridsize - 1))
            end
        end
        for s in unique(values)
            nl = 0
            sl = 0.0
            for i in 1:n
                if col[i] <= s
                    nl += 1
                    sl += r[i]
                end
            end
            nr = n - nl
            (nl > 2 && nr > 2) || continue
            sr = total - sl
            rss = total2 - sl^2 / nl - sr^2 / nr
            push!(pooled, (Int32(v), s, rss))
        end
    end
    isempty(pooled) && allow_empty && return Tuple{Int32, Float64}[]
    isempty(pooled) && throw(
        ArgumentError(
            "no predictor yields a candidate split rule with more than two rows on each side"
        )
    )
    sort!(pooled; by = x -> x[3])          # stable: ties keep predictor order
    N = length(pooled)
    keep = round(Int, N * percent / 100)
    keep == 0 && (keep = N)
    return [(x[1], x[2]) for x in pooled[1:keep]]
end

# ─── The search ─────────────────────────────────────────────────────────────

struct _BMAModel
    trees::Vector{_BMATree}
    bic::Float64
end

function _bma_window!(models::Vector{_BMAModel}, best::Float64, logc::Float64, cap::Int)
    filter!(m -> m.bic <= best + logc, models)
    sort!(models; by = m -> m.bic)
    length(models) > cap && resize!(models, cap)
    return models
end

function _bma_unique!(models::Vector{_BMAModel})
    seen = Set{String}()
    filter!(
        m -> (k = _bma_model_key(m.trees); k in seen ? false : (push!(seen, k); true)),
        models
    )
    return models
end

# The shrunken fit of one tree to a residual vector: leaf value
# `sum(r_node) / (n_node + a)` at every row of the leaf (the residual from
# which `rebuild_rules` builds a tree's own rule list; specification,
# "When the list is rebuilt") (internal).
function _bma_tree_shrunk(t::_BMATree, r::Vector{Float64}, a::Float64)
    sums = Dict{Int32, Float64}()
    counts = Dict{Int32, Int}()
    for i in eachindex(r)
        v = t.leaf[i]
        sums[v] = get(sums, v, 0.0) + r[i]
        counts[v] = get(counts, v, 0) + 1
    end
    return [sums[t.leaf[i]] / (counts[t.leaf[i]] + a) for i in eachindex(r)]
end

function _bma_search(
        X::Matrix{Float64}, ystar::Vector{Float64}, h::_BMAHyper; ntrees::Int,
        window::Float64, max_models::Int, max_splits::Int, allow_stumps::Bool, min_node::Int,
        min_child::Int, rules::Symbol, penalty::Float64, gridsize::Int, percent::Float64,
        rebuild_rules::Bool = false, carry_shorter::Bool = false, less_greedy::Bool = false
    )
    n = size(X, 1)
    logc = log(window)
    rulekw = (rules = rules, penalty = penalty, gridsize = gridsize, percent = percent)
    stump_bic = _bma_bic([_bma_stump(n)], ystar, h)
    parents = [(trees = _BMATree[], resid = ystar, bic = stump_bic)]
    retained = _BMAModel[]
    rounds = 0
    # Round 1 is anchored on the stump-only model. Later rounds start without
    # a best score (bartBMA resets it to 100000; see the parity report for
    # when that differs), unless `carry_shorter`, when it carries over.
    best = stump_bic
    for round in 1:ntrees
        round > 1 && !carry_shorter && (best = Inf)
        pooled = _BMAModel[]
        for parent in parents
            # An empty list stops the fit in round 1 (specification); in later
            # rounds bartBMA 1.0 was observed to complete (parity report), and
            # here the parent then gets no split extension.
            candidates = _bma_candidate_rules(
                X, parent.resid; rulekw...,
                allow_empty = round > 1
            )
            accumulated = _BMAModel[]
            if allow_stumps
                trees = vcat(parent.trees, [_bma_stump(n)])
                model = _BMAModel(trees, _bma_bic(trees, ystar, h))
                best = min(best, model.bic)
                push!(accumulated, model)
            end
            current = [(tree = _bma_stump(n), rules = candidates)]
            for _ in 1:max_splits
                step = _BMAModel[]
                lists = Vector{Vector{Tuple{Int32, Float64}}}()
                for (tree, list) in current, leaf in _bma_leaves(tree)
                    nleaf = count(==(leaf), tree.leaf)
                    nleaf > min_node || continue
                    for (v, s) in list
                        nl = 0
                        for i in 1:n
                            tree.leaf[i] == leaf && X[i, v] <= s && (nl += 1)
                        end
                        (nl > min_child && nleaf - nl > min_child) || continue
                        grown = _bma_grow(tree, leaf, v, s, X)
                        trees = vcat(parent.trees, [grown])
                        push!(step, _BMAModel(trees, _bma_bic(trees, ystar, h)))
                        push!(lists, list)
                    end
                end
                isempty(step) && break
                best = min(best, minimum(m -> m.bic, step))
                keep = [k for k in eachindex(step) if step[k].bic <= best + logc]
                seen = Set{String}()
                filter!(
                    k -> (
                        key = _bma_model_key(step[k].trees);
                        key in seen ? false : (push!(seen, key); true)
                    ), keep
                )
                isempty(keep) && break
                append!(accumulated, step[keep])
                less_greedy || _bma_window!(accumulated, best, logc, max_models)
                current = [
                    (
                        tree = step[k].trees[end],
                        rules = rebuild_rules ?
                            _bma_candidate_rules(
                                X, parent.resid .- _bma_tree_shrunk(
                                    step[k].trees[end], parent.resid, h.a
                                ); rulekw...,
                                allow_empty = true
                            ) : lists[k],
                    ) for k in keep
                ]
            end
            less_greedy || _bma_window!(accumulated, best, logc, max_models)
            append!(pooled, accumulated)
        end
        if carry_shorter && round > 1
            # A parent none of whose extensions survived is carried forward
            # when it is within the window of the running best score.
            _bma_unique!(sort!(pooled; by = m -> m.bic))
            _bma_window!(pooled, best, logc, less_greedy ? typemax(Int) : max_models)
            extended = Set(_bma_model_key(m.trees[1:(end - 1)]) for m in pooled)
            for parent in parents
                (_bma_model_key(parent.trees) in extended) && continue
                parent.bic <= best + logc && push!(pooled, _BMAModel(parent.trees, parent.bic))
            end
        end
        _bma_unique!(sort!(pooled; by = m -> m.bic))
        _bma_window!(pooled, best, logc, less_greedy ? typemax(Int) : max_models)
        if isempty(pooled)
            round == 1 && throw(
                ArgumentError(
                    "no one-split tree has a score within log(window) of the stump-only model; " *
                        "no model was found (try a larger window)"
                )
            )
            break
        end
        retained = pooled
        rounds = round
        parents = [
            (
                trees = m.trees, resid = ystar .- _bma_fitted(m.trees, ystar, h.a),
                bic = m.bic,
            ) for m in retained
        ]
    end
    return retained, rounds
end

# ─── Fits ───────────────────────────────────────────────────────────────────

"""
    BMAFit

The result of [`bart_bma`](@ref): the models of the final Occam's window,
their scores and weights, with what prediction needs. Fields (read-only):
`bic` (the score of each model, `-2` times its log unnormalised posterior
probability), `weights` (posterior model probabilities renormalised over the
window), `ntrees` (the number of trees of each model), `rounds` (the rounds
completed), `names`, and the hyperparameters `a`, `nu`, `lambda`
(transformed scale), `sigma_hat` (the standard deviation of the transformed
response), `alpha`, `beta`, `y_min`, `y_range`; `calibration` (how `lambda`
was calibrated, `:noncentral` or `:central`), `outcome` (`:gaussian` or
`:probit`), `tree_prior` (`:cgm` or `:spike_and_tree`) with `spike` (the
spike-and-tree hyperparameters, or `nothing`), and `ystar` (the transformed
training response, which the post-hoc Gibbs sampler needs; `nothing` in a fit
saved before format 8). The method is approximate: no posterior draws are
made.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> x = collect(range(0, 1; length = 40)); X = reshape(x, :, 1);

julia> fit = bart_bma(X, ifelse.(x .< 0.5, 0.0, 1.0) .+ 0.01 .* sin.(1:40); ntrees = 2);

julia> sum(fit.weights) ≈ 1
true
```
"""
struct BMAFit
    models::Vector{Vector{_BMATree}}
    coefs::Vector{Vector{Float64}}
    chols::Vector{Any}
    scales::Vector{Float64}        # (nu lambda + y'y - y'W M^-1 W'y) / (nu + n)
    bic::Vector{Float64}
    weights::Vector{Float64}
    ntrees::Vector{Int}
    rounds::Int
    names::Vector{String}
    a::Float64
    nu::Float64
    lambda::Float64
    sigma_hat::Float64
    alpha::Float64
    beta::Float64
    y_min::Float64
    y_range::Float64
    n::Int
    # Format 8 (backlog gap 20).
    calibration::Symbol
    outcome::Symbol
    tree_prior::Symbol
    spike::Union{Nothing, NamedTuple}
    ystar::Union{Nothing, Vector{Float64}}
end

function Base.show(io::IO, fit::BMAFit)
    print(
        io, "BMAFit(", length(fit.bic), " models in Occam's window, up to ",
        maximum(fit.ntrees), " trees", fit.outcome === :probit ? ", probit" : "",
        ", approximate)"
    )
    return nothing
end

function _bma_matrix(X, name)
    X isa AbstractMatrix || throw(ArgumentError("$name must be a numeric matrix, got $(typeof(X))"))
    out = Matrix{Float64}(undef, size(X))
    for i in eachindex(X)
        x = X[i]
        (x isa Real && !ismissing(x) && isfinite(x)) || throw(
            ArgumentError(
                "$name holds $(repr(x)) at index $i; bart_bma takes finite numeric predictors " *
                    "without missing values"
            )
        )
        out[i] = x
    end
    return out
end

"""
    bart_bma(X, y; outcome = GaussianOutcome(), ntrees = 5, a = 3.0, nu = 3.0,
             calibration_q = 0.9, calibration = :noncentral, window = 1000,
             penalty = 12.0, percent_rules = 20, rules = :pelt, gridsize = 10,
             tree_prior = :cgm, alpha = nothing, beta = nothing,
             spike_hyperprior = nothing, spike_p = nothing, spike_a = nothing,
             spike_b = nothing, spike_poisson = nothing, max_models = 100,
             max_splits = 5, allow_stumps = true, min_node = 2, min_child = 2,
             rebuild_rules = false, carry_shorter = false, less_greedy = false,
             feature_names = nothing) -> BMAFit

**Approximate.** BART-BMA (Hernández et al. 2018) as bartBMA 1.0 computes it:
a deterministic greedy search for sums of trees, averaged with the posterior
probabilities of the models found, renormalised over Occam's window. It is
not a posterior sampler and gives no posterior draws.

The response is mapped to `y* = (y - min y) / (max y - min y) - 1/2`. A model
`S` of trees with leaf-incidence matrix `W` has `y* ~ N(W O, σ² I)`,
`O ~ N(0, σ²/a I)` and `1/σ² ~ Gamma(nu/2, rate nu λ/2)`. Leaves and `σ²` are
integrated out; a model is scored by
`BIC(S) = -2 (log marginal likelihood + Σ log p(T))`, with no
parameter-count penalty.

**Calibration of `λ`.** With `σ̂` the standard deviation of `y*`,
`calibration = :noncentral` (bartBMA 1.0's) sets `λ = σ̂² q / nu`, `q` the
lower-tail `calibration_q` quantile of the non-central chi-squared
distribution with `nu` degrees of freedom and non-centrality 1. The prior
probability of `σ < σ̂` is then small (0.04 at the defaults) and falls as
`calibration_q` rises. `calibration = :central` is the calibration of
Chipman, George and McCulloch ([`calibrate_lambda`](@ref)): prior
probability `calibration_q` that `σ < σ̂`.

**Outcomes.** `outcome = ProbitOutcome()` takes 0/1 labels and runs the same
search on the fixed latent response `+3.1` (label 1) or `-3.1` (label 0), as
bartBMA's `probit_bartBMA` does (no data augmentation; `σ²` keeps its
prior); [`predict`](@ref predict(::BMAFit, ::Any)) then returns `Φ` of the
model-averaged latent mean. An offset is not supported.

**Tree priors.** `tree_prior = :cgm`: `p(T)` is the prior
`alpha (1 + depth)^-beta` of Chipman, George and McCulloch (defaults
`alpha = 0.95`, `beta = 2`). `tree_prior = :spike_and_tree`: for a tree with
`k` leaves and `q` distinct split variables out of `p`, the probability of
its set of split variables (`spike_hyperprior = :beta`, beta-binomial with
`spike_a`, `spike_b`, defaults 1 and 3; or `:fixed`, each variable included
with probability `spike_p`, default 0.5), times a Poisson(`spike_poisson`,
default 10) number of leaves truncated to `q < k <= n` (one leaf when
`q = 0`), times one over the `(n - 1)! S(k - 1, q) q! / (n - k)!`
constructions of such a tree (`S` a Stirling number of the second kind).
This is a proper prior; bartBMA 1.0's formula differs from it in five
terms, recorded in the parity report and not copied. A keyword of a prior that is not in use raises an error.

**Search.** `ntrees` rounds; round `j` adds a `j`-th tree to every model of
the previous round. Candidate rules `x_v <= s` come from that model's
residuals over all rows: changepoints in mean and variance of the residuals
ordered by each predictor (`rules = :pelt`, penalty `penalty` per
changepoint) or `gridsize - 2` equally spaced values (`rules = :grid`), each
leaving more than two rows on each side, the best `percent_rules` percent by
the residual sum of squares of a two-mean fit. A tree is grown from a stump
by up to `max_splits` steps; each step splits every leaf with more than
`min_node` rows by every candidate rule leaving more than `min_child` rows in
each child, and keeps the models within `log(window)` of the best score seen
in the round (Occam's window; round 1 starts from the stump-only model). With
`allow_stumps`, adding a stump is a candidate too. At most `max_models`
models (lowest scores) are kept; identical models found twice are kept once.

Search options of bartBMA: `rebuild_rules = true` (`split_rule_node = 1`)
rebuilds a tree's rule list after each split from the parent's residual minus
the tree's own shrunken leaf fit (`Σ r / (n_leaf + a)` per leaf);
`carry_shorter = true` (`only_max_num_trees = 0`) carries the best score
from round to round and keeps a model of the previous round none of whose
extensions survived when it is within the window; `less_greedy = true`
applies the window at each growth step but filters the retained models only
once, at the end of each round, and without the `max_models` cap. The
residuals from separately shrunken trees (`exact_residuals = 0`) are not
offered: the specification does not establish them.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> x = collect(range(0, 1; length = 40)); X = reshape(x, :, 1);

julia> fit = bart_bma(X, ifelse.(x .< 0.5, 0.0, 1.0) .+ 0.01 .* sin.(1:40); ntrees = 2);

julia> round.(predict(fit, [0.2; 0.8;;]); digits = 1)
2-element Vector{Float64}:
 0.0
 1.0

julia> probit = bart_bma(X, Float64.(x .> 0.5); outcome = ProbitOutcome(), ntrees = 2);

julia> predict(probit, [0.2; 0.8;;]) .> 0.5
2-element BitVector:
 0
 1
```
"""
function bart_bma(
        X, y::AbstractVector; outcome::AbstractOutcome = GaussianOutcome(),
        ntrees = 5, a = 3.0, nu = 3.0, calibration_q = 0.9, calibration::Symbol = :noncentral,
        window = 1000, penalty = 12.0, percent_rules = 20, rules::Symbol = :pelt, gridsize = 10,
        tree_prior::Symbol = :cgm, alpha = nothing, beta = nothing, spike_hyperprior = nothing,
        spike_p = nothing, spike_a = nothing, spike_b = nothing, spike_poisson = nothing,
        max_models = 100, max_splits = 5, allow_stumps::Bool = true, min_node = 2,
        min_child = 2, rebuild_rules::Bool = false, carry_shorter::Bool = false,
        less_greedy::Bool = false, feature_names = nothing
    )
    Xm = _bma_matrix(X, "X")
    n, p = size(Xm)
    names = _check_feature_names(feature_names, p)
    length(y) == n || throw(ArgumentError("y must have one value per row of X ($n), got $(length(y))"))
    if outcome isa ProbitOutcome
        outcome.offset === nothing || throw(
            ArgumentError(
                "bart_bma's probit outcome has no offset (bartBMA fits the fixed latents " *
                    "+3.1 and -3.1); got ProbitOutcome(offset = $(outcome.offset))"
            )
        )
        labels = _check_binary_labels(y)
        (all(labels) || !any(labels)) && throw(
            ArgumentError(
                "a probit response needs both labels 0 and 1, got only $(Int(labels[1]))"
            )
        )
        yv = [l ? 3.1 : -3.1 for l in labels]
        kind = :probit
    elseif outcome isa GaussianOutcome
        yv = Float64[_check_finite("y", v) for v in y]
        kind = :gaussian
    else
        throw(
            ArgumentError(
                "bart_bma supports outcome = GaussianOutcome() or " *
                    "ProbitOutcome(), got $(repr(outcome))"
            )
        )
    end
    y_min, y_max = extrema(yv)
    y_max > y_min || throw(ArgumentError("y is constant; bart_bma needs two distinct values"))
    y_range = y_max - y_min
    ystar = (yv .- y_min) ./ y_range .- 0.5
    _check_option("rules", rules, (:pelt, :grid))
    _check_option("calibration", calibration, _BMA_CALIBRATIONS)
    _check_option("tree_prior", tree_prior, (:cgm, :spike_and_tree))
    w = Float64(window)
    w >= 1 || throw(ArgumentError("window must be at least 1, got $(repr(window))"))
    pct = Float64(percent_rules)
    0 <= pct <= 100 || throw(
        ArgumentError(
            "percent_rules must lie in [0, 100], got $(repr(percent_rules))"
        )
    )
    grid = _check_integer("gridsize", gridsize; min = 3)
    m = _check_integer("ntrees", ntrees; min = 1)
    sigma_hat = _mia_std(ystar)
    nu_v = _check_positive("nu", nu)
    lambda = _bma_lambda(
        sigma_hat, nu_v, _check_open_unit("calibration_q", calibration_q),
        calibration
    )
    spike_given = [
        k for (k, v) in (
                :spike_hyperprior => spike_hyperprior,
                :spike_p => spike_p, :spike_a => spike_a, :spike_b => spike_b,
                :spike_poisson => spike_poisson,
            ) if v !== nothing
    ]
    if tree_prior === :cgm
        isempty(spike_given) || throw(
            ArgumentError(
                "$(join(spike_given, ", ")) apply to tree_prior = :spike_and_tree; " *
                    "got tree_prior = :cgm"
            )
        )
        al = _check_open_unit("alpha", something(alpha, 0.95))
        be = _check_nonnegative("beta", something(beta, 2.0))
        spike = nothing
    else
        given = [k for (k, v) in (:alpha => alpha, :beta => beta) if v !== nothing]
        isempty(given) || throw(
            ArgumentError(
                "$(join(given, " and ")) apply to tree_prior = :cgm; got " *
                    "tree_prior = :spike_and_tree"
            )
        )
        al, be = NaN, NaN
        d = _BMA_SPIKE_DEFAULTS
        hp = _check_option(
            "spike_hyperprior", something(spike_hyperprior, d.hyperprior),
            (:beta, :fixed)
        )
        if hp === :beta
            spike_p === nothing || throw(
                ArgumentError(
                    "spike_p applies to spike_hyperprior = :fixed; got :beta"
                )
            )
        else
            (spike_a === nothing && spike_b === nothing) || throw(
                ArgumentError(
                    "spike_a and spike_b apply to spike_hyperprior = :beta; got :fixed"
                )
            )
        end
        spike = (
            hyperprior = hp,
            p = Float64(_check_open_unit("spike_p", something(spike_p, d.p))),
            a = Float64(_check_positive("spike_a", something(spike_a, d.a))),
            b = Float64(_check_positive("spike_b", something(spike_b, d.b))),
            poisson = Float64(
                _check_positive(
                    "spike_poisson", something(
                        spike_poisson,
                        d.poisson
                    )
                )
            ),
        )
    end
    h = _BMAHyper(_check_positive("a", a), nu_v, lambda, al, be, tree_prior, spike, n, p)
    models, rounds = _bma_search(
        Xm, ystar, h; ntrees = m, window = w,
        max_models = _check_integer("max_models", max_models; min = 1),
        max_splits = _check_integer("max_splits", max_splits; min = 1),
        allow_stumps = allow_stumps, min_node = _check_integer("min_node", min_node; min = 1),
        min_child = _check_integer("min_child", min_child; min = 0), rules = rules,
        penalty = Float64(_check_nonnegative("penalty", penalty)), gridsize = grid,
        percent = pct, rebuild_rules = rebuild_rules, carry_shorter = carry_shorter,
        less_greedy = less_greedy
    )
    return _bma_fit(
        [mm.trees for mm in models], [mm.bic for mm in models], rounds, names,
        h, sigma_hat, y_min, y_range, ystar, calibration, kind
    )
end

# A fit from the retained models and their scores (internal; the reference
# suite also builds one from an engine's trees).
function _bma_fit(
        models::Vector{Vector{_BMATree}}, bics::Vector{Float64}, rounds::Int,
        names::Vector{String}, h::_BMAHyper, sigma_hat::Float64, y_min::Float64,
        y_range::Float64, ystar::Vector{Float64}, calibration::Symbol, kind::Symbol
    )
    n = length(ystar)
    weights = exp.(-(bics .- minimum(bics)) ./ 2)
    weights ./= sum(weights)
    coefs = Vector{Vector{Float64}}()
    chols = Any[]
    scales = Float64[]
    for trees in models
        M, Wy, _ = _bma_system(trees, ystar, h.a)
        C = cholesky(Symmetric(M))
        coef = C \ Wy
        push!(coefs, coef)
        push!(chols, C)
        push!(scales, (h.nu * h.lambda + sum(abs2, ystar) - Wy' * coef) / (h.nu + n))
    end
    return BMAFit(
        models, coefs, chols, scales, copy(bics), weights, length.(models), rounds,
        names, h.a, h.nu, h.lambda, sigma_hat, h.alpha, h.beta, y_min, y_range, n,
        calibration, kind, h.prior, h.spike, copy(ystar)
    )
end

# The leaf-incidence vector of a new row in model k, as column indices.
function _bma_row_columns(fit::BMAFit, k::Int, x::AbstractVector)
    trees = fit.models[k]
    maps, _ = _bma_columns(trees)
    return [maps[t][_bma_route(trees[t], x)] for t in eachindex(trees)]
end

# The dense leaf-incidence vector of a row in model k.
function _bma_incidence(fit::BMAFit, k::Int, x::AbstractVector)
    wt = zeros(length(fit.coefs[k]))
    for c in _bma_row_columns(fit, k, x)
        wt[c] += 1
    end
    return wt
end

# Location and squared scale of the predictive t distribution of each model
# at a row, on the y* scale; without the `1 +` (`observation = false`), of the
# posterior t distribution of the sum of trees f(x).
function _bma_row_predictive(fit::BMAFit, x::AbstractVector; observation::Bool = true)
    K = length(fit.models)
    loc = zeros(K)
    scale2 = zeros(K)
    for k in 1:K
        wt = _bma_incidence(fit, k, x)
        loc[k] = wt' * fit.coefs[k]
        scale2[k] = fit.scales[k] * ((observation ? 1 : 0) + wt' * (fit.chols[k] \ wt))
    end
    return loc, scale2
end

function _bma_newx(fit::BMAFit, Xnew)
    Xm = _bma_matrix(Xnew, "Xnew")
    size(Xm, 2) == length(fit.names) || throw(
        ArgumentError(
            "Xnew must have the $(length(fit.names)) predictors of the fit, got $(size(Xm, 2))"
        )
    )
    return Xm
end

_bma_back(fit::BMAFit, v) = (v + 0.5) * fit.y_range + fit.y_min

const _BMA_METHODS = (:exact, :gibbs)

# The run of the post-hoc Gibbs sampler, checked against the method: `nburn`,
# `nsave`, `seed` and `rng` apply to `method = :gibbs` only, `precision` to
# `method = :exact` only.
function _bma_method_options(
        method::Symbol, precision, nburn, nsave, seed, rng;
        exact::Bool = true
    )
    _check_option("method", method, exact ? _BMA_METHODS : (:gibbs,))
    if method === :exact
        given = [
            k for (k, v) in (
                    :nburn => nburn, :nsave => nsave, :seed => seed,
                    :rng => rng,
                ) if v !== nothing
        ]
        isempty(given) || throw(
            ArgumentError(
                "$(join(given, ", ")) apply to method = :gibbs; got method = :exact"
            )
        )
        return (precision = _check_positive("precision", something(precision, 1.0e-5)),)
    end
    precision === nothing || throw(
        ArgumentError(
            "precision applies to method = :exact; got method = :gibbs"
        )
    )
    return (
        nburn = _check_integer("nburn", something(nburn, 500); min = 0),
        nsave = _check_integer("nsave", something(nsave, 2000); min = 1),
        seed = _resolve_seed(seed, rng),
    )
end

function _bma_refuse_probit(fit::BMAFit, what::AbstractString)
    fit.outcome === :probit && throw(
        ArgumentError(
            "$what is not defined for a probit BMAFit: bartBMA's probit fit runs the Gaussian " *
                "search on fixed latents (+3.1, -3.1), whose noise model is not a model of the " *
                "labels; use predict for the probabilities"
        )
    )
    return nothing
end

"""
    predict(fit::BMAFit, Xnew; method = :exact, nburn = 500, nsave = 2000,
            seed = nothing, rng = nothing) -> Vector{Float64}

The BART-BMA point prediction at the rows of `Xnew`. With `method = :exact`,
for each model the posterior mean of the sum of trees `w̃' M⁻¹ W' y*`,
averaged with the model weights and mapped back to the units of the response;
no sampling. For a probit fit, `Φ` of that average on the latent scale, the
probability that the label is 1 (bartBMA's `predict_probit_bartBMA`; classify
by `> 0.5`).

With `method = :gibbs` (Gaussian fits), the mean of the pooled draws of the
post-hoc Gibbs sampler (bartBMA's `pred_means_bbma_new_initials_GS`; see
[`credible_interval`](@ref credible_interval(::BMAFit, ::Any))), a Monte
Carlo estimate of the same quantity.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> x = collect(range(0, 1; length = 40)); X = reshape(x, :, 1);

julia> fit = bart_bma(X, 2 .* x; ntrees = 2);

julia> length(predict(fit, X))
40
```
"""
function predict(
        fit::BMAFit, Xnew; method::Symbol = :exact, nburn = nothing, nsave = nothing,
        seed = nothing, rng = nothing
    )
    opts = _bma_method_options(method, nothing, nburn, nsave, seed, rng)
    Xm = _bma_newx(fit, Xnew)
    if method === :gibbs
        _bma_refuse_probit(fit, "predict(...; method = :gibbs)")
        D = _bma_gibbs(fit, Xm, opts.nburn, opts.nsave, opts.seed, false)
        return [_bma_back(fit, sum(view(D, i, :)) / size(D, 2)) for i in axes(D, 1)]
    end
    out = _bma_latent(fit, Xm)
    fit.outcome === :probit && return _normal_cdf.(out)
    return out
end

# The model-averaged posterior mean in the units of the (latent) response.
function _bma_latent(fit::BMAFit, Xm::Matrix{Float64})
    out = zeros(size(Xm, 1))
    for i in axes(Xm, 1)
        loc, _ = _bma_row_predictive(fit, view(Xm, i, :))
        out[i] = sum(fit.weights .* loc)
    end
    return _bma_back.(Ref(fit), out)
end

"""
    predict_latent(fit::BMAFit, Xnew) -> Vector{Float64}

For a probit [`BMAFit`](@ref), the model-averaged posterior mean of the
latent response (on the scale of the fixed latents `±3.1`) at the rows of
`Xnew`; [`predict`](@ref predict(::BMAFit, ::Any)) returns `Φ` of it.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> x = collect(range(0, 1; length = 40)); X = reshape(x, :, 1);

julia> fit = bart_bma(X, Float64.(x .> 0.5); outcome = ProbitOutcome(), ntrees = 2);

julia> predict(fit, X[1:2, :]) ≈ BayesianAdditiveRegressionTrees._normal_cdf.(predict_latent(fit, X[1:2, :]))
true
```
"""
function predict_latent(fit::BMAFit, Xnew)
    fit.outcome === :probit || throw(
        ArgumentError(
            "predict_latent needs a probit BMAFit (outcome = ProbitOutcome()), got a " *
                "$(fit.outcome) fit"
        )
    )
    return _bma_latent(fit, _bma_newx(fit, Xnew))
end

# Student t distribution function with `df` degrees of freedom.
function _student_t_cdf(t::Float64, df::Float64)
    x = df / (df + t^2)
    tail = beta_inc(df / 2, 0.5, x)[1] / 2
    return t > 0 ? 1 - tail : tail
end

# Quantiles `probs` of the `w`-weighted mixture of Student t distributions with
# `df` degrees of freedom, locations `loc` and scales `sd` (a component of
# scale 0 is a point mass), by bisection to `tol`.
function _bma_mixture_quantiles(w, loc, sd, df::Float64, probs, tol::Float64)
    cdf(q) = sum(
        w[k] * (
            sd[k] > 0 ? _student_t_cdf((q - loc[k]) / sd[k], df) :
                Float64(q >= loc[k])
        ) for k in eachindex(loc)
    )
    out = zeros(length(probs))
    for (j, prob) in enumerate(probs)
        lo = minimum(loc .- 60 .* sd)
        hi = maximum(loc .+ 60 .* sd)
        while hi - lo > tol
            mid = (lo + hi) / 2
            cdf(mid) < prob ? (lo = mid) : (hi = mid)
        end
        out[j] = (lo + hi) / 2
    end
    return out
end

function _bma_exact_interval(fit::BMAFit, Xm, lev, tol; observation::Bool)
    nrows = size(Xm, 1)
    probs = ((1 - lev) / 2, 0.5, (1 + lev) / 2)
    out = zeros(nrows, 3)
    df = fit.n + fit.nu
    for i in 1:nrows
        loc, scale2 = _bma_row_predictive(fit, view(Xm, i, :); observation = observation)
        q = _bma_mixture_quantiles(fit.weights, loc, sqrt.(scale2), df, probs, tol)
        out[i, :] .= _bma_back.(Ref(fit), q)
    end
    return (lower = out[:, 1], median = out[:, 2], upper = out[:, 3])
end

function _bma_gibbs_interval(fit::BMAFit, Xm, lev, opts; observation::Bool)
    D = _bma_gibbs(fit, Xm, opts.nburn, opts.nsave, opts.seed, observation)
    tail = (1 - lev) / 2
    out = zeros(size(D, 1), 3)
    for i in axes(D, 1)
        column = sort!(D[i, :])
        for (j, prob) in enumerate((tail, 0.5, 1 - tail))
            out[i, j] = _bma_back(fit, _sorted_quantile(column, prob))
        end
    end
    return (lower = out[:, 1], median = out[:, 2], upper = out[:, 3])
end

"""
    predictive_interval(fit::BMAFit, Xnew; level = 0.95, method = :exact,
                        precision = 1e-5, nburn = 500, nsave = 2000, seed = nothing,
                        rng = nothing) -> (; lower, median, upper)

A prediction interval of BART-BMA for a new observation at each row of
`Xnew`: quantiles `(1 - level)/2`, 0.5 and `(1 + level)/2`, in the units of
the response.

`method = :exact` (bartBMA's `pred_ints_exact`): quantiles of the weighted
mixture, over the models of the window, of the Student `t` predictive
distributions with `n + nu` degrees of freedom, location `w̃' M⁻¹ W' y*` and
squared scale `(nu λ + y*'y* - y*'W M⁻¹ W'y*) / (nu + n) (1 + w̃' M⁻¹ w̃)`,
each found by bisection to `precision` on the transformed scale.

`method = :gibbs` (bartBMA's `pred_intervals_new_initials_GS`): sample
quantiles of the pooled draws of the post-hoc Gibbs sampler (see
[`credible_interval`](@ref credible_interval(::BMAFit, ::Any))), each draw
of `f(x)` plus a normal error with that iteration's `σ²`.

Not defined for a probit fit.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> x = collect(range(0, 1; length = 40)); X = reshape(x, :, 1);

julia> fit = bart_bma(X, 2 .* x .+ 0.1 .* sin.(7 .* (1:40)); ntrees = 2);

julia> ci = predictive_interval(fit, [0.5;;]);

julia> ci.lower[1] < ci.median[1] < ci.upper[1]
true
```
"""
function predictive_interval(
        fit::BMAFit, Xnew; level = 0.95, method::Symbol = :exact,
        precision = nothing, nburn = nothing, nsave = nothing, seed = nothing, rng = nothing
    )
    lev = _check_open_unit("level", level)
    opts = _bma_method_options(method, precision, nburn, nsave, seed, rng)
    _bma_refuse_probit(fit, "predictive_interval")
    Xm = _bma_newx(fit, Xnew)
    method === :gibbs && return _bma_gibbs_interval(fit, Xm, lev, opts; observation = true)
    return _bma_exact_interval(fit, Xm, lev, opts.precision; observation = true)
end

"""
    credible_interval(fit::BMAFit, Xnew; level = 0.95, method = :exact,
                      precision = 1e-5, nburn = 500, nsave = 2000, seed = nothing,
                      rng = nothing) -> (; lower, median, upper)

An interval for the regression function `f(x)` (the sum of trees, without
observation noise) at each row of `Xnew`: quantiles `(1 - level)/2`, 0.5 and
`(1 + level)/2`, in the units of the response.

`method = :exact`: quantiles of the weighted mixture over the models of the
window of the posterior distributions of `f(x)`, Student `t` with `n + nu`
degrees of freedom, location `w̃' M⁻¹ W' y*` and squared scale
`(nu λ + y*'y* - y*'W M⁻¹ W'y*) / (nu + n) w̃' M⁻¹ w̃` (the interval of
[`predictive_interval`](@ref predictive_interval(::BMAFit, ::Any)) without
the `1 +`; the same construction as bartBMA's exact treatment-effect
intervals), by bisection to `precision`.

`method = :gibbs` (bartBMA's `pred_expectation_intervals_bbma_GS` with the
starting values of its `new_initials` variants): for each model of the
window, with its trees fixed, a Gibbs chain of `nburn + nsave` iterations
draws each tree's leaves from `N(Σ_leaf R / (n_leaf + a), σ²/(n_leaf + a))`,
`R` the tree's partial residual, and then `1/σ²` from its full conditional,
`Gamma((nu + n + ω)/2, rate (nu λ + SSR + a Σ μ²)/2)` with `ω` the number
of leaves. A chain starts from each tree's fit equal to the mean of `y*` over
the training rows of each leaf divided by the number of trees, and from
`σ = sd(y*)`. From model `S`'s kept iterations, `round(w_S nsave)` are drawn
without replacement and pooled; the interval is from the sample quantiles of
the pooled draws. The chain of model `k` uses a generator derived from the
seed and `k`, so a seed reproduces the result whatever the number of
threads. bartBMA's variance step omits the leaf terms and rounds `n/2`
down, and its plain variants start from the search's stored leaf values;
neither is copied (parity report).

Not defined for a probit fit.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> x = collect(range(0, 1; length = 40)); X = reshape(x, :, 1);

julia> fit = bart_bma(X, 2 .* x .+ 0.1 .* sin.(7 .* (1:40)); ntrees = 2);

julia> exact = credible_interval(fit, [0.5;;]);

julia> gibbs = credible_interval(fit, [0.5;;]; method = :gibbs, seed = 1);

julia> exact.lower[1] < exact.median[1] < exact.upper[1], length(gibbs.median)
(true, 1)
```
"""
function credible_interval(
        fit::BMAFit, Xnew; level = 0.95, method::Symbol = :exact,
        precision = nothing, nburn = nothing, nsave = nothing, seed = nothing, rng = nothing
    )
    lev = _check_open_unit("level", level)
    opts = _bma_method_options(method, precision, nburn, nsave, seed, rng)
    _bma_refuse_probit(fit, "credible_interval")
    Xm = _bma_newx(fit, Xnew)
    method === :gibbs && return _bma_gibbs_interval(fit, Xm, lev, opts; observation = false)
    return _bma_exact_interval(fit, Xm, lev, opts.precision; observation = false)
end

# ─── Post-hoc Gibbs sampler ─────────────────────────────────────────────────

# One chain for model k with its trees fixed: draws at the rows of `Xm` on the
# y* scale (rows x nsave), of f(x), or of f(x) plus noise (`observation`).
function _bma_gibbs_chain(
        fit::BMAFit, k::Int, Xm::Matrix{Float64}, nburn::Int, nsave::Int,
        rng::AbstractRNG, observation::Bool
    )
    trees = fit.models[k]
    m = length(trees)
    y = fit.ystar
    n = length(y)
    maps, omega = _bma_columns(trees)
    col = [maps[t][trees[t].leaf[i]] for i in 1:n, t in 1:m]
    tcol = [maps[t][_bma_route(trees[t], view(Xm, r, :))] for r in axes(Xm, 1), t in 1:m]
    owner = zeros(Int, omega)               # the tree of each leaf column
    for t in 1:m, c in values(maps[t])
        owner[c] = t
    end
    cnt = zeros(Int, omega)
    sy = zeros(omega)
    for t in 1:m, i in 1:n
        cnt[col[i, t]] += 1
        sy[col[i, t]] += y[i]
    end
    # New initial values: each tree's fit is the leaf mean of y* over m.
    mu = sy ./ cnt ./ m
    total = zeros(n)
    for t in 1:m, i in 1:n
        total[i] += mu[col[i, t]]
    end
    sigma2 = fit.sigma_hat^2
    a = fit.a
    shape = (fit.nu + n + omega) / 2
    sr = zeros(omega)
    delta = zeros(omega)
    out = Matrix{Float64}(undef, size(Xm, 1), nsave)
    for it in 1:(nburn + nsave)
        for t in 1:m
            for c in values(maps[t])
                sr[c] = 0.0
            end
            for i in 1:n
                c = col[i, t]
                sr[c] += y[i] - total[i] + mu[c]
            end
            for c in sort!(collect(values(maps[t])))
                prec = cnt[c] + a
                new = sr[c] / prec + sqrt(sigma2 / prec) * randn(rng)
                delta[c] = new - mu[c]
                mu[c] = new
            end
            for i in 1:n
                total[i] += delta[col[i, t]]
            end
        end
        ssr = 0.0
        for i in 1:n
            ssr += (y[i] - total[i])^2
        end
        rate = (fit.nu * fit.lambda + ssr + a * sum(abs2, mu)) / 2
        sigma2 = rate / _rand_gamma(rng, shape)
        if it > nburn
            for r in axes(Xm, 1)
                f = 0.0
                for t in 1:m
                    f += mu[tcol[r, t]]
                end
                observation && (f += sqrt(sigma2) * randn(rng))
                out[r, it - nburn] = f
            end
        end
    end
    return out
end

# Pooled draws over the models of the window (rows x draws, y* scale): from
# model k's nsave kept iterations, round(w_k nsave) drawn without replacement.
function _bma_gibbs(
        fit::BMAFit, Xm::Matrix{Float64}, nburn::Int, nsave::Int, seed::UInt64,
        observation::Bool
    )
    fit.ystar === nothing && throw(
        ArgumentError(
            "this BMAFit was saved before fit format 8 and does not hold its transformed " *
                "response, which the post-hoc Gibbs sampler needs; refit it"
        )
    )
    K = length(fit.models)
    counts = [round(Int, w * nsave) for w in fit.weights]
    sum(counts) > 0 || throw(
        ArgumentError(
            "nsave = $nsave gives every model of the window round(weight * nsave) = 0 draws; " *
                "increase nsave"
        )
    )
    blocks = Vector{Matrix{Float64}}(undef, K)
    Threads.@threads for k in 1:K
        if counts[k] == 0
            blocks[k] = zeros(size(Xm, 1), 0)
        else
            rng = _chain_rng(seed, k)
            chain = _bma_gibbs_chain(fit, k, Xm, nburn, nsave, rng, observation)
            blocks[k] = chain[:, sort!(randperm(rng, nsave)[1:counts[k]])]
        end
    end
    return reduce(hcat, blocks)
end

# ─── Treatment effects ──────────────────────────────────────────────────────

# The rows of X (covariates without the treatment) with the treatment column
# inserted at position `treatment`, set to 1 and to 0.
function _bma_effect_rows(fit::BMAFit, X, treatment::Int)
    Xc = _bma_matrix(X, "X")
    p = length(fit.names)
    1 <= treatment <= p || throw(
        ArgumentError(
            "treatment must be a column of the fit's design (1 to $p), got $treatment"
        )
    )
    size(Xc, 2) == p - 1 || throw(
        ArgumentError(
            "X must hold the $(p - 1) covariates of the fit without the treatment column, got " *
                "$(size(Xc, 2)) columns"
        )
    )
    insert(v) = hcat(Xc[:, 1:(treatment - 1)], fill(v, size(Xc, 1)), Xc[:, treatment:end])
    return insert(1.0), insert(0.0)
end

# For each model: tau = D M^-1 W'y* (A) and G = L^-1 D' (omega x A), with D the
# difference of the incidence matrices at treatment 1 and 0.
function _bma_effect_parts(fit::BMAFit, X1, X0)
    A = size(X1, 1)
    parts = map(eachindex(fit.models)) do k
        D = zeros(A, length(fit.coefs[k]))
        for i in 1:A
            D[i, :] .= _bma_incidence(fit, k, view(X1, i, :)) .-
                _bma_incidence(fit, k, view(X0, i, :))
        end
        (tau = D * fit.coefs[k], G = fit.chols[k].L \ Matrix(D'))
    end
    return parts
end

function _bma_effect_options(fit::BMAFit, level, precision)
    _bma_refuse_probit(fit, "a treatment effect")
    return _check_open_unit("level", level), _check_positive("precision", precision)
end

"""
    cate(fit::BMAFit, X; treatment = 1, level = 0.95, precision = 1e-5)
        -> (; estimate, lower, median, upper)

Individual treatment effects of BART-BMA (bartBMA's `ITEs_bartBMA_exact_par`)
at the rows of `X`, for a fit whose design holds a 0/1 treatment in column
`treatment` and the covariates in the others (`bart_bma([z X], y)`). `X`
holds the covariates only. For each model `S` of the window and row `i`, the
effect `f(1, x_i) - f(0, x_i)` has a Student `t` posterior with `n + nu`
degrees of freedom, location `τ_{S,i} = d_i' M⁻¹ W' y*` and squared scale
`s²_S d_i' M⁻¹ d_i`, `d_i` the difference of the incidence vectors at
treatment 1 and 0 and `s²_S = (nu λ + y*'y* - y*'W M⁻¹ W'y*) / (nu + n)`.
`estimate` is `Σ_S w_S τ_{S,i}`; `lower`, `median` and `upper` are the
quantiles `(1 - level)/2`, 0.5 and `(1 + level)/2` of the `w_S`-mixture of
those distributions, found by bisection to `precision` on the transformed
scale; all in units of the response. A model that never splits on the
treatment gives an effect of exactly 0. These are intervals for the effect
function, not prediction intervals; they ignore uncertainty about the trees
beyond the window. bartBMA's `ITEs_bartBMA` (stored leaf values) is not
offered. Not defined for a probit fit.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> x = collect(range(0, 1; length = 60)); z = repeat([0.0, 1.0], 30);

julia> fit = bart_bma([z x], x .+ 2 .* z .+ 0.05 .* sin.(1:60); ntrees = 2);

julia> effects = cate(fit, reshape(x, :, 1));

julia> all(effects.lower .<= effects.estimate .<= effects.upper)
true
```
"""
function cate(fit::BMAFit, X; treatment::Integer = 1, level = 0.95, precision = 1.0e-5)
    lev, tol = _bma_effect_options(fit, level, precision)
    X1, X0 = _bma_effect_rows(fit, X, Int(treatment))
    parts = _bma_effect_parts(fit, X1, X0)
    A = size(X1, 1)
    df = fit.n + fit.nu
    probs = ((1 - lev) / 2, 0.5, (1 + lev) / 2)
    est = zeros(A)
    out = zeros(A, 3)
    for i in 1:A
        loc = [part.tau[i] for part in parts]
        sd = [sqrt(fit.scales[k] * sum(abs2, view(parts[k].G, :, i))) for k in eachindex(parts)]
        est[i] = sum(fit.weights .* loc) * fit.y_range
        out[i, :] .= _bma_mixture_quantiles(fit.weights, loc, sd, df, probs, tol) .*
            fit.y_range
    end
    return (estimate = est, lower = out[:, 1], median = out[:, 2], upper = out[:, 3])
end

"""
    ate(fit::BMAFit, X; rows = :, treatment = 1, level = 0.95, precision = 1e-5)
        -> (; estimate, lower, median, upper)

The sample average treatment effect of BART-BMA over the rows `rows` of `X`
(all by default), for a fit as in [`cate`](@ref cate(::BMAFit, ::Any)):
bartBMA's `CATE_estimate` and `CATE_Interval`, or, with `rows` the treated
or the untreated rows, its `CATT` and `CATNT`. For each model the average
effect over the `A` selected rows has a Student `t` posterior with location
`τ̄_S = (1/A) Σ_i τ_{S,i}` and squared scale `s²_S ‖(1/A) Σ_i d_i‖²_{M⁻¹}`;
`estimate` is `Σ_S w_S τ̄_S` (the mean of the individual estimates) and the
interval is from the quantiles of the `w_S`-mixture, in units of the
response. Not defined for a probit fit.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> x = collect(range(0, 1; length = 60)); z = repeat([0.0, 1.0], 30);

julia> fit = bart_bma([z x], x .+ 2 .* z .+ 0.05 .* sin.(1:60); ntrees = 2);

julia> att = ate(fit, reshape(x, :, 1); rows = findall(==(1), z));

julia> att.lower < att.estimate < att.upper
true
```
"""
function ate(
        fit::BMAFit, X; rows = Colon(), treatment::Integer = 1, level = 0.95,
        precision = 1.0e-5
    )
    lev, tol = _bma_effect_options(fit, level, precision)
    X1, X0 = _bma_effect_rows(fit, X, Int(treatment))
    selected = collect(axes(X1, 1))[rows]
    selected isa AbstractVector || (selected = [selected])
    isempty(selected) && throw(ArgumentError("rows selects no row of X"))
    X1, X0 = X1[selected, :], X0[selected, :]
    parts = _bma_effect_parts(fit, X1, X0)
    A = length(selected)
    loc = [sum(part.tau) / A for part in parts]
    sd = [
        sqrt(fit.scales[k] * sum(abs2, vec(sum(parts[k].G; dims = 2)) ./ A))
            for k in eachindex(parts)
    ]
    q = _bma_mixture_quantiles(
        fit.weights, loc, sd, fit.n + fit.nu,
        ((1 - lev) / 2, 0.5, (1 + lev) / 2), tol
    ) .* fit.y_range
    return (
        estimate = sum(fit.weights .* loc) * fit.y_range, lower = q[1], median = q[2],
        upper = q[3],
    )
end

"""
    variable_inclusion(fit::BMAFit) -> (; names, pooled_proportion, inclusion_probability)

bartBMA's variable summaries, averaged over the retained sums of trees `S`
with their weights `w_S`: `pooled_proportion[v]` is `Σ_S w_S c_v(S)` divided
by its sum over predictors, `c_v(S)` the number of splits on `v` in model
`S` (bartBMA's variable importance); `inclusion_probability[v]` is
`Σ_S w_S 1{c_v(S) > 0}`.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> x = collect(range(0, 1; length = 40)); X = [x reverse(x) .^ 0];

julia> fit = bart_bma(X, ifelse.(x .< 0.5, 0.0, 1.0); ntrees = 1);

julia> variable_inclusion(fit).pooled_proportion
2-element Vector{Float64}:
 1.0
 0.0
```
"""
function variable_inclusion(fit::BMAFit)
    p = length(fit.names)
    weighted = zeros(p)
    inclusion = zeros(p)
    for (k, trees) in enumerate(fit.models)
        counts = zeros(Int, p)
        for t in trees, v in eachindex(t.var)
            t.left[v] != 0 && (counts[t.var[v]] += 1)
        end
        weighted .+= fit.weights[k] .* counts
        inclusion .+= fit.weights[k] .* (counts .> 0)
    end
    return (
        names = copy(fit.names), pooled_proportion = weighted ./ sum(weighted),
        inclusion_probability = inclusion,
    )
end
