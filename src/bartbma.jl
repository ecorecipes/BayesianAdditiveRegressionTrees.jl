# BART-BMA: Bayesian model averaging of sums of trees found by a greedy
# search (Hernández, Raftery, Pennington and Parnell 2018, Statistics and
# Computing 28; arXiv:1507.00181), as bartBMA 1.0 computes it. An APPROXIMATE
# method: a deterministic search returns a set of models and their posterior
# model probabilities renormalised over the set; nothing is sampled.
#
# Written by the implementer role from the approved functional specification
# lab/wiki/specs/bartbma.md (verified 2026-11-29) and the arXiv paper it
# cites. No source of bartBMA was read. Provenance:
# lab/wiki/provenance/bart-bma.md.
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
using SpecialFunctions: beta_inc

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
    return string("(", t.var[node], ":", t.cut[node], " ", _bma_key(t, t.left[node]), " ",
        _bma_key(t, t.right[node]), ")")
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

# ─── Scores ─────────────────────────────────────────────────────────────────

struct _BMAHyper
    a::Float64
    nu::Float64
    lambda::Float64
    alpha::Float64
    beta::Float64
end

# Column of each leaf of each tree in W, and the number of columns.
function _bma_columns(trees)
    maps = Vector{Dict{Int32,Int}}(undef, length(trees))
    omega = 0
    for (k, t) in enumerate(trees)
        d = Dict{Int32,Int}()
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
    -2 * (_bma_loglik(trees, ystar, h) +
          sum(t -> _bma_tree_logprior(t, h.alpha, h.beta), trees; init = 0.0))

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
    v = max((s2 - s1 * s1 / m) / m, 1e-11)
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
        c1[t+1] = c1[t] + z[t]
        c2[t+1] = c2[t] + z[t]^2
    end
    F = fill(Inf, n + 1)           # F[t + 1]: best cost of z[1:t]
    last = zeros(Int, n + 1)
    F[1] = -pen
    for t in 2:n
        best = Inf
        arg = -1
        for tau in 0:(t-2)
            (tau == 1) && continue
            isfinite(F[tau+1]) || continue
            cost = F[tau+1] + _bma_segment_cost(t - tau, c1[t+1] - c1[tau+1],
                c2[t+1] - c2[tau+1]) + pen
            if cost < best
                best = cost
                arg = tau
            end
        end
        F[t+1] = best
        last[t+1] = arg
    end
    cps = Int[]
    t = n
    while last[t+1] > 0
        t = last[t+1]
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
function _bma_candidate_rules(X::Matrix{Float64}, r::Vector{Float64}; rules::Symbol,
    penalty::Float64, gridsize::Int, percent::Float64, allow_empty::Bool = false)
    n, p = size(X)
    pooled = Tuple{Int32,Float64,Float64}[]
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
            for h in 1:(gridsize-2)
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
    isempty(pooled) && allow_empty && return Tuple{Int32,Float64}[]
    isempty(pooled) && throw(ArgumentError(
        "no predictor yields a candidate split rule with more than two rows on each side"))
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
    filter!(m -> (k = _bma_model_key(m.trees); k in seen ? false : (push!(seen, k); true)),
        models)
    return models
end

function _bma_search(X::Matrix{Float64}, ystar::Vector{Float64}, h::_BMAHyper; ntrees::Int,
    window::Float64, max_models::Int, max_splits::Int, allow_stumps::Bool, min_node::Int,
    min_child::Int, rules::Symbol, penalty::Float64, gridsize::Int, percent::Float64)
    n = size(X, 1)
    logc = log(window)
    stump_bic = _bma_bic([_bma_stump(n)], ystar, h)
    parents = [(trees = _BMATree[], resid = ystar)]
    retained = _BMAModel[]
    rounds = 0
    for round in 1:ntrees
        # Round 1 is anchored on the stump-only model; later rounds start
        # without a best score (bartBMA resets it to 100000; see the parity
        # report for when that differs).
        best = round == 1 ? stump_bic : Inf
        pooled = _BMAModel[]
        for parent in parents
            # An empty list stops the fit in round 1 (specification); in later
            # rounds bartBMA 1.0 was observed to complete (parity report), and
            # here the parent then gets no split extension.
            candidates = _bma_candidate_rules(X, parent.resid; rules = rules,
                penalty = penalty, gridsize = gridsize, percent = percent,
                allow_empty = round > 1)
            accumulated = _BMAModel[]
            if allow_stumps
                trees = vcat(parent.trees, [_bma_stump(n)])
                model = _BMAModel(trees, _bma_bic(trees, ystar, h))
                best = min(best, model.bic)
                push!(accumulated, model)
            end
            current = [_bma_stump(n)]
            for _ in 1:max_splits
                step = _BMAModel[]
                for tree in current, leaf in _bma_leaves(tree)
                    nleaf = count(==(leaf), tree.leaf)
                    nleaf > min_node || continue
                    for (v, s) in candidates
                        nl = 0
                        for i in 1:n
                            tree.leaf[i] == leaf && X[i, v] <= s && (nl += 1)
                        end
                        (nl > min_child && nleaf - nl > min_child) || continue
                        grown = _bma_grow(tree, leaf, v, s, X)
                        trees = vcat(parent.trees, [grown])
                        push!(step, _BMAModel(trees, _bma_bic(trees, ystar, h)))
                    end
                end
                isempty(step) && break
                best = min(best, minimum(m -> m.bic, step))
                filter!(m -> m.bic <= best + logc, step)
                _bma_unique!(step)
                isempty(step) && break
                append!(accumulated, step)
                _bma_window!(accumulated, best, logc, max_models)
                current = [m.trees[end] for m in step]
            end
            _bma_window!(accumulated, best, logc, max_models)
            append!(pooled, accumulated)
        end
        _bma_unique!(sort!(pooled; by = m -> m.bic))
        _bma_window!(pooled, best, logc, max_models)
        if isempty(pooled)
            round == 1 && throw(ArgumentError(
                "no one-split tree has a score within log(window) of the stump-only model; " *
                "no model was found (try a larger window)"))
            break
        end
        retained = pooled
        rounds = round
        parents = [(trees = m.trees, resid = ystar .- _bma_fitted(m.trees, ystar, h.a))
                   for m in retained]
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
response), `alpha`, `beta`, `y_min`, `y_range`. The method is approximate: no
posterior draws are made.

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
end

function Base.show(io::IO, fit::BMAFit)
    print(io, "BMAFit(", length(fit.bic), " models in Occam's window, up to ",
        maximum(fit.ntrees), " trees, approximate)")
    return nothing
end

function _bma_matrix(X, name)
    X isa AbstractMatrix || throw(ArgumentError("$name must be a numeric matrix, got $(typeof(X))"))
    out = Matrix{Float64}(undef, size(X))
    for i in eachindex(X)
        x = X[i]
        (x isa Real && !ismissing(x) && isfinite(x)) || throw(ArgumentError(
            "$name holds $(repr(x)) at index $i; bart_bma takes finite numeric predictors " *
            "without missing values"))
        out[i] = x
    end
    return out
end

"""
    bart_bma(X, y; ntrees = 5, a = 3.0, nu = 3.0, calibration_q = 0.9, window = 1000,
             penalty = 12.0, percent_rules = 20, rules = :pelt, gridsize = 10,
             alpha = 0.95, beta = 2.0, max_models = 100, max_splits = 5,
             allow_stumps = true, min_node = 2, min_child = 2,
             feature_names = nothing) -> BMAFit

**Approximate.** BART-BMA (Hernández et al. 2018) as bartBMA 1.0 computes it:
a deterministic greedy search for sums of trees, averaged with the posterior
probabilities of the models found, renormalised over Occam's window. It is
not a posterior sampler and gives no posterior draws.

The response is mapped to `y* = (y - min y) / (max y - min y) - 1/2`. A model
`S` of trees with leaf-incidence matrix `W` has `y* ~ N(W O, σ² I)`,
`O ~ N(0, σ²/a I)` and `1/σ² ~ Gamma(nu/2, rate nu λ/2)`, with `λ`
calibrated from the standard deviation of `y*` so that
`P(σ < sd(y*)) = calibration_q`. Leaves and `σ²` are integrated out; a model is
scored by `BIC(S) = -2 (log marginal likelihood + Σ log p(T))`, `p(T)` the
prior `alpha (1 + depth)^-beta` of Chipman, George and McCulloch, with no
parameter-count penalty.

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

Not implemented (bartBMA options): rebuilding the rule list at each split,
carrying shorter models forward, residuals from separately shrunken trees,
the spike-and-tree prior, the less greedy search, the probit variant and the
post-hoc Gibbs intervals.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> x = collect(range(0, 1; length = 40)); X = reshape(x, :, 1);

julia> fit = bart_bma(X, ifelse.(x .< 0.5, 0.0, 1.0) .+ 0.01 .* sin.(1:40); ntrees = 2);

julia> round.(predict(fit, [0.2; 0.8;;]); digits = 1)
2-element Vector{Float64}:
 0.0
 1.0
```
"""
function bart_bma(X, y::AbstractVector; ntrees = 5, a = 3.0, nu = 3.0, calibration_q = 0.9,
    window = 1000, penalty = 12.0, percent_rules = 20, rules::Symbol = :pelt, gridsize = 10,
    alpha = 0.95, beta = 2.0, max_models = 100, max_splits = 5, allow_stumps::Bool = true,
    min_node = 2, min_child = 2, feature_names = nothing)
    Xm = _bma_matrix(X, "X")
    n, p = size(Xm)
    names = _check_feature_names(feature_names, p)
    length(y) == n || throw(ArgumentError("y must have one value per row of X ($n), got $(length(y))"))
    yv = Float64[_check_finite("y", v) for v in y]
    y_min, y_max = extrema(yv)
    y_max > y_min || throw(ArgumentError("y is constant; bart_bma needs two distinct values"))
    y_range = y_max - y_min
    ystar = (yv .- y_min) ./ y_range .- 0.5
    _check_option("rules", rules, (:pelt, :grid))
    w = Float64(window)
    w >= 1 || throw(ArgumentError("window must be at least 1, got $(repr(window))"))
    pct = Float64(percent_rules)
    0 <= pct <= 100 || throw(ArgumentError(
        "percent_rules must lie in [0, 100], got $(repr(percent_rules))"))
    grid = _check_integer("gridsize", gridsize; min = 3)
    m = _check_integer("ntrees", ntrees; min = 1)
    sigma_hat = _mia_std(ystar)
    nu_v = _check_positive("nu", nu)
    lambda = calibrate_lambda(sigma_hat, nu_v, calibration_q)
    h = _BMAHyper(_check_positive("a", a), nu_v, lambda, _check_open_unit("alpha", alpha),
        _check_nonnegative("beta", beta))
    models, rounds = _bma_search(Xm, ystar, h; ntrees = m, window = w,
        max_models = _check_integer("max_models", max_models; min = 1),
        max_splits = _check_integer("max_splits", max_splits; min = 1),
        allow_stumps = allow_stumps, min_node = _check_integer("min_node", min_node; min = 1),
        min_child = _check_integer("min_child", min_child; min = 0), rules = rules,
        penalty = Float64(_check_nonnegative("penalty", penalty)), gridsize = grid,
        percent = pct)
    bics = [mm.bic for mm in models]
    weights = exp.(-(bics .- minimum(bics)) ./ 2)
    weights ./= sum(weights)
    coefs = Vector{Vector{Float64}}()
    chols = Any[]
    scales = Float64[]
    for mm in models
        M, Wy, _ = _bma_system(mm.trees, ystar, h.a)
        C = cholesky(Symmetric(M))
        coef = C \ Wy
        push!(coefs, coef)
        push!(chols, C)
        push!(scales, (h.nu * h.lambda + sum(abs2, ystar) - Wy' * coef) / (h.nu + n))
    end
    return BMAFit([mm.trees for mm in models], coefs, chols, scales, bics, weights,
        [length(mm.trees) for mm in models], rounds, names, h.a, h.nu, h.lambda, sigma_hat,
        h.alpha, h.beta, y_min, y_range, n)
end

# The leaf-incidence vector of a new row in model k, as column indices.
function _bma_row_columns(fit::BMAFit, k::Int, x::AbstractVector)
    trees = fit.models[k]
    maps, _ = _bma_columns(trees)
    return [maps[t][_bma_route(trees[t], x)] for t in eachindex(trees)]
end

# Location and squared scale of the predictive t distribution of each model
# at a row, on the y* scale.
function _bma_row_predictive(fit::BMAFit, x::AbstractVector)
    K = length(fit.models)
    loc = zeros(K)
    scale2 = zeros(K)
    for k in 1:K
        cols = _bma_row_columns(fit, k, x)
        loc[k] = sum(fit.coefs[k][c] for c in cols)
        wt = zeros(length(fit.coefs[k]))
        for c in cols
            wt[c] += 1
        end
        scale2[k] = fit.scales[k] * (1 + wt' * (fit.chols[k] \ wt))
    end
    return loc, scale2
end

function _bma_newx(fit::BMAFit, Xnew)
    Xm = _bma_matrix(Xnew, "Xnew")
    size(Xm, 2) == length(fit.names) || throw(ArgumentError(
        "Xnew must have the $(length(fit.names)) predictors of the fit, got $(size(Xm, 2))"))
    return Xm
end

"""
    predict(fit::BMAFit, Xnew) -> Vector{Float64}

The BART-BMA point prediction at the rows of `Xnew`, in the units of the
response: for each model the posterior mean of the sum of trees
`w̃' M⁻¹ W' y*`, averaged with the model weights and mapped back. No sampling.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> x = collect(range(0, 1; length = 40)); X = reshape(x, :, 1);

julia> fit = bart_bma(X, 2 .* x; ntrees = 2);

julia> length(predict(fit, X))
40
```
"""
function predict(fit::BMAFit, Xnew)
    Xm = _bma_newx(fit, Xnew)
    out = zeros(size(Xm, 1))
    for i in axes(Xm, 1)
        loc, _ = _bma_row_predictive(fit, view(Xm, i, :))
        out[i] = sum(fit.weights .* loc)
    end
    return (out .+ 0.5) .* fit.y_range .+ fit.y_min
end

# Student t distribution function with `df` degrees of freedom.
function _student_t_cdf(t::Float64, df::Float64)
    x = df / (df + t^2)
    tail = beta_inc(df / 2, 0.5, x)[1] / 2
    return t > 0 ? 1 - tail : tail
end

"""
    predictive_interval(fit::BMAFit, Xnew; level = 0.95, precision = 1e-5)
        -> (; lower, median, upper)

The exact prediction interval of BART-BMA for a new observation at each row
of `Xnew`: quantiles `(1 - level)/2`, 0.5 and `(1 + level)/2` of the
weighted mixture, over the models of the window, of the Student `t`
predictive distributions with `n + nu` degrees of freedom, location
`w̃' M⁻¹ W' y*` and squared scale
`(nu λ + y*'y* - y*'W M⁻¹ W'y*) / (nu + n) (1 + w̃' M⁻¹ w̃)`. Each quantile is
found by bisection to `precision` on the transformed scale and mapped back
to the units of the response.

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
function predictive_interval(fit::BMAFit, Xnew; level = 0.95, precision = 1e-5)
    lev = _check_open_unit("level", level)
    tol = _check_positive("precision", precision)
    Xm = _bma_newx(fit, Xnew)
    nrows = size(Xm, 1)
    probs = ((1 - lev) / 2, 0.5, (1 + lev) / 2)
    out = zeros(nrows, 3)
    df = fit.n + fit.nu
    for i in 1:nrows
        loc, scale2 = _bma_row_predictive(fit, view(Xm, i, :))
        sd = sqrt.(scale2)
        cdf(q) = sum(fit.weights[k] * _student_t_cdf((q - loc[k]) / sd[k], df)
                     for k in eachindex(loc))
        for (j, prob) in enumerate(probs)
            lo = minimum(loc .- 60 .* sd)
            hi = maximum(loc .+ 60 .* sd)
            while hi - lo > tol
                mid = (lo + hi) / 2
                cdf(mid) < prob ? (lo = mid) : (hi = mid)
            end
            out[i, j] = ((lo + hi) / 2 + 0.5) * fit.y_range + fit.y_min
        end
    end
    return (lower = out[:, 1], median = out[:, 2], upper = out[:, 3])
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
    return (names = copy(fit.names), pooled_proportion = weighted ./ sum(weighted),
        inclusion_probability = inclusion)
end
