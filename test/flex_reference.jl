# Test support for the M9 categorical-subset model (src/flex/): an
# independent enumeration of the rule prior, the tree prior, the exact
# posterior of one tree (or one tree per ensemble) with the noise variance
# fixed, and the exact grow-and-prune Metropolis-Hastings kernel. It does not
# use the package. Written from design note specs/flexbart and the package's
# stated prior (src/flex/rules.jl header): level sets are Julia `Set`s here,
# rule probabilities are enumerated (network cuts through every spanning
# tree), and likelihoods are full multivariate normal densities.

module FlexReference

using LinearAlgebra

# A predictor setting. `kinds[j]` is :numeric (with `ncut[j]` cutpoints) or
# :categorical (with `K[j]` levels, coded 0:K-1); `adj[j]` a level graph or
# nothing; `nest` the nested pairs (fine, coarse, map), map[k+1] the coarse
# level of fine level k.
Base.@kwdef struct Setting
    kinds::Vector{Symbol}
    ncut::Vector{Int} = zeros(Int, length(kinds))
    K::Vector{Int} = zeros(Int, length(kinds))
    adj::Vector{Any} = Any[nothing for _ in kinds]
    nest::Vector{Tuple{Int, Int, Vector{Int}}} = Tuple{Int, Int, Vector{Int}}[]
    vars::Vector{Int} = collect(1:length(kinds))
    alpha::Float64 = 0.95
    beta::Float64 = 2.0
    cut::Symbol = :uniform_edge
    nest_v::Bool = false
    option::Int = 3
    nest_c::Bool = false
end

# A tree: `nothing` (a leaf) or (var, cut, left set, available set, left, right).
# Sets are Set{Int} of level codes; numeric rules have empty sets.
const Leaf = Nothing

is_cat(S, j) = S.kinds[j] === :categorical

coarser(S, j) = [c for (f, c, _) in S.nest if f == j && f in S.vars && c in S.vars]
finer(S, j) = [f for (f, c, _) in S.nest if c == j && f in S.vars && c in S.vars]
nestmap(S, f, c) = only(m for (ff, cc, m) in S.nest if ff == f && cc == c)

# The connected components of the nesting graph on the setting's categoricals.
function components(S)
    cats = [j for j in S.vars if is_cat(S, j)]
    comps = Vector{Int}[]
    seen = Set{Int}()
    for j in cats
        j in seen && continue
        comp = Int[]
        todo = [j]
        push!(seen, j)
        while !isempty(todo)
            u = pop!(todo)
            push!(comp, u)
            for w in vcat(coarser(S, u), finer(S, u))
                w in seen || (push!(seen, w); push!(todo, w))
            end
        end
        push!(comps, sort(comp))
    end
    return comps
end

# `path`: the ancestors of a node from the root, each (var, cut, set, avail, went_left).
branch(a) = a[5] ? a[3] : setdiff(a[4], a[3])

function levels_available(S, path, j)
    A = Set(0:(S.K[j] - 1))
    for a in reverse(path)
        v = a[1]
        is_cat(S, v) || continue
        b = branch(a)
        if v == j
            return intersect(A, b)
        elseif S.nest_c && v in coarser(S, j)
            m = nestmap(S, j, v)
            return intersect(A, Set(k for k in 0:(S.K[j] - 1) if m[k + 1] in b))
        elseif S.nest_c && v in finer(S, j)
            m = nestmap(S, v, j)
            A = intersect(A, Set(m[k + 1] for k in b))
        end
    end
    return A
end

function interval(S, path, j)
    lo, hi = 1, S.ncut[j]
    for a in path
        a[1] == j || continue
        a[5] ? (hi = min(hi, a[2] - 1)) : (lo = max(lo, a[2] + 1))
    end
    return lo, hi
end

function nest_ok(S, path)
    ok = Dict(j => true for j in S.vars)
    S.nest_v || return ok
    run = Int[]
    for a in reverse(path)
        is_cat(S, a[1]) || break
        push!(run, a[1])
    end
    for comp in components(S)
        length(comp) == 1 && continue
        idx = findfirst(v -> v in comp, run)
        for w in comp
            if idx === nothing
                ok[w] = S.option == 0 ? true :
                    S.option == 1 ? isempty(coarser(S, w)) :
                    S.option == 2 ? isempty(finer(S, w)) :
                    (!isempty(coarser(S, w)) && !isempty(finer(S, w)))
            else
                v = run[idx]
                ok[w] = w == v || (S.option in (1, 3) && w in finer(S, v)) ||
                    (S.option in (2, 3) && w in coarser(S, v))
            end
        end
    end
    return ok
end

function eligible(S, path)
    ok = nest_ok(S, path)
    out = Int[]
    for j in sort(S.vars)
        ok[j] || continue
        if is_cat(S, j)
            length(levels_available(S, path, j)) >= 2 && push!(out, j)
        else
            lo, hi = interval(S, path, j)
            lo <= hi && push!(out, j)
        end
    end
    return out
end

split_prob(S, path) = isempty(eligible(S, path)) ? 0.0 :
    S.alpha * (1 + length(path))^(-S.beta)

# All subsets of a vector, as Sets.
function subsets(v::Vector{Int})
    out = Set{Int}[]
    for mask in 0:((1 << length(v)) - 1)
        push!(out, Set(v[k] for k in eachindex(v) if (mask >> (k - 1)) & 1 == 1))
    end
    return out
end

function graph_components(G, A::Set{Int})
    comps = Set{Int}[]
    rest = copy(A)
    while !isempty(rest)
        s = minimum(rest)
        comp = Set([s])
        todo = [s]
        while !isempty(todo)
            u = pop!(todo)
            for w in rest
                (G[u + 1, w + 1] && !(w in comp)) && (push!(comp, w); push!(todo, w))
            end
        end
        push!(comps, comp)
        setdiff!(rest, comp)
    end
    return comps
end

# All spanning trees of G[A], as edge lists, by enumerating edge subsets.
function spanning_trees(G, A::Set{Int})
    vs = sort(collect(A))
    edges = [(a, b) for a in vs for b in vs if a < b && G[a + 1, b + 1]]
    k = length(vs)
    out = Vector{Tuple{Int, Int}}[]
    for mask in 0:((1 << length(edges)) - 1)
        count_ones(mask) == k - 1 || continue
        chosen = [edges[e] for e in eachindex(edges) if (mask >> (e - 1)) & 1 == 1]
        # Connected on vs?
        comp = Set([vs[1]])
        changed = true
        while changed
            changed = false
            for (a, b) in chosen
                if (a in comp) != (b in comp)
                    push!(comp, a, b)
                    changed = true
                end
            end
        end
        length(comp) == k && push!(out, chosen)
    end
    return out
end

function tree_side(edges, skip, start)
    side = Set([start])
    changed = true
    while changed
        changed = false
        for (e, (a, b)) in enumerate(edges)
            e == skip && continue
            if (a in side) != (b in side)
                push!(side, a, b)
                changed = true
            end
        end
    end
    return side
end

# The law of the Fiedler cut of a connected graph with Laplacian `L` on the
# levels `vs` under the package's convention (src/flex/rules.jl): a direction
# uniform on the unit sphere of the eigenspace of the second smallest
# eigenvalue, entries below -1e-9 left. The law is computed exactly: a simple
# eigenvalue gives the two signs with probability 1/2 each; a two-dimensional
# eigenspace is parametrized by an angle, the sign pattern is constant
# between the angles where an entry vanishes, and each arc has probability
# its length over 2 pi. Larger eigenspaces are not needed by the tests.
function fiedler_law(L, vs)
    F = eigen(Symmetric(Matrix(L)))
    tol = 1.0e-8 * max(1.0, abs(F.values[end]))
    idx = [i for i in 2:length(vs) if abs(F.values[i] - F.values[2]) <= tol]
    law = Dict{Set{Int}, Float64}()
    left(v) = Set(vs[a] for a in eachindex(vs) if v[a] / norm(v) < -1.0e-9)
    add!(s, p) = (law[s] = get(law, s, 0.0) + p)
    if length(idx) == 1
        v = F.vectors[:, idx[1]]
        add!(left(v), 0.5)
        add!(left(-v), 0.5)
        return law
    end
    length(idx) == 2 || error("fiedler_law: eigenspace of dimension $(length(idx))")
    B = F.vectors[:, idx]
    breaks = Float64[0.0, 2pi]
    for a in eachindex(vs)
        x, y = B[a, 1], B[a, 2]
        hypot(x, y) < 1.0e-12 && continue
        # x cos t + y sin t = 0 at t = atan(-x, y) and that plus pi.
        t = mod(atan(-x, y), 2pi)
        push!(breaks, t, mod(t + pi, 2pi))
    end
    sort!(breaks)
    for k in 1:(length(breaks) - 1)
        w = breaks[k + 1] - breaks[k]
        w > 1.0e-12 || continue
        t = (breaks[k] + breaks[k + 1]) / 2
        add!(left(B * [cos(t), sin(t)]), w / 2pi)
    end
    return law
end

# The law of the left set of a categorical rule on `A`: Dict(left set => probability).
function split_law(S, j, A::Set{Int})
    law = Dict{Set{Int}, Float64}()
    G = S.adj[j]
    add!(s, p) = (law[s] = get(law, s, 0.0) + p)
    if G === nothing
        props = [s for s in subsets(sort(collect(A))) if !isempty(s) && s != A]
        for s in props
            add!(s, 1 / length(props))
        end
        return law
    end
    comps = graph_components(G, A)
    if length(comps) > 1
        unions = Set{Int}[]
        for mask in 1:((1 << length(comps)) - 2)
            push!(unions, union((comps[c] for c in eachindex(comps) if (mask >> (c - 1)) & 1 == 1)...))
        end
        for s in unions
            add!(s, 1 / length(unions))
        end
        return law
    end
    if S.cut === :fiedler
        vs = sort(collect(A))
        L = [
            a == b ? Float64(count(w -> w != a && G[a + 1, w + 1], vs)) :
                (G[a + 1, b + 1] ? -1.0 : 0.0) for a in vs, b in vs
        ]
        for (s, p) in fiedler_law(L, vs)
            add!(s, p)
        end
        return law
    end
    trees = spanning_trees(G, A)
    k = length(A)
    if S.cut === :spanning_tree_fiedler
        vs = sort(collect(A))
        for edges in trees
            L = zeros(k, k)
            for (a, b) in edges
                i, j = findfirst(==(a), vs), findfirst(==(b), vs)
                L[i, j] = L[j, i] = -1.0
                L[i, i] += 1.0
                L[j, j] += 1.0
            end
            for (s, p) in fiedler_law(L, vs)
                add!(s, p / length(trees))
            end
        end
        return law
    end
    for edges in trees
        sides = [tree_side(edges, e, edges[e][1]) for e in eachindex(edges)]
        w = S.cut === :uniform_edge ? ones(length(edges)) :
            [min(length(s), k - length(s)) for s in sides]
        for e in eachindex(edges)
            pe = w[e] / sum(w) / length(trees)
            add!(sides[e], pe / 2)
            add!(setdiff(A, sides[e]), pe / 2)
        end
    end
    return law
end

# The law of the rule at a node: Vector of ((var, cut, set, avail), probability).
function rule_law(S, path)
    out = Tuple{Tuple{Int, Int, Set{Int}, Set{Int}}, Float64}[]
    el = eligible(S, path)
    for j in el
        if is_cat(S, j)
            A = levels_available(S, path, j)
            for (s, p) in split_law(S, j, A)
                push!(out, ((j, 0, s, A), p / length(el)))
            end
        else
            lo, hi = interval(S, path, j)
            for c in lo:hi
                push!(out, ((j, c, Set{Int}(), Set{Int}()), 1 / (length(el) * (hi - lo + 1))))
            end
        end
    end
    return out
end

# Every tree below a node with ancestors `path`, with its prior probability.
function all_trees(S, path = Any[])
    p = split_prob(S, path)
    out = Tuple{Any, Float64}[(nothing, 1 - p)]
    p == 0 && return out
    for (rule, q) in rule_law(S, path)
        (j, c, s, A) = rule
        lefts = all_trees(S, vcat(path, [(j, c, s, A, true)]))
        rights = all_trees(S, vcat(path, [(j, c, s, A, false)]))
        for (l, pl) in lefts, (r, pr) in rights
            push!(out, ((j, c, s, A, l, r), p * q * pl * pr))
        end
    end
    return out
end

bits(s::Set{Int}) = isempty(s) ? UInt64(0) : reduce(|, (UInt64(1) << k for k in s))

# The key in the format of the package's `_flex_key`.
function key(t)
    t === nothing && return "."
    (j, c, s, A, l, r) = t
    rule = isempty(A) ? "$j:$c" : "$j/$(string(bits(s); base = 2))"
    return "($rule " * key(l) * " " * key(r) * ")"
end

# Routing of a row given as a vector of codes (numeric codes are bins).
function leaf_path(t, x, path = Int[])
    t === nothing && return path
    (j, c, s, A, l, r) = t
    left = isempty(A) ? x[j] < c : x[j] in s
    return leaf_path(left ? l : r, x, vcat(path, left ? 0 : 1))
end

function leaves(t, path = Int[])
    t === nothing && return [path]
    return vcat(leaves(t[5], vcat(path, 0)), leaves(t[6], vcat(path, 1)))
end

# Leaf indicator design (n × number of leaves) of a tree.
function design(t, X)
    ls = leaves(t)
    D = zeros(size(X, 1), length(ls))
    for i in axes(X, 1)
        D[i, findfirst(==(leaf_path(t, X[i, :])), ls)] = 1
    end
    return D
end

# log N(y; m, C).
function lognormal(y, m, C)
    F = cholesky(Symmetric(C))
    r = y - m
    return -0.5 * (length(y) * log(2pi) + logdet(F) + dot(r, F \ r))
end

# The exact posterior of a model with one tree per ensemble, the noise
# variance `sigma2` fixed and leaf priors N(mu0[r], tau[r]^2): every tuple of
# trees with its posterior probability and the posterior mean of each
# ensemble's function at the rows of `Xq` (codes). `Zs[r]` is the modifier
# column of ensemble r (ones for the intercept).
function exact_posterior(Ss::Vector, X, y, Zs, sigma2, tau, mu0, Xq; ref_trees = nothing)
    R = length(Ss)
    support = ref_trees === nothing ? [all_trees(Ss[r]) for r in 1:R] : ref_trees
    states = Iterators.product((1:length(s) for s in support)...)
    logw = Float64[]
    means = Vector{Matrix{Float64}}()
    keys = Vector{Vector{String}}()
    for idx in states
        trees = [support[r][idx[r]][1] for r in 1:R]
        lp = sum(log(support[r][idx[r]][2]) for r in 1:R)
        blocks = [Zs[r] .* design(trees[r], X) for r in 1:R]
        D = reduce(hcat, blocks)
        m = reduce(vcat, [fill(mu0[r], size(blocks[r], 2)) for r in 1:R])
        V = Diagonal(reduce(vcat, [fill(tau[r]^2, size(blocks[r], 2)) for r in 1:R]))
        # A vector `sigma2` gives each row its own noise variance.
        C = (sigma2 isa AbstractVector ? Matrix(Diagonal(sigma2)) : sigma2 * I) + D * V * D'
        push!(logw, lp + lognormal(y, D * m, Matrix(C)))
        post = m + V * D' * (C \ (y - D * m))
        # Function values at the query rows, ensemble by ensemble.
        vals = zeros(size(Xq, 1), R)
        offset = 0
        for r in 1:R
            nl = size(blocks[r], 2)
            Dq = design(trees[r], Xq)
            vals[:, r] = Dq * post[(offset + 1):(offset + nl)]
            offset += nl
        end
        push!(means, vals)
        push!(keys, key.(trees))
    end
    w = exp.(logw .- maximum(logw))
    w ./= sum(w)
    return (
        weights = w, means = means, keys = keys,
        mean = sum(w[k] * means[k] for k in eachindex(w)),
    )
end

# The grow-and-prune kernel of one tree with the leaves integrated out, from
# the generic Metropolis-Hastings formula with the full posterior: returns
# `states` (trees), their posterior `pi` and the transition matrix `P`.
function exact_kernel(S, X, y, sigma2, tau, mu0)
    support = all_trees(S)
    trees = first.(support)
    keys = key.(trees)
    index = Dict(k => i for (i, k) in enumerate(keys))
    logpost = map(support) do (t, prior)
        D = design(t, X)
        C = sigma2 * I + tau^2 * D * D'
        log(prior) + lognormal(y, D * fill(mu0, size(D, 2)), Matrix(C))
    end
    pi = exp.(logpost .- maximum(logpost))
    pi ./= sum(pi)
    n = length(trees)
    P = zeros(n, n)
    for (a, t) in enumerate(trees)
        G, C = growable(S, t), cherries(t)
        nG, nC = length(G), length(C)
        (nG == 0 && nC == 0) && (P[a, a] = 1; continue)
        pg = nC == 0 ? 1.0 : nG == 0 ? 0.0 : 0.5
        for path in G
            anc = ancestors(t, path)
            for (rule, q) in rule_law(S, anc)
                t2 = replace_at(t, path, (rule..., nothing, nothing))
                b = index[key(t2)]
                nG2, nC2 = length(growable(S, t2)), length(cherries(t2))
                fwd = pg / nG * q
                rev = (nG2 > 0 ? 0.5 : 1.0) / nC2
                acc = min(1.0, pi[b] * rev / (pi[a] * fwd))
                P[a, b] += fwd * acc
            end
        end
        for path in C
            node = subtree(t, path)
            anc = ancestors(t, path)
            rule = (node[1], node[2], node[3], node[4])
            q = sum(p for (r, p) in rule_law(S, anc) if r == rule)
            t2 = replace_at(t, path, nothing)
            b = index[key(t2)]
            nG2, nC2 = length(growable(S, t2)), length(cherries(t2))
            fwd = (1 - pg) / nC
            rev = (nC2 > 0 ? 0.5 : 1.0) / nG2 * q
            acc = min(1.0, pi[b] * rev / (pi[a] * fwd))
            P[a, b] += fwd * acc
        end
        P[a, a] += 1 - sum(P[a, :])
    end
    return (trees = trees, keys = keys, pi = pi, P = P)
end

subtree(t, path) = isempty(path) ? t : subtree(path[1] == 0 ? t[5] : t[6], path[2:end])

function replace_at(t, path, new)
    isempty(path) && return new
    (j, c, s, A, l, r) = t
    return path[1] == 0 ? (j, c, s, A, replace_at(l, path[2:end], new), r) :
        (j, c, s, A, l, replace_at(r, path[2:end], new))
end

function ancestors(t, path)
    out = Any[]
    node = t
    for step in path
        (j, c, s, A, l, r) = node
        push!(out, (j, c, s, A, step == 0))
        node = step == 0 ? l : r
    end
    return out
end

growable(S, t) = [p for p in leaves(t) if split_prob(S, ancestors(t, p)) > 0]

function cherries(t, path = Int[])
    t === nothing && return Vector{Int}[]
    t[5] === nothing && t[6] === nothing && return [path]
    return vcat(cherries(t[5], vcat(path, 0)), cherries(t[6], vcat(path, 1)))
end

# ─── Backlog gap 5: the sparse prior and non-Gaussian leaf likelihoods ─────

# The internal nodes of a tree with the variables eligible there: (var, eligible).
function internal_nodes(S, t, path = Any[])
    t === nothing && return Tuple{Int, Vector{Int}}[]
    (j, c, s, A, l, r) = t
    return vcat(
        [(j, eligible(S, path))],
        internal_nodes(S, l, vcat(path, [(j, c, s, A, true)])),
        internal_nodes(S, r, vcat(path, [(j, c, s, A, false)]))
    )
end

# The rows of `X` in each leaf of `t` (leaves in the order of `leaves(t)`).
function leaf_rows(t, X)
    ls = leaves(t)
    rows = [Int[] for _ in ls]
    for i in axes(X, 1)
        push!(rows[findfirst(==(leaf_path(t, X[i, :])), ls)], i)
    end
    return rows
end

# log of the integral of exp(sum_{i in rows} ell(i, m)) N(m; mu0, tau^2) over m
# and the mean of m under the normalized integrand, by the trapezoid rule on
# mu0 +- width tau.
function leaf_integral(ell, rows, mu0, tau; npts = 40001, width = 14.0)
    grid = range(mu0 - width * tau, mu0 + width * tau; length = npts)
    h = [
        sum((ell(i, m) for i in rows); init = 0.0) - 0.5 * log(2pi * tau^2) -
            (m - mu0)^2 / (2 * tau^2) for m in grid
    ]
    top = maximum(h)
    w = exp.(h .- top)
    w[1] /= 2
    w[end] /= 2
    Z = sum(w) * step(grid)
    return top + log(Z), sum(w .* grid) * step(grid) / Z
end

# The exact posterior of one tree whose leaves have the prior N(mu0, tau^2) and
# a per-row log likelihood ell(i, m) of the leaf value m: the posterior
# probability of each tree of the prior's support, the posterior mean of the
# function at the query rows and of the number of leaves.
function exact_posterior_leafwise(S, X, ell, mu0, tau, Xq)
    support = all_trees(S)
    logw = Float64[]
    vals = Vector{Vector{Float64}}()
    nl = Int[]
    for (t, prior) in support
        rows = leaf_rows(t, X)
        lw = log(prior)
        means = Float64[]
        for r in rows
            lz, m = leaf_integral(ell, r, mu0, tau)
            lw += lz
            push!(means, m)
        end
        ls = leaves(t)
        push!(vals, [means[findfirst(==(leaf_path(t, Xq[q, :])), ls)] for q in axes(Xq, 1)])
        push!(logw, lw)
        push!(nl, length(ls))
    end
    w = exp.(logw .- maximum(logw))
    w ./= sum(w)
    return (
        weights = w, mean = sum(w[k] * vals[k] for k in eachindex(w)),
        nleaves = sum(w .* nl),
    )
end

end # module
