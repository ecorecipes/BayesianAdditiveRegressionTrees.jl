# Trees with numeric cutpoint rules and categorical subset rules, and the
# decision-rule prior of the categorical-subset model (milestone M9).
#
# Written from design note specs/flexbart, sections "Tree prior",
# "Network-structured categorical predictors" and "Nested categorical
# predictors", and Deshpande (2025), section 3. The provenance record is
# design note provenance/flex-subset-rules. The rule law at a node depends
# only on the rules of its ancestors (no data), so the tree prior is proper
# and a grow move that draws its rule from that law cancels the rule density
# in the Metropolis-Hastings ratio.
#
# The package's own prior (each choice is recorded as a difference from the
# engine in the parity report):
#
# - a node is internal with probability `alpha (1 + depth)^(-beta)` if it has
#   at least one eligible variable with an available rule, and is forced
#   terminal otherwise;
# - the variable is uniform over the eligible variables with a rule (with the
#   sparse prior of src/flex/sparse.jl, proportional to the ensemble's
#   theta over them);
# - a numeric variable's cutpoint is uniform over the cutpoints of its grid
#   strictly inside the interval its own ancestors leave;
# - a categorical variable with available level set `A`, `|A| >= 2`, sends a
#   uniformly chosen ordered proper split of `A` left (`2^|A| - 2` choices),
#   or, for a network predictor, a cut of the induced graph `G[A]`;
# - a categorical variable with `|A| < 2` has no rule (the engine resets `A`
#   to all levels instead, D5).

using LinearAlgebra: Symmetric, eigen

# ─── Trees ─────────────────────────────────────────────────────────────────

# A node pool. Node 1 is the root; 0 means "none". An internal node has a
# variable and either a numeric cutpoint index `cut` (left iff the row's bin
# is below it) or a categorical left set `subset` drawn from the available
# set `avail` (left iff the row's level is in `subset`).
mutable struct _FlexTree
    parent::Vector{Int32}
    left::Vector{Int32}
    right::Vector{Int32}
    var::Vector{Int32}
    cut::Vector{Int32}
    subset::Vector{UInt64}
    avail::Vector{UInt64}
    depth::Vector{Int32}
    value::Vector{Float64}
    used::Vector{Bool}
    free::Vector{Int32}
end

function _FlexTree()
    return _FlexTree(
        Int32[0], Int32[0], Int32[0], Int32[0], Int32[0], UInt64[0], UInt64[0],
        Int32[0], [0.0], [true], Int32[]
    )
end

Base.copy(t::_FlexTree) = _FlexTree(
    copy(t.parent), copy(t.left), copy(t.right), copy(t.var),
    copy(t.cut), copy(t.subset), copy(t.avail), copy(t.depth), copy(t.value), copy(t.used),
    copy(t.free)
)

@inline _flex_isleaf(t::_FlexTree, node::Integer) = t.left[node] == 0

function _flex_newnode!(t::_FlexTree)
    if !isempty(t.free)
        id = pop!(t.free)
        t.used[id] = true
        return id
    end
    push!(t.parent, 0); push!(t.left, 0); push!(t.right, 0); push!(t.var, 0)
    push!(t.cut, 0); push!(t.subset, 0); push!(t.avail, 0); push!(t.depth, 0)
    push!(t.value, 0.0); push!(t.used, true)
    return Int32(length(t.parent))
end

# Split leaf `node` with a rule; returns the two children.
function _flex_grow!(
        t::_FlexTree, node::Integer, var::Integer, cut::Integer, subset::UInt64,
        avail::UInt64
    )
    _flex_isleaf(t, node) || error("node $node is not a leaf")
    l = _flex_newnode!(t)
    r = _flex_newnode!(t)
    for c in (l, r)
        t.parent[c] = node
        t.left[c] = 0
        t.right[c] = 0
        t.var[c] = 0
        t.cut[c] = 0
        t.subset[c] = 0
        t.avail[c] = 0
        t.depth[c] = t.depth[node] + 1
        t.value[c] = 0.0
    end
    t.left[node] = l
    t.right[node] = r
    t.var[node] = var
    t.cut[node] = cut
    t.subset[node] = subset
    t.avail[node] = avail
    return l, r
end

# Remove the two leaf children of `node`.
function _flex_prune!(t::_FlexTree, node::Integer)
    l, r = t.left[node], t.right[node]
    (_flex_isleaf(t, l) && _flex_isleaf(t, r)) || error("node $node is not a cherry")
    for c in (r, l)
        t.used[c] = false
        push!(t.free, c)
    end
    t.left[node] = 0
    t.right[node] = 0
    t.var[node] = 0
    t.cut[node] = 0
    t.subset[node] = 0
    t.avail[node] = 0
    return nothing
end

_flex_leaves(t::_FlexTree) = _flex_leaves!(Int32[], t)
_flex_cherries(t::_FlexTree) = _flex_cherries!(Int32[], t)

function _flex_leaves!(out::Vector{Int32}, t::_FlexTree)
    empty!(out)
    for id in eachindex(t.used)
        t.used[id] && _flex_isleaf(t, id) && push!(out, id)
    end
    return out
end

function _flex_cherries!(out::Vector{Int32}, t::_FlexTree)
    empty!(out)
    for id in eachindex(t.used)
        (
            t.used[id] && !_flex_isleaf(t, id) && _flex_isleaf(t, t.left[id]) &&
                _flex_isleaf(t, t.right[id])
        ) && push!(out, id)
    end
    return out
end

_flex_nleaves(t::_FlexTree) = count(id -> t.used[id] && _flex_isleaf(t, id), eachindex(t.used))

@inline function _flex_goes_left(
        t::_FlexTree, node::Integer, codes::AbstractMatrix{Int32},
        i::Integer, numeric::Vector{Bool}
    )
    v = t.var[node]
    x = codes[i, v]
    return numeric[v] ? x < t.cut[node] : ((t.subset[node] >> x) & UInt64(1)) == UInt64(1)
end

function _flex_leaf(
        t::_FlexTree, codes::AbstractMatrix{Int32}, i::Integer,
        numeric::Vector{Bool}
    )
    node = Int32(1)
    while !_flex_isleaf(t, node)
        node = _flex_goes_left(t, node, codes, i, numeric) ? t.left[node] : t.right[node]
    end
    return node
end

# A canonical string of the shape and rules (left subtree first), for tests
# and for counting visits to tree states.
function _flex_key(t::_FlexTree, node::Integer = 1)
    _flex_isleaf(t, node) && return "."
    rule = t.subset[node] == 0 && t.avail[node] == 0 ? "$(t.var[node]):$(t.cut[node])" :
        "$(t.var[node])/$(string(t.subset[node]; base = 2))"
    return "($rule " * _flex_key(t, t.left[node]) * " " * _flex_key(t, t.right[node]) * ")"
end

# ─── The rule prior of one ensemble ────────────────────────────────────────

# `vars`: the predictors the ensemble may split on. `coarse[j]` and `fine[j]`
# are the predictors of the ensemble that `j` is nested in and that are
# nested in `j`; `components` the connected components of the nesting graph
# on the ensemble's categorical predictors; `maps[(f, c)][k + 1]` the code of
# predictor `c` that contains level `k` of predictor `f`.
struct _FlexRulePrior
    layout::_FlexLayout
    numeric::Vector{Bool}
    vars::Vector{Int}
    alpha::Float64
    beta::Float64
    graph_cut::Symbol
    nest_v::Bool
    nest_option::Int
    nest_c::Bool
    coarse::Vector{Vector{Int}}
    fine::Vector{Vector{Int}}
    components::Vector{Vector{Int}}
    maps::Dict{Tuple{Int, Int}, Vector{Int}}
end

const _FLEX_GRAPH_CUTS = (:uniform_edge, :balanced_edge, :fiedler, :spanning_tree_fiedler)

function _FlexRulePrior(
        layout::_FlexLayout, vars::Vector{Int}; alpha = 0.95, beta = 2.0,
        graph_cut::Symbol = :uniform_edge, nest_v::Bool = false, nest_option::Integer = 3,
        nest_c::Bool = false
    )
    a = _check_open_unit("alpha", alpha)
    b = _check_finite("beta", beta)
    b >= 0 || throw(ArgumentError("beta must be nonnegative, got $(repr(beta))"))
    if !(graph_cut in _FLEX_GRAPH_CUTS)
        throw(
            ArgumentError(
                "graph_cut must be one of $(_list_options(_FLEX_GRAPH_CUTS)), " *
                    "got $(repr(graph_cut))"
            )
        )
    end
    nest_option in 0:3 || throw(
        ArgumentError(
            "nest_option must be 0, 1, 2 or 3, got " *
                "$(repr(nest_option))"
        )
    )
    p = _flex_p(layout)
    allunique(vars) && all(j -> 1 <= j <= p, vars) || throw(
        ArgumentError(
            "the predictors of an ensemble must be distinct indices in 1:$p, got $vars"
        )
    )
    numeric = [k === :numeric for k in layout.kind]
    coarse = [Int[] for _ in 1:p]
    fine = [Int[] for _ in 1:p]
    maps = Dict{Tuple{Int, Int}, Vector{Int}}()
    for (f, c, map) in layout.nesting
        (f in vars && c in vars) || continue
        push!(coarse[f], c)
        push!(fine[c], f)
        maps[(f, c)] = map
    end
    # Components of the nesting graph on the ensemble's categoricals.
    cats = [j for j in vars if !numeric[j]]
    component = Dict{Int, Int}()
    components = Vector{Int}[]
    for j in cats
        haskey(component, j) && continue
        push!(components, Int[])
        stack = [j]
        component[j] = length(components)
        while !isempty(stack)
            u = pop!(stack)
            push!(components[end], u)
            for w in vcat(coarse[u], fine[u])
                haskey(component, w) && continue
                component[w] = length(components)
                push!(stack, w)
            end
        end
        sort!(components[end])
    end
    return _FlexRulePrior(
        layout, numeric, sort(vars), a, b, graph_cut, nest_v,
        Int(nest_option), nest_c, coarse, fine, components, maps
    )
end

# Scratch space for the context of one node.
struct _FlexContext
    lo::Vector{Int}
    hi::Vector{Int}
    mask::Vector{UInt64}
    nest_ok::Vector{Bool}
    run::Vector{Int}
    eligible::Vector{Int}
end

_FlexContext(p::Integer) = _FlexContext(
    zeros(Int, p), zeros(Int, p), zeros(UInt64, p),
    fill(true, p), Int[], Int[]
)

@inline _flex_full_mask(K::Integer) = K >= 64 ? typemax(UInt64) : (UInt64(1) << K) - UInt64(1)

# The levels of predictor `j` that the ancestors of `node` leave available.
function _flex_available_levels(t::_FlexTree, node::Integer, j::Integer, prior::_FlexRulePrior)
    A = _flex_full_mask(_flex_nlevels(prior.layout, j))
    child = node
    a = t.parent[child]
    while a != 0
        v = t.var[a]
        if !prior.numeric[v]
            branch = t.left[a] == child ? t.subset[a] : (t.avail[a] & ~t.subset[a])
            if v == j
                return A & branch
            elseif prior.nest_c && v in prior.coarse[j]
                # A coarser relative: the levels of j inside its branch.
                map = prior.maps[(j, v)]
                inside = UInt64(0)
                for k in eachindex(map)
                    ((branch >> map[k]) & UInt64(1)) == 1 && (inside |= UInt64(1) << (k - 1))
                end
                return A & inside
            elseif prior.nest_c && v in prior.fine[j]
                # A finer relative: the levels of j that contain its branch.
                map = prior.maps[(v, j)]
                containing = UInt64(0)
                for k in eachindex(map)
                    ((branch >> (k - 1)) & UInt64(1)) == 1 && (containing |= UInt64(1) << map[k])
                end
                A &= containing
            end
        end
        child = a
        a = t.parent[child]
    end
    return A
end

# Which predictors the nesting-aware variable choice allows at `node`
# (all of them unless `nest_v`), from the specification's table.
function _flex_nest_eligible!(
        ctx::_FlexContext, t::_FlexTree, node::Integer,
        prior::_FlexRulePrior
    )
    fill!(ctx.nest_ok, true)
    prior.nest_v || return nothing
    run = ctx.run
    empty!(run)
    child = node
    a = t.parent[child]
    while a != 0 && !prior.numeric[t.var[a]]
        push!(run, t.var[a])
        child = a
        a = t.parent[child]
    end
    option = prior.nest_option
    for comp in prior.components
        length(comp) == 1 && continue
        nearest = 0
        for v in run
            if v in comp
                nearest = v
                break
            end
        end
        for w in comp
            ctx.nest_ok[w] = if nearest == 0
                option == 0 ? true :
                    option == 1 ? isempty(prior.coarse[w]) :
                    option == 2 ? isempty(prior.fine[w]) :
                    (!isempty(prior.fine[w]) && !isempty(prior.coarse[w]))
            else
                w == nearest ||
                    (option in (1, 3) && w in prior.fine[nearest]) ||
                    (option in (2, 3) && w in prior.coarse[nearest])
            end
        end
    end
    return nothing
end

# Fill `ctx` for `node`: the numeric intervals, the categorical level sets
# and the eligible variables that have at least one rule.
function _flex_context!(ctx::_FlexContext, t::_FlexTree, node::Integer, prior::_FlexRulePrior)
    layout = prior.layout
    for j in prior.vars
        if prior.numeric[j]
            ctx.lo[j] = 1
            ctx.hi[j] = length(layout.cutpoints[j])
        end
    end
    child = node
    a = t.parent[child]
    while a != 0
        v = t.var[a]
        if prior.numeric[v]
            if t.left[a] == child
                ctx.hi[v] = min(ctx.hi[v], t.cut[a] - 1)
            else
                ctx.lo[v] = max(ctx.lo[v], t.cut[a] + 1)
            end
        end
        child = a
        a = t.parent[child]
    end
    _flex_nest_eligible!(ctx, t, node, prior)
    empty!(ctx.eligible)
    for j in prior.vars
        ctx.nest_ok[j] || continue
        if prior.numeric[j]
            ctx.lo[j] <= ctx.hi[j] && push!(ctx.eligible, j)
        else
            ctx.mask[j] = _flex_available_levels(t, node, j, prior)
            count_ones(ctx.mask[j]) >= 2 && push!(ctx.eligible, j)
        end
    end
    return ctx
end

# The prior probability that `node` is internal.
function _flex_split_probability(
        ctx::_FlexContext, t::_FlexTree, node::Integer,
        prior::_FlexRulePrior
    )
    _flex_context!(ctx, t, node, prior)
    isempty(ctx.eligible) && return 0.0
    return prior.alpha * (1 + t.depth[node])^(-prior.beta)
end

# ─── Drawing a rule ────────────────────────────────────────────────────────

# A uniformly chosen ordered proper split of the levels in `A`: each level
# left with probability 1/2, conditioned on both sides being non-empty.
function _flex_uniform_split(rng::AbstractRNG, A::UInt64)
    while true
        s = rand(rng, UInt64) & A
        (s != 0 && s != A) && return s
    end
    return
end

# The levels of `A` connected to `start` in the graph `G` restricted to `A`.
function _flex_component(G::BitMatrix, A::UInt64, start::Integer)
    seen = UInt64(1) << start
    stack = [start]
    while !isempty(stack)
        u = pop!(stack)
        for w in 0:(size(G, 1) - 1)
            if ((A >> w) & 1) == 1 && ((seen >> w) & 1) == 0 && G[u + 1, w + 1]
                seen |= UInt64(1) << w
                push!(stack, w)
            end
        end
    end
    return seen
end

function _flex_bits(A::UInt64)
    out = Int[]
    for k in 0:63
        ((A >> k) & 1) == 1 && push!(out, k)
    end
    return out
end

# A uniform spanning tree of G[A] by Wilson's algorithm (loop-erased random
# walks with uniform steps to neighbours in A), as the edges (k, next[k]).
function _flex_spanning_tree(rng::AbstractRNG, G::BitMatrix, A::UInt64)
    vertices = _flex_bits(A)
    K = size(G, 1)
    intree = falses(K)
    next = fill(-1, K)
    neighbours = [[w for w in vertices if G[u + 1, w + 1]] for u in 0:(K - 1)]
    intree[vertices[1] + 1] = true
    for v in vertices
        u = v
        while !intree[u + 1]
            nb = neighbours[u + 1]
            next[u + 1] = nb[rand(rng, 1:length(nb))]
            u = next[u + 1]
        end
        u = v
        while !intree[u + 1]
            intree[u + 1] = true
            u = next[u + 1]
        end
    end
    return [(v, next[v + 1]) for v in vertices[2:end]]
end

# The vertices of a tree (edge list on the vertices of A) on the side of
# `start` once edge `skip` is removed.
function _flex_tree_side(edges::Vector{Tuple{Int, Int}}, skip::Integer, start::Integer)
    side = UInt64(1) << start
    changed = true
    while changed
        changed = false
        for (e, (a, b)) in enumerate(edges)
            e == skip && continue
            ina = ((side >> a) & 1) == 1
            inb = ((side >> b) & 1) == 1
            if ina != inb
                side |= (UInt64(1) << a) | (UInt64(1) << b)
                changed = true
            end
        end
    end
    return side
end

# ─── Fiedler-vector cuts ───────────────────────────────────────────────────
# design note specs/flexbart, "Network-structured categorical predictors",
# graph_cut_type 1 and 4: split a connected G[A] by the sign of the Fiedler
# vector (an eigenvector of the second smallest eigenvalue of L = D - A),
# negative entries left and the rest right. The specification leaves the
# eigen-solver's sign and a repeated second eigenvalue open ("Not
# established", item 3); the package's convention, which makes the law of the
# cut independent of the solver: the Fiedler vector is drawn uniformly on the
# unit sphere of the eigenspace of lambda_2 (eigenvalues within
# `_FLEX_FIEDLER_EIGTOL * max(1, lambda_max)` of lambda_2 are the same
# eigenvalue), which is a random sign when lambda_2 is simple; an entry with
# absolute value at most `_FLEX_FIEDLER_ZEROTOL` (of a unit vector) is zero
# and goes right. Edge weights are not used (the adjacency is 0/1).

const _FLEX_FIEDLER_EIGTOL = 1.0e-8
const _FLEX_FIEDLER_ZEROTOL = 1.0e-9

# The Laplacian of G restricted to `vertices` (level codes), in their order.
function _flex_laplacian(G::BitMatrix, vertices::Vector{Int})
    k = length(vertices)
    L = zeros(k, k)
    for a in 1:k, b in 1:k
        (a != b && G[vertices[a] + 1, vertices[b] + 1]) || continue
        L[a, b] = -1.0
        L[a, a] += 1.0
    end
    return L
end

# The Laplacian of a spanning tree given as edges between level codes.
function _flex_tree_laplacian(edges::Vector{Tuple{Int, Int}}, vertices::Vector{Int})
    k = length(vertices)
    L = zeros(k, k)
    position = Dict(v => i for (i, v) in enumerate(vertices))
    for (u, w) in edges
        a, b = position[u], position[w]
        L[a, b] -= 1.0
        L[b, a] -= 1.0
        L[a, a] += 1.0
        L[b, b] += 1.0
    end
    return L
end

# The left set of the Fiedler cut of a connected graph on the levels of `A`
# (in increasing order) with Laplacian `L`.
function _flex_fiedler_split(rng::AbstractRNG, A::UInt64, L::Matrix{Float64})
    vertices = _flex_bits(A)
    k = length(vertices)
    F = eigen(Symmetric(L))
    lambda = F.values
    tol = _FLEX_FIEDLER_EIGTOL * max(1.0, abs(lambda[end]))
    lambda[2] > tol || throw(
        NumericalStateError(
            "the Fiedler cut needs a connected " *
                "graph, but the second eigenvalue of its Laplacian is $(lambda[2])"
        )
    )
    v = zeros(k)
    for i in 2:k
        abs(lambda[i] - lambda[2]) <= tol || break
        g = randn(rng)
        for a in 1:k
            v[a] += g * F.vectors[a, i]
        end
    end
    len = sqrt(sum(abs2, v))
    left = UInt64(0)
    for a in 1:k
        v[a] / len < -_FLEX_FIEDLER_ZEROTOL && (left |= UInt64(1) << vertices[a])
    end
    (left != 0 && left != A) || throw(
        NumericalStateError(
            "the Fiedler cut of the " *
                "levels $(vertices) left one side empty"
        )
    )
    return left
end

# A cut of the network predictor's graph restricted to `A`, as the left set.
function _flex_network_split(rng::AbstractRNG, A::UInt64, G::BitMatrix, graph_cut::Symbol)
    vertices = _flex_bits(A)
    # Connected components of G[A].
    comps = UInt64[]
    rest = A
    while rest != 0
        start = trailing_zeros(rest)
        c = _flex_component(G, A, start)
        push!(comps, c)
        rest &= ~c
    end
    if length(comps) > 1
        # Each component left or right with probability 1/2, both sides
        # non-empty.
        while true
            s = UInt64(0)
            for c in comps
                rand(rng, Bool) && (s |= c)
            end
            (s != 0 && s != A) && return s
        end
    end
    graph_cut === :fiedler && return _flex_fiedler_split(rng, A, _flex_laplacian(G, vertices))
    edges = _flex_spanning_tree(rng, G, A)
    graph_cut === :spanning_tree_fiedler &&
        return _flex_fiedler_split(rng, A, _flex_tree_laplacian(edges, vertices))
    sides = [_flex_tree_side(edges, e, edges[e][1]) for e in eachindex(edges)]
    e = if graph_cut === :uniform_edge
        rand(rng, 1:length(edges))
    else
        # Probability proportional to the size of the smaller component.
        weights = [min(count_ones(s), length(vertices) - count_ones(s)) for s in sides]
        u = rand(rng) * sum(weights)
        k = 1
        acc = weights[1]
        while u >= acc && k < length(weights)
            k += 1
            acc += weights[k]
        end
        k
    end
    side = sides[e]
    return rand(rng, Bool) ? side : (A & ~side)
end

# Draw a rule at `node` whose context is in `ctx` (at least one eligible
# variable): (variable, cutpoint index, left set, available set). Without a
# sparse prior the variable is uniform over the eligible ones; with one
# (src/flex/sparse.jl) it has probability theta_j / W_u, W_u the total of
# theta over the eligible variables.
function _flex_draw_rule(
        rng::AbstractRNG, ctx::_FlexContext, prior::_FlexRulePrior,
        sparse = nothing
    )
    j = _flex_pick_variable(rng, ctx.eligible, sparse)
    if prior.numeric[j]
        return (j, rand(rng, ctx.lo[j]:ctx.hi[j]), UInt64(0), UInt64(0))
    end
    A = ctx.mask[j]
    G = prior.layout.adjacency[j]
    s = G === nothing ? _flex_uniform_split(rng, A) :
        _flex_network_split(rng, A, G, prior.graph_cut)
    return (j, 0, s, A)
end

# A tree drawn from the prior (all leaves zero).
function _flex_draw_prior_tree(rng::AbstractRNG, prior::_FlexRulePrior)
    t = _FlexTree()
    ctx = _FlexContext(_flex_p(prior.layout))
    pending = Int32[1]
    while !isempty(pending)
        node = pop!(pending)
        p = _flex_split_probability(ctx, t, node, prior)
        rand(rng) < p || continue
        v, c, s, A = _flex_draw_rule(rng, ctx, prior)
        l, r = _flex_grow!(t, node, v, c, s, A)
        push!(pending, r, l)
    end
    return t
end
