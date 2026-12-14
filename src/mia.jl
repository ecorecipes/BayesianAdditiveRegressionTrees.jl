# Missingness incorporated in attributes (MIA), with optional missingness
# indicators: the model of bartMachine's missing-data features (milestone M9).
#
# Written by the implementer role from the approved functional specification
# design note specs/bartmachine (verified 2026-11-29) and the papers it cites:
# Kapelner and Bleich, "Prediction with missing data via Bayesian additive
# regression trees" (arXiv:1306.0618, Canadian Journal of Statistics 2015),
# section 2.4 and Algorithm 1; Kapelner and Bleich (2016), "bartMachine",
# Journal of Statistical Software 70(4), sections 2 and 4.7 to 4.10. No source
# of bartMachine was read. Provenance: design note provenance/mia-model.
#
# The model differs from the package's grid model in its rules. A rule is
# `(j, c, d)`: a present value goes left when `x_j <= c`, a missing value goes
# to the side named by the direction `d`. The split values available at a
# node are the distinct present values of `x_j` among the node's training
# rows, except the largest, so every rule leaves both children non-empty and
# there is no grid. A predictor is eligible at a node when it has at least
# two distinct present values there. The rule prior is
#
#     pi_u(j, c, d) = w_j / (sum of w_h over the eligible h) * 1 / c_u(j) * 1 / 2,
#
# with `w` the covariate weights (uniform by default), and the tree prior is
# the package's local legal-rule prior with forced terminal nodes (see
# treeprior.jl): a node splits with probability `alpha (1 + depth)^-beta` when
# it has an eligible predictor, and zero otherwise. The leaves are
# integrated out of the structure moves (grow, prune, change), whose
# Metropolis-Hastings ratios are those of this prior, so the chain is
# reversible with respect to the stated posterior. Where this departs from
# bartMachine 1.4.2 (whose grow and prune ratios omit pi_P / pi_G and count
# all leaves, and whose eligibility counts a missing value as a distinct
# value) is recorded in design note parity/bartmachine.

using Random: randperm

# ─── Trees with missing-value directions ────────────────────────────────────

# A tree as a node pool. Node 1 is the root; 0 means "no node". `growable`
# records, for a leaf, whether its training rows have an eligible predictor
# (it is computed when the leaf is created; a leaf's rows do not change while
# it is a leaf).
mutable struct _MIATree
    var::Vector{Int32}
    cut::Vector{Float64}
    missleft::Vector{Bool}
    left::Vector{Int32}
    right::Vector{Int32}
    parent::Vector{Int32}
    depth::Vector{Int32}
    value::Vector{Float64}
    used::Vector{Bool}
    growable::Vector{Bool}
    free::Vector{Int32}
end

_MIATree(root_growable::Bool) = _MIATree(
    Int32[0], [NaN], [false], Int32[0], Int32[0],
    Int32[0], Int32[0], [0.0], [true], [root_growable], Int32[]
)

@inline _mia_isleaf(tree::_MIATree, v::Integer) = tree.left[v] == 0
@inline function _mia_ischerry(tree::_MIATree, v::Integer)
    l = tree.left[v]
    return l != 0 && _mia_isleaf(tree, l) && _mia_isleaf(tree, tree.right[v])
end

function _mia_alloc!(tree::_MIATree)
    if isempty(tree.free)
        push!(tree.var, 0); push!(tree.cut, NaN); push!(tree.missleft, false)
        push!(tree.left, 0); push!(tree.right, 0); push!(tree.parent, 0)
        push!(tree.depth, 0); push!(tree.value, 0.0); push!(tree.used, true)
        push!(tree.growable, false)
        return Int32(length(tree.var))
    end
    id = pop!(tree.free)
    tree.var[id] = 0; tree.cut[id] = NaN; tree.missleft[id] = false
    tree.left[id] = 0; tree.right[id] = 0; tree.value[id] = 0.0
    tree.used[id] = true
    return id
end

function _mia_split!(
        tree::_MIATree, node::Integer, var::Integer, cut::Float64,
        missleft::Bool, growable_left::Bool, growable_right::Bool
    )
    l = _mia_alloc!(tree)
    r = _mia_alloc!(tree)
    for (child, g) in ((l, growable_left), (r, growable_right))
        tree.parent[child] = node
        tree.depth[child] = tree.depth[node] + 1
        tree.growable[child] = g
    end
    tree.var[node] = var
    tree.cut[node] = cut
    tree.missleft[node] = missleft
    tree.left[node] = l
    tree.right[node] = r
    return (l, r)
end

# Remove the two leaf children of `node`. A node that had a rule has an
# eligible predictor, so it is growable as a leaf.
function _mia_collapse!(tree::_MIATree, node::Integer)
    for child in (tree.left[node], tree.right[node])
        tree.used[child] = false
        push!(tree.free, child)
    end
    tree.left[node] = 0
    tree.right[node] = 0
    tree.var[node] = 0
    tree.cut[node] = NaN
    tree.growable[node] = true
    return nothing
end

function _mia_nodes(pred, tree::_MIATree)
    return Int32[v for v in eachindex(tree.used) if tree.used[v] && pred(tree, v)]
end
_mia_leaves(tree::_MIATree) = _mia_nodes(_mia_isleaf, tree)
_mia_cherries(tree::_MIATree) = _mia_nodes(_mia_ischerry, tree)
_mia_growable_leaves(tree::_MIATree) =
    _mia_nodes((t, v) -> _mia_isleaf(t, v) && t.growable[v], tree)

# A present value goes left when `x <= cut`; a missing value (NaN) follows
# the direction.
@inline _mia_goes_left(x::Float64, cut::Float64, missleft::Bool) =
    isnan(x) ? missleft : x <= cut

# ─── Rules ──────────────────────────────────────────────────────────────────

# Whether predictor `j` has two distinct present values among `rows`.
function _mia_eligible(X::Matrix{Float64}, rows, j::Integer)
    seen = false
    first = 0.0
    @inbounds for i in rows
        x = X[i, j]
        isnan(x) && continue
        if !seen
            first = x
            seen = true
        elseif x != first
            return true
        end
    end
    return false
end

# Whether a node with training rows `rows` has a predictor that is both
# allowed (`allowed === nothing`: every predictor; otherwise a 0/1 mask from
# the interaction constraints) and eligible.
function _mia_growable(X::Matrix{Float64}, rows, allowed = nothing)
    for j in axes(X, 2)
        _mia_allows(allowed, j) || continue
        _mia_eligible(X, rows, j) && return true
    end
    return false
end

@inline _mia_allows(::Nothing, j) = true
@inline _mia_allows(allowed, j) = @inbounds allowed[j]

# The sorted distinct present values of predictor `j` among `rows`, in `vals`.
function _mia_values!(vals::Vector{Float64}, X::Matrix{Float64}, rows, j::Integer)
    empty!(vals)
    @inbounds for i in rows
        x = X[i, j]
        isnan(x) || push!(vals, x)
    end
    sort!(vals)
    unique!(vals)
    return vals
end

_mia_weight(weights, j) = weights === nothing ? 1.0 : weights[j]

# Draw a rule from the rule prior of a node whose training rows are `rows`;
# the node must have an eligible predictor.
function _mia_draw_rule(
        rng::AbstractRNG, X::Matrix{Float64}, rows, weights,
        vals::Vector{Float64}, eligible::Vector{Bool}, allowed = nothing
    )
    p = size(X, 2)
    resize!(eligible, p)
    total = 0.0
    for j in 1:p
        eligible[j] = _mia_allows(allowed, j) && _mia_eligible(X, rows, j)
        eligible[j] && (total += _mia_weight(weights, j))
    end
    total > 0 || error("internal error: a rule was drawn at a node with no eligible predictor")
    u = rand(rng) * total
    chosen = 0
    for j in 1:p
        eligible[j] || continue
        chosen = j
        u -= _mia_weight(weights, j)
        u < 0 && break
    end
    _mia_values!(vals, X, rows, chosen)
    c = vals[rand(rng, 1:(length(vals) - 1))]
    return (Int32(chosen), c, rand(rng, Bool))
end

# log pi_u(j, c, d) at a node with training rows `rows`, or -Inf for a rule
# that is not in the node's support. Used by the tests; the moves never
# evaluate it because it cancels from every ratio.
function _mia_rule_logprior(
        X::Matrix{Float64}, rows, weights, j::Integer, c::Real,
        missleft::Bool, allowed = nothing
    )
    total = 0.0
    for h in axes(X, 2)
        _mia_allows(allowed, h) && _mia_eligible(X, rows, h) && (total += _mia_weight(weights, h))
    end
    (total > 0 && _mia_allows(allowed, j) && _mia_eligible(X, rows, j)) || return -Inf
    vals = _mia_values!(Float64[], X, rows, j)
    k = findfirst(==(Float64(c)), vals)
    (k === nothing || k == length(vals)) && return -Inf
    return log(_mia_weight(weights, j) / total) - log(length(vals) - 1) - log(2.0)
end

# ─── Interaction constraints ────────────────────────────────────────────────

# bartMachine's interaction constraints (addendum 1 of the specification):
# `listed[a]` when model-matrix column `a` appears in a constraint vector, and
# `partners[:, a]` the mask of `{a}` and its partner set `K(a)` (the union, over
# the vectors that hold `a`, of their other elements). The predictors allowed
# at a node depend only on its ancestors: every predictor at the root; below a
# rule on a listed column `a`, `{a} ∪ K(a)`; below a rule on an unlisted
# column, what was allowed at the parent. The rule prior of a node is the
# covariate prior renormalised over its allowed and eligible predictors, and
# a node with none is a forced leaf, as one without an eligible predictor.
struct _MIAConstraint
    listed::Vector{Bool}
    partners::BitMatrix
end

function _mia_constraint(groups::Vector{Vector{Int}}, p::Int)
    listed = fill(false, p)
    partners = falses(p, p)
    for g in groups, a in g
        listed[a] = true
        partners[a, a] = true
        for b in g
            partners[b, a] = true
        end
    end
    return _MIAConstraint(listed, partners)
end

# The allowed mask of `node` (`nothing`: every predictor).
function _mia_allowed(c::Union{Nothing, _MIAConstraint}, tree, node::Integer)
    c === nothing && return nothing
    v = node
    while true
        parent = tree.parent[v]
        parent == 0 && return nothing
        a = tree.var[parent]
        c.listed[a] && return view(c.partners, :, a)
        v = parent
    end
    return
end

# The allowed mask of the children of a node whose own mask is `allowed` and
# whose rule splits on `j`.
_mia_child_allowed(::Nothing, j, allowed) = nothing
_mia_child_allowed(c::_MIAConstraint, j, allowed) =
    c.listed[j] ? view(c.partners, :, j) : allowed

# Resolve the caller's constraints against the model-matrix columns `names`:
# a vector of non-empty vectors whose elements are column numbers (1 to p) or
# column names (strings or symbols, matched against the model-matrix names).
function _mia_resolve_constraints(constraints, names::Vector{String})
    constraints === nothing && return nothing
    p = length(names)
    (constraints isa Union{AbstractVector, Tuple} && !isempty(constraints)) || throw(
        ArgumentError(
            "interaction_constraints must be nothing or a non-empty vector of vectors of " *
                "model-matrix columns (numbers or names), got $(repr(constraints))"
        )
    )
    groups = Vector{Int}[]
    for (g, group) in enumerate(constraints)
        (
            group isa Union{AbstractVector, Tuple} && !(group isa AbstractString) &&
                !isempty(group)
        ) || throw(
            ArgumentError(
                "interaction_constraints[$g] must be a non-empty vector of model-matrix columns, " *
                    "got $(repr(group))"
            )
        )
        resolved = Int[]
        for element in group
            if element isa Bool || !(element isa Union{Integer, AbstractString, Symbol})
                throw(
                    ArgumentError(
                        "interaction_constraints[$g] holds $(repr(element)) of " *
                            "type $(typeof(element)); an element is a column number " *
                            "or a column name"
                    )
                )
            elseif element isa Integer
                1 <= element <= p || throw(
                    ArgumentError(
                        "interaction_constraints[$g] holds the column number $element; the " *
                            "model matrix has the columns 1, ..., $p ($(join(names, ", ")))"
                    )
                )
                push!(resolved, Int(element))
            else
                k = findfirst(==(String(element)), names)
                k === nothing && throw(
                    ArgumentError(
                        "interaction_constraints[$g] holds the name $(repr(String(element))), " *
                            "which is not a model-matrix column; the columns are " *
                            "$(join(names, ", "))"
                    )
                )
                push!(resolved, k)
            end
        end
        push!(groups, unique(resolved))
    end
    return groups
end

# ─── The sampler ────────────────────────────────────────────────────────────

mutable struct _MIASampler
    X::Matrix{Float64}             # model matrix, NaN = missing
    y::Vector{Float64}             # transformed response, or latent minus offset
    labels::Union{Nothing, Vector{Bool}}
    offset::Float64
    trees::Vector{_MIATree}
    leaf_of::Matrix{Int32}         # n × ntrees
    total::Vector{Float64}         # the sum of trees at each training row
    r::Vector{Float64}             # partial residual of the current tree
    sigma2::Float64
    sample_sigma2::Bool
    tau2::Float64                  # leaf prior variance
    alpha::Float64
    beta::Float64
    nu::Float64
    lambda::Float64
    moves::NTuple{3, Float64}       # grow, prune, change
    weights::Union{Nothing, Vector{Float64}}
    constraint::Union{Nothing, _MIAConstraint}
    rng::Xoshiro
    proposed::Vector{Int}
    accepted::Vector{Int}
    # scratch
    rows::Vector{Int32}
    rowsL::Vector{Int32}
    rowsR::Vector{Int32}
    vals::Vector{Float64}
    eligible::Vector{Bool}
    nsum::Vector{Int}
    ssum::Vector{Float64}
end

function _mia_sampler(
        X::Matrix{Float64}, y::Vector{Float64}, labels, offset::Float64;
        ntrees::Int, tau2::Float64, alpha::Float64, beta::Float64, nu::Float64, lambda::Float64,
        sigma2::Float64, sample_sigma2::Bool, moves::NTuple{3, Float64}, weights, rng::Xoshiro,
        constraint::Union{Nothing, _MIAConstraint} = nothing
    )
    n = size(X, 1)
    root_growable = _mia_growable(X, 1:n)
    trees = [_MIATree(root_growable) for _ in 1:ntrees]
    return _MIASampler(
        X, copy(y), labels, offset, trees, ones(Int32, n, ntrees), zeros(n),
        zeros(n), sigma2, sample_sigma2, tau2, alpha, beta, nu, lambda, moves, weights,
        constraint, rng,
        zeros(Int, 3), zeros(Int, 3), Int32[], Int32[], Int32[], Float64[], Bool[], Int[],
        Float64[]
    )
end

@inline _mia_psplit(s::_MIASampler, depth::Integer) = s.alpha * (1 + depth)^(-s.beta)

# The log integrated likelihood of a leaf with `n` rows whose residuals sum to
# `S`, up to terms that cancel in every ratio.
@inline _mia_leaf_ll(n::Integer, S::Float64, sigma2::Float64, tau2::Float64) =
    -0.5 * log1p(n * tau2 / sigma2) + tau2 * S^2 / (2 * sigma2 * (sigma2 + n * tau2))

function _mia_rows!(rows::Vector{Int32}, leaf_of::AbstractVector{Int32}, node::Integer)
    empty!(rows)
    @inbounds for i in eachindex(leaf_of)
        leaf_of[i] == node && push!(rows, i)
    end
    return rows
end

function _mia_rows2!(
        rows::Vector{Int32}, leaf_of::AbstractVector{Int32}, a::Integer,
        b::Integer
    )
    empty!(rows)
    @inbounds for i in eachindex(leaf_of)
        (leaf_of[i] == a || leaf_of[i] == b) && push!(rows, i)
    end
    return rows
end

# Split `rows` by a rule into `rowsL` and `rowsR`; returns the residual sums.
function _mia_partition!(
        rowsL::Vector{Int32}, rowsR::Vector{Int32}, X::Matrix{Float64},
        r::Vector{Float64}, rows, j::Integer, c::Float64, missleft::Bool
    )
    empty!(rowsL)
    empty!(rowsR)
    SL = 0.0
    SR = 0.0
    @inbounds for i in rows
        if _mia_goes_left(X[i, j], c, missleft)
            push!(rowsL, i)
            SL += r[i]
        else
            push!(rowsR, i)
            SR += r[i]
        end
    end
    return (SL, SR)
end

_mia_rsum(r::Vector{Float64}, rows) = (
    S = 0.0; @inbounds(
        for i in rows
            S += r[i]
        end
    ); S
)

# Probability of the moves at a tree: a stump can only grow.
_mia_move_prob(s::_MIASampler, stump::Bool, move::Int) =
    stump ? (move == 1 ? 1.0 : 0.0) : s.moves[move]

# The log Metropolis-Hastings ratio of growing `leaf` of tree `t` by the rule
# `(j, c, missleft)`, with the partial residual in `s.r`. The rule's prior
# mass and its proposal mass are equal and cancel.
function _mia_grow_logratio(
        s::_MIASampler, t::Integer, leaf::Integer, j::Integer, c::Float64,
        missleft::Bool
    )
    tree = s.trees[t]
    leaf_of = view(s.leaf_of, :, t)
    ngrowable = length(_mia_growable_leaves(tree))
    stump = _mia_isleaf(tree, 1)
    # Cherries after the grow: `leaf` becomes one; its parent stops being one
    # if its sibling is a leaf.
    wstar = length(_mia_cherries(tree)) + 1
    parent = tree.parent[leaf]
    if parent != 0
        sibling = tree.left[parent] == leaf ? tree.right[parent] : tree.left[parent]
        _mia_isleaf(tree, sibling) && (wstar -= 1)
    end
    rows = _mia_rows!(s.rows, leaf_of, leaf)
    SL, SR = _mia_partition!(s.rowsL, s.rowsR, s.X, s.r, rows, j, c, missleft)
    nL, nR = length(s.rowsL), length(s.rowsR)
    (nL > 0 && nR > 0) || return (-Inf, false, false)
    child = _mia_child_allowed(s.constraint, j, _mia_allowed(s.constraint, tree, leaf))
    gL = _mia_growable(s.X, s.rowsL, child)
    gR = _mia_growable(s.X, s.rowsR, child)
    d = tree.depth[leaf]
    p = _mia_psplit(s, d)
    pc = _mia_psplit(s, d + 1)
    ll = _mia_leaf_ll(nL, SL, s.sigma2, s.tau2) + _mia_leaf_ll(nR, SR, s.sigma2, s.tau2) -
        _mia_leaf_ll(nL + nR, SL + SR, s.sigma2, s.tau2)
    logr = log(_mia_move_prob(s, false, 2)) - log(_mia_move_prob(s, stump, 1)) +
        log(ngrowable) - log(wstar) +
        log(p) - log1p(-p) + (gL ? log1p(-pc) : 0.0) + (gR ? log1p(-pc) : 0.0) + ll
    return (logr, gL, gR)
end

# The log ratio of pruning the cherry `node` of tree `t`.
function _mia_prune_logratio(s::_MIASampler, t::Integer, node::Integer)
    tree = s.trees[t]
    leaf_of = view(s.leaf_of, :, t)
    l, r = tree.left[node], tree.right[node]
    nw = length(_mia_cherries(tree))
    ngrowable_after = length(_mia_growable_leaves(tree)) - tree.growable[l] -
        tree.growable[r] + 1
    stump_after = node == 1
    _mia_rows!(s.rowsL, leaf_of, l)
    _mia_rows!(s.rowsR, leaf_of, r)
    SL = _mia_rsum(s.r, s.rowsL)
    SR = _mia_rsum(s.r, s.rowsR)
    nL, nR = length(s.rowsL), length(s.rowsR)
    d = tree.depth[node]
    p = _mia_psplit(s, d)
    pc = _mia_psplit(s, d + 1)
    ll = _mia_leaf_ll(nL + nR, SL + SR, s.sigma2, s.tau2) -
        _mia_leaf_ll(nL, SL, s.sigma2, s.tau2) - _mia_leaf_ll(nR, SR, s.sigma2, s.tau2)
    return log(_mia_move_prob(s, stump_after, 1)) - log(_mia_move_prob(s, false, 2)) +
        log(nw) - log(ngrowable_after) +
        log1p(-p) - log(p) - (tree.growable[l] ? log1p(-pc) : 0.0) -
        (tree.growable[r] ? log1p(-pc) : 0.0) + ll
end

# The log ratio of changing the rule of the cherry `node` of tree `t` to
# `(j, c, missleft)`: the likelihood ratio of the two children and the
# terminal factors of the children, whose eligibility can change with the
# rule. The node's rows, and so its rule prior, do not change.
function _mia_change_logratio(
        s::_MIASampler, t::Integer, node::Integer, j::Integer,
        c::Float64, missleft::Bool
    )
    tree = s.trees[t]
    leaf_of = view(s.leaf_of, :, t)
    l, r = tree.left[node], tree.right[node]
    rows = _mia_rows2!(s.rows, leaf_of, l, r)
    # Old children.
    nL_old = 0
    SL_old = 0.0
    SR_old = 0.0
    @inbounds for i in rows
        if leaf_of[i] == l
            nL_old += 1
            SL_old += s.r[i]
        else
            SR_old += s.r[i]
        end
    end
    nR_old = length(rows) - nL_old
    SL, SR = _mia_partition!(s.rowsL, s.rowsR, s.X, s.r, rows, j, c, missleft)
    nL, nR = length(s.rowsL), length(s.rowsR)
    (nL > 0 && nR > 0) || return (-Inf, false, false)
    child = _mia_child_allowed(s.constraint, j, _mia_allowed(s.constraint, tree, node))
    gL = _mia_growable(s.X, s.rowsL, child)
    gR = _mia_growable(s.X, s.rowsR, child)
    pc = _mia_psplit(s, tree.depth[node] + 1)
    ll = _mia_leaf_ll(nL, SL, s.sigma2, s.tau2) + _mia_leaf_ll(nR, SR, s.sigma2, s.tau2) -
        _mia_leaf_ll(nL_old, SL_old, s.sigma2, s.tau2) -
        _mia_leaf_ll(nR_old, SR_old, s.sigma2, s.tau2)
    terminal = (gL ? log1p(-pc) : 0.0) + (gR ? log1p(-pc) : 0.0) -
        (tree.growable[l] ? log1p(-pc) : 0.0) - (tree.growable[r] ? log1p(-pc) : 0.0)
    return (ll + terminal, gL, gR)
end

function _mia_grow!(s::_MIASampler, t::Integer)
    tree = s.trees[t]
    s.proposed[1] += 1
    candidates = _mia_growable_leaves(tree)
    isempty(candidates) && return false
    leaf = candidates[rand(s.rng, 1:length(candidates))]
    leaf_of = view(s.leaf_of, :, t)
    rows = _mia_rows!(s.rows, leaf_of, leaf)
    j, c, missleft = _mia_draw_rule(
        s.rng, s.X, rows, s.weights, s.vals, s.eligible,
        _mia_allowed(s.constraint, tree, leaf)
    )
    logr, gL, gR = _mia_grow_logratio(s, t, leaf, j, c, missleft)
    log(rand(s.rng)) < logr || return false
    # `s.rowsL` and `s.rowsR` hold the children's rows from the ratio.
    l, r = _mia_split!(tree, leaf, j, c, missleft, gL, gR)
    @inbounds for i in s.rowsL
        leaf_of[i] = l
    end
    @inbounds for i in s.rowsR
        leaf_of[i] = r
    end
    s.accepted[1] += 1
    return true
end

function _mia_prune!(s::_MIASampler, t::Integer)
    tree = s.trees[t]
    s.proposed[2] += 1
    candidates = _mia_cherries(tree)
    node = candidates[rand(s.rng, 1:length(candidates))]
    logr = _mia_prune_logratio(s, t, node)
    log(rand(s.rng)) < logr || return false
    leaf_of = view(s.leaf_of, :, t)
    l, r = tree.left[node], tree.right[node]
    @inbounds for i in eachindex(leaf_of)
        (leaf_of[i] == l || leaf_of[i] == r) && (leaf_of[i] = node)
    end
    _mia_collapse!(tree, node)
    s.accepted[2] += 1
    return true
end

function _mia_change!(s::_MIASampler, t::Integer)
    tree = s.trees[t]
    s.proposed[3] += 1
    candidates = _mia_cherries(tree)
    node = candidates[rand(s.rng, 1:length(candidates))]
    leaf_of = view(s.leaf_of, :, t)
    l, r = tree.left[node], tree.right[node]
    rows = _mia_rows2!(s.rows, leaf_of, l, r)
    j, c, missleft = _mia_draw_rule(
        s.rng, s.X, rows, s.weights, s.vals, s.eligible,
        _mia_allowed(s.constraint, tree, node)
    )
    logr, gL, gR = _mia_change_logratio(s, t, node, j, c, missleft)
    log(rand(s.rng)) < logr || return false
    tree.var[node] = j
    tree.cut[node] = c
    tree.missleft[node] = missleft
    tree.growable[l] = gL
    tree.growable[r] = gR
    @inbounds for i in s.rowsL
        leaf_of[i] = l
    end
    @inbounds for i in s.rowsR
        leaf_of[i] = r
    end
    s.accepted[3] += 1
    return true
end

# Draw every leaf of tree `t` from its conditional and refresh `s.total`.
function _mia_draw_leaves!(s::_MIASampler, t::Integer)
    tree = s.trees[t]
    leaf_of = view(s.leaf_of, :, t)
    nn = length(tree.var)
    resize!(s.nsum, nn)
    resize!(s.ssum, nn)
    fill!(s.nsum, 0)
    fill!(s.ssum, 0.0)
    @inbounds for i in eachindex(leaf_of)
        v = leaf_of[i]
        s.nsum[v] += 1
        s.ssum[v] += s.r[i]
    end
    @inbounds for v in 1:nn
        (tree.used[v] && _mia_isleaf(tree, v)) || continue
        var = 1 / (1 / s.tau2 + s.nsum[v] / s.sigma2)
        tree.value[v] = var * s.ssum[v] / s.sigma2 + sqrt(var) * randn(s.rng)
    end
    @inbounds for i in eachindex(leaf_of)
        s.total[i] = (s.y[i] - s.r[i]) + tree.value[leaf_of[i]]
    end
    return nothing
end

# Set `s.r` to the partial residual of tree `t`.
function _mia_residual!(s::_MIASampler, t::Integer)
    tree = s.trees[t]
    @inbounds for i in eachindex(s.r)
        s.r[i] = s.y[i] - s.total[i] + tree.value[s.leaf_of[i, t]]
    end
    return s.r
end

function _mia_tree_step!(s::_MIASampler, t::Integer)
    tree = s.trees[t]
    if _mia_isleaf(tree, 1)
        _mia_grow!(s, t)
    else
        u = rand(s.rng)
        if u < s.moves[1]
            _mia_grow!(s, t)
        elseif u < s.moves[1] + s.moves[2]
            _mia_prune!(s, t)
        else
            _mia_change!(s, t)
        end
    end
    return nothing
end

# One sweep: the latents (probit), every tree in turn, then the noise variance.
function _mia_sweep!(s::_MIASampler)
    if s.labels !== nothing
        @inbounds for i in eachindex(s.y)
            s.y[i] = _draw_probit_latent(s.rng, s.labels[i], s.offset + s.total[i]) - s.offset
        end
    end
    for t in eachindex(s.trees)
        _mia_residual!(s, t)
        _mia_tree_step!(s, t)
        _mia_draw_leaves!(s, t)
    end
    if s.sample_sigma2
        sse = 0.0
        @inbounds for i in eachindex(s.y)
            sse += (s.y[i] - s.total[i])^2
        end
        s.sigma2 = draw_noise_variance(s.rng, s.nu, s.lambda, length(s.y), sse)
    end
    return s
end

# ─── Retained forests ───────────────────────────────────────────────────────

# Trees of all retained draws, each written in preorder; `left` and `right`
# are offsets within the tree's block (0 for a leaf).
struct _MIAForests
    var::Vector{Int32}
    cut::Vector{Float64}
    missleft::Vector{Bool}
    left::Vector{Int32}
    right::Vector{Int32}
    value::Vector{Float64}
    start::Array{Int, 3}            # ntrees × nsave × nchains
end

function _mia_emit!(f, tree::_MIATree, node::Integer, base::Int)
    k = length(f.var) + 1
    push!(f.var, tree.var[node]); push!(f.cut, tree.cut[node])
    push!(f.missleft, tree.missleft[node]); push!(f.left, 0); push!(f.right, 0)
    push!(f.value, tree.value[node])
    if !_mia_isleaf(tree, node)
        f.left[k] = _mia_emit!(f, tree, tree.left[node], base) - base
        f.right[k] = _mia_emit!(f, tree, tree.right[node], base) - base
    end
    return k
end

# Route a row of the model matrix through the tree whose root is at `k`.
@inline function _mia_route(f, X::AbstractMatrix{Float64}, i::Integer, k::Int)
    node = k
    @inbounds while f.left[node] != 0
        goleft = _mia_goes_left(X[i, f.var[node]], f.cut[node], f.missleft[node])
        node = k + (goleft ? f.left[node] : f.right[node])
    end
    return node
end

# ─── The design: model matrix and missingness indicators ────────────────────

# The forest imputation of a design (bartMachine's
# `impute_missingness_with_rf_impute`, src/mia_imputation.jl): the input
# columns with a missing training value, each of which has a copy
# `<name>_imp` in the model matrix, the training predictors with their missing
# values (the rows stacked under new rows at prediction), and the settings of
# the two imputers.
struct _MIAForestImputation
    sources::Vector{Int}
    training::Matrix{Float64}
    iterations::Int                # fit: iterations of the proximity imputer
    ntree::Int                     # fit: trees per iteration
    maxiter::Int                   # prediction: iterations of the chained imputer
    predict_ntree::Int             # prediction: trees per forest
    seed::UInt64                   # prediction: the default generator's seed
end

struct _MIADesign
    X::Matrix{Float64}             # n × p model matrix, NaN = missing
    names::Vector{String}          # model-matrix column names
    input_names::Vector{String}
    indicator_sources::Vector{Int} # input columns that have an indicator column
    means::Union{Nothing, Vector{Float64}}  # mean imputation: the training column means
    forest::Union{Nothing, _MIAForestImputation}
end

_MIADesign(X, names, input_names, indicator_sources) =
    _MIADesign(X, names, input_names, indicator_sources, nothing, nothing)
function _mia_input(X, feature_names)
    if X isa AbstractMatrix
        n, p = size(X)
        names = feature_names === nothing ? ["x$j" for j in 1:p] : _check_feature_names(feature_names, p)
        columns = [view(X, :, j) for j in 1:p]
    elseif Tables.istable(X)
        feature_names === nothing || throw(
            ArgumentError(
                "feature_names cannot be given with a table, whose column names are used"
            )
        )
        cols = Tables.columns(X)
        names = String[string(name) for name in Tables.columnnames(cols)]
        columns = [Tables.getcolumn(cols, Symbol(name)) for name in names]
        isempty(columns) && throw(ArgumentError("the table has no column"))
        n = length(first(columns))
    else
        throw(ArgumentError("X must be a matrix or a Tables.jl table, got $(typeof(X))"))
    end
    p = length(columns)
    out = Matrix{Float64}(undef, n, p)
    for j in 1:p
        column = columns[j]
        length(column) == n || throw(ArgumentError("the columns of X have different lengths"))
        for (i, x) in enumerate(column)
            if ismissing(x)
                out[i, j] = NaN
            elseif x isa Real
                isfinite(x) || throw(
                    ArgumentError(
                        "predictor $(names[j]) has the value $x at row $i; a missing value must " *
                            "be `missing`, and NaN and infinite values are errors"
                    )
                )
                out[i, j] = Float64(x)
            else
                throw(
                    ArgumentError(
                        "predictor $(names[j]) holds $(repr(x)) of type $(typeof(x)) at row $i; " *
                            "bart_mia takes numeric predictors (code a categorical predictor as 0/1 " *
                            "indicator columns first)"
                    )
                )
            end
        end
    end
    return out, names
end

function _mia_design(
        X, feature_names, missing_indicators::Bool; y = nothing,
        outcome = GaussianOutcome(), impute_mean::Bool = false, impute_forest::Bool = false,
        forest_settings = _MIA_FOREST_DEFAULTS, seed::UInt64 = UInt64(0)
    )
    raw, names = _mia_input(X, feature_names)
    return _mia_design_raw(
        raw, names, missing_indicators; y = y, outcome = outcome,
        impute_mean = impute_mean, impute_forest = impute_forest,
        forest_settings = forest_settings, seed = seed
    )
end

# The design of the predictors `raw` (NaN = missing) with input names
# `names`. Model-matrix columns: the predictors (mean-filled with
# `impute_mean`), then a forest-imputed copy `<name>_imp` of each predictor
# with a missing training value (with `impute_forest`), then a missingness
# indicator `M_<name>` of each such predictor (with `missing_indicators`).
function _mia_design_raw(
        raw::Matrix{Float64}, names::Vector{String}, missing_indicators::Bool;
        y = nothing, outcome = GaussianOutcome(), impute_mean::Bool = false,
        impute_forest::Bool = false, forest_settings = _MIA_FOREST_DEFAULTS,
        seed::UInt64 = UInt64(0)
    )
    n = size(raw, 1)
    n >= 2 || throw(ArgumentError("X must have at least two rows, got $n"))
    (impute_mean && missing_indicators) && throw(
        ArgumentError(
            "impute_mean = true cannot be combined with missing_indicators = true (as in " *
                "bartMachine): after mean imputation no training value is missing"
        )
    )
    incomplete = [j for j in axes(raw, 2) if any(isnan, view(raw, :, j))]
    sources = missing_indicators ? incomplete : Int[]
    means = nothing
    if impute_mean
        means = Float64[]
        for j in axes(raw, 2)
            present = filter(!isnan, view(raw, :, j))
            isempty(present) && throw(
                ArgumentError(
                    "predictor $(names[j]) has no observed training value, so its mean is " *
                        "undefined; drop the column before mean imputation"
                )
            )
            push!(means, sum(present) / length(present))
        end
    end
    forest = nothing
    copies = Matrix{Float64}(undef, n, 0)
    if impute_forest
        settings = _mia_forest_settings(forest_settings)
        if isempty(incomplete)
            @warn "impute_forest = true, but no training predictor has a missing value: " *
                "the model matrix gets no imputed copy"
        else
            y === nothing && throw(ArgumentError("forest imputation needs the response"))
            for j in incomplete
                all(isnan, view(raw, :, j)) && throw(
                    ArgumentError(
                        "predictor $(names[j]) has no observed training value, so it cannot be " *
                            "imputed; drop the column before forest imputation"
                    )
                )
            end
            target, classification = _mia_imputation_target(y, outcome, n)
            completed = _rf_impute(
                _forest_backend(), _chain_rng(seed, _MIA_IMPUTATION_STREAM),
                raw, target, classification; iterations = settings.iterations,
                ntree = settings.ntree
            )
            copies = completed[:, incomplete]
            forest = _MIAForestImputation(
                incomplete, copy(raw), settings.iterations,
                settings.ntree, settings.maxiter, settings.predict_ntree, seed
            )
        end
    end
    filled = means === nothing ? raw : _mia_mean_fill(raw, means)
    model = hcat(filled, copies, _mia_indicator_columns(raw, sources))
    copy_names = forest === nothing ? String[] : [names[j] * "_imp" for j in forest.sources]
    all_names = vcat(names, copy_names, ["M_" * names[j] for j in sources])
    allunique(all_names) || throw(
        ArgumentError(
            "the model-matrix column names $(repr(all_names)) are not unique; rename the " *
                "predictors"
        )
    )
    return _MIADesign(model, all_names, names, sources, means, forest)
end

_mia_indicator_columns(raw::Matrix{Float64}, sources::Vector{Int}) =
    Float64[isnan(raw[i, j]) for i in axes(raw, 1), j in sources]

function _mia_mean_fill(raw::Matrix{Float64}, means::Vector{Float64})
    out = copy(raw)
    for j in axes(out, 2), i in axes(out, 1)
        isnan(out[i, j]) && (out[i, j] = means[j])
    end
    return out
end

# The training predictors as the model sees them: with their missing values
# (NaN), mean-filled under mean imputation without forest imputation.
_mia_training_raw(design::_MIADesign) = design.forest !== nothing ? design.forest.training :
    design.X[:, 1:length(design.input_names)]

# The new rows `Xnew` (the fit's predictors) as rows of the model matrix:
# mean-filled with the training means, forest-imputed copies (equal to the
# value where it is present), and indicators of the same source columns
# computed from the new rows' own missing values. `rng` draws the forests of
# the copies of missing values (default: a generator seeded from the fit).
function _mia_new_rows(design::_MIADesign, Xnew; rng = nothing)
    raw = _mia_new_raw(design, Xnew)
    filled = design.means === nothing ? raw : _mia_mean_fill(raw, design.means)
    copies = design.forest === nothing ? Matrix{Float64}(undef, size(raw, 1), 0) :
        _mia_new_copies(design.forest, raw, rng)
    return hcat(filled, copies, _mia_indicator_columns(raw, design.indicator_sources))
end

function _mia_new_raw(design::_MIADesign, Xnew)
    if Xnew isa AbstractMatrix
        size(Xnew, 2) == length(design.input_names) || throw(
            ArgumentError(
                "Xnew must have the $(length(design.input_names)) predictors of the fit, got " *
                    "$(size(Xnew, 2)) columns"
            )
        )
        raw, _ = _mia_input(Xnew, design.input_names)
    else
        raw, names = _mia_input(Xnew, nothing)
        names == design.input_names || throw(
            ArgumentError(
                "the table must have the columns $(repr(design.input_names)) in that order, got " *
                    "$(repr(names))"
            )
        )
    end
    return raw
end

# ─── Calibration ────────────────────────────────────────────────────────────

# The noise scale estimate on the transformed scale: the residual standard
# deviation (divisor n - 1) of a least-squares fit of the transformed
# response on an intercept and every model-matrix column, missing values
# replaced by their column's mean and columns with no present value left
# out; or the response's standard deviation when the model matrix has at
# least as many columns as rows or `method = :var`.
function _mia_sigest(X::Matrix{Float64}, ytilde::Vector{Float64}, method)
    n, p = size(X)
    if method === :var || p >= n
        return _mia_std(ytilde)
    end
    cols = Vector{Vector{Float64}}()
    push!(cols, ones(n))
    for j in 1:p
        present = filter(!isnan, view(X, :, j))
        isempty(present) && continue
        m = sum(present) / length(present)
        push!(cols, [isnan(x) ? m : x for x in view(X, :, j)])
    end
    A = reduce(hcat, cols)
    F = qr!(copy(A), ColumnNorm())
    coef = F \ ytilde
    resid = ytilde .- A * coef
    return sqrt(sum(abs2, resid .- sum(resid) / n) / (n - 1))
end

_mia_std(x::AbstractVector{Float64}) =
    (m = sum(x) / length(x); sqrt(sum(abs2, x .- m) / (length(x) - 1)))

# ─── Fits ───────────────────────────────────────────────────────────────────

"""
    MIAFit

The result of [`bart_mia`](@ref): retained draws of a sum-of-trees model
whose rules carry a direction for missing values. Use `predict`,
[`sigma`](@ref), `fitted`, [`variable_inclusion`](@ref variable_inclusion(::MIAFit)),
[`interaction_counts`](@ref) and [`acceptance_rates`](@ref).

Fields (read-only): `names` (model-matrix columns: the predictors, then the
forest-imputed copies `<name>_imp`, then the missingness indicators
`M_<name>`), `input_names`, `indicator_sources` (predictors that have an
indicator), `imputed_sources` (predictors that have a forest-imputed copy),
`imputation_means` (the training means of a mean-imputed fit, or `nothing`),
`interaction_constraints` (the constraint vectors as model-matrix column
numbers, or `nothing`), `outcome` (`:gaussian` or `:probit`),
`ntrees`, `nburn`, `nsave`, `nchains`, `seed`, the hyperparameters `alpha`,
`beta`, `k`, `nu`, `calibration_q`, `lambda` (transformed scale), `sigest`
(original units; `NaN` for probit), `leaf_sd` (leaf prior standard
deviation, transformed or latent scale), `offset` (probit), `y_min` and
`y_range` (the response transform of a Gaussian fit), and
`move_probabilities`.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = [0.0 1.0; 1.0 missing; 2.0 3.0; 3.0 2.0; 4.0 missing; 5.0 0.0];

julia> fit = bart_mia(X, [1.0, 2.0, 2.5, 4.0, 5.0, 6.5]; ntrees = 5, nburn = 10,
                      nsave = 20, seed = 1, missing_indicators = true);

julia> fit.names
3-element Vector{String}:
 "x1"
 "x2"
 "M_x2"
```
"""
struct MIAFit
    design::_MIADesign
    outcome::Symbol
    labels::Union{Nothing, Vector{Bool}}
    y::Vector{Float64}
    forests::_MIAForests
    sigmas::Matrix{Float64}
    ntrees::Int
    nburn::Int
    nsave::Int
    nchains::Int
    seed::UInt64
    alpha::Float64
    beta::Float64
    k::Float64
    nu::Float64
    calibration_q::Float64
    lambda::Float64
    sigest::Float64
    leaf_sd::Float64
    offset::Float64
    y_min::Float64
    y_range::Float64
    move_probabilities::NTuple{3, Float64}
    proposed::Matrix{Int}          # 3 × nchains
    accepted::Matrix{Int}
    interaction_constraints::Union{Nothing, Vector{Vector{Int}}}
end

function Base.getproperty(fit::MIAFit, name::Symbol)
    name === :names && return getfield(fit, :design).names
    name === :input_names && return getfield(fit, :design).input_names
    name === :indicator_sources && return getfield(fit, :design).indicator_sources
    name === :imputation_means && return getfield(fit, :design).means
    if name === :imputed_sources
        forest = getfield(fit, :design).forest
        return forest === nothing ? Int[] : copy(forest.sources)
    end
    return getfield(fit, name)
end

Base.propertynames(::MIAFit) = (
    :names, :input_names, :indicator_sources, :imputed_sources,
    :imputation_means, :outcome, :ntrees, :nburn, :nsave, :nchains, :seed, :alpha, :beta, :k,
    :nu, :calibration_q, :lambda, :sigest, :leaf_sd, :offset, :y_min, :y_range,
    :move_probabilities, :interaction_constraints,
)

function Base.show(io::IO, fit::MIAFit)
    extras = String[]
    isempty(fit.imputed_sources) ||
        push!(extras, "$(length(fit.imputed_sources)) forest-imputed copies")
    isempty(fit.indicator_sources) ||
        push!(extras, "$(length(fit.indicator_sources)) missingness indicators")
    print(
        io, "MIAFit(", fit.outcome, ", ", fit.nsave, " draws x ", fit.nchains, " chains, ",
        fit.ntrees, " trees, ", length(fit.names), " model columns",
        isempty(extras) ? "" : " including " * join(extras, " and "),
        fit.imputation_means === nothing ? "" : ", mean-imputed",
        fit.interaction_constraints === nothing ? "" : ", interaction constraints", ")"
    )
    return nothing
end

function _mia_moves(move_probabilities)
    (move_probabilities isa Union{Tuple, AbstractVector} && length(move_probabilities) == 3) ||
        throw(
        ArgumentError(
            "move_probabilities must hold three nonnegative weights (grow, " *
                "prune, change), got $(repr(move_probabilities))"
        )
    )
    w = Float64[_check_nonnegative("move_probabilities", x) for x in move_probabilities]
    (w[1] > 0 && w[2] > 0) || throw(
        ArgumentError(
            "the grow and prune weights must be positive, got $(repr(move_probabilities))"
        )
    )
    total = sum(w)
    return (w[1] / total, w[2] / total, w[3] / total)
end

function _mia_weights(weights, p::Int)
    weights === nothing && return nothing
    (weights isa AbstractVector && length(weights) == p) || throw(
        ArgumentError(
            "covariate_weights must be a vector with one weight per model-matrix column ($p, " *
                "missingness indicators included), got $(repr(weights))"
        )
    )
    return Float64[_check_positive("covariate_weights", w) for w in weights]
end

"""
    bart_mia(X, y; ntrees = 50, nburn = 250, nsave = 1000, nthin = 1, nchains = 1,
             seed = nothing, rng = nothing, outcome = GaussianOutcome(),
             missing_indicators = false, impute_mean = false, impute_forest = false,
             forest_options = (;), interaction_constraints = nothing,
             k = 2.0, alpha = 0.95, beta = 2.0, nu = 3.0, calibration_q = 0.9, sigest = :ols,
             move_probabilities = (2.5, 2.5, 4.0), covariate_weights = nothing,
             feature_names = nothing) -> MIAFit

Fit a sum-of-trees model that keeps missing predictor values in the data and
routes them through the trees: missingness incorporated in attributes (MIA,
Kapelner and Bleich 2015), the missing-data model of bartMachine.

**Rules.** A splitting rule is a predictor `j`, a value `c` and a direction:
a present value goes left when `x_j <= c`, a missing value goes to the side
the direction names. The values `c` available at a node are the distinct
present values of `x_j` among the node's training rows except the largest
(no grid); a predictor is eligible at a node when it has two distinct present
values there. The prior picks an eligible predictor with probability
proportional to `covariate_weights` (uniform by default), a value uniformly,
and the direction left or right with probability one half. A node at depth
`d` splits with probability `alpha (1 + d)^-beta` when it has an eligible
predictor and is a leaf otherwise.

**Missingness indicators.** With `missing_indicators = true`, a column `M_<name>`,
1 where the value is missing, is appended for every predictor with a missing
value in the training rows. A rule on an indicator separates missing from
present rows. At prediction the indicators are computed from the new rows.

**Mean imputation.** With `impute_mean = true` (bartMachine's
`replace_missing_data_with_x_j_bar`), every missing value of a predictor is
replaced by the mean of its observed training values, at fit and at
prediction (the training means, matched to the new rows' columns by name for
a table and by position for a matrix, as the fit's predictors). A predictor
without an observed value is an error; the option cannot be combined with
`missing_indicators`.

**Forest imputation.** With `impute_forest = true` (bartMachine's
`impute_missingness_with_rf_impute`; needs `import DecisionTree`), a copy
`<name>_imp` of every predictor with a missing training value is appended to
the model matrix; the predictor itself keeps its missing values (or is
mean-filled with `impute_mean`). The training copies come from a
proximity imputer that uses the response (randomForest's `rfImpute`
algorithm: median start, then `iterations` forests of `ntree` trees of `y`,
each missing value replaced by the out-of-bag-proximity-weighted mean of the
column's observed values); at prediction, the new rows are stacked on the
training rows and completed by a chained imputer without the response
(missForest's algorithm: up to `maxiter` passes of forests of
`predict_ntree` trees). `forest_options` sets
`(; iterations = 5, ntree = 300, maxiter = 10, predict_ntree = 100)`, the
engine's defaults. A copy equals the value where it is present. Both imputers
draw from generators derived from the fit's seed (prediction: from the
`rng` given to [`predict`](@ref predict(::MIAFit, ::Any)), by default one
seeded from the fit, so a prediction is reproducible). The trees are grown by
DecisionTree.jl and the out-of-bag proximity of two rows is the package's own
normalisation (the fraction of the trees in which both are out of bag that
put them in one leaf), because randomForest's is undocumented: the imputed
values do **not** match bartMachine's draw for draw. With no missing training
value nothing is copied, with a warning.

**Interaction constraints.** `interaction_constraints` (bartMachine's
argument of that name) is a vector of vectors of model-matrix columns, given
by number or by name (the names of `fit.names`, so indicator and copy columns
can be listed). Each vector is a set of columns allowed to interact; the
partner set `K(a)` of a column is the union of the other members of every
vector that holds it. Below a rule on a listed column `a`, only `a` and
`K(a)` may be split on; below a rule on an unlisted column, the parent's set
applies; at the root every column. The relation is not transitive: with
`[[1, 2], [2, 3]]`, a path `1 → 2 → 3` is allowed. `[[j] for j in 1:p]`
gives an additive model. The constraint restricts the rule prior (the
covariate weights renormalised over the allowed and eligible columns; a node
with none is a leaf), so the moves keep their exact ratios and the
constraint holds in every draw.

**Model.** For a Gaussian outcome the response is mapped to
`(y - min y) / (max y - min y) - 1/2`, the leaf prior is
`N(0, (0.5 / (k sqrt(ntrees)))^2)`, and the noise variance has the inverse
chi-squared prior of Chipman, George and McCulloch calibrated so that
`P(sigma < sigest) = calibration_q`; `sigest = :ols` (default) is the
residual standard deviation of a least-squares fit on all model-matrix
columns with missing values replaced by column means, `:var` the standard
deviation of the response, and a positive number is taken in the units of
`y`. With `outcome = ProbitOutcome()`, `P(y = 1) = Phi(offset + f(x))`,
sampled by Albert and Chib's augmentation with leaf prior
`N(0, (3 / (k sqrt(ntrees)))^2)`; `ProbitOutcome(; offset = 0)` is
bartMachine's classification model.

**Sampler.** Bayesian backfitting with one Metropolis-Hastings structure
move per tree and sweep, the leaves integrated out: grow, prune or change
with probabilities proportional to `move_probabilities` (a stump grows). The
acceptance ratios are those of the prior stated above, so the chain is
reversible with respect to its posterior; where bartMachine 1.4.2 differs is
recorded in the package's parity report. Chains are independent, use the
generators `seed` derives for them, and run on threads when Julia has more
than one; a seed reproduces the fit whatever the number of threads.

Predictors are a numeric matrix or a table of numeric columns; a missing
value is `missing` (NaN and infinite values are errors). Categorical
predictors must be coded as indicator columns first. Observation weights
are not supported: `weights` or `weight_convention` other than `nothing`
raises a `NotImplementedError` naming the keyword (`covariate_weights`
weight the split variables, not the observations).

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> x = collect(0.0:0.1:3.0); y = sin.(x);

julia> X = Matrix{Union{Missing,Float64}}(reshape(x, :, 1)); X[5] = missing;

julia> fit = bart_mia(X, y; ntrees = 10, nburn = 50, nsave = 50, seed = 3);

julia> size(predict(fit, [1.0; missing;;]))
(2,)
```
"""
function bart_mia(
        X, y::AbstractVector; ntrees = 50, nburn = 250, nsave = 1000, nthin = 1,
        nchains = 1, seed = nothing, rng = nothing, outcome::AbstractOutcome = GaussianOutcome(),
        missing_indicators::Bool = false, impute_mean::Bool = false, impute_forest::Bool = false,
        forest_options = (;), interaction_constraints = nothing, k = 2.0, alpha = 0.95,
        beta = 2.0, nu = 3.0, calibration_q = 0.9, sigest = :ols,
        move_probabilities = (2.5, 2.5, 4.0), covariate_weights = nothing, feature_names = nothing,
        weights = nothing, weight_convention = nothing
    )
    _refuse_observation_weights(
        "bart_mia", weights, weight_convention; planned = true,
        reason = "the weighted kernel of the missing-direction rules is not implemented"
    )
    realized = _resolve_seed(seed, rng)
    design = _mia_design(
        X, feature_names, missing_indicators; y = y, outcome = outcome,
        impute_mean = impute_mean, impute_forest = impute_forest,
        forest_settings = forest_options, seed = realized
    )
    return _mia_fit(
        design, y; ntrees = ntrees, nburn = nburn, nsave = nsave, nthin = nthin,
        nchains = nchains, seed = realized, outcome = outcome, k = k,
        alpha = alpha, beta = beta, nu = nu, calibration_q = calibration_q, sigest = sigest,
        move_probabilities = move_probabilities, covariate_weights = covariate_weights,
        interaction_constraints = interaction_constraints
    )
end

function _mia_fit(
        design::_MIADesign, y::AbstractVector; ntrees, nburn, nsave, nthin, nchains,
        seed::UInt64, outcome, k, alpha, beta, nu, calibration_q, sigest, move_probabilities,
        covariate_weights, interaction_constraints = nothing, sample_sigma2::Bool = true,
        initial_sigma2 = nothing
    )
    X = design.X
    n, p = size(X)
    length(y) == n || throw(ArgumentError("y must have one value per row of X ($n), got $(length(y))"))
    m = _check_integer("ntrees", ntrees; min = 1)
    warmup = _check_integer("nburn", nburn; min = 0)
    draws = _check_integer("nsave", nsave; min = 1)
    step = _check_integer("nthin", nthin; min = 1)
    chains = _check_integer("nchains", nchains; min = 1)
    kk = _check_positive("k", k)
    a = _check_open_unit("alpha", alpha)
    b = _check_nonnegative("beta", beta)
    moves = _mia_moves(move_probabilities)
    weights = _mia_weights(covariate_weights, p)
    groups = _mia_resolve_constraints(interaction_constraints, design.names)
    constraint = groups === nothing ? nothing : _mia_constraint(groups, p)
    if outcome isa ProbitOutcome
        labels = _check_binary_labels(y)
        offset, _ = _probit_offset(outcome, labels)
        ytil = zeros(n)
        tau = 3 / (kk * sqrt(m))
        lambda = NaN
        sig_orig = NaN
        y_min, y_range = 0.0, 1.0
        nu_v, q = NaN, NaN
        sigma2_0 = 1.0
        sample_sigma2 = false
        kind = :probit
    elseif outcome isa GaussianOutcome
        labels = nothing
        offset = 0.0
        yv = Float64[_check_finite("y", v) for v in y]
        y_min, y_max = extrema(yv)
        y_max > y_min || throw(
            ArgumentError(
                "y is constant; a Gaussian fit needs a response " *
                    "with two distinct values"
            )
        )
        y_range = y_max - y_min
        ytil = (yv .- y_min) ./ y_range .- 0.5
        tau = 0.5 / (kk * sqrt(m))
        nu_v = _check_positive("nu", nu)
        q = _check_open_unit("calibration_q", calibration_q)
        if sigest isa Real && !(sigest isa Bool)
            sig_t = _check_positive("sigest", sigest) / y_range
        else
            _check_option("sigest", sigest, (:ols, :var))
            sig_t = _mia_sigest(X, ytil, sigest)
        end
        (isfinite(sig_t) && sig_t > 0) || throw(
            ArgumentError(
                "the noise scale estimate is $sig_t; supply sigest as a positive number"
            )
        )
        sig_orig = sig_t * y_range
        lambda = calibrate_lambda(sig_t, nu_v, q)
        sigma2_0 = initial_sigma2 === nothing ? sig_t^2 : Float64(initial_sigma2)
        kind = :gaussian
    else
        throw(
            ArgumentError(
                "outcome must be GaussianOutcome() or ProbitOutcome(), got " *
                    "$(repr(outcome))"
            )
        )
    end
    samplers = [
        _mia_sampler(
            X, ytil, labels, offset; ntrees = m, tau2 = tau^2, alpha = a,
            beta = b, nu = nu_v, lambda = lambda, sigma2 = sigma2_0, sample_sigma2 = sample_sigma2,
            moves = moves, weights = weights, rng = _chain_rng(seed, c),
            constraint = constraint
        ) for c in 1:chains
    ]
    forests = [
        (
            var = Int32[], cut = Float64[], missleft = Bool[], left = Int32[],
            right = Int32[], value = Float64[], start = zeros(Int, m, draws),
        ) for _ in 1:chains
    ]
    sigmas = fill(NaN, draws, chains)
    run_chain = function (c)
        s = samplers[c]
        f = forests[c]
        for _ in 1:warmup
            _mia_sweep!(s)
        end
        for d in 1:draws
            for _ in 1:step
                _mia_sweep!(s)
            end
            for t in 1:m
                f.start[t, d] = length(f.var) + 1
                _mia_emit!(f, s.trees[t], 1, length(f.var) + 1)
            end
            kind === :gaussian && (sigmas[d, c] = sqrt(s.sigma2) * y_range)
        end
        return nothing
    end
    if chains > 1 && Threads.nthreads() > 1
        tasks = [Threads.@spawn run_chain(c) for c in 1:chains]
        for task in tasks
            try
                fetch(task)
            catch err
                err isa TaskFailedException ? throw(err.task.exception) : rethrow()
            end
        end
    else
        foreach(run_chain, 1:chains)
    end
    all_forests = _mia_concat(forests, m, draws)
    proposed = reduce(hcat, [s.proposed for s in samplers])
    accepted = reduce(hcat, [s.accepted for s in samplers])
    return MIAFit(
        design, kind, labels, kind === :gaussian ? Float64.(y) : Float64.(labels),
        all_forests, sigmas, m, warmup, draws, chains, seed, a, b, kk, nu_v, q, lambda,
        sig_orig, tau, offset, y_min, y_range, moves, proposed, accepted, groups
    )
end

function _mia_concat(forests, m::Int, draws::Int)
    start = zeros(Int, m, draws, length(forests))
    shift = 0
    for (c, f) in enumerate(forests)
        start[:, :, c] .= f.start .+ shift
        shift += length(f.var)
    end
    joined(field) = reduce(vcat, [getfield(f, field) for f in forests])
    return _MIAForests(
        joined(:var), joined(:cut), joined(:missleft), joined(:left), joined(:right),
        joined(:value), start
    )
end

# The sum of trees of every draw at every row of the model matrix `X`, on the
# transformed (or latent) scale: nrows × nsave × nchains.
function _mia_forest_values(fit::MIAFit, X::Matrix{Float64})
    f = fit.forests
    nrows = size(X, 1)
    out = zeros(nrows, fit.nsave, fit.nchains)
    @inbounds for c in 1:fit.nchains, d in 1:fit.nsave, t in 1:fit.ntrees
        k = f.start[t, d, c]
        for i in 1:nrows
            out[i, d, c] += f.value[_mia_route(f, X, i, k)]
        end
    end
    return out
end

function _mia_original(fit::MIAFit, values::Array{Float64, 3})
    fit.outcome === :probit && return _normal_cdf.(fit.offset .+ values)
    return (values .+ 0.5) .* fit.y_range .+ fit.y_min
end

function _mia_output(fit::MIAFit, values::Array{Float64, 3}, draws::Bool)
    original = _mia_original(fit, values)
    draws && return permutedims(original, (2, 3, 1))
    return vec(sum(original; dims = (2, 3))) ./ (fit.nsave * fit.nchains)
end

"""
    predict(fit::MIAFit, Xnew; draws = false, device = nothing, float_type = Float64,
            rng = nothing)

The regression function of an MIA fit at the rows of `Xnew`, in the units of
the response (Gaussian) or as `P(y = 1)` (probit): the posterior mean, or
with `draws = true` the draws, an array of size `(nsave, nchains, nrows)`.
`Xnew` has the fit's predictors; `missing` values are routed by the rules'
directions in every draw, also in a predictor that had no missing training
value, and the missingness indicators of the fit are computed from `Xnew`.
A mean-imputed fit fills missing values with the training means; a fit with
forest-imputed copies completes the copies of missing values by the chained
forest imputer on `Xnew` stacked on the training rows, drawing from `rng`
(default: a generator seeded from the fit, so repeated calls agree).

With `device` set to a KernelAbstractions backend (package extension) the
sums over trees run as a kernel on that device. Each rule is compared as an
integer rank computed on the host, so every row takes the same path in every
tree on every device; each draw is the sum over trees in tree order in
`float_type`. With `float_type = Float64` the draws on a device equal the
host's bit for bit. `float_type = Float32` (required on Apple Metal, which
has no Float64) rounds the leaf values and sums them in Float32, on the host
or on a device alike, bit for bit; such a draw differs from the Float64 draw
on the forest's scale by at most `(γ₃₂(m) + γ₆₄(m))` times the sum of the
absolute leaf values on the row's paths, `γ(m) = m u / (1 - m u)` with `u`
the unit roundoff of each type and `m` the number of trees. The result is
returned in Float64 in either case.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = [0.0 1.0; 1.0 missing; 2.0 3.0; 3.0 2.0; 4.0 missing; 5.0 0.0];

julia> fit = bart_mia(X, [1.0, 2.0, 2.5, 4.0, 5.0, 6.5]; ntrees = 5, nburn = 10,
                      nsave = 20, seed = 1);

julia> size(predict(fit, [2.5 missing]; draws = true))
(20, 1, 1)
```
"""
function predict(
        fit::MIAFit, Xnew; draws::Bool = false, device = nothing,
        float_type::Type = Float64, rng = nothing
    )
    X = _mia_new_rows(fit.design, Xnew; rng = rng)
    return _mia_output(fit, _mia_values(fit, X, device, float_type), draws)
end

"""
    fitted(fit::MIAFit; device = nothing, float_type = Float64) -> Vector{Float64}

The posterior mean of the regression function at the training rows, in the
units of the response (Gaussian) or as `P(y = 1)` (probit). `device` and
`float_type` are those of [`predict`](@ref predict(::MIAFit, ::Any)).

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.0:5.0), :, 1);

julia> fit = bart_mia(X, [1.0, 2.0, 2.5, 4.0, 5.0, 6.5]; ntrees = 5, nburn = 10,
                      nsave = 20, seed = 1);

julia> length(fitted(fit))
6
```
"""
fitted(fit::MIAFit; device = nothing, float_type::Type = Float64) =
    _mia_output(fit, _mia_values(fit, fit.design.X, device, float_type), false)

"""
    sigma(fit::MIAFit) -> Matrix{Float64}

The retained draws of the noise standard deviation of a Gaussian MIA fit, in
the units of the response, `nsave × nchains`. A probit fit has no noise
scale, and asking for one is an error.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.0:5.0), :, 1);

julia> fit = bart_mia(X, [1.0, 2.0, 2.5, 4.0, 5.0, 6.5]; ntrees = 5, nburn = 10,
                      nsave = 20, seed = 1);

julia> size(sigma(fit))
(20, 1)
```
"""
function sigma(fit::MIAFit)
    fit.outcome === :gaussian || throw(
        ArgumentError(
            "a probit MIA fit has no noise scale (its latent variance is one)"
        )
    )
    return copy(fit.sigmas)
end

"""
    acceptance_rates(fit::MIAFit) -> NamedTuple

The fraction of accepted grow, prune and change proposals over all sweeps
(burn-in included) and chains. A grow proposed at a tree without a growable
leaf counts as proposed and rejected.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.0:5.0), :, 1);

julia> fit = bart_mia(X, [1.0, 2.0, 2.5, 4.0, 5.0, 6.5]; ntrees = 5, nburn = 10,
                      nsave = 20, seed = 1);

julia> keys(acceptance_rates(fit))
(:grow, :prune, :change)
```
"""
function acceptance_rates(fit::MIAFit)
    rate(k) = sum(fit.accepted[k, :]) / sum(fit.proposed[k, :])
    return (grow = rate(1), prune = rate(2), change = rate(3))
end

# ─── Inclusion and interaction counts ───────────────────────────────────────

"""
    variable_inclusion(fit::MIAFit; unit = :splits)
        -> (; names, counts, pooled_proportion)

The variable inclusion proportions of bartMachine (Kapelner and Bleich 2016,
section 4.10). With `unit = :splits` the count of a model-matrix column at a
draw is the number of rules, over all trees, that split on it; with
`unit = :trees` the number of trees with at least one such rule. `counts` is
`nsave × nchains × p`; `pooled_proportion[j]` is the count of column `j`
summed over all retained draws and chains divided by the sum over all
columns, so the proportions sum to one (`NaN` when no draw has a rule). This
is a ratio of sums, not the mean over draws of the per-draw proportions that
the method for a [`BARTFit`](@ref) reports as `mean_proportion`. Every
model-matrix column, missingness indicators included, is a separate column.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = [collect(0.0:0.1:3.0) ones(31)];

julia> fit = bart_mia(X, sin.(X[:, 1]); ntrees = 5, nburn = 20, nsave = 20, seed = 2);

julia> props = variable_inclusion(fit);

julia> props.pooled_proportion
2-element Vector{Float64}:
 1.0
 0.0
```
"""
function variable_inclusion(fit::MIAFit; unit::Symbol = :splits)
    _check_option("unit", unit, (:splits, :trees))
    f = fit.forests
    p = length(fit.names)
    counts = zeros(Int, fit.nsave, fit.nchains, p)
    used = falses(p)
    for c in 1:fit.nchains, d in 1:fit.nsave, t in 1:fit.ntrees
        k = f.start[t, d, c]
        fill!(used, false)
        stack = [k]
        while !isempty(stack)
            node = pop!(stack)
            f.left[node] == 0 && continue
            j = f.var[node]
            if unit === :splits
                counts[d, c, j] += 1
            else
                used[j] = true
            end
            push!(stack, k + f.left[node], k + f.right[node])
        end
        if unit === :trees
            for j in 1:p
                used[j] && (counts[d, c, j] += 1)
            end
        end
    end
    totals = vec(sum(counts; dims = (1, 2)))
    return (names = copy(fit.names), counts = counts, pooled_proportion = totals ./ sum(totals))
end

"""
    interaction_counts(fit::MIAFit) -> (; names, counts)

Pairwise interaction counts of bartMachine's interaction detection (Kapelner
and Bleich 2016, section 4.11). In one tree, the unordered pair `{a, b}` of
model-matrix columns (`a = b` allowed) is present when a rule on `a` has a
rule on `b` at an internal node below it, at any depth; a present pair counts
once per tree. `counts[a, b]` (for `a <= b`, the upper triangle; the lower
triangle is zero) is the number of (retained draw, tree) pairs in which
`{a, b}` is present, over all chains.

bartMachine's `interaction_investigator` reports, for `a != b`, half of the
mean of these counts over its refits; [`interaction_detection`](@ref)
reports the mean itself.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.0:0.1:3.0), :, 1);

julia> fit = bart_mia(X, sin.(X[:, 1]); ntrees = 5, nburn = 20, nsave = 20, seed = 2);

julia> size(interaction_counts(fit).counts)
(1, 1)
```
"""
function interaction_counts(fit::MIAFit)
    f = fit.forests
    p = length(fit.names)
    counts = zeros(Int, p, p)
    present = falses(p, p)
    ancestors = Int32[]
    for c in 1:fit.nchains, d in 1:fit.nsave, t in 1:fit.ntrees
        k = f.start[t, d, c]
        fill!(present, false)
        empty!(ancestors)
        _mia_pairs!(present, ancestors, f, k, k)
        for b in 1:p, a in 1:b
            present[a, b] && (counts[a, b] += 1)
        end
    end
    return (names = copy(fit.names), counts = counts)
end

function _mia_pairs!(present::BitMatrix, ancestors::Vector{Int32}, f, k::Int, node::Int)
    f.left[node] == 0 && return nothing
    j = f.var[node]
    for a in ancestors
        present[min(a, j), max(a, j)] = true
    end
    push!(ancestors, j)
    _mia_pairs!(present, ancestors, f, k, k + f.left[node])
    _mia_pairs!(present, ancestors, f, k, k + f.right[node])
    pop!(ancestors)
    return nothing
end
