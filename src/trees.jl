# Binary trees as node pools.
#
# Written from the review's AGENTS.md, section "Architecture"
# ("typed node pools/struct-of-arrays, integer node IDs, parent/child links,
# free list, leaf means and depth; root is always valid"). A tree is a set of
# parallel arrays indexed by an `Int32` node id. Growing a leaf takes two ids
# from a free list and pruning returns them, so once the arrays have been
# sized neither operation allocates (design note plan/performance).
#
# A rule is stored as a predictor index and a one-based cutpoint *index* into
# that predictor's frozen grid, never as a floating-point threshold, so that
# routing is the integer comparison of `data.jl`.

# The root always has id 1. Id 0 means "no node": the parent of the root and
# the children of a leaf.
const ROOT_NODE = Int32(1)
const NO_NODE = Int32(0)

"""
    Tree{T}(; capacity = 15)
    Tree(; capacity = 15)

A binary tree with hard split rules, stored as a pool of nodes in parallel
arrays indexed by an `Int32` node id. The new tree is a single leaf, the
root, which always has id 1 and depth 0. `T` is the type of the leaf values
and defaults to `Float64`. `capacity` is the number of nodes the arrays hold
before they must be enlarged.

An internal node carries a rule `(variable, cutpoint)`: a predictor index and
the one-based index of a cutpoint in that predictor's grid. An observation
whose bin for that predictor is below `cutpoint`, which is exactly
`x[variable] <= c[cutpoint]`, goes to the left child (see
[`BARTData`](@ref)). A tree holds no data and does not know the grids; a
[`TreeState`](@ref) ties it to training data.

# Fields

Per-node arrays, valid for a node in use: `parent`, `left`, `right` (0 for
"none"), `variable` and `cutpoint` (0 for a leaf), `depth`, `value` (the leaf
value; zero for an internal node) and `used`. Counters: `nleaves` and
`ncherries`, the number of internal nodes whose two children are leaves.
`free` and `nfree` are the free list. Read the fields; change a tree only
through [`grow!`](@ref) and [`prune!`](@ref), or by assigning `value` of a
leaf.

`copy(tree)` returns an independent tree. `==` compares shape, rules and leaf
values and ignores node ids and capacity; [`tree_key`](@ref) gives the shape
and rules as a string. `sizehint!(tree, capacity)` enlarges the arrays so
that later growth up to `capacity` nodes does not allocate.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> tree = Tree();

julia> tree.nleaves, tree.ncherries, tree.depth[1]
(1, 0, 0)

julia> grow!(tree, 1, 2, 3)
(2, 3)

julia> tree_key(tree)
"(2:3 . .)"

julia> tree == copy(tree)
true
```
"""
mutable struct Tree{T <: AbstractFloat}
    parent::Vector{Int32}
    left::Vector{Int32}
    right::Vector{Int32}
    variable::Vector{Int32}
    cutpoint::Vector{Int32}
    depth::Vector{Int32}
    value::Vector{T}
    used::Vector{Bool}
    # `free[1:nfree]` is a stack of unused ids; the top is `free[nfree]`.
    free::Vector{Int32}
    nfree::Int
    nleaves::Int
    ncherries::Int

    function Tree{T}(; capacity = 15) where {T <: AbstractFloat}
        cap = _check_integer("capacity", capacity; min = 1)
        cap <= typemax(Int32) || throw(
            ArgumentError(
                "capacity must be at most $(typemax(Int32)), got $(repr(capacity))"
            )
        )
        tree = new{T}(
            zeros(Int32, cap), zeros(Int32, cap), zeros(Int32, cap),
            zeros(Int32, cap), zeros(Int32, cap), zeros(Int32, cap), zeros(T, cap),
            fill(false, cap), zeros(Int32, cap), 0, 1, 0
        )
        tree.used[ROOT_NODE] = true
        # Pushed in decreasing order, so the smallest id is taken first.
        for id in cap:-1:2
            tree.nfree += 1
            tree.free[tree.nfree] = id
        end
        return tree
    end

    # For `copy`.
    global function _tree_unchecked(
            parent, left, right, variable, cutpoint, depth,
            value::Vector{T}, used, free, nfree, nleaves, ncherries
        ) where {T <: AbstractFloat}
        return new{T}(
            parent, left, right, variable, cutpoint, depth, value, used, free,
            nfree, nleaves, ncherries
        )
    end
end

Tree(; kwargs...) = Tree{Float64}(; kwargs...)

@inline _capacity(tree::Tree) = length(tree.parent)
@inline _nnodes(tree::Tree) = _capacity(tree) - tree.nfree
@inline _in_use(tree::Tree, node::Integer) = (1 <= node <= _capacity(tree)) && tree.used[node]
# The three predicates below assume a node in use.
@inline _is_leaf(tree::Tree, node::Integer) = tree.left[node] == NO_NODE
@inline function _is_cherry(tree::Tree, node::Integer)
    l = tree.left[node]
    return l != NO_NODE && tree.left[l] == NO_NODE && tree.left[tree.right[node]] == NO_NODE
end
@inline function _sibling(tree::Tree, node::Integer)
    parent = tree.parent[node]
    return tree.left[parent] == node ? tree.right[parent] : tree.left[parent]
end

@noinline _throw_not_in_use(node) = throw(
    ArgumentError(
        "node must be the id of a node in use, got $(repr(node))"
    )
)
@noinline _throw_not_leaf(node) = throw(
    ArgumentError(
        "node must be a leaf, got the internal node $(repr(node))"
    )
)
@noinline _throw_not_cherry(node) = throw(
    ArgumentError(
        "node must be an internal node whose two children are leaves, got $(repr(node))"
    )
)
@noinline _throw_bad_rule(variable, cutpoint) = throw(
    ArgumentError(
        "variable and cutpoint must be integers in 1:$(typemax(Int32)), got " *
            "variable = $(repr(variable)) and cutpoint = $(repr(cutpoint))"
    )
)

function Base.sizehint!(tree::Tree{T}, capacity::Integer) where {T}
    cap = _check_integer("capacity", capacity; min = 1)
    cap <= typemax(Int32) || throw(
        ArgumentError(
            "capacity must be at most $(typemax(Int32)), got $(repr(capacity))"
        )
    )
    old = _capacity(tree)
    cap > old || return tree
    for array in (
            tree.parent, tree.left, tree.right, tree.variable, tree.cutpoint,
            tree.depth, tree.free,
        )
        resize!(array, cap)
        array[(old + 1):cap] .= NO_NODE
    end
    resize!(tree.value, cap)
    tree.value[(old + 1):cap] .= zero(T)
    resize!(tree.used, cap)
    tree.used[(old + 1):cap] .= false
    for id in cap:-1:(old + 1)
        tree.nfree += 1
        tree.free[tree.nfree] = id
    end
    return tree
end

function Base.copy(tree::Tree)
    return _tree_unchecked(
        copy(tree.parent), copy(tree.left), copy(tree.right),
        copy(tree.variable), copy(tree.cutpoint), copy(tree.depth), copy(tree.value),
        copy(tree.used), copy(tree.free), tree.nfree, tree.nleaves, tree.ncherries
    )
end

"""
    grow!(tree::Tree, node, variable, cutpoint) -> (left, right)

Turn the leaf `node` into an internal node with the rule
`(variable, cutpoint)` and two new leaves, and return their ids. The children
have depth one more than `node` and leaf value zero; the value of `node` is
set to zero. `node` must be a leaf in use, and `variable` and `cutpoint`
positive: a tree does not know the data, so whether the rule exists in a
cutpoint grid is checked where a tree meets data ([`TreeState`](@ref)).

No memory is allocated while the tree has two unused nodes. When it has not,
the arrays are enlarged first (see `sizehint!` in [`Tree`](@ref)).

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> tree = Tree();

julia> left, right = grow!(tree, 1, 1, 2)
(2, 3)

julia> tree.variable[1], tree.cutpoint[1], tree.depth[left]
(1, 2, 1)

julia> grow!(tree, 1, 1, 1)
ERROR: ArgumentError: node must be a leaf, got the internal node 1
[...]
```
"""
function grow!(tree::Tree{T}, node::Integer, variable::Integer, cutpoint::Integer) where {T}
    _in_use(tree, node) || _throw_not_in_use(node)
    u = Int32(node)
    _is_leaf(tree, u) || _throw_not_leaf(node)
    ((1 <= variable <= typemax(Int32)) & (1 <= cutpoint <= typemax(Int32))) ||
        _throw_bad_rule(variable, cutpoint)
    # 2c + 1 keeps the capacity at the size of a complete binary tree.
    tree.nfree >= 2 || sizehint!(tree, 2 * _capacity(tree) + 1)
    l = tree.free[tree.nfree]
    r = tree.free[tree.nfree - 1]
    tree.nfree -= 2
    # The parent stops being a cherry when one of its two leaves is grown.
    if tree.parent[u] != NO_NODE && _is_leaf(tree, _sibling(tree, u))
        tree.ncherries -= 1
    end
    child_depth = tree.depth[u] + Int32(1)
    for child in (l, r)
        tree.used[child] = true
        tree.parent[child] = u
        tree.left[child] = NO_NODE
        tree.right[child] = NO_NODE
        tree.variable[child] = 0
        tree.cutpoint[child] = 0
        tree.depth[child] = child_depth
        tree.value[child] = zero(T)
    end
    tree.left[u] = l
    tree.right[u] = r
    tree.variable[u] = variable
    tree.cutpoint[u] = cutpoint
    tree.value[u] = zero(T)
    tree.nleaves += 1
    tree.ncherries += 1
    return (l, r)
end

"""
    prune!(tree::Tree, node) -> tree

Remove the two leaf children of `node` and make `node` a leaf with value
zero. `node` must be a cherry: an internal node whose two children are both
leaves. The ids of the children return to the free list, the left one on top,
so a [`grow!`](@ref) of the same node straight afterwards gives the same ids.
Nothing is allocated.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> tree = Tree();

julia> grow!(tree, 1, 1, 2);

julia> prune!(tree, 1);

julia> tree_key(tree), tree.nleaves
(".", 1)

julia> prune!(tree, 1)
ERROR: ArgumentError: node must be an internal node whose two children are leaves, got 1
[...]
```
"""
function prune!(tree::Tree{T}, node::Integer) where {T}
    _in_use(tree, node) || _throw_not_in_use(node)
    u = Int32(node)
    _is_cherry(tree, u) || _throw_not_cherry(node)
    l = tree.left[u]
    r = tree.right[u]
    for child in (r, l)
        tree.used[child] = false
        tree.parent[child] = NO_NODE
        tree.depth[child] = 0
        tree.value[child] = zero(T)
        tree.nfree += 1
        tree.free[tree.nfree] = child
    end
    tree.left[u] = NO_NODE
    tree.right[u] = NO_NODE
    tree.variable[u] = 0
    tree.cutpoint[u] = 0
    tree.value[u] = zero(T)
    tree.nleaves -= 1
    tree.ncherries -= 1
    # The parent becomes a cherry when its other child is a leaf too.
    if tree.parent[u] != NO_NODE && _is_leaf(tree, _sibling(tree, u))
        tree.ncherries += 1
    end
    return tree
end

_node_ids(tree::Tree) = Int32(1):Int32(_capacity(tree))

"""
    leaves(tree::Tree)

Return an iterator over the ids of the leaves of `tree`, in increasing id
order. Ids are `Int32`. The iterator reads the tree lazily and must not be
used across a [`grow!`](@ref) or [`prune!`](@ref).

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> tree = Tree();

julia> grow!(tree, 1, 1, 2);

julia> print(collect(leaves(tree)))
Int32[2, 3]
```
"""
leaves(tree::Tree) =
    Iterators.filter(id -> tree.used[id] && _is_leaf(tree, id), _node_ids(tree))

"""
    internal_nodes(tree::Tree)

Return an iterator over the ids of the internal nodes of `tree` (the nodes
that carry a rule), in increasing id order.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> tree = Tree();

julia> left, right = grow!(tree, 1, 1, 2);

julia> grow!(tree, left, 2, 1);

julia> print(collect(internal_nodes(tree)))
Int32[1, 2]
```
"""
internal_nodes(tree::Tree) =
    Iterators.filter(id -> tree.used[id] && !_is_leaf(tree, id), _node_ids(tree))

"""
    cherries(tree::Tree)

Return an iterator over the ids of the cherries of `tree`, in increasing id
order. A cherry is an internal node whose two children are both leaves; these
are the nodes a prune move can remove, and there are `tree.ncherries` of
them.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> tree = Tree();

julia> left, right = grow!(tree, 1, 1, 2);

julia> grow!(tree, left, 2, 1);

julia> print(collect(cherries(tree)))
Int32[2]
```
"""
cherries(tree::Tree) =
    Iterators.filter(id -> tree.used[id] && _is_cherry(tree, id), _node_ids(tree))

# ─── Structural comparison ──────────────────────────────────────────────────

function _write_key(io::IO, tree::Tree, node::Int32)
    if _is_leaf(tree, node)
        print(io, '.')
    else
        print(io, '(', tree.variable[node], ':', tree.cutpoint[node], ' ')
        _write_key(io, tree, tree.left[node])
        print(io, ' ')
        _write_key(io, tree, tree.right[node])
        print(io, ')')
    end
    return nothing
end

"""
    tree_key(tree::Tree) -> String

Return a canonical description of the shape and rules of `tree`: `"."` for a
leaf and `"(variable:cutpoint left right)"` for an internal node, written
depth first with the left child first. Two trees have the same key exactly
when they have the same shape and the same labelled rule at every internal
node; node ids, capacity and leaf values do not enter. The cutpoint is the
index into the grid, so two rules that happen to partition the training rows
identically still have different keys.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> tree = Tree();

julia> left, right = grow!(tree, 1, 1, 2);

julia> grow!(tree, right, 2, 1);

julia> tree_key(tree)
"(1:2 . (2:1 . .))"
```
"""
function tree_key(tree::Tree)
    io = IOBuffer()
    _write_key(io, tree, ROOT_NODE)
    return String(take!(io))
end

function _same_subtree(a::Tree, na::Int32, b::Tree, nb::Int32)
    leaf = _is_leaf(a, na)
    leaf == _is_leaf(b, nb) || return false
    leaf && return isequal(a.value[na], b.value[nb])
    (a.variable[na] == b.variable[nb] && a.cutpoint[na] == b.cutpoint[nb]) || return false
    return _same_subtree(a, a.left[na], b, b.left[nb]) &&
        _same_subtree(a, a.right[na], b, b.right[nb])
end

Base.:(==)(a::Tree, b::Tree) = _same_subtree(a, ROOT_NODE, b, ROOT_NODE)

function _hash_subtree(tree::Tree, node::Int32, h::UInt)
    _is_leaf(tree, node) && return hash(tree.value[node], h)
    h = hash((tree.variable[node], tree.cutpoint[node]), h)
    h = _hash_subtree(tree, tree.left[node], h)
    return _hash_subtree(tree, tree.right[node], h)
end

Base.hash(tree::Tree, h::UInt) = _hash_subtree(tree, ROOT_NODE, hash(:Tree, h))

function Base.show(io::IO, tree::Tree{T}) where {T}
    print(
        io, "Tree{", T, "}(", _nnodes(tree), " nodes, ", tree.nleaves, " leaves, ",
        tree_key(tree), ")"
    )
    return nothing
end

# ─── Invariants ─────────────────────────────────────────────────────────────

"""
    validate_tree(tree::Tree) -> true

Check every structural invariant of the node pool and return `true`, or raise
an error that names the first violation. The checks are: the root is in use,
has no parent and has depth 0; every node in use is either a leaf with no
rule or an internal node with a rule and two distinct children in use whose
parent is that node and whose depth is one more; every node in use is
reachable from the root; the counters `nleaves` and `ncherries` match a
recount; internal nodes have value zero; and the free list holds exactly the
unused ids, each once.

This is a slow check for tests and debugging. [`grow!`](@ref) and
[`prune!`](@ref) preserve the invariants.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> tree = Tree();

julia> grow!(tree, 1, 1, 2);

julia> validate_tree(tree)
true

julia> tree.depth[2] = 5;

julia> validate_tree(tree)
ERROR: node 2 has depth 5, expected 1
[...]
```
"""
function validate_tree(tree::Tree)
    cap = _capacity(tree)
    for array in (
            tree.left, tree.right, tree.variable, tree.cutpoint, tree.depth,
            tree.value, tree.used, tree.free,
        )
        length(array) == cap || error("the node arrays have different lengths")
    end
    tree.used[ROOT_NODE] || error("the root is not in use")
    tree.parent[ROOT_NODE] == NO_NODE || error("the root has a parent")
    tree.depth[ROOT_NODE] == 0 || error("the root has depth $(tree.depth[ROOT_NODE])")
    reached = 0
    nleaves = 0
    ncherries = 0
    stack = Int32[ROOT_NODE]
    while !isempty(stack)
        node = pop!(stack)
        reached += 1
        reached <= cap || error("the links from the root contain a cycle")
        l, r = tree.left[node], tree.right[node]
        if l == NO_NODE || r == NO_NODE
            (l == NO_NODE && r == NO_NODE) || error("node $node has exactly one child")
            (tree.variable[node] == 0 && tree.cutpoint[node] == 0) ||
                error("leaf $node carries a rule")
            nleaves += 1
            continue
        end
        (tree.variable[node] >= 1 && tree.cutpoint[node] >= 1) ||
            error("internal node $node has no rule")
        l != r || error("node $node has the same node as both children")
        tree.value[node] == 0 || error("internal node $node has a nonzero value")
        for child in (l, r)
            _in_use(tree, child) || error("node $node has the unused child $child")
            tree.parent[child] == node ||
                error("node $child has parent $(tree.parent[child]), expected $node")
            tree.depth[child] == tree.depth[node] + 1 || error(
                "node $child has depth $(tree.depth[child]), expected $(tree.depth[node] + 1)"
            )
            push!(stack, child)
        end
        _is_cherry(tree, node) && (ncherries += 1)
    end
    reached == count(tree.used) ||
        error("$(count(tree.used)) nodes are in use but $reached are reachable from the root")
    nleaves == tree.nleaves ||
        error("nleaves is $(tree.nleaves) but the tree has $nleaves leaves")
    ncherries == tree.ncherries ||
        error("ncherries is $(tree.ncherries) but the tree has $ncherries cherries")
    (0 <= tree.nfree <= cap && tree.nfree + reached == cap) ||
        error("the free list has $(tree.nfree) entries for $(cap - reached) unused nodes")
    seen = falses(cap)
    for position in 1:tree.nfree
        id = tree.free[position]
        (1 <= id <= cap && !tree.used[id]) || error("the free list holds the id $id")
        seen[id] && error("the free list holds the id $id twice")
        seen[id] = true
    end
    return true
end
