# Tree and partition state for the StochTree profile.
#
# WRITTEN INDEPENDENTLY. This is not a translation of StochTree's tree,
# ensemble or partition code (include/stochtree/tree.h, ensemble.h and
# partition_tracker.h are among the eight headers StochTree's notice names as
# derived from Apache-2.0 projects, and none of their code is used; open
# decision D14 in design note plan/open-decisions). The structure below is
# this package's node pool, `Tree`, with four things added that the profile
# must reproduce because they decide the order in which the engine consumes
# random variates and adds floating-point numbers:
#
# - a real-valued threshold per split (the engine has no cutpoint grid on its
#   MCMC path);
# - the order of the engine's leaf list and of its list of leaf parents, from
#   which it picks the node of a move;
# - the engine's node numbering, kept as a label per node so that states can
#   be exchanged with the engine;
# - the order of the observations inside each node, which a grow partitions
#   stably and a prune leaves alone.
#
# Those four behaviours were established by reading the headers for their
# semantics and by comparing with states the instrumented engine wrote; they
# are facts about the engine, expressed here over the package's own types.

"""
    StochTreeTree

One tree of the StochTree profile, with the bookkeeping the engine's
behaviour depends on.

- `tree`: the package's [`Tree`](@ref BayesianAdditiveRegressionTrees.Tree),
  which holds the shape, the split variables, the depths and the leaf values.
  The `cutpoint` of an internal node is that node's own id and indexes
  `threshold`: the engine's rule is `x[variable] <= threshold`, with a real
  threshold and no grid.
- `threshold`: the split threshold, by node id.
- `leaves`, `leaf_parents`: node ids in the order of the engine's two lists.
- `engine_id`, `node_of`, `deleted`: the engine's zero-based node number of
  each node, its inverse (0 where the engine's slot is free), and the
  engine's stack of free slots.
- `indices`, `first`, `count`: the observations (one-based) of every node as
  a contiguous range of `indices`; a child's range is part of its parent's.
- `vectors`: the leaf vectors of a multivariate leaf regression (milestone
  M7), one column per node id; empty (no rows) for a scalar leaf, whose value
  is in `tree.value`.
"""
mutable struct StochTreeTree
    const tree::Tree{Float64}
    const threshold::Vector{Float64}
    const engine_id::Vector{Int32}
    const node_of::Vector{Int32}
    const deleted::Vector{Int32}
    const leaves::Vector{Int32}
    const leaf_parents::Vector{Int32}
    const indices::Vector{Int32}
    const first::Vector{Int32}
    const count::Vector{Int32}
    const scratch::Vector{Int32}
    vectors::Matrix{Float64}
end

function _sync_capacity!(t::StochTreeTree)
    capacity = length(t.tree.parent)
    old = length(t.threshold)
    if capacity > old
        resize!(t.threshold, capacity)
        resize!(t.engine_id, capacity)
        resize!(t.first, capacity)
        resize!(t.count, capacity)
        if size(t.vectors, 2) < capacity
            grown = zeros(size(t.vectors, 1), capacity)
            copyto!(view(grown, :, 1:size(t.vectors, 2)), t.vectors)
            t.vectors = grown
        end
        for node in (old + 1):capacity
            t.threshold[node] = 0.0
            t.engine_id[node] = -1
            t.first[node] = 0
            t.count[node] = 0
        end
    end
    return t
end

"""
    StochTreeTree(n; leaf_dimension = 1)

A root-only tree over `n` observations in their natural order, which is the
engine's starting state. With `leaf_dimension` above 1 the leaves hold
vectors of that length (multivariate leaf regression), all zero.
"""
function StochTreeTree(n::Integer; leaf_dimension::Integer = 1)
    n >= 1 || throw(ArgumentError("n must be at least 1, got $n"))
    leaf_dimension >= 1 ||
        throw(ArgumentError("leaf_dimension must be at least 1, got $leaf_dimension"))
    rows = leaf_dimension == 1 ? 0 : Int(leaf_dimension)
    t = StochTreeTree(
        Tree{Float64}(), Float64[], Int32[], Int32[ROOT_NODE], Int32[],
        Int32[ROOT_NODE], Int32[], collect(Int32(1):Int32(n)), Int32[], Int32[],
        Vector{Int32}(undef, n), zeros(rows, 0)
    )
    _sync_capacity!(t)
    t.engine_id[ROOT_NODE] = 0
    t.first[ROOT_NODE] = 1
    t.count[ROOT_NODE] = n
    return t
end

@inline _node_range(t::StochTreeTree, node::Integer) =
    Int(t.first[node]):Int(t.first[node] + t.count[node] - 1)

# The number of node slots the engine has allocated, free ones included.
@inline _engine_slots(t::StochTreeTree) = length(t.node_of)

function _remove!(list::Vector{Int32}, node::Int32)
    position = findfirst(==(node), list)
    position === nothing || deleteat!(list, position)
    return list
end

# The engine reuses the slot it freed last and otherwise takes a new one.
function _allocate_engine_slot!(t::StochTreeTree)
    isempty(t.deleted) || return pop!(t.deleted)
    push!(t.node_of, 0)
    return Int32(length(t.node_of) - 1)
end

"""
    stochtree_expand!(t::StochTreeTree, node, variable, threshold, X)

Make the leaf `node` internal with the rule `X[i, variable] <= threshold`,
and return its two children. The observations of the node are partitioned
stably: those that go left, in their existing order, then the others. The
leaf list loses `node` and gains the two children at its end; the list of
leaf parents gains `node` at its end and loses the parent of `node`.
"""
function stochtree_expand!(
        t::StochTreeTree, node::Integer, variable::Integer,
        threshold::Float64, X::AbstractMatrix{Float64}
    )
    u = Int32(node)
    left_slot = _allocate_engine_slot!(t)
    right_slot = _allocate_engine_slot!(t)
    left, right = grow!(t.tree, u, variable, u)
    _sync_capacity!(t)
    t.threshold[u] = threshold
    t.engine_id[left] = left_slot
    t.engine_id[right] = right_slot
    t.node_of[left_slot + 1] = left
    t.node_of[right_slot + 1] = right

    _remove!(t.leaves, u)
    push!(t.leaf_parents, u)
    parent = t.tree.parent[u]
    parent == NO_NODE || _remove!(t.leaf_parents, parent)
    push!(t.leaves, left, right)

    range = _node_range(t, u)
    nleft = 0
    for position in range
        i = t.indices[position]
        if X[i, variable] <= threshold
            nleft += 1
            t.scratch[nleft] = i
        end
    end
    filled = nleft
    for position in range
        i = t.indices[position]
        if !(X[i, variable] <= threshold)
            filled += 1
            t.scratch[filled] = i
        end
    end
    copyto!(t.indices, first(range), t.scratch, 1, length(range))
    t.first[left] = t.first[u]
    t.count[left] = nleft
    t.first[right] = t.first[u] + nleft
    t.count[right] = t.count[u] - nleft
    return (left, right)
end

"""
    stochtree_collapse!(t::StochTreeTree, node)

Make `node`, whose two children are leaves, a leaf with value zero. The
order of its observations is left as the split made it. The engine frees the
left child's slot and then the right child's, so the right child's is reused
first; the leaf list loses the children and gains `node` at its end; the
list of leaf parents loses `node` and gains its parent at the end if the
parent's two children are now leaves.
"""
function stochtree_collapse!(t::StochTreeTree, node::Integer)
    u = Int32(node)
    left, right = t.tree.left[u], t.tree.right[u]
    for child in (left, right)
        slot = t.engine_id[child]
        push!(t.deleted, slot)
        t.node_of[slot + 1] = 0
        t.engine_id[child] = -1
        t.first[child] = 0
        t.count[child] = 0
        _remove!(t.leaves, child)
    end
    prune!(t.tree, u)
    t.threshold[u] = 0.0
    push!(t.leaves, u)
    _remove!(t.leaf_parents, u)
    parent = t.tree.parent[u]
    if parent != NO_NODE && _is_cherry(t.tree, parent)
        push!(t.leaf_parents, parent)
    end
    return t
end

"""
    StochTreeTreeArrays

A tree in the engine's own numbering, as plain arrays: what the instrumented
engine writes and what [`stochtree_import_tree`](@ref) reads. Slot `k`
(zero-based) of the per-slot arrays describes the engine's node `k`.

- `deleted`: whether the slot is free.
- `parent`, `left`, `right`: engine node numbers, `-1` for none.
- `split_feature`: zero-based, `-1` for a leaf. `threshold`, `leaf_value`.
- `node_begin`, `node_length`: the node's range of `indices`, zero-based.
- `leaves`, `leaf_parents`, `deleted_stack`: the engine's three lists.
- `indices`: zero-based observation numbers in partition order.
"""
struct StochTreeTreeArrays
    deleted::Vector{Bool}
    parent::Vector{Int}
    left::Vector{Int}
    right::Vector{Int}
    split_feature::Vector{Int}
    threshold::Vector{Float64}
    leaf_value::Vector{Float64}
    node_begin::Vector{Int}
    node_length::Vector{Int}
    leaves::Vector{Int}
    leaf_parents::Vector{Int}
    deleted_stack::Vector{Int}
    indices::Vector{Int}
end

"""
    stochtree_import_tree(arrays::StochTreeTreeArrays)

Build a [`StochTreeTree`](@ref) from a tree in the engine's numbering. The
arrays are checked for consistency and an `ArgumentError` says what is wrong.
"""
function stochtree_import_tree(a::StochTreeTreeArrays)
    slots = length(a.deleted)
    all(
        v -> length(v) == slots, (
            a.parent, a.left, a.right, a.split_feature, a.threshold,
            a.leaf_value, a.node_begin, a.node_length,
        )
    ) ||
        throw(ArgumentError("the per-slot arrays must all have $slots entries"))
    (slots >= 1 && !a.deleted[1] && a.parent[1] == -1) ||
        throw(ArgumentError("slot 0 must be the root"))
    n = length(a.indices)
    sort(a.indices) == collect(0:(n - 1)) ||
        throw(ArgumentError("indices must be a permutation of 0 to $(n - 1)"))
    sort(a.deleted_stack) == [k - 1 for k in 1:slots if a.deleted[k]] ||
        throw(ArgumentError("deleted_stack must list exactly the free slots"))

    t = StochTreeTree(n)
    copyto!(t.indices, Int32.(a.indices .+ 1))
    resize!(t.node_of, slots)
    fill!(t.node_of, 0)
    t.node_of[1] = ROOT_NODE
    (a.node_begin[1] == 0 && a.node_length[1] == n) ||
        throw(ArgumentError("the root must hold all $n observations"))
    stack = [0]
    while !isempty(stack)
        slot = pop!(stack)
        node = t.node_of[slot + 1]
        l, r = a.left[slot + 1], a.right[slot + 1]
        if l == -1 && r == -1
            t.tree.value[node] = a.leaf_value[slot + 1]
            continue
        end
        (
            0 <= l < slots && 0 <= r < slots && l != r && !a.deleted[l + 1] && !a.deleted[r + 1] &&
                a.parent[l + 1] == slot && a.parent[r + 1] == slot && t.node_of[l + 1] == 0 &&
                t.node_of[r + 1] == 0
        ) ||
            throw(ArgumentError("slot $slot has inconsistent children ($l, $r)"))
        a.split_feature[slot + 1] >= 0 ||
            throw(ArgumentError("internal slot $slot needs a split feature"))
        left, right = grow!(t.tree, node, a.split_feature[slot + 1] + 1, node)
        _sync_capacity!(t)
        t.threshold[node] = a.threshold[slot + 1]
        for (child, child_slot) in ((left, l), (right, r))
            t.engine_id[child] = child_slot
            t.node_of[child_slot + 1] = child
            t.first[child] = a.node_begin[child_slot + 1] + 1
            t.count[child] = a.node_length[child_slot + 1]
        end
        (
            t.first[left] == t.first[node] && t.count[left] + t.count[right] == t.count[node] &&
                t.first[right] == t.first[left] + t.count[left]
        ) ||
            throw(ArgumentError("the ranges of the children of slot $slot do not tile it"))
        push!(stack, r, l)
    end
    count(!iszero, t.node_of) == count(!, a.deleted) ||
        throw(ArgumentError("a slot in use is not reachable from the root"))
    node_of(slot, what) = (0 <= slot < slots && t.node_of[slot + 1] != 0) ?
        t.node_of[slot + 1] :
        throw(ArgumentError("$what names slot $slot, which is not in use"))
    empty!(t.leaves)
    append!(t.leaves, Int32[node_of(s, "leaves") for s in a.leaves])
    empty!(t.leaf_parents)
    append!(t.leaf_parents, Int32[node_of(s, "leaf_parents") for s in a.leaf_parents])
    append!(empty!(t.deleted), Int32.(a.deleted_stack))
    sort(t.leaves) == sort!(collect(leaves(t.tree))) ||
        throw(ArgumentError("leaves must list exactly the leaves"))
    sort(t.leaf_parents) == sort!(collect(cherries(t.tree))) ||
        throw(ArgumentError("leaf_parents must list exactly the nodes with two leaf children"))
    return t
end

"""
    stochtree_export_tree(t::StochTreeTree)

The tree in the engine's numbering, as a [`StochTreeTreeArrays`](@ref).
Slots that do not apply are canonical: a leaf has split feature `-1` and
threshold `+0.0`, an internal node has leaf value `+0.0`, and a free slot is
all `-1` and zero.
"""
function stochtree_export_tree(t::StochTreeTree)
    slots = _engine_slots(t)
    a = StochTreeTreeArrays(
        fill(true, slots), fill(-1, slots), fill(-1, slots),
        fill(-1, slots), fill(-1, slots), zeros(slots), zeros(slots), zeros(Int, slots),
        zeros(Int, slots), Int[t.engine_id[v] for v in t.leaves],
        Int[t.engine_id[v] for v in t.leaf_parents], Int.(t.deleted), Int.(t.indices) .- 1
    )
    slot_of(node) = node == NO_NODE ? -1 : Int(t.engine_id[node])
    for slot in 0:(slots - 1)
        node = t.node_of[slot + 1]
        node == 0 && continue
        k = slot + 1
        a.deleted[k] = false
        a.parent[k] = slot_of(t.tree.parent[node])
        a.node_begin[k] = t.first[node] - 1
        a.node_length[k] = t.count[node]
        if _is_leaf(t.tree, node)
            a.leaf_value[k] = t.tree.value[node]
        else
            a.left[k] = slot_of(t.tree.left[node])
            a.right[k] = slot_of(t.tree.right[node])
            a.split_feature[k] = t.tree.variable[node] - 1
            a.threshold[k] = t.threshold[node]
        end
    end
    return a
end
