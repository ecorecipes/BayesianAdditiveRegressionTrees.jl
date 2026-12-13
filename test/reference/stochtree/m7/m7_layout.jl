# Layout shared by the generator of the M7 (part 2) StochTree fixture set
# (make-m7-fixtures.jl) and the test that reads it
# (test/test_compat_stochtree_m7.jl): how a forest is turned into the integer
# and float arrays whose per-sweep hashes the fixtures store.
#
# Nothing here uses the package or the engine. A tree is passed as an
# `M7Tree`: plain arrays in the engine's own node numbering (one entry per
# node slot, free slots included). The generator builds it from the engine's
# JSON serialization of its forests; the test from the profile's trees.

module StochTreeM7Layout

const SET_M7 = "stochtree-0.4.5-m7"

"""
    M7Tree

A tree in the engine's numbering. `deleted`, `parent`, `left`, `right`,
`split` (zero-based feature, `-1` for a leaf), `threshold` and `values` (one
column of `leaf_dimension` entries per slot) are per slot; `leaves`,
`leaf_parents` and `deleted_stack` are the engine's three lists in its order.
"""
struct M7Tree
    deleted::Vector{Bool}
    parent::Vector{Int}
    left::Vector{Int}
    right::Vector{Int}
    split::Vector{Int}
    threshold::Vector{Float64}
    values::Matrix{Float64}
    leaves::Vector{Int}
    leaf_parents::Vector{Int}
    deleted_stack::Vector{Int}
end

"""
    m7_tree_from_json(tree, leaf_dimension)

An `M7Tree` from one tree of the engine's JSON (`TreeNodeVectorsToJson`,
`NodeListsToJson` and `MultivariateLeafVectorToJson` of src/tree.cpp). The
engine leaves stale entries in the slots of deleted nodes and in the split
index of a node pruned back to a leaf; they are not part of the state and
are written canonically (`-1` and `0.0`).
"""
function m7_tree_from_json(tree, leaf_dimension::Integer)
    slots = Int(tree["num_nodes"])
    deleted = Bool.(tree["node_deleted"])
    left = Int.(tree["left"])
    right = Int.(tree["right"])
    parent = Int.(tree["parent"])
    split = Int.(tree["split_index"])
    threshold = Float64.(tree["threshold"])
    values = zeros(leaf_dimension, slots)
    vector = Float64.(tree["leaf_vector"])
    out = M7Tree(
        fill(true, slots), fill(-1, slots), fill(-1, slots), fill(-1, slots),
        fill(-1, slots), zeros(slots), values, Int.(tree["leaves"]),
        Int.(tree["leaf_parents"]), Int.(tree["deleted_nodes"])
    )
    for k in 1:slots
        deleted[k] && continue
        out.deleted[k] = false
        out.parent[k] = parent[k]
        if left[k] == -1
            if leaf_dimension == 1 && isempty(vector)
                values[1, k] = Float64(tree["leaf_value"][k])
            else
                first = Int(tree["leaf_vector_begin"][k])
                values[:, k] = vector[(first + 1):(first + leaf_dimension)]
            end
        else
            out.left[k] = left[k]
            out.right[k] = right[k]
            out.split[k] = split[k]
            out.threshold[k] = threshold[k]
        end
    end
    return out
end

"""
    m7_structure_words(trees)

The shape of a forest as one `Vector{Int64}`: for every tree, the number of
slots; for every slot `deleted, parent, left, right, split`; then the leaf
list, the leaf-parent list and the free-slot stack, each preceded by its
length.
"""
function m7_structure_words(trees)
    out = Int64[]
    for t in trees
        push!(out, length(t.deleted))
        for k in eachindex(t.deleted)
            push!(out, t.deleted[k], t.parent[k], t.left[k], t.right[k], t.split[k])
        end
        for list in (t.leaves, t.leaf_parents, t.deleted_stack)
            push!(out, length(list))
            append!(out, list)
        end
    end
    return out
end

"""
    m7_value_words(trees)

The floats of a forest as one `Vector{Float64}`: for every tree and every
slot in use, the threshold of an internal node or the leaf values of a leaf.
"""
function m7_value_words(trees)
    out = Float64[]
    for t in trees
        for k in eachindex(t.deleted)
            t.deleted[k] && continue
            if t.left[k] == -1
                append!(out, view(t.values, :, k))
            else
                push!(out, t.threshold[k])
            end
        end
    end
    return out
end

end # module
