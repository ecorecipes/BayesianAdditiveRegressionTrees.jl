# Layout shared by the StochTree fixture generator (make-fixtures.jl) and the
# tests that read its output (test/test_compat_stochtree_*.jl): the names of
# outcomes, the arrays that per-sweep hashes are taken over, and how the
# generating platform is described.
#
# Nothing here uses the package or the engine. A tree is passed as the plain
# arrays of the engine's own numbering (one entry per node slot, free slots
# included), which is what the instrumented engine writes and what the
# profile exports.

module StochTreeFixtureLayout

const SET_TAPE = "stochtree-0.4.5-gaussian-mcmc"
const SET_SEED = "stochtree-0.4.5-gaussian-mcmc-seed"
const EXTENSION = "stochtree"

# Order matters: a fixture stores the one-based position as an integer.
const OUTCOMES = [
    "grow_max_depth", "grow_constant_feature", "grow_min_leaf",
    "grow_rejected", "grow_accepted", "prune_rejected", "prune_accepted",
]

const TAPE_VOCABULARY = ["uniform", "standard_normal", "gamma"]

const RESIDUAL_CONVENTION =
    "Standardized response minus the stored predictions of every tree (full residual)."

"""
    structure_words(trees)

The integers that describe the shape of a forest, as one `Vector{Int64}`:
for every tree in order, the number of slots, then for every slot the seven
values `deleted, parent, left, right, split_feature, node_begin, node_length`,
then the leaf list, the leaf-parent list and the free-slot stack, each
preceded by its length, then the observation order preceded by its length.
A tree is a named tuple or struct with those fields.
"""
function structure_words(trees)
    out = Int64[]
    for t in trees
        slots = length(t.deleted)
        push!(out, slots)
        for k in 1:slots
            push!(
                out, t.deleted[k], t.parent[k], t.left[k], t.right[k], t.split_feature[k],
                t.node_begin[k], t.node_length[k]
            )
        end
        for list in (t.leaves, t.leaf_parents, t.deleted_stack, t.indices)
            push!(out, length(list))
            append!(out, list)
        end
    end
    return out
end

"""
    value_words(trees)

The floats of a forest as one `Vector{Float64}`: for every tree in order and
every slot, the threshold and then the leaf value. Slots that do not apply
hold `+0.0`.
"""
function value_words(trees)
    out = Float64[]
    for t in trees
        for k in eachindex(t.deleted)
            push!(out, t.threshold[k], t.leaf_value[k])
        end
    end
    return out
end

"""
    to_fixture_tree(t)

The fixture-format tree (`ParitySupport.Tree`) of a tree given in the
engine's numbering. The fixture format has no free slots, so its node `k`
(zero-based) is the `k`-th slot in use, in increasing slot number; slot 0,
the root, is node 0. What the generic arrays cannot hold goes into the
payload: `engine_node` (the slot of every node), `slots`, the three lists
`leaves`, `leaf_parents` and `deleted_stack` in the engine's numbering,
`node_begin` and `node_length` per node, and `indices`, the zero-based
observation order.
"""
function to_fixture_tree(t)
    P = Main.ParitySupport
    slots = length(t.deleted)
    used = Int64[k - 1 for k in 1:slots if t.deleted[k] == 0]
    position = Dict(slot => Int64(i - 1) for (i, slot) in enumerate(used))
    node(slot) = slot == -1 ? Int64(-1) : position[slot]
    pick(a) = [a[slot + 1] for slot in used]
    payload = Dict{String, Any}(
        "engine_node" => used, "slots" => Int64(slots),
        "leaves" => Int64.(t.leaves), "leaf_parents" => Int64.(t.leaf_parents),
        "deleted_stack" => Int64.(t.deleted_stack), "node_begin" => Int64.(pick(t.node_begin)),
        "node_length" => Int64.(pick(t.node_length)), "indices" => Int64.(t.indices)
    )
    return P.Tree(
        Int64[node(s) for s in pick(t.parent)], Int64[node(s) for s in pick(t.left)],
        Int64[node(s) for s in pick(t.right)], Int64.(pick(t.split_feature)),
        Float64.(pick(t.threshold)), reshape(Float64.(pick(t.leaf_value)), 1, :), payload
    )
end

"""
    from_fixture_tree(tree)

Inverse of [`to_fixture_tree`](@ref): the engine-numbered arrays, as a named
tuple with the fields `deleted`, `parent`, `left`, `right`, `split_feature`,
`threshold`, `leaf_value`, `node_begin`, `node_length`, `leaves`,
`leaf_parents`, `deleted_stack` and `indices`.
"""
function from_fixture_tree(tree)
    used = tree.payload["engine_node"]
    slots = Int(tree.payload["slots"])
    slot(node) = node == -1 ? -1 : Int(used[node + 1])
    deleted = fill(true, slots)
    parent = fill(-1, slots)
    left = fill(-1, slots)
    right = fill(-1, slots)
    split_feature = fill(-1, slots)
    threshold = zeros(slots)
    leaf_value = zeros(slots)
    node_begin = zeros(Int, slots)
    node_length = zeros(Int, slots)
    for (i, s) in enumerate(used)
        k = Int(s) + 1
        deleted[k] = false
        parent[k] = slot(tree.parent[i])
        left[k] = slot(tree.left[i])
        right[k] = slot(tree.right[i])
        split_feature[k] = tree.split_feature[i]
        threshold[k] = tree.split_value[i]
        leaf_value[k] = tree.leaf_value[1, i]
        node_begin[k] = tree.payload["node_begin"][i]
        node_length[k] = tree.payload["node_length"][i]
    end
    return (;
        deleted, parent, left, right, split_feature, threshold, leaf_value, node_begin,
        node_length, leaves = Int.(tree.payload["leaves"]),
        leaf_parents = Int.(tree.payload["leaf_parents"]),
        deleted_stack = Int.(tree.payload["deleted_stack"]),
        indices = Int.(tree.payload["indices"]),
    )
end

"""
    libm_description()

A string that identifies the C mathematics library of the running system
closely enough to decide whether a fixture set was generated on this
platform: glibc with its version on Linux, the system version on macOS.
"""
function libm_description()
    if Sys.islinux()
        version = try
            unsafe_string(ccall(:gnu_get_libc_version, Cstring, ()))
        catch
            "unknown"
        end
        return "glibc $version"
    elseif Sys.isapple()
        version = try
            strip(read(`sw_vers -productVersion`, String))
        catch
            "unknown"
        end
        return "libSystem macOS $version"
    elseif Sys.iswindows()
        return "ucrtbase Windows $(Sys.windows_version())"
    end
    return "unknown"
end

platform_os() = Sys.islinux() ? "linux" : Sys.isapple() ? "macos" :
    Sys.iswindows() ? "windows" : string(Sys.KERNEL)
platform_arch() = string(Sys.ARCH)

"""
    on_generating_platform(manifest)

Whether the running system is the one a fixture set's manifest records:
same operating system, same architecture and the same description of the C
mathematics library. Only then is a `reference_platform` hash a gate.
"""
function on_generating_platform(manifest)
    platform = manifest["platform"]
    return platform["os"] == platform_os() && platform["arch"] == platform_arch() &&
        platform["libc"] == libm_description()
end

end # module
