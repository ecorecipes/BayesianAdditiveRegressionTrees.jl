# Shared helpers of the M2 test files: the bounded supports that are
# enumerated completely, conversion between the reference trees of
# tree_reference.jl and the package's node pools, and bitwise comparison of
# tree states.

const M2_KIT = joinpath(_REPO, "test", "fixtures", "bart-review", "benchmark-kit")
const M2_FIXTURE = JSON.parsefile(joinpath(M2_KIT, "gaussian-kernel-fixtures.json"))["bounded_tree_fixture"]

# Deterministic-fixture tolerance (CLAUDE.md). Not a sampling tolerance.
m2_close(a, b) = isapprox(a, b; atol = 1.0e-11, rtol = 1.0e-11)

# One enumerable problem: data, prior, proposal weights, fixed residuals and
# variances, and the same thing as a `TreeReference.Support`.
function m2_support(
        name, X, r; cutpoints = nothing, v, tau2, grow_weight = 0.5,
        prune_weight = 0.5, prior_kwargs...
    )
    n, p = size(X)
    # The response is irrelevant to a one-tree kernel at fixed residuals; any
    # nonconstant vector builds the data.
    data = BARTData(X, collect(1.0:n); cutpoints = cutpoints)
    prior = TreePrior(; prior_kwargs...)
    weights = prior.variable_weights === nothing ? ones(p) : copy(prior.variable_weights)
    reference = TreeReference.Support(
        Matrix{Float64}(X), deepcopy(data.cutpoints),
        prior.alpha, prior.beta, prior.max_depth, prior.min_leaf_n, weights
    )
    return (
        name = name, X = Matrix{Float64}(X), data = data, prior = prior,
        proposal = GrowPruneProposal(; grow_weight = grow_weight, prune_weight = prune_weight),
        grow_weight = grow_weight, prune_weight = prune_weight, reference = reference,
        r = Float64.(r), v = v, tau2 = tau2,
    )
end

# The supplied fixture: x = 0, 1, 2, 3, one tree, root or stump.
function m2_fixture_support()
    f = M2_FIXTURE
    X = reshape(Float64.(f["x"]), :, 1)
    return m2_support(
        "supplied fixture", X, Float64.(f["residuals"]);
        v = Float64(f["sigma2"]), tau2 = Float64(f["tau2"]), alpha = Float64(f["alpha"]),
        max_depth = Int(f["max_depth"]), min_leaf_n = Int(f["min_leaf_n"])
    )
end

# Larger supports written for this suite. Together they cover: ties; two
# variables that induce identical partitions (x2 is an increasing function of
# x1); a depth limit of 2, so that depth-2 leaves are forced terminal while
# depth-1 leaves are not; no depth limit; min_leaf_n = 2; unequal and zero
# variable weights; a supplied grid with two cutpoints between the same pair
# of training values and cutpoints outside the training range; and move
# weights other than one half.
function m2_own_supports()
    x1 = [0.0, 0.0, 1.0, 2.0, 2.0]
    ties_duplicates = m2_support(
        "ties, duplicated variable, max_depth = 2",
        hcat(x1, 10 .* x1 .+ 3, [2.0, 1.0, 2.0, 1.0, 3.0]), [0.4, -0.3, 0.9, -0.6, 0.1];
        v = 0.3, tau2 = 0.5, alpha = 0.95, beta = 2.0, max_depth = 2
    )
    min_leaf = m2_support(
        "min_leaf_n = 2, unequal weights, no depth limit",
        hcat([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 2.0]),
        [-0.7, 0.2, 0.5, -0.1, 0.8, -0.4, 0.3];
        v = 0.25, tau2 = 0.4, alpha = 0.9, beta = 1.0, min_leaf_n = 2,
        variable_weights = [1.0, 2.5], grow_weight = 0.3, prune_weight = 0.7
    )
    unbounded = m2_support(
        "four distinct values, no depth limit",
        reshape([0.0, 1.0, 2.0, 3.0], :, 1), [-1.0, -0.5, 0.5, 1.0];
        v = 0.5, tau2 = 0.25, alpha = 0.95, beta = 2.0
    )
    supplied = m2_support(
        "supplied grid, zero-weight variable",
        hcat([0.0, 1.0, 2.0], [5.0, 3.0, 4.0]), [0.6, -0.2, -0.5];
        cutpoints = [[-1.0, 0.5, 0.7, 1.5, 9.0], [3.5, 4.5]],
        v = 0.4, tau2 = 0.3, alpha = 0.7, beta = 0.5, variable_weights = [2.0, 0.0],
        grow_weight = 0.8, prune_weight = 0.2
    )
    return [ties_duplicates, min_leaf, unbounded, supplied]
end

# A reference tree as a node pool.
function m2_to_tree(@nospecialize(reference_tree))
    tree = Tree()
    stack = Any[(Int32(1), reference_tree)]
    while !isempty(stack)
        node, subtree = pop!(stack)
        subtree === nothing && continue
        variable, cutpoint, left, right = subtree
        l, r = grow!(tree, node, variable, cutpoint)
        push!(stack, (l, left))
        push!(stack, (r, right))
    end
    return tree
end

# The node id at a reference path of `:l` and `:r` steps.
function m2_node_at(tree::Tree, path)
    node = Int32(1)
    for step in path
        node = step === :l ? tree.left[node] : tree.right[node]
    end
    return node
end

function m2_state(support, reference_tree)
    state = TreeState(m2_to_tree(reference_tree), support.data, support.prior)
    refresh_leaf_stats!(state, support.r)
    return state
end

m2_bits(x::Vector{Float64}) = reinterpret(UInt64, x)
m2_bits(x::Vector{Float32}) = reinterpret(UInt32, x)

# Bit-for-bit equality of two trees: every array, the free list and the
# counters. Stricter than `==`, which ignores node ids. Entries of `free`
# above `nfree` are not part of the list (they are whatever was last popped)
# and are not compared.
function m2_identical_trees(a::Tree, b::Tree)
    return a.parent == b.parent && a.left == b.left && a.right == b.right &&
        a.variable == b.variable && a.cutpoint == b.cutpoint && a.depth == b.depth &&
        m2_bits(a.value) == m2_bits(b.value) && a.used == b.used &&
        a.nfree == b.nfree && a.free[1:a.nfree] == b.free[1:b.nfree] &&
        a.nleaves == b.nleaves && a.ncherries == b.ncherries
end

# Bit-for-bit equality of two tree states.
function m2_identical_states(a::TreeState, b::TreeState)
    return m2_identical_trees(a.tree, b.tree) && a.indices == b.indices &&
        a.first == b.first && a.count == b.count &&
        length(a.stats) == length(b.stats) && all(a.stats .=== b.stats) &&
        a.splittable == b.splittable && a.ngrowable == b.ngrowable
end

# Every move available from `state`, as (kind, node, variable, cutpoint).
function m2_available_moves(state::TreeState, data, prior)
    moves = Any[]
    for node in collect(leaves(state.tree))
        for rule in legal_rules(state, data, prior, node), k in rule.cutpoints
            push!(moves, (:grow, node, rule.variable, k))
        end
    end
    for node in collect(cherries(state.tree))
        push!(
            moves, (
                :prune, node, Int(state.tree.variable[node]),
                Int(state.tree.cutpoint[node]),
            )
        )
    end
    return moves
end

# The trace of one given move, proposed on a copy of `state`, with the copy
# after the move has been committed.
function m2_trace_and_result(support, state::TreeState, workspace, move)
    kind, node, variable, cutpoint = move
    copy_state = deepcopy(state)
    trace = if kind === :grow
        propose_grow!(
            copy_state, workspace, support.data, support.prior, support.proposal,
            support.r, support.v, support.tau2, node, variable, cutpoint
        )
    else
        propose_prune!(
            copy_state, workspace, support.data, support.prior, support.proposal,
            support.r, support.v, support.tau2, node
        )
    end
    commit!(copy_state, workspace)
    return trace, copy_state
end

# The transition matrix of the package's kernel on an enumerated support,
# from its proposal traces: off-diagonal entries are
# exp(log_q_forward) * min(1, exp(log_accept)), the diagonal is the rejected
# mass, and a state with no move keeps all its mass. `proposed[i]` is the
# total proposal probability from state `i`, which must be one.
function m2_package_kernel(support, trees)
    count = length(trees)
    index = Dict(TreeReference.key(tree) => i for (i, tree) in enumerate(trees))
    workspace = ProposalWorkspace(support.data)
    P = zeros(count, count)
    proposed = zeros(count)
    traces = Dict{Tuple{Int, Int}, ProposalTrace}()
    for (i, reference_tree) in enumerate(trees)
        state = m2_state(support, reference_tree)
        moves = m2_available_moves(state, support.data, support.prior)
        if isempty(moves)
            P[i, i] = 1.0
            proposed[i] = 1.0
            continue
        end
        for move in moves
            trace, result = m2_trace_and_result(support, state, workspace, move)
            validate_state(result, support.data, support.prior, support.r)
            j = index[tree_key(result.tree)]
            haskey(traces, (i, j)) && error("two proposals lead from $i to $j")
            traces[(i, j)] = trace
            q = exp(trace.log_q_forward)
            accept = min(1.0, exp(trace.log_accept))
            P[i, j] += q * accept
            P[i, i] += q * (1 - accept)
            proposed[i] += q
        end
    end
    return (P = P, traces = traces, proposed = proposed, index = index)
end
