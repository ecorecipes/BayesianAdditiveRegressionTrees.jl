# The exact posterior of a tiny problem of m4_tiny_problems.jl under one of
# its tree-prior policies, from the independent references: the one-tree
# support and its masses from tree_reference.jl (default policy) or
# grid_tree_reference.jl (engine policies), and the ensemble posterior with
# the noise variance integrated from ensemble_reference.jl.

# The one-tree support of `problem` under `policy` (a name of
# `M4Tiny.POLICIES`): the routing support, and the enumerated trees with
# their prior masses.
function m4_tiny_support(problem, policy::Symbol)
    X = Matrix{Float64}(problem.X)
    cuts = M4Tiny.midpoints(X)
    weights = ones(size(X, 2))
    routing = TreeReference.Support(X, cuts, problem.alpha, problem.beta, nothing, 1, weights)
    grid = getfield(M4Tiny.POLICIES, policy).grid
    grid === nothing && return (
        routing = routing, grid = nothing,
        enumerated = TreeReference.enumerate_trees(routing),
    )
    support = GridTreeReference.Support(
        X, cuts, problem.alpha, problem.beta, nothing,
        grid.min_leaf_n, weights, grid.all_variables, grid.small_node_n,
        grid.small_node_factor
    )
    return (
        routing = routing, grid = support,
        enumerated = GridTreeReference.enumerate_trees(support),
    )
end

# Number of internal nodes of a reference tree that split on each variable.
function m4_split_counts(@nospecialize(tree), p::Int)
    counts = zeros(Int, p)
    stack = Any[tree]
    while !isempty(stack)
        node = pop!(stack)
        node === nothing && continue
        counts[node[1]] += 1
        push!(stack, node[3])
        push!(stack, node[4])
    end
    return counts
end

"""
The exact posterior of `problem` under `policy`, with `lambda` the realized
noise-prior scale on the transformed response. Returns the result of
`EnsembleReference.posterior` together with posterior means in original
units: `sigma2` (the noise variance), `probe` (the regression function at
each probe), `leaves` (the number of leaves summed over the trees) and
`varcount` (the number of splits on each variable summed over the trees).
"""
function m4_tiny_exact(problem, policy::Symbol, lambda::Float64; intervals::Int = 1000)
    support = m4_tiny_support(problem, policy)
    t = M4Tiny.transformed(problem.y)
    m = problem.ntrees
    tau2 = 0.25 / (problem.k^2 * m)
    reference = EnsembleReference.posterior(
        support.routing, t.ystar, m, tau2, problem.nu,
        lambda, Matrix{Float64}(problem.probes); intervals = intervals,
        enumerated = support.enumerated
    )
    p = size(problem.X, 2)
    per_tree = [m4_split_counts(tree, p) for tree in reference.trees]
    varcount = zeros(p)
    for (state, probability) in zip(reference.states, reference.probabilities)
        for j in state
            varcount .+= probability .* per_tree[j]
        end
    end
    return (
        reference = reference, support = support, tau2 = tau2, ystar = t.ystar,
        sigma2 = t.scale^2 * reference.mean_v,
        probe = t.center .+ t.scale .* reference.probe_mean,
        leaves = sum(varcount) + m, varcount = varcount,
    )
end
