# Independent reference for the alternative tree-prior policies added at M4
# (`constraint_policy = :globally_conditioned_prior` with its two optional
# companions, `variable_mass = :uniform_all_variables` and the small-node
# split factor): complete enumeration of the support, the unnormalized prior
# mass of every tree, and the grow/prune Metropolis-Hastings kernel.
#
# Nothing here uses the package. Trees are the nested tuples of
# tree_reference.jl, and its routing, likelihood and tree-surgery helpers are
# reused; they are themselves independent of the package. What is written
# here is everything that differs under the policy:
#
# - which rules are eligible at a node: the cutpoints of each grid that the
#   rules on the path from the root leave available, found by testing every
#   cutpoint index against every step of the path, whatever the rows;
# - the mass of a tree: the product over its nodes with those rules, times
#   the indicator that every leaf holds at least `min_leaf_n` training rows
#   (the root-only tree always passes);
# - the kernel: a grow picks an eligible leaf uniformly and a rule from the
#   eligible-variable measure; a proposal that leaves the support is a
#   rejection.
#
# The definitions are those of design note specs/dbarts-gaussian,
# bart-r-wbart-gaussian.md and bayestree-gaussian.md (sections "Notation",
# "Tree prior", "Rule measure at a node", "Minimum leaf size and support").

module GridTreeReference

using ..TreeReference

struct Support
    X::Matrix{Float64}
    cuts::Vector{Vector{Float64}}
    alpha::Float64
    beta::Float64
    max_depth::Union{Nothing, Int}
    min_leaf_n::Int
    weights::Vector{Float64}
    all_variables::Bool
    small_node_n::Int
    small_node_factor::Float64
end

# The same data as a `TreeReference.Support`, for routing, likelihoods and
# tree surgery. Its prior fields are not used.
routing(s::Support) = TreeReference.Support(
    s.X, s.cuts, s.alpha, s.beta, s.max_depth,
    s.min_leaf_n, s.weights
)

all_rows(s::Support) = collect(axes(s.X, 1))

# A path is a vector of steps `(variable, cutpoint index, went_left)`.
# A cutpoint `k` of variable `v` is available below a step on the same
# variable with cutpoint `c` when it is on the side the path took.
available(path, v, k) =
    all(step -> step[1] != v || (step[3] ? k < step[2] : k > step[2]), path)

# Every eligible labelled rule at the end of `path`.
function eligible(s::Support, path)
    rules = Tuple{Int, Int}[]
    depth = length(path)
    (s.max_depth === nothing || depth < s.max_depth) || return rules
    for v in eachindex(s.cuts)
        s.weights[v] > 0 || continue
        for k in eachindex(s.cuts[v])
            available(path, v, k) && push!(rules, (v, k))
        end
    end
    return rules
end

# p_u: zero with no eligible rule, otherwise the nominal value of the depth,
# multiplied by the small-node factor when the node holds too few rows.
function node_split(s::Support, path, nrows)
    isempty(eligible(s, path)) && return 0.0
    nominal = s.alpha / (1 + length(path))^s.beta
    return nrows < s.small_node_n ? s.small_node_factor * nominal : nominal
end

# The denominator of the variable mass under the prior.
function variable_denominator(s::Support, path)
    s.all_variables &&
        return sum(s.weights[v] for v in eachindex(s.cuts) if !isempty(s.cuts[v]); init = 0.0)
    return sum(s.weights[v] for v in unique(first.(eligible(s, path))); init = 0.0)
end

# pi_u(v, k) under the prior.
function rule_mass(s::Support, path, v, k)
    rules = eligible(s, path)
    (v, k) in rules || return 0.0
    return s.weights[v] / variable_denominator(s, path) / count(==(v), first.(rules))
end

# The mass of the same rule under the proposal: always normalized over the
# variables eligible at the node.
function rule_proposal(s::Support, path, v, k)
    rules = eligible(s, path)
    (v, k) in rules || return 0.0
    eligible_weight = sum(s.weights[h] for h in unique(first.(rules)))
    return s.weights[v] / eligible_weight / count(==(v), first.(rules))
end

# The product over the nodes of a tree, with no support indicator.
function product_mass(s::Support, @nospecialize(tree), rows = all_rows(s), path = [])
    p = node_split(s, path, length(rows))
    tree === nothing && return 1 - p
    v, k, left, right = tree
    left_rows, right_rows = TreeReference.split_rows(routing(s), rows, v, k)
    return p * rule_mass(s, path, v, k) *
        product_mass(s, left, left_rows, vcat(path, [(v, k, true)])) *
        product_mass(s, right, right_rows, vcat(path, [(v, k, false)]))
end

# The training rows of every leaf, by routing every row from the root.
function leaf_counts(s::Support, @nospecialize(tree), rows = all_rows(s))
    tree === nothing && return [length(rows)]
    v, k, left, right = tree
    left_rows, right_rows = TreeReference.split_rows(routing(s), rows, v, k)
    return vcat(leaf_counts(s, left, left_rows), leaf_counts(s, right, right_rows))
end

in_support(s::Support, @nospecialize(tree)) =
    tree === nothing || all(>=(s.min_leaf_n), leaf_counts(s, tree))

# The unnormalized prior mass of a tree.
tree_mass(s::Support, @nospecialize(tree)) = in_support(s, tree) ? product_mass(s, tree) : 0.0

# Every tree that can be written with eligible rules, in or out of the
# support. The count is finite because a cutpoint is used at most once on a
# path.
function all_grid_trees(s::Support, path = [])
    out = Any[nothing]
    for (v, k) in eligible(s, path)
        for left in all_grid_trees(s, vcat(path, [(v, k, true)]))
            for right in all_grid_trees(s, vcat(path, [(v, k, false)]))
                push!(out, (v, k, left, right))
            end
        end
    end
    return out
end

# The support with its unnormalized masses: (tree, mass) pairs.
function enumerate_trees(s::Support)
    return Tuple{Any, Float64}[
        (tree, tree_mass(s, tree))
            for tree in all_grid_trees(s) if in_support(s, tree)
    ]
end

# Leaves that have an eligible rule, as paths of `:l` and `:r` with the path
# of rule steps that leads to each.
function grow_sites(s::Support, @nospecialize(tree), path = [], lr = ())
    if tree === nothing
        return isempty(eligible(s, path)) ? Any[] : Any[(lr, path)]
    end
    v, k, left, right = tree
    return vcat(
        grow_sites(s, left, vcat(path, [(v, k, true)]), (lr..., :l)),
        grow_sites(s, right, vcat(path, [(v, k, false)]), (lr..., :r))
    )
end

"""
The grow/prune kernel on the enumerated support `trees`, with stationary
distribution proportional to `tree_mass * exp(loglik)`.

Returns the transition matrix, the moves `i -> j` with their forward and
reverse proposal probabilities and log acceptance ratio, the proposal mass
that leaves the support from each state (all of it is rejected), and the log
masses and log likelihoods.
"""
function kernel(s::Support, trees, r, v, tau2; grow_weight = 0.5, prune_weight = 0.5)
    count = length(trees)
    rs = routing(s)
    index = Dict(TreeReference.key(tree) => i for (i, tree) in enumerate(trees))
    logp = [log(tree_mass(s, tree)) for tree in trees]
    ll = [TreeReference.loglik(rs, tree, r, v, tau2) for tree in trees]
    P = zeros(count, count)
    outside = zeros(count)
    moves = Dict{Tuple{Int, Int}, Any}()
    for (i, tree) in enumerate(trees)
        sites = grow_sites(s, tree)
        cherries = TreeReference.cherry_paths(tree)
        m_grow, m_prune = TreeReference.move_probabilities(
            length(sites), length(cherries),
            grow_weight, prune_weight
        )
        if m_grow == 0 && m_prune == 0
            P[i, i] = 1.0
            continue
        end
        for (lr, path) in sites
            for (variable, k) in eligible(s, path)
                proposed = TreeReference.replace_at(tree, lr, (variable, k, nothing, nothing))
                q_forward = m_grow / length(sites) * rule_proposal(s, path, variable, k)
                if !in_support(s, proposed)
                    outside[i] += q_forward
                    P[i, i] += q_forward
                    continue
                end
                j = index[TreeReference.key(proposed)]
                cherries_to = TreeReference.cherry_paths(proposed)
                _, m_prune_to = TreeReference.move_probabilities(
                    length(grow_sites(s, proposed)), length(cherries_to), grow_weight,
                    prune_weight
                )
                q_reverse = m_prune_to / length(cherries_to)
                log_accept = ll[j] - ll[i] + logp[j] - logp[i] + log(q_reverse) -
                    log(q_forward)
                accept = min(1.0, exp(log_accept))
                P[i, j] += q_forward * accept
                P[i, i] += q_forward * (1 - accept)
                haskey(moves, (i, j)) && error("two proposals lead from $i to $j")
                moves[(i, j)] = (
                    move = :grow, q_forward = q_forward, q_reverse = q_reverse,
                    log_prior_ratio = logp[j] - logp[i], loglik_delta = ll[j] - ll[i],
                    log_accept = log_accept,
                )
            end
        end
        for lr in cherries
            variable, k, _, _ = TreeReference.subtree(tree, lr)
            proposed = TreeReference.replace_at(tree, lr, nothing)
            j = index[TreeReference.key(proposed)]
            q_forward = m_prune / length(cherries)
            sites_to = grow_sites(s, proposed)
            m_grow_to, _ = TreeReference.move_probabilities(
                length(sites_to),
                length(TreeReference.cherry_paths(proposed)), grow_weight, prune_weight
            )
            _, path = only(filter(site -> site[1] == lr, sites_to))
            q_reverse = m_grow_to / length(sites_to) * rule_proposal(s, path, variable, k)
            log_accept = ll[j] - ll[i] + logp[j] - logp[i] + log(q_reverse) - log(q_forward)
            accept = min(1.0, exp(log_accept))
            P[i, j] += q_forward * accept
            P[i, i] += q_forward * (1 - accept)
            haskey(moves, (i, j)) && error("two proposals lead from $i to $j")
            moves[(i, j)] = (
                move = :prune, q_forward = q_forward, q_reverse = q_reverse,
                log_prior_ratio = logp[j] - logp[i], loglik_delta = ll[j] - ll[i],
                log_accept = log_accept,
            )
        end
    end
    return (
        P = P, moves = moves, outside = outside, logprior = logp, loglik = ll,
        index = index,
    )
end

end # module
