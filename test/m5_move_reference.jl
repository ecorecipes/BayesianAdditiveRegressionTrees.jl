# Independent reference for the M5 change and swap moves: the full
# four-move Metropolis-Hastings kernel (grow, prune, change, swap) on an
# enumerated one-tree support, for the default prior (tree_reference.jl) and
# the globally conditioned prior (grid_tree_reference.jl).
#
# Nothing here uses the package. Every proposed tree is built by tree
# surgery on the nested-tuple trees of tree_reference.jl, its prior is the
# full product over its nodes (zero outside the support), and every reverse
# probability is computed by enumerating the moves of the proposed tree and
# collecting those that lead back, never from the forward move. In
# particular the swap's multiplicity (two candidates lead to the same tree
# when both children are swapped) is found by brute force over all
# candidates, not from the rule the package uses.
#
# The proposal distributions are those of design note specs/change-swap-moves:
# change picks an internal node uniformly and a rule from the proposal rule
# measure of that node (the measure normalized over the variables eligible
# there); swap picks an internal node other than the root uniformly.

module MoveReference

using ..TreeReference
using ..GridTreeReference

# A policy adapter: how to enumerate the support, the mass of a tree, the
# grow sites and the proposal rule measure at a node, for one of the two
# references.
struct Policy
    grid::Bool
    native::Union{Nothing, TreeReference.Support}
    conditioned::Union{Nothing, GridTreeReference.Support}
end

native_policy(s::TreeReference.Support) = Policy(false, s, nothing)
grid_policy(s::GridTreeReference.Support) =
    Policy(
    true, TreeReference.Support(
        s.X, s.cuts, s.alpha, s.beta, s.max_depth,
        s.min_leaf_n, s.weights
    ), s
)

routing(p::Policy) = p.native

function enumerate_support(p::Policy)
    p.grid && return GridTreeReference.enumerate_trees(p.conditioned)
    return TreeReference.enumerate_trees(p.native)
end

# log of the (possibly unnormalized) prior mass; -Inf outside the support.
function logmass(p::Policy, @nospecialize(tree))
    mass = p.grid ? GridTreeReference.tree_mass(p.conditioned, tree) :
        TreeReference.tree_prior(p.native, tree)
    return mass > 0 ? log(mass) : -Inf
end

# The rows and the path of rule steps that reach the node at `lr`.
function node_context(p::Policy, @nospecialize(tree), lr)
    s = routing(p)
    rows = TreeReference.all_rows(s)
    steps = Any[]
    node = tree
    for step in lr
        v, k, left, right = node
        left_rows, right_rows = TreeReference.split_rows(s, rows, v, k)
        if step === :l
            rows = left_rows
            push!(steps, (v, k, true))
            node = left
        else
            rows = right_rows
            push!(steps, (v, k, false))
            node = right
        end
    end
    return (rows = rows, steps = steps, depth = length(lr))
end

# The rules a grow or a change draws from at a node, with their proposal
# masses: variable by weight among the eligible variables, then a cutpoint
# uniformly.
function proposal_rules(p::Policy, context)
    if p.grid
        rules = GridTreeReference.eligible(p.conditioned, context.steps)
        return [
            (rule, GridTreeReference.rule_proposal(p.conditioned, context.steps, rule...))
                for rule in rules
        ]
    end
    s = p.native
    rules = TreeReference.legal(s, context.rows, context.depth)
    return [
        (rule, TreeReference.rule_mass(s, context.rows, context.depth, rule...))
            for rule in rules
    ]
end

ngrow(p::Policy, @nospecialize(tree)) = p.grid ?
    length(GridTreeReference.grow_sites(p.conditioned, tree)) :
    length(TreeReference.grow_sites(p.native, tree))

function internal_paths(@nospecialize(tree), lr = ())
    tree === nothing && return Any[]
    _, _, left, right = tree
    return vcat(Any[lr], internal_paths(left, (lr..., :l)), internal_paths(right, (lr..., :r)))
end

function move_probabilities(ng, np, ni, w)
    g = ng > 0 ? w[1] : 0.0
    q = np > 0 ? w[2] : 0.0
    c = ni > 0 ? w[3] : 0.0
    s = ni > 1 ? w[4] : 0.0
    total = g + q + c + s
    total == 0 && return (0.0, 0.0, 0.0, 0.0)
    return (g / total, q / total, c / total, s / total)
end

function probabilities_of(p::Policy, @nospecialize(tree), w)
    return move_probabilities(
        ngrow(p, tree), length(TreeReference.cherry_paths(tree)),
        length(internal_paths(tree)), w
    )
end

with_rule(@nospecialize(tree), lr, rule) = begin
    node = TreeReference.subtree(tree, lr)
    TreeReference.replace_at(tree, lr, (rule[1], rule[2], node[3], node[4]))
end

rule_at(@nospecialize(tree), lr) = (
    TreeReference.subtree(tree, lr)[1],
    TreeReference.subtree(tree, lr)[2],
)

# The tree a swap candidate (an internal non-root node at `lr`) produces.
function swap_result(@nospecialize(tree), lr)
    parent_lr = lr[1:(end - 1)]
    sibling_lr = (parent_lr..., lr[end] === :l ? :r : :l)
    rp = rule_at(tree, parent_lr)
    rx = rule_at(tree, lr)
    sibling = TreeReference.subtree(tree, sibling_lr)
    result = with_rule(tree, parent_lr, rx)
    result = with_rule(result, lr, rp)
    if sibling !== nothing && rule_at(tree, sibling_lr) == rx
        result = with_rule(result, sibling_lr, rp)
    end
    return result
end

swap_candidates(@nospecialize(tree)) = filter(lr -> !isempty(lr), internal_paths(tree))

"""
The four-move kernel on the enumerated support `trees`. `w` is the tuple of
move weights (grow, prune, change, swap). Returns the transition matrix, the
moves `(i, j, kind)` with their forward and reverse proposal probabilities
and log acceptance ratios, the proposal mass from each state that is
rejected because it leaves the support, and the log masses and log
likelihoods.
"""
function kernel(p::Policy, trees, r, v, tau2, w)
    s = routing(p)
    nstates = length(trees)
    index = Dict(TreeReference.key(tree) => i for (i, tree) in enumerate(trees))
    logp = [logmass(p, tree) for tree in trees]
    ll = [TreeReference.loglik(s, tree, r, v, tau2) for tree in trees]
    P = zeros(nstates, nstates)
    outside = zeros(nstates)
    proposed = zeros(nstates)
    moves = Dict{Tuple{Int, Int, Symbol}, Any}()
    function add!(i, proposed_tree, q_forward, q_reverse_of, kind)
        proposed[i] += q_forward
        key = TreeReference.key(proposed_tree)
        if !haskey(index, key)
            logmass(p, proposed_tree) == -Inf || error("a tree of positive mass is missing")
            outside[i] += q_forward
            P[i, i] += q_forward
            return
        end
        j = index[key]
        if j == i
            P[i, i] += q_forward
            return
        end
        q_reverse = q_reverse_of(trees[j])
        log_accept = ll[j] - ll[i] + logp[j] - logp[i] + log(q_reverse) - log(q_forward)
        accept = min(1.0, exp(log_accept))
        P[i, j] += q_forward * accept
        P[i, i] += q_forward * (1 - accept)
        haskey(moves, (i, j, kind)) && error("two $kind proposals lead from $i to $j")
        moves[(i, j, kind)] = (
            q_forward = q_forward, q_reverse = q_reverse,
            log_prior_ratio = logp[j] - logp[i], loglik_delta = ll[j] - ll[i],
            log_accept = log_accept,
        )
        return
    end
    for (i, tree) in enumerate(trees)
        mg, mp, mc, ms = probabilities_of(p, tree, w)
        if mg == 0 && mp == 0 && mc == 0 && ms == 0
            P[i, i] = 1.0
            proposed[i] = 1.0
            continue
        end
        # Grow: every growable leaf, every rule of its proposal measure. The
        # reverse is a prune of that node in the grown tree.
        sites = p.grid ? [
                (lr, node_context(p, tree, lr))
                for (lr, _) in GridTreeReference.grow_sites(p.conditioned, tree)
            ] :
            [
                (lr, node_context(p, tree, lr))
                for (lr, _, _) in TreeReference.grow_sites(s, tree)
            ]
        for (lr, context) in sites, (rule, mass) in proposal_rules(p, context)
            grown = TreeReference.replace_at(tree, lr, (rule[1], rule[2], nothing, nothing))
            add!(
                i, grown, mg / length(sites) * mass, function (to)
                    _, mp_to, _, _ = probabilities_of(p, to, w)
                    return mp_to / length(TreeReference.cherry_paths(to))
                end, :grow
            )
        end
        # Prune: every cherry; the reverse is the grow of that leaf with the
        # removed rule.
        cherries = TreeReference.cherry_paths(tree)
        for lr in cherries
            rule = rule_at(tree, lr)
            pruned = TreeReference.replace_at(tree, lr, nothing)
            add!(
                i, pruned, mp / length(cherries), function (to)
                    mg_to, _, _, _ = probabilities_of(p, to, w)
                    sites_to = p.grid ? length(GridTreeReference.grow_sites(p.conditioned, to)) :
                        length(TreeReference.grow_sites(s, to))
                    masses = Dict(proposal_rules(p, node_context(p, to, lr)))
                    return mg_to / sites_to * masses[rule]
                end, :prune
            )
        end
        # Change: every internal node, every rule of its proposal measure,
        # including its own (a self-loop). The reverse is the change of the
        # same node back, with the measure taken in the proposed tree.
        internal = mc > 0 ? internal_paths(tree) : Any[]
        for lr in internal
            old = rule_at(tree, lr)
            for (rule, mass) in proposal_rules(p, node_context(p, tree, lr))
                changed = with_rule(tree, lr, rule)
                add!(
                    i, changed, mc / length(internal) * mass, function (to)
                        _, _, mc_to, _ = probabilities_of(p, to, w)
                        masses = Dict(proposal_rules(p, node_context(p, to, lr)))
                        return mc_to / length(internal_paths(to)) * get(masses, old, 0.0)
                    end, :change
                )
            end
        end
        # Swap: every candidate; candidates with the same result are one
        # move, whose probability is the sum over them. The reverse sums the
        # candidates of the proposed tree that lead back.
        candidates = ms > 0 ? swap_candidates(tree) : Any[]
        results = Dict{String, Any}()
        for lr in candidates
            result = swap_result(tree, lr)
            key = TreeReference.key(result)
            entry = get(results, key, (tree = result, count = 0))
            results[key] = (tree = result, count = entry.count + 1)
        end
        here = TreeReference.key(tree)
        for (_, entry) in results
            add!(
                i, entry.tree, ms * entry.count / length(candidates), function (to)
                    _, _, _, ms_to = probabilities_of(p, to, w)
                    back = count(
                        lr -> TreeReference.key(swap_result(to, lr)) == here,
                        swap_candidates(to)
                    )
                    return ms_to * back / length(swap_candidates(to))
                end, :swap
            )
        end
    end
    return (
        P = P, moves = moves, outside = outside, proposed = proposed, logprior = logp,
        loglik = ll, index = index,
    )
end

end # module
