# Independent reference for the M2 tests (layer T2 of
# design note plan/testing-and-validation): complete enumeration of a bounded
# one-tree support, its prior, its integrated likelihood and the grow/prune
# transition kernel.
#
# Nothing here uses the package. Trees are nested tuples, rows are routed on
# the raw predictor values with the literal rule `x <= c`, legal rules are
# found by trying every variable and every cutpoint, and the prior of a tree
# is the full product over its nodes. The kernel is built from full-tree
# priors and likelihoods, not from local ratios, and its grow side and prune
# side are written out separately, so a comparison with the package's
# proposal traces checks the forward and the reverse expressions against
# independently derived values (the review's AGENTS.md, "Prune uses
# the exact reverse expression; compute it independently in tests").
#
# A tree is `nothing` (a leaf) or `(variable, cutpoint_index, left, right)`.
# A path is a tuple of `:l` and `:r` from the root. Every shape of tree is a
# different tuple type, so the functions take the tree unspecialized; without
# that each new shape would be compiled separately.

module TreeReference

struct Support
    X::Matrix{Float64}
    cuts::Vector{Vector{Float64}}
    alpha::Float64
    beta::Float64
    max_depth::Union{Nothing, Int}
    min_leaf_n::Int
    weights::Vector{Float64}
end

all_rows(s::Support) = collect(axes(s.X, 1))

goes_left(s::Support, i, v, k) = s.X[i, v] <= s.cuts[v][k]

# Every labelled (variable, cutpoint) rule that is legal for these rows at
# this depth, by brute force.
function legal(s::Support, rows, depth)
    rules = Tuple{Int, Int}[]
    (s.max_depth === nothing || depth < s.max_depth) || return rules
    for v in axes(s.X, 2)
        s.weights[v] > 0 || continue
        for k in eachindex(s.cuts[v])
            nleft = count(i -> goes_left(s, i, v, k), rows)
            nright = length(rows) - nleft
            (nleft >= s.min_leaf_n && nright >= s.min_leaf_n) && push!(rules, (v, k))
        end
    end
    return rules
end

split_rows(s::Support, rows, v, k) =
    ([i for i in rows if goes_left(s, i, v, k)], [i for i in rows if !goes_left(s, i, v, k)])

# p_u: the nominal probability when a legal rule exists, zero otherwise.
node_split(s::Support, rows, depth) =
    isempty(legal(s, rows, depth)) ? 0.0 : s.alpha / (1 + depth)^s.beta

# pi_u(v, k): variable by weight among those with a legal rule, then uniform
# over that variable's legal cutpoints.
function rule_mass(s::Support, rows, depth, v, k)
    rules = legal(s, rows, depth)
    (v, k) in rules || return 0.0
    variables = unique(first.(rules))
    return s.weights[v] / sum(s.weights[h] for h in variables) / count(==(v), first.(rules))
end

# Every tree of the support below a node with these rows, with its prior
# probability.
function enumerate_trees(s::Support, rows = all_rows(s), depth = 0)
    rules = legal(s, rows, depth)
    isempty(rules) && return Tuple{Any, Float64}[(nothing, 1.0)]
    p = node_split(s, rows, depth)
    out = Tuple{Any, Float64}[(nothing, 1 - p)]
    for (v, k) in rules
        left_rows, right_rows = split_rows(s, rows, v, k)
        mass = p * rule_mass(s, rows, depth, v, k)
        for (left, pl) in enumerate_trees(s, left_rows, depth + 1)
            for (right, pr) in enumerate_trees(s, right_rows, depth + 1)
                push!(out, ((v, k, left, right), mass * pl * pr))
            end
        end
    end
    return out
end

# The prior of one tree as the product over its nodes.
function tree_prior(s::Support, @nospecialize(tree), rows = all_rows(s), depth = 0)
    p = node_split(s, rows, depth)
    tree === nothing && return 1 - p
    v, k, left, right = tree
    left_rows, right_rows = split_rows(s, rows, v, k)
    return p * rule_mass(s, rows, depth, v, k) *
        tree_prior(s, left, left_rows, depth + 1) *
        tree_prior(s, right, right_rows, depth + 1)
end

# AGENTS.md, "Integrated leaf likelihood": the formula as printed.
function leaf_loglik(residuals, v, tau2)
    n = length(residuals)
    n == 0 && return 0.0
    s = sum(residuals)
    q = sum(abs2, residuals)
    return -n / 2 * log(2 * pi * v) - log1p(n * tau2 / v) / 2 -
        (q - tau2 * s^2 / (v + n * tau2)) / (2 * v)
end

function loglik(s::Support, @nospecialize(tree), r, v, tau2, rows = all_rows(s))
    tree === nothing && return leaf_loglik(r[rows], v, tau2)
    variable, k, left, right = tree
    left_rows, right_rows = split_rows(s, rows, variable, k)
    return loglik(s, left, r, v, tau2, left_rows) + loglik(s, right, r, v, tau2, right_rows)
end

# Same format as the package's `tree_key`, written independently.
key(@nospecialize(tree)) = tree === nothing ? "." :
    "(" * string(tree[1]) * ":" * string(tree[2]) * " " * key(tree[3]) *
    " " * key(tree[4]) * ")"

# Leaves that have a legal rule: (path, rows, depth).
function grow_sites(s::Support, @nospecialize(tree), rows = all_rows(s), depth = 0, path = ())
    if tree === nothing
        return isempty(legal(s, rows, depth)) ? Any[] : Any[(path, rows, depth)]
    end
    v, k, left, right = tree
    left_rows, right_rows = split_rows(s, rows, v, k)
    return vcat(
        grow_sites(s, left, left_rows, depth + 1, (path..., :l)),
        grow_sites(s, right, right_rows, depth + 1, (path..., :r))
    )
end

# Internal nodes whose two children are leaves.
function cherry_paths(@nospecialize(tree), path = ())
    tree === nothing && return Any[]
    _, _, left, right = tree
    (left === nothing && right === nothing) && return Any[path]
    return vcat(cherry_paths(left, (path..., :l)), cherry_paths(right, (path..., :r)))
end

function subtree(@nospecialize(tree), path)
    for step in path
        tree = step === :l ? tree[3] : tree[4]
    end
    return tree
end

function replace_at(@nospecialize(tree), path, @nospecialize(replacement))
    isempty(path) && return replacement
    v, k, left, right = tree
    rest = path[2:end]
    return path[1] === :l ? (v, k, replace_at(left, rest, replacement), right) :
        (v, k, left, replace_at(right, rest, replacement))
end

function move_probabilities(ngrow, nprune, grow_weight, prune_weight)
    g = ngrow > 0 ? grow_weight : 0.0
    p = nprune > 0 ? prune_weight : 0.0
    (g + p) == 0 && return (0.0, 0.0)
    return (g / (g + p), p / (g + p))
end

"""
The grow/prune Metropolis-Hastings kernel on an enumerated support.

Returns the transition matrix (the diagonal holds the rejection mass and the
whole mass of a state with no move) and, for every proposed move `i -> j`,
its forward and reverse proposal probabilities, log prior ratio, log
likelihood ratio and log acceptance ratio.
"""
function kernel(s::Support, trees, r, v, tau2; grow_weight = 0.5, prune_weight = 0.5)
    count = length(trees)
    index = Dict(key(tree) => i for (i, tree) in enumerate(trees))
    logp = [log(tree_prior(s, tree)) for tree in trees]
    ll = [loglik(s, tree, r, v, tau2) for tree in trees]
    P = zeros(count, count)
    moves = Dict{Tuple{Int, Int}, Any}()
    for (i, tree) in enumerate(trees)
        sites = grow_sites(s, tree)
        cherries = cherry_paths(tree)
        m_grow, m_prune = move_probabilities(
            length(sites), length(cherries),
            grow_weight, prune_weight
        )
        if m_grow == 0 && m_prune == 0
            P[i, i] = 1.0
            continue
        end

        # Grow side: q(T'|T) = m_g(T)/|G(T)| * pi_u(s); q(T|T') = m_p(T')/|P(T')|.
        for (path, rows, depth) in sites
            for (variable, k) in legal(s, rows, depth)
                proposed = replace_at(tree, path, (variable, k, nothing, nothing))
                j = index[key(proposed)]
                q_forward = m_grow / length(sites) * rule_mass(s, rows, depth, variable, k)
                cherries_to = cherry_paths(proposed)
                _, m_prune_to = move_probabilities(
                    length(grow_sites(s, proposed)),
                    length(cherries_to), grow_weight, prune_weight
                )
                q_reverse = m_prune_to / length(cherries_to)
                log_accept = ll[j] - ll[i] + logp[j] - logp[i] + log(q_reverse) -
                    log(q_forward)
                accept = min(1.0, exp(log_accept))
                P[i, j] += q_forward * accept
                P[i, i] += q_forward * (1 - accept)
                haskey(moves, (i, j)) && error("two proposals lead from $i to $j")
                moves[(i, j)] = (
                    move = :grow, path = path, variable = variable,
                    cutpoint = k, q_forward = q_forward, q_reverse = q_reverse,
                    log_prior_ratio = logp[j] - logp[i], loglik_delta = ll[j] - ll[i],
                    log_accept = log_accept, ngrow_from = length(sites),
                    nprune_from = length(cherries),
                )
            end
        end

        # Prune side: q(T'|T) = m_p(T)/|P(T)|;
        # q(T|T') = m_g(T')/|G(T')| * pi_u(s) with u a leaf of T'.
        for path in cherries
            variable, k, _, _ = subtree(tree, path)
            proposed = replace_at(tree, path, nothing)
            j = index[key(proposed)]
            q_forward = m_prune / length(cherries)
            sites_to = grow_sites(s, proposed)
            m_grow_to, _ = move_probabilities(
                length(sites_to),
                length(cherry_paths(proposed)), grow_weight, prune_weight
            )
            _, rows, depth = only(filter(site -> site[1] == path, sites_to))
            q_reverse = m_grow_to / length(sites_to) * rule_mass(s, rows, depth, variable, k)
            log_accept = ll[j] - ll[i] + logp[j] - logp[i] + log(q_reverse) - log(q_forward)
            accept = min(1.0, exp(log_accept))
            P[i, j] += q_forward * accept
            P[i, i] += q_forward * (1 - accept)
            haskey(moves, (i, j)) && error("two proposals lead from $i to $j")
            moves[(i, j)] = (
                move = :prune, path = path, variable = variable, cutpoint = k,
                q_forward = q_forward, q_reverse = q_reverse,
                log_prior_ratio = logp[j] - logp[i], loglik_delta = ll[j] - ll[i],
                log_accept = log_accept, ngrow_from = length(sites),
                nprune_from = length(cherries),
            )
        end
    end
    return (P = P, moves = moves, logprior = logp, loglik = ll, index = index)
end

# Posterior probabilities from log prior and log likelihood.
function posterior(logp, ll)
    weights = logp .+ ll
    top = maximum(weights)
    log_evidence = top + log(sum(exp.(weights .- top)))
    return (probabilities = exp.(weights .- log_evidence), log_evidence = log_evidence)
end

# Whether every state can reach every other along positive off-diagonal
# transitions.
function irreducible(P)
    count = size(P, 1)
    for start in 1:count
        seen = falses(count)
        seen[start] = true
        frontier = [start]
        while !isempty(frontier)
            i = pop!(frontier)
            for j in 1:count
                if !seen[j] && P[i, j] > 0
                    seen[j] = true
                    push!(frontier, j)
                end
            end
        end
        all(seen) || return false
    end
    return true
end

end # module
