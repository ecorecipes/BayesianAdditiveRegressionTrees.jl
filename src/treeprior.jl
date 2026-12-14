# The tree prior evaluated on a tree and data: the split probability of a
# node, the mass of a rule, the full log prior and prior simulation. The type
# `TreePrior` and the nominal split probability are in priors.jl.
#
# Written from the review's AGENTS.md, section "Tree prior, rule
# measure and legal support":
#
#     p(T | X) = prod_{u internal} p_u pi_u(rule_u)  prod_{u leaf} (1 - p_u),
#
# with `p_u = p_split(depth(u))` when `u` has a legal rule and 0 otherwise.
# This is the local legal-rule prior with forced terminal nodes. It is not
# the prior obtained by drawing an unconstrained tree and conditioning on
# legality.

@noinline _throw_rule_node(node, variable, cutpoint) = error(
    "invalid tree state: the rule ($variable, $cutpoint) of node $node is not a legal " *
        "rule of that node"
)

# log pi_u(v, c) for a legal rule: variable `v` with probability
# `w_v / sum of the weights of V_u`, then one of its `count` legal cutpoints
# uniformly. Not `1 / (number of legal pairs)`.
@inline function _log_rule_prior(
        prior::TreePrior, variable::Integer, count::Integer,
        weight_sum::Float64
    )
    lw = prior.log_weights
    lw === nothing && return log(1.0 / weight_sum) - log(count)
    return (lw[variable] - weight_sum) - log(count)
end
# `weight_sum` is the denominator of the variable mass: the weight of the
# variables eligible at the node, or of every variable that has a cutpoint
# under `variable_mass = :uniform_all_variables` (`_prior_weight_sum`). With
# unequal weights it is the logarithm of that sum (`_weight_total`).

"""
    node_split_probability(state::TreeState, prior::TreePrior, node) -> Float64

Return `p_u`, the prior probability that `node` is internal:
[`split_probability`](@ref) at its depth when it has at least one legal rule,
and zero when it has none or sits at the maximum depth. A leaf contributes
`1 - p_u` to the prior of the tree, so a forced terminal node contributes
one, not the nominal probability of its depth. Under the alternative
policies of [`TreePrior`](@ref) "legal" reads "eligible", and the small-node
factor, when set, is applied.

`prior` must be the prior `state` was built with.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> data = BARTData(reshape([0.0, 1.0, 2.0, 3.0], 4, 1), [1.0, 2.0, 4.0, 5.0]);

julia> prior = TreePrior(; alpha = 0.8, max_depth = 1);

julia> tree = Tree();

julia> grow!(tree, 1, 1, 2);

julia> state = TreeState(tree, data, prior);

julia> node_split_probability(state, prior, 1), node_split_probability(state, prior, 2)
(0.8, 0.0)

julia> split_probability(prior, 1)     # nominal value at depth 1, not used at the limit
0.2
```
"""
function node_split_probability(state::TreeState, prior::TreePrior, node::Integer)
    _in_use(state.tree, node) || _throw_state_node(node)
    return state.splittable[node] ?
        _node_split(prior, state.tree.depth[node], state.count[node]) : 0.0
end

"""
    rule_log_prior(state::TreeState, data::BARTData, prior::TreePrior, node,
                   variable, cutpoint) -> Float64

Return `log π_u(variable, cutpoint)`, the log prior mass of a rule at `node`
given that the node splits: `log(w_v / Σ w_h) - log(K_uv)`, the sum running
over the variables with a legal rule at the node and `K_uv` being the number
of legal cutpoints of `variable` (see [`TreePrior`](@ref)). A rule that is
not legal at the node has mass zero and the result is `-Inf`.

The masses of the legal rules of a node sum to one. The mass is that of a
uniform draw over all legal `(variable, cutpoint)` pairs only when every
eligible variable has the same weight and the same number of legal
cutpoints.

Under `constraint_policy = :globally_conditioned_prior` the eligible rules are
those of that policy, and with `variable_mass = :uniform_all_variables` the
masses of a node can sum to less than one ([`TreePrior`](@ref)).

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = [0.0 1.0; 1.0 1.0; 2.0 3.0; 3.0 3.0];

julia> data = BARTData(X, [1.0, 2.0, 4.0, 5.0]);

julia> prior = TreePrior();

julia> state = TreeState(data, prior);

julia> exp(rule_log_prior(state, data, prior, 1, 1, 2)) ≈ 1 / 2 / 3
true

julia> exp(rule_log_prior(state, data, prior, 1, 2, 1)) ≈ 1 / 2 / 1
true

julia> rule_log_prior(state, data, prior, 1, 2, 2)
-Inf
```
"""
function rule_log_prior(
        state::TreeState, data::BARTData, prior::TreePrior, node::Integer,
        variable::Integer, cutpoint::Integer
    )
    _in_use(state.tree, node) || _throw_state_node(node)
    p = size(data.bins, 2)
    _check_prior_weights(prior, p)
    (1 <= variable <= p) || throw(
        ArgumentError(
            "variable must be a predictor index in 1:$p, got $(repr(variable))"
        )
    )
    legal_first = zeros(Int32, p)
    legal_count = zeros(Int32, p)
    ncuts = _grid_sizes(data)
    _, weight_sum = _enumerate_node!(
        legal_first, legal_count, _histogram_scratch(data),
        data.bins, ncuts, state.tree, node, _node_rows(state, node), prior
    )
    count = Int(legal_count[variable])
    first = Int(legal_first[variable])
    (count > 0 && first <= cutpoint < first + count) || return -Inf
    return _log_rule_prior(prior, variable, count, _prior_weight_sum(prior, ncuts, weight_sum))
end

"""
    logprior(state::TreeState, data::BARTData, prior::TreePrior) -> Float64
    logprior(tree::Tree, data::BARTData, prior::TreePrior) -> Float64

Return the log prior probability of a tree given the training design,

```math
\\log p(T \\mid X) = \\sum_{u\\ \\mathrm{internal}} \\bigl[\\log p_u + \\log \\pi_u(\\mathrm{rule}_u)\\bigr]
  + \\sum_{u\\ \\mathrm{leaf}} \\log(1 - p_u),
```

with `p_u` from [`node_split_probability`](@ref) and `π_u` from
[`rule_log_prior`](@ref). Leaf values are not part of it. The prior is
normalized: its sum over every tree in the support is one. A tree outside
the support, with an internal node whose rule is not legal there (too few
rows in a child, a variable of weight zero, or a depth at or beyond
`max_depth`), has probability zero and the result is `-Inf`.

The second method builds the [`TreeState`](@ref) first, routing every
training row.

Under `constraint_policy = :globally_conditioned_prior` the result is the
logarithm of an unnormalized mass: the product above with the eligible rules
of that policy, for a tree whose leaves each hold at least `min_leaf_n`
training rows (or the root-only tree), and `-Inf` for any other tree. The
normalizing constant, the probability of that event under the grid prior, is
not computed; it cancels in every ratio the sampler uses.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> data = BARTData(reshape([0.0, 1.0, 2.0, 3.0], 4, 1), [1.0, 2.0, 4.0, 5.0]);

julia> prior = TreePrior(; alpha = 0.8, max_depth = 1);

julia> exp(logprior(Tree(), data, prior)) ≈ 1 - 0.8
true

julia> tree = Tree();

julia> grow!(tree, 1, 1, 2);

julia> exp(logprior(tree, data, prior)) ≈ 0.8 / 3     # children are forced terminal
true

julia> grow!(tree, 2, 1, 1);

julia> logprior(tree, data, prior)                    # deeper than max_depth
-Inf
```
"""
function logprior(state::TreeState, data::BARTData, prior::TreePrior)
    p = size(data.bins, 2)
    _check_prior_weights(prior, p)
    return _logprior!(
        zeros(Int32, p), zeros(Int32, p), _histogram_scratch(data), state,
        data.bins, prior, _grid_sizes(data)
    )
end

logprior(tree::Tree, data::BARTData, prior::TreePrior) =
    logprior(TreeState(tree, data, prior), data, prior)

function _logprior!(
        legal_first::Vector{Int32}, legal_count::Vector{Int32},
        hist::Vector{Int32}, state::TreeState, bins::AbstractMatrix, prior::TreePrior,
        ncuts::Vector{Int32}
    )
    tree = state.tree
    # The globally conditioned prior is zero outside its support.
    _in_support(state, prior) || return -Inf
    total = 0.0
    for node in _node_ids(tree)
        tree.used[node] || continue
        depth = tree.depth[node]
        split = _node_split(prior, depth, state.count[node])
        if _is_leaf(tree, node)
            # A forced terminal node contributes log(1) = 0.
            state.splittable[node] && (total += log1p(-split))
            continue
        end
        state.splittable[node] || return -Inf
        _, weight_sum = _enumerate_node!(
            legal_first, legal_count, hist, bins, ncuts, tree,
            node, _node_rows(state, node), prior
        )
        variable = tree.variable[node]
        count = Int(legal_count[variable])
        first = Int(legal_first[variable])
        (count > 0 && first <= tree.cutpoint[node] < first + count) || return -Inf
        total += log(split) + _log_rule_prior(
            prior, variable, count,
            _prior_weight_sum(prior, ncuts, weight_sum)
        )
    end
    return total
end

# Draw a rule from pi_u given the enumeration of the node in `legal_first`
# and `legal_count`: a variable of `V_u` in proportion to its weight, then one
# of its legal cutpoints uniformly. With equal weights the variable is drawn
# as an integer, which is exactly uniform; otherwise by inversion over the
# normalized weights `exp(log w_v - weight_sum)` in variable order, with the
# last eligible variable absorbing the rounding of the cumulative sum.
function _draw_rule(
        rng::AbstractRNG, prior::TreePrior, legal_first::Vector{Int32},
        legal_count::Vector{Int32}, nvariables::Int, weight_sum::Float64
    )
    variable = _draw_variable(rng, prior, legal_count, nvariables, weight_sum)
    return (variable, _draw_cutpoint(rng, legal_first, legal_count, variable))
end

# The two halves of `_draw_rule`: the variable needs only which counts are
# positive; the cutpoint needs the range of the variable drawn, which the
# lazy enumeration computes in between (partitions.jl).
function _draw_variable(
        rng::AbstractRNG, prior::TreePrior, legal_count::Vector{Int32},
        nvariables::Int, weight_sum::Float64
    )
    variable = 0
    lw = prior.log_weights
    if lw === nothing
        target = rand(rng, 1:nvariables)
        seen = 0
        for v in eachindex(legal_count)
            legal_count[v] > 0 || continue
            seen += 1
            variable = v
            seen == target && break
        end
    else
        target = rand(rng)
        cumulative = 0.0
        for v in eachindex(legal_count)
            legal_count[v] > 0 || continue
            cumulative += exp(lw[v] - weight_sum)
            variable = v
            cumulative > target && break
        end
    end
    return Int32(variable)
end

@inline function _draw_cutpoint(
        rng::AbstractRNG, legal_first::Vector{Int32},
        legal_count::Vector{Int32}, variable::Integer
    )
    cutpoint = Int(legal_first[variable]) + rand(rng, 0:(Int(legal_count[variable]) - 1))
    return Int32(cutpoint)
end

"""
    draw_tree(rng, data::BARTData, prior::TreePrior; capacity = nothing) -> TreeState

Draw a tree from the prior given the training design, and return it as a
[`TreeState`](@ref). Starting from the root, a node that has a legal rule
splits with [`split_probability`](@ref) at its depth; its rule is a draw from
the rule measure (a variable of those with a legal rule, in proportion to its
weight, then one of that variable's legal cutpoints uniformly); and the two
children are treated the same way. A node with no legal rule stays a leaf.
The probability of each tree is `exp(logprior(tree, data, prior))`.

Leaf values are left at zero: they are not part of the tree prior. `capacity`
is passed to `TreeState`.

Only the default `constraint_policy = :local_legal_rule_prior` is supported.
The globally conditioned prior is not a product of local draws, and asking
for a draw from it raises `NotImplementedError`.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees, Random

julia> data = BARTData(reshape([0.0, 1.0, 2.0, 3.0], 4, 1), [1.0, 2.0, 4.0, 5.0]);

julia> prior = TreePrior(; max_depth = 0);

julia> state = draw_tree(Xoshiro(1), data, prior);

julia> tree_key(state.tree)     # max_depth = 0 allows the root only
"."

julia> state = draw_tree(Xoshiro(1), data, TreePrior());

julia> validate_state(state, data, TreePrior()) && isfinite(logprior(state, data, TreePrior()))
true
```
"""
function draw_tree(
        rng::AbstractRNG, data::BARTData{T}, prior::TreePrior;
        capacity = nothing
    ) where {T}
    prior.grid && throw(
        NotImplementedError(
            "constraint_policy of draw_tree",
            repr(prior.constraint_policy), ":local_legal_rule_prior"
        )
    )
    state = TreeState(data, prior; capacity = capacity)
    tree = state.tree
    bins = data.bins
    p = size(bins, 2)
    legal_first = zeros(Int32, p)
    legal_count = zeros(Int32, p)
    hist = _histogram_scratch(data)
    scratch = Vector{Int32}(undef, length(state.indices))
    empty = _empty_leaf_stats(T)
    stack = Int32[ROOT_NODE]
    while !isempty(stack)
        node = pop!(stack)
        state.splittable[node] || continue
        depth = Int(tree.depth[node])
        rand(rng) < split_probability(prior, depth) || continue
        nvariables, weight_sum = _enumerate_legal!(
            legal_first, legal_count, hist, bins,
            _node_rows(state, node), prior, depth
        )
        variable, cutpoint = _draw_rule(
            rng, prior, legal_first, legal_count, nvariables,
            weight_sum
        )
        count = Int(state.count[node])
        nleft = _split_into!(
            scratch, state.indices, Int(state.first[node]), count, bins,
            variable, cutpoint
        )
        left_splittable =
            _has_legal_rule(bins, view(scratch, 1:nleft), prior, depth + 1, hist)
        right_splittable =
            _has_legal_rule(bins, view(scratch, (nleft + 1):count), prior, depth + 1, hist)
        l, r = _apply_grow!(
            state, node, variable, cutpoint, scratch, nleft,
            left_splittable, right_splittable, empty, empty
        )
        push!(stack, r)
        push!(stack, l)
    end
    return state
end
