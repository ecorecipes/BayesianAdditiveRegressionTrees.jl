# Grow and prune proposals for one tree, with every term of the
# Metropolis-Hastings ratio kept as a separate number.
#
# Written from lab/reviews/bart-review/AGENTS.md, section "Grow/prune
# Metropolis-Hastings (MH)". With `G(T)` the leaves that have a legal rule and
# `P(T)` the internal nodes whose two children are leaves, the move type is
# drawn with the weights renormalized over the types available in `T`:
#
#     m_g(T) = a_g [|G| > 0] / (a_g [|G| > 0] + a_p [|P| > 0]),   m_p likewise.
#
# Grow at leaf `u` with rule `s`, giving `T'` with children `L`, `R`:
#
#     q(T' | T) = m_g(T) / |G(T)| * q_rule(s | u, T),
#     q(T | T') = m_p(T') / |P(T')|,
#     p(T') / p(T) = p_u pi_u(s) (1 - p_L) (1 - p_R) / (1 - p_u),
#     log A = [l_L + l_R - l_u] + log p(T') - log p(T) + log q(T|T') - log q(T'|T).
#
# Prune is the exact reverse. Every count is taken in its own state: `|G|`,
# `|P|` and the move probabilities of `T'` are recomputed for `T'`, and a
# child that is forced terminal contributes `1 - p = 1`.
#
# Transactions. A proposal never touches the tree or the partition. It writes
# the rearranged rows of one node to the workspace's scratch buffer and
# records the move there; `commit!` copies them in and edits the tree, and
# `rollback!` only forgets the record. A rejection therefore leaves the tree,
# the index buffer and the cached statistics bit-identical with no undo work
# (lab/wiki/plan/performance.md, "Transactional proposals").

"""
    GrowPruneProposal(; grow_weight = 0.5, prune_weight = 0.5)
    GrowPruneProposal(config::TransitionConfig)

The weights `a_g` and `a_p` of the grow and prune move types, both positive.
They are renormalized over the move types available in the current tree
([`move_probabilities`](@ref)), so only their ratio matters, and only in a
tree where both moves are available. The rule of a grow is proposed from the
prior rule measure of the node (see [`TreePrior`](@ref)), normalized over the
variables eligible at the node.

The weights change the transition kernel, not the posterior target. The
second method takes them from a [`TransitionConfig`](@ref).

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> proposal = GrowPruneProposal(; grow_weight = 0.75, prune_weight = 0.25);

julia> proposal.grow_weight, proposal.prune_weight
(0.75, 0.25)

julia> GrowPruneProposal(; grow_weight = 0.0)
ERROR: ArgumentError: grow_weight must be positive, got 0.0
[...]
```
"""
struct GrowPruneProposal
    grow_weight::Float64
    prune_weight::Float64

    function GrowPruneProposal(; grow_weight = 0.5, prune_weight = 0.5)
        return new(_check_positive("grow_weight", grow_weight),
            _check_positive("prune_weight", prune_weight))
    end
end

GrowPruneProposal(config::TransitionConfig) = GrowPruneProposal(;
    grow_weight = config.grow_weight, prune_weight = config.prune_weight)

# (m_g, m_p) for a tree with `ngrow` growable leaves and `nprune` prunable
# nodes. Both are zero when no move exists; nothing is divided by zero.
@inline function _move_probabilities(ngrow::Int, nprune::Int, proposal::GrowPruneProposal)
    grow = ngrow > 0 ? proposal.grow_weight : 0.0
    prune = nprune > 0 ? proposal.prune_weight : 0.0
    total = grow + prune
    total > 0 || return (0.0, 0.0)
    return (grow / total, prune / total)
end

"""
    move_probabilities(state::TreeState, proposal::GrowPruneProposal)

Return `(grow = m_g, prune = m_p)`, the probabilities with which a grow or a
prune is attempted from the tree of `state`. A move type is available when it
has somewhere to act: grow when `state.ngrowable > 0`, prune when
`state.tree.ncherries > 0`. The weights of `proposal` are renormalized over
the available types, so a tree where only one type is available attempts it
with probability one, and a root that has a legal rule has `m_g = 1`. When
neither is available both are zero and the step is a self-loop.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> data = BARTData(reshape([0.0, 1.0, 2.0, 3.0], 4, 1), [1.0, 2.0, 4.0, 5.0]);

julia> proposal = GrowPruneProposal(; grow_weight = 0.75, prune_weight = 0.25);

julia> move_probabilities(TreeState(data, TreePrior()), proposal)
(grow = 1.0, prune = 0.0)

julia> tree = Tree();

julia> grow!(tree, 1, 1, 2);

julia> move_probabilities(TreeState(tree, data, TreePrior()), proposal)
(grow = 0.75, prune = 0.25)

julia> move_probabilities(TreeState(tree, data, TreePrior(; max_depth = 1)), proposal)
(grow = 0.0, prune = 1.0)
```
"""
function move_probabilities(state::TreeState, proposal::GrowPruneProposal)
    grow, prune = _move_probabilities(state.ngrowable, state.tree.ncherries, proposal)
    return (grow = grow, prune = prune)
end

# log q_rule(s | u, T): the proposal mass of a rule. This version proposes
# from the prior rule measure, so the value equals `_log_rule_prior`, but
# AGENTS.md asks for target mass and proposal mass to stay separate
# quantities even where they cancel: a different rule proposal changes this
# function and nothing else.
@inline _log_rule_proposal(::GrowPruneProposal, prior::TreePrior, variable::Integer,
    count::Integer, weight_sum::Float64) =
    -log(weight_sum / _variable_weight(prior, variable)) - log(count)

"""
    ProposalTrace

Every term of one proposed move, as returned by [`propose!`](@ref),
[`propose_grow!`](@ref), [`propose_prune!`](@ref) and
[`structure_step!`](@ref). `T` is the current tree and `T'` the proposed
one. All logarithms are natural and all fields are plain numbers.

# Fields

- `move`: `:grow`, `:prune`, or `:none` when no move is available (a
  self-loop; every other field is then zero, the counts excepted).
- `node`: the leaf that is grown or the cherry that is pruned, called `u`.
  `variable`, `cutpoint`: the rule added to or removed from `u`.
- `n_grow_from`, `n_prune_from`: `|G(T)|` and `|P(T)|`. `n_grow_to`,
  `n_prune_to`: `|G(T')|` and `|P(T')|`, each counted in its own tree.
- `log_move_forward`: log probability of the move type in `T`.
  `log_node_forward`: log probability of `u` among the eligible nodes of `T`.
  `log_rule_forward`: log proposal mass of the rule for a grow, zero for a
  prune. `log_q_forward`: their sum, `log q(T' | T)`.
- `log_move_reverse`, `log_node_reverse`, `log_rule_reverse`,
  `log_q_reverse`: the same for the reverse move from `T'`,
  `log q(T | T')`. For a prune the rule mass is in `log_rule_reverse`.
- The factors of the prior, always for `u` and its two children in the
  larger of the two trees: `log_split = log p_u`,
  `log_rule_prior = log π_u(rule)`, `log_left_terminal = log(1 - p_L)`,
  `log_right_terminal = log(1 - p_R)` (zero for a child that is forced
  terminal) and `log_node_terminal = log(1 - p_u)`.
- `log_prior_ratio = log p(T') - log p(T)`: for a grow,
  `log_split + log_rule_prior + log_left_terminal + log_right_terminal -
  log_node_terminal`; for a prune, the negative of that. Under
  `constraint_policy = :globally_conditioned_prior` ([`TreePrior`](@ref)) it
  is `-Inf` for a grow that would leave a child with fewer than `min_leaf_n`
  training rows: the proposed tree is outside the support, `log_accept` is
  `-Inf` and the move is always rejected. The five factors keep their
  values.
- `loglik_from`, `loglik_to`: the integrated log likelihood of the leaves the
  move replaces and of those it creates. `loglik_delta` is their difference.
- `log_accept = loglik_delta + log_prior_ratio + log_q_reverse -
  log_q_forward`, the log Metropolis-Hastings ratio `log A`. The move is
  accepted with probability `min(1, A)`.

The rule mass under the prior (`log_rule_prior`) and under the proposal
(`log_rule_forward` or `log_rule_reverse`) are separate fields. They are
equal while the rule is proposed from the prior, and then cancel in
`log_accept`. They differ under `variable_mass = :uniform_all_variables`:
the proposal draws the variable among those eligible at the node, the prior
gives it its share of all variables, and the difference stays in
`log_accept`.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> data = BARTData(reshape([0.0, 1.0, 2.0, 3.0], 4, 1), [1.0, 2.0, 4.0, 5.0]);

julia> prior = TreePrior(; alpha = 0.8, max_depth = 1);

julia> state = TreeState(data, prior);

julia> r = [-1.0, -0.5, 0.5, 1.0];

julia> refresh_leaf_stats!(state, r);

julia> trace = propose_grow!(state, ProposalWorkspace(data), data, prior,
           GrowPruneProposal(), r, 0.5, 0.25, 1, 1, 2);

julia> trace.move, trace.n_grow_from, trace.n_prune_to
(:grow, 1, 1)

julia> exp(trace.log_q_forward) ≈ 1 / 3, exp(trace.log_q_reverse) ≈ 1.0
(true, true)

julia> exp(trace.log_prior_ratio) ≈ (0.8 / 3) / (1 - 0.8)
true

julia> round(trace.log_accept; digits = 6)
2.367453
```
"""
struct ProposalTrace
    move::Symbol
    node::Int32
    variable::Int32
    cutpoint::Int32
    n_grow_from::Int
    n_prune_from::Int
    n_grow_to::Int
    n_prune_to::Int
    log_move_forward::Float64
    log_node_forward::Float64
    log_rule_forward::Float64
    log_q_forward::Float64
    log_move_reverse::Float64
    log_node_reverse::Float64
    log_rule_reverse::Float64
    log_q_reverse::Float64
    log_split::Float64
    log_rule_prior::Float64
    log_left_terminal::Float64
    log_right_terminal::Float64
    log_node_terminal::Float64
    log_prior_ratio::Float64
    loglik_from::Float64
    loglik_to::Float64
    loglik_delta::Float64
    log_accept::Float64
end

_self_loop_trace(ngrow::Int, nprune::Int) = ProposalTrace(:none, NO_NODE, NO_NODE, NO_NODE,
    ngrow, nprune, ngrow, nprune, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

const _PENDING_NONE = 0x00
const _PENDING_GROW = 0x01
const _PENDING_PRUNE = 0x02

"""
    ProposalWorkspace(data::BARTData)

The scratch buffers a proposal writes to, and the record of the proposal that
is pending. One workspace serves every tree of a chain in turn; use one per
chain, since it is not safe to share between threads.

It holds an index buffer of one entry per training row, three small buffers
for the enumeration of legal rules, and, between a proposal and its
[`commit!`](@ref) or [`rollback!`](@ref), the proposed rearrangement of one
node's rows with the statistics of the leaves the move would create. Creating
it is the only allocation the proposal functions need.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> data = BARTData(reshape([0.0, 1.0, 2.0, 3.0], 4, 1), [1.0, 2.0, 4.0, 5.0]);

julia> workspace = ProposalWorkspace(data)
ProposalWorkspace{Float64}(4 observations, 1 predictors, no proposal pending)
```
"""
mutable struct ProposalWorkspace{T<:AbstractFloat}
    scratch::Vector{Int32}
    legal_first::Vector{Int32}
    legal_count::Vector{Int32}
    hist::Vector{Int32}
    ncuts::Vector{Int32}
    pending::UInt8
    owner::Union{Nothing,TreeState{T}}
    node::Int32
    variable::Int32
    cutpoint::Int32
    nleft::Int
    left_splittable::Bool
    right_splittable::Bool
    left_stats::LeafSufficientStats{T}
    right_stats::LeafSufficientStats{T}
    node_stats::LeafSufficientStats{T}

    function ProposalWorkspace(data::BARTData{T}) where {T}
        n, p = size(data.bins)
        n <= typemax(Int32) || throw(ArgumentError(
            "the number of training rows must be at most $(typemax(Int32)), got $n"))
        empty = _empty_leaf_stats(T)
        return new{T}(zeros(Int32, n), zeros(Int32, p), zeros(Int32, p),
            _histogram_scratch(data), _grid_sizes(data), _PENDING_NONE, nothing, NO_NODE, NO_NODE, NO_NODE, 0,
            false, false, empty, empty, empty)
    end
end

function Base.show(io::IO, workspace::ProposalWorkspace{T}) where {T}
    pending = workspace.pending == _PENDING_GROW ? "a grow pending" :
              workspace.pending == _PENDING_PRUNE ? "a prune pending" : "no proposal pending"
    print(io, "ProposalWorkspace{", T, "}(", length(workspace.scratch), " observations, ",
        length(workspace.legal_first), " predictors, ", pending, ")")
    return nothing
end

@noinline _throw_workspace(n, p, rows, columns) = throw(ArgumentError(
    "the workspace was created for $n observations and $p predictors, but the data have " *
    "$rows and $columns"))
@noinline _throw_not_growable(node) = throw(ArgumentError(
    "node must be a leaf that has a legal rule, got $(repr(node))"))
@noinline _throw_illegal_rule(node, variable, cutpoint) = throw(ArgumentError(
    "the rule must be legal at node $(repr(node)), got variable = $(repr(variable)) and " *
    "cutpoint = $(repr(cutpoint))"))
@noinline _throw_nan_accept(move, node) = throw(NumericalStateError(
    "the log acceptance ratio of the $move proposal at node $node is NaN"))

@inline function _check_proposal_inputs(state::TreeState, workspace::ProposalWorkspace,
    bins::AbstractMatrix, r::AbstractVector)
    n, p = size(bins)
    (length(workspace.scratch) == n && length(workspace.legal_first) == p &&
     length(state.indices) == n) ||
        _throw_workspace(length(workspace.scratch), length(workspace.legal_first), n, p)
    length(r) == n || _throw_residual_length(n, length(r))
    return nothing
end

@inline function _clear_pending!(workspace::ProposalWorkspace)
    workspace.pending = _PENDING_NONE
    workspace.owner = nothing
    return workspace
end

# Assemble the trace from its separate terms. `sign` is +1 for a grow and -1
# for a prune: the prior factors are those of the larger tree in both cases.
@inline function _assemble_trace(move::Symbol, sign::Int, node::Int32, variable::Int32,
    cutpoint::Int32, counts::NTuple{4,Int}, forward::NTuple{3,Float64},
    reverse::NTuple{3,Float64}, prior_terms::NTuple{5,Float64}, loglik_from::Float64,
    loglik_to::Float64, in_support::Bool = true)
    log_q_forward = forward[1] + forward[2] + forward[3]
    log_q_reverse = reverse[1] + reverse[2] + reverse[3]
    log_split, log_rule, log_left, log_right, log_node = prior_terms
    # A proposed tree outside the support of the globally conditioned prior
    # has prior mass zero.
    log_prior_ratio = in_support ?
                      sign * (log_split + log_rule + log_left + log_right - log_node) : -Inf
    loglik_delta = loglik_to - loglik_from
    log_accept = loglik_delta + log_prior_ratio + log_q_reverse - log_q_forward
    isnan(log_accept) && _throw_nan_accept(move, node)
    return ProposalTrace(move, node, variable, cutpoint, counts[1], counts[2], counts[3],
        counts[4], forward[1], forward[2], forward[3], log_q_forward, reverse[1], reverse[2],
        reverse[3], log_q_reverse, log_split, log_rule, log_left, log_right, log_node,
        log_prior_ratio, loglik_from, loglik_to, loglik_delta, log_accept)
end

# log(1 - p) for a child at `depth` holding `count` training rows: zero when
# it is forced terminal.
@inline _log_terminal(prior::TreePrior, splittable::Bool, depth::Integer, count::Integer) =
    splittable ? log1p(-_node_split(prior, depth, count)) : 0.0

# The grow of leaf `node` with a rule that is legal there. The enumeration of
# the node is in the workspace: `legal_count[variable]` and `weight_sum`.
function _grow_trace!(state::TreeState{T}, workspace::ProposalWorkspace{T},
    bins::AbstractMatrix, prior::TreePrior, proposal::GrowPruneProposal,
    r::AbstractVector{T}, v::T, tau2::T, node::Int32, variable::Int32, cutpoint::Int32,
    weight_sum::Float64) where {T}
    tree = state.tree
    nlegal = Int(workspace.legal_count[variable])
    log_rule_prior = _log_rule_prior(prior, variable, nlegal,
        _prior_weight_sum(prior, workspace.ncuts, weight_sum))
    log_rule_proposal = _log_rule_proposal(proposal, prior, variable, nlegal, weight_sum)

    count = Int(state.count[node])
    scratch = workspace.scratch
    nleft = _split_into!(scratch, state.indices, Int(state.first[node]), count, bins,
        variable, cutpoint)
    left_rows = view(scratch, 1:nleft)
    right_rows = view(scratch, nleft+1:count)
    left_stats = _leaf_sufficient_stats(r, left_rows)
    right_stats = _leaf_sufficient_stats(r, right_rows)
    depth = Int(tree.depth[node])
    left_splittable, right_splittable = if prior.grid
        _grid_children_splittable(workspace.legal_first, workspace.legal_count, prior,
            depth + 1, variable, cutpoint)
    else
        (_has_legal_rule(bins, left_rows, prior, depth + 1, workspace.hist),
            _has_legal_rule(bins, right_rows, prior, depth + 1, workspace.hist))
    end
    # Under the globally conditioned prior a child may hold too few rows;
    # the proposed tree is then outside the support.
    in_support = !prior.grid ||
                 (nleft >= prior.min_leaf_n && count - nleft >= prior.min_leaf_n)

    # Counts in T, and in T' = T with `node` internal. In T' the node is a
    # cherry, and its parent, if it was one, no longer is.
    ngrow = state.ngrowable
    nprune = tree.ncherries
    ngrow_to = ngrow - 1 + left_splittable + right_splittable
    parent_was_cherry = tree.parent[node] != NO_NODE && _is_leaf(tree, _sibling(tree, node))
    nprune_to = nprune + 1 - parent_was_cherry
    grow_probability, _ = _move_probabilities(ngrow, nprune, proposal)
    _, prune_probability_to = _move_probabilities(ngrow_to, nprune_to, proposal)

    split = _node_split(prior, depth, count)
    loglik_from = Float64(leaf_log_marginal(state.stats[node], v, tau2))
    loglik_to = Float64(leaf_log_marginal(left_stats, v, tau2)) +
                Float64(leaf_log_marginal(right_stats, v, tau2))

    workspace.pending = _PENDING_GROW
    workspace.owner = state
    workspace.node = node
    workspace.variable = variable
    workspace.cutpoint = cutpoint
    workspace.nleft = nleft
    workspace.left_splittable = left_splittable
    workspace.right_splittable = right_splittable
    workspace.left_stats = left_stats
    workspace.right_stats = right_stats

    return _assemble_trace(:grow, 1, node, variable, cutpoint,
        (ngrow, nprune, ngrow_to, nprune_to),
        (log(grow_probability), -log(ngrow), log_rule_proposal),
        (log(prune_probability_to), -log(nprune_to), 0.0),
        (log(split), log_rule_prior,
            _log_terminal(prior, left_splittable, depth + 1, nleft),
            _log_terminal(prior, right_splittable, depth + 1, count - nleft),
            log1p(-split)),
        loglik_from, loglik_to, in_support)
end

# The prune of the cherry `node`: the exact reverse of the grow that would
# recreate it from T' = T with `node` a leaf.
function _prune_trace!(state::TreeState{T}, workspace::ProposalWorkspace{T},
    bins::AbstractMatrix, prior::TreePrior, proposal::GrowPruneProposal,
    r::AbstractVector{T}, v::T, tau2::T, node::Int32) where {T}
    tree = state.tree
    l, rgt = tree.left[node], tree.right[node]
    scratch = workspace.scratch
    count = _merge_into!(scratch, state.indices, Int(state.first[l]), Int(state.count[l]),
        Int(state.first[rgt]), Int(state.count[rgt]))
    rows = view(scratch, 1:count)
    node_stats = _leaf_sufficient_stats(r, rows)

    # The rule measure of `node` as a leaf of T', which the reverse grow
    # draws from and the prior of T contains.
    depth = Int(tree.depth[node])
    _, weight_sum = _enumerate_node!(workspace.legal_first, workspace.legal_count,
        workspace.hist, bins, workspace.ncuts, tree, node, rows, prior)
    variable = tree.variable[node]
    cutpoint = tree.cutpoint[node]
    nlegal = Int(workspace.legal_count[variable])
    first = Int(workspace.legal_first[variable])
    (nlegal > 0 && first <= cutpoint < first + nlegal) ||
        _throw_rule_node(node, variable, cutpoint)
    log_rule_prior = _log_rule_prior(prior, variable, nlegal,
        _prior_weight_sum(prior, workspace.ncuts, weight_sum))
    log_rule_proposal = _log_rule_proposal(proposal, prior, variable, nlegal, weight_sum)

    # Counts in T, and in T' = T with `node` a leaf. In T' the node is
    # growable (its rule is legal), and its parent is a cherry when the
    # node's sibling is a leaf.
    left_splittable = state.splittable[l]
    right_splittable = state.splittable[rgt]
    ngrow = state.ngrowable
    nprune = tree.ncherries
    ngrow_to = ngrow + 1 - left_splittable - right_splittable
    parent_becomes_cherry =
        tree.parent[node] != NO_NODE && _is_leaf(tree, _sibling(tree, node))
    nprune_to = nprune - 1 + parent_becomes_cherry
    _, prune_probability = _move_probabilities(ngrow, nprune, proposal)
    grow_probability_to, _ = _move_probabilities(ngrow_to, nprune_to, proposal)

    split = _node_split(prior, depth, count)
    loglik_from = Float64(leaf_log_marginal(state.stats[l], v, tau2)) +
                  Float64(leaf_log_marginal(state.stats[rgt], v, tau2))
    loglik_to = Float64(leaf_log_marginal(node_stats, v, tau2))

    workspace.pending = _PENDING_PRUNE
    workspace.owner = state
    workspace.node = node
    workspace.variable = variable
    workspace.cutpoint = cutpoint
    workspace.node_stats = node_stats

    return _assemble_trace(:prune, -1, node, variable, cutpoint,
        (ngrow, nprune, ngrow_to, nprune_to),
        (log(prune_probability), -log(nprune), 0.0),
        (log(grow_probability_to), -log(ngrow_to), log_rule_proposal),
        (log(split), log_rule_prior,
            _log_terminal(prior, left_splittable, depth + 1, state.count[l]),
            _log_terminal(prior, right_splittable, depth + 1, state.count[rgt]),
            log1p(-split)),
        loglik_from, loglik_to)
end

"""
    propose_grow!(state, workspace, data, prior, proposal, r, v, tau2,
                  node, variable, cutpoint) -> ProposalTrace

Propose growing the leaf `node` of `state` with the rule
`(variable, cutpoint)`, and return the [`ProposalTrace`](@ref) of that move:
the probability with which [`propose!`](@ref) would have proposed it, the
probability of the reverse prune, the prior ratio, the change in integrated
log likelihood at noise variance `v` and leaf variance `tau2`, and the log
acceptance ratio. Nothing is drawn; the move is given.

`node` must be a leaf with a legal rule and the rule must be legal there
([`legal_rules`](@ref)); anything else is an `ArgumentError`. `r` is the
residual vector the cached statistics of `state` were computed from
([`refresh_leaf_stats!`](@ref)).

The tree and the partition are not changed. The proposal is left pending in
`workspace`: [`commit!`](@ref) applies it and [`rollback!`](@ref) discards
it. A new proposal replaces a pending one.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> data = BARTData(reshape([0.0, 1.0, 2.0, 3.0], 4, 1), [1.0, 2.0, 4.0, 5.0]);

julia> prior = TreePrior(; alpha = 0.8, max_depth = 1);

julia> state = TreeState(data, prior);

julia> workspace = ProposalWorkspace(data);

julia> r = [-1.0, -0.5, 0.5, 1.0];

julia> refresh_leaf_stats!(state, r);

julia> trace = propose_grow!(state, workspace, data, prior, GrowPruneProposal(), r,
           0.5, 0.25, 1, 1, 1);

julia> round(trace.loglik_delta; digits = 6), round(trace.log_accept; digits = 6)
(0.421762, 1.808056)

julia> tree_key(state.tree)     # still the root: the proposal is pending
"."

julia> commit!(state, workspace);

julia> tree_key(state.tree)
"(1:1 . .)"
```
"""
function propose_grow!(state::TreeState{T}, workspace::ProposalWorkspace{T},
    data::BARTData{T}, prior::TreePrior, proposal::GrowPruneProposal, r::AbstractVector{T},
    v::Real, tau2::Real, node::Integer, variable::Integer, cutpoint::Integer) where {T}
    bins = data.bins
    _check_proposal_inputs(state, workspace, bins, r)
    _clear_pending!(workspace)
    tree = state.tree
    (_in_use(tree, node) && _is_leaf(tree, node) && state.splittable[node]) ||
        _throw_not_growable(node)
    (1 <= variable <= size(bins, 2)) || _throw_illegal_rule(node, variable, cutpoint)
    _, weight_sum = _enumerate_node!(workspace.legal_first, workspace.legal_count,
        workspace.hist, bins, workspace.ncuts, tree, node, _node_rows(state, node), prior)
    nlegal = Int(workspace.legal_count[variable])
    first = Int(workspace.legal_first[variable])
    (nlegal > 0 && first <= cutpoint < first + nlegal) ||
        _throw_illegal_rule(node, variable, cutpoint)
    return _grow_trace!(state, workspace, bins, prior, proposal, r, T(v), T(tau2),
        Int32(node), Int32(variable), Int32(cutpoint), weight_sum)
end

"""
    propose_prune!(state, workspace, data, prior, proposal, r, v, tau2, node)
        -> ProposalTrace

Propose pruning `node` of `state`, an internal node whose two children are
leaves, and return the [`ProposalTrace`](@ref) of that move. It is the exact
reverse of the grow that would recreate the node: the forward probability is
that of choosing the prune move and this node, the reverse probability is
that of choosing the grow move, this leaf and the rule being removed in the
pruned tree, and the prior ratio is the reciprocal of the grow's. Every count
is taken in the tree it belongs to.

The arguments are those of [`propose_grow!`](@ref). The tree is not changed;
the proposal is left pending in `workspace`.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> data = BARTData(reshape([0.0, 1.0, 2.0, 3.0], 4, 1), [1.0, 2.0, 4.0, 5.0]);

julia> prior = TreePrior(; alpha = 0.8, max_depth = 1);

julia> tree = Tree();

julia> grow!(tree, 1, 1, 1);

julia> state = TreeState(tree, data, prior);

julia> r = [-1.0, -0.5, 0.5, 1.0];

julia> refresh_leaf_stats!(state, r);

julia> trace = propose_prune!(state, ProposalWorkspace(data), data, prior,
           GrowPruneProposal(), r, 0.5, 0.25, 1);

julia> exp(trace.log_q_forward) ≈ 1.0, exp(trace.log_q_reverse) ≈ 1 / 3
(true, true)

julia> round(trace.log_accept; digits = 6)     # the negative of the grow's
-1.808056
```
"""
function propose_prune!(state::TreeState{T}, workspace::ProposalWorkspace{T},
    data::BARTData{T}, prior::TreePrior, proposal::GrowPruneProposal, r::AbstractVector{T},
    v::Real, tau2::Real, node::Integer) where {T}
    bins = data.bins
    _check_proposal_inputs(state, workspace, bins, r)
    _clear_pending!(workspace)
    tree = state.tree
    (_in_use(tree, node) && _is_cherry(tree, node)) || _throw_not_cherry(node)
    return _prune_trace!(state, workspace, bins, prior, proposal, r, T(v), T(tau2),
        Int32(node))
end

# The `target`-th node, in id order, that is a growable leaf (`cherry` false)
# or a cherry (`cherry` true).
function _select_node(state::TreeState, target::Int, cherry::Bool)
    tree = state.tree
    seen = 0
    for node in _node_ids(tree)
        tree.used[node] || continue
        eligible = cherry ? _is_cherry(tree, node) :
                   (_is_leaf(tree, node) && state.splittable[node])
        eligible || continue
        seen += 1
        seen == target && return node
    end
    error("invalid tree state: fewer eligible nodes than the cached count")
end

"""
    propose!(rng, state, workspace, data, prior, proposal, r, v, tau2) -> ProposalTrace

Draw one grow or prune proposal for the tree of `state` and return its
[`ProposalTrace`](@ref). The move type is drawn with
[`move_probabilities`](@ref). A grow picks one of the `state.ngrowable`
leaves that have a legal rule uniformly, then a rule from the rule measure
of that leaf: a variable among those with a legal rule in proportion to its
weight, then one of its legal cutpoints uniformly. A prune picks one of the
`state.tree.ncherries` prunable nodes uniformly.

Every proposal is a legal move; nothing is redrawn until valid. When neither
move is available (the root has no legal rule) the trace has
`move == :none`, no random number is used and nothing is left pending.

The tree is not changed: the proposal is pending in `workspace` until
[`commit!`](@ref) or [`rollback!`](@ref). After the workspace has been
created the call allocates nothing. `r`, `v` and `tau2` are as in
[`propose_grow!`](@ref).

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees, Random

julia> data = BARTData(reshape([0.0, 1.0, 2.0, 3.0], 4, 1), [1.0, 2.0, 4.0, 5.0]);

julia> prior = TreePrior();

julia> state = TreeState(data, prior);

julia> workspace = ProposalWorkspace(data);

julia> r = [-1.0, -0.5, 0.5, 1.0];

julia> refresh_leaf_stats!(state, r);

julia> trace = propose!(Xoshiro(1), state, workspace, data, prior, GrowPruneProposal(),
           r, 0.5, 0.25);

julia> trace.move, trace.node, exp(trace.log_q_forward) ≈ 1 / 3
(:grow, 1, true)

julia> constant = BARTData(ones(4, 1), [1.0, 2.0, 4.0, 5.0]);

julia> trace = propose!(Xoshiro(1), TreeState(constant, prior), ProposalWorkspace(constant),
           constant, prior, GrowPruneProposal(), r, 0.5, 0.25);

julia> trace.move
:none
```
"""
function propose!(rng::AbstractRNG, state::TreeState{T}, workspace::ProposalWorkspace{T},
    data::BARTData{T}, prior::TreePrior, proposal::GrowPruneProposal, r::AbstractVector{T},
    v::Real, tau2::Real) where {T}
    bins = data.bins
    _check_proposal_inputs(state, workspace, bins, r)
    _clear_pending!(workspace)
    tree = state.tree
    ngrow = state.ngrowable
    nprune = tree.ncherries
    grow_probability, prune_probability = _move_probabilities(ngrow, nprune, proposal)
    # AGENTS.md: "If neither exists, perform a self-loop".
    (grow_probability > 0 || prune_probability > 0) || return _self_loop_trace(ngrow, nprune)
    # The move type is random only when both types are available.
    grow = prune_probability == 0 || (grow_probability > 0 && rand(rng) < grow_probability)
    if grow
        node = _select_node(state, rand(rng, 1:ngrow), false)
        nvariables, weight_sum = _enumerate_node!(workspace.legal_first,
            workspace.legal_count, workspace.hist, bins, workspace.ncuts, tree, node,
            _node_rows(state, node), prior)
        variable, cutpoint = _draw_rule(rng, prior, workspace.legal_first,
            workspace.legal_count, nvariables, weight_sum)
        return _grow_trace!(state, workspace, bins, prior, proposal, r, T(v), T(tau2), node,
            variable, cutpoint, weight_sum)
    end
    node = _select_node(state, rand(rng, 1:nprune), true)
    return _prune_trace!(state, workspace, bins, prior, proposal, r, T(v), T(tau2), node)
end

@noinline _throw_no_pending() = throw(ArgumentError(
    "a proposal must be pending in the workspace, got a workspace with none"))
@noinline _throw_other_owner() = throw(ArgumentError(
    "the pending proposal must have been made for this tree state, got a proposal made " *
    "for a different one"))

"""
    commit!(state::TreeState, workspace::ProposalWorkspace) -> state

Apply the proposal pending in `workspace` to `state`: copy the rearranged
rows of the node into the index buffer, edit the tree, and store the range,
the statistics and the legal-rule flag of each new leaf and the updated
count of growable leaves. New leaves have value zero. Afterwards nothing is
pending.

It is an `ArgumentError` to call it with no proposal pending, or with a
proposal that was made for a different state. Nothing is allocated while the
tree has spare capacity (see [`TreeState`](@ref)).

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> data = BARTData(reshape([0.0, 1.0, 2.0, 3.0], 4, 1), [1.0, 2.0, 4.0, 5.0]);

julia> prior = TreePrior();

julia> state = TreeState(data, prior);

julia> workspace = ProposalWorkspace(data);

julia> r = [-1.0, -0.5, 0.5, 1.0];

julia> refresh_leaf_stats!(state, r);

julia> propose_grow!(state, workspace, data, prior, GrowPruneProposal(), r, 0.5, 0.25,
           1, 1, 2);

julia> commit!(state, workspace);

julia> tree_key(state.tree), state.stats[2].sum, state.stats[3].sum
("(1:2 . .)", -1.5, 1.5)

julia> commit!(state, workspace)
ERROR: ArgumentError: a proposal must be pending in the workspace, got a workspace with none
[...]
```
"""
function commit!(state::TreeState{T}, workspace::ProposalWorkspace{T}) where {T}
    workspace.pending == _PENDING_NONE && _throw_no_pending()
    workspace.owner === state || _throw_other_owner()
    if workspace.pending == _PENDING_GROW
        _apply_grow!(state, workspace.node, workspace.variable, workspace.cutpoint,
            workspace.scratch, workspace.nleft, workspace.left_splittable,
            workspace.right_splittable, workspace.left_stats, workspace.right_stats)
    else
        _apply_prune!(state, workspace.node, workspace.scratch, workspace.node_stats)
    end
    _clear_pending!(workspace)
    return state
end

"""
    rollback!(state::TreeState, workspace::ProposalWorkspace) -> state

Discard the proposal pending in `workspace`. A proposal writes only to the
workspace, so there is nothing to undo: the tree, the index buffer and the
cached statistics of `state` are exactly as they were before the proposal,
bit for bit. Calling it with nothing pending is allowed and does nothing; a
proposal made for a different state is an `ArgumentError`.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> data = BARTData(reshape([0.0, 1.0, 2.0, 3.0], 4, 1), [1.0, 2.0, 4.0, 5.0]);

julia> prior = TreePrior();

julia> state = TreeState(data, prior);

julia> workspace = ProposalWorkspace(data);

julia> r = [-1.0, -0.5, 0.5, 1.0];

julia> refresh_leaf_stats!(state, r);

julia> propose_grow!(state, workspace, data, prior, GrowPruneProposal(), r, 0.5, 0.25,
           1, 1, 2);

julia> workspace
ProposalWorkspace{Float64}(4 observations, 1 predictors, a grow pending)

julia> rollback!(state, workspace);

julia> tree_key(state.tree), workspace
(".", ProposalWorkspace{Float64}(4 observations, 1 predictors, no proposal pending))
```
"""
function rollback!(state::TreeState{T}, workspace::ProposalWorkspace{T}) where {T}
    (workspace.pending == _PENDING_NONE || workspace.owner === state) || _throw_other_owner()
    _clear_pending!(workspace)
    return state
end

"""
    structure_step!(rng, state, workspace, data, prior, proposal, r, v, tau2)
        -> (trace::ProposalTrace, accepted::Bool)

Perform one Metropolis-Hastings update of the structure of one tree at fixed
noise variance `v` and leaf variance `tau2`, with the leaf values integrated
out: draw a proposal with [`propose!`](@ref), accept it when
`log(U) < min(0, trace.log_accept)` for a uniform `U`, and
[`commit!`](@ref) or [`rollback!`](@ref) accordingly. The kernel leaves the
posterior of the tree given `r`, `v` and `tau2` invariant and satisfies
detailed balance with respect to it.

When no move is available the step is a self-loop: the trace has
`move == :none`, `accepted` is `false` and no random number is used. The
uniform `U` is drawn for every real proposal, including those with
`log_accept >= 0`.

`r` holds the residuals the tree is fitted to, one per training row, and
`state` must hold their statistics ([`refresh_leaf_stats!`](@ref)). Leaf
values are not drawn here; after the step the statistics of every leaf are
in `state.stats`, current for `r`, ready for [`draw_leaf_mean`](@ref). After
warm-up, and while the tree has spare capacity, the call allocates nothing.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees, Random

julia> data = BARTData(reshape([0.0, 1.0, 2.0, 3.0], 4, 1), [1.0, 2.0, 4.0, 5.0]);

julia> prior = TreePrior(; alpha = 0.8, max_depth = 1);

julia> state = TreeState(data, prior);

julia> workspace = ProposalWorkspace(data);

julia> r = [-1.0, -0.5, 0.5, 1.0];

julia> refresh_leaf_stats!(state, r);

julia> trace, accepted = structure_step!(Xoshiro(1), state, workspace, data, prior,
           GrowPruneProposal(), r, 0.5, 0.25);

julia> trace.move, accepted, trace.log_accept > 0     # every grow from this root is accepted
(:grow, true, true)

julia> state.tree.nleaves, validate_state(state, data, prior, r)
(2, true)
```
"""
function structure_step!(rng::AbstractRNG, state::TreeState{T},
    workspace::ProposalWorkspace{T}, data::BARTData{T}, prior::TreePrior,
    proposal::GrowPruneProposal, r::AbstractVector{T}, v::Real, tau2::Real) where {T}
    trace = propose!(rng, state, workspace, data, prior, proposal, r, v, tau2)
    trace.move === :none && return (trace, false)
    # AGENTS.md: accept when log U < min(0, log A).
    accepted = log(rand(rng)) < min(0.0, trace.log_accept)
    if accepted
        commit!(state, workspace)
    else
        rollback!(state, workspace)
    end
    return (trace, accepted)
end
