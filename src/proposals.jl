# Grow, prune, change and swap proposals for one tree, with every term of the
# Metropolis-Hastings ratio kept as a separate number.
#
# Grow and prune are written from the review's AGENTS.md, section
# "Grow/prune Metropolis-Hastings (MH)". With `G(T)` the leaves that have a
# legal rule and `P(T)` the internal nodes whose two children are leaves, the
# move type is drawn with the weights renormalized over the types available
# in `T`:
#
#     m_g(T) = a_g [|G| > 0] / (a_g [|G| > 0] + a_p [|P| > 0] + ...),   and likewise.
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
# Change and swap (Chipman, George and McCulloch 1998, section 3.1) are
# derived in design note specs/change-swap-moves. Both keep the shape of the
# tree and change the rules of some internal nodes, which moves training rows
# between the leaves below them. The legal rules (default policy) or the
# eligible rules (globally conditioned prior) of every node below the changed
# one can therefore change, and with them its rule mass, its split
# probability and whether it is forced terminal; a rule below may stop being
# legal, and a leaf may lose its rows. The prior ratio is therefore not a
# local factor: it is the ratio of the prior factors of every node of the
# affected subtree, both computed in full, and a proposed tree outside the
# support has prior mass zero and is rejected.
#
#   change: an internal node `u` uniformly from the `|I(T)|` internal nodes,
#           a rule `s'` from the proposal rule measure of `u` (which is the
#           same in T and T': it depends on the rows or the ancestors of
#           `u` only). q(T'|T) = m_c(T) / |I| * q_rule(s'|u),
#           q(T|T') = m_c(T') / |I| * q_rule(s|u).
#   swap:   an internal non-root node `x` uniformly from the `|I(T)| - 1`
#           candidates; its parent `p` takes its rule and it takes the
#           parent's. When the sibling `y` of `x` is internal with the same
#           rule as `x`, both children take the parent's rule. q(T'|T) =
#           m_s(T) * k(T -> T') / (|I| - 1), with `k` the number of
#           candidates that lead from T to T' (2 when both children are
#           swapped, since either may be drawn), and the same in reverse.
#
# `m_c` and `m_s` are the renormalized move probabilities of the change and
# swap types. Change is available when the tree has an internal node, swap
# when it has two. `|I|` is the same in T and T', but the number of growable
# leaves, and with it every renormalized move probability, is not.
#
# Transactions. A proposal never touches the tree or the partition. It writes
# the rearranged rows of one node to the workspace's scratch buffer and
# records the move there; `commit!` copies them in and edits the tree, and
# `rollback!` only forgets the record. A rejection therefore leaves the tree,
# the index buffer and the cached statistics bit-identical with no undo work
# (design note plan/performance, "Transactional proposals").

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
second method takes them from a [`TransitionConfig`](@ref). A kernel with
change and swap moves as well is a [`MoveProposal`](@ref); a
`GrowPruneProposal` behaves exactly as a `MoveProposal` with zero change and
swap weights.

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
        return new(
            _check_positive("grow_weight", grow_weight),
            _check_positive("prune_weight", prune_weight)
        )
    end
end

GrowPruneProposal(config::TransitionConfig) = GrowPruneProposal(;
    grow_weight = config.grow_weight, prune_weight = config.prune_weight
)

"""
    MoveProposal(; grow_weight = 0.5, prune_weight = 0.5, change_weight = 0.0,
                 swap_weight = 0.0)
    MoveProposal(config::TransitionConfig)
    MoveProposal(proposal::GrowPruneProposal)

The weights of the four move types of the local Metropolis-Hastings tree
kernel: grow and prune, which must be positive, and change and swap, which
may be zero (that type is then never proposed). In each tree the weights are
renormalized over the types available there ([`move_probabilities`](@ref)):
grow when a leaf has a legal rule, prune when a node has two leaf children,
change when the tree has an internal node and swap when it has two.

- *Change*: an internal node is chosen uniformly and given a new rule drawn
  from its rule measure (which may return its current rule).
- *Swap*: an internal node other than the root is chosen uniformly and
  exchanges its rule with its parent's; when its sibling is internal with
  the same rule, both children take the parent's rule.

Both keep the shape of the tree and move training rows between the leaves
below the changed node. Their acceptance ratios include the full change of
the prior over that subtree, so they are exact for every tree prior of
[`TreePrior`](@ref), including rules that the cutpoint grid allows but that
would leave a leaf with too few rows (such a proposal is rejected).
The weights change the transition kernel, not the posterior target.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> proposal = MoveProposal(; change_weight = 0.4, swap_weight = 0.1);

julia> proposal.grow_weight, proposal.change_weight, proposal.swap_weight
(0.5, 0.4, 0.1)

julia> MoveProposal(GrowPruneProposal()).change_weight
0.0

julia> MoveProposal(; change_weight = -1.0)
ERROR: ArgumentError: change_weight must be nonnegative, got -1.0
[...]
```
"""
struct MoveProposal
    grow_weight::Float64
    prune_weight::Float64
    change_weight::Float64
    swap_weight::Float64

    function MoveProposal(;
            grow_weight = 0.5, prune_weight = 0.5, change_weight = 0.0,
            swap_weight = 0.0
        )
        return new(
            _check_positive("grow_weight", grow_weight),
            _check_positive("prune_weight", prune_weight),
            _check_nonnegative("change_weight", change_weight),
            _check_nonnegative("swap_weight", swap_weight)
        )
    end
end

MoveProposal(config::TransitionConfig) = MoveProposal(;
    grow_weight = config.grow_weight,
    prune_weight = config.prune_weight, change_weight = config.change_weight,
    swap_weight = config.swap_weight
)
MoveProposal(proposal::GrowPruneProposal) = MoveProposal(;
    grow_weight = proposal.grow_weight, prune_weight = proposal.prune_weight
)

function Base.show(io::IO, proposal::MoveProposal)
    print(
        io, "MoveProposal(grow_weight = ", proposal.grow_weight, ", prune_weight = ",
        proposal.prune_weight, ", change_weight = ", proposal.change_weight,
        ", swap_weight = ", proposal.swap_weight, ")"
    )
    return nothing
end

const _AnyProposal = Union{GrowPruneProposal, MoveProposal}

@inline _weights(p::GrowPruneProposal) = (p.grow_weight, p.prune_weight, 0.0, 0.0)
@inline _weights(p::MoveProposal) =
    (p.grow_weight, p.prune_weight, p.change_weight, p.swap_weight)

# (m_g, m_p) for a tree with `ngrow` growable leaves and `nprune` prunable
# nodes, for the grow and prune kernel. Both are zero when no move exists;
# nothing is divided by zero.
@inline function _move_probabilities(ngrow::Int, nprune::Int, proposal::GrowPruneProposal)
    grow = ngrow > 0 ? proposal.grow_weight : 0.0
    prune = nprune > 0 ? proposal.prune_weight : 0.0
    total = grow + prune
    total > 0 || return (0.0, 0.0)
    return (grow / total, prune / total)
end

# (m_g, m_p, m_c, m_s) for a tree with `ngrow` growable leaves, `nprune`
# prunable nodes and `ninternal` internal nodes. With zero change and swap
# weights the first two are bit for bit those of `_move_probabilities`: the
# total is `(grow + prune) + 0.0 + 0.0`.
@inline function _move_probabilities4(
        ngrow::Int, nprune::Int, ninternal::Int,
        proposal::_AnyProposal
    )
    gw, pw, cw, sw = _weights(proposal)
    grow = ngrow > 0 ? gw : 0.0
    prune = nprune > 0 ? pw : 0.0
    change = ninternal > 0 ? cw : 0.0
    swap = ninternal > 1 ? sw : 0.0
    total = grow + prune + change + swap
    total > 0 || return (0.0, 0.0, 0.0, 0.0)
    return (grow / total, prune / total, change / total, swap / total)
end

"""
    move_probabilities(state::TreeState, proposal::GrowPruneProposal)
    move_probabilities(state::TreeState, proposal::MoveProposal)

Return the probabilities with which each move type is attempted from the tree
of `state`: `(grow = m_g, prune = m_p)` for a `GrowPruneProposal`, and
`(grow, prune, change, swap)` for a [`MoveProposal`](@ref). A move type is
available when it has somewhere to act: grow when `state.ngrowable > 0`,
prune when `state.tree.ncherries > 0`, change when the tree has an internal
node and swap when it has two. The weights of `proposal` are renormalized
over the available types, so a tree where only one type is available
attempts it with probability one, and a root that has a legal rule has
`m_g = 1`. When none is available every probability is zero and the step is
a self-loop.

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

julia> move_probabilities(TreeState(tree, data, TreePrior()),
           MoveProposal(; grow_weight = 0.25, prune_weight = 0.25, change_weight = 0.5,
           swap_weight = 0.5))     # one internal node: no swap
(grow = 0.25, prune = 0.25, change = 0.5, swap = 0.0)
```
"""
function move_probabilities(state::TreeState, proposal::GrowPruneProposal)
    grow, prune = _move_probabilities(state.ngrowable, state.tree.ncherries, proposal)
    return (grow = grow, prune = prune)
end

function move_probabilities(state::TreeState, proposal::MoveProposal)
    grow, prune, change, swap = _move_probabilities4(
        state.ngrowable, state.tree.ncherries,
        state.tree.nleaves - 1, proposal
    )
    return (grow = grow, prune = prune, change = change, swap = swap)
end

# log q_rule(s | u, T): the proposal mass of a rule. This version proposes
# from the prior rule measure normalized over the variables eligible at the
# node, so the value equals `_log_rule_prior` except under the all-variables
# mass, but AGENTS.md asks for target mass and proposal mass to stay separate
# quantities even where they cancel: a different rule proposal changes this
# function and nothing else. `weight_sum` is in the form of `_weight_total`.
@inline function _log_rule_proposal(
        ::_AnyProposal, prior::TreePrior, variable::Integer,
        count::Integer, weight_sum::Float64
    )
    lw = prior.log_weights
    lw === nothing && return -log(weight_sum / 1.0) - log(count)
    return -(weight_sum - lw[variable]) - log(count)
end

"""
    ProposalTrace

Every term of one proposed move, as returned by [`propose!`](@ref),
[`propose_grow!`](@ref), [`propose_prune!`](@ref), [`propose_change!`](@ref),
[`propose_swap!`](@ref) and [`structure_step!`](@ref). `T` is the current
tree and `T'` the proposed one. All logarithms are natural and all fields
are plain numbers.

# Fields

- `move`: `:grow`, `:prune`, `:change`, `:swap`, or `:none` when no move is
  available (a self-loop; every other field is then zero, the counts
  excepted).
- `node`: the leaf that is grown, the cherry that is pruned, the node whose
  rule is changed, or the parent of a swap; called `u`. `partner`: for a
  swap, the child that was drawn; otherwise 0.
- `variable`, `cutpoint`: the rule added to or removed from `u` for a grow or
  a prune, and the rule of `u` in `T` for a change or a swap.
  `variable_to`, `cutpoint_to`: the rule of `u` in `T'` (the added rule for
  a grow, zero for a prune).
- `n_grow_from`, `n_prune_from`, `n_change_from`, `n_swap_from`: `|G(T)|`,
  `|P(T)|`, the number of internal nodes and the number of internal nodes
  other than the root, the candidates of the four move types in `T`. The
  `_to` fields are the same counts in `T'`, each counted in its own tree.
- `log_move_forward`: log probability of the move type in `T`.
  `log_node_forward`: log probability of choosing `u` (for a swap, of
  choosing any candidate that leads to `T'`). `log_rule_forward`: log
  proposal mass of the new rule for a grow or a change, zero for a prune or a
  swap. `log_q_forward`: their sum, `log q(T' | T)`.
- `log_move_reverse`, `log_node_reverse`, `log_rule_reverse`,
  `log_q_reverse`: the same for the reverse move from `T'`,
  `log q(T | T')`. For a prune the rule mass is in `log_rule_reverse`, and
  for a change it is the mass of the old rule.
- For a grow or a prune, the factors of the prior, always for `u` and its
  two children in the larger of the two trees: `log_split = log p_u`,
  `log_rule_prior = log π_u(rule)`, `log_left_terminal = log(1 - p_L)`,
  `log_right_terminal = log(1 - p_R)` (zero for a child that is forced
  terminal) and `log_node_terminal = log(1 - p_u)`. Zero for a change or a
  swap.
- `log_subtree_prior_from`, `log_subtree_prior_to`: the sum of the log prior
  factors of the nodes of the subtree of `u`, in `T` and in `T'`; the
  factors of every other node are the same in both trees. For a change or a
  swap this is the whole prior term: every rule mass, split probability and
  forced-terminal status below `u` is recomputed in `T'`. It is `-Inf` in
  `T'` when `T'` is outside the support of the prior (a rule below `u` no
  longer legal, or, under the globally conditioned prior, a leaf with too few
  training rows).
- `log_prior_ratio = log p(T') - log p(T)`: for a grow,
  `log_split + log_rule_prior + log_left_terminal + log_right_terminal -
  log_node_terminal`; for a prune, the negative of that; for a change or a
  swap, `log_subtree_prior_to - log_subtree_prior_from`. Under
  `constraint_policy = :globally_conditioned_prior` ([`TreePrior`](@ref)) it
  is `-Inf` for a proposed tree with a leaf of fewer than `min_leaf_n`
  training rows: the proposed tree is outside the support, `log_accept` is
  `-Inf` and the move is always rejected.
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
    partner::Int32
    variable::Int32
    cutpoint::Int32
    variable_to::Int32
    cutpoint_to::Int32
    n_grow_from::Int
    n_prune_from::Int
    n_change_from::Int
    n_swap_from::Int
    n_grow_to::Int
    n_prune_to::Int
    n_change_to::Int
    n_swap_to::Int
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
    log_subtree_prior_from::Float64
    log_subtree_prior_to::Float64
    log_prior_ratio::Float64
    loglik_from::Float64
    loglik_to::Float64
    loglik_delta::Float64
    log_accept::Float64
end

@inline _swap_candidates(ninternal::Int) = max(ninternal - 1, 0)

function _self_loop_trace(ngrow::Int, nprune::Int, ninternal::Int)
    nswap = _swap_candidates(ninternal)
    return ProposalTrace(
        :none, NO_NODE, NO_NODE, NO_NODE, NO_NODE, NO_NODE, NO_NODE,
        ngrow, nprune, ninternal, nswap, ngrow, nprune, ninternal, nswap,
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0
    )
end

const _PENDING_NONE = 0x00
const _PENDING_GROW = 0x01
const _PENDING_PRUNE = 0x02
const _PENDING_CHANGE = 0x03
const _PENDING_SWAP = 0x04

# Per-node buffers are reserved for this many nodes at first and enlarged
# when a tree has more (`_ensure_node_capacity!`).
const _INITIAL_NODE_CAPACITY = 63

"""
    ProposalWorkspace(data::BARTData; weights = nothing)

The scratch buffers a proposal writes to, and the record of the proposal that
is pending. One workspace serves every tree of a chain in turn; use one per
chain, since it is not safe to share between threads.

It holds two index buffers of one entry per training row, three small
buffers for the enumeration of legal rules, per-node buffers for the
proposed rules, ranges and statistics of a change or a swap, and, between a
proposal and its [`commit!`](@ref) or [`rollback!`](@ref), the record of the
proposed move. Creating it is the only allocation the proposal functions
need, apart from enlarging the per-node buffers the first time a tree has
more than 63 nodes.

`weights` are known precision weights of the training rows (observation `i`
has noise variance `v / weights[i]`); every leaf statistic a proposal
computes then uses them. The default is unit weights. The weights are
copied; the vector `workspace.weights` may be overwritten in place (all
positive and finite, one per row) to change them, and an empty vector means
unit weights.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> data = BARTData(reshape([0.0, 1.0, 2.0, 3.0], 4, 1), [1.0, 2.0, 4.0, 5.0]);

julia> workspace = ProposalWorkspace(data)
ProposalWorkspace{Float64}(4 observations, 1 predictors, no proposal pending)
```
"""
mutable struct ProposalWorkspace{T <: AbstractFloat}
    scratch::Vector{Int32}
    scratch2::Vector{Int32}
    legal_first::Vector{Int32}
    legal_count::Vector{Int32}
    hist::Vector{Int32}
    ncuts::Vector{Int32}
    weights::Vector{T}
    pending::UInt8
    owner::Union{Nothing, TreeState{T}}
    node::Int32
    variable::Int32
    cutpoint::Int32
    nleft::Int
    left_splittable::Bool
    right_splittable::Bool
    left_stats::LeafSufficientStats{T}
    right_stats::LeafSufficientStats{T}
    node_stats::LeafSufficientStats{T}
    # Change and swap: the rules, ranges, flags and statistics of every node
    # in the proposed tree (read for the nodes of the affected subtree, and
    # for the rules of their ancestors), and the growable-leaf count of T'.
    proposed_variable::Vector{Int32}
    proposed_cutpoint::Vector{Int32}
    proposed_first::Vector{Int32}
    proposed_count::Vector{Int32}
    proposed_splittable::Vector{Bool}
    proposed_stats::Vector{LeafSufficientStats{T}}
    ngrow_to::Int
    # Within-chain threading (`row_block`, src/rowthreads.jl); off unless a
    # sampler sets it.
    rowpar::_RowParallel{T}

    function ProposalWorkspace(data::BARTData{T}; weights = nothing) where {T}
        n, p = size(data.bins)
        n <= typemax(Int32) || throw(
            ArgumentError(
                "the number of training rows must be at most $(typemax(Int32)), got $n"
            )
        )
        empty = _empty_leaf_stats(T)
        w = weights === nothing ? T[] : _check_precision_weights(T, weights, n)
        cap = _INITIAL_NODE_CAPACITY
        return new{T}(
            zeros(Int32, n), zeros(Int32, n), zeros(Int32, p), zeros(Int32, p),
            _histogram_scratch(data), _grid_sizes(data), w, _PENDING_NONE, nothing, NO_NODE,
            NO_NODE, NO_NODE, 0, false, false, empty, empty, empty, zeros(Int32, cap),
            zeros(Int32, cap), zeros(Int32, cap), zeros(Int32, cap), fill(false, cap),
            fill(empty, cap), 0, _RowParallel{T}()
        )
    end
end

function Base.show(io::IO, workspace::ProposalWorkspace{T}) where {T}
    pending = workspace.pending == _PENDING_GROW ? "a grow pending" :
        workspace.pending == _PENDING_PRUNE ? "a prune pending" :
        workspace.pending == _PENDING_CHANGE ? "a change pending" :
        workspace.pending == _PENDING_SWAP ? "a swap pending" : "no proposal pending"
    print(
        io, "ProposalWorkspace{", T, "}(", length(workspace.scratch), " observations, ",
        length(workspace.legal_first), " predictors, ", pending, ")"
    )
    return nothing
end

@noinline _throw_workspace(n, p, rows, columns) = throw(
    ArgumentError(
        "the workspace was created for $n observations and $p predictors, but the data have " *
            "$rows and $columns"
    )
)
@noinline _throw_not_growable(node) = throw(
    ArgumentError(
        "node must be a leaf that has a legal rule, got $(repr(node))"
    )
)
@noinline _throw_illegal_rule(node, variable, cutpoint) = throw(
    ArgumentError(
        "the rule must be legal at node $(repr(node)), got variable = $(repr(variable)) and " *
            "cutpoint = $(repr(cutpoint))"
    )
)
@noinline _throw_not_internal(node) = throw(
    ArgumentError(
        "node must be an internal node, got $(repr(node))"
    )
)
@noinline _throw_not_swappable(node) = throw(
    ArgumentError(
        "node must be an internal node whose parent is internal (any internal node but the " *
            "root), got $(repr(node))"
    )
)
@noinline _throw_nan_accept(move, node) = throw(
    NumericalStateError(
        "the log acceptance ratio of the $move proposal at node $node is NaN"
    )
)

@inline function _check_proposal_inputs(
        state::TreeState, workspace::ProposalWorkspace,
        bins::AbstractMatrix, r::AbstractVector
    )
    n, p = size(bins)
    (
        length(workspace.scratch) == n && length(workspace.legal_first) == p &&
            length(state.indices) == n
    ) ||
        _throw_workspace(length(workspace.scratch), length(workspace.legal_first), n, p)
    length(r) == n || _throw_residual_length(n, length(r))
    (isempty(workspace.weights) || length(workspace.weights) == n) ||
        _throw_residual_length(n, length(workspace.weights))
    return nothing
end

@inline function _clear_pending!(workspace::ProposalWorkspace)
    workspace.pending = _PENDING_NONE
    workspace.owner = nothing
    return workspace
end

# Assemble the trace of a grow or a prune from its separate terms. `sign` is
# +1 for a grow and -1 for a prune: the prior factors are those of the
# larger tree in both cases. `counts` are (|G|, |P|, |I|) in T and in T'.
@inline function _assemble_trace(
        move::Symbol, sign::Int, node::Int32, variable::Int32,
        cutpoint::Int32, counts::NTuple{6, Int}, forward::NTuple{3, Float64},
        reverse::NTuple{3, Float64}, prior_terms::NTuple{5, Float64}, loglik_from::Float64,
        loglik_to::Float64, in_support::Bool = true
    )
    log_q_forward = forward[1] + forward[2] + forward[3]
    log_q_reverse = reverse[1] + reverse[2] + reverse[3]
    log_split, log_rule, log_left, log_right, log_node = prior_terms
    # A proposed tree outside the support of the globally conditioned prior
    # has prior mass zero.
    log_prior_ratio = in_support ?
        sign * (log_split + log_rule + log_left + log_right - log_node) : -Inf
    internal_terms = log_split + log_rule + log_left + log_right
    subtree_from = sign > 0 ? log_node : internal_terms
    subtree_to = sign > 0 ? (in_support ? internal_terms : -Inf) : log_node
    loglik_delta = loglik_to - loglik_from
    log_accept = loglik_delta + log_prior_ratio + log_q_reverse - log_q_forward
    isnan(log_accept) && _throw_nan_accept(move, node)
    ngrow, nprune, ninternal, ngrow_to, nprune_to, ninternal_to = counts
    return ProposalTrace(
        move, node, NO_NODE, variable, cutpoint,
        sign > 0 ? variable : NO_NODE, sign > 0 ? cutpoint : NO_NODE,
        ngrow, nprune, ninternal, _swap_candidates(ninternal),
        ngrow_to, nprune_to, ninternal_to, _swap_candidates(ninternal_to),
        forward[1], forward[2], forward[3], log_q_forward, reverse[1], reverse[2],
        reverse[3], log_q_reverse, log_split, log_rule, log_left, log_right, log_node,
        subtree_from, subtree_to, log_prior_ratio, loglik_from, loglik_to, loglik_delta,
        log_accept
    )
end

# log(1 - p) for a child at `depth` holding `count` training rows: zero when
# it is forced terminal.
@inline _log_terminal(prior::TreePrior, splittable::Bool, depth::Integer, count::Integer) =
    splittable ? log1p(-_node_split(prior, depth, count)) : 0.0

# The grow of leaf `node` with a rule that is legal there. The enumeration of
# the node is in the workspace: `legal_count[variable]` and `weight_sum`.
function _grow_trace!(
        state::TreeState{T}, workspace::ProposalWorkspace{T},
        bins::AbstractMatrix, prior::TreePrior, proposal::_AnyProposal,
        r::AbstractVector{T}, v::T, tau2::T, node::Int32, variable::Int32, cutpoint::Int32,
        weight_sum::Float64
    ) where {T}
    tree = state.tree
    nlegal = Int(workspace.legal_count[variable])
    log_rule_prior = _log_rule_prior(
        prior, variable, nlegal,
        _prior_weight_sum(prior, workspace.ncuts, weight_sum)
    )
    log_rule_proposal = _log_rule_proposal(proposal, prior, variable, nlegal, weight_sum)

    count = Int(state.count[node])
    scratch = workspace.scratch
    nleft = _split_rows!(
        workspace.rowpar, scratch, state.indices, Int(state.first[node]),
        count, bins, variable, cutpoint
    )
    left_rows = view(scratch, 1:nleft)
    right_rows = view(scratch, (nleft + 1):count)
    left_stats, right_stats = _rows_stats2(
        workspace.rowpar, r, workspace.weights, scratch,
        1, nleft, count
    )
    depth = Int(tree.depth[node])
    left_splittable, right_splittable = if prior.grid
        _grid_children_splittable(
            workspace.legal_first, workspace.legal_count, prior,
            depth + 1, variable, cutpoint
        )
    else
        (
            _has_legal_rule(bins, left_rows, prior, depth + 1, workspace.hist),
            _has_legal_rule(bins, right_rows, prior, depth + 1, workspace.hist),
        )
    end
    # Under the globally conditioned prior a child may hold too few rows;
    # the proposed tree is then outside the support.
    in_support = !prior.grid ||
        (nleft >= prior.min_leaf_n && count - nleft >= prior.min_leaf_n)

    # Counts in T, and in T' = T with `node` internal. In T' the node is a
    # cherry, and its parent, if it was one, no longer is.
    ngrow = state.ngrowable
    nprune = tree.ncherries
    ninternal = tree.nleaves - 1
    ngrow_to = ngrow - 1 + left_splittable + right_splittable
    parent_was_cherry = tree.parent[node] != NO_NODE && _is_leaf(tree, _sibling(tree, node))
    nprune_to = nprune + 1 - parent_was_cherry
    grow_probability, _, _, _ = _move_probabilities4(ngrow, nprune, ninternal, proposal)
    _, prune_probability_to, _, _ =
        _move_probabilities4(ngrow_to, nprune_to, ninternal + 1, proposal)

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

    return _assemble_trace(
        :grow, 1, node, variable, cutpoint,
        (ngrow, nprune, ninternal, ngrow_to, nprune_to, ninternal + 1),
        (log(grow_probability), -log(ngrow), log_rule_proposal),
        (log(prune_probability_to), -log(nprune_to), 0.0),
        (
            log(split), log_rule_prior,
            _log_terminal(prior, left_splittable, depth + 1, nleft),
            _log_terminal(prior, right_splittable, depth + 1, count - nleft),
            log1p(-split),
        ),
        loglik_from, loglik_to, in_support
    )
end

# The prune of the cherry `node`: the exact reverse of the grow that would
# recreate it from T' = T with `node` a leaf.
function _prune_trace!(
        state::TreeState{T}, workspace::ProposalWorkspace{T},
        bins::AbstractMatrix, prior::TreePrior, proposal::_AnyProposal,
        r::AbstractVector{T}, v::T, tau2::T, node::Int32
    ) where {T}
    tree = state.tree
    l, rgt = tree.left[node], tree.right[node]
    scratch = workspace.scratch
    count = _merge_rows!(
        workspace.rowpar, scratch, state.indices, Int(state.first[l]),
        Int(state.count[l]), Int(state.first[rgt]), Int(state.count[rgt])
    )
    rows = view(scratch, 1:count)
    node_stats = _rows_stats(workspace.rowpar, r, workspace.weights, scratch, 1, count)

    # The rule measure of `node` as a leaf of T', which the reverse grow
    # draws from and the prior of T contains.
    depth = Int(tree.depth[node])
    _, weight_sum = _enumerate_node_lazy!(
        workspace.legal_first, workspace.legal_count,
        workspace.hist, bins, workspace.ncuts, tree, node, rows, prior
    )
    variable = tree.variable[node]
    cutpoint = tree.cutpoint[node]
    _resolve_legal_rows!(
        workspace.rowpar, workspace.legal_first, workspace.legal_count,
        workspace.hist, bins, rows, prior, variable
    )
    nlegal = Int(workspace.legal_count[variable])
    first = Int(workspace.legal_first[variable])
    (nlegal > 0 && first <= cutpoint < first + nlegal) ||
        _throw_rule_node(node, variable, cutpoint)
    log_rule_prior = _log_rule_prior(
        prior, variable, nlegal,
        _prior_weight_sum(prior, workspace.ncuts, weight_sum)
    )
    log_rule_proposal = _log_rule_proposal(proposal, prior, variable, nlegal, weight_sum)

    # Counts in T, and in T' = T with `node` a leaf. In T' the node is
    # growable (its rule is legal), and its parent is a cherry when the
    # node's sibling is a leaf.
    left_splittable = state.splittable[l]
    right_splittable = state.splittable[rgt]
    ngrow = state.ngrowable
    nprune = tree.ncherries
    ninternal = tree.nleaves - 1
    ngrow_to = ngrow + 1 - left_splittable - right_splittable
    parent_becomes_cherry =
        tree.parent[node] != NO_NODE && _is_leaf(tree, _sibling(tree, node))
    nprune_to = nprune - 1 + parent_becomes_cherry
    _, prune_probability, _, _ = _move_probabilities4(ngrow, nprune, ninternal, proposal)
    grow_probability_to, _, _, _ =
        _move_probabilities4(ngrow_to, nprune_to, ninternal - 1, proposal)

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

    return _assemble_trace(
        :prune, -1, node, variable, cutpoint,
        (ngrow, nprune, ninternal, ngrow_to, nprune_to, ninternal - 1),
        (log(prune_probability), -log(nprune), 0.0),
        (log(grow_probability_to), -log(ngrow_to), log_rule_proposal),
        (
            log(split), log_rule_prior,
            _log_terminal(prior, left_splittable, depth + 1, state.count[l]),
            _log_terminal(prior, right_splittable, depth + 1, state.count[rgt]),
            log1p(-split),
        ),
        loglik_from, loglik_to
    )
end

# ─── Change and swap ────────────────────────────────────────────────────────

# The log prior factors of the nodes of one subtree, the number of its leaves
# that are growable, the integrated log likelihood of its leaves, and whether
# the subtree is inside the support of the prior.
struct _SubtreeTerms
    logprior::Float64
    ngrow::Int
    loglik::Float64
    valid::Bool
end

function _ensure_node_capacity!(workspace::ProposalWorkspace{T}, capacity::Int) where {T}
    old = length(workspace.proposed_variable)
    capacity <= old && return workspace
    for array in (
            workspace.proposed_variable, workspace.proposed_cutpoint,
            workspace.proposed_first, workspace.proposed_count,
        )
        resize!(array, capacity)
        array[(old + 1):capacity] .= 0
    end
    resize!(workspace.proposed_splittable, capacity)
    workspace.proposed_splittable[(old + 1):capacity] .= false
    resize!(workspace.proposed_stats, capacity)
    workspace.proposed_stats[(old + 1):capacity] .= Ref(_empty_leaf_stats(T))
    return workspace
end

# Start a proposed tree as a copy of the rules of the current one.
function _prepare_rules!(workspace::ProposalWorkspace, tree::Tree)
    capacity = _capacity(tree)
    _ensure_node_capacity!(workspace, capacity)
    copyto!(workspace.proposed_variable, 1, tree.variable, 1, capacity)
    copyto!(workspace.proposed_cutpoint, 1, tree.cutpoint, 1, capacity)
    return nothing
end

# The terms of the subtree of `node` in the current state. Leaves read the
# cached flags and statistics; internal nodes enumerate their rule measure.
function _current_subtree(
        state::TreeState{T}, workspace::ProposalWorkspace{T},
        bins::AbstractMatrix, prior::TreePrior, v::T, tau2::T, node::Int32
    ) where {T}
    tree = state.tree
    depth = Int(tree.depth[node])
    count = Int(state.count[node])
    if _is_leaf(tree, node)
        splittable = state.splittable[node]
        logprior = splittable ? log1p(-_node_split(prior, depth, count)) : 0.0
        return _SubtreeTerms(
            logprior, Int(splittable),
            Float64(leaf_log_marginal(state.stats[node], v, tau2)), true
        )
    end
    rows = _node_rows(state, node)
    _, weight_sum = _enumerate_node_lazy!(
        workspace.legal_first, workspace.legal_count,
        workspace.hist, bins, workspace.ncuts, tree, node, rows, prior
    )
    variable = tree.variable[node]
    cutpoint = tree.cutpoint[node]
    _resolve_legal_rows!(
        workspace.rowpar, workspace.legal_first, workspace.legal_count,
        workspace.hist, bins, rows, prior, variable
    )
    nlegal = Int(workspace.legal_count[variable])
    first = Int(workspace.legal_first[variable])
    (nlegal > 0 && first <= cutpoint < first + nlegal) ||
        _throw_rule_node(node, variable, cutpoint)
    logprior = log(_node_split(prior, depth, count)) + _log_rule_prior(
        prior, variable,
        nlegal, _prior_weight_sum(prior, workspace.ncuts, weight_sum)
    )
    left = _current_subtree(state, workspace, bins, prior, v, tau2, tree.left[node])
    right = _current_subtree(state, workspace, bins, prior, v, tau2, tree.right[node])
    return _SubtreeTerms(
        logprior + left.logprior + right.logprior, left.ngrow + right.ngrow,
        left.loglik + right.loglik, true
    )
end

# Route the rows of the subtree of `node`, held in increasing order in
# `scratch[a : a + count - 1]`, through the proposed rules: a stable
# partition at each internal node, so that the rows of every leaf stay in
# increasing order. Records the range of every node, as absolute positions in
# the index buffer (`base + a`).
function _route_proposed!(
        workspace::ProposalWorkspace, bins::AbstractMatrix, tree::Tree,
        node::Int32, a::Int, count::Int, base::Int
    )
    workspace.proposed_first[node] = base + a
    workspace.proposed_count[node] = count
    _is_leaf(tree, node) && return nothing
    nleft = _split_rows!(
        workspace.rowpar, workspace.scratch2, workspace.scratch, a, count,
        bins, workspace.proposed_variable[node], workspace.proposed_cutpoint[node]
    )
    copyto!(workspace.scratch, a, workspace.scratch2, 1, count)
    _route_proposed!(workspace, bins, tree, tree.left[node], a, nleft, base)
    _route_proposed!(workspace, bins, tree, tree.right[node], a + nleft, count - nleft, base)
    return nothing
end

# The terms of the subtree of `node` in the proposed tree, from the routed
# rows and the proposed rules; records the flag and the statistics of every
# node. Everything is recomputed: the rule measure of each internal node
# (which decides whether its rule is still legal, and its mass), whether each
# leaf is forced terminal, and the statistics of each leaf.
function _proposed_subtree!(
        workspace::ProposalWorkspace{T}, tree::Tree, bins::AbstractMatrix,
        prior::TreePrior, r::AbstractVector{T}, v::T, tau2::T, node::Int32,
        base::Int
    ) where {T}
    depth = Int(tree.depth[node])
    count = Int(workspace.proposed_count[node])
    a = Int(workspace.proposed_first[node]) - base
    rows = view(workspace.scratch, a:(a + count - 1))
    nvariables, weight_sum = if prior.grid
        _enumerate_grid_rules!(
            workspace.legal_first, workspace.legal_count,
            workspace.ncuts, tree, workspace.proposed_variable,
            workspace.proposed_cutpoint, node, prior
        )
    else
        _enumerate_legal_lazy!(
            workspace.legal_first, workspace.legal_count, workspace.hist,
            bins, rows, prior, depth
        )
    end
    splittable = nvariables > 0
    workspace.proposed_splittable[node] = splittable
    if _is_leaf(tree, node)
        stats = _rows_stats(
            workspace.rowpar, r, workspace.weights, workspace.scratch, a,
            a + count - 1
        )
        workspace.proposed_stats[node] = stats
        logprior = splittable ? log1p(-_node_split(prior, depth, count)) : 0.0
        # Under the globally conditioned prior every leaf of a tree that is
        # not the root alone must hold `min_leaf_n` rows; under the default
        # policy the legality of the rules above already guarantees it.
        return _SubtreeTerms(
            logprior, Int(splittable),
            Float64(leaf_log_marginal(stats, v, tau2)),
            !prior.grid || count >= prior.min_leaf_n
        )
    end
    workspace.proposed_stats[node] = _empty_leaf_stats(T)
    variable = workspace.proposed_variable[node]
    cutpoint = workspace.proposed_cutpoint[node]
    _resolve_legal_rows!(
        workspace.rowpar, workspace.legal_first, workspace.legal_count,
        workspace.hist, bins, rows, prior, variable
    )
    nlegal = Int(workspace.legal_count[variable])
    first = Int(workspace.legal_first[variable])
    legal = nlegal > 0 && first <= cutpoint < first + nlegal
    logprior = legal ? log(_node_split(prior, depth, count)) +
        _log_rule_prior(
            prior, variable, nlegal,
            _prior_weight_sum(prior, workspace.ncuts, weight_sum)
        ) : -Inf
    left = _proposed_subtree!(workspace, tree, bins, prior, r, v, tau2, tree.left[node], base)
    right = _proposed_subtree!(
        workspace, tree, bins, prior, r, v, tau2, tree.right[node],
        base
    )
    return _SubtreeTerms(
        logprior + left.logprior + right.logprior, left.ngrow + right.ngrow,
        left.loglik + right.loglik, legal && left.valid && right.valid
    )
end

# Partition the rows of `root` under the proposed rules (already in the
# workspace) and evaluate both versions of its subtree.
function _evaluate_restructure!(
        state::TreeState{T}, workspace::ProposalWorkspace{T},
        bins::AbstractMatrix, prior::TreePrior, r::AbstractVector{T}, v::T, tau2::T,
        root::Int32
    ) where {T}
    tree = state.tree
    first = Int(state.first[root])
    count = Int(state.count[root])
    copyto!(workspace.scratch, 1, state.indices, first, count)
    # The rows of an internal node are its leaves' runs one after another;
    # sorting them restores increasing order, from which stable partitions
    # give every new leaf its rows in increasing order. The rows are
    # distinct, so an unstable in-place sort is exact and allocates nothing.
    sort!(view(workspace.scratch, 1:count); alg = Base.Sort.QuickSort)
    base = first - 1
    _route_proposed!(workspace, bins, tree, root, 1, count, base)
    to = _proposed_subtree!(workspace, tree, bins, prior, r, v, tau2, root, base)
    from = _current_subtree(state, workspace, bins, prior, v, tau2, root)
    return from, to
end

# Assemble the trace of a change or a swap.
function _assemble_restructure(
        move::Symbol, node::Int32, partner::Int32, variable::Int32,
        cutpoint::Int32, variable_to::Int32, cutpoint_to::Int32, counts::NTuple{6, Int},
        forward::NTuple{3, Float64}, reverse::NTuple{3, Float64}, from::_SubtreeTerms,
        to::_SubtreeTerms
    )
    log_q_forward = forward[1] + forward[2] + forward[3]
    log_q_reverse = reverse[1] + reverse[2] + reverse[3]
    log_prior_to = to.valid ? to.logprior : -Inf
    log_prior_ratio = log_prior_to - from.logprior
    loglik_delta = to.loglik - from.loglik
    log_accept = loglik_delta + log_prior_ratio + log_q_reverse - log_q_forward
    isnan(log_accept) && _throw_nan_accept(move, node)
    ngrow, nprune, ninternal, ngrow_to, nprune_to, ninternal_to = counts
    return ProposalTrace(
        move, node, partner, variable, cutpoint, variable_to, cutpoint_to,
        ngrow, nprune, ninternal, _swap_candidates(ninternal),
        ngrow_to, nprune_to, ninternal_to, _swap_candidates(ninternal_to),
        forward[1], forward[2], forward[3], log_q_forward, reverse[1], reverse[2],
        reverse[3], log_q_reverse, 0.0, 0.0, 0.0, 0.0, 0.0, from.logprior, log_prior_to,
        log_prior_ratio, from.loglik, to.loglik, loglik_delta, log_accept
    )
end

@inline function _set_restructure_pending!(
        workspace::ProposalWorkspace, state::TreeState,
        kind::UInt8, node::Int32, ngrow_to::Int
    )
    workspace.pending = kind
    workspace.owner = state
    workspace.node = node
    workspace.ngrow_to = ngrow_to
    return nothing
end

# The change of the rule of the internal node `node` to `(variable_to,
# cutpoint_to)`, a rule of its rule measure, whose enumeration is in the
# workspace with total weight `weight_sum`.
function _change_trace!(
        state::TreeState{T}, workspace::ProposalWorkspace{T},
        bins::AbstractMatrix, prior::TreePrior, proposal::_AnyProposal, r::AbstractVector{T},
        v::T, tau2::T, node::Int32, variable_to::Int32, cutpoint_to::Int32,
        weight_sum::Float64
    ) where {T}
    tree = state.tree
    variable = tree.variable[node]
    cutpoint = tree.cutpoint[node]
    # The rule measure of `node` is the same in T and T', so both proposal
    # masses come from the one enumeration.
    rows = _node_rows(state, node)
    _resolve_legal_rows!(
        workspace.rowpar, workspace.legal_first, workspace.legal_count,
        workspace.hist, bins, rows, prior, variable
    )
    _resolve_legal_rows!(
        workspace.rowpar, workspace.legal_first, workspace.legal_count,
        workspace.hist, bins, rows, prior, variable_to
    )
    log_rule_forward = _log_rule_proposal(
        proposal, prior, variable_to,
        Int(workspace.legal_count[variable_to]), weight_sum
    )
    log_rule_reverse = _log_rule_proposal(
        proposal, prior, variable,
        Int(workspace.legal_count[variable]), weight_sum
    )
    _prepare_rules!(workspace, tree)
    workspace.proposed_variable[node] = variable_to
    workspace.proposed_cutpoint[node] = cutpoint_to
    from, to = _evaluate_restructure!(state, workspace, bins, prior, r, v, tau2, node)

    ngrow = state.ngrowable
    nprune = tree.ncherries
    ninternal = tree.nleaves - 1
    ngrow_to = ngrow - from.ngrow + to.ngrow
    _, _, change_probability, _ = _move_probabilities4(ngrow, nprune, ninternal, proposal)
    _, _, change_probability_to, _ =
        _move_probabilities4(ngrow_to, nprune, ninternal, proposal)
    _set_restructure_pending!(workspace, state, _PENDING_CHANGE, node, ngrow_to)
    return _assemble_restructure(
        :change, node, NO_NODE, variable, cutpoint, variable_to,
        cutpoint_to, (ngrow, nprune, ninternal, ngrow_to, nprune, ninternal),
        (log(change_probability), -log(ninternal), log_rule_forward),
        (log(change_probability_to), -log(ninternal), log_rule_reverse), from, to
    )
end

# The rules of a parent, the drawn child and its sibling after a swap from
# the rules `parent`, `child` and `sibling` (each a (variable, cutpoint)
# pair; the sibling's is (0, 0) when it is a leaf).
@inline function _swap_rules(
        parent::NTuple{2, Int32}, child::NTuple{2, Int32},
        sibling::NTuple{2, Int32}, sibling_internal::Bool
    )
    sibling_internal && sibling == child && return (child, parent, parent)
    return (child, parent, sibling)
end

# The swap drawn at the internal non-root node `child`.
function _swap_trace!(
        state::TreeState{T}, workspace::ProposalWorkspace{T},
        bins::AbstractMatrix, prior::TreePrior, proposal::_AnyProposal, r::AbstractVector{T},
        v::T, tau2::T, child::Int32
    ) where {T}
    tree = state.tree
    parent = tree.parent[child]
    sibling = _sibling(tree, child)
    sibling_internal = !_is_leaf(tree, sibling)
    rule_parent = (tree.variable[parent], tree.cutpoint[parent])
    rule_child = (tree.variable[child], tree.cutpoint[child])
    rule_sibling = sibling_internal ? (tree.variable[sibling], tree.cutpoint[sibling]) :
        (NO_NODE, NO_NODE)
    new_parent, new_child, new_sibling =
        _swap_rules(rule_parent, rule_child, rule_sibling, sibling_internal)
    # The candidates that lead from T to T' and back: only the two children
    # of `parent` change the rules of `parent`'s family, so they are the
    # only candidates to count. The drawn child always leads to T'.
    forward_count = 1
    if sibling_internal && _swap_rules(rule_parent, rule_sibling, rule_child, true) ==
            (new_parent, new_sibling, new_child)
        forward_count += 1
    end
    reverse_count = 0
    _swap_rules(new_parent, new_child, new_sibling, sibling_internal) ==
        (rule_parent, rule_child, rule_sibling) && (reverse_count += 1)
    if sibling_internal && _swap_rules(new_parent, new_sibling, new_child, true) ==
            (rule_parent, rule_sibling, rule_child)
        reverse_count += 1
    end

    _prepare_rules!(workspace, tree)
    workspace.proposed_variable[parent], workspace.proposed_cutpoint[parent] = new_parent
    workspace.proposed_variable[child], workspace.proposed_cutpoint[child] = new_child
    if sibling_internal
        workspace.proposed_variable[sibling], workspace.proposed_cutpoint[sibling] =
            new_sibling
    end
    from, to = _evaluate_restructure!(state, workspace, bins, prior, r, v, tau2, parent)

    ngrow = state.ngrowable
    nprune = tree.ncherries
    ninternal = tree.nleaves - 1
    ncandidates = _swap_candidates(ninternal)
    ngrow_to = ngrow - from.ngrow + to.ngrow
    _, _, _, swap_probability = _move_probabilities4(ngrow, nprune, ninternal, proposal)
    _, _, _, swap_probability_to = _move_probabilities4(ngrow_to, nprune, ninternal, proposal)
    _set_restructure_pending!(workspace, state, _PENDING_SWAP, parent, ngrow_to)
    return _assemble_restructure(
        :swap, parent, child, rule_parent[1], rule_parent[2],
        new_parent[1], new_parent[2], (ngrow, nprune, ninternal, ngrow_to, nprune, ninternal),
        (log(swap_probability), log(forward_count / ncandidates), 0.0),
        (log(swap_probability_to), log(reverse_count / ncandidates), 0.0), from, to
    )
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
([`refresh_leaf_stats!`](@ref)). `proposal` is a [`GrowPruneProposal`](@ref)
or a [`MoveProposal`](@ref).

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
function propose_grow!(
        state::TreeState{T}, workspace::ProposalWorkspace{T},
        data::BARTData{T}, prior::TreePrior, proposal::_AnyProposal, r::AbstractVector{T},
        v::Real, tau2::Real, node::Integer, variable::Integer, cutpoint::Integer
    ) where {T}
    bins = data.bins
    _check_proposal_inputs(state, workspace, bins, r)
    _clear_pending!(workspace)
    tree = state.tree
    (_in_use(tree, node) && _is_leaf(tree, node) && state.splittable[node]) ||
        _throw_not_growable(node)
    (1 <= variable <= size(bins, 2)) || _throw_illegal_rule(node, variable, cutpoint)
    rows = _node_rows(state, node)
    _, weight_sum = _enumerate_node_lazy!(
        workspace.legal_first, workspace.legal_count,
        workspace.hist, bins, workspace.ncuts, tree, node, rows, prior
    )
    _resolve_legal_rows!(
        workspace.rowpar, workspace.legal_first, workspace.legal_count,
        workspace.hist, bins, rows, prior, variable
    )
    nlegal = Int(workspace.legal_count[variable])
    first = Int(workspace.legal_first[variable])
    (nlegal > 0 && first <= cutpoint < first + nlegal) ||
        _throw_illegal_rule(node, variable, cutpoint)
    return _grow_trace!(
        state, workspace, bins, prior, proposal, r, T(v), T(tau2),
        Int32(node), Int32(variable), Int32(cutpoint), weight_sum
    )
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
function propose_prune!(
        state::TreeState{T}, workspace::ProposalWorkspace{T},
        data::BARTData{T}, prior::TreePrior, proposal::_AnyProposal, r::AbstractVector{T},
        v::Real, tau2::Real, node::Integer
    ) where {T}
    bins = data.bins
    _check_proposal_inputs(state, workspace, bins, r)
    _clear_pending!(workspace)
    tree = state.tree
    (_in_use(tree, node) && _is_cherry(tree, node)) || _throw_not_cherry(node)
    return _prune_trace!(
        state, workspace, bins, prior, proposal, r, T(v), T(tau2),
        Int32(node)
    )
end

"""
    propose_change!(state, workspace, data, prior, proposal, r, v, tau2,
                    node, variable, cutpoint) -> ProposalTrace

Propose changing the rule of the internal node `node` of `state` to
`(variable, cutpoint)`, and return the [`ProposalTrace`](@ref) of that move.
The new rule must be one of the node's rule measure ([`legal_rules`](@ref) of
the node); it may be the current rule, which proposes the current tree.
`proposal` must be a [`MoveProposal`](@ref) with a positive change weight;
the other arguments are those of [`propose_grow!`](@ref).

The rows of `node` are repartitioned below it under the new rule. The prior
ratio is the ratio of the prior factors of every node of the subtree, each
recomputed in the proposed tree, and is `-Inf` when a rule below `node` is
no longer legal there (or, under the globally conditioned prior, when a leaf
is left with fewer than `min_leaf_n` training rows): such a proposal is
always rejected. The proposal is left pending in `workspace`.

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

julia> proposal = MoveProposal(; change_weight = 1.0);

julia> trace = propose_change!(state, ProposalWorkspace(data), data, prior, proposal,
           r, 0.5, 0.25, 1, 1, 2);

julia> trace.move, trace.cutpoint, trace.cutpoint_to
(:change, 1, 2)

julia> exp(trace.log_rule_forward) ≈ 1 / 3, trace.log_prior_ratio
(true, 0.0)
```
"""
function propose_change!(
        state::TreeState{T}, workspace::ProposalWorkspace{T},
        data::BARTData{T}, prior::TreePrior, proposal::MoveProposal, r::AbstractVector{T},
        v::Real, tau2::Real, node::Integer, variable::Integer, cutpoint::Integer
    ) where {T}
    bins = data.bins
    _check_proposal_inputs(state, workspace, bins, r)
    _clear_pending!(workspace)
    proposal.change_weight > 0 || throw(
        ArgumentError(
            "a change needs a proposal with a positive change_weight, got $proposal"
        )
    )
    tree = state.tree
    (_in_use(tree, node) && !_is_leaf(tree, node)) || _throw_not_internal(node)
    (1 <= variable <= size(bins, 2)) || _throw_illegal_rule(node, variable, cutpoint)
    rows = _node_rows(state, node)
    _, weight_sum = _enumerate_node_lazy!(
        workspace.legal_first, workspace.legal_count,
        workspace.hist, bins, workspace.ncuts, tree, node, rows, prior
    )
    _resolve_legal_rows!(
        workspace.rowpar, workspace.legal_first, workspace.legal_count,
        workspace.hist, bins, rows, prior, variable
    )
    nlegal = Int(workspace.legal_count[variable])
    first = Int(workspace.legal_first[variable])
    (nlegal > 0 && first <= cutpoint < first + nlegal) ||
        _throw_illegal_rule(node, variable, cutpoint)
    return _change_trace!(
        state, workspace, bins, prior, proposal, r, T(v), T(tau2),
        Int32(node), Int32(variable), Int32(cutpoint), weight_sum
    )
end

"""
    propose_swap!(state, workspace, data, prior, proposal, r, v, tau2, node)
        -> ProposalTrace

Propose the swap drawn at `node`, an internal node whose parent is internal
(any internal node but the root): the parent takes the rule of `node` and
`node` takes the parent's. When the sibling of `node` is internal with the
same rule as `node`, both children take the parent's rule. Return the
[`ProposalTrace`](@ref); its `node` is the parent and its `partner` is
`node`. `proposal` must be a [`MoveProposal`](@ref) with a positive swap
weight; the other arguments are those of [`propose_grow!`](@ref).

The forward and reverse probabilities count every candidate that leads from
one tree to the other (two when both children are swapped), and the prior
ratio covers the whole subtree of the parent, as for
[`propose_change!`](@ref). The proposal is left pending in `workspace`.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> data = BARTData(hcat([0.0, 1.0, 2.0, 3.0], [0.0, 1.0, 0.0, 1.0]), [1.0, 2.0, 4.0, 5.0]);

julia> prior = TreePrior();

julia> tree = Tree();

julia> left, _ = grow!(tree, 1, 1, 2);     # x1 <= 1.5

julia> grow!(tree, left, 2, 1);            # then x2 <= 0.5

julia> state = TreeState(tree, data, prior);

julia> r = [-1.0, -0.5, 0.5, 1.0];

julia> refresh_leaf_stats!(state, r);

julia> workspace = ProposalWorkspace(data);

julia> trace = propose_swap!(state, workspace, data, prior,
           MoveProposal(; swap_weight = 1.0), r, 0.5, 0.25, left);

julia> trace.move, (trace.variable, trace.cutpoint), (trace.variable_to, trace.cutpoint_to)
(:swap, (1, 2), (2, 1))

julia> commit!(state, workspace);

julia> tree_key(state.tree)
"(2:1 (1:2 . .) .)"
```
"""
function propose_swap!(
        state::TreeState{T}, workspace::ProposalWorkspace{T},
        data::BARTData{T}, prior::TreePrior, proposal::MoveProposal, r::AbstractVector{T},
        v::Real, tau2::Real, node::Integer
    ) where {T}
    bins = data.bins
    _check_proposal_inputs(state, workspace, bins, r)
    _clear_pending!(workspace)
    proposal.swap_weight > 0 || throw(
        ArgumentError(
            "a swap needs a proposal with a positive swap_weight, got $proposal"
        )
    )
    tree = state.tree
    (_in_use(tree, node) && !_is_leaf(tree, node) && tree.parent[node] != NO_NODE) ||
        _throw_not_swappable(node)
    return _swap_trace!(
        state, workspace, bins, prior, proposal, r, T(v), T(tau2),
        Int32(node)
    )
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

# The `target`-th internal node in id order, counting the root only when
# `include_root`.
function _select_internal(tree::Tree, target::Int, include_root::Bool)
    seen = 0
    for node in _node_ids(tree)
        (tree.used[node] && !_is_leaf(tree, node)) || continue
        (include_root || node != ROOT_NODE) || continue
        seen += 1
        seen == target && return node
    end
    error("invalid tree state: fewer internal nodes than the leaf count implies")
end

# Enumerate the rule measure of `node` (lazily) and draw a rule from it: the
# variable, then one of its legal cutpoints, with the same random numbers as
# `_draw_rule` after a full enumeration.
@inline function _draw_node_rule!(
        rng::AbstractRNG, state::TreeState,
        workspace::ProposalWorkspace, bins::AbstractMatrix, tree::Tree, node::Int32,
        prior::TreePrior
    )
    rows = _node_rows(state, node)
    nvariables, weight_sum = _enumerate_node_lazy!(
        workspace.legal_first,
        workspace.legal_count, workspace.hist, bins, workspace.ncuts, tree, node, rows, prior
    )
    variable = _draw_variable(rng, prior, workspace.legal_count, nvariables, weight_sum)
    _resolve_legal_rows!(
        workspace.rowpar, workspace.legal_first, workspace.legal_count,
        workspace.hist, bins, rows, prior, variable
    )
    cutpoint = _draw_cutpoint(rng, workspace.legal_first, workspace.legal_count, variable)
    return (variable, cutpoint, weight_sum)
end

const _MOVE_GROW = 0x01
const _MOVE_PRUNE = 0x02
const _MOVE_CHANGE = 0x03
const _MOVE_SWAP = 0x04

# Draw the move type. With zero change and swap probabilities this is the
# grow and prune draw of M2, unchanged: one uniform, used only when both are
# available. Otherwise one uniform when two or more types are available,
# inverted in the order grow, prune, change, swap; a uniform beyond the
# rounded cumulative sum goes to the last available type.
@inline function _draw_move_type(
        rng::AbstractRNG, grow::Float64, prune::Float64,
        change::Float64, swap::Float64
    )
    if change == 0 && swap == 0
        return (prune == 0 || (grow > 0 && rand(rng) < grow)) ? _MOVE_GROW : _MOVE_PRUNE
    end
    navailable = (grow > 0) + (prune > 0) + (change > 0) + (swap > 0)
    if navailable == 1
        grow > 0 && return _MOVE_GROW
        prune > 0 && return _MOVE_PRUNE
        change > 0 && return _MOVE_CHANGE
        return _MOVE_SWAP
    end
    u = rand(rng)
    u < grow && return _MOVE_GROW
    u < grow + prune && prune > 0 && return _MOVE_PRUNE
    u < grow + prune + change && change > 0 && return _MOVE_CHANGE
    swap > 0 && return _MOVE_SWAP
    change > 0 && return _MOVE_CHANGE
    return prune > 0 ? _MOVE_PRUNE : _MOVE_GROW
end

"""
    propose!(rng, state, workspace, data, prior, proposal, r, v, tau2) -> ProposalTrace

Draw one proposal for the tree of `state` and return its
[`ProposalTrace`](@ref). The move type is drawn with
[`move_probabilities`](@ref). A grow picks one of the `state.ngrowable`
leaves that have a legal rule uniformly, then a rule from the rule measure
of that leaf: a variable among those with a legal rule in proportion to its
weight, then one of its legal cutpoints uniformly. A prune picks one of the
`state.tree.ncherries` prunable nodes uniformly. With a
[`MoveProposal`](@ref), a change picks an internal node uniformly and a rule
from its rule measure, and a swap picks an internal node other than the root
uniformly ([`propose_change!`](@ref), [`propose_swap!`](@ref)).

Nothing is redrawn until valid. A grow or a prune is always a legal move; a
change or a swap whose proposed tree is outside the support has
`log_accept == -Inf`. When no move is available (the root has no legal rule)
the trace has `move == :none`, no random number is used and nothing is left
pending.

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
function propose!(
        rng::AbstractRNG, state::TreeState{T}, workspace::ProposalWorkspace{T},
        data::BARTData{T}, prior::TreePrior, proposal::_AnyProposal, r::AbstractVector{T},
        v::Real, tau2::Real
    ) where {T}
    bins = data.bins
    _check_proposal_inputs(state, workspace, bins, r)
    _clear_pending!(workspace)
    tree = state.tree
    ngrow = state.ngrowable
    nprune = tree.ncherries
    ninternal = tree.nleaves - 1
    grow_p, prune_p, change_p, swap_p = _move_probabilities4(
        ngrow, nprune, ninternal,
        proposal
    )
    # AGENTS.md: "If neither exists, perform a self-loop".
    (grow_p > 0 || prune_p > 0 || change_p > 0 || swap_p > 0) ||
        return _self_loop_trace(ngrow, nprune, ninternal)
    kind = _draw_move_type(rng, grow_p, prune_p, change_p, swap_p)
    if kind == _MOVE_GROW
        node = _select_node(state, rand(rng, 1:ngrow), false)
        variable, cutpoint, weight_sum = _draw_node_rule!(
            rng, state, workspace, bins, tree,
            node, prior
        )
        return _grow_trace!(
            state, workspace, bins, prior, proposal, r, T(v), T(tau2), node,
            variable, cutpoint, weight_sum
        )
    elseif kind == _MOVE_PRUNE
        node = _select_node(state, rand(rng, 1:nprune), true)
        return _prune_trace!(state, workspace, bins, prior, proposal, r, T(v), T(tau2), node)
    elseif kind == _MOVE_CHANGE
        node = _select_internal(tree, rand(rng, 1:ninternal), true)
        variable, cutpoint, weight_sum = _draw_node_rule!(
            rng, state, workspace, bins, tree,
            node, prior
        )
        return _change_trace!(
            state, workspace, bins, prior, proposal, r, T(v), T(tau2),
            node, variable, cutpoint, weight_sum
        )
    end
    node = _select_internal(tree, rand(rng, 1:_swap_candidates(ninternal)), false)
    return _swap_trace!(state, workspace, bins, prior, proposal, r, T(v), T(tau2), node)
end

@noinline _throw_no_pending() = throw(
    ArgumentError(
        "a proposal must be pending in the workspace, got a workspace with none"
    )
)
@noinline _throw_other_owner() = throw(
    ArgumentError(
        "the pending proposal must have been made for this tree state, got a proposal made " *
            "for a different one"
    )
)

# Apply a pending change or swap: the rows of the subtree root in their new
# order, and the range, flag, statistics and rule of every node below it.
function _apply_restructure!(state::TreeState, workspace::ProposalWorkspace)
    root = workspace.node
    first = Int(state.first[root])
    count = Int(state.count[root])
    copyto!(state.indices, first, workspace.scratch, 1, count)
    _commit_subtree!(state, workspace, root)
    state.ngrowable = workspace.ngrow_to
    return state
end

function _commit_subtree!(state::TreeState, workspace::ProposalWorkspace, node::Int32)
    tree = state.tree
    state.first[node] = workspace.proposed_first[node]
    state.count[node] = workspace.proposed_count[node]
    state.splittable[node] = workspace.proposed_splittable[node]
    state.stats[node] = workspace.proposed_stats[node]
    _is_leaf(tree, node) && return nothing
    tree.variable[node] = workspace.proposed_variable[node]
    tree.cutpoint[node] = workspace.proposed_cutpoint[node]
    _commit_subtree!(state, workspace, tree.left[node])
    _commit_subtree!(state, workspace, tree.right[node])
    return nothing
end

"""
    commit!(state::TreeState, workspace::ProposalWorkspace) -> state

Apply the proposal pending in `workspace` to `state`: copy the rearranged
rows into the index buffer, edit the tree, and store the range, the
statistics and the legal-rule flag of every new or changed node and the
updated count of growable leaves. New leaves have value zero; a change or a
swap leaves the leaf values as they were (the sampler redraws them).
Afterwards nothing is pending.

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
        _apply_grow!(
            state, workspace.node, workspace.variable, workspace.cutpoint,
            workspace.scratch, workspace.nleft, workspace.left_splittable,
            workspace.right_splittable, workspace.left_stats, workspace.right_stats
        )
    elseif workspace.pending == _PENDING_PRUNE
        _apply_prune!(state, workspace.node, workspace.scratch, workspace.node_stats)
    else
        _apply_restructure!(state, workspace)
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
detailed balance with respect to it, for a [`GrowPruneProposal`](@ref) and a
[`MoveProposal`](@ref) alike.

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
function structure_step!(
        rng::AbstractRNG, state::TreeState{T},
        workspace::ProposalWorkspace{T}, data::BARTData{T}, prior::TreePrior,
        proposal::_AnyProposal, r::AbstractVector{T}, v::Real, tau2::Real
    ) where {T}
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
