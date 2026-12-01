# API Reference: trees and moves

The rest of the API is on the [API Reference](api.md) page.

## Trees and routing

A tree is a pool of nodes with integer ids. A rule is a predictor index and
the index of a cutpoint in that predictor's frozen grid; `x <= c` goes left.

```@docs
Tree
grow!
prune!
leaves
internal_nodes
cherries
tree_key
validate_tree
leaf_node
leaf_nodes
leaf_node_reference
```

## Inspecting fitted and live trees

The retained trees of a [`BARTFit`](@ref) are held in a compact form;
`retained_trees` rebuilds the ensemble of one draw as `Tree`s, which can
start a new fit through the `initial_trees` keyword of [`bart`](@ref).
`tree_nodes` lists the nodes of retained trees, or of the live trees of a
[`BARTSampler`](@ref), as a table with the number of rows that reach each
node; `leaf_membership` gives the leaf each row falls in, for every tree;
and `projection_weights` the matrix of leaf co-membership weights between
new rows and the training rows. Nodes are numbered breadth first from the
root in all of them.

```@docs
retained_trees
tree_nodes
leaf_membership
projection_weights
```

## Observation partitions and legal rules

A `TreeState` ties a tree to the training rows: which rows each node owns,
the sufficient statistics of each leaf and whether each node has a legal
rule. The legal rules of a node are counted as labelled
`(variable, cutpoint)` pairs; an efficient enumeration and a slow reference
are both provided, and the test suite checks them equal.

```@docs
TreeState
refresh_leaf_stats!
legal_rules
legal_rules_reference
validate_state
```

## Tree prior

The prior of one tree given the training design: a node with a legal rule
splits with a probability that depends on its depth, a node without one is
forced terminal, and the rule is drawn by variable and then by cutpoint.

```@docs
TreePrior
split_probability
node_split_probability
rule_log_prior
logprior
draw_tree
```

## Grow and prune proposals

One Metropolis-Hastings update of the structure of a single tree at fixed
variances, with the leaf values integrated out. Every term of the acceptance
ratio is returned in a `ProposalTrace`. These functions do not draw leaf
values, do not sweep over an ensemble and do not update the noise variance:
there is no sampler yet.

```@docs
GrowPruneProposal
move_probabilities
ProposalWorkspace
ProposalTrace
propose_grow!
propose_prune!
propose!
commit!
rollback!
structure_step!
```

## Change and swap proposals

Listed here so that the manual includes every exported docstring; the
moves are the milestone M5 sampler work and their docstrings describe them.

```@docs
MoveProposal
propose_change!
propose_swap!
```
