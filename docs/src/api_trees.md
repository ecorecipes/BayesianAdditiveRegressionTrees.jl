# API Reference: trees and the tree prior

Trees and routing, the observation partitions with their legal rules, and
the tree prior. The structure proposals are on
[Tree Proposals](api_moves.md); the other API pages are listed on the
[API overview](api.md).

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
