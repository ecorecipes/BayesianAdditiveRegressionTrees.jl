# API Reference: tree proposals

The Metropolis-Hastings proposals that change the structure of one tree.
Trees, partitions and the tree prior are on
[Trees and the Tree Prior](api_trees.md); the other API pages are listed on
the [API overview](api.md).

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
