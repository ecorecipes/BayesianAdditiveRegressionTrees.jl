# API Reference: inspecting trees

The rest of the API is on the [API Reference](api.md) page.

## Retained and live trees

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

## Warm-up draws

[`warmup_draws`](@ref) is documented with the grow-from-root warm start on
the [Grow-from-Root Warm Starts](gfr.md) page.
