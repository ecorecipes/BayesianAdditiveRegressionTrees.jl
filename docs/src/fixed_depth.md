# Fixed-Depth Trees and GPU Sampling

The fixed-depth model stores every tree in a fixed-size array ("heap
layout") with a hard maximum depth, as bartz does, and its sampler is a port
of bartz 0.14.0 (MIT). Because a tree has a known maximum size, the leaf of
every training row in every tree can be cached as a small integer and the
work on the rows can be written as a few uniform loops, which also run as
kernels on a GPU.

**The maximum depth is part of the model.** Nodes at depth `max_depth` (the
root has depth 0) are always leaves, so the tree prior gives no mass to
deeper trees and the posterior differs from that of an unbounded model. It is
never applied silently: you choose it, it is recorded in the model
configuration, and the fit's `show` states it. bartz counts levels instead of
depths, so bartz's `maxdepth = 6` is `max_depth = 5` here.

## The model

The model is the package's Gaussian model on the transformed response (see
[`bart`](@ref)) with the tree prior of
`TreePrior(; constraint_policy = :globally_conditioned_prior, max_depth,
min_leaf_n)`: the cutpoints eligible at a node are those its ancestors leave
on each variable's grid, whatever the rows; a node splits with probability
``\alpha / (1 + d)^\beta`` when it has an eligible rule and is above the
maximum depth; the variable is uniform over the variables with an eligible
cutpoint and the cutpoint uniform over its eligible ones; and a tree with a
leaf of fewer than `min_leaf_n` training rows has prior mass zero. The
package's pointer-based sampler targets the same posterior with
`bart(X, y; max_depth, min_leaf_n, constraint_policy =
:globally_conditioned_prior)`.

## Using it

```jldoctest fixeddepth
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.0:0.025:1.975), 80, 1);

julia> y = ifelse.(vec(X) .< 1, -1.0, 1.0);

julia> fit = bart_fixed_depth(X, y; max_depth = 2, ntrees = 20, nburn = 100, nsave = 100,
           nchains = 2, seed = 11)
FixedDepthFit(100 draws x 2 chains, 20 trees of maximum depth 2, Float64)

julia> f = predict(fit, [0.5; 1.5;;]);

julia> f[1] < -0.8 && f[2] > 0.8
true
```

```@docs
FixedDepthSampler
bart_fixed_depth
FixedDepthFit
sample!(::FixedDepthSampler, ::Any)
fitted(::FixedDepthSampler)
tree_depths(::FixedDepthSampler)
predict(::FixedDepthFit, ::Any)
fitted(::FixedDepthFit)
sigma(::FixedDepthFit)
```

## What a sweep does

As in bartz, a sweep first proposes one move for every tree, from the tree's
structure alone: with probability one half (one if only one kind is
possible) a grow of a growable leaf chosen with probability proportional to
the split probability of its depth, with a variable and cutpoint drawn from
the eligible ones, or else a prune of a node whose children are both leaves,
chosen uniformly. Then, tree by tree, one pass over the rows applies the
previous tree's decision to the residuals and the cached leaf indices and
sums the residuals by leaf of the current tree (routing the rows of a
proposed grow), the move is accepted or rejected by its Metropolis-Hastings
ratio with the leaves integrated out, and all the tree's leaves are drawn
from their normal conditionals. A grow that would leave a leaf with fewer
than `min_leaf_n` rows is rejected. A final pass gives the sum of squared
residuals for the inverse-gamma draw of the noise variance. Every
`refresh_every` sweeps the residuals are recomputed from the trees.

The transition and prior terms of the ratio and the likelihood ratio are
checked against an independent enumeration of every move on small supports,
and the chain against exact posteriors with the noise variance integrated
(`test/test_fixed_depth.jl`).

## GPU and other KernelAbstractions backends

With KernelAbstractions loaded, `device` may be any KernelAbstractions
backend: the passes over the rows and the sums over trees of prediction then
run as kernels on it. It has been developed and tested on Apple GPUs through
Metal.jl, which supports `Float32` only:

```julia
using BayesianAdditiveRegressionTrees, KernelAbstractions, Metal

fit = bart_fixed_depth(X, y; float_type = Float32, device = MetalBackend())
predict(fit, Xnew; device = MetalBackend())
```

`device = KernelAbstractions.CPU()` runs the same kernels on the CPU. The
per-tree decisions (the ratio, acceptance and leaf draws) are made on the
host from the reduced sums, and every reduction has a fixed order that
depends only on the number of rows. A seed therefore gives the same chain,
bit for bit, on the GPU and on the CPU backend; the test suite checks this
on Metal. The host loops (`device = nothing`) sum the rows in another order,
so their chain for the same seed is different, though of the same model.
Prediction sums over trees in tree order on every backend and equals the
host's bit for bit. Each tree costs one synchronization between host and
device per sweep, so the GPU pays off only for large numbers of rows; the
measurements are in the repository's benchmark reports. Other GPU backends
are untested.
