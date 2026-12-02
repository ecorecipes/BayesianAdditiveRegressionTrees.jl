# Grow-from-Root Warm Starts

Grow-from-root is the tree sampler of XBART (He and Hahn, 2023): instead of
proposing a small change to a tree and accepting or rejecting it, it discards
the tree and grows a new one from the root, choosing at every node between
stopping and each possible split in proportion to its posterior weight given
that the children are leaves. A few such sweeps move an ensemble far from
its starting point, which is what a Markov chain started from root-only
trees spends its burn-in on.

!!! warning "Grow-from-root is approximate"
    A grow-from-root sweep does not leave the posterior invariant. Its draws
    are not posterior draws, and nothing is claimed about their
    distribution. Use it to start a chain, then run the exact sampler:
    [`sample!`](@ref) sweeps are Metropolis-within-Gibbs steps that target
    the posterior whatever state they start from.

## Using it

Grow-from-root works on a [`BARTSampler`](@ref):

```jldoctest gfr
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.0:0.05:1.95), 40, 1); y = sin.(3 .* vec(X));

julia> sampler = BARTSampler(X, y; ntrees = 10, seed = 3);

julia> grow_from_root!(sampler, 5);    # approximate: a warm start

julia> sample!(sampler, 200);          # exact sweeps from there

julia> sampler.nsweeps
205
```

Keep draws only from the exact sweeps that follow.

[`bart`](@ref) does the same in every chain with `ngfr`, the number of
grow-from-root sweeps run before the `nburn` exact sweeps (StochTree calls
it `num_gfr`). The grow-from-root sweeps are never saved, and the run's
record ([`TransitionConfig`](@ref)) states them, so the fit can be
reproduced from it:

```jldoctest gfr
julia> fit = bart(X, y; ntrees = 10, ngfr = 5, nburn = 100, nsave = 100, seed = 3);

julia> fit.transition.ngfr, fit.transition.adaptation, fit.nsweeps
(5, :grow_from_root_warm_start, [205])
```

```@docs
grow_from_root!
```

The grow-from-root sweeps are not among the retained draws. For trace plots
of the warm-up, `bart(...; keep_gfr = true, keep_burnin = true)` also keeps
a draw after each grow-from-root and each burn-in sweep (StochTree's
`keep_gfr` and `keep_burnin`), apart from the retained draws, which do not
change; [`warmup_draws`](@ref) reads them.

```jldoctest gfr
julia> warm = bart(X, y; ntrees = 10, ngfr = 5, nburn = 100, nsave = 100, seed = 3,
           keep_gfr = true, keep_burnin = true);

julia> warm.sigma == fit.sigma, length(warmup_draws(warm).phase)
(true, 105)
```

```@docs
warmup_draws
```

## What a sweep does

For each tree in turn, the fit of the other trees is removed from the
response and the tree is grown again from the root. At a node ``u`` at depth
``d`` with rows ``R_u`` and at least one legal rule, the options are weighed

```math
\text{no split: } (1 - p_u)\, L(R_u), \qquad
(v, c):\ p_u\, \pi_u(v, c)\, L(R_{u,\text{left}})\, L(R_{u,\text{right}}),
```

where ``p_u`` is the split probability of the tree prior at the node,
``\pi_u(v, c)`` the prior mass of the rule (see [The BART Model](model.md))
and ``L`` the integrated Gaussian likelihood of a leaf. One option is drawn
in proportion to its weight, and after a split both children are treated
the same way. Then every leaf value and the noise variance are drawn from
their conditionals, as in an MCMC sweep, and for a probit model the latent
variables and for a Dirichlet split prior the split probabilities are
updated first and last as there.

The likelihood factors depend on a child's rows only through their weight
total and weighted sum, so each variable's rows are binned once by grid code
and every cutpoint's statistics are prefix sums over the bins.

Two properties are tested:

- the option weights at every node of small problems equal those of an
  independent enumeration, to ``10^{-12}``, and the trees the sampler grows
  occur with the probabilities that enumeration gives;
- without the likelihood, the recursion is the generative definition of the
  tree prior: the probability of every tree equals its prior probability.

## In the other models

The same warm start is offered, through the keyword `ngfr`, by
[`bart_basis`](@ref) (and `grow_from_root!` on a [`BasisSampler`](@ref)),
[`bcf`](@ref), [`bart_random_effects`](@ref), [`bart_heteroskedastic`](@ref)
and [`bart_cloglog`](@ref). In each, ``L`` is the integrated likelihood of a
leaf under that model's own leaf prior, conditional on everything outside
the tree being grown:

| Model | Leaf likelihood ``L`` in the split weights |
| :---- | :---- |
| `bart_basis`, the treatment forest of `bcf` | the leaf's coefficients integrated against their normal prior (a linear-model marginal likelihood) |
| the prognostic forest of `bcf`, `bart_random_effects`, the mean ensemble of `bart_heteroskedastic` | the constant Gaussian leaf above, on the response with the other model terms removed (and the variance ensemble's precision weights) |
| the variance ensemble of `bart_heteroskedastic` | the leaf's inverse-gamma variance multiplier integrated out |
| `bart_cloglog` | the leaf's gamma prior integrated out given the latent variables of the model's data augmentation |

After a tree is grown its leaf parameters are drawn from their
conditional, and the other blocks of the model (noise variance, random
effects, latent variables and cutpoints) are updated as in an exact sweep.
The sweeps are never kept; each fit records them (`fit.ngfr`). They cannot
be combined with a sampled leaf scale.

```jldoctest gfr
julia> w = repeat([-1.0, 1.0], 20);

julia> basis_fit = bart_basis(X, y .* w, w; ntrees = 5, ngfr = 3, nburn = 50, nsave = 50,
           seed = 3);

julia> basis_fit.ngfr
3
```

## Feature subsampling

`num_features_subsample = m` (StochTree's option of the same name) grows
each tree of a grow-from-root sweep from `m` predictors only, drawn afresh
for every tree without replacement and in proportion to their weights in the
tree prior; the tree prior is restricted to them for that tree. The exact
sweeps that follow use every predictor. `bcf` has one per forest
(`num_features_subsample_mu`, `num_features_subsample_tau`) and
`bart_heteroskedastic` one for its variance ensemble
(`variance_num_features_subsample`). In [`bart`](@ref) it is part of the
run's record:

```jldoctest gfr
julia> X3 = hcat(X, reverse(X; dims = 1), X .^ 2);

julia> sub = bart(X3, y; ntrees = 10, ngfr = 5, num_features_subsample = 2, nburn = 50,
           nsave = 50, seed = 3);

julia> sub.transition.num_features_subsample
2
```

## The no-split multiplier

XBART's papers weigh "no split" against the splits so that, without the
likelihood, a node splits with the probability of the BART tree prior, and
note that "an additional multiplier could be used here to encourage or
discourage tree growth" (He, Yalov and Hahn, 2019). `nosplit_penalty = κ`
is that multiplier: the weight of "no split" becomes
``\kappa (1 - p_u) L(R_u)``. Above one the sweeps grow smaller trees, below
one larger ones; without the likelihood a node splits with probability
``p_u / (p_u + \kappa (1 - p_u))``. It changes the warm start only: the exact
sweeps that follow target the same posterior whatever its value. It is a
keyword of [`grow_from_root!`](@ref) and of [`bart`](@ref) (recorded in the
run's [`TransitionConfig`](@ref) when it is not one), `bcf` has one per
forest (`nosplit_penalty_mu`, `nosplit_penalty_tau`), and
[`bart_basis`](@ref), [`bart_random_effects`](@ref) and
[`bart_cloglog`](@ref) take `nosplit_penalty` and
[`bart_heteroskedastic`](@ref) one per ensemble (`nosplit_penalty`,
`variance_nosplit_penalty`), each recorded in the fit. Every one of them
needs `ngfr > 0` unless it is one.

```jldoctest gfr
julia> small = bart(X, y; ntrees = 10, ngfr = 5, nosplit_penalty = 4.0, nburn = 50,
           nsave = 50, seed = 3);

julia> small.transition.nosplit_penalty
4.0
```

## StochTree's grow-from-root

StochTree's grow-from-root sampler differs from this one in two ways: every
candidate (predictor, cutpoint) pair has the same prior mass, so predictors
with more distinct values are favoured, and the candidates are the distinct
values of the node, thinned when the node has more than a set number of
observations. A port of it, checked bit for bit against the engine, is part
of the [Compatibility Mode](compat.md).
