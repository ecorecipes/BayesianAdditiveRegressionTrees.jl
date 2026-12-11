# Random Effects

Observations often come in groups (schools, sites, patients measured
repeatedly) whose levels differ in ways the predictors do not capture.
[`bart_random_effects`](@ref) adds a random effect per group to BART:

```math
y_i = c + s\,\bigl(f(x_i) + w_i^\top b_{g(i)}\bigr) + \varepsilon_i,
\qquad \varepsilon_i \sim N(0, \sigma^2),
```

where ``f`` is the tree ensemble on the transformed scale (``c`` and ``s``
the response transform of [`bart`](@ref)), ``g(i)`` the group of observation
``i``, ``w_i`` a row of a random-effects basis (a column of ones gives random
intercepts; a second column ``z_i`` gives random slopes on ``z``) and
``b_g`` the random effects of group ``g``. This is StochTree's
`rfx_group_ids_train` and `rfx_basis_train`.

## Using it

```jldoctest rfx
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.0:0.0125:0.9875), 80, 1);

julia> school = repeat(["north", "east", "south", "west"], 20);

julia> level = Dict("north" => 1.0, "east" => -1.0, "south" => 0.5, "west" => -0.5);

julia> y = sin.(3 .* vec(X)) .+ [level[g] for g in school];

julia> fit = bart_random_effects(X, y, school; ntrees = 10, nsave = 300, nburn = 300, seed = 1)
RandomEffectsFit(300 draws, 10 trees, 4 groups, 1 basis column)

julia> fit.labels
4-element Vector{Any}:
 "east"
 "north"
 "south"
 "west"

julia> b = vec(sum(random_effects(fit); dims = 3)) ./ 300;   # posterior means

julia> round(b[2] - b[1]; digits = 1)    # north minus east; the truth is 2
2.0
```

[`random_effects`](@ref) returns the draws of ``b_g`` in original units
(component, group, draw), with the groups in the order of `fit.labels`, the
sorted labels. `predict(fit, X, groups; basis)` and `fitted(fit)` give the
posterior mean of the whole mean function, trees and random effects; a
prediction for a group that was not in the training data is an error.

The random effects and the forest share the overall level: a constant added
to every ``b_g`` and subtracted from ``f`` leaves the model unchanged, and
the prior on ``b_g`` (mean zero) is what separates them. Differences between
groups are identified by the data; the level of a single ``b_g`` is a
posterior compromise. Compare groups through differences of their effects,
as above, or through `predict`.

Along that ridge a sampler that moves one block at a time is slow: the
forest's level and the effects' mean can only move together by small steps.
Every sweep therefore ends with an exact translation along it (the level
translation): every leaf of tree ``t`` moves by ``w_t\,a\,c`` and the
effects by ``-u\,c`` with ``W u = a`` on every training row, the weights
``w_t = (1/L_t)/\sum_{t'} 1/L_{t'}`` (``L_t`` the leaves of tree ``t``), and
``c`` drawn from its conditional, which involves only the priors because
the likelihood does not change along the line. `fit.level_translation`
records how the direction was found: `:translation` when a column of the
basis is one on every training row (the default basis), `:span` when the
constant is reached only through a combination of its columns (such as
`[1 .- z  z]` for a binary `z`), and `:none` when the basis does not reach
it (then there is no ridge of this kind and no move). The detection is
exact, in real arithmetic on the stored values, with no tolerance: a
complement computed in floating point from decimals, `1 .- x`, may not
qualify even though `x .+ (1 .- x) .== 1.0` holds, so include an all-ones
column, or code indicators as integers, to have the move. It changes the
draws but not the posterior; what it changes is how well the effects
themselves mix (see the vignette on random effects). The same move runs in
[`bart_composite`](@ref) with groups, where it also covers a leaf basis.

```@docs
bart_random_effects
RandomEffectsFit
random_effects
fitted(::RandomEffectsFit)
predict(::RandomEffectsFit, ::AbstractMatrix, ::AbstractVector)
sigma(::RandomEffectsFit)
credible_interval(::RandomEffectsFit, ::AbstractMatrix, ::AbstractVector)
posterior_predictive(::RandomEffectsFit, ::AbstractMatrix, ::AbstractVector)
predictive_interval(::RandomEffectsFit, ::AbstractMatrix, ::AbstractVector)
```

## The prior and a sweep

The random effects are parameterized redundantly, as in StochTree and after
Gelman, van Dyk, Huang and Boscardin (2008):
``b_g = \alpha \odot \xi_g`` with a working parameter
``\alpha \sim N(0, v_\alpha I)``, group parameters
``\xi_g \mid s \sim N(0, \operatorname{diag}(s))`` and variance components
``s_c \sim \text{InvGamma}(a, b)``, all on the transformed scale
(`working_variance` ``= v_\alpha``, `rfx_shape` ``= a``, `rfx_scale` ``= b``,
StochTree's defaults 1, 1 and 1). The implied prior of each component of
``b_g`` is a scale mixture of normals with heavier tails than a normal, and
the working parameter speeds the mixing of the variance components.

A sweep is one sweep of a [`BARTSampler`](@ref) with the current random
effects as known offsets ([`set_offset!`](@ref)), which updates the trees
and the noise variance, and then, given the partial residual
``r = y^* - f``, three conjugate draws: every ``\xi_g`` from its normal
conditional (precision ``\operatorname{diag}(1/s) + D W_g^\top W_g D/\sigma^2``,
``D = \operatorname{diag}(\alpha)``), then ``\alpha`` from its normal
conditional given all groups, then each ``s_c`` from
``\text{InvGamma}(a + G/2,\; b + \sum_g \xi_{cg}^2 / 2)``. The block
then rescales the working parameter, the group parameters and the variance
components along the direction that leaves every group effect unchanged, by
an exact draw whose conditional involves only the priors (the scale move,
`fit.rfx_scale_move`); it changes how fast the group variance mixes, not the
posterior. When the basis
reaches the constant, the level translation above follows: with the trees,
``\alpha``, ``s`` and the leaf variance ``\tau^2`` held, the leaves move by
``w_t a c`` and ``\xi_{jg}`` by ``-u_j c/\alpha_j``, and ``c`` is normal with
precision ``h a^2/\tau^2 + G\sum_j u_j^2/(\alpha_j^2 s_j)`` (``h = 1/\sum_t 1/L_t``)
and mean that precision's inverse times
``-a\Lambda/\tau^2 + \sum_j (u_j/(\alpha_j s_j)) \sum_g \xi_{jg}``
(``\Lambda = \sum_t w_t \sum_l \theta_{t,l}``, the forest's level). It is a
Gibbs step in a reparametrization with unit Jacobian, so the sweep keeps the
posterior.

The move and its detection are checked in the test suite by closed forms
along the move, iid draws from exact Gaussian posteriors with controls
that must fail (a direction along which the likelihood changes, the wrong
units, the wrong scalar ``a``), Geweke joint-distribution tests whose
statistics include the residuals of the data each sweep saw, and an exact
posterior by enumeration with the move in the sweep.

These are checked without the package's code: the two normal conditionals
against Gaussian conditioning of the dense joint distribution; the
inverse-gamma conditional against the log density of the prior and the
likelihood; the stationary distribution of the block against its prior
(with the likelihood removed) and against a posterior computed by
quadrature over the working parameter and the variance component for a
two-group problem. The quadrature test fails (|z| of 5.7, and 7.2 for the
prior) when the variance update of StochTree 0.4.5 is put in its place; see
below.

Grow-from-root warm-start sweeps are offered (`ngfr`,
`num_features_subsample`; see [Grow-from-Root Warm Starts](gfr.md)): the
trees are regrown against the response with the current random effects
removed, then the random effects are drawn as in a sweep.

Not offered here: a probit outcome with random effects, which
[`bart_composite`](@ref) offers (with a leaf basis and a variance forest as
well; see [Composite Models](composite.md)); a logit outcome; single
precision.

## StochTree's random effects

The [Compatibility Mode](compat.md) profile `Compat.StochTree(v"0.4.5")`
reproduces StochTree's random effects with one or two basis columns, by MCMC
and by grow-from-root followed by MCMC (`rfx` argument of `Compat.sample`),
including Eigen's order of operations, which changes with the size of a
group. The profile has no level translation and no scale move: it reproduces
StochTree's draws, and the moves would change them. Two of StochTree's choices differ from the model
above and are reproduced by the profile, not by the native sampler: its update of each
variance component draws from shape ``a + G`` and scale
``b + \sum_g \xi_{cg}^2``, twice the increments of the conditional of the
stated prior; and its prior means of ``\alpha`` and ``\xi_g`` are used only
as starting values (by default zero, so its first update of the group
parameters ignores the data).
