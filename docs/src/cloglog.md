# Complementary Log-Log Outcomes

[`bart_cloglog`](@ref) fits BART to a binary or ordinal outcome with the
complementary log-log link. With the ``K`` categories in order, category
``k`` "happens" with the discrete hazard
``1 - \exp(-\exp(g_k + \eta(x)))`` given that no earlier one did, so that

```math
P(Y \le k \mid x) = 1 - \exp\bigl(-e^{\eta(x)}\, c_k\bigr),
\qquad c_k = e^{g_1} + \dots + e^{g_k},\quad g_1 = 0,
```

and ``\operatorname{cloglog} P(Y \le k \mid x) = \log c_k + \eta(x)``: a
grouped proportional-hazards model, with ``\eta`` a sum of trees. For two
categories, ``P(Y = \text{first label} \mid x) = 1 - \exp(-e^{\eta(x)})``.
This is the model of StochTree's `OutcomeModel(link = "cloglog")`.

## Using it

```jldoctest cloglog
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.005:0.01:0.995), 100, 1);

julia> y = [x < 0.3 ? 1 : x < 0.7 ? 2 : 3 for x in vec(X)];

julia> fit = bart_cloglog(X, y; ntrees = 10, nsave = 200, nburn = 200, seed = 1)
CloglogFit(200 draws, 10 trees, 3 categories)

julia> p = predict(fit, [0.1; 0.9;;]);

julia> p[1, 1] > 0.5, p[2, 3] > 0.5
(true, true)
```

Labels are integers whose distinct values are consecutive (0 and 1, or 1 to
5, ...); column ``k`` of the results is `fit.labels[k]`.
[`class_probabilities`](@ref) gives the posterior mean and a credible
interval of every category's probability at given rows; `predict(fit, X)`
and `fitted(fit)` the posterior means (rows by categories, each row summing
to one).

```@docs
bart_cloglog
CloglogFit
class_probabilities(::CloglogFit, ::Any)
predict(::CloglogFit, ::AbstractMatrix)
fitted(::CloglogFit)
```

## The prior and a sweep

A leaf ``\lambda`` has ``e^{\lambda} \sim \text{Gamma}(a, \text{rate } b)``
(`leaf_shape`, `leaf_rate`) and each free increment
``e^{g_k} \sim \text{Gamma}(a_g, \text{rate } b_g)`` (`cutpoint_shape`,
`cutpoint_rate`, default 2 and 2, StochTree's). By default
``a = m/c^2 + 1/2`` and ``b = m/c^2`` for ``m`` trees and
``c = 1.5`` (`leaf_prior_calibration`): a sum of ``m`` log-gamma leaves then
has mean ``m(\psi(a) - \log b) \approx 0`` and variance
``m\,\psi'(a) \approx c^2``, the calibration StochTree uses for its variance
forest. StochTree's cloglog model instead fixes ``a = b = 2`` whatever ``m``,
which gives ``\eta`` the prior mean ``m(\psi(2) - \log 2) \approx -0.27\,m``;
`leaf_shape = 2, leaf_rate = 2` reproduces it.

The sampler is exact data augmentation. For a label below the last,
``1 - e^{-r} = \int_0^1 r e^{-r z}\, dz`` with ``r = e^{g_y + \eta}``, so with a
latent ``z_i \in (0, 1)`` every conditional is in closed form. A sweep draws

1. every latent ``z_i`` from an exponential with rate ``e^{g_{y_i} + \eta(x_i)}``
   truncated to ``(0, 1)``;
2. every tree in turn, with the others fixed: with
   ``w_i = e^{\eta_{-t}(x_i)} ([y_i < K]\, z_i e^{g_{y_i}} + s_{y_i})``,
   ``s_y = \sum_{j < y} e^{g_j}``, a leaf with rows ``S`` and ``S_<`` of them
   below the last category has ``e^{\lambda} \mid \cdot \sim
   \text{Gamma}(a + S_<, b + \sum_S w_i)``; the structure is updated by the
   package's grow and prune step with the integrated likelihood
   ``a \log b - \log\Gamma(a) + \log\Gamma(a + S_<) - (a + S_<) \log(b + \sum_S w_i)``,
   then the leaves are drawn;
3. every free increment, ``e^{g_k} \mid \cdot \sim \text{Gamma}(a_g + A_k,
   b_g + B_k)`` with ``A_k`` the count of label ``k`` and
   ``B_k = \sum_{y = k} z e^{\eta} + \sum_{y > k} e^{\eta}``.

These are checked without the package's code: each conditional against its
law; the exact posterior over the trees of a one-tree binary model (whose
leaves integrate in closed form) and over the trees and the free increment of
a one-tree three-category model; and the recovery of class probabilities.

Grow-from-root warm-start sweeps are offered (`ngfr`, see
[Grow-from-Root Warm Starts](gfr.md)): the latent variables, then every tree
regrown from the root with its leaf's gamma prior integrated out given the
latents, then the increments.

Not offered: observation weights, change and swap moves, random effects.

## StochTree's cloglog model

The [Compatibility Mode](compat.md) profile reproduces StochTree 0.4.5's
cloglog model for binary and ordinal outcomes by MCMC and by grow-from-root
sweeps followed by MCMC (`Compat.sample_cloglog`); whole runs from the
engine's seed are identical in every forest, linear predictor and cutpoint on
the machine that generated the fixtures, with the system's `exp`, `log`,
`log1p` and `expm1`. The engine ignores its `cloglog_leaf_prior_shape` and
`cloglog_leaf_prior_scale` options (both priors are fixed at 2 and 2), draws
the first increment and then overwrites it with zero, and resets the latent
variables to zero before the chain; see the divergence register.

```@autodocs
Modules = [BayesianAdditiveRegressionTrees.Compat]
Pages = ["stochtree/cloglog.jl"]
```
