# Heteroskedastic Regression

Ordinary BART assumes one noise variance for every observation. When the
spread of the response changes with the predictors, [`bart_heteroskedastic`](@ref)
learns it with a second sum of trees:

```math
y_i = c + s\,f(x_i) + \varepsilon_i,
\qquad \varepsilon_i \sim N\bigl(0,\; s^2 \sigma^2 \exp(g(x_i))\bigr),
```

where ``f`` is the mean ensemble of [`bart`](@ref) (``c`` and ``s`` the
response transform) and ``g`` a *variance ensemble* of trees whose leaves
``\mu`` add on the log scale, so that ``\exp(g)`` is a product of one factor
per tree. This is the log-linear variance forest of Murray (2021) and the
multiplicative trees of Pratola et al. (2020), and the model of StochTree's
`variance_forest_params`.

## Using it

```jldoctest hetero
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.005:0.01:0.995), 100, 1);

julia> y = sin.(6 .* vec(X)) .+ (0.05 .+ vec(X)) .* cos.(97 .* (1:100));

julia> fit = bart_heteroskedastic(X, y; ntrees = 20, ntrees_variance = 10, nsave = 200,
           nburn = 200, seed = 1)
HeteroskedasticFit(200 draws, 20 mean trees, 10 variance trees)

julia> v = vec(sum(conditional_variance(fit, [0.1; 0.9;;]); dims = 2)) ./ 200;

julia> v[2] > 4 * v[1]       # the noise grows with x
true
```

[`conditional_variance`](@ref) returns the draws of
``s^2 \sigma^2 \exp(g(x))`` at given rows, one column per draw;
`predict(fit, X)` and `fitted(fit)` give the posterior mean of the mean
function, and `posterior_predictive(fit, X)` draws new responses (rows by
draws), from which predictive intervals that widen where the noise is larger
follow.

```@docs
bart_heteroskedastic
HeteroskedasticFit
conditional_variance
fitted(::HeteroskedasticFit)
predict(::HeteroskedasticFit, ::AbstractMatrix)
credible_interval(::HeteroskedasticFit, ::AbstractMatrix)
posterior_predictive(::HeteroskedasticFit, ::AbstractMatrix)
predictive_interval(::HeteroskedasticFit, ::AbstractMatrix)
```

## The prior and a sweep

Each leaf of the variance ensemble has ``\exp(\mu) \sim \text{InvGamma}(a, b)``,
by default ``a = m/c^2 + 1/2`` and ``b = m/c^2`` with ``m`` the number of
variance trees and ``c = 1.5`` (`variance_calibration`), StochTree's
calibration, which gives ``g`` a prior standard deviation of about ``c``.
The variance trees have their own tree prior (`variance_alpha`,
`variance_beta`, `variance_min_leaf_n`, `variance_max_depth`) on the cutpoint
grid of the data. ``\sigma^2`` keeps the noise prior of [`bart`](@ref).

A sweep is one sweep of a [`BARTSampler`](@ref) whose precision weights are
``\exp(-g(x_i))`` ([`set_weights!`](@ref)), which updates the mean trees and
``\sigma^2``, and then, for every variance tree in turn, with the others
fixed: with ``r`` the mean residual and
``s_i = r_i^2 \exp(-g_{-t}(x_i)) / \sigma^2``, a leaf with rows ``S`` has
``\exp(\mu) \mid \cdot \sim \text{InvGamma}(a + |S|/2,\; b + \sum_S s_i / 2)``,
and its integrated likelihood, up to factors common to every partition of the
same rows, is

```math
a \log b - \log\Gamma(a) + \log\Gamma(a + |S|/2) - (a + |S|/2) \log\Bigl(b + \tfrac12 \textstyle\sum_S s_i\Bigr).
```

The tree's structure is updated by the package's grow and prune
Metropolis-Hastings step with that likelihood, and then its leaves are drawn.

These are checked without the package's code: the integrated likelihood of
a leaf against numerical integration over ``\exp(\mu)``; the leaf draws
against the moments of their inverse-gamma conditional; and the long-run
frequencies of the trees of a variance ensemble of one tree against the
exact posterior over every tree of a small support.

Grow-from-root warm-start sweeps of both ensembles are offered (`ngfr`,
`num_features_subsample`, `variance_num_features_subsample`; see
[Grow-from-Root Warm Starts](gfr.md)).

Not offered yet: a variance ensemble with a basis, random effects or a
binary outcome.

## StochTree's variance forest

The [Compatibility Mode](compat.md) profile `Compat.StochTree(v"0.4.5")`
reproduces StochTree's variance forest by MCMC (`variance` argument of
`Compat.sample`), with constant mean leaves and optionally random effects.
StochTree fixes ``\sigma^2`` at the variance of the standardized response
when a variance forest is present (the native model samples it), and keeps
the weights ``\exp(g)`` of the mean forest by repeated `log` and `exp` round
trips rather than recomputing them; the profile reproduces both.
