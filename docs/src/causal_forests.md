# Bayesian Causal Forests

A Bayesian causal forest (Hahn, Murray and Carvalho 2020) estimates how the
effect of a treatment ``z`` on a response varies with covariates ``x``. It
writes the response as a prognostic function plus a treatment effect times
the treatment,

```math
y_i = \mu(x_i, \hat\pi_i) + \tau(x_i)\, z_i + \varepsilon_i,
\qquad \varepsilon_i \sim N(0, \sigma^2),
```

with a separate sum of trees for each. The prognostic forest ``\mu`` sees an
estimate ``\hat\pi`` of the propensity (``P(z = 1 \mid x)``, or for a
continuous treatment ``E[z \mid x]``), which guards against the confounding
that regularizing a single forest induces; the treatment forest ``\tau`` has
fewer, shallower trees (depth prior ``0.25 (1 + d)^{-3}``), which shrinks the
effect towards homogeneity. ``\tau(x)`` is the conditional average treatment
effect (CATE) of one unit of treatment. This is the model of StochTree's
`bcf()`.

## Using it

```jldoctest bcf
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.005:0.01:0.995), 100, 1); z = repeat([0.0, 1.0], 50);

julia> y = sin.(3 .* vec(X)) .+ (1 .+ vec(X)) .* z .+ 0.1 .* cos.(97 .* (1:100));

julia> fit = bcf(X, z, y; propensity = fill(0.5, 100), ntrees_mu = 20, ntrees_tau = 10,
           nsave = 200, nburn = 200, seed = 1)
BCFFit(200 draws, 20 prognostic trees, 10 treatment trees)

julia> effect = vec(sum(cate(fit, [0.1; 0.9;;]); dims = 2)) ./ 200;

julia> effect[2] > effect[1]       # the effect grows with x
true
```

`propensity` is a required keyword: pass the estimated propensities (they
become a predictor of the prognostic forest) or `nothing` to state that none
is used. The package does not fit a propensity model for you. [`cate`](@ref)
returns the draws of ``\tau(x)`` at given rows (rows by draws); [`ate`](@ref)
the draws of the average of ``\tau`` over the training rows (or a subset,
such as the treated rows for the effect on the treated);
`predict(fit, X, Z; propensity)` and `fitted(fit)` the posterior mean of
``\mu + \tau z``; `sigma(fit)` the draws of ``\sigma``.

```@docs
bcf
BCFFit
cate
ate
predict(::BCFFit, ::AbstractMatrix, ::AbstractVector)
fitted(::BCFFit)
sigma(::BCFFit)
credible_interval(::BCFFit, ::AbstractMatrix, ::AbstractVector)
posterior_predictive(::BCFFit, ::AbstractMatrix, ::AbstractVector)
predictive_interval(::BCFFit, ::AbstractMatrix, ::AbstractVector)
leaf_scale(::BCFFit, ::Symbol)
```

## Adaptive coding and variances by arm

Two options of the XBCF model (Krantsevich, He and Hahn, 2023) apply to a
binary treatment.

`adaptive_coding = true` writes the treatment term as ``b_{z_i}\,
\tilde\tau(x_i)`` with ``b_0, b_1 \sim N(0, 1/2)`` independently (the
adaptive coding of Hahn, Murray and Carvalho, 2020, section 5.3). The effect
is ``(b_1 - b_0)\,\tilde\tau(x)``, and its prior no longer depends on which
arm is called treated. ``b_0`` and ``b_1`` are drawn at every sweep from
their normal conditionals given both forests and ``\sigma^2``, an exact
Gibbs step; their draws are `fit.b0` and `fit.b1`, and [`cate`](@ref),
`predict` and the other verbs include them.

`arm_variances = true` gives each arm its own noise variance,
``\varepsilon_i \sim N(0, \sigma_{z_i}^2)``, both with the noise prior of
the common one and drawn from their inverse-gamma conditionals. `fit.sigma`
then holds the control arm's draws and `fit.sigma1` the treated arm's.

```jldoctest bcf
julia> coded = bcf(X, z, y; propensity = fill(0.5, 100), ntrees_mu = 20, ntrees_tau = 10,
           nsave = 200, nburn = 200, seed = 1, adaptive_coding = true,
           arm_variances = true);

julia> size(coded.b0), size(coded.sigma1)
((200, 1), (200, 1))
```

Both are tested against the exact joint posterior of a one-tree problem with
``b_0, b_1`` (or both variances) integrated by quadrature.

## The prior and a sweep

Both forests use the package's tree prior and leaf prior on the transformed
scale of [`bart`](@ref): ``N(0, 0.25 / (k^2 m))`` per leaf for ``m`` trees,
with `k_mu`, `ntrees_mu` (default 2 and 200) for the prognostic forest and
`k_tau`, `ntrees_tau` (default 2 and 50) for the treatment forest, whose
leaves are coefficients on the treatment. ``\sigma^2`` has the noise prior of
[`bart`](@ref).

A sweep has two blocks, each an exact conditional update:

1. the prognostic trees and ``\sigma^2`` given ``\tau``: one sweep of a
   [`BARTSampler`](@ref) on ``[X\ \hat\pi]`` whose offset is ``\tau(x_i) z_i``
   ([`set_offset!`](@ref));
2. the treatment trees given ``\mu`` and ``\sigma^2``: one sweep of a
   [`BasisSampler`](@ref) on ``X`` with basis ``z`` and the partial
   residual ``y^* - \mu(x)``.

These are checked without the package's code: the long-run frequencies of
the joint state of one prognostic and one treatment tree on a small support,
and the posterior mean of ``\sigma^2``, against the exact posterior with every
leaf integrated (the dense normal of the whole response) and ``\sigma^2``
integrated numerically; and the recovery of heterogeneous effects of a binary
and of a continuous treatment.

## Sampled leaf scales

With `sample_leaf_scale_mu = true` (or an [`InverseGammaLeafScale`](@ref))
the leaf variance ``\tau_\mu^2`` of the prognostic forest has an
inverse-gamma prior, by default with shape 1.5 and harmonic mean the fixed
value above, and the first block ends with a draw of it from

```math
\tau_\mu^2 \mid \cdot \sim \mathrm{InverseGamma}\!\left(a + \frac{L_\mu}{2},\;
b + \frac{1}{2}\sum_\ell \mu_\ell^2\right),
```

with ``L_\mu`` the number of prognostic leaves; `sample_leaf_scale_tau` does
the same for the treatment forest at the end of the second block. Both are
exact conditional updates. StochTree's `bcf()` samples the prognostic
scale and not the treatment scale by default, with an inverse-gamma prior
of the same form; Hahn, Murray and Carvalho (2020) use a half-Cauchy prior
on the prognostic scale and a half-normal prior on the treatment scale
instead, which the package does not implement. The draws are read with
[`leaf_scale`](@ref leaf_scale(::BCFFit, ::Symbol)). The checks are a Geweke
joint-distribution test of the whole sweep with both scales sampled (its
negative control, the hyperparameters halved, fails) and the bit-identity
of that sweep with `bcf`.

Not offered: a treatment intercept, adaptive coding of a binary treatment,
several treatment columns, random effects or a variance forest with it.
Grow-from-root warm-start sweeps of both forests are offered (`ngfr`,
`num_features_subsample_mu`, `num_features_subsample_tau`; see
[Grow-from-Root Warm Starts](gfr.md)), but not with a sampled leaf scale.

## StochTree's `bcf()`

The [Compatibility Mode](compat.md) profile reproduces StochTree 0.4.5's
`bcf()` for a continuous outcome and one treatment column, by MCMC and by
grow-from-root sweeps followed by MCMC, with `sample_intercept = FALSE`,
`adaptive_coding = FALSE` and a supplied propensity (or none): with its
defaults the engine draws the intercept and the codings with R's own
generator and fits an internal propensity model, which the profile does not
reproduce. Whole runs from the engine's seed are identical in every forest,
fit and variance on the machine that generated the fixtures. The engine
subtracts each starting forest from the residual twice, and in grow-from-root
sweeps it records the treatment forest's leaf scale without using it; the
profile reproduces both (see the divergence register).

```@autodocs
Modules = [BayesianAdditiveRegressionTrees.Compat]
Pages = ["stochtree/bcf.jl"]
```
