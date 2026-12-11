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
is used. The package does not fit a propensity model for you. A logical
treatment (`false`/`true`) is the 0/1 treatment. A treatment that takes one
value on every training row, or a column of a treatment matrix that does, is
refused with an `ArgumentError`: the effect of a treatment that never varies
cannot be estimated from the data. [`cate`](@ref)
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
predict(::BCFFit, ::AbstractMatrix, ::AbstractVecOrMat)
fitted(::BCFFit)
sigma(::BCFFit)
credible_interval(::BCFFit, ::AbstractMatrix, ::AbstractVecOrMat)
posterior_predictive(::BCFFit, ::AbstractMatrix, ::AbstractVecOrMat)
predictive_interval(::BCFFit, ::AbstractMatrix, ::AbstractVecOrMat)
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

Only the effect ``(b_1 - b_0)\,\tilde\tau(x)`` is identified: ``b_0``,
``b_1`` and the treatment forest's leaf scale are identified neither in sign
nor in scale (the data cannot tell the coding ``c\,b`` with the forest
``\tilde\tau / c`` from ``b`` with ``\tilde\tau``, for any ``c \ne 0``).
After the conditional draw, every sweep therefore moves the coding along
that scale by an exact generalized Gibbs step, rescaling the part of the
treatment forest that the data see, and then shifts ``b_0`` and ``b_1``
together with the prognostic forest's level, and with the random
intercepts' mean when there are any, by an exact Gaussian step
(`fit.coding_update` records `:scale_shift`). With a sampled treatment leaf
scale the scale move is made twice: first with every leaf and the leaf
variance, then on the part the data see with the new leaf variance held
(`:scale_shift_composed`). The sign is never changed.
Read `fit.b0` and `fit.b1` as the coding of each draw, not as estimates of
an identified quantity; the effect is read through [`cate`](@ref) and
[`ate`](@ref).

``b_0``, ``b_1`` and the prognostic forest are not individually identified
under adaptive coding either. The data see the control arm's mean
``\mu(x) + b_0\,\tilde\tau(x)``, not how it is split between the prognostic
forest and ``b_0\,\tilde\tau``. Moving ``b_0`` and ``b_1`` together by
``e`` while the forest absorbs ``-e\,\tilde\tau(x)`` leaves the likelihood
nearly unchanged, and the sampler crosses that direction slowly: the shift
move above carries the forest's level along, but not the rest of
``e\,\tilde\tau(x)``. So `fit.b0`, `fit.b1` and the stored prognostic forest
(its level, for example) mix more slowly than the identified functionals,
and their R-hat and effective sample sizes can look poor while those of
[`cate`](@ref), [`ate`](@ref) and `predict` are good. On simulated data
(1,000 rows, the default 200 and 50 trees, random intercepts in 5 or 50
groups), 4 chains of 20,000 draws gave a bulk effective sample size of 26
to 39 per 1,000 draws for ``b_0``, ``b_1`` and the forest's level (lag-1
autocorrelations 0.71 to 0.93), against more than 400 for the average
treatment effect (benchmark report `bcf-ratio-direction-2026-12-09.md` in
`benchmark/reports/`).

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

## Where the propensity enters, and separate covariates

`include_pi` places the propensity, as the last predictor, in the prognostic
forest (`:control`, the default with a propensity, as in the paper), in the
treatment forest (`:moderate`), in both (`:both`) or in neither (`:none`, the
default and the only value with `propensity = nothing`). `x_moderate` gives
the treatment forest its own covariates, a matrix with one row per row of
`X`; `X` then holds the prognostic forest's. These are the options of R
`bcf` 2.0.2, which also accepts an unrecognised `include_pi` and treats it
as `"none"`; here any value other than the four symbols, or a propensity
with `:none`, is an error. `predict`, `credible_interval`,
`posterior_predictive` and `predictive_interval` then take `x_moderate`,
and [`cate`](@ref) takes the treatment forest's covariates with
`propensity` when that forest uses it.

```jldoctest bcf
julia> sep = bcf(X, z, y; propensity = fill(0.5, 100), include_pi = :both,
           x_moderate = hcat(X, X .^ 2), ntrees_mu = 20, ntrees_tau = 10, nsave = 50,
           nburn = 50, seed = 1);

julia> size(cate(sep, [0.1 0.01; 0.9 0.81]; propensity = [0.5, 0.5]))
(2, 50)
```

## Half-Cauchy and half-normal scales

Hahn, Murray and Carvalho (2020, section 5.2) put a half-Cauchy prior on
the scale of the prognostic function and a half-normal prior on that of the
treatment effect, and R `bcf` samples both by parameter expansion
(`use_muscale`, `use_tauscale`). `sample_leaf_scale_mu = :half_cauchy`
writes the prognostic function as ``m f(x)`` with ``m \sim N(0, 1)`` and the
leaves of ``f`` ``N(0, s^2/\delta)`` given
``\delta \sim \mathrm{Gamma}(1/2, \text{rate } 1/2)``, ``s^2`` the fixed leaf
variance; the leaf standard deviation ``|m| s / \sqrt\delta`` of ``m f`` is
then half-Cauchy with scale ``s``. After the two forest blocks (and the
coding) a sweep draws ``m`` from its normal conditional, a regression of
``y^* - \tau(x) z`` on ``f`` without intercept, and then

```math
\delta \mid \cdot \sim \mathrm{Gamma}\!\left(\frac{1 + L}{2},\;
\text{rate } \frac{1}{2}\Bigl(1 + \frac{1}{s^2}\sum_\ell f_\ell^2\Bigr)\right),
```

both exact conditional updates. `sample_leaf_scale_tau = :half_normal` is the
adaptive coding above with the treatment forest's leaf standard deviation
divided by the median of ``|N(0, 1)|`` (0.67449), so that the leaf standard
deviation ``|b_1 - b_0| d`` of the effect is half-normal with median the
fixed one. The draws of ``m`` and ``\delta`` are `fit.mu_multiplier` and
`fit.mu_precision`; [`leaf_scale`](@ref leaf_scale(::BCFFit, ::Symbol))
returns the leaf standard deviations of ``m f`` and of the effect.

`half_cauchy_update = :bcf` replaces the draw of ``\delta`` by R `bcf`
2.0.2's update, whose rate is ``(1 + \delta S)/2`` with the current
``\delta`` (``S`` the sum above over ``s^2``). **It does not sample the
half-Cauchy model**: with no data ``\delta`` stays near one instead of
following its chi-squared prior, so the prognostic scale is in effect
half-normal. It is offered only to reproduce bcf.

```jldoctest bcf
julia> hc = bcf(X, z, y; propensity = fill(0.5, 100), ntrees_mu = 20, ntrees_tau = 10,
           nsave = 50, nburn = 50, seed = 1, sample_leaf_scale_mu = :half_cauchy,
           sample_leaf_scale_tau = :half_normal);

julia> hc.adaptive_coding, size(hc.mu_precision)
(true, (50, 1))
```

The checks: the two conditionals in closed form; the long-run frequencies
and scalar posterior means of a one-tree problem against its exact joint
posterior, with the scale ``m^2/\delta`` (an ``F(1, 1)`` variable a priori)
and ``\sigma^2`` integrated by quadrature; a Geweke joint-distribution test
of the whole sweep with both scales, whose negative control (bcf's update)
fails; and a run with no data, in which the exact update keeps the
chi-squared prior of ``\delta`` and bcf's does not.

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
instead (above). The draws are read with
[`leaf_scale`](@ref leaf_scale(::BCFFit, ::Symbol)). The checks are a Geweke
joint-distribution test of the whole sweep with both scales sampled (its
negative control, the hyperparameters halved, fails) and the bit-identity
of that sweep with `bcf`.

Not offered: R `bcf`'s fixed coding ``-1/2, +1/2`` without a learned
treatment scale. Grow-from-root warm-start sweeps of both forests are
offered (`ngfr`, `num_features_subsample_mu`, `num_features_subsample_tau`;
see [Grow-from-Root Warm Starts](gfr.md)), but not with a sampled leaf scale
or the half-Cauchy scale.

The treatment intercept, probit outcomes, several treatments, random
effects, variance forests, potential outcomes, extrapolation beyond the
overlap and StochTree's `bcf()` are on
[Causal Forest Extensions](causal_forests_extensions.md).
