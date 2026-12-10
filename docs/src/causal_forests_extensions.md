# Causal Forest Extensions

The options of [`bcf`](@ref) beyond the model of
[Bayesian Causal Forests](causal_forests.md). The examples use that page's
data and fit:

```jldoctest bcf
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.005:0.01:0.995), 100, 1); z = repeat([0.0, 1.0], 50);

julia> y = sin.(3 .* vec(X)) .+ (1 .+ vec(X)) .* z .+ 0.1 .* cos.(97 .* (1:100));

julia> fit = bcf(X, z, y; propensity = fill(0.5, 100), ntrees_mu = 20, ntrees_tau = 10,
           nsave = 200, nburn = 200, seed = 1)
BCFFit(200 draws, 20 prognostic trees, 10 treatment trees)
```

## Treatment intercept, probit, several treatments, random effects, a variance forest

On the transformed scale (the latent scale for probit), with ``b_i`` the
treatment basis of row ``i`` (``z_i``, a row of a treatment matrix, or
``b_{z_i}`` with adaptive coding), the full model is

```math
y^*_i = \mu(x_i) + b_i^\top\bigl(\tau_0 + \tau(x_i)\bigr) + w_i^\top \beta_{g(i)}
+ \varepsilon_i, \qquad
\varepsilon_i \sim N\bigl(0, \sigma^2 e^{h(x_i)} / \omega_i\bigr),
```

each part optional, and for a probit outcome
``P(y_i = 1) = \Phi(o + \mu(x_i) + b_i^\top(\tau_0 + \tau(x_i)) + w_i^\top \beta_{g(i)})``.
Every block is an exact conditional update, and the sweep is the one of
[The prior and a sweep](causal_forests.md#The-prior-and-a-sweep) followed by the new blocks:

- **Treatment intercept** (`treatment_intercept = true`):
  ``\tau_0 \sim N(0, V_0 I)``, drawn from
  ```math
  \tau_0 \mid \cdot \sim N(P^{-1} h, P^{-1}), \quad
  P = \frac{I}{V_0} + \sum_i \frac{\lambda_i b_i b_i^\top}{\sigma^2}, \quad
  h = \sum_i \frac{\lambda_i b_i r_i}{\sigma^2},
  ```
  with ``r_i`` the response less every other term and ``\lambda_i`` the row's
  precision. `tau0_prior_variance` is ``V_0`` in squared units of the
  response per squared unit of treatment, by default the sample variance of
  `y`, as in StochTree's `bcf()`. Because only ``\tau_0 + \tau(x)`` enters
  the likelihood, each sweep then also draws a step ``c`` that moves
  ``\tau_0`` to ``\tau_0 + c`` and every leaf of treatment tree ``t`` by
  ``-w_t c``, with ``w_t \propto 1/L_t`` (``L_t`` its number of leaves), an
  exact Gibbs step along that ridge whose conditional involves only the
  priors; `fit.tau0_update` records it as `:translation`.
- **Probit** (`outcome = ProbitOutcome()`): the latent variables of Albert
  and Chib (1993) are drawn at the start of the prognostic block, and every
  later block conditions on them with ``\sigma^2 = 1``. The treatment
  forest's leaf variance is StochTree's calibration from `delta_max` (the
  largest plausible change of ``P(y = 1)`` between the arms, default 0.9),
  ``(\texttt{delta\_max} / (q\,\phi(0)))^2 / m_\tau`` with
  ``q = \Phi^{-1}(0.84135)``, or with `k_tau` the probit calibration of
  [`bart`](@ref). [`cate`](@ref) is on the latent scale; `predict` and
  `fitted` give probabilities, `posterior_predictive` 0/1 labels.
- **Several treatments**: a treatment matrix `Z` (one column per treatment)
  makes every leaf of the treatment forest a vector, with prior
  ``N(0, s^2 I)``; [`cate`](@ref) returns `nrows × q × ndraws`,
  [`ate`](@ref) `ndraws × q`.
- **Random effects** (`groups`, `rfx_basis`, `rfx_shape`, `rfx_scale`,
  `working_variance`): the parameter-expanded block of
  [`bart_random_effects`](@ref) on the partial residual. They are part of
  the mean, not of ``\tau(x)``; [`random_effects`](@ref
  random_effects(::BCFFit)) returns their draws, and `predict` and the other
  verbs take `groups` for their rows. With random intercepts (a column of
  `rfx_basis` equal to one on every training row; the default basis is one),
  only the sum of the prognostic forest's level and the intercepts' mean is
  identified, and each sweep moves the two in opposite directions by an
  exact Gibbs step whose conditional involves only the priors
  (`fit.level_translation` records `:translation`). The group effects that
  `random_effects` returns then share their overall level with the
  prognostic forest, and that level is set by the priors: compare centred
  effects, each group's effect less the mean over the groups. With random
  slopes on the treatment (a
  column of `rfx_basis` equal to a treatment column, such as `[1 z]`; with
  adaptive coding, two of the columns `1`, `z` and `1 - z`), only the sum of
  the treatment term and the random effects is identified, and each sweep moves ``\tau_0``, the
  treatment forest's leaves and the group slopes together by an exact Gibbs
  step along that ridge whose conditional again involves only the priors
  (`fit.rfx_translation` records `:translation`). [`cate`](@ref) and
  [`ate`](@ref) are then the effect for a group at the slopes' prior mean of
  zero, how the effect is divided between them and the slopes being set by
  the priors; for a counterfactual `Z`, pass the random-effects basis
  evaluated at that `Z`. Both directions are also found when `rfx_basis`
  reaches the constant or a treatment column only through a combination of
  its columns, its column span on the training rows (such as `[1 .- z  z]`,
  or `1 .+ z`, which moves the level and the treatment together); the same
  exact translation then runs along them, and the fit records `:span` in
  `level_translation` (a direction of the level alone) or in
  `rfx_translation` (one with a treatment part). The span is computed
  exactly on the stored values, so a complement computed in floating point
  from decimals may not qualify; include an all-ones column or integer-coded
  indicators to have the moves.
- **Variance forest** (`ntrees_variance > 0`, `variance_*`): the
  log-linear forest ``h`` of [`bart_heteroskedastic`](@ref), drawn after the
  prognostic block from the full residual; its precisions
  ``e^{-h(x_i)}`` then weight the other blocks.
  [`conditional_variance`](@ref conditional_variance(::BCFFit, ::AbstractMatrix))
  returns the draws of ``\sigma^2 e^{h(x)}``.

```jldoctest bcf
julia> yb = y .> 1.0;

julia> pb = bcf(X, z, yb; propensity = nothing, outcome = ProbitOutcome(),
           treatment_intercept = true, ntrees_mu = 20, ntrees_tau = 10, nsave = 100,
           nburn = 100, seed = 1)
BCFFit(probit, 100 draws, 20 prognostic trees, 10 treatment trees)

julia> size(pb.tau0), all(0 .< fitted(pb) .< 1)
((1, 100), true)

julia> Z2 = hcat(z, repeat([0.0, 0.0, 1.0, 1.0], 25));

julia> two = bcf(X, Z2, y .- 0.5 .* Z2[:, 2]; propensity = nothing, ntrees_mu = 20,
           ntrees_tau = 10, nsave = 100, nburn = 100, seed = 1, groups = repeat(1:4, 25),
           ntrees_variance = 5);

julia> size(ate(two)), size(random_effects(two)), size(conditional_variance(two, X[1:2, :]; propensity = nothing))
((100, 2), (1, 4, 100), (2, 100))
```

Unsupported combinations are errors that name them: probit with weights,
`arm_variances`, a variance forest, `sample_leaf_scale_tau` or the
half-Cauchy and half-normal scales; a treatment matrix with adaptive coding,
`arm_variances` or `sample_leaf_scale_tau`; a variance forest with
`arm_variances`; a treated variance forest (below) without a variance
forest or with a treatment matrix.

The checks: the intercept's conditional in closed form (log prior plus log
likelihood minus the stated normal density is constant; the two-column
precision and mean equal the dense weighted least-squares solution), and
three Geweke joint-distribution tests of the package's own sweep, whose
stationary distribution is the prior, on tree sizes, leaf values and every
new parameter: a Gaussian model with the intercept, random effects, a
variance forest and weights; a probit model with the intercept, adaptive
coding and random effects; and a treatment matrix of two columns with the
intercept. Each has a negative control that fails (a regeneration that
ignores the weights, a probit regeneration on the wrong latent scale, a
sampler whose intercept prior is doubled). No comparison with StochTree's
`bcf()` for these options has been run.

## A treated variance forest: the heteroskedastic XBCF

With a binary treatment, a variance forest (`ntrees_variance > 0`) and
`ntrees_variance_tau > 0`, the noise variance is

```math
\varepsilon_i \sim N\bigl(0,\; \sigma^2 e^{g(x_i) + z_i h(v_i)} / \omega_i\bigr),
```

with ``g`` the variance forest on the prognostic forest's covariates (with
the propensity when `include_pi` puts it there) and ``h`` a second
log-linear forest on the treatment forest's covariates ``v_i`` that acts on
the treated rows only: its trees partition the treated rows, on the
treatment forest's cutpoints. The noise of the two arms can then differ as
a function of the covariates, which a single variance forest on the
prognostic covariates cannot represent (it does not see the treatment).
`ntrees_variance_tau = 0`, the default, is the single forest.

This is the model of XBART's two variance-tree XBCF samplers
(`XBCF.discrete.heterosk` and `XBCF.discrete.heterosk3`, XBART 1.1: in
precision form a product of gamma leaves, the treated factor only on
treated rows), written from a clean-room specification of that source and
implemented as the exact model with the package's priors, not as the
engine. Differences from the engine, by choice:

- `y` is standardised as everywhere in `bcf`, and ``\sigma^2`` keeps the
  noise prior of [`bart`](@ref); the engine fixes the scale at one, so its
  priors depend on the units of `y`.
- Both forests have the leaf prior of [`bart_heteroskedastic`](@ref),
  ``e^{\mathrm{leaf}} \sim \mathrm{InverseGamma}(a, b)`` with StochTree's
  calibration (``a = m / c^2 + 1/2``, ``b = m / c^2``, ``m`` the forest's
  trees), each settable (`variance_shape_tau`, `variance_scale_tau`,
  `variance_calibration_tau`); the engine hard-codes ``\mathrm{Gamma}(20,
  20)`` for the treated forest's leaves and ignores the arguments meant for
  it.
- The treated forest has its own tree count, tree prior, minimum leaf size,
  depth, feature subsample and no-split multiplier (`ntrees_variance_tau`,
  `variance_alpha_tau`, `variance_beta_tau`, `variance_min_leaf_n_tau`,
  `variance_max_depth_tau`, `variance_num_features_subsample_tau`,
  `variance_nosplit_penalty_tau`); the engine reuses the mean forests'.
- Every block is an exact conditional update: ``g`` given ``h`` is the
  variance-forest block with the known precisions
  ``\omega_i e^{-z_i h(v_i)}``, and ``h`` given ``g`` the same block on the
  treated rows with ``\omega_i e^{-g(x_i)}``. A leaf
  ``\theta = e^{\mathrm{leaf}}`` of either is drawn from
  ``\mathrm{InverseGamma}(a + n/2,\, b + S/2)``, ``S`` the sum over its rows
  of ``r_i^2`` times the known precision times ``e^{-\mathrm{rest}}`` over
  ``\sigma^2`` (``\mathrm{rest}`` the forest's other trees), and the tree
  moves integrate the leaf with the full gamma marginal. The engine's split
  weights truncate ``n/2`` and drop ``a \log b - \log\Gamma(a)``, and its
  prognostic leaf kernel is exact only when its scale ``a`` is one.

Grow-from-root warm-start sweeps (`ngfr`) regrow both forests with the same
integrated likelihood, `variance_nosplit_penalty` and
`variance_nosplit_penalty_tau` multiplying the weight of "no split"; MCMC
follows. Read the variance with
[`conditional_variance(fit, X, Z; propensity, x_moderate)`](@ref
conditional_variance(::BCFFit, ::AbstractMatrix, ::AbstractVector)); the
predictive verbs and [`potential_outcomes`](@ref) use each arm's variance.
The draws of ``h`` are `fit.variance_tau_trees`.

```jldoctest bcf
julia> yh = sin.(3 .* vec(X)) .+ z .+ (0.1 .+ 0.5 .* z .* vec(X)) .* cos.(97 .* (1:100));

julia> het = bcf(X, z, yh; propensity = nothing, ntrees_mu = 20, ntrees_tau = 10,
           ntrees_variance = 5, ntrees_variance_tau = 5, nsave = 100, nburn = 100, seed = 1);

julia> v = conditional_variance(het, [0.9; 0.9;;], [0.0, 1.0]; propensity = nothing);

julia> size(v), length(het.variance_tau_trees[1])
((2, 100), 5)
```

The checks are analytic and exhaustive only. No comparison with XBART has
been run, and none would be meaningful: the engine's chain targets a
different model. They are: the conditional of every leaf of both forests in
closed form (log prior plus log likelihood minus the stated density is
constant), the draws of a scalar arm factor against its gamma conditional,
the exact posterior over the trees of ``h`` given ``g`` and of ``g`` given
``h`` by enumeration (also after grow-from-root sweeps), and a Geweke
joint-distribution test of the whole sweep, each with a negative control
that fails (the other forest ignored); and the recovery of a variance that
depends on the arm and on ``x``.

## Both potential outcomes under an assumed correlation

The data show one potential outcome of each unit. For a binary treatment,
[`potential_outcomes`](@ref) draws the other one under an **assumed**
correlation ``\rho`` of the two arms' errors, which the data do not identify
and which does not change the posterior of the model's parameters: for each
posterior draw, the observed arm is ``y_i`` and

```math
Y_i(1 - z_i) \mid y_i \sim N\!\Bigl(m' + \rho \frac{s'}{s}(y_i - m),\;
s'^2 (1 - \rho^2)\Bigr),
```

with ``(m, s)`` the observed arm's mean and standard deviation and
``(m', s')`` the other arm's (Imbens and Rubin 2015, chapter 8). The
individual effects ``Y_i(1) - Y_i(0)`` and their means over rows (the sample
average treatment effect) depend on ``\rho``; report them for several
values. The check: with the response of a row drawn from the model, the
imputed pair has the stated means, variances and correlation ``\rho``.

```jldoctest bcf
julia> using Random

julia> po = potential_outcomes(fit; rho = 0.5, rng = Xoshiro(1));

julia> size(po.ite), po.y1[2, 1] ≈ y[2]
((100, 200), true)
```

```@docs
potential_outcomes
conditional_variance(::BCFFit, ::AbstractMatrix)
conditional_variance(::BCFFit, ::AbstractMatrix, ::AbstractVector)
random_effects(::BCFFit)
```

## Extrapolating the effect beyond the overlap (XBCF-GP)

Where only one arm is observed, the treatment trees have no data to split on
and predict a constant. XBCF-GP (Wang, He and Hahn 2024, section 4.2) makes
two changes. At fit time, `min_arm_n = k` (the paper's `Nmin`; off by
default) restricts the treatment trees: a rule is legal only if each child
it realises keeps at least `k` training rows of each arm. Ties cannot break
it, because rows with equal values of the split predictor go to the same
child, and it is part of the treatment trees' prior (the rule mass of a node
is renormalized over its legal rules), in the sampler's moves and in the
grow-from-root sweeps alike. At prediction, [`cate_gp`](@ref) extrapolates
the treatment forest: in each leaf of each treatment tree, the overlap box is
the intersection of the 95% quantile boxes of the treated and of the control
rows; a new row outside it takes a draw from a Gaussian process fitted to the
leaf's training rows inside it (their partial residuals divided by the
coding ``b_z`` of their arm, with noise ``\sigma_z^2 / (L b_z^2)``, ``L`` the
trees of both forests), and a leaf without overlap is drawn from the prior of
the process for every new row. The defaults are the paper's, ``\theta = 0.1``
and ``\tau = \hat\sigma^2 / L_\tau``.

```jldoctest bcf
julia> ruled = bcf(X, z, y; propensity = fill(0.5, 100), ntrees_mu = 20, ntrees_tau = 10,
           nsave = 50, nburn = 50, seed = 1, min_arm_n = 5);

julia> ruled.min_arm_n, size(cate_gp(ruled, X, [0.5; 1.5;;]; rng = Xoshiro(2)))
(5, (2, 50))
```

The checks: the legal rules of every node against a brute-force count of
each arm in each child on tied data; the tree prior with the rule by complete
enumeration of a small support, and the frequencies of trees drawn from it;
every leaf of every treatment tree of fits on tied covariates (MCMC and
grow-from-root sweeps) keeps the required rows; a Geweke joint-distribution
test of the bcf sweep with the rule, with the prior without the rule as a
negative control; one leaf's overlap box, training rows and conditional
normal written out, and the draws of a one-tree fit against that normal. The
reference implementation of the paper differs in the ranks of its boxes, in
how it selects exterior rows, in the noise of the training residuals and in
the scale of its kernel's parameter; those differences are not reproduced,
and no comparison with it has been run.

```@docs
cate_gp
```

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
