# API Reference

```@docs
BayesianAdditiveRegressionTrees
```

## Naming

Every model is fitted by one function: [`bart`](@ref) for the classic
model, [`bcf`](@ref) for Bayesian causal forests and `bart_<model>` for
every other model. Each returns a `<Model>Fit`, and a model with an
embeddable sampler has a `<Model>Sampler` (decision 0016). Run lengths are
`nburn`, `nsave`, `nthin` and `nchains`, randomness is `seed` or `rng`, the
number of trees is `ntrees`, and an outcome is an [`AbstractOutcome`](@ref)
object.

| Function | Fit | Sampler | Page |
| :---- | :---- | :---- | :---- |
| [`bart`](@ref) | [`BARTFit`](@ref) | [`BARTSampler`](@ref) | [Getting Started](getting_started.md), [Outcomes](outcomes.md) |
| [`bart_basis`](@ref) | [`BasisFit`](@ref) | [`BasisSampler`](@ref) | [Leaf Regression on a Basis](leaf_regression.md) |
| [`bart_random_effects`](@ref) | [`RandomEffectsFit`](@ref) | | [Random Effects](random_effects.md) |
| [`bart_heteroskedastic`](@ref) | [`HeteroskedasticFit`](@ref) | | [Heteroskedastic Regression](heteroskedastic.md) |
| [`bart_composite`](@ref) | [`CompositeFit`](@ref) | | [Composite Models](composite.md) |
| [`bcf`](@ref) | [`BCFFit`](@ref) | | [Bayesian Causal Forests](causal_forests.md) |
| [`bart_cloglog`](@ref) | [`CloglogFit`](@ref) | | [Complementary Log-Log Outcomes](cloglog.md) |
| [`bart_multinomial`](@ref) | [`MultinomialFit`](@ref) | | [Outcomes](outcomes.md) |
| [`bart_loglinear_multinomial`](@ref) | [`LogLinearMultinomialFit`](@ref) | | [Log-Linear Multinomial Outcomes](loglinear_multinomial.md) |
| [`bart_loglinear_count`](@ref) | [`LogLinearCountFit`](@ref) | | [Log-Linear Count Outcomes](loglinear_count.md) |
| [`bart_survival`](@ref) | [`SurvivalFit`](@ref) | | [Time-to-Event Outcomes](time_to_event.md) |
| [`bart_competing_risks`](@ref) | [`CompetingRisksFit`](@ref) | | [Time-to-Event Outcomes](time_to_event.md) |
| [`bart_recurrent`](@ref) | [`RecurrentFit`](@ref) | | [Time-to-Event Outcomes](time_to_event.md) |
| [`bart_aft`](@ref) | [`AFTFit`](@ref) | | [Time-to-Event Outcomes](time_to_event.md) |
| [`bart_sharded`](@ref) | [`ShardedFit`](@ref) | | [Outcomes](outcomes.md) |
| [`bart_fixed_depth`](@ref) | [`FixedDepthFit`](@ref) | [`FixedDepthSampler`](@ref) | [Fixed-Depth Trees](fixed_depth.md) |
| [`bart_multivariate`](@ref) | [`MultivariateFit`](@ref) | [`MultivariateSampler`](@ref) | [Multivariate Outcomes](multivariate.md) |
| [`bart_soft`](@ref) | [`SoftFit`](@ref) | [`SoftSampler`](@ref) | [Soft Trees](softbart.md) |
| [`bart_soft_varying`](@ref) | [`SoftVaryingFit`](@ref) | | [Soft Trees](softbart.md) |
| [`bart_soft_partial_linear`](@ref) | [`SoftPartialLinearFit`](@ref) | | [Soft Trees](softbart.md) |
| [`bart_flex`](@ref) | [`FlexFit`](@ref) | | [Categorical Subsets](categorical_subsets.md) |
| [`bart_mia`](@ref) | [`MIAFit`](@ref) | | [Missing Data and Selection](missing_data.md) |
| [`bart_bma`](@ref) | [`BMAFit`](@ref) | | [BART-BMA](bart_bma.md) |
| [`bart_particle_gibbs`](@ref) | [`ParticleGibbsFit`](@ref) | [`ParticleGibbsSampler`](@ref) | [Particle Gibbs](particle_gibbs.md) |

## Which verbs each fit has

`predict(fit, X)` returns the posterior mean in the units of the response;
where it takes `draws = true` it returns the draws as an array of size
`(nsave, nchains, nrows)` (with a trailing outcome dimension for vector
outcomes). A dot means the verb has no method for that fit type: calling it
raises a `MethodError`, and the model's own page says what to use instead
(the survival fits, for example, are summarised by
[`survival_function`](@ref) and its relatives, and hold their underlying
[`BARTFit`](@ref) in `fit.fit`).

| Fit | `predict` | `draws = true` | `fitted` | `sigma` | `posterior_predictive` | `credible_interval` | `predictive_interval` | `nchains` | `weights` | `save_fit` |
| :---- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `BARTFit` | yes | yes | yes | yes | yes | yes | yes | yes | yes | yes |
| `BasisFit` | yes | yes | yes | yes | yes | yes | yes | yes | yes | yes |
| `RandomEffectsFit` | yes | yes | yes | yes | yes | yes | yes | yes | yes | yes |
| `HeteroskedasticFit` | yes | yes | yes | . | yes (rows × draws) | yes | yes | yes | yes | yes |
| `CompositeFit` | yes | yes | yes | yes (Gaussian) | yes | yes | yes | yes | yes (Gaussian) | yes |
| `BCFFit` | yes (probabilities for probit) | yes | yes | yes (Gaussian) | yes (labels for probit) | yes | yes (Gaussian) | yes | yes (Gaussian) | yes |
| `CloglogFit` | yes (probabilities) | yes | yes | . | yes (labels) | yes (per category) | . | yes | . | yes |
| `MultinomialFit` | yes (probabilities) | yes | . | . | yes (labels) | yes (per category) | . | yes | . | yes |
| `LogLinearMultinomialFit` | yes (probabilities) | yes | yes | . | yes (labels) | yes (per category) | . | yes | . | yes |
| `LogLinearCountFit` | yes (expected counts) | yes | yes | . | yes (counts) | yes | yes | yes | . | yes |
| `SurvivalFit`, `CompetingRisksFit`, `RecurrentFit`, `AFTFit` | . | . | . | . | . | . | . | yes | `AFTFit` | yes |
| `ShardedFit` | yes (probabilities) | yes (chains of all shards) | yes (own shard) | . | . | . | . | yes (per shard) | . | yes |
| `FixedDepthFit` | yes | yes | yes | yes | yes | yes | yes | yes | . | yes |
| `MultivariateFit` | yes | yes | yes | . | yes (per output) | yes (per output) | . | yes | . | yes |
| `SoftFit` | yes | yes | yes | yes (Gaussian) | yes | yes | yes (Gaussian) | yes | yes (Gaussian) | yes |
| `SoftVaryingFit`, `SoftPartialLinearFit` | yes (with `z` or `Z`) | yes | yes | yes | . | . | . | yes | yes | yes |
| `FlexFit` | yes | yes | yes | yes | yes | yes | yes | yes | . | yes |
| `MIAFit` | yes | yes | yes | yes (Gaussian) | yes | yes | yes (Gaussian) | yes | . | yes |
| `BMAFit` | yes (probabilities for probit) | . | . | . | . | yes (exact or post-hoc Gibbs; Gaussian) | yes (exact or post-hoc Gibbs; Gaussian) | . | . | yes |
| `ParticleGibbsFit` | yes | yes | yes | . | . | yes | . | yes | . | yes |

`nchains` and `weights` are keywords of the entry point that returns the
fit. With several chains, a seed alone reproduces a threaded run. Where a
model-specific array (`random_effects`, `cate`, `conditional_variance`,
`basis_coefficients`) has one draw dimension, it holds the draws of all
chains, chain by chain. `sigma` is absent where there is no single noise
scale (a variance forest, a covariance matrix, binary outcomes, a likelihood
supplied by the caller); the model's page names its replacement
([`conditional_variance`](@ref), [`error_covariance`](@ref)). A dot under
`weights` means the model refuses them, with an error naming the keyword.
Where they are accepted they are precision weights, not frequency weights: the
noise variance's conditional counts each row once, so integer weights do
not reproduce a fit to repeated rows (see [`bart`](@ref)). `BMAFit` is approximate and
has no posterior draws: its `credible_interval` (for `f(x)`) and
`predictive_interval` (for a new observation) are exact mixtures of Student
`t` distributions over the models of the window, or, with
`method = :gibbs`, quantiles of the post-hoc Gibbs chains run on each model
with its trees fixed; both are refused for a probit fit.

## Summarising verbs

Partial dependence, convergence diagnostics, the MCMCChains conversion
(`Chains`, with MCMCChains loaded), split counts and acceptance rates. Here
"refused" means the method exists and raises an `ArgumentError` that says
why the verb is not defined for that fit type and what to use instead; no
cell is a bare `MethodError`.

| Fit | [`partial_dependence`](@ref) | two variables | [`convergence_diagnostics`](@ref), `Chains` | [`variable_inclusion`](@ref) | [`varcount`](@ref) | [`acceptance_rates`](@ref) |
| :---- | :-: | :-: | :-: | :-: | :-: | :-: |
| `BARTFit` | yes | yes | yes (`sigma`, probes) | yes | yes | yes |
| `BasisFit` | yes | yes | yes | refused | refused | refused |
| `RandomEffectsFit` | yes | yes | yes | refused | refused | refused |
| `HeteroskedasticFit` | yes | yes | yes | refused | refused | refused |
| `CompositeFit` | yes | yes | yes | refused | refused | refused |
| `BCFFit` | yes (CATE) | yes (CATE) | yes (with `ate`) | refused | refused | refused |
| `CloglogFit` | yes (per category) | yes | yes | refused | refused | refused |
| `MultinomialFit` | yes (per category) | yes | yes | refused (per binary model) | refused (per binary model) | refused (per binary model) |
| `LogLinearMultinomialFit` | yes (per category) | yes | yes | yes (all categories) | yes (all categories) | yes (pooled) |
| `LogLinearCountFit` | yes (exposure 1) | yes | yes (with `kappa`) | yes (all forests) | yes (all forests) | yes (pooled, and `kappa`) |
| `SurvivalFit`, `CompetingRisksFit`, `RecurrentFit`, `AFTFit` | refused | refused | refused (use `fit.fit`) | refused | refused | refused |
| `FixedDepthFit` | yes | yes | yes | yes | yes | yes |
| `MultivariateFit` | yes (per output) | yes | yes | yes | yes | yes (pooled) |
| `SoftFit` | yes | yes | yes | refused | yes | yes (pooled) |
| `SoftVaryingFit`, `SoftPartialLinearFit` | refused | refused | refused | refused | refused | refused |
| `FlexFit` | yes (with `X`) | yes (with `X`) | yes (`sigma` only) | refused | yes | yes (pooled) |
| `MIAFit` | yes | yes | yes | yes | refused | yes (pooled) |
| `BMAFit` | yes (with `X`; no bands) | yes (with `X`) | refused | yes | refused | refused |
| `ParticleGibbsFit` | yes | yes | yes | yes | yes | yes (selection rate) |
| `ShardedFit` | refused | refused | refused (use `fit.fits`) | refused | refused | refused |

Partial dependence is computed from the draws of `predict(fit, X; draws =
true)` at the training rows (or the caller's rows, `X`) with the variables
set to grid values; `FlexFit` and `BMAFit` do not keep their training
predictors, so the rows are passed as `X`. The convergence functionals of a
fit other than a `BARTFit` are `sigma` where the model has one and `mean_f`,
the mean over the training rows of the regression function in each draw;
`FlexFit` is checked on `sigma` only. A fit with "refused" under
`acceptance_rates` does not record its move counts; one with "refused"
under the split counts does not record them per draw. The "pooled" rates
are over chains and all sweeps, burn-in included (the counts those fits
keep); the others are per chain over the saved sweeps. A time-to-event fit
is summarised through its underlying `BARTFit` (`fit.fit`, or `fit.fit1` and
`fit.fit2`).

## Sampled leaf scales

By default the leaf variance of every forest is fixed by `k` and `ntrees`.
With `sample_leaf_scale = true` (or an [`InverseGammaLeafScale`](@ref)) it
has an inverse-gamma prior and is drawn at every sweep from its conjugate
conditional, as in StochTree's mean forest and bartz's `sigma_mu_df`; the
draws are read with `leaf_scale(fit)`. Which entry points take it:

| Entry point | Keyword | Draws |
| :---- | :---- | :---- |
| [`bart`](@ref) (every outcome), [`BARTSampler`](@ref), and the models built on `bart` (multinomial, survival, competing risks, recurrent events, accelerated failure time) | `sample_leaf_scale` | [`leaf_scale(fit)`](@ref leaf_scale(::BARTFit)) |
| [`bart_basis`](@ref), [`BasisSampler`](@ref) (one basis column) | `sample_leaf_scale` | [`leaf_scale(fit)`](@ref leaf_scale(::BasisFit)) |
| [`bcf`](@ref) | `sample_leaf_scale_mu`, `sample_leaf_scale_tau` | [`leaf_scale(fit, :mu)`](@ref leaf_scale(::BCFFit, ::Symbol)) |

The other entry points refuse it with an error that names the keyword:
grow-from-root sweeps (`ngfr > 0` in every model that offers them, and
[`grow_from_root!`](@ref)), [`bart_random_effects`](@ref),
[`bart_heteroskedastic`](@ref), [`bart_basis`](@ref) with several basis
columns, and the models with their own samplers (the fixed-depth,
multivariate, soft, categorical-subset, MIA and particle-Gibbs models,
BART-BMA and the complementary log-log model).

## Pages

- [Configuration and data](api_config.md): the model and transition
  records, fingerprints, training data and the response transform.
- [Prior calibration and leaf kernels](api_kernels.md): prior calibration,
  the Gaussian leaf kernels and the sampled leaf variance.
- [Fitting and prediction](api_fit.md): [`bart`](@ref), [`BARTFit`](@ref),
  prediction, intervals, extrapolation and fitted values.
- [Outcome types and split priors](api_outcomes.md): the outcome objects,
  latent predictions, class probabilities and the split probabilities of a
  fit.
- [The sampler](api_sampler.md): [`BARTSampler`](@ref), embedding it in
  another sampler, and chain diagnostics.
- [Trees and the tree prior](api_trees.md): trees and routing, the
  observation partitions and legal rules, and the tree prior.
- [Tree proposals](api_moves.md): the grow, prune, change and swap
  proposals.

## Exceptions

Public but not exported (declared with `public`): refer to them as
`BayesianAdditiveRegressionTrees.NotImplementedError` and
`BayesianAdditiveRegressionTrees.NumericalStateError`, for example to catch
them.

```@docs
BayesianAdditiveRegressionTrees.NotImplementedError
BayesianAdditiveRegressionTrees.NumericalStateError
```
