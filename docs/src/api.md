# API Reference

```@docs
BayesianAdditiveRegressionTrees
```

## Naming

Every model is fitted by one function: [`bart`](@ref) for the classic
model, [`bcf`](@ref) for Bayesian causal forests and `bart_<model>` for
every other model. Each returns a `<Model>Fit`, and a model with an
embeddable sampler has a `<Model>Sampler` (decision 0016 in the repository's
wiki). Run lengths are `nburn`, `nsave`, `nthin` and `nchains`, randomness
is `seed` or `rng`, the number of trees is `ntrees`, and an outcome is an
[`AbstractOutcome`](@ref) object.

| Function | Fit | Sampler | Page |
| :---- | :---- | :---- | :---- |
| [`bart`](@ref) | [`BARTFit`](@ref) | [`BARTSampler`](@ref) | [Getting Started](getting_started.md), [Outcomes](outcomes.md) |
| [`bart_basis`](@ref) | [`BasisFit`](@ref) | [`BasisSampler`](@ref) | [Leaf Regression on a Basis](leaf_regression.md) |
| [`bart_random_effects`](@ref) | [`RandomEffectsFit`](@ref) | | [Random Effects](random_effects.md) |
| [`bart_heteroskedastic`](@ref) | [`HeteroskedasticFit`](@ref) | | [Heteroskedastic Regression](heteroskedastic.md) |
| [`bcf`](@ref) | [`BCFFit`](@ref) | | [Bayesian Causal Forests](causal_forests.md) |
| [`bart_cloglog`](@ref) | [`CloglogFit`](@ref) | | [Complementary Log-Log Outcomes](cloglog.md) |
| [`bart_multinomial`](@ref) | [`MultinomialFit`](@ref) | | [Outcomes](outcomes.md) |
| [`bart_survival`](@ref) | [`SurvivalFit`](@ref) | | [Outcomes](outcomes.md) |
| [`bart_competing_risks`](@ref) | [`CompetingRisksFit`](@ref) | | [Outcomes](outcomes.md) |
| [`bart_recurrent`](@ref) | [`RecurrentFit`](@ref) | | [Outcomes](outcomes.md) |
| [`bart_aft`](@ref) | [`AFTFit`](@ref) | | [Outcomes](outcomes.md) |
| [`bart_fixed_depth`](@ref) | [`FixedDepthFit`](@ref) | [`FixedDepthSampler`](@ref) | [Fixed-Depth Trees](fixed_depth.md) |
| [`bart_multivariate`](@ref) | [`MultivariateFit`](@ref) | [`MultivariateSampler`](@ref) | [Multivariate Outcomes](multivariate.md) |
| [`bart_soft`](@ref) | [`SoftFit`](@ref) | | [Soft Trees](softbart.md) |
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
| `BCFFit` | yes | yes | yes | yes | yes | yes | yes | yes | yes | yes |
| `CloglogFit` | yes (probabilities) | yes | yes | . | . | yes (per category) | . | yes | . | yes |
| `MultinomialFit` | yes (probabilities) | yes | . | . | . | yes (per category) | . | yes | . | yes |
| `SurvivalFit`, `CompetingRisksFit`, `RecurrentFit`, `AFTFit` | . | . | . | . | . | . | . | yes | `AFTFit` | yes |
| `FixedDepthFit` | yes | yes | yes | yes | yes | yes | yes | yes | . | yes |
| `MultivariateFit` | yes | yes | yes | . | . | yes (per output) | . | yes | . | yes |
| `SoftFit` | yes | yes | yes | yes (Gaussian) | yes | yes | yes (Gaussian) | yes | . | yes |
| `FlexFit` | yes | yes | yes | yes | yes | yes | yes | yes | . | yes |
| `MIAFit` | yes | yes | yes | yes (Gaussian) | yes | yes | yes (Gaussian) | yes | . | yes |
| `BMAFit` | yes | . | . | . | . | . | yes | . | . | yes |
| `ParticleGibbsFit` | yes | yes | yes | . | . | yes | . | yes | . | yes |

`nchains` and `weights` are keywords of the entry point that returns the
fit. With several chains, a seed alone reproduces a threaded run. Where a
model-specific array (`random_effects`, `cate`, `conditional_variance`,
`basis_coefficients`) has one draw dimension, it holds the draws of all
chains, chain by chain. `sigma` is absent where there is no single noise
scale (a variance forest, a covariance matrix, binary outcomes, a likelihood
supplied by the caller); the model's page names its replacement
([`conditional_variance`](@ref), [`error_covariance`](@ref)). A dot under
`weights` means the model refuses them, with an error naming the keyword;
the repository's wiki (`plan/open-items.md`) records why for each. Where
they are accepted they are precision weights, not frequency weights: the
noise variance's conditional counts each row once, so integer weights do
not reproduce a fit to repeated rows (see [`bart`](@ref)). `BMAFit` is approximate and
has no posterior draws. [`variable_inclusion`](@ref) has methods for
`BARTFit`, `MIAFit` and `BMAFit`.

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
`ngfr > 0` and [`grow_from_root!`](@ref), [`bart_random_effects`](@ref),
[`bart_heteroskedastic`](@ref), [`bart_basis`](@ref) with several basis
columns, and the models with their own samplers (the fixed-depth,
multivariate, soft, categorical-subset, MIA and particle-Gibbs models,
BART-BMA and the complementary log-log model). The half-Cauchy and
half-normal scale priors of the `bcf` paper are not implemented.

## Pages

- [Configuration, data and kernels](api_config.md): the model and
  transition records, fingerprints, training data, response transform,
  prior calibration and leaf kernels.
- [Fitting and prediction](api_fit.md): [`bart`](@ref), [`BARTFit`](@ref),
  prediction, intervals, fitted values and outcomes.
- [The sampler](api_sampler.md): [`BARTSampler`](@ref), embedding it in
  another sampler, and chain diagnostics.
- [Trees and moves](api_trees.md): trees, partitions, the tree prior and
  the proposals.

## Exceptions

Public but not exported (declared with `public`): refer to them as
`BayesianAdditiveRegressionTrees.NotImplementedError` and
`BayesianAdditiveRegressionTrees.NumericalStateError`, for example to catch
them.

```@docs
BayesianAdditiveRegressionTrees.NotImplementedError
BayesianAdditiveRegressionTrees.NumericalStateError
```
