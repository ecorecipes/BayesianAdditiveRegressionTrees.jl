"""
    BayesianAdditiveRegressionTrees

Bayesian additive regression trees in Julia. Milestones M0 to M3 of its
roadmap are done and M5 is in progress: it fits Gaussian regression with
constant leaves by a backfitting Markov chain, on numeric matrices or on
tables with categorical and missing values. [`bart`](@ref) fits it and
returns a [`BARTFit`](@ref), from which
`predict`, [`posterior_predictive`](@ref), [`credible_interval`](@ref),
[`predictive_interval`](@ref) and [`sigma`](@ref) produce results in the
original units of the response. The layers underneath (training data, prior
calibration, analytic leaf kernels, trees and partitions, the tree prior and
the proposals) are exported and tested separately.

The model is the package's own finite-grid contract and is not claimed to be
equivalent to the defaults of any other BART implementation.

Exports:

- Configuration and fingerprints: [`GaussianModelConfig`](@ref),
  [`TransitionConfig`](@ref), [`model_fingerprint`](@ref),
  [`transition_fingerprint`](@ref).
- Data: [`BARTData`](@ref), [`bin_predictors`](@ref),
  [`ResponseTransform`](@ref), [`transform_response`](@ref),
  [`mean_to_original`](@ref), [`sigma_to_original`](@ref),
  [`variance_to_original`](@ref), [`sigma_to_transformed`](@ref),
  [`loglikelihood_to_original`](@ref).
- Prior calibration: [`leaf_scale`](@ref), [`calibrate_lambda`](@ref),
  [`check_calibration`](@ref), [`gaussian_model_config`](@ref).
- Gaussian leaf kernels: [`LeafSufficientStats`](@ref),
  [`leaf_sufficient_stats`](@ref), [`leaf_log_marginal`](@ref),
  [`leaf_log_marginal_reference`](@ref), [`leaf_conditional`](@ref),
  [`leaf_conditional_reference`](@ref), [`draw_leaf_mean`](@ref),
  [`noise_variance_conditional`](@ref), [`draw_noise_variance`](@ref).
- Trees and routing: [`Tree`](@ref), [`grow!`](@ref), [`prune!`](@ref),
  [`leaves`](@ref), [`internal_nodes`](@ref), [`cherries`](@ref),
  [`tree_key`](@ref), [`validate_tree`](@ref), [`leaf_node`](@ref),
  [`leaf_nodes`](@ref), [`leaf_node_reference`](@ref).
- Observation partitions and legal rules: [`TreeState`](@ref),
  [`refresh_leaf_stats!`](@ref), [`legal_rules`](@ref),
  [`legal_rules_reference`](@ref), [`validate_state`](@ref).
- Tree prior: [`TreePrior`](@ref), [`split_probability`](@ref),
  [`node_split_probability`](@ref), [`rule_log_prior`](@ref),
  [`logprior`](@ref), [`draw_tree`](@ref).
- Grow and prune proposals: [`GrowPruneProposal`](@ref),
  [`move_probabilities`](@ref), [`ProposalWorkspace`](@ref),
  [`ProposalTrace`](@ref), [`propose_grow!`](@ref), [`propose_prune!`](@ref),
  [`propose!`](@ref), [`commit!`](@ref), [`rollback!`](@ref),
  [`structure_step!`](@ref).
- Fitting: [`bart`](@ref), [`BARTFit`](@ref), [`noise_scale_estimate`](@ref),
  [`BARTSampler`](@ref), [`sample!`](@ref), [`validate_sampler`](@ref).
- Prediction: `predict`, `predict!`, [`posterior_predictive`](@ref),
  [`posterior_predictive!`](@ref), [`credible_interval`](@ref),
  [`predictive_interval`](@ref), [`sigma`](@ref), and the StatsAPI verbs
  `fitted`, `residuals`, `response` and `nobs`. `StatsAPI.fit(BARTFit, X, y)`
  is defined; the name `fit` is not exported.
- Diagnostics: [`move_counts`](@ref), [`acceptance_rates`](@ref),
  [`tree_sizes`](@ref), [`tree_depths`](@ref), [`varcount`](@ref),
  [`convergence_diagnostics`](@ref).
- Predictors from tables (M5): [`PredictorMap`](@ref),
  [`PredictorVariable`](@ref), [`encode_predictors`](@ref),
  [`predictor_groups`](@ref), [`MidpointGrid`](@ref), [`QuantileGrid`](@ref),
  [`UniformGrid`](@ref).
- Summaries and saved fits (M5): [`variable_inclusion`](@ref),
  [`partial_dependence`](@ref), [`save_fit`](@ref), [`load_fit`](@ref), and
  the MLJ model [`BARTRegressor`](@ref) (with MLJModelInterface loaded).
- Grow-from-root warm start (M7): [`grow_from_root!`](@ref), an approximate
  sampler to start the exact chain of a [`BARTSampler`](@ref) from.
- Leaf regression on a basis (M7): [`BasisSampler`](@ref),
  [`bart_basis`](@ref), [`BasisFit`](@ref), [`basis_coefficients`](@ref).
"""
module BayesianAdditiveRegressionTrees

# Column-pivoted QR for the least-squares noise-scale estimate.
using LinearAlgebra: ColumnNorm, qr!
using Random: AbstractRNG, Xoshiro, default_rng, randexp
using SHA: sha256
# The regularized incomplete gamma function and its inverse give the
# chi-squared distribution function and quantile for prior calibration.
using SpecialFunctions: gamma_inc, gamma_inc_inv
# The normal distribution function and quantile of the probit outcome, and
# the log-gamma function of the Dirichlet split prior.
using SpecialFunctions: erfc, erfcinv, loggamma
using StatsAPI: StatsAPI
# Table input (roadmap M5, src/preprocessing.jl).
using Tables: Tables
import StatsAPI: fitted, nobs, predict, predict!, residuals, response

export GaussianModelConfig, TransitionConfig
export model_fingerprint, transition_fingerprint
export BARTData, bin_predictors
export ResponseTransform, transform_response, mean_to_original, sigma_to_original
export variance_to_original, sigma_to_transformed, loglikelihood_to_original
export leaf_scale, calibrate_lambda, check_calibration, gaussian_model_config
export LeafSufficientStats, leaf_sufficient_stats
export leaf_log_marginal, leaf_log_marginal_reference
export leaf_conditional, leaf_conditional_reference, draw_leaf_mean
export noise_variance_conditional, draw_noise_variance
export Tree, grow!, prune!, leaves, internal_nodes, cherries, tree_key, validate_tree
export leaf_node, leaf_nodes, leaf_node_reference
export TreeState, refresh_leaf_stats!, legal_rules, legal_rules_reference, validate_state
export TreePrior, split_probability, node_split_probability, rule_log_prior
export logprior, draw_tree
export GrowPruneProposal, move_probabilities, ProposalWorkspace, ProposalTrace
export propose_grow!, propose_prune!, propose!, commit!, rollback!, structure_step!
export noise_scale_estimate
export BARTSampler, sample!, validate_sampler, move_counts
export bart, BARTFit
export predict, predict!, posterior_predictive, posterior_predictive!, sigma
export credible_interval, predictive_interval
export fitted, residuals, nobs, response
export acceptance_rates, tree_sizes, tree_depths, varcount
# M5 interface strand: predictors, summaries, diagnostics, serialization.
export PredictorMap, PredictorVariable, encode_predictors, predictor_groups
export MidpointGrid, QuantileGrid, UniformGrid
export variable_inclusion, partial_dependence, convergence_diagnostics
export save_fit, load_fit, BARTRegressor
# M5 sampler-core strand: change and swap moves, outcomes, weights, split
# priors, the embeddable sampler.
export MoveProposal, propose_change!, propose_swap!
export AbstractOutcome, GaussianOutcome, ProbitOutcome, AbstractModelConfig
export ProbitModelConfig, probit_model_config
export AbstractSplitPrior, UniformSplitPrior, FixedSplitPrior, DirichletSplitPrior
export set_response!, set_offset!, set_weights!, split_state
export predict_latent, class_probabilities, split_probabilities, posterior_inclusion_probabilities
# M7: grow-from-root sweeps (src/gfr.jl).
export grow_from_root!
# M7: leaf regression on a basis (src/leafregression.jl).
export BasisSampler, BasisFit, bart_basis, basis_coefficients
# M7 part 3: additive random effects.
export RandomEffectsFit, bart_random_effects, random_effects
export HeteroskedasticFit, bart_heteroskedastic, conditional_variance
# M7 part 4: Bayesian causal forests and complementary log-log outcomes.
export BCFFit, bcf, cate, ate, CloglogFit, bart_cloglog
# M8: R BART superset (logit, multinomial, time-to-event, hot-deck).
export LogitOutcome, LogitModelConfig, logit_model_config
export MultinomialFit, bart_multinomial
export survival_expansion, SurvivalFit, bart_survival, survival_function, hazard_function
export CompetingRisksFit, bart_competing_risks, cumulative_incidence
export recurrent_expansion, RecurrentFit, bart_recurrent, cumulative_intensity
export AFTFit, bart_aft, hotdeck_impute
# M8 follow-up: the MLJ classifier (ext/, constructed in src/integrations.jl).
export BARTClassifier
# M9: categorical subset rules, network and nested priors, varying
# coefficients (src/flex/).
export bart_flex, FlexFit, varying_coefficients
# M9: particle Gibbs with a likelihood supplied by the caller, and the
# AbstractMCMC/Distributions entry points for Turing (src/pgbart.jl).
export ParticleGibbsSampler, set_loglikelihood!, bart_particle_gibbs, ParticleGibbsFit, bart_prior, PGBART
# M9: the fixed-depth (heap-layout) model, ported from bartz (src/fixeddepth.jl).
export FixedDepthSampler, FixedDepthFit, bart_fixed_depth
# M9: multivariate and mixed outcomes on the fixed-depth model (bartz port).
export MultivariateSampler, MultivariateFit, bart_multivariate
export error_covariance, leaf_covariance
# M9: soft trees with learned bandwidths (src/softbart.jl).
export SoftFit, bart_soft
# M9: bartMachine features - missingness incorporated in attributes,
# permutation variable selection, interaction detection (src/mia.jl,
# src/mia_selection.jl).
export MIAFit, bart_mia, interaction_counts
export PermutationSelection, permutation_selection, interaction_detection
# M9: BART-BMA, greedy Bayesian model averaging of sums of trees, approximate
# (src/bartbma.jl).
export BMAFit, bart_bma
# Public but not exported (decision 0016): the exception types callers may
# catch. The experimental `Compat` submodule is neither.
public NotImplementedError, NumericalStateError

include("validation.jl")
include("splitpriors.jl")
include("fingerprints.jl")
include("preprocessing.jl")
include("data.jl")
include("priors.jl")
include("leafmodels.jl")
include("trees.jl")
include("rules.jl")
include("partitions.jl")
include("treeprior.jl")
include("splitupdates.jl")
include("proposals.jl")
include("outcomes.jl")
# M8: the logit outcome and the binary-outcome family (src/logit.jl).
include("logit.jl")
include("calibration.jl")
include("sampler.jl")
include("fit.jl")
include("predict.jl")
include("outcome_predict.jl")
# M8: categorical outcomes from binary fits (src/multinomial.jl).
include("multinomial.jl")
# M8: time-to-event models (src/survival.jl).
include("survival.jl")
# M8: hot-deck imputation of missing predictors (src/hotdeck.jl).
include("hotdeck.jl")
include("diagnostics.jl")
include("summaries.jl")
include("serialization.jl")
include("integrations.jl")
include("statsapi.jl")
include("gfr.jl")
include("leafregression.jl")
include("randomeffects.jl")
include("heteroskedastic.jl")
include("bcf.jl")
include("cloglog.jl")
# M9: the fixed-depth heap model and its sampler (src/fixeddepth.jl); the
# KernelAbstractions backends are in ext/.
include("fixeddepth.jl")
include("fixeddepth_mv.jl")
# M9: soft decision-tree ensembles with learned bandwidths (SoftBart model).
include("softbart.jl")
# M9: the MIA model of bartMachine and its selection and interaction tools.
include("mia.jl")
include("mia_selection.jl")
# M9: BART-BMA (approximate).
include("bartbma.jl")
include("show.jl")
# M9: categorical subset rules with network and nested priors, a dedicated
# missing level and varying coefficients (flexBART sub-milestones).
include(joinpath("flex", "predictors.jl"))
include(joinpath("flex", "rules.jl"))
include(joinpath("flex", "sampler.jl"))
include(joinpath("flex", "fit.jl"))
# M9: particle Gibbs for a sum of trees with any likelihood (src/pgbart.jl).
include("pgbart.jl")
# Compatibility mode: reference profiles checked against other engines bit
# for bit. Experimental and unexported; see lab/wiki/plan/parity-mode.md.
include("compat/Compat.jl")
# A first fit, prediction and sampler run while the package image is built
# (milestone M6).
include("precompile.jl")

end # module
