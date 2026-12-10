"""
    BayesianAdditiveRegressionTrees

Bayesian additive regression trees in Julia: the classic sum-of-trees model
fitted by an exact Markov chain ([`bart`](@ref), returning a
[`BARTFit`](@ref)), its outcome models (probit, logit, multinomial,
complementary log-log, survival, competing risks, recurrent events,
accelerated failure time), and the model extensions of other BART engines,
each fitted by its own `bart_<model>` function or by [`bcf`](@ref). Results
are in the original units of the response; `predict`, `fitted`,
[`sigma`](@ref), [`posterior_predictive`](@ref), [`credible_interval`](@ref)
and [`predictive_interval`](@ref) are the shared verbs, with a method for
each fit type that supports them (the API overview of the manual has the
table). The layers underneath (training data, prior calibration, analytic
leaf kernels, trees and partitions, the tree prior, the proposals and the
embeddable sampler) are exported and tested separately.

The models are the package's own finite-grid contracts and are not claimed
to be equivalent to the defaults of any other BART implementation. Ported
algorithms are checked against their source engine in the experimental,
unexported `Compat` submodule; algorithms reimplemented from papers are
checked analytically and by statistical comparison. Grow-from-root and
BART-BMA are approximate and say so.

Public but not exported: `NotImplementedError` and `NumericalStateError`.
"""
module BayesianAdditiveRegressionTrees

using EcologicalInterfaces: EcologicalInterfaces
# Column-pivoted QR for the least-squares noise-scale estimate.
using LinearAlgebra: ColumnNorm, qr!
# The Cholesky factors a BART-BMA fit holds, in the fit format (M11).
using LinearAlgebra: Cholesky
# The marginal likelihood of the posterior tree deviance (src/tree_deviance.jl),
# and the soft-tree leaf factor above 64 leaves (src/softbart.jl).
using LinearAlgebra: Symmetric, cholesky!, issuccess, logdet
using Random: AbstractRNG, Xoshiro, default_rng, rand!, randexp
using SHA: sha256
# The regularized incomplete gamma function and its inverse give the
# chi-squared distribution function and quantile for prior calibration.
using SpecialFunctions: gamma_inc, gamma_inc_inv
# The normal distribution function and quantile of the probit outcome, and
# the log-gamma function of the Dirichlet split prior.
using SpecialFunctions: erfc, erfcinv, loggamma
# The digamma and trigamma functions of the log-linear multinomial model's
# leaf-prior calibration (Murray 2021, Proposition 4.1).
using SpecialFunctions: digamma, trigamma
# The negative binomial coefficient of the log-linear count model, without
# cancellation for a large dispersion.
using SpecialFunctions: logbeta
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
# Backlog gap 1: an inverse-gamma prior on the leaf variance, sampled.
export InverseGammaLeafScale, leaf_variance_conditional, draw_leaf_variance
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
export credible_interval, predictive_interval, predict_gp, cate_gp
export fitted, residuals, nobs, response
export acceptance_rates, tree_sizes, tree_depths, varcount
# Gap 26 of the superset audit: BART.jl's posterior tree deviance.
export tree_deviance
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
export set_response!, set_offset!, set_weights!, split_state, set_predictor!
export predict_latent, class_probabilities, split_probabilities, posterior_inclusion_probabilities
# M7: grow-from-root sweeps (src/gfr.jl).
export grow_from_root!
# M7: leaf regression on a basis (src/leafregression.jl).
export BasisSampler, BasisFit, bart_basis, basis_coefficients
# M7 part 3: additive random effects.
export RandomEffectsFit, bart_random_effects, random_effects
export HeteroskedasticFit, bart_heteroskedastic, conditional_variance
# Backlog gap 4: one model composing a mean forest, a basis, random effects
# and a variance forest (src/composite.jl).
export CompositeFit, bart_composite
# M7 part 4: Bayesian causal forests and complementary log-log outcomes.
export BCFFit, bcf, cate, ate, potential_outcomes, CloglogFit, bart_cloglog
# Decision 0021, item 2: Murray's (2021) log-linear multinomial logistic BART.
export LogLinearMultinomialFit, bart_loglinear_multinomial
# Decision 0021: Murray's (2021) log-linear count regression BART.
export LogLinearCountFit, bart_loglinear_count
# M8: R BART superset (logit, multinomial, time-to-event, hot-deck).
export LogitOutcome, LogitModelConfig, logit_model_config
export MultinomialFit, bart_multinomial
export survival_expansion, SurvivalFit, bart_survival, survival_function, hazard_function
export CompetingRisksFit, bart_competing_risks, cumulative_incidence
export recurrent_expansion, RecurrentFit, bart_recurrent, cumulative_intensity
export AFTFit, bart_aft, hotdeck_impute
# Backlog gap 31 (R BART's rs.pbart, stratrs and srstepwise).
export ShardedFit, bart_sharded, stratified_shards
export SurvivalRegressionFit, survival_regression, StepwiseSelection, stepwise_survival
# M8 follow-up: the MLJ classifier (ext/, constructed in src/integrations.jl).
export BARTClassifier
# M9: categorical subset rules, network and nested priors, varying
# coefficients (src/flex/).
export bart_flex, FlexFit, varying_coefficients, flex_prior_draws
# M9: particle Gibbs with a likelihood supplied by the caller, and the
# AbstractMCMC/Distributions entry points for Turing (src/pgbart.jl).
export ParticleGibbsSampler, set_loglikelihood!, bart_particle_gibbs, ParticleGibbsFit, bart_prior, PGBART
export submodel_importance
# M9: the fixed-depth (heap-layout) model, ported from bartz (src/fixeddepth.jl).
export FixedDepthSampler, FixedDepthFit, bart_fixed_depth
# M9: multivariate and mixed outcomes on the fixed-depth model (bartz port).
export MultivariateSampler, MultivariateFit, bart_multivariate
export error_covariance, leaf_covariance
# M9: soft trees with learned bandwidths (src/softbart.jl).
export SoftFit, bart_soft
# Backlog gap 8: the embeddable soft forest, varying-coefficient and
# partial-linear soft-tree models (src/softbart_models.jl).
export SoftSampler, SoftVaryingFit, bart_soft_varying, SoftPartialLinearFit
export bart_soft_partial_linear
# The bound on the soft-tree prior-redraw and tree-count-birth proposals
# (design note specs/soft-bounded-redraw).
export proposal_cap_events
# M9: bartMachine features - missingness incorporated in attributes,
# permutation variable selection, interaction detection (src/mia.jl,
# src/mia_selection.jl).
export MIAFit, bart_mia, interaction_counts
export PermutationSelection, permutation_selection, interaction_detection
# Feature-superset gap 14: bartMachine's workflow functions on refits of the
# MIA model (src/mia_workflow.jl) and its MLJ model (ext/, constructed in
# src/integrations.jl).
export inclusion_replicates, permutation_selection_cv, rmse_by_ntrees
export covariate_importance_test, linearity_test, error_assumptions, MIARegressor
# M9: BART-BMA, greedy Bayesian model averaging of sums of trees, approximate
# (src/bartbma.jl).
export BMAFit, bart_bma
# Tree inspection and a supplied starting ensemble (feature-superset gap 15).
export retained_trees, tree_nodes, leaf_membership, projection_weights
# Kept grow-from-root and burn-in draws (feature-superset gap 28).
export warmup_draws
# Resuming the chains of a fit (feature-superset gap 12).
export resume
# Backlog gap 30: a model saved by StochTree, for prediction.
export StochTreeFit, load_stochtree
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
# Backlog gap 1: a sampled leaf variance (src/leafscale.jl).
include("leafscale.jl")
# Exact GIG draws on the log scale (the log-linear multinomial model and bcf's
# coding scale move).
include("gig.jl")
include("trees.jl")
include("rules.jl")
include("partitions.jl")
include("rowthreads.jl")
include("treeprior.jl")
include("splitupdates.jl")
include("proposals.jl")
include("outcomes.jl")
# M8: the logit outcome and the binary-outcome family (src/logit.jl).
include("logit.jl")
include("calibration.jl")
include("sampler.jl")
# M11: several chains and draw-based verbs for the model entry points.
include("chains.jl")
include("fit.jl")
include("predict.jl")
# Tree inspection and a supplied starting ensemble (src/inspection.jl).
include("inspection.jl")
# Backlog gap 16: replacing data in a live sampler (src/live_updates.jl).
include("live_updates.jl")
include("outcome_predict.jl")
# M8: categorical outcomes from binary fits (src/multinomial.jl).
include("multinomial.jl")
# M8: time-to-event models (src/survival.jl).
include("survival.jl")
# M8: hot-deck imputation of missing predictors (src/hotdeck.jl).
include("hotdeck.jl")
# Backlog gap 31: R BART's sharded probit model and stratified shards
# (src/sharded.jl), and stepwise survival regression (src/survreg.jl).
include("sharded.jl")
include("survreg.jl")
include("diagnostics.jl")
include("tree_deviance.jl")
include("summaries.jl")
include("integrations.jl")
include("ecological_interfaces.jl")
include("statsapi.jl")
include("gfr.jl")
include("leafregression.jl")
include("ridgedetection.jl")
include("randomeffects.jl")
include("heteroskedastic.jl")
include("composite.jl")
include("bcf_stochtree_defaults.jl")
include("bcf.jl")
include("cloglog.jl")
include("loglinear_multinomial.jl")
include("loglinear_count.jl")
# M9: the fixed-depth heap model and its sampler (src/fixeddepth.jl); the
# KernelAbstractions backends are in ext/.
include("fixeddepth_split.jl")
include("fixeddepth.jl")
include("fixeddepth_mv.jl")
# M9: soft decision-tree ensembles with learned bandwidths (SoftBart model).
include("softbart.jl")
include("softbart_models.jl")
# M9: the MIA model of bartMachine and its selection and interaction tools.
include("mia.jl")
include("mia_imputation.jl")
include("mia_device.jl")
include("mia_selection.jl")
include("mia_workflow.jl")
# M9: BART-BMA (approximate).
include("bartbma.jl")
include("show.jl")
# M9: categorical subset rules with network and nested priors, a dedicated
# missing level and varying coefficients (flexBART sub-milestones).
include(joinpath("flex", "predictors.jl"))
include(joinpath("flex", "rules.jl"))
include(joinpath("flex", "sparse.jl"))
include(joinpath("flex", "sampler.jl"))
include(joinpath("flex", "variance.jl"))
include(joinpath("flex", "fit.jl"))
# M9: particle Gibbs for a sum of trees with any likelihood (src/pgbart.jl).
include("pgbart.jl")
# Backlog gap 10: subset split rules in particle Gibbs (src/pgbart_subset.jl).
include("pgbart_subset.jl")
# Backlog gap 10: linear leaves in particle Gibbs (src/pgbart_linear.jl).
include("pgbart_linear.jl")
# M11: the draw-based verbs of the fit types that return their draws.
include("verbs.jl")
include("shared_verbs.jl")
# Backlog gap 22: local Gaussian-process extrapolation (Wang, He and Hahn).
include("gp_extrapolation.jl")
include("submodel_importance.jl")
# Versioned save and load of every fit type (after the last fit type).
include("serialization.jl")
# Backlog gap 30: reading a model saved by StochTree.
include("stochtree_import.jl")
# Resuming the chains of a fit (gap 12; after the fit types it refuses).
include("resume.jl")
# Compatibility mode: reference profiles checked against other engines bit
# for bit. Experimental and unexported; see design note plan/parity-mode.
include("compat/Compat.jl")
# A first fit, prediction and sampler run while the package image is built
# (milestone M6).
include("precompile.jl")

end # module
