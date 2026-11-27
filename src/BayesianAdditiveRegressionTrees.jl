"""
    BayesianAdditiveRegressionTrees

Bayesian additive regression trees in Julia. The package is at milestone M2
of its roadmap: it defines validated configuration types and their
fingerprints, the training-data layer, prior calibration, the analytic
kernels of the Gaussian constant-leaf model, trees with their observation
partitions, the tree prior, and grow and prune proposals for one tree. It has
no sampler: nothing draws leaf values, sweeps over an ensemble or updates the
noise variance, and it does not fit a model yet.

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
"""
module BayesianAdditiveRegressionTrees

using Random: AbstractRNG, randexp
using SHA: sha256
# The regularized incomplete gamma function and its inverse give the
# chi-squared distribution function and quantile for prior calibration.
using SpecialFunctions: gamma_inc, gamma_inc_inv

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

include("validation.jl")
include("fingerprints.jl")
include("data.jl")
include("priors.jl")
include("leafmodels.jl")
include("trees.jl")
include("rules.jl")
include("partitions.jl")
include("treeprior.jl")
include("proposals.jl")

end # module
