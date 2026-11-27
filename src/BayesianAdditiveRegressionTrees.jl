"""
    BayesianAdditiveRegressionTrees

Bayesian additive regression trees in Julia. The package is at milestone M0
of its roadmap: it defines validated configuration types and their
fingerprints, and it does not fit a model yet.

Exports: [`GaussianModelConfig`](@ref), [`TransitionConfig`](@ref),
[`model_fingerprint`](@ref), [`transition_fingerprint`](@ref).
"""
module BayesianAdditiveRegressionTrees

using SHA: sha256

export GaussianModelConfig, TransitionConfig
export model_fingerprint, transition_fingerprint

include("validation.jl")
include("fingerprints.jl")

end # module
