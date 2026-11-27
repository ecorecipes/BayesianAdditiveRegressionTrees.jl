# Docstring-attachment guard for the public API.
#
# A docstring binds to the expression that immediately follows it. Insert
# anything between the two and it silently detaches: `?name` shows nothing and
# no test notices. The docs build catches this only for names an `.md` page
# lists; this checks every exported binding in the suite itself.

@testset "Public bindings have attached docstrings" begin
    exported = filter(n -> n !== :BayesianAdditiveRegressionTrees, names(BART))

    # Nothing is re-exported, so every export is the package's own. Pinning
    # the list makes an addition or removal a deliberate change here too, and
    # stops the loop below from passing vacuously.
    @test sort(exported) == [
        :BARTData, :GaussianModelConfig, :GrowPruneProposal, :LeafSufficientStats,
        :ProposalTrace, :ProposalWorkspace, :ResponseTransform, :TransitionConfig, :Tree,
        :TreePrior, :TreeState, :bin_predictors, :calibrate_lambda, :check_calibration,
        :cherries, Symbol("commit!"), :draw_leaf_mean, :draw_noise_variance, :draw_tree,
        :gaussian_model_config, Symbol("grow!"), :internal_nodes, :leaf_conditional,
        :leaf_conditional_reference, :leaf_log_marginal, :leaf_log_marginal_reference,
        :leaf_node, :leaf_node_reference, :leaf_nodes, :leaf_scale, :leaf_sufficient_stats,
        :leaves, :legal_rules, :legal_rules_reference, :loglikelihood_to_original, :logprior,
        :mean_to_original, :model_fingerprint, :move_probabilities, :node_split_probability,
        :noise_variance_conditional, Symbol("propose!"), Symbol("propose_grow!"),
        Symbol("propose_prune!"), Symbol("prune!"), Symbol("refresh_leaf_stats!"),
        Symbol("rollback!"), :rule_log_prior, :sigma_to_original, :sigma_to_transformed,
        :split_probability, Symbol("structure_step!"), :transform_response,
        :transition_fingerprint, :tree_key, :validate_state, :validate_tree,
        :variance_to_original]

    undocumented = String[]
    without_example = String[]
    for n in exported
        doc = string(eval(:(@doc BART.$n)))
        occursin("No documentation found", doc) && push!(undocumented, String(n))
        occursin("# Example", doc) || occursin("Example\n", doc) ||
            push!(without_example, String(n))
    end

    isempty(undocumented) ||
        @info "Exported bindings with no attached docstring" undocumented
    @test undocumented == String[]
    @test without_example == String[]

    # Pin two by content: a stub would satisfy the presence check.
    @test occursin("cutpoints_sha256", string(@doc BART.GaussianModelConfig))
    @test occursin("initial_sigma2", string(@doc BART.TransitionConfig))
    @test occursin("lower_endpoint_cutpoints", string(@doc BART.BARTData))
    @test occursin("log1p", string(@doc BART.leaf_log_marginal))
    @test occursin("ncherries", string(@doc BART.Tree))
    @test occursin("log_rule_prior", string(@doc BART.ProposalTrace))
    @test occursin("forced terminal", string(@doc BART.TreePrior))
end
