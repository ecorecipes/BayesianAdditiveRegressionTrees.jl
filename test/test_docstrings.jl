# Docstring-attachment guard for the public API.
#
# A docstring binds to the expression that immediately follows it. Insert
# anything between the two and it silently detaches: `?name` shows nothing and
# no test notices. The docs build catches this only for names an `.md` page
# lists; this checks every exported binding in the suite itself.

@testset "Public bindings have attached docstrings" begin
    exported = filter(
        n -> n !== :BayesianAdditiveRegressionTrees && Base.isexported(BART, n),
        names(BART)
    )
    # Public but not exported (decision 0016): only the exception types.
    @test sort(filter(n -> !Base.isexported(BART, n), names(BART))) ==
        [:NotImplementedError, :NumericalStateError]

    # Nothing is re-exported, so every export is the package's own. Pinning
    # the list makes an addition or removal a deliberate change here too, and
    # stops the loop below from passing vacuously.
    # `sort` on symbols is by name, uppercase first.
    @test sort(exported) == sort(
        [
            :BARTData, :BARTFit, :BARTSampler, :GaussianModelConfig, :GrowPruneProposal,
            :LeafSufficientStats, :ProposalTrace, :ProposalWorkspace, :ResponseTransform,
            :TransitionConfig, :Tree, :TreePrior, :TreeState, :acceptance_rates, :bart,
            :bin_predictors, :calibrate_lambda, :check_calibration, :cherries, Symbol("commit!"),
            :credible_interval, :draw_leaf_mean, :draw_noise_variance, :draw_tree, :fitted,
            :gaussian_model_config, Symbol("grow!"), :internal_nodes, :leaf_conditional,
            :leaf_conditional_reference, :leaf_log_marginal, :leaf_log_marginal_reference,
            :leaf_node, :leaf_node_reference, :leaf_nodes, :leaf_scale, :leaf_sufficient_stats,
            :leaves, :legal_rules, :legal_rules_reference, :loglikelihood_to_original, :logprior,
            :mean_to_original, :model_fingerprint, :move_counts, :move_probabilities, :nobs,
            :node_split_probability, :noise_scale_estimate, :noise_variance_conditional,
            # Backlog gap 1: the sampled leaf variance.
            :InverseGammaLeafScale, :leaf_variance_conditional, :draw_leaf_variance,
            :posterior_predictive, Symbol("posterior_predictive!"), :predict, Symbol("predict!"),
            :predictive_interval, Symbol("propose!"), Symbol("propose_grow!"),
            Symbol("propose_prune!"), Symbol("prune!"), Symbol("refresh_leaf_stats!"), :residuals,
            :response, Symbol("rollback!"), :rule_log_prior, Symbol("sample!"), :sigma,
            :sigma_to_original, :sigma_to_transformed, :split_probability,
            Symbol("structure_step!"), :transform_response, :transition_fingerprint, :tree_depths,
            :tree_key, :tree_sizes, :validate_sampler, :validate_state, :validate_tree, :varcount,
            :variance_to_original,
            # M5 interface strand.
            :BARTRegressor, :MidpointGrid, :PredictorMap, :PredictorVariable, :QuantileGrid,
            :UniformGrid, :convergence_diagnostics, :encode_predictors, :load_fit,
            :partial_dependence, :predictor_groups, :save_fit, :variable_inclusion,
            # M5 sampler core: change and swap, outcomes, split priors, the
            # embeddable sampler.
            :MoveProposal, Symbol("propose_change!"), Symbol("propose_swap!"),
            :AbstractOutcome, :GaussianOutcome, :ProbitOutcome, :AbstractModelConfig,
            :ProbitModelConfig, :probit_model_config, :AbstractSplitPrior, :UniformSplitPrior,
            :FixedSplitPrior, :DirichletSplitPrior, Symbol("set_response!"),
            Symbol("set_offset!"), Symbol("set_weights!"), Symbol("set_predictor!"), :split_state, :predict_latent,
            :class_probabilities, :split_probabilities, :posterior_inclusion_probabilities,
            # M7
            Symbol("grow_from_root!"),
            :BasisSampler, :BasisFit, :bart_basis, :basis_coefficients,
            # M8: the R BART superset.
            :LogitOutcome, :LogitModelConfig, :logit_model_config, :MultinomialFit,
            :bart_multinomial, :survival_expansion, :SurvivalFit, :bart_survival,
            :survival_function, :hazard_function, :CompetingRisksFit, :bart_competing_risks,
            :cumulative_incidence, :recurrent_expansion, :RecurrentFit, :bart_recurrent,
            :cumulative_intensity, :AFTFit, :bart_aft, :hotdeck_impute,
            # M7 part 3
            :RandomEffectsFit, :bart_random_effects, :random_effects,
            :HeteroskedasticFit, :bart_heteroskedastic, :conditional_variance,
            :CompositeFit, :bart_composite,
            # M7 part 4
            :BCFFit, :bcf, :cate, :ate, :potential_outcomes, :CloglogFit, :bart_cloglog,
            # Decision 0021, item 2: Murray's log-linear multinomial model.
            :LogLinearMultinomialFit, :bart_loglinear_multinomial,
            # Decision 0021: Murray's log-linear count models.
            :LogLinearCountFit, :bart_loglinear_count,
            # M8 follow-up.
            :BARTClassifier,
            # M9: the fixed-depth model.
            :FixedDepthSampler, :FixedDepthFit, :bart_fixed_depth,
            # M9: multivariate and mixed outcomes on the fixed-depth model.
            :MultivariateSampler, :MultivariateFit, :bart_multivariate,
            :error_covariance, :leaf_covariance,
            # M9: soft trees.
            :SoftFit, :bart_soft,
            # Backlog gap 8: the embeddable soft forest and SoftBart's two models.
            :SoftSampler, :SoftVaryingFit, :bart_soft_varying, :SoftPartialLinearFit,
            :bart_soft_partial_linear,
            # The bound on the soft-tree proposals (design note
            # specs/soft-bounded-redraw).
            :proposal_cap_events,
            # M9: categorical subset rules and varying coefficients (src/flex/).
            :bart_flex, :FlexFit, :varying_coefficients, :flex_prior_draws,
            # M9: bartMachine features and BART-BMA.
            :MIAFit, :bart_mia, :interaction_counts,
            :PermutationSelection, :permutation_selection, :interaction_detection,
            # Backlog gap 14: bartMachine's workflow functions and its MLJ model.
            :inclusion_replicates, :permutation_selection_cv, :rmse_by_ntrees,
            :covariate_importance_test, :linearity_test, :error_assumptions, :MIARegressor,
            :BMAFit, :bart_bma,
            # M9: particle Gibbs and the Turing entry points.
            :ParticleGibbsSampler, Symbol("set_loglikelihood!"), :bart_particle_gibbs, :ParticleGibbsFit,
            :bart_prior, :PGBART,
            # Backlog gap 10: variable importance by submodels.
            :submodel_importance,
            # Feature-superset gap 15: tree inspection.
            :retained_trees, :tree_nodes, :leaf_membership, :projection_weights,
            # Gap 26 of the superset audit: the posterior tree deviance.
            :tree_deviance,
            # Gap 28: kept grow-from-root and burn-in draws.
            :warmup_draws, :resume, :StochTreeFit, :load_stochtree, :predict_gp, :cate_gp,
            # Gap 31: R BART's rs.pbart, stratrs and srstepwise.
            :ShardedFit, :bart_sharded, :stratified_shards, :SurvivalRegressionFit,
            :survival_regression, :StepwiseSelection, :stepwise_survival,
        ]
    )

    # The docstrings this package attached to a name, read from the package's
    # own documentation table. `@doc` is not used: for a name owned by another
    # package (the StatsAPI verbs) it can return that package's docstring
    # alone, and this check is about ours.
    function own_docs(name::Symbol)
        binding = Base.Docs.aliasof(Base.Docs.Binding(BART, name))
        multidoc = get(Base.Docs.meta(BART), binding, nothing)
        multidoc === nothing && return ""
        return join(
            (
                join(String[part for part in docstr.text if part isa AbstractString])
                    for docstr in values(multidoc.docs)
            ), "\n"
        )
    end

    undocumented = String[]
    without_example = String[]
    for n in exported
        doc = own_docs(n)
        isempty(doc) && push!(undocumented, String(n))
        occursin("# Example", doc) || occursin("Example\n", doc) ||
            push!(without_example, String(n))
    end

    for n in (:NotImplementedError, :NumericalStateError)
        isempty(own_docs(n)) && push!(undocumented, String(n))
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
    @test occursin("sample_sd_zero_residual", own_docs(:noise_scale_estimate))
    @test occursin("nthin * nsave", own_docs(:bart))
    @test occursin("prior_only", own_docs(:BARTSampler))
    @test occursin("retained trees", own_docs(:predict))
    @test occursin("observation noise", own_docs(:predictive_interval))
    # Names shared with StatsAPI carry this package's own docstring.
    for name in (:predict, Symbol("predict!"), :fitted, :residuals, :nobs, :response)
        @test occursin("BARTFit", own_docs(name))
    end
    @test getfield(BART, :predict) === BART.StatsAPI.predict
    @test !(:fit in names(BART))
end
