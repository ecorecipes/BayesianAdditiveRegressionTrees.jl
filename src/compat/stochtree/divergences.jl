# The divergence register of the StochTree 0.4.5 Gaussian MCMC profile.
#
# Written for this package. Each entry describes behaviour of StochTree at
# tag v0.4.5 (commit 1c289728d3410b6c97f2991a9c8e3a4b6ae3325b) that was found
# while porting it and confirmed against states the instrumented engine
# wrote. The profile reproduces every one of them; the last column says what
# the package's own sampler does. The same list, with the evidence, is in
# design note parity/stochtree-gaussian-mcmc.

const _NATIVE_GRID = "Rules are (variable, cutpoint index) pairs on a finite grid fixed " *
    "before sampling; a rule is legal when both children are nonempty."

const _STOCHTREE_DIVERGENCES = Divergence[
    Divergence(
        :initial_residual_accumulation,
        "include/stochtree/tree_sampler.h, UpdateResidualEntireForest, called from " *
            "initialize_forest_model_active_forest_cpp in src/forest.cpp",
        "The starting forest predicts the same constant c = mean(response) / num_trees " *
            "from every tree, and the residual should lose num_trees * c. The loop never " *
            "resets its two accumulators, so observation i (one-based) loses the sum of k * c " *
            "for k = 1 .. i * num_trees. With standardize = TRUE, c is rounding noise and so " *
            "is the error. With standardize = FALSE and a response whose mean is not zero the " *
            "residual is wrong by an amount that grows with the square of the row number, and " *
            "it is never corrected, so the model is fitted to a different response.",
        "Reproduced exactly (stochtree_initial_residual!).",
        "The response is centred and scaled before sampling and the forest starts at " *
            "zero, so there is no starting adjustment."
    ),
    Divergence(
        :split_range_initialization,
        "include/stochtree/tree_sampler.h, VarSplitRange",
        "The interval a threshold is drawn from is meant to be the range of the split " *
            "variable in the leaf. The running maximum starts at the smallest positive normal " *
            "double (std::numeric_limits<double>::min()) and is only tested when a value does " *
            "not lower the running minimum. The interval therefore depends on the order of " *
            "the observations: values met in decreasing order leave the maximum at 2.2e-308, " *
            "which aborts the move when the values are positive and stretches the interval up " *
            "to zero when they are negative; the first observation never raises the maximum.",
        "Reproduced exactly (stochtree_split_range).",
        _NATIVE_GRID
    ),
    Divergence(
        :nonconstant_tests,
        "include/stochtree/tree_sampler.h, NodesNonConstantAfterSplit and NodeNonConstant",
        "The two tests that decide the reverse move probabilities use the same starting " *
            "values and the same if / else-if update. A node passes when its running maximum " *
            "exceeds its running minimum, which a single nonpositive value achieves and two " *
            "distinct positive values met in increasing order do not.",
        "Reproduced exactly (stochtree_node_nonconstant, stochtree_children_nonconstant).",
        "Whether a node can be split is decided from the legal rules of the grid."
    ),
    Divergence(
        :move_probabilities_inconsistent,
        "include/stochtree/tree_sampler.h, MCMCSampleTreeOneIter, MCMCGrowTreeOneIter and " *
            "MCMCPruneTreeOneIter",
        "The probability of proposing a grow is 1/2 or 1 according to whether some leaf " *
            "holds more than 2 * min_samples_leaf observations. The reverse probabilities in " *
            "the acceptance ratios are computed by other rules: after a grow, from the " *
            "non-constancy test and child sizes of at least 2 * min_samples_leaf; before a " *
            "prune, from the non-constancy test of the two children alone. Forward and " *
            "reverse proposal probabilities are therefore not those of one kernel.",
        "Reproduced exactly.",
        "Move probabilities come from one function of the tree state, used for both " *
            "directions; detailed balance is tested by enumeration."
    ),
    Divergence(
        :prune_to_root_probability,
        "include/stochtree/tree_sampler.h, MCMCPruneTreeOneIter",
        "The probability of proposing a grow from the pruned tree is taken as 1/2 when " *
            "the tree has ever allocated more than one node (tree->NumNodes() > 1), which is " *
            "always true for a tree being pruned. When the prune leaves a single node the " *
            "true probability is 1.",
        "Reproduced exactly.",
        "A single-node tree proposes a grow with probability 1 and the ratio uses that."
    ),
    Divergence(
        :silent_no_move,
        "include/stochtree/tree_sampler.h, MCMCGrowTreeOneIter",
        "A grow proposal can end in three ways without a Metropolis-Hastings decision: " *
            "the leaf is at max_depth; the threshold interval is empty (the function returns " *
            "at once); a child would be smaller than min_samples_leaf. None draws an " *
            "acceptance uniform, and nothing is recorded.",
        "Reproduced exactly; the three cases are outcomes 1 to 3 of StochTreeTreeTrace.",
        "An illegal proposal is impossible: the proposal draws from the legal rules. " *
            "A tree with no legal move makes a self-loop, which is recorded as such."
    ),
    Divergence(
        :continuous_thresholds_without_rule_term,
        "include/stochtree/tree_sampler.h, MCMCGrowTreeOneIter",
        "On the MCMC path there is no cutpoint grid: a threshold is a uniform draw on the " *
            "interval above, and the split variable is drawn from the variable weights " *
            "whether or not it can split the leaf. The acceptance ratio holds no term for the " *
            "rule, so the implied prior on rules is whatever makes it cancel. " *
            "cutpoint_grid_size is used by grow-from-root only.",
        "Reproduced exactly.",
        _NATIVE_GRID * " The rule prior is uniform over the legal rules of the node and " *
            "enters the ratio."
    ),
    Divergence(
        :normal_cache_discarded_each_sweep,
        "src/sampler.cpp, sample_mcmc_one_iteration_cpp; include/stochtree/distributions.h",
        "Normal variates are made in pairs and the second is cached in the leaf model's " *
            "sampler. A new leaf model is built for every sweep, so a cached variate is " *
            "carried from tree to tree within a sweep and thrown away at its end.",
        "Reproduced: stochtree_sweep! calls begin_block! on the variate source.",
        "Normal variates come from Julia's generator, one at a time."
    ),
    Divergence(
        :uniform_drawn_for_forced_choices,
        "include/stochtree/tree_sampler.h; include/stochtree/distributions.h, walker_vose",
        "Every discrete choice builds an alias table and draws one uniform, including the " *
            "choice between grow and prune when only one is possible and the choice of a leaf " *
            "in a single-node tree.",
        "Reproduced exactly.",
        "The choice between grow and prune draws nothing when only one of them is " *
            "available."
    ),
    Divergence(
        :alias_index_out_of_range,
        "include/stochtree/distributions.h, walker_vose::operator()",
        "The index is the integer part of u * n. For a uniform within one unit in the " *
            "last place of 1 and an n that is not a power of two the product can round to n, " *
            "one past the table. The probability is about 2^-53 per draw.",
        "Not reproduced: the profile raises a BoundsError where the engine reads past " *
            "its table.",
        "Discrete draws do not use an alias table."
    ),
    Divergence(
        :running_forest_prediction,
        "include/stochtree/tree_sampler.h, UpdateMeanModelTree",
        "The fitted values the engine returns are a running sum to which the change of " *
            "each tree's prediction is added, not the sum of the trees' current predictions. " *
            "The two differ by accumulated rounding.",
        "Reproduced: StochTreeState.forest_prediction.",
        "Fitted values are computed from the retained trees."
    ),
    Divergence(
        :improper_variance_prior_default,
        "R/bart.R, defaults sigma2_global_shape = 0 and sigma2_global_scale = 0",
        "The default prior on the error variance is the improper inverse-gamma(0, 0); " *
            "its conditional is inverse-gamma(n / 2, RSS / 2). The response is standardized " *
            "with the n - 1 standard deviation and the leaf scale has its own inverse-gamma " *
            "update by default. These are conventions, not defects, but they differ from the " *
            "classic calibrated prior.",
        "Reproduced as the profile's defaults (StochTreeConfig).",
        "A calibrated scaled inverse chi-squared prior on the error variance and a fixed " *
            "leaf scale."
    ),
    # Grow-from-root (milestone M7), design note parity/stochtree-gfr.
    Divergence(
        :gfr_options_dropped_by_bart,
        "R/config.R, createForestModelConfig, as called from bart() in R/bart.R",
        "createForestModelConfig passes its arguments to ForestModelConfig\$new by " *
            "position and leaves out cloglog_forest_shape and cloglog_forest_rate, so " *
            "cutpoint_grid_size arrives as the cloglog shape and num_features_subsample as " *
            "the cloglog rate. Through bart(), the grow-from-root sampler of the mean forest " *
            "therefore always uses a cutpoint grid of 100 and every predictor, whatever the " *
            "caller asked for. The instrumented engine's own record of the grid confirms it.",
        "The profile takes the grid size the sampler uses (StochTreeGFRConfig); to " *
            "reproduce bart() it must be 100, whatever bart() was given.",
        "Not applicable: the native grow-from-root sampler evaluates every rule of the " *
            "package's cutpoint grid."
    ),
    Divergence(
        :gfr_thinned_bin_never_closes,
        "src/cutpoint_candidates.cpp, FeatureCutpointGrid::ScanNumericCutpoints",
        "In a node with more observations than the grid size the candidates are thinned: " *
            "a bin closes when its length equals the step size (the node size divided by the " *
            "grid size in integer arithmetic) and the next value differs. If the next value " *
            "ties at that point the bin grows past the step size and can never close again, " *
            "so the rest of the node is one bin. With tied values, which every discretized " *
            "predictor has, a large node then offers only a few candidates at the lowest " *
            "values of each predictor, or none: in the fixture case gfr-thinned the root " *
            "(240 observations, step 2) has a single bin for both predictors and is never " *
            "split by the grow-from-root sampler.",
        "Reproduced exactly (stochtree_cutpoint_strides).",
        "Not applicable: no thinning; every grid rule with enough rows on both sides is a " *
            "candidate."
    ),
    Divergence(
        :gfr_kepsilon_single_precision,
        "include/stochtree/meta.h, kEpsilon",
        "The tolerance for equal predictor values and for a zero variable weight is " *
            "declared as the float literal 1e-15f, so it equals Float64(1f-15) = " *
            "1.0000000036274937e-15, not 1e-15. Values closer than that are one candidate.",
        "Reproduced (STOCHTREE_KEPSILON).",
        "Ties are exact equality of grid codes."
    ),
    Divergence(
        :gfr_cutpoint_mass,
        "include/stochtree/tree_sampler.h, SampleSplitRule",
        "The split weights follow the XBART paper: every valid (predictor, cutpoint) pair " *
            "has the same prior mass, so a predictor with more distinct values is chosen " *
            "more often, and \"no split\" is weighted by ((1 + depth)^beta / alpha - 1) " *
            "times the number of candidates. Variable weights only exclude predictors whose " *
            "weight is at most kEpsilon; their values do not enter. Candidates are the " *
            "distinct values of the node, not a grid fixed before sampling.",
        "Reproduced.",
        "The native grow-from-root sampler weights a rule by the package's own tree " *
            "prior: a variable in proportion to its weight among those with a legal rule, " *
            "then one of its legal grid cutpoints uniformly, with the depth prior's split " *
            "probability; \"no split\" has the complementary probability."
    ),
    Divergence(
        :gfr_warm_start_residual_rounding,
        "src/partition_tracker.cpp, ForestTracker::ReconstituteFromForest " *
            "(UpdateSampleTrackersResidualInternalNoBasis), called from resetForestModel in " *
            "R/bart.R before the MCMC chain",
        "Before the MCMC chain the engine re-evaluates the last grow-from-root forest and " *
            "replaces each residual r by (r - new) + old for every tree, where new and old " *
            "are the same number; the rounding of r - new can change the last bit of r. The " *
            "running forest prediction is replaced by a fresh sum over the trees.",
        "Reproduced (stochtree_warm_start!).",
        "The residual is carried over unchanged."
    ),
    # Leaf regression on a basis (milestone M7, part 2),
    # design note parity/stochtree-leaf-regression.
    Divergence(
        :root_reset_residual_rounding,
        "R/bart.R (the start of an MCMC chain without grow-from-root sweeps: " *
            "resetActiveForest, set_root_leaves, resetForestModel); src/partition_tracker.cpp, " *
            "ForestTracker::ReconstituteFromForest",
        "Before an MCMC chain that has no grow-from-root sweeps before it, bart() resets the " *
            "starting forest to roots, sets their values again and rebuilds its tracker, which " *
            "replaces each residual r by (r - new) + old for every tree with new and old the same " *
            "prediction. The rounding of r - new can change the last bit of r.",
        "Reproduced (stochtree_root_reset!), for constant leaves and with a basis.",
        "There is no such step; the residual is the response minus a forest of zeros."
    ),
    Divergence(
        :leaf_regression_starting_fit,
        "R/bart.R, the initialization of the mean forest when leaf_basis_train is given",
        "With a basis, the starting value of the forest (the mean of the scaled response) is " *
            "fitted by least squares on the basis with R's lm when it exceeds 1e-5 in magnitude, " *
            "and the coefficients divided by num_trees start every tree. With standardize = TRUE " *
            "the mean is rounding noise and every coefficient starts at mean / num_trees.",
        "Not reproduced: the profile raises an ArgumentError when the starting value exceeds " *
            "1e-5 (it does not reproduce R's QR decomposition).",
        "Every tree starts as a root whose coefficients are zero."
    ),
    Divergence(
        :multivariate_leaf_scale_fixed,
        "R/bart.R (sample_sigma2_leaf with ncol(leaf_basis_train) > 1)",
        "With more than one basis column bart() does not sample the leaf scale, although " *
            "sample_sigma2_leaf defaults to TRUE: it warns and switches the update off. The prior " *
            "covariance of a leaf stays at diag(2 v / num_trees), v the variance of the scaled " *
            "response. With one basis column the scalar leaf scale is sampled as for constant " *
            "leaves.",
        "The profile requires sample_sigma2_leaf = false for two columns instead of " *
            "switching it off.",
        "The prior covariance of a leaf is fixed in both models (leaf_covariance)."
    ),
    Divergence(
        :multivariate_eigen_rounding,
        "src/leaf_model.cpp (GaussianMultivariateRegressionLeafModel); " *
            "include/stochtree/normal_sampler.h; Eigen 3.4.1 as vendored",
        "The two-column model evaluates its log marginal likelihood, posterior and normal " *
            "draw with Eigen on dynamic-size matrices. Small products are evaluated two rows at a " *
            "time with Eigen's packet multiply-add, which is fused (vfmaq_f64) on 64-bit ARM and " *
            "not on x86-64 without FMA flags; so the engine's bits depend on the platform it was " *
            "built for. The posterior covariance is the LU inverse of the precision, computed " *
            "twice (once for the mean), and is not exactly symmetric; the Cholesky factor reads " *
            "its lower triangle.",
        "Reproduced for two basis columns, with the fusion chosen by eigen_fma (default: " *
            "fused on 64-bit ARM).",
        "Cholesky factorization of the posterior precision; no claim to the engine's bits."
    ),
    Divergence(
        :multivariate_unchecked_cholesky,
        "include/stochtree/normal_sampler.h, MultivariateNormalSampler::Sample",
        "The Cholesky factorization of the posterior covariance is not checked; if it fails " *
            "in floating point the draw uses an undefined factor.",
        "Not reproduced: the profile raises StochTreeInvalidState.",
        "The posterior precision is factorized and a failure is an error."
    ),
    # Additive random effects (milestone M7, part 3),
    # design note parity/stochtree-random-effects.
    Divergence(
        :rfx_prior_means_are_starting_values,
        "R/bart.R (random_effects_params working_parameter_prior_mean and " *
            "group_parameter_prior_mean); src/random_effects.cpp, WorkingParameterMean and " *
            "GroupParameterMean",
        "The prior means of the working parameter and of the group parameters are used only " *
            "as starting values: the conditional means the engine computes have no prior-mean " *
            "term, so every update draws from the conditional of a zero-mean prior. With the " *
            "default (zero) the two coincide, and the chain starts at alpha = 0 and xi = 0, so " *
            "the first update of every group parameter ignores the data.",
        "Reproduced: StochTreeRandomEffects takes the means as starting values.",
        "Zero-mean priors; the chain starts at alpha = 1 and xi = 0."
    ),
    Divergence(
        :rfx_variance_component_update,
        "src/random_effects.cpp, VarianceComponentShape and VarianceComponentScale",
        "Each diagonal entry s of the group-parameter covariance has an inverse-gamma " *
            "(shape a, scale b) prior and the group parameters are N(0, s), so its conditional " *
            "is inverse-gamma with shape a + G/2 and scale b + sum(xi^2)/2. The engine draws " *
            "from shape a + G and scale b + sum(xi^2): both increments are doubled. The " *
            "conditional mean is about the same for many groups, but the draw is too " *
            "concentrated and the chain does not target the posterior of the stated model.",
        "Reproduced exactly (stochtree_rfx_variance_parameters).",
        "Shape a + G/2 and scale b + sum(xi^2)/2, the conditional of the stated model, " *
            "checked against a closed form and by simulation."
    ),
    Divergence(
        :rfx_tracker_reset_rounding,
        "src/random_effects.cpp, RandomEffectsTracker::ResetFromSample, called through " *
            "resetRandomEffectsTracker in R/bart.R after grow-from-root sweeps",
        "Before the MCMC chain the random effects are reset from the last grow-from-root " *
            "sample, which is the current state: each residual r becomes (r - p) + q with p the " *
            "prediction recomputed from that state and q the tracker's, the same number, so " *
            "only the rounding of r - p changes r. Without grow-from-root sweeps the reset " *
            "returns the parameters to their starting values.",
        "Reproduced (stochtree_rfx_warm_reset!, stochtree_rfx_root_reset!).",
        "There is no reset."
    ),
    Divergence(
        :rfx_eigen_blocked_product,
        "src/random_effects.cpp (X_group.transpose() * X_group); Eigen 3.4.1 as vendored, " *
            "GeneralProduct.h and GeneralBlockPanelKernel.h",
        "The Gram matrix of a group's basis rows is an Eigen product whose evaluation path " *
            "depends on the group size: coefficient by coefficient (a vectorized reduction) for " *
            "fewer than 20 - 2k rows, otherwise a matrix-vector fallback (one column) or the " *
            "blocked matrix-product kernel (two columns), which accumulates each column with a " *
            "multiply-add and from 48 rows on splits the inner dimension into blocks whose size " *
            "depends on the processor's cache. The returned bits therefore depend on the group " *
            "sizes, the platform's fused multiply-add and its cache sizes.",
        "Reproduced for one basis column at any group size and for two columns up to 47 rows " *
            "per group; a larger group with two columns raises an ArgumentError.",
        "Ordinary sums; no claim to the engine's bits."
    ),
    # Learned variance forests (milestone M7, part 3),
    # design note parity/stochtree-variance-forest.
    Divergence(
        :variance_forest_fixes_global_variance,
        "R/bart.R (runtime checks for the variance forest)",
        "With a variance forest bart() does not sample the global error variance although " *
            "sample_sigma2_global defaults to TRUE: it warns and switches the update off, so the " *
            "variance of observation i is sigma2_init * exp(g(x_i)) with sigma2_init the variance " *
            "of the standardized response, and the scale of the variance is carried by the " *
            "forest alone.",
        "The profile requires sample_sigma2_global = false with a variance forest instead of " *
            "switching it off.",
        "sigma2 keeps the package's noise prior and is sampled; the variance is " *
            "sigma2 * exp(g(x))."
    ),
    Divergence(
        :variance_weights_round_trip,
        "include/stochtree/tree_sampler.h, UpdateVarModelTree; src/forest.cpp, " *
            "initialize_forest_model_active_forest_cpp; include/stochtree/data.h, " *
            "SetVarWeightValue",
        "The mean forest reads variance weights w_i that stand for exp(g(x_i)) but are not " *
            "recomputed from g: they start at sigma2_init itself (not exp of the trees' sum), " *
            "and every update of a variance tree replaces w by exp(log(w) - g_t) before and " *
            "exp(log(w) + g_t) after, two log and exp round trips per tree and sweep, so w drifts " *
            "from exp(g) by rounding.",
        "Reproduced exactly (stochtree_variance_tree_update!, stochtree_variance_root_reset!).",
        "The weights are exp(-g(x_i)) computed from the ensemble at every sweep."
    ),
    Divergence(
        :variance_forest_lgamma,
        "src/leaf_model.cpp, LogLinearVarianceLeafModel::SuffStatLogMarginalLikelihood " *
            "(boost::math::lgamma)",
        "The log marginal likelihood of a variance-forest node calls Boost's lgamma, whose " *
            "last bits may differ from other implementations.",
        "Not reproduced: the profile uses SpecialFunctions.loggamma. The value enters only " *
            "the comparison of the log acceptance ratio with the log of a uniform, never the " *
            "state, so the trajectories are identical unless a comparison falls within a few " *
            "units in the last place; none did in the fixtures.",
        "SpecialFunctions.loggamma."
    ),
    # Milestone M7, part 4: Bayesian causal forests and the cloglog model.
    # The evidence is in design note parity/stochtree-bcf and
    # design note parity/stochtree-cloglog.
    Divergence(
        :bcf_initial_forest_subtracted_twice,
        "R/bcf.R (prepare_for_sampler followed by adjust_residual for each forest); " *
            "include/stochtree/tree_sampler.h, UpdateResidualEntireForest",
        "bcf() initializes each forest, which subtracts its starting prediction from the " *
            "residual, and then calls adjust_residual, which subtracts it again, both with the " *
            "unreset accumulators of initial_residual_accumulation. The second call also leaves " *
            "the tracker holding those running sums as the trees' predictions, which the reset " *
            "before an MCMC chain, or the first grow-from-root update, adds back. With " *
            "standardize = TRUE the starting prediction is rounding noise and so is the effect.",
        "Reproduced exactly (stochtree_adjust_residual!).",
        "The residual starts at the transformed response and both ensembles at zero."
    ),
    Divergence(
        :bcf_gfr_tau_leaf_scale,
        "R/bcf.R, the grow-from-root loop (sample_sigma2_leaf_tau)",
        "In a grow-from-root sweep bcf() draws the treatment forest's leaf scale and records " *
            "it, but then updates the prognostic forest's configuration with the prognostic " *
            "scale instead of the treatment forest's with the new one; the treatment forest keeps " *
            "its starting scale through every grow-from-root sweep. The last draw takes effect " *
            "when the MCMC chain starts from the last grow-from-root forest.",
        "Reproduced exactly (sample_bcf).",
        "The native bcf has no grow-from-root path and keeps the treatment leaf scale fixed."
    ),
    Divergence(
        :bcf_r_generator_options,
        "R/bcf.R (sample_intercept, adaptive_coding, the internal propensity model)",
        "With its defaults bcf() draws the treatment intercept tau_0 (sample_intercept = " *
            "TRUE) and, for a binary treatment with adaptive_coding = TRUE, the codings b_0 and " *
            "b_1 with R's rnorm after set.seed(random_seed), solves with R's linear algebra, and " *
            "without a supplied propensity fits an internal bart() first.",
        "Not reproduced: the profile requires sample_intercept = false, adaptive_coding = " *
            "false and a supplied propensity (or propensity_covariate = :none), so that only " *
            "the engine's own generator is used.",
        "No intercept parameter (the treatment forest's leaves carry it), the treatment " *
            "enters as given, and the propensity is a required, explicit argument."
    ),
    Divergence(
        :bcf_propensity_weight_sum,
        "R/bcf.R (variable_weights_mu / sum(variable_weights_mu))",
        "The variable weights of both forests are divided by their sum, taken by R's sum(), " *
            "which accumulates in long double: 80-bit on x86-64, the same as double on 64-bit " *
            "ARM. With the propensity appended, 1/p is divided by (p + 1)/p.",
        "The profile sums left to right in double, which is R's arithmetic where long double " *
            "is double (the generating platform); on x86-64 a weight can differ in its last bit. " *
            "Not checked on the reference runner.",
        "Split variables are drawn by the package's split prior."
    ),
    Divergence(
        :bcf_probit_latent_omits_tau0,
        "R/bcf.R (the probit branch of the MCMC loop: the latent draw, the residual reset " *
            "and the tau_0 update)",
        "With a probit outcome and sample_intercept = TRUE, the latent variables are drawn " *
            "around the forests' prediction (plus random effects and the offset) without " *
            "tau_0 * Z, the residual is reset without subtracting tau_0 * Z, and the tau_0 " *
            "update then removes only the change in tau_0. The latent step does not condition " *
            "on tau_0, so the chain does not target the stated model; observed in the screen " *
            "of test/reference/bcf-stochtree-manifest.json, where the engine's tau_0 stays " *
            "near 0 and the treatment forest carries the effect.",
        "Not reproduced: the profile refuses sample_intercept = true " *
            "(bcf_r_generator_options).",
        "bcf with outcome = ProbitOutcome() and the treatment intercept draws the latent " *
            "variables around the full linear predictor, including tau_0 * Z (decision 0021 " *
            "item 3)."
    ),
    Divergence(
        :cloglog_leaf_prior_ignored,
        "R/bart.R (cloglog_leaf_prior_shape, cloglog_leaf_prior_scale, cloglog_forest_shape, " *
            "cloglog_forest_rate)",
        "bart() reads mean_forest_params\$cloglog_leaf_prior_shape and _scale but never uses " *
            "them: the leaves' prior exp(leaf) ~ Gamma(2, rate 2) and the cutpoint increments' " *
            "prior, the same, are fixed. A caller's values are silently ignored, and what is " *
            "called a scale is used as a rate.",
        "Reproduced: the profile fixes shape and rate at 2.",
        "bart_cloglog takes the shape and rate of both priors as keywords and uses them; " *
            "the leaves' default is calibrated to the number of trees (shape m / c^2 + 1/2, " *
            "rate m / c^2), so that the linear predictor has prior mean near zero."
    ),
    Divergence(
        :cloglog_first_cutpoint_drawn,
        "src/ordinal_sampler.cpp, OrdinalSampler::UpdateGammaParams",
        "Every cutpoint increment, the first included, is drawn from its gamma conditional; " *
            "the first is then overwritten with gamma_0 = 0 for identifiability. The draw spends " *
            "variates and is discarded; the state sampled is that of the model with gamma_0 fixed.",
        "Reproduced exactly (stochtree_cloglog_cutpoints!).",
        "gamma_0 is fixed at zero and not drawn."
    ),
    Divergence(
        :cloglog_latents_reset_before_chain,
        "R/bart.R, the reset before the MCMC chain for a cloglog link",
        "Before the MCMC chain bart() sets every latent variable to zero (after " *
            "grow-from-root sweeps as well as from the root), so the first MCMC sweep samples the " *
            "forest with latent values that are not a draw from their conditional; the chain " *
            "corrects this from the second sweep on.",
        "Reproduced exactly (sample_cloglog).",
        "The latent variables are drawn from their conditional before the first forest " *
            "update."
    ),
    Divergence(
        :cloglog_lgamma,
        "src/leaf_model.cpp, CloglogOrdinalLeafModel::SuffStatLogMarginalLikelihood " *
            "(boost::math::lgamma)",
        "As variance_forest_lgamma: Boost's lgamma in the log marginal likelihood of a node.",
        "Not reproduced: SpecialFunctions.loggamma; it enters only acceptance comparisons, and " *
            "the fixtures' trajectories are identical.",
        "SpecialFunctions.loggamma."
    ),
]

divergences(::StochTree) = _STOCHTREE_DIVERGENCES
