# The divergence register of the StochTree 0.4.5 Gaussian MCMC profile.
#
# Written for this package. Each entry describes behaviour of StochTree at
# tag v0.4.5 (commit 1c289728d3410b6c97f2991a9c8e3a4b6ae3325b) that was found
# while porting it and confirmed against states the instrumented engine
# wrote. The profile reproduces every one of them; the last column says what
# the package's own sampler does. The same list, with the evidence, is in
# lab/wiki/parity/stochtree-gaussian-mcmc.md.

const _NATIVE_GRID = "Rules are (variable, cutpoint index) pairs on a finite grid fixed " *
                     "before sampling; a rule is legal when both children are nonempty."

const _STOCHTREE_DIVERGENCES = Divergence[
    Divergence(:initial_residual_accumulation,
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
        "zero, so there is no starting adjustment."),
    Divergence(:split_range_initialization,
        "include/stochtree/tree_sampler.h, VarSplitRange",
        "The interval a threshold is drawn from is meant to be the range of the split " *
        "variable in the leaf. The running maximum starts at the smallest positive normal " *
        "double (std::numeric_limits<double>::min()) and is only tested when a value does " *
        "not lower the running minimum. The interval therefore depends on the order of " *
        "the observations: values met in decreasing order leave the maximum at 2.2e-308, " *
        "which aborts the move when the values are positive and stretches the interval up " *
        "to zero when they are negative; the first observation never raises the maximum.",
        "Reproduced exactly (stochtree_split_range).",
        _NATIVE_GRID),
    Divergence(:nonconstant_tests,
        "include/stochtree/tree_sampler.h, NodesNonConstantAfterSplit and NodeNonConstant",
        "The two tests that decide the reverse move probabilities use the same starting " *
        "values and the same if / else-if update. A node passes when its running maximum " *
        "exceeds its running minimum, which a single nonpositive value achieves and two " *
        "distinct positive values met in increasing order do not.",
        "Reproduced exactly (stochtree_node_nonconstant, stochtree_children_nonconstant).",
        "Whether a node can be split is decided from the legal rules of the grid."),
    Divergence(:move_probabilities_inconsistent,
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
        "directions; detailed balance is tested by enumeration."),
    Divergence(:prune_to_root_probability,
        "include/stochtree/tree_sampler.h, MCMCPruneTreeOneIter",
        "The probability of proposing a grow from the pruned tree is taken as 1/2 when " *
        "the tree has ever allocated more than one node (tree->NumNodes() > 1), which is " *
        "always true for a tree being pruned. When the prune leaves a single node the " *
        "true probability is 1.",
        "Reproduced exactly.",
        "A single-node tree proposes a grow with probability 1 and the ratio uses that."),
    Divergence(:silent_no_move,
        "include/stochtree/tree_sampler.h, MCMCGrowTreeOneIter",
        "A grow proposal can end in three ways without a Metropolis-Hastings decision: " *
        "the leaf is at max_depth; the threshold interval is empty (the function returns " *
        "at once); a child would be smaller than min_samples_leaf. None draws an " *
        "acceptance uniform, and nothing is recorded.",
        "Reproduced exactly; the three cases are outcomes 1 to 3 of StochTreeTreeTrace.",
        "An illegal proposal is impossible: the proposal draws from the legal rules. " *
        "A tree with no legal move makes a self-loop, which is recorded as such."),
    Divergence(:continuous_thresholds_without_rule_term,
        "include/stochtree/tree_sampler.h, MCMCGrowTreeOneIter",
        "On the MCMC path there is no cutpoint grid: a threshold is a uniform draw on the " *
        "interval above, and the split variable is drawn from the variable weights " *
        "whether or not it can split the leaf. The acceptance ratio holds no term for the " *
        "rule, so the implied prior on rules is whatever makes it cancel. " *
        "cutpoint_grid_size is used by grow-from-root only.",
        "Reproduced exactly.",
        _NATIVE_GRID * " The rule prior is uniform over the legal rules of the node and " *
        "enters the ratio."),
    Divergence(:normal_cache_discarded_each_sweep,
        "src/sampler.cpp, sample_mcmc_one_iteration_cpp; include/stochtree/distributions.h",
        "Normal variates are made in pairs and the second is cached in the leaf model's " *
        "sampler. A new leaf model is built for every sweep, so a cached variate is " *
        "carried from tree to tree within a sweep and thrown away at its end.",
        "Reproduced: stochtree_sweep! calls begin_block! on the variate source.",
        "Normal variates come from Julia's generator, one at a time."),
    Divergence(:uniform_drawn_for_forced_choices,
        "include/stochtree/tree_sampler.h; include/stochtree/distributions.h, walker_vose",
        "Every discrete choice builds an alias table and draws one uniform, including the " *
        "choice between grow and prune when only one is possible and the choice of a leaf " *
        "in a single-node tree.",
        "Reproduced exactly.",
        "The choice between grow and prune draws nothing when only one of them is " *
        "available."),
    Divergence(:alias_index_out_of_range,
        "include/stochtree/distributions.h, walker_vose::operator()",
        "The index is the integer part of u * n. For a uniform within one unit in the " *
        "last place of 1 and an n that is not a power of two the product can round to n, " *
        "one past the table. The probability is about 2^-53 per draw.",
        "Not reproduced: the profile raises a BoundsError where the engine reads past " *
        "its table.",
        "Discrete draws do not use an alias table."),
    Divergence(:running_forest_prediction,
        "include/stochtree/tree_sampler.h, UpdateMeanModelTree",
        "The fitted values the engine returns are a running sum to which the change of " *
        "each tree's prediction is added, not the sum of the trees' current predictions. " *
        "The two differ by accumulated rounding.",
        "Reproduced: StochTreeState.forest_prediction.",
        "Fitted values are computed from the retained trees."),
    Divergence(:improper_variance_prior_default,
        "R/bart.R, defaults sigma2_global_shape = 0 and sigma2_global_scale = 0",
        "The default prior on the error variance is the improper inverse-gamma(0, 0); " *
        "its conditional is inverse-gamma(n / 2, RSS / 2). The response is standardized " *
        "with the n - 1 standard deviation and the leaf scale has its own inverse-gamma " *
        "update by default. These are conventions, not defects, but they differ from the " *
        "classic calibrated prior.",
        "Reproduced as the profile's defaults (StochTreeConfig).",
        "A calibrated scaled inverse chi-squared prior on the error variance and a fixed " *
        "leaf scale."),
    # Grow-from-root (milestone M7), lab/wiki/parity/stochtree-gfr.md.
    Divergence(:gfr_options_dropped_by_bart,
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
        "package's cutpoint grid."),
    Divergence(:gfr_thinned_bin_never_closes,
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
        "candidate."),
    Divergence(:gfr_kepsilon_single_precision,
        "include/stochtree/meta.h, kEpsilon",
        "The tolerance for equal predictor values and for a zero variable weight is " *
        "declared as the float literal 1e-15f, so it equals Float64(1f-15) = " *
        "1.0000000036274937e-15, not 1e-15. Values closer than that are one candidate.",
        "Reproduced (STOCHTREE_KEPSILON).",
        "Ties are exact equality of grid codes."),
    Divergence(:gfr_cutpoint_mass,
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
        "probability; \"no split\" has the complementary probability."),
    Divergence(:gfr_warm_start_residual_rounding,
        "src/partition_tracker.cpp, ForestTracker::ReconstituteFromForest " *
        "(UpdateSampleTrackersResidualInternalNoBasis), called from resetForestModel in " *
        "R/bart.R before the MCMC chain",
        "Before the MCMC chain the engine re-evaluates the last grow-from-root forest and " *
        "replaces each residual r by (r - new) + old for every tree, where new and old " *
        "are the same number; the rounding of r - new can change the last bit of r. The " *
        "running forest prediction is replaced by a fresh sum over the trees.",
        "Reproduced (stochtree_warm_start!).",
        "The residual is carried over unchanged."),
    # Leaf regression on a basis (milestone M7, part 2),
    # lab/wiki/parity/stochtree-leaf-regression.md.
    Divergence(:root_reset_residual_rounding,
        "R/bart.R (the start of an MCMC chain without grow-from-root sweeps: " *
        "resetActiveForest, set_root_leaves, resetForestModel); src/partition_tracker.cpp, " *
        "ForestTracker::ReconstituteFromForest",
        "Before an MCMC chain that has no grow-from-root sweeps before it, bart() resets the " *
        "starting forest to roots, sets their values again and rebuilds its tracker, which " *
        "replaces each residual r by (r - new) + old for every tree with new and old the same " *
        "prediction. The rounding of r - new can change the last bit of r.",
        "Reproduced (stochtree_root_reset!), for constant leaves and with a basis.",
        "There is no such step; the residual is the response minus a forest of zeros."),
    Divergence(:leaf_regression_starting_fit,
        "R/bart.R, the initialization of the mean forest when leaf_basis_train is given",
        "With a basis, the starting value of the forest (the mean of the scaled response) is " *
        "fitted by least squares on the basis with R's lm when it exceeds 1e-5 in magnitude, " *
        "and the coefficients divided by num_trees start every tree. With standardize = TRUE " *
        "the mean is rounding noise and every coefficient starts at mean / num_trees.",
        "Not reproduced: the profile raises an ArgumentError when the starting value exceeds " *
        "1e-5 (it does not reproduce R's QR decomposition).",
        "Every tree starts as a root whose coefficients are zero."),
    Divergence(:multivariate_leaf_scale_fixed,
        "R/bart.R (sample_sigma2_leaf with ncol(leaf_basis_train) > 1)",
        "With more than one basis column bart() does not sample the leaf scale, although " *
        "sample_sigma2_leaf defaults to TRUE: it warns and switches the update off. The prior " *
        "covariance of a leaf stays at diag(2 v / num_trees), v the variance of the scaled " *
        "response. With one basis column the scalar leaf scale is sampled as for constant " *
        "leaves.",
        "The profile requires sample_sigma2_leaf = false for two columns instead of " *
        "switching it off.",
        "The prior covariance of a leaf is fixed in both models (leaf_covariance)."),
    Divergence(:multivariate_eigen_rounding,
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
        "Cholesky factorization of the posterior precision; no claim to the engine's bits."),
    Divergence(:multivariate_unchecked_cholesky,
        "include/stochtree/normal_sampler.h, MultivariateNormalSampler::Sample",
        "The Cholesky factorization of the posterior covariance is not checked; if it fails " *
        "in floating point the draw uses an undefined factor.",
        "Not reproduced: the profile raises StochTreeInvalidState.",
        "The posterior precision is factorized and a failure is an error."),
]

divergences(::StochTree) = _STOCHTREE_DIVERGENCES
