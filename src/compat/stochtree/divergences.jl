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
]

divergences(::StochTree) = _STOCHTREE_DIVERGENCES
