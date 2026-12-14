using Test
include("reference_mode.jl")
include("parity_support.jl")
const REFERENCE_MODE = ReferenceMode.mode()

using BayesianAdditiveRegressionTrees
using JSON
using SHA

const BART = BayesianAdditiveRegressionTrees
const _TESTDIR = @__DIR__
const _REPO = dirname(_TESTDIR)

# M2 test support: an independent enumeration of bounded tree supports (it
# does not use the package) and the helpers shared by the M2 test files.
include("tree_reference.jl")
include("tree_test_support.jl")
# M3 test support: the exact posterior of a small ensemble with the noise
# variance integrated numerically (independent of the package), and the
# helpers shared by the sampler test files.
include("ensemble_reference.jl")
include("sampler_test_support.jl")
# M4 test support for the alternative tree-prior policies and the classic
# engines: an independent enumeration under the globally conditioned prior,
# the two tiny problems and their exact posteriors.
include("grid_tree_reference.jl")
include("m4_tiny_problems.jl")
include("m4_exact_support.jl")
# M5 sampler-core support: the four-move kernel reference (change and swap),
# the exact probit posterior by quadrature, and the ensemble posterior with
# weights and extra Gaussian components. None uses the package.
include("m5_move_reference.jl")
include("m5_probit_reference.jl")
include("m5_ensemble_reference.jl")
# M8 support: the exact posterior of a one-tree binary model with a general
# link (logit), by quadrature. Does not use the package.
include("m8_binary_reference.jl")
# M8 support: the exact posterior of a one-tree accelerated failure time model
# with right censoring, by quadrature. Does not use the package.
include("m8_aft_reference.jl")
# M9 support: the soft-tree model and the exact posterior of a one-tree
# problem by quadrature. Does not use the package.
include("m9_softbart_reference.jl")
# M9 support: the enumerated rule and tree priors, the exact grow-and-prune
# kernel and exact posteriors of the categorical-subset model. Does not use
# the package.
include("flex_reference.jl")
include("pgbart_reference.jl")
# The Julia side of the classic-engine oracles: workload preparation, record
# validation, diagnostics and the equivalence screen. Loading it needs no
# engine.
include(joinpath("reference", "oracle_runner.jl"))
include(joinpath("reference", "equivalence.jl"))
# M4 parity support for the StochTree profile: the layout shared with the
# fixture generator, and the helpers that read the stored fixtures. Neither
# needs the engine.
include(joinpath("reference", "stochtree", "fixture_layout.jl"))
include("compat_stochtree_support.jl")

# Test files that need a live reference engine (test/reference/setup.sh). A
# file is added here only together with the suite it names.
const REFERENCE_FILES = String[]
# M4: the black-box adapters for dbarts, BART `wbart` and BayesTree, and the
# short plans of test/reference/equivalence-manifest.json.
push!(REFERENCE_FILES, joinpath("reference", "test_classic_oracles.jl"))
# M5 sampler core: dbarts probit and precision weights against exact
# posteriors (test/reference/m5-oracle-manifest.json).
push!(REFERENCE_FILES, joinpath("reference", "test_m5_oracles.jl"))
# M8: BART 2.9.10's binary, categorical, survival, AFT and weighted samplers
# against the package (test/reference/m8-equivalence-manifest.json).
push!(REFERENCE_FILES, joinpath("reference", "test_m8_oracles.jl"))
# M9: the categorical-subset model against flexBART 2.0.6
# (test/reference/m9-flexbart-manifest.json).
push!(REFERENCE_FILES, joinpath("reference", "test_m9_flexbart_oracles.jl"))
# Backlog gap 5: the sparse prior, binary outcomes and the variance ensemble
# against flexBART 2.0.6 (test/reference/m9-flexbart-addendum1-manifest.json).
push!(REFERENCE_FILES, joinpath("reference", "test_m9_flexbart_addendum_oracles.jl"))
# M9: the fixed-depth model against bartz 0.14.0, P0 kernels and the short
# plan of test/reference/bartz-equivalence-manifest.json (needs
# test/reference/setup_bartz.sh).
push!(REFERENCE_FILES, joinpath("reference", "test_bartz_oracles.jl"))
# M9: multivariate and mixed outcomes against bartz 0.14.0, P0 kernels and the
# short plan of test/reference/bartz-multivariate-manifest.json (same
# environment).
push!(REFERENCE_FILES, joinpath("reference", "test_bartz_multivariate_oracles.jl"))
# M9: SoftBart 1.0.3's soft-tree ensembles against the package and the exact
# one-tree posterior (test/reference/m9-softbart-manifest.json).
push!(REFERENCE_FILES, joinpath("reference", "test_m9_softbart_oracles.jl"))
# M9: the MIA model against bartMachine 1.4.2, short plan of
# test/reference/bartmachine-equivalence-manifest.json (needs a JDK).
push!(REFERENCE_FILES, joinpath("reference", "test_bartmachine_oracles.jl"))
# Backlog gaps 13 and 14: Shapiro-Wilk against R, and bartMachine 1.4.2's mean
# imputation and interaction constraints (test/reference/
# bartmachine-addendum1-manifest.json).
push!(REFERENCE_FILES, joinpath("reference", "test_bartmachine_addendum_oracles.jl"))
# M9: BART-BMA (approximate) against bartBMA 1.0, the predictive comparison
# of test/reference/bartbma-comparison-manifest.json.
push!(REFERENCE_FILES, joinpath("reference", "test_bartbma_oracles.jl"))
push!(REFERENCE_FILES, joinpath("reference", "test_m9_pymc_bart_oracles.jl"))
# Gap 31: bart_sharded against BART 2.9.10's rs.pbart, short plan of
# test/reference/rs-pbart-manifest.json.
push!(REFERENCE_FILES, joinpath("reference", "test_rs_pbart_oracles.jl"))
const COMPLETED_REFERENCE = Set{String}()

# `Base.include(Main, abspath)` rather than bare `include`: this is called
# from inside a function, so a relative path would resolve against the
# caller's context rather than the test directory.
function _inc(f::AbstractString)
    is_reference = f in REFERENCE_FILES
    (REFERENCE_MODE.only && !is_reference) && return nothing
    (REFERENCE_MODE.skip && is_reference) && return nothing
    if REFERENCE_MODE.progress
        println(stderr, "> ", f)
        flush(stderr)
    end
    result = Base.include(Main, joinpath(_TESTDIR, f))
    is_reference && push!(COMPLETED_REFERENCE, f)
    return result
end

# Shared realization used wherever a test needs a valid model configuration.
# The numbers are arbitrary valid values, not a calibration of any dataset.
reference_model(; kwargs...) = GaussianModelConfig(;
    response_offset = 0.0, response_scale = 1.0, sigest_transformed = 0.25,
    lambda = 0.012, cutpoints_sha256 = "0"^64, features_sha256 = "f"^64, kwargs...
)
reference_transition(; kwargs...) =
    TransitionConfig(; seed = 2026112701, initial_sigma2 = 0.0625, kwargs...)

# One outer testset: a bare top-level @testset throws at its `end` when it
# contains failures, which would abort the suite at the first failing section.
@testset "BayesianAdditiveRegressionTrees.jl test suite" begin

    # The switch logic runs in every mode, so that the strict reference job
    # also exercises it.
    include("test_reference_mode.jl")

    if !REFERENCE_MODE.only
        @eval using Aqua
        @testset "Aqua static checks" begin
            Aqua.test_all(BayesianAdditiveRegressionTrees)
        end
    end

    _inc("test_docstrings.jl")
    _inc("test_validation.jl")
    _inc("test_fingerprints.jl")
    # M1: data layer, prior calibration, Gaussian leaf kernels (layers T1,
    # T3 and T8 of design note plan/testing-and-validation).
    _inc("test_data.jl")
    _inc("test_priors.jl")
    _inc("test_leafmodels.jl")
    _inc("test_conditional_draws.jl")
    # M2: trees, partitions, tree prior, grow and prune proposals (layers
    # T2, T3, T4 and T8).
    _inc("test_trees.jl")
    _inc("test_partitions.jl")
    _inc("test_treeprior.jl")
    _inc("test_proposals.jl")
    _inc("test_structure_chain.jl")
    # M3: noise-scale estimate, the backfitting sampler, retention,
    # prediction (layers T2 to T4 and T8). `BART_TEST_LONG=true` extends the
    # Friedman check from 3 seeds to 20.
    _inc("test_noise_scale.jl")
    _inc("test_sampler_conditionals.jl")
    _inc("test_sampler_exact.jl")
    _inc("test_sampler_prior.jl")
    _inc("test_sampler_invariants.jl")
    _inc("test_predict.jl")
    _inc("test_sampler_friedman.jl")
    _inc("test_sampler_quality.jl")
    # M4: the alternative tree-prior policies that state the targets of the
    # classic engines (layers T2 to T4 and T8). No engine is needed.
    _inc("test_grid_policy.jl")
    # M4: diagnostics, the screen, workload preparation and record
    # validation of the classic-engine oracles, without any engine.
    _inc("test_oracle_support.jl")
    _inc("test_benchmark_kit.jl")
    _inc("test_parity_support.jl")
    # M4: compatibility mode. The harness, then the StochTree 0.4.5 profile
    # against golden fixtures the instrumented engine produced (P0 kernels,
    # P1a single transitions, P1b whole runs, and a statistical check). The
    # fixtures are stored, so these run without the engine.
    _inc("test_compat_harness.jl")
    _inc("test_compat_stochtree_kernels.jl")
    _inc("test_compat_stochtree_steps.jl")
    _inc("test_compat_stochtree_trajectory.jl")
    _inc("test_compat_stochtree_posterior.jl")
    # M5 interface strand: predictors from tables and cutpoint rules,
    # summaries, serialization, and the package extensions.
    _inc("test_preprocessing.jl")
    _inc("test_summaries.jl")
    # Gap 26 of the superset audit: the posterior tree deviance (BART.jl port).
    _inc("test_tree_deviance.jl")
    _inc("test_serialization.jl")
    _inc("test_extensions.jl")
    # M5 sampler-core strand: change and swap moves, the probit outcome,
    # observation weights, split priors and the embeddable sampler.
    # `BART_TEST_LONG=true` adds seeds to the probit and sparse simulations.
    _inc("test_change_swap.jl")
    _inc("test_probit.jl")
    _inc("test_weights.jl")
    _inc("test_split_priors.jl")
    # Backlog gap 24: DART's augment, Linero's data augmentation of the
    # split probabilities.
    _inc("test_dart_augment.jl")
    _inc("test_embedding.jl")
    # Backlog gap 16: replacing a predictor, the response or the offsets in a
    # live sampler (dbarts' setPredictor and its relatives).
    _inc("test_live_updates.jl")
    # M6: the draws of short runs for fixed seeds, pinned before the
    # performance work, so that an optimisation cannot change them unnoticed.
    _inc("test_pinned_draws.jl")
    _inc("test_performance_kernels.jl")
    # Backlog gap 9: within-chain threading (`row_block`).
    _inc("test_row_threads.jl")
    # M7: grow-from-root sweeps of the native sampler, and the StochTree
    # 0.4.5 profile's grow-from-root sampler against its fixtures.
    _inc("test_gfr.jl")
    _inc("test_compat_stochtree_gfr.jl")
    # M7 part 2: leaf regression on a basis, native and in the profile.
    _inc("test_leaf_regression.jl")
    _inc("test_compat_stochtree_m7.jl")
    # M7 part 3: additive random effects, native and in the profile.
    _inc("test_random_effects.jl")
    _inc("test_compat_stochtree_m7_models.jl")
    _inc("test_heteroskedastic.jl")
    # M7 part 4: Bayesian causal forests and complementary log-log outcomes,
    # native and in the profile.
    _inc("test_bcf.jl")
    _inc("test_cloglog.jl")
    _inc("test_compat_stochtree_m7_part4.jl")
    # Backlog gap 11: grow-from-root sweeps in the M7 models and feature
    # subsampling.
    _inc("test_gfr_kernels.jl")
    _inc("test_gfr_models.jl")
    # Backlog gap 22: XBART's no-split multiplier in the grow-from-root sweeps
    # and adaptive treatment coding in bcf.
    _inc("test_xbart_options.jl")
    _inc("test_gfr_nosplit_models.jl")
    # M8: the R BART superset - logit, multinomial, time-to-event models,
    # hot-deck imputation.
    _inc("test_logit.jl")
    _inc("test_multinomial.jl")
    # Gap 19 of the superset audit: predictive draws of the categorical fits.
    _inc("test_categorical_predictive.jl")
    # Decision 0021, item 2: Murray's (2021) log-linear multinomial BART.
    _inc("test_loglinear_multinomial.jl")
    # The exact GIG sampler on the log scale (src/gig.jl), shared by that
    # model and bcf's coding scale move.
    _inc("test_gig.jl")
    # Decision 0021: Murray's (2021) log-linear count regression BART.
    _inc("test_loglinear_count.jl")
    _inc("test_survival.jl")
    _inc("test_hotdeck.jl")
    # Backlog gap 6: the hot deck inside bart, once per chain.
    _inc("test_hotdeck_fit.jl")
    # Backlog gap 31: R BART's rs.pbart and stratrs (sharded probit BART) and
    # srstepwise (parametric survival regression and stepwise selection).
    _inc("test_sharded.jl")
    _inc("test_survreg.jl")
    # M9: categorical subset rules, network and nested priors, the missing
    # level and varying coefficients (src/flex/).
    _inc("test_flex.jl")
    # Backlog gap 5: flexBART's sparse prior, binary outcomes and variance
    # ensemble (uses the helpers of test_flex.jl).
    _inc("test_flex_models.jl")
    # M9 "Fixed-depth and GPU": the fixed-depth heap model (bartz port), and
    # its KernelAbstractions backends (Metal in test/gpu, Apple Silicon only).
    _inc("test_fixed_depth.jl")
    _inc("test_fixed_depth_kernels.jl")
    # Backlog gap 21: the fixed-depth sampler with its rows split across
    # several KernelAbstractions devices (bit for bit with one device).
    _inc("test_fixed_depth_sharded.jl")
    # M9 "Multivariate and mixed outcomes": vector leaves on the fixed-depth
    # model (bartz port), exact posteriors and Geweke tests.
    _inc("test_fixed_depth_mv.jl")
    _inc("test_fixed_depth_options.jl")
    # Decision 0021 item 5a: the multivariate model's error scales (bartz
    # fixtures, closed-form conditionals, exact posteriors, Geweke) and its
    # KernelAbstractions backends (Metal in test/gpu).
    _inc("test_fixed_depth_mv_scales.jl")
    _inc("test_fixed_depth_mv_kernels.jl")
    # M9: soft trees with learned bandwidths (SoftBart model).
    _inc("test_softbart.jl")
    # Backlog gap 8: SoftBart's addendum (weights, tempering, the tree-count move,
    # the varying-coefficient and partial-linear models, the embeddable forest).
    _inc("test_softbart_addendum.jl")
    # The bound on the soft-tree prior-redraw and tree-count-birth proposals
    # and fit format 13 (exhaustive checks on tree shapes, prior recovery and
    # the count pair with negative controls, bit-for-bit identity where the
    # bound does not act, the regression of the beta-near-0 hang, threads).
    _inc("test_softbart_cap.jl")
    # The soft-tree leaf factor dispatched by size (hand-written to 64 leaves,
    # LAPACK above): agreement, failures, bit identity of small-tree fits.
    _inc("test_softbart_factor.jl")
    # M9 "bartMachine features": the MIA model (exact posteriors with missing
    # values), permutation variable selection and interaction detection.
    _inc("test_mia.jl")
    _inc("test_mia_selection.jl")
    # Backlog gaps 13 and 14: bartMachine's interaction constraints (exact
    # enumeration and posteriors), its imputation options and its workflow
    # functions on refits of the MIA model.
    _inc("test_mia_constraints.jl")
    _inc("test_mia_imputation.jl")
    _inc("test_mia_workflow.jl")
    # Backlog gap 21: MIA prediction on a KernelAbstractions device.
    _inc("test_mia_device.jl")
    # M9 "BART-BMA" (approximate): the deterministic components.
    _inc("test_bartbma.jl")
    # M9: particle Gibbs with any likelihood, and inside a Turing model.
    _inc("test_pgbart.jl")
    # Backlog gap 10: PyMC-BART's particle-Gibbs extensions (several outputs,
    # adapted split proposal, burn-in batch, submodel importance).
    _inc("test_pgbart_extensions.jl")
    # Backlog gap 10, item 3: subset split rules in particle Gibbs.
    _inc("test_pgbart_subset.jl")
    # Backlog gap 10, item 4: linear leaves on a basis in particle Gibbs.
    _inc("test_pgbart_linear.jl")
    _inc("test_pgbart_turing.jl")
    # M11: several chains, observation weights, the draw-based verbs and
    # serialization made uniform across the fit types.
    _inc("test_m11_uniform.jl")
    # Backlog gaps 2 and 17: the summarising verbs for every fit type and
    # two-variable partial dependence.
    _inc("test_shared_verbs.jl")
    # The independent check of the M11 weights derivation: replication,
    # scale, Geweke joint-distribution tests (uses test_m11_uniform.jl's
    # helpers, so it runs after it).
    _inc("test_weights_verification.jl")
    # Backlog gap 1: a sampled leaf variance in bart, bart_basis and bcf
    # (closed-form conditional, exact posterior, Geweke tests).
    _inc("test_leaf_scale.jl")
    # Backlog gaps 1 and 3 for bcf: include_pi, x_moderate and the learned
    # half-Cauchy and half-normal scales (exact posterior, Geweke, no-data run).
    _inc("test_bcf_scales.jl")
    # Backlog gap 3, the rest of BCF (decision 0021): the treatment
    # intercept, probit, a treatment matrix, random effects and a variance
    # forest in bcf, and the potential outcomes under an assumed rho
    # (closed-form conditional, Geweke tests, joint law of the imputation).
    _inc("test_bcf_complete.jl")
    # The translation move of bcf's treatment intercept and fit format 12
    # (closed-form conditional, the kernel identity on every small structure
    # triple, Geweke tests with negative controls, pivots on real data).
    _inc("test_bcf_tau0_translation.jl")
    # The ridge translation of bcf with random slopes on the treatment and
    # fit format 14 (closed-form conditional, the kernel identity on every
    # small structure triple, Geweke tests with negative controls, the pivot
    # on the note's workload, detection, functionals, threads).
    _inc("test_bcf_rfx_translation.jl")
    # The level translation and the coding scale and shift moves of bcf, and
    # fit format 15 (closed forms per move and variant, iid prior checks
    # through the package's kernel, kernel identities on every small
    # structure, Geweke tests with negative controls, pivots, detection,
    # functionals, threads).
    _inc("test_bcf_level_scale_moves.jl")
    # Backlog gap 22 item 4 (decision 0021): the heteroskedastic XBCF, a
    # treated variance forest in bcf (closed-form conditionals, exact
    # posteriors over the trees, Geweke test, recovery; uses the helpers of
    # test_leaf_scale.jl).
    _inc("test_bcf_heteroskedastic.jl")
    # Backlog gap 22 item 5 (decision 0021 item 4): XBCF-GP's arm-count rule
    # in bcf, cate_gp and predict_gp's quantile hypercube (enumerated prior,
    # Geweke test, closed-form conditionals).
    _inc("test_xbcf_gp.jl")
    _inc("test_ecological_interfaces.jl")
    # The gaps of the feature-superset audit (design note plan/open-items,
    # "Feature-superset audit (2026-11-30)").
    _inc("test_inspection.jl")
    _inc("test_offset.jl")
    _inc("test_warmup.jl")
    # Gap 12: resuming the chains of a fit.
    _inc("test_resume.jl")
    # The features above with each other, the shared verbs and the sampled
    # leaf scale (merged together before release).
    _inc("test_feature_interactions.jl")
    # The four branches merged into fit format 5 (gaps 7, 10, 11, 12) with
    # each other.
    _inc("test_format5_interactions.jl")
    # Gap 30: reading a model saved by StochTree (stored fixtures, no engine).
    _inc("test_stochtree_import.jl")
    # Backlog gap 4: one model composing a mean forest, a basis, random
    # effects and a variance forest (bart_composite).
    _inc("test_composite.jl")
    # The level translation of bart_random_effects and bart_composite, the
    # detection of ridge directions by the column span (also in bcf) and fit
    # format 16 (exact detection, closed forms along the move, iid exact
    # posteriors, Geweke tests with data-coupled statistics and controls,
    # unchanged draws, threads; uses the helpers of test_leaf_scale.jl,
    # test_bcf_level_scale_moves.jl and test_composite.jl).
    _inc("test_rfx_level_translation.jl")
    # The ratio direction of bcf under adaptive coding, move B3, and its
    # values of coding_update in fit format 16 (closed forms at the move's
    # site, D unchanged by a step, iid exact posteriors at frozen states,
    # Geweke tests on 40 rows with residual pivots and controls, switches,
    # the loader, threads; uses the helpers of test_leaf_scale.jl,
    # test_bcf_level_scale_moves.jl and test_rfx_level_translation.jl).
    _inc("test_bcf_ratio_direction.jl")
    # The scale move of the random effects' working parameter in
    # bart_random_effects, bart_composite and bcf, and its record in fit
    # format 16 (closed forms along the orbits, iid prior invariance per
    # variant with controls, Geweke tests at working variance 0.3 with
    # data-coupled statistics and controls, pivots on the diagnostic's
    # generator with controls, the two-phase refusals, bit for bit against
    # main's block, the loader, threads; uses the helpers of
    # test_leaf_scale.jl, test_bcf_level_scale_moves.jl and
    # test_rfx_level_translation.jl).
    _inc("test_rfx_scale_move.jl")
    # The four branches merged into fit format 6 (gaps 4, 9, 21/30, 22) with
    # each other.
    _inc("test_format6_interactions.jl")
    # The six branches merged into fit format 9 (wave 4) with each other.
    _inc("test_format9_interactions.jl")

    for f in REFERENCE_FILES
        _inc(f)
    end

    @testset "Reference coverage" begin
        @test ReferenceMode.check_coverage(
            REFERENCE_MODE, REFERENCE_FILES, COMPLETED_REFERENCE
        ) isa Int
    end
end
