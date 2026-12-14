# Versioned on-disk format of a fit.
#
# Written for roadmap M5 (design note plan/architecture, "serialization.jl:
# versioned save and load"). A fit is first turned into a *document*: a tree
# of `Dict{String,Any}`, `Vector{Any}`, strings, integers, booleans, `nothing`
# and typed numeric vectors, which names every type it records. Two codecs
# write a document: a binary codec written here on the standard library alone
# (explicit little-endian, so the bytes do not depend on the platform), and a
# JSON text codec in the JSON package extension. Both round-trip every
# floating-point value bit for bit. Loading rebuilds every object through its
# validating constructor and then checks the recorded model and transition
# fingerprints and the cutpoint and feature digests, so a record that was
# damaged or edited is rejected rather than loaded.
#
# Layout of a document (format version 2):
#
#     {"format": "BayesianAdditiveRegressionTrees.jl fit",
#      "version": 2,
#      "package_version": "0.1.0-DEV",   (informational)
#      "fit": <node>}
#
# A node is a `Dict` with a tag `"t"`:
#
#     nothing                     {"t": "nothing"}
#     Bool, Int64, UInt64         {"t": "bool" | "int" | "uint64", "v": value}
#     other integers              {"t": "integer", "type": "Int32", "v": Int64 value}
#     Float64, Float32            {"t": "float", "type": "Float64", "v": value}
#     String, Symbol              {"t": "string" | "symbol", "v": string}
#     Tuple                       {"t": "tuple", "items": [nodes]}
#     NamedTuple                  {"t": "namedtuple", "names": [strings], "items": [nodes]}
#     UnitRange{Int}              {"t": "range", "first": int, "last": int}
#     numeric array               {"t": "array", "type": "Float64", "dims": [ints],
#                                  "data": typed vector, column-major}
#     other array                 {"t": "list", "dims": [ints], "items": [nodes]}
#     package struct              {"t": "struct", "type": "BARTFit",
#                                  "params": [type names], "fields": {name: node}}
#
# A struct is rebuilt from its fields by name, so a field added to a type in
# a later version is a format change: bump `_FIT_FORMAT_VERSION`, and keep a
# reader for the old version or reject it with a message.
#
# Version 2 (M10) adds the field `ngfr` (grow-from-root warm-start sweeps) to
# the transition configuration. A version 1 record is read as a run without
# them: the field is supplied as 0, which reproduces its recorded transition
# fingerprint (format 1 of the canonical string has no `ngfr` key).
#
# Version 3 (M11) lets the fit node hold any fit type of `_SavableFit`, not
# only a `BARTFit`; the layout of a `BARTFit` is that of version 2, so a
# version 2 record is read unchanged. Records of versions 1 and 2 must hold a
# `BARTFit`. A Cholesky factor (held by a `BMAFit`) is written as
# {"t": "cholesky", "factors": <array>, "uplo": "U" | "L", "info": int}, and
# a dictionary (held by a `SoftFit` and a `FlexFit`) as
# {"t": "dict", "keys": [nodes], "values": [nodes]} in sorted key order. A
# `Tree` is rebuilt from its fields and validated, and a `TreePrior` through
# its keyword constructor (its log-weights, the state of a Dirichlet split
# prior, restored afterwards).
#
# Version 4 (unreleased; the M11 shared verbs, the gaps of the
# feature-superset audit of 2026-11-30 and the sampled leaf scales of backlog
# gap 1, developed apart and merged into this one version) adds fields to some
# types; `_FIELDS_ADDED_V4` lists them with the value each takes in a fit made
# without the option it records: `nothing`, except the leaf-variance prior of a
# model configuration, `:fixed` (a fixed leaf variance), and a
# `FixedDepthFit`'s `move_counts`, `nothing` because its counts were not kept.
# A record of version 1 to 3 is read by inserting those values into every
# struct node of the listed types, so it keeps its fingerprints (the canonical
# string of a configuration without the options has none of the new keys) and
# loads as the same fit. Such a record that already holds one of the fields is
# damaged.
#
# Version 5 (unreleased; backlog gaps 7, 10, 11 and 12, developed apart from
# version 4 and merged into this one version) adds the fields of
# `_FIELDS_ADDED_V5` in the same way: a record of version 1 to 4 is read with
# each new field at the value of a fit made without the option it records.
# Gap 12 (`resume`): a `BARTFit`'s `final_state` and a transition's
# `parent_transition_sha256` and `initial_state_sha256`, all `nothing` (a run
# that was not resumed, whose final state was not kept; `resume` refuses it).
# Gap 11: grow-from-root sweeps in the models other than `bart` and the
# feature subsample, `ngfr = 0` and `nothing`. Gap 10: a particle-Gibbs fit
# with one output, shared trees, no tuning batch and no adapted split
# proposal. Gap 7: a fixed-depth or multivariate fit without split-prior
# draws, weights (`weight_convention = :none`) or sampled leaf variance. Its
# fingerprints are unchanged, and a record older than version 5 that already
# holds one of the fields is damaged.
#
# Version 6 (unreleased; one version for the four branches merged together,
# backlog gaps 4, 22 and 9) adds the fit type `CompositeFit` (`bart_composite`,
# gap 4) and the fields of `_FIELDS_ADDED_V6`. A reader of version 5 does not
# know `CompositeFit`, and a record of version 1 to 5 that holds one is
# damaged. A record of version 1 to 5 is read with each new field at the value
# of a fit made without the option it records: the no-split multiplier of the
# grow-from-root sweeps (1.0) of a transition and of a BCF fit, a BCF fit's
# adaptive treatment coding (`false`, no `b0`/`b1` draws) and its variances by
# arm (`false`, no `sigma1` draws) (gap 22), and a transition's `row_block`
# (`nothing`, a run without within-chain threading; gap 9). Every fingerprint
# of such a record is unchanged.
#
# Version 7 (unreleased; backlog gap 10, subset split rules in particle Gibbs)
# adds the fields of `_FIELDS_ADDED_V7`: a `ParticleGibbsFit`'s
# `subset_forests`, `nothing` in a record of version 1 to 6 (a fit with
# cutpoint rules). Its `ensemble` may now be a `_PGSubsetEnsemble`, which a
# reader of version 6 does not know; a record of version 1 to 6 that holds one
# is damaged. No fingerprint changes.
#
# Version 8 (unreleased; backlog gap 20, bartBMA's probit, post-hoc Gibbs
# sampler, treatment effects, spike-and-tree prior and the corrected
# calibration of lambda) adds the fields of `_FIELDS_ADDED_V8` to a `BMAFit`:
# `calibration`, `:central` in a record of version 1 to 7 (the calibration
# that every earlier `bart_bma` used, so the recorded `lambda` is described
# correctly), `outcome` `:gaussian`, `tree_prior` `:cgm`, `spike` and `ystar`
# `nothing` (such a fit cannot run the post-hoc Gibbs sampler, which says so).
# No fingerprint changes.
#
# Version 9 (unreleased; six branches of wave 4 merged into one version)
# adds the fields of `_FIELDS_ADDED_V9`, each filled in a record of version 1
# to 8 with the value of a fit made without the new option, and the fit
# types of `_TYPES_ADDED_V9`, which a record of version 1 to 8 cannot
# hold. No fingerprint changes.
#
# - bcf (backlog gaps 1 and 3): a `BCFFit`'s `propensity_in_tau` and
#   `separate_moderate` (`false`: the propensity was in the prognostic forest
#   only and one covariate matrix served both forests), `half_cauchy_update`
#   (`:none`, no half-Cauchy scale), `mu_multiplier` and `mu_precision`
#   (`nothing`) and `half_normal_tau` (`false`).
# - SoftBart's addendum (gap 8): a `SoftFit`'s draws of the learned
#   tree-prior parameters, bandwidth rate and number of trees (`nothing`,
#   since those fits learned none of them), the tree-count probability
#   (`nothing`), the temperature (1.0) and the observation weights
#   (`nothing`, convention `:none`); the fit types `SoftVaryingFit` and
#   `SoftPartialLinearFit`.
# - bartMachine (gaps 13 and 14): an `MIAFit`'s `interaction_constraints`
#   and its design's `means` (mean imputation) and `forest` (forest-imputed
#   copies, the new type `_MIAForestImputation`), all `nothing` (a fit
#   without these options); a record of version 1 to 8 that holds an
#   `_MIAForestImputation` is damaged.
# - The hot deck inside `bart` (gap 6): a `BARTFit`'s `imputation`, `nothing`
#   (a fit without missing predictors); no fingerprint of such a record
#   changes.
# - flexBART (gap 5): a `FlexFit`'s `outcome` (`:gaussian`),
#   `variance_ensemble` (empty: homoskedastic), `sparse` (`false`),
#   `sparse_a` and `sparse_b` (0.5 and 1, the defaults, unused without the
#   sparse prior), and the empty arrays `split_probabilities`,
#   `concentration`, `sigma_fitted_mean` and `probe_sigma`.
# - Sharded probit BART (gap 31): the fit type `ShardedFit`; no fields.
#
# Version 10 (unreleased; backlog gap 24, DART's `augment`) adds the fields
# of `_FIELDS_ADDED_V10`: a `DirichletSplitPrior`'s `augment` and a
# `TransitionConfig`'s `sparse_augment`, both `false` in a record of version
# 1 to 9 (a run that updated the split probabilities by the
# Metropolis-Hastings step, the only update those versions had). No
# fingerprint changes: neither key enters a canonical string when false.
#
# Version 11 (unreleased; decision 0021) adds the fields of
# `_FIELDS_ADDED_V11` and the types of `_TYPES_ADDED_V11`. No fingerprint
# changes.
#
# - The rest of BCF (backlog gap 3): a `BCFFit`'s `outcome` (`:gaussian`),
#   `latent_offset` (0.0), `treatment_columns` (0, one treatment vector) and
#   `tau0`, `tau0_prior_variance`, the random effects (`rfx_*`) and the
#   variance forest (`variance_trees`, `variance_prior`), all `nothing` (a fit
#   without them). A `BCFFit` has no fingerprint.
# - The heteroskedastic XBCF (backlog gap 22 item 4): a `BCFFit`'s treated
#   variance forest (`variance_tau_trees`, `variance_tau_prior`), `nothing`
#   (a fit without it), and the no-split multipliers of the grow-from-root
#   sweeps of both variance forests (`variance_nosplit_penalty`,
#   `variance_nosplit_penalty_tau`), 1.0 (the unmodified weight).
# - Linear leaves in particle Gibbs (backlog gap 10): a `ParticleGibbsFit`'s
#   `leaf_coefficients`, `nothing` in a record of version 1 to 10 (a fit with
#   constant leaves), and the type `_PGLinearEnsemble` (the ensemble of a fit
#   with linear leaves), which a record of version 1 to 10 cannot hold.
# - XBART's no-split multiplier of the grow-from-root sweeps (item 5b,
#   backlog gap 22 item 1) in `bart_basis`, `bart_random_effects`,
#   `bart_cloglog` (`nosplit_penalty`) and `bart_heteroskedastic`
#   (`nosplit_penalty`, `variance_nosplit_penalty`), each 1.0 in a record of
#   version 1 to 10 (the unmodified weight, the only one those versions had).
#   These fits have no transition configuration.
# - Murray's log-linear multinomial model (item 2): the fit type
#   `LogLinearMultinomialFit`, which a record of version 1 to 10 cannot hold.
# - The multivariate model's error scales and device kernels (item 5a): a
#   `MultivariateFit`'s `device`, `"host"` in a record of version 1 to 10
#   (the only engine those versions had). Its `weights` may now be an
#   `n x K` matrix (one weight per entry), which a reader of version 10
#   cannot hold.
# - Murray's count models (decision 0021, added 2026-12-02): the fit type
#   `LogLinearCountFit`, which a record of version 1 to 10 cannot hold.
# - XBCF-GP (decision 0021 item 4, backlog gap 22 item 5): a `BCFFit`'s
#   `min_arm_n`, the arm-count rule of its treatment trees, 0 (no rule) in a
#   record of version 1 to 10. A `TreePrior`'s arm-count rule is never
#   written (`_serialized_fieldnames`); a fit's tree prior has none.
#
# Version 12 (unreleased; the translation move of `bcf`'s treatment
# intercept, design note specs/bcf-tau0-joint-update) adds the field of
# `_FIELDS_ADDED_V12`: a `BCFFit`'s `tau0_update`, the update that drew its
# intercept. Its value in an older record depends on the record:
# `:conditional` (the intercept's conditional alone, the only update those
# versions had) when the record holds an intercept, `:none` when its `tau0`
# is `nothing`; the default functions of `_FIELDS_ADDED` may therefore take
# the struct's node. A loaded `BCFFit` must have `tau0 === nothing` exactly
# when `tau0_update === :none`. No fingerprint changes: a `BCFFit` has none.
#
# Version 13 (unreleased; the bound on the soft-tree prior-redraw and
# tree-count-birth proposals, design note specs/soft-bounded-redraw) adds the
# fields of `_FIELDS_ADDED_V13`: the bound `proposal_max_leaves` of a
# `SoftFit`, `SoftVaryingFit` and `SoftPartialLinearFit`, `nothing` in an
# older record (those fits ran without a bound), and the per-chain counts of
# its events, `proposal_cap_events`, of a `SoftFit` and of each
# `_SoftEnsembleDraws`, zero in an older record. The zero counts have one
# entry per chain, which depends on the record: a `SoftFit`'s `nchains`, and
# for a `_SoftEnsembleDraws` (which has no `nchains`) the second dimension
# of its `sigma_mu`. No fingerprint changes: a soft fit has none.
#
# Version 14 (unreleased; the ridge translation of `bcf` with random slopes
# on the treatment, design note specs/bcf-rfx-slope-translation) adds the
# field of `_FIELDS_ADDED_V14`: a `BCFFit`'s `rfx_translation`, `:none` in an
# older record (those fits never ran the move). A loaded `BCFFit` with
# `:translation` must have random effects whose stored basis, treatment and
# coding flag give a direction when the detection is rerun. No fingerprint
# changes: a `BCFFit` has none.
#
# Version 15 (unreleased; the level translation and the coding scale and
# shift moves of `bcf`, design note specs/bcf-level-and-scale-moves) adds the
# fields of `_FIELDS_ADDED_V15`: a `BCFFit`'s `level_translation`, `:none`
# in an older record (those fits never ran the move), and `coding_update`,
# whose value in an older record depends on the record: `:conditional` (the
# coding's conditional draw alone, the only update those versions had) when
# its `adaptive_coding` is true, `:none` otherwise. A loaded `BCFFit` with
# `level_translation === :translation` must have random effects whose stored
# basis has an all-ones column when the detection is rerun, and its
# `coding_update` must be `:none` exactly without adaptive coding. A record
# with `:conditional` under adaptive coding, or `:none` next to an all-ones
# column, comes only from the internal switches of the tests and is
# accepted. Amendment 1 of that note (before any release; the format stays
# 15) adds the value `:scale_shift_composed` (V-S1, V-S2, then B2, the
# default with a sampled treatment leaf scale), valid only with adaptive
# coding and a sampled, not half-normal, treatment leaf scale; a record with
# `:scale_shift` and a sampled scale (made at 5fb1954, or with the explicit
# switch) stays valid. No fingerprint changes: a `BCFFit` has none.
#
# Version 16 (unreleased; the level translation of `bart_random_effects` and
# `bart_composite`, and the detection of ridge directions by the column
# span, design note specs/rfx-level-ridge-and-detection) adds the fields of
# `_FIELDS_ADDED_V16`: a `RandomEffectsFit`'s `level_translation` and a
# `CompositeFit`'s `rfx_translation`, `:none` in an older record (those fits
# never ran the move), and the value `:span` of a `BCFFit`'s
# `level_translation` and `rfx_translation` (a new value, not a wider
# meaning; a reader of version 15 refuses the record). Each value is a
# function of the detection rerun on the stored bases: `:translation` needs
# a direction of the exact-column rules, `:span` a direction of the column
# span that those rules do not give (`_check_loaded`). `:translation` where
# the span would add directions, and `:none` next to a direction, come only
# from the internal switches of the tests and are accepted. Before any
# release (the format stays 16) the ratio direction of `bcf` (design note
# specs/bcf-ratio-direction, move B3) adds the values `:scale_subspace`
# (B1, then B3; valid with adaptive coding) and `:scale_subspace_composed`
# (V-S1, V-S2, then B3; valid only with adaptive coding and a sampled, not
# half-normal, treatment leaf scale) of a `BCFFit`'s `coding_update`; each
# names the whole construction of B3's directions. The older values keep
# their meaning. Also before any release (the format stays 16), the scale
# move of the random effects' working parameter (design note
# specs/rfx-scale-move) adds the field `rfx_scale_move` of a
# `RandomEffectsFit`, a `CompositeFit` and a `BCFFit` to
# `_FIELDS_ADDED_V16`, `:none` in an older record (those fits never ran the
# move). A fit without random effects must record `:none`; one with them may
# record any of `:composed` (the default), `:held`, `:with_variance` and
# `:none` (the last three only from the internal switch of the tests). A
# format-16 record saved before this field joined the format lacks it and
# must be saved again. No fingerprint changes: none of these fits has one.

const _FIT_FORMAT = "BayesianAdditiveRegressionTrees.jl fit"
const _FIT_FORMAT_VERSION = 16
const _FIT_FORMAT_VERSIONS_READ = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16)

# Type name => the fields added in version 4, each with a function giving the
# node of its value in a record of version 1 to 3.
const _FIELDS_ADDED_V4 = let none = () -> _node("nothing"),
        fixed = () -> _node("symbol", "v" => "fixed"),
        # A sampled leaf variance (backlog gap 1); `:fixed` without one.
        leaf = (
        "leaf_variance_prior" => fixed, "leaf_variance_shape" => none,
        "leaf_variance_scale" => none,
    )
    Dict{String, Vector{Pair{String, Function}}}(
        # A supplied starting ensemble (gap 15).
        "TransitionConfig" => ["initial_trees_sha256" => none],
        # Per-row offsets of `bart(...; offset)` (gap 18) and the leaf-variance
        # prior.
        "GaussianModelConfig" => ["offset_sha256" => none, leaf...],
        "ProbitModelConfig" => [leaf...],
        "LogitModelConfig" => [leaf...],
        # Offsets, the kept grow-from-root and burn-in draws (gap 28) and the
        # leaf-variance draws.
        "BARTFit" => ["offset" => none, "warmup" => none, "leaf_variance" => none],
        "BasisFit" => ["leaf_variance" => none],
        "BCFFit" => [
            "mu_leaf_prior" => none, "tau_leaf_prior" => none,
            "mu_leaf_variance" => none, "tau_leaf_variance" => none,
        ],
        # Masked response entries of the multivariate model (gap 25).
        "MultivariateFit" => ["missing" => none],
        # Grow and prune counts per chain, read by `acceptance_rates` (M11).
        "FixedDepthFit" => ["move_counts" => none],
    )
end

# Type name => the fields added in version 5, each with a function giving the
# node of its value in a record of version 1 to 4.
const _FIELDS_ADDED_V5 = let none = () -> _node("nothing"),
        zero = () -> _node("int", "v" => Int64(0)),
        one = () -> _node("int", "v" => Int64(1)),
        no = () -> _node("bool", "v" => false),
        no_weights = () -> _node("symbol", "v" => "none"),
        # Grow-from-root warm-start sweeps and their feature subsample (gap 11).
        gfr = ("ngfr" => zero, "num_features_subsample" => none)
    Dict{String, Vector{Pair{String, Function}}}(
        # A run resumed from a fit (gap 12) and the feature subsample of the
        # grow-from-root sweeps (gap 11).
        "TransitionConfig" => [
            "parent_transition_sha256" => none,
            "initial_state_sha256" => none, "num_features_subsample" => none,
        ],
        # The final state of each chain, read by `resume` (gap 12).
        "BARTFit" => ["final_state" => none],
        # Grow-from-root warm starts in the M7 models (gap 11).
        "BasisFit" => [gfr...],
        "RandomEffectsFit" => [gfr...],
        "CloglogFit" => [gfr...],
        "HeteroskedasticFit" => [gfr..., "variance_num_features_subsample" => none],
        "BCFFit" => [
            "ngfr" => zero, "num_features_subsample_mu" => none,
            "num_features_subsample_tau" => none,
        ],
        # Several outputs with shared or separate trees, a burn-in batch and
        # an adapted split-variable proposal (gap 10).
        "ParticleGibbsFit" => [
            "noutputs" => one, "separate_trees" => no,
            "tuning_batch" => none, "split_proposal" => none,
        ],
        # The split-variable prior's draws, observation weights and a sampled
        # leaf variance of the fixed-depth model, and observation weights of
        # the multivariate model (gap 7).
        "FixedDepthFit" => [
            "split_probabilities" => none, "concentration" => none,
            "weights" => none, "weight_convention" => no_weights, "leaf_variance" => none,
        ],
        "MultivariateFit" => ["weights" => none, "weight_convention" => no_weights],
    )
end

# Type name => the fields added in version 6, each with a function giving the
# node of its value in a record of version 1 to 5.
const _FIELDS_ADDED_V6 = let none = () -> _node("nothing"),
        unit = () -> _node("float", "type" => "Float64", "v" => 1.0),
        no = () -> _node("bool", "v" => false)
    Dict{String, Vector{Pair{String, Function}}}(
        # XBART's no-split multiplier of the grow-from-root sweeps (gap 22)
        # and the row block of within-chain threading (gap 9).
        "TransitionConfig" => ["nosplit_penalty" => unit, "row_block" => none],
        # The same multiplier for the two forests of a BCF fit, the treatment
        # coding with the draws of b0 and b1, and the variances by arm with
        # the treated arm's noise scale (gap 22).
        "BCFFit" => [
            "nosplit_penalty_mu" => unit, "nosplit_penalty_tau" => unit,
            "adaptive_coding" => no, "b0" => none, "b1" => none,
            "arm_variances" => no, "sigma1" => none,
        ],
    )
end

# Type name => the fields added in version 7, each with a function giving the
# node of its value in a record of version 1 to 6.
const _FIELDS_ADDED_V7 = let none = () -> _node("nothing")
    Dict{String, Vector{Pair{String, Function}}}(
        # The saved trees of a particle-Gibbs fit with subset split rules
        # (gap 10); `nothing` for cutpoint rules.
        "ParticleGibbsFit" => ["subset_forests" => none],
    )
end

# Type name => the fields added in version 8, each with a function giving the
# node of its value in a record of version 1 to 7.
const _FIELDS_ADDED_V8 = let none = () -> _node("nothing"),
        symbol(v) = () -> _node("symbol", "v" => v)
    Dict{String, Vector{Pair{String, Function}}}(
        # bartBMA's calibration of lambda, probit, spike-and-tree prior and the
        # transformed response for the post-hoc Gibbs sampler (gap 20).
        "BMAFit" => [
            "calibration" => symbol("central"), "outcome" => symbol("gaussian"),
            "tree_prior" => symbol("cgm"), "spike" => none, "ystar" => none,
        ],
    )
end

# Type name => the fields added in version 9, each with a function giving the
# node of its value in a record of version 1 to 8.
const _FIELDS_ADDED_V9 = let none = () -> _node("nothing"),
        no = () -> _node("bool", "v" => false),
        symbol(v) = () -> _node("symbol", "v" => v),
        float(v) = () -> _node("float", "type" => "Float64", "v" => v),
        empty(dims...) = () -> _node(
        "array", "type" => "Float64", "dims" => Any[dims...],
        "data" => Float64[]
    ),
        no_names = () -> _node("list", "dims" => Any[Int64(0)], "items" => Any[])
    Dict{String, Vector{Pair{String, Function}}}(
        # bcf's include_pi and x_moderate (gap 3) and its half-Cauchy and
        # half-normal scales with the draws of the parameter expansion (gap 1).
        "BCFFit" => [
            "propensity_in_tau" => no, "separate_moderate" => no,
            "half_cauchy_update" => symbol("none"), "mu_multiplier" => none,
            "mu_precision" => none, "half_normal_tau" => no,
        ],
        # SoftBart's addendum (gap 8): learned tree-prior parameters, bandwidth
        # rate and tree count, tempering and observation weights.
        "SoftFit" => [
            "tree_alpha" => none, "tree_beta" => none, "bandwidth_rate" => none,
            "ntrees" => none, "ntrees_probability" => none, "temperature" => float(1.0),
            "weights" => none, "weight_convention" => symbol("none"),
        ],
        # bartMachine's interaction constraints (gap 13).
        "MIAFit" => ["interaction_constraints" => none],
        # Mean imputation and forest-imputed copies of the MIA design (gap 14).
        "_MIADesign" => ["means" => none, "forest" => none],
        # The hot-deck imputation of each chain of `bart` (gap 6).
        "BARTFit" => ["imputation" => none],
        # flexBART's binary outcomes, variance ensemble and sparse prior (gap 5).
        "FlexFit" => [
            "outcome" => symbol("gaussian"), "variance_ensemble" => no_names,
            "sparse" => no, "sparse_a" => float(0.5), "sparse_b" => float(1.0),
            "split_probabilities" => empty(0, 0, 0, 0), "concentration" => empty(0, 0, 0),
            "sigma_fitted_mean" => empty(0), "probe_sigma" => empty(0, 0, 0),
        ],
    )
end

# Type name => the fields added in version 10, each with a function giving the
# node of its value in a record of version 1 to 9.
const _FIELDS_ADDED_V10 = let no = () -> _node("bool", "v" => false)
    Dict{String, Vector{Pair{String, Function}}}(
        # DART's data augmentation of the split probabilities (gap 24).
        "DirichletSplitPrior" => ["augment" => no],
        "TransitionConfig" => ["sparse_augment" => no],
    )
end

# Type name => the fields added in version 11, each with a function giving the
# node of its value in a record of version 1 to 10.
const _FIELDS_ADDED_V11 = let none = () -> _node("nothing"),
        symbol(v) = () -> _node("symbol", "v" => v),
        float(v) = () -> _node("float", "type" => "Float64", "v" => v),
        int(v) = () -> _node("int", "v" => Int64(v)),
        unit = float(1.0),
        host = () -> _node("string", "v" => "host")
    Dict{String, Vector{Pair{String, Function}}}(
        # The rest of BCF (gap 3, decision 0021): probit outcome, several
        # treatment columns, treatment intercept, random effects and variance
        # forest.
        "BCFFit" => [
            "outcome" => symbol("gaussian"), "latent_offset" => float(0.0),
            "treatment_columns" => int(0), "tau0" => none, "tau0_prior_variance" => none,
            "rfx_effects" => none, "rfx_group_variance" => none, "rfx_labels" => none,
            "rfx_groups" => none, "rfx_basis" => none, "variance_trees" => none,
            "variance_prior" => none,
            # The treated variance forest of the heteroskedastic XBCF (gap 22
            # item 4) and the no-split multipliers of both variance forests.
            "variance_tau_trees" => none, "variance_tau_prior" => none,
            "variance_nosplit_penalty" => unit, "variance_nosplit_penalty_tau" => unit,
            # XBCF-GP's arm-count rule of the treatment trees (gap 22 item 5,
            # decision 0021 item 4); 0, no rule.
            "min_arm_n" => int(0),
        ],
        # The leaf coefficients of a particle-Gibbs fit with linear leaves
        # (gap 10); `nothing` for constant leaves.
        "ParticleGibbsFit" => ["leaf_coefficients" => none],
        # XBART's no-split multiplier of the grow-from-root sweeps in the
        # models of gap 11 (gap 22 item 1, decision 0021 item 5b).
        "BasisFit" => ["nosplit_penalty" => unit],
        "RandomEffectsFit" => ["nosplit_penalty" => unit],
        "CloglogFit" => ["nosplit_penalty" => unit],
        "HeteroskedasticFit" => ["nosplit_penalty" => unit, "variance_nosplit_penalty" => unit],
        # The engine of the multivariate model's row loops (decision 0021
        # item 5a).
        "MultivariateFit" => ["device" => host],
    )
end

# Type name => the fields added in version 12, each with a function of the
# struct's node giving the node of its value in a record of version 1 to 11.
# The intercept update of a `BCFFit`: `:conditional` when the record holds an
# intercept (its `tau0`, filled by version 11's default if older, is not
# `nothing`), `:none` otherwise.
const _FIELDS_ADDED_V12 = let
    function tau0_update(node)
        tau0 = get(node["fields"], "tau0", nothing)
        tau0 isa AbstractDict || _throw_corrupt("a BCFFit record has no entry \"tau0\"")
        rule = get(tau0, "t", nothing) == "nothing" ? "none" : "conditional"
        return _node("symbol", "v" => rule)
    end
    Dict{String, Vector{Pair{String, Function}}}("BCFFit" => ["tau0_update" => tau0_update])
end

# Type name => the fields added in version 13, each with a function giving
# the node of its value in a record of version 1 to 12 (of the struct's node
# where the value depends on the record). Those fits ran without a bound on
# the soft-tree proposals, so it is `nothing` and every event count zero,
# one per chain.
const _FIELDS_ADDED_V13 = let none = () -> _node("nothing")
    zero_events(nchains) = _encode_node(_soft_zero_cap_events(nchains))
    function fit_events(node)
        n = get(node["fields"], "nchains", nothing)
        (n isa AbstractDict && get(n, "t", nothing) == "int") ||
            _throw_corrupt("a SoftFit record has no integer entry \"nchains\"")
        return zero_events(_int_value(Int, _field(n, "v")))
    end
    function ensemble_events(node)
        smu = get(node["fields"], "sigma_mu", nothing)
        dims = smu isa AbstractDict ? get(smu, "dims", nothing) : nothing
        (dims isa AbstractVector && length(dims) == 2) || _throw_corrupt(
            "a _SoftEnsembleDraws record has no matrix entry \"sigma_mu\""
        )
        return zero_events(_int_value(Int, dims[2]))
    end
    Dict{String, Vector{Pair{String, Function}}}(
        "SoftFit" => ["proposal_max_leaves" => none, "proposal_cap_events" => fit_events],
        "SoftVaryingFit" => ["proposal_max_leaves" => none],
        "SoftPartialLinearFit" => ["proposal_max_leaves" => none],
        "_SoftEnsembleDraws" => ["proposal_cap_events" => ensemble_events],
    )
end

# Type name => the fields added in version 14, each with a function giving
# the node of its value in a record of version 1 to 13. Those fits never ran
# the ridge translation with random slopes on the treatment: `:none`.
const _FIELDS_ADDED_V14 = Dict{String, Vector{Pair{String, Function}}}(
    "BCFFit" => ["rfx_translation" => () -> _node("symbol", "v" => "none")]
)

# Type name => the fields added in version 15, each with a function giving
# the node of its value in a record of version 1 to 14 (of the struct's node
# where the value depends on the record). Those fits never ran the level
# translation (`:none`) and drew the coding by its conditional alone
# (`:conditional` with adaptive coding, `:none` without).
const _FIELDS_ADDED_V15 = let
    function coding_update(node)
        flag = get(node["fields"], "adaptive_coding", nothing)
        (flag isa AbstractDict && get(flag, "t", nothing) == "bool") ||
            _throw_corrupt("a BCFFit record has no Boolean entry \"adaptive_coding\"")
        return _node("symbol", "v" => _field(flag, "v")::Bool ? "conditional" : "none")
    end
    Dict{String, Vector{Pair{String, Function}}}(
        "BCFFit" => [
            "level_translation" => () -> _node("symbol", "v" => "none"),
            "coding_update" => coding_update,
        ]
    )
end

# Type name => the fields added in version 16, each with a function giving
# the node of its value in a record of version 1 to 15. Those fits never ran
# the level translation of the random effects nor the scale move of their
# working parameter: `:none`.
const _FIELDS_ADDED_V16 = Dict{String, Vector{Pair{String, Function}}}(
    "RandomEffectsFit" => [
        "level_translation" => () -> _node("symbol", "v" => "none"),
        "rfx_scale_move" => () -> _node("symbol", "v" => "none"),
    ],
    "CompositeFit" => [
        "rfx_translation" => () -> _node("symbol", "v" => "none"),
        "rfx_scale_move" => () -> _node("symbol", "v" => "none"),
    ],
    "BCFFit" => ["rfx_scale_move" => () -> _node("symbol", "v" => "none")]
)

# The version that added each list of fields, oldest first.
const _FIELDS_ADDED = (
    4 => _FIELDS_ADDED_V4, 5 => _FIELDS_ADDED_V5, 6 => _FIELDS_ADDED_V6,
    7 => _FIELDS_ADDED_V7, 8 => _FIELDS_ADDED_V8, 9 => _FIELDS_ADDED_V9,
    10 => _FIELDS_ADDED_V10, 11 => _FIELDS_ADDED_V11, 12 => _FIELDS_ADDED_V12,
    13 => _FIELDS_ADDED_V13, 14 => _FIELDS_ADDED_V14, 15 => _FIELDS_ADDED_V15,
    16 => _FIELDS_ADDED_V16,
)

const _BINARY_MAGIC = UInt8['B', 'A', 'R', 'T', 'F', 'I', 'T', 0x00]

const _ARRAY_ELTYPES = Dict{String, DataType}(
    "Float64" => Float64, "Float32" => Float32, "Int64" => Int64, "Int32" => Int32,
    "UInt8" => UInt8, "UInt16" => UInt16, "UInt32" => UInt32, "UInt64" => UInt64,
    "Bool" => Bool
)

# ─── Fit to document ────────────────────────────────────────────────────────

_node(tag::String, pairs::Pair{String}...) = Dict{String, Any}("t" => tag, pairs...)

_encode_node(::Nothing) = _node("nothing")
_encode_node(x::Bool) = _node("bool", "v" => x)
_encode_node(x::Int64) = _node("int", "v" => x)
_encode_node(x::UInt64) = _node("uint64", "v" => x)
_encode_node(x::Union{Int32, Int16, Int8, UInt8, UInt16, UInt32}) =
    _node("integer", "type" => string(typeof(x)), "v" => Int64(x))
_encode_node(x::Union{Float64, Float32}) = _node("float", "type" => string(typeof(x)), "v" => x)
_encode_node(x::String) = _node("string", "v" => x)
_encode_node(x::Symbol) = _node("symbol", "v" => String(x))
_encode_node(x::Tuple) = _node("tuple", "items" => Any[_encode_node(item) for item in x])
_encode_node(x::NamedTuple) = _node(
    "namedtuple",
    "names" => Any[String(name) for name in keys(x)],
    "items" => Any[_encode_node(item) for item in values(x)]
)
_encode_node(x::UnitRange{Int}) = _node("range", "first" => first(x), "last" => last(x))
function _encode_node(x::Dict)
    ks = sort!(collect(keys(x)))
    return _node(
        "dict", "keys" => Any[_encode_node(k) for k in ks],
        "values" => Any[_encode_node(x[k]) for k in ks]
    )
end
_encode_node(x::Cholesky{Float64, Matrix{Float64}}) = _node(
    "cholesky",
    "factors" => _encode_node(x.factors), "uplo" => String([x.uplo]), "info" => Int64(x.info)
)

function _encode_node(x::AbstractArray)
    dims = Any[Int64(d) for d in size(x)]
    E = eltype(x)
    if E in values(_ARRAY_ELTYPES)
        return _node("array", "type" => string(E), "dims" => dims, "data" => collect(E, vec(x)))
    end
    return _node("list", "dims" => dims, "items" => Any[_encode_node(item) for item in vec(x)])
end

# The fields a record holds: every field, except the arm-count rule of a
# `TreePrior` (always `nothing` in a fit; `bcf` keeps its rule in the
# `BCFFit`), so that the records of the fits that hold a tree prior are
# unchanged.
_serialized_fieldnames(T) = fieldnames(T)
_serialized_fieldnames(::Type{TreePrior}) = filter(!=(:arm_rule), fieldnames(TreePrior))

# Every struct of the package that a fit contains is written field by field.
function _encode_node(x)
    T = typeof(x)
    (isstructtype(T) && parentmodule(T) === (@__MODULE__)) || throw(
        ArgumentError(
            "cannot serialize a value of type $T; the fit format knows the package's own types, " *
                "numbers, strings, symbols, tuples and arrays"
        )
    )
    fields = Dict{String, Any}()
    x isa TreePrior && x.arm_rule !== nothing && throw(
        ArgumentError(
            "cannot serialize a tree prior with an arm-count rule (the treatment forest of " *
                "bcf(...; min_arm_n) records the rule in the BCFFit, not in a tree prior)"
        )
    )
    for name in _serialized_fieldnames(T)
        fields[String(name)] = _encode_node(getfield(x, name))
    end
    return _node(
        "struct", "type" => String(nameof(T)),
        "params" => Any[_type_name(P) for P in T.parameters], "fields" => fields
    )
end

function _type_name(P)
    P isa Type || throw(ArgumentError("cannot serialize the type parameter $(repr(P))"))
    (P in values(_ARRAY_ELTYPES) || parentmodule(P) === (@__MODULE__)) || throw(
        ArgumentError(
            "cannot serialize the type parameter $P"
        )
    )
    return String(nameof(P))
end

# The fit types `save_fit` writes (versions 3 and 4). A `ParticleGibbsFit` holds no
# likelihood (the caller's function is not part of the fit) and is included.
const _SavableFit = Union{
    BARTFit, BasisFit, RandomEffectsFit, HeteroskedasticFit, CompositeFit,
    BCFFit, CloglogFit, MultinomialFit, SurvivalFit, CompetingRisksFit, RecurrentFit, AFTFit,
    FixedDepthFit, MultivariateFit, SoftFit, SoftVaryingFit, SoftPartialLinearFit, FlexFit, MIAFit,
    BMAFit, ParticleGibbsFit, ShardedFit, LogLinearMultinomialFit, LogLinearCountFit,
}

# The types added in version 9, by the name a record gives them. A record of
# version 1 to 8 that holds a struct of one of them, at any depth, is damaged:
# SoftBart's two models (gap 8), the forest-imputed copies of an MIA design
# (gap 14), the hot-deck record of a `BARTFit` (gap 6) and the sharded probit
# fit (gap 31).
const _TYPES_ADDED_V9 = (
    "SoftVaryingFit", "SoftPartialLinearFit", "_MIAForestImputation",
    "_HotDeckRecord", "ShardedFit",
)

# The types added in version 11, which a record of version 1 to 10 cannot
# hold (a record that holds one is damaged): the ensemble of a particle-Gibbs
# fit with linear leaves (gap 10) and Murray's log-linear multinomial and
# count models (decision 0021, item 2 and its 2026-12-02 addition).
const _TYPES_ADDED_V11 = ("_PGLinearEnsemble", "LogLinearMultinomialFit", "LogLinearCountFit")

# The first struct node of `node` whose type is in `names`, or `nothing`.
function _find_struct_type(node, names)
    if node isa AbstractVector
        for item in node
            found = _find_struct_type(item, names)
            found === nothing || return found
        end
    elseif node isa AbstractDict
        type = get(node, "type", nothing)
        get(node, "t", nothing) == "struct" && type in names && return type
        for item in values(node)
            found = _find_struct_type(item, names)
            found === nothing || return found
        end
    end
    return nothing
end

function _fit_document(fit::_SavableFit)
    return Dict{String, Any}(
        "format" => _FIT_FORMAT, "version" => _FIT_FORMAT_VERSION,
        "package_version" => string(pkgversion(@__MODULE__)), "fit" => _encode_node(fit)
    )
end

# ─── Document to fit ────────────────────────────────────────────────────────

@noinline _throw_corrupt(what) = throw(ArgumentError("corrupt fit record: $what"))

_field(node, key) = haskey(node, key) ? node[key] : _throw_corrupt("missing entry $(repr(key))")

function _lookup_type(name)
    name isa AbstractString || _throw_corrupt("a type name is not a string")
    haskey(_ARRAY_ELTYPES, name) && return _ARRAY_ELTYPES[name]
    symbol = Symbol(name)
    if isdefined(@__MODULE__, symbol)
        T = getfield(@__MODULE__, symbol)
        T isa Type && parentmodule(T) === (@__MODULE__) && return T
    end
    _throw_corrupt("unknown type $(repr(name))")
end

# A float stored as a number (binary codec) or as a string (JSON codec).
_float_value(::Type{F}, v::AbstractFloat) where {F} = F(v)
_float_value(::Type{F}, v::AbstractString) where {F} = _parse_float(F, v)
_float_value(::Type{F}, v) where {F} = _throw_corrupt("a float is $(repr(v))")

function _parse_float(::Type{F}, s::AbstractString) where {F}
    if startswith(s, "bits:")
        U = F === Float64 ? UInt64 : UInt32
        return reinterpret(F, parse(U, s[6:end]; base = 16))
    end
    value = tryparse(F, s)
    value === nothing && _throw_corrupt("$(repr(s)) is not a $F")
    return value
end

_int_value(::Type{I}, v::Integer) where {I} = I(v)
_int_value(::Type{I}, v::AbstractString) where {I} = parse(I, v)
_int_value(::Type{I}, v) where {I} = _throw_corrupt("an integer is $(repr(v))")

function _array_data(E::DataType, data, count::Int)
    data isa AbstractVector || _throw_corrupt("array data is not a vector")
    length(data) == count || _throw_corrupt("array data has the wrong length")
    E === Bool && return Bool[x for x in data]
    E <: AbstractFloat && return E[_float_value(E, x) for x in data]
    return E[_int_value(E, x) for x in data]
end

function _decode_node(node)
    node isa AbstractDict || _throw_corrupt("a node is not a dictionary")
    tag = _field(node, "t")
    tag == "nothing" && return nothing
    tag == "bool" && return _field(node, "v")::Bool
    tag == "int" && return _int_value(Int64, _field(node, "v"))
    tag == "uint64" && return _int_value(UInt64, _field(node, "v"))
    tag == "integer" && return _int_value(_lookup_type(_field(node, "type")), _field(node, "v"))
    tag == "float" && return _float_value(_lookup_type(_field(node, "type")), _field(node, "v"))
    tag == "string" && return String(_field(node, "v"))
    tag == "symbol" && return Symbol(_field(node, "v"))
    tag == "tuple" && return Tuple(_decode_node(item) for item in _field(node, "items"))
    if tag == "namedtuple"
        names = Tuple(Symbol(name) for name in _field(node, "names"))
        return NamedTuple{names}(Tuple(_decode_node(item) for item in _field(node, "items")))
    end
    tag == "range" && return _int_value(Int, _field(node, "first")):_int_value(
        Int,
        _field(node, "last")
    )
    if tag == "array" || tag == "list"
        dims = Tuple(_int_value(Int, d) for d in _field(node, "dims"))
        count = prod(dims; init = 1)
        flat = if tag == "array"
            _array_data(_lookup_type(_field(node, "type")), _field(node, "data"), count)
        else
            items = _field(node, "items")
            length(items) == count || _throw_corrupt("list has the wrong length")
            Any[_decode_node(item) for item in items]
        end
        return length(dims) == 1 ? flat : reshape(flat, dims)
    end
    tag == "struct" && return _decode_struct(node)
    if tag == "dict"
        ks = _field(node, "keys")
        vs = _field(node, "values")
        (ks isa AbstractVector && vs isa AbstractVector && length(ks) == length(vs)) ||
            _throw_corrupt("a dictionary's keys and values do not match")
        return Dict{Any, Any}(_decode_node(k) => _decode_node(v) for (k, v) in zip(ks, vs))
    end
    if tag == "cholesky"
        factors = _decode_node(_field(node, "factors"))
        (factors isa Matrix{Float64} && size(factors, 1) == size(factors, 2)) ||
            _throw_corrupt("a Cholesky factor is not a square Float64 matrix")
        uplo = _field(node, "uplo")
        uplo in ("U", "L") || _throw_corrupt("a Cholesky factor has uplo $(repr(uplo))")
        return Cholesky(factors, only(uplo), _int_value(Int, _field(node, "info")))
    end
    _throw_corrupt("unknown node tag $(repr(tag))")
end

function _decode_struct(node)
    base = _lookup_type(_field(node, "type"))
    params = [_lookup_type(name) for name in _field(node, "params")]
    # A parameter that is itself a parameterized type of the package (the
    # `BARTFit{...}` of a `MultinomialFit`) is recorded by its name only; the
    # struct is then rebuilt by its default constructor, which infers the
    # parameters from the rebuilt fields.
    inferred = any(P -> !(P isa DataType), params)
    T = isempty(params) || inferred ? base : base{params...}
    fields = _field(node, "fields")
    names = _serialized_fieldnames(T)
    Set(keys(fields)) == Set(String.(names)) || _throw_corrupt(
        "the fields of $(nameof(T)) are $(sort(collect(keys(fields)))), expected " *
            "$(sort(String.(collect(names))))"
    )
    if inferred
        values = Any[]
        for (i, name) in enumerate(names)
            F = fieldtype(T, i)
            value = _decode_node(fields[String(name)])
            push!(
                values, F isa Type && isconcretetype(F) ? _convert_field(F, value) :
                    _narrow(value)
            )
        end
        return T(values...)
    end
    values = Any[
        _convert_field(fieldtype(T, name), _decode_node(fields[String(name)]))
            for name in names
    ]
    if T <: Tree
        tree = _tree_unchecked(values...)
        try
            validate_tree(tree)
        catch err
            (err isa ArgumentError || err isa ErrorException) || rethrow()
            _throw_corrupt("a tree is not valid: $(sprint(showerror, err))")
        end
        return tree
    elseif T <: TreePrior
        f = NamedTuple{names}(Tuple(values))
        prior = TreePrior(;
            alpha = f.alpha, beta = f.beta, max_depth = f.max_depth,
            min_leaf_n = f.min_leaf_n, variable_weights = f.variable_weights,
            constraint_policy = f.constraint_policy, variable_mass = f.variable_mass,
            small_node_n = f.small_node_n, small_node_split_factor = f.small_node_split_factor
        )
        (prior.grid == f.grid && prior.all_variables == f.all_variables) ||
            _throw_corrupt("a tree prior's flags do not match its policies")
        return _tree_prior_unchecked(prior, f.variable_weights, f.log_weights)
    elseif T <: BARTData
        return T(Val(:restore), values...)
    elseif T <: ResponseTransform
        return T(values...)
    elseif hasmethod(T, Tuple{}, Tuple(names))
        # Configuration types have one validating keyword constructor.
        return T(; (name => value for (name, value) in zip(names, values))...)
    end
    return T(values...)
end

# A list of values of one concrete type as a vector of that type.
_narrow(x) = x
_narrow(x::Vector{Any}) = isempty(x) ? x : map(identity, x)

# `convert` does not reach into a `Union{Nothing,...}` field type.
function _convert_field(F::Type, value)
    value isa F && return value
    value === nothing && _throw_corrupt("a required field is empty")
    return convert(F isa Union ? Base.nonnothingtype(F) : F, value)
end

function _fit_from_document(document)
    document isa AbstractDict || _throw_corrupt("the record is not a dictionary")
    get(document, "format", nothing) == _FIT_FORMAT || throw(
        ArgumentError(
            "not a BayesianAdditiveRegressionTrees fit record: format is " *
                "$(repr(get(document, "format", nothing)))"
        )
    )
    version = get(document, "version", nothing)
    version in _FIT_FORMAT_VERSIONS_READ || throw(
        ArgumentError(
            "unsupported fit format version $(repr(version)); this version of the package " *
                "reads versions $(join(_FIT_FORMAT_VERSIONS_READ, " and ")) (the record was written " *
                "by package version $(repr(get(document, "package_version", "unknown"))))"
        )
    )
    root = _field(document, "fit")
    # The types of `_TYPES_ADDED_V9` were added in version 9; this is checked
    # before the fields added since are filled, so that the error names the type.
    if version < 9
        added = _find_struct_type(root, _TYPES_ADDED_V9)
        added === nothing ||
            _throw_corrupt("a record of version $version holds a $added, added in version 9")
    end
    if version < 11
        added = _find_struct_type(root, _TYPES_ADDED_V11)
        added === nothing ||
            _throw_corrupt("a record of version $version holds a $added, added in version 11")
    end
    version == 1 && _upgrade_v1!(root)
    for (added_in, added_fields) in _FIELDS_ADDED
        version < added_in && _upgrade_added!(root, added_fields, added_in)
    end
    fit = _decode_node(root)
    if version < 3
        fit isa BARTFit || _throw_corrupt("the record does not hold a BARTFit")
    else
        fit isa _SavableFit || _throw_corrupt("the record does not hold a fit")
    end
    # The composite model's fit type was added in version 6 (gap 4).
    version < 6 && fit isa CompositeFit &&
        _throw_corrupt("a record of version $version holds a CompositeFit, added in version 6")
    # Subset split rules in particle Gibbs were added in version 7 (gap 10).
    version < 7 && fit isa ParticleGibbsFit && fit.ensemble isa _PGSubsetEnsemble &&
        _throw_corrupt(
        "a record of version $version holds a particle-Gibbs fit with " *
            "subset split rules, added in version 7"
    )
    _check_loaded(fit)
    return fit
end

# Every `BARTFit` in a loaded fit (itself, or the binary models of a
# categorical or time-to-event fit) must match its recorded fingerprints and
# digests; the other fit types are checked by their constructors.
function _check_loaded(fit::BARTFit)
    model_fingerprint(fit.model) == fit.model_fingerprint ||
        _throw_corrupt("the model configuration does not match its fingerprint")
    transition_fingerprint(fit.transition) == fit.transition_fingerprint ||
        _throw_corrupt("the transition configuration does not match its fingerprint")
    fit.transition.sparse_augment == _sparse_augment(fit.model) ||
        _throw_corrupt("the transition's sparse_augment does not match the split prior")
    fit.model.cutpoints_sha256 == fit.data.cutpoints_sha256 &&
        fit.model.features_sha256 == fit.data.features_sha256 ||
        _throw_corrupt("the model configuration does not match the stored data")
    fit.final_state === nothing || length(fit.final_state) == fit.transition.nchains ||
        _throw_corrupt(
        "the fit records $(length(fit.final_state)) final chain states " *
            "for $(fit.transition.nchains) chains"
    )
    return nothing
end

# A particle-Gibbs fit has subset-rule trees exactly when its ensemble has
# subset rules, and one forest per saved draw.
function _check_loaded(fit::ParticleGibbsFit)
    subset = fit.ensemble isa _PGSubsetEnsemble
    subset == (fit.subset_forests !== nothing) || _throw_corrupt(
        "a particle-Gibbs fit's ensemble and its saved trees disagree on the rules"
    )
    linear = fit.ensemble isa _PGLinearEnsemble
    linear == (fit.leaf_coefficients !== nothing) || _throw_corrupt(
        "a particle-Gibbs fit's ensemble and its leaf coefficients disagree on the leaves"
    )
    if linear
        d = size(fit.ensemble.basis, 2)
        size(fit.ensemble.leaf_covariance) == (d, d) || _throw_corrupt(
            "a particle-Gibbs fit's leaf covariance does not match its basis"
        )
        length(fit.leaf_coefficients) == length(fit.forests) == size(fit.draws, 2) ||
            _throw_corrupt(
            "a particle-Gibbs fit with linear leaves has " *
                "$(length(fit.leaf_coefficients)) coefficient sets and " *
                "$(length(fit.forests)) forests for $(size(fit.draws, 2)) draws"
        )
        for (forest, coefs) in zip(fit.forests, fit.leaf_coefficients)
            (length(forest) == length(coefs) == fit.ensemble.ntrees) || _throw_corrupt(
                "a saved forest of a particle-Gibbs fit does not have ntrees trees"
            )
            for (tree, c) in zip(forest, coefs)
                (size(c, 1) == d && size(c, 2) >= length(tree.value)) || _throw_corrupt(
                    "the leaf coefficients of a saved tree do not match its nodes"
                )
            end
        end
    end
    if subset
        isempty(fit.forests) || _throw_corrupt(
            "a particle-Gibbs fit with subset split rules holds cutpoint trees"
        )
        length(fit.subset_forests) == size(fit.draws, 2) || _throw_corrupt(
            "a particle-Gibbs fit has $(length(fit.subset_forests)) saved forests for " *
                "$(size(fit.draws, 2)) draws"
        )
        all(f -> length(f) == fit.ensemble.ntrees, fit.subset_forests) || _throw_corrupt(
            "a saved forest of a particle-Gibbs fit does not have ntrees trees"
        )
    end
    return nothing
end

# A `RandomEffectsFit` records the level translation (fit format 16) as
# `:translation` only when its basis has an all-ones column, and as `:span`
# only when it has none and the column span keeps a direction, the detection
# rerun on the stored basis (design note specs/rfx-level-ridge-and-detection,
# section 8). `:none` is always accepted (a fit made with the internal
# switch at `:none` has it next to a direction).
function _check_loaded(fit::RandomEffectsFit)
    # The scale move (fit format 16, design note specs/rfx-scale-move): any
    # of its values, since the fit always has random effects.
    fit.rfx_scale_move in _RFX_SCALE_MOVES || _throw_corrupt(
        "a RandomEffectsFit's rfx_scale_move is $(repr(fit.rfx_scale_move))"
    )
    value = fit.level_translation
    value in (:translation, :span, :none) || _throw_corrupt(
        "a RandomEffectsFit's level_translation is $(repr(value))"
    )
    if value === :translation
        _bcf_level_column(fit.basis) === nothing && _throw_corrupt(
            "a RandomEffectsFit's level_translation is :translation but its basis has no " *
                "all-ones column"
        )
    elseif value === :span
        _bcf_level_column(fit.basis) === nothing || _throw_corrupt(
            "a RandomEffectsFit's level_translation is :span but its basis has an all-ones " *
                "column"
        )
        _rfx_ridge_directions(nothing, fit.basis, :span).record === :span || _throw_corrupt(
            "a RandomEffectsFit's level_translation is :span but the column span of its " *
                "basis gives no direction"
        )
    end
    return nothing
end

# A `CompositeFit` records the level translation (fit format 16) only with
# random effects: `:translation` when the exact-column rule (an all-ones
# column for constant leaves, a column of the leaf basis for leaf
# regression) gives a direction, `:span` when the column span keeps one that
# the rule does not give, the detection rerun on the stored bases. A
# `:translation` where the span would add directions (a fit made with the
# internal switch at `:columns`) and `:none` next to a direction are
# accepted.
function _check_loaded(fit::CompositeFit)
    # The scale move (fit format 16, design note specs/rfx-scale-move): any
    # of its values with random effects, `:none` without them.
    fit.rfx_scale_move in _RFX_SCALE_MOVES || _throw_corrupt(
        "a CompositeFit's rfx_scale_move is $(repr(fit.rfx_scale_move))"
    )
    (fit.effects === nothing && fit.rfx_scale_move !== :none) && _throw_corrupt(
        "a CompositeFit's rfx_scale_move is $(repr(fit.rfx_scale_move)) but it has no " *
            "random effects"
    )
    value = fit.rfx_translation
    value in (:translation, :span, :none) || _throw_corrupt(
        "a CompositeFit's rfx_translation is $(repr(value))"
    )
    value === :none && return nothing
    (fit.effects !== nothing && fit.rfx_basis !== nothing) || _throw_corrupt(
        "a CompositeFit's rfx_translation is $(repr(value)) but it has no random effects"
    )
    rule = value === :translation ? :columns : :span
    _rfx_ridge_directions(fit.basis, fit.rfx_basis, rule).record === value || _throw_corrupt(
        "a CompositeFit's rfx_translation is $(repr(value)) but " *
            (
            value === :translation ? "no column of its random-effects basis equals " *
                (
                    fit.basis === nothing ? "the constant" :
                    "a column of its leaf basis"
                ) :
                "the column span of its bases gives no direction beyond the exact-column rule"
        )
    )
    return nothing
end

# A `BCFFit` records an intercept update exactly when it holds an intercept
# (fit format 12), the ridge translation with random slopes only with
# random effects that have a direction (fit format 14), the level translation
# only with random effects whose basis has an all-ones column and a coding
# update exactly with adaptive coding (fit format 15), and `:span` in either
# translation only where the column span of the random-effects basis adds a
# direction of that kind (fit format 16).
function _check_loaded(fit::BCFFit)
    # The scale move of the random effects' working parameter (fit format
    # 16, design note specs/rfx-scale-move): any of its values with random
    # effects, `:none` without them.
    fit.rfx_scale_move in _RFX_SCALE_MOVES || _throw_corrupt(
        "a BCFFit's rfx_scale_move is $(repr(fit.rfx_scale_move))"
    )
    (fit.rfx_effects === nothing && fit.rfx_scale_move !== :none) && _throw_corrupt(
        "a BCFFit's rfx_scale_move is $(repr(fit.rfx_scale_move)) but it has no random " *
            "effects"
    )
    fit.tau0_update in (:translation, :conditional, :none) || _throw_corrupt(
        "a BCFFit's tau0_update is $(repr(fit.tau0_update))"
    )
    (fit.tau0 === nothing) == (fit.tau0_update === :none) || _throw_corrupt(
        "a BCFFit's tau0_update $(repr(fit.tau0_update)) does not match its " *
            (fit.tau0 === nothing ? "absent" : "sampled") * " treatment intercept"
    )
    # The ridge translation with random slopes on the treatment (fit format
    # 14) ran only with random effects and a direction, which the detection
    # rerun on the stored basis, treatment and coding flag must find.
    fit.rfx_translation in (:translation, :span, :none) || _throw_corrupt(
        "a BCFFit's rfx_translation is $(repr(fit.rfx_translation))"
    )
    # The directions the column span adds (fit format 16), rerun on the
    # stored basis, treatment and coding flag when a record says `:span`.
    function span_added()
        n = size(fit.rfx_basis, 1)
        q = fit.treatment_columns == 0 ? 1 : fit.treatment_columns
        length(fit.treatment) == n * q || _throw_corrupt(
            "a BCFFit's treatment has $(length(fit.treatment)) values for $n rows and " *
                "$q columns"
        )
        return _bcf_span_directions(
            fit.rfx_basis, reshape(fit.treatment, n, q),
            fit.adaptive_coding, :span
        )
    end
    is_level(d) = all(iszero, view(d.a, 2:length(d.a)))
    if fit.rfx_translation === :span
        (fit.rfx_effects !== nothing && fit.rfx_basis !== nothing) || _throw_corrupt(
            "a BCFFit's rfx_translation is :span but it has no random effects"
        )
        any(!is_level, span_added()) || _throw_corrupt(
            "a BCFFit's rfx_translation is :span but the column span of its random-effects " *
                "basis adds no direction with a treatment part"
        )
    end
    if fit.rfx_translation === :translation
        (fit.rfx_effects !== nothing && fit.rfx_basis !== nothing) || _throw_corrupt(
            "a BCFFit's rfx_translation is :translation but it has no random effects"
        )
        n = size(fit.rfx_basis, 1)
        q = fit.treatment_columns == 0 ? 1 : fit.treatment_columns
        length(fit.treatment) == n * q || _throw_corrupt(
            "a BCFFit's treatment has $(length(fit.treatment)) values for $n rows and " *
                "$q columns"
        )
        B = reshape(fit.treatment, n, q)
        _bcf_rfx_ridge(fit.rfx_basis, B, fit.adaptive_coding) === nothing && _throw_corrupt(
            "a BCFFit's rfx_translation is :translation but no column of its random-effects " *
                "basis gives a direction"
        )
    end
    # The level translation (fit format 15) ran only with random effects and
    # an all-ones column of their basis, which the detection rerun on the
    # stored basis must find; the coding moves only with adaptive coding.
    fit.level_translation in (:translation, :span, :none) || _throw_corrupt(
        "a BCFFit's level_translation is $(repr(fit.level_translation))"
    )
    if fit.level_translation === :span
        (fit.rfx_effects !== nothing && fit.rfx_basis !== nothing) || _throw_corrupt(
            "a BCFFit's level_translation is :span but it has no random effects"
        )
        _bcf_level_column(fit.rfx_basis) === nothing || _throw_corrupt(
            "a BCFFit's level_translation is :span but its random-effects basis has an " *
                "all-ones column"
        )
        any(is_level, span_added()) || _throw_corrupt(
            "a BCFFit's level_translation is :span but the column span of its random-effects " *
                "basis adds no level direction"
        )
    end
    if fit.level_translation === :translation
        (fit.rfx_effects !== nothing && fit.rfx_basis !== nothing) || _throw_corrupt(
            "a BCFFit's level_translation is :translation but it has no random effects"
        )
        _bcf_level_column(fit.rfx_basis) === nothing && _throw_corrupt(
            "a BCFFit's level_translation is :translation but its random-effects basis has " *
                "no all-ones column"
        )
    end
    fit.coding_update in (
        :scale_subspace_composed, :scale_subspace, :scale_shift_composed,
        :scale_shift, :conditional, :none,
    ) ||
        _throw_corrupt("a BCFFit's coding_update is $(repr(fit.coding_update))")
    (fit.coding_update === :none) == !fit.adaptive_coding || _throw_corrupt(
        "a BCFFit's coding_update $(repr(fit.coding_update)) does not match its " *
            (fit.adaptive_coding ? "adaptive" : "fixed") * " coding"
    )
    # The composed coding moves (amendment 1, and with B3) run only with a
    # sampled treatment leaf scale.
    if fit.coding_update in (:scale_shift_composed, :scale_subspace_composed)
        scale = fit.half_normal_tau ? "a half-normal" :
            fit.tau_leaf_variance === nothing ? "a fixed" : "a sampled"
        (fit.tau_leaf_variance !== nothing && !fit.half_normal_tau) || _throw_corrupt(
            "a BCFFit's coding_update is $(repr(fit.coding_update)) but its treatment " *
                "leaf scale is $scale one, not sampled"
        )
    end
    return nothing
end

function _check_loaded(fit)
    for name in fieldnames(typeof(fit))
        value = getfield(fit, name)
        if value isa BARTFit
            _check_loaded(value)
        elseif value isa AbstractVector{<:BARTFit}
            foreach(_check_loaded, value)
        end
    end
    return nothing
end

# A version 1 record has no `ngfr` in its transition configuration: supply
# the value 0 of a run without warm-start sweeps. Anything else that does not
# match the current layout is still rejected by `_decode_struct`.
function _upgrade_v1!(root)
    root isa AbstractDict || _throw_corrupt("the fit node is not a dictionary")
    fields = get(root, "fields", nothing)
    fields isa AbstractDict || return root
    transition = get(fields, "transition", nothing)
    transition isa AbstractDict || return root
    tfields = get(transition, "fields", nothing)
    tfields isa AbstractDict || return root
    haskey(tfields, "ngfr") && _throw_corrupt("a version 1 record has an ngfr field")
    tfields["ngfr"] = _node("int", "v" => Int64(0))
    return root
end

# A record older than `version` lacks the fields of `added_fields` (one list
# of `_FIELDS_ADDED`): supply the value of a fit made without the options they
# record, in every struct node of the listed types, however deeply nested. A
# record that already holds one of them is damaged.
function _upgrade_added!(node, added_fields, version::Int)
    if node isa AbstractVector
        foreach(item -> _upgrade_added!(item, added_fields, version), node)
    elseif node isa AbstractDict
        if get(node, "t", nothing) == "struct"
            added = get(added_fields, get(node, "type", ""), nothing)
            fields = get(node, "fields", nothing)
            if added !== nothing && fields isa AbstractDict
                for (name, value) in added
                    haskey(fields, name) && _throw_corrupt(
                        "a record older than version $version has the field " *
                            "$(repr(name)) of $(node["type"])"
                    )
                    # A default may depend on the record: it then takes the
                    # struct's node.
                    fields[name] = applicable(value, node) ? value(node) : value()
                end
            end
        end
        foreach(item -> _upgrade_added!(item, added_fields, version), values(node))
    end
    return node
end

# The inverse, for the tests: delete from every struct node the fields added
# after format version `version` (every list of `_FIELDS_ADDED` with a later
# version), so that the record has the fields of a record of that version.
function _strip_added_fields!(node, version::Int)
    lists = [fields for (added_in, fields) in _FIELDS_ADDED if added_in > version]
    return _strip_fields!(node, lists)
end

function _strip_fields!(node, lists)
    if node isa AbstractVector
        foreach(item -> _strip_fields!(item, lists), node)
    elseif node isa AbstractDict
        if get(node, "t", nothing) == "struct"
            fields = get(node, "fields", nothing)
            for list in lists
                added = get(list, get(node, "type", ""), nothing)
                if added !== nothing && fields isa AbstractDict
                    foreach(entry -> delete!(fields, first(entry)), added)
                end
            end
        end
        foreach(item -> _strip_fields!(item, lists), values(node))
    end
    return node
end

# ─── Binary codec ───────────────────────────────────────────────────────────

const _B_NOTHING, _B_FALSE, _B_TRUE, _B_INT, _B_FLOAT64, _B_FLOAT32 = 0x00, 0x01, 0x02,
    0x03, 0x04, 0x05
const _B_STRING, _B_LIST, _B_DICT, _B_TYPED, _B_UINT64 = 0x06, 0x07, 0x08, 0x09, 0x0a
const _B_ELTYPE_CODES = (Float64, Float32, Int64, Int32, UInt8, UInt16, UInt32, UInt64, Bool)

_write_le(io::IO, x::Union{Int64, UInt64, Int32, UInt32, UInt16, UInt8, Float64, Float32}) =
    write(io, htol(x))
_write_le(io::IO, x::Bool) = write(io, UInt8(x))

function _write_binary(io::IO, x)
    if x === nothing
        write(io, _B_NOTHING)
    elseif x isa Bool
        write(io, x ? _B_TRUE : _B_FALSE)
    elseif x isa Int64
        write(io, _B_INT); _write_le(io, x)
    elseif x isa UInt64
        write(io, _B_UINT64); _write_le(io, x)
    elseif x isa Float64
        write(io, _B_FLOAT64); _write_le(io, x)
    elseif x isa Float32
        write(io, _B_FLOAT32); _write_le(io, x)
    elseif x isa String
        bytes = codeunits(x)
        write(io, _B_STRING); _write_le(io, Int64(length(bytes))); write(io, bytes)
    elseif x isa Vector{Any}
        write(io, _B_LIST); _write_le(io, Int64(length(x)))
        for item in x
            _write_binary(io, item)
        end
    elseif x isa Dict{String, Any}
        write(io, _B_DICT); _write_le(io, Int64(length(x)))
        for key in sort!(collect(keys(x)))
            _write_binary(io, key)
            _write_binary(io, x[key])
        end
    elseif x isa Vector && eltype(x) in _B_ELTYPE_CODES
        code = UInt8(findfirst(==(eltype(x)), _B_ELTYPE_CODES))
        write(io, _B_TYPED, code); _write_le(io, Int64(length(x)))
        for item in x
            _write_le(io, item)
        end
    else
        error("internal: cannot write a $(typeof(x)) in the binary fit codec")
    end
    return nothing
end

_read_le(io::IO, ::Type{T}) where {T} = ltoh(read(io, T))
function _read_le(io::IO, ::Type{Bool})
    byte = read(io, UInt8)
    byte <= 0x01 || _throw_corrupt("a Boolean byte is $byte")
    return byte == 0x01
end

function _read_binary(io::IO)
    eof(io) && _throw_corrupt("the binary record ends early")
    tag = read(io, UInt8)
    tag == _B_NOTHING && return nothing
    tag == _B_FALSE && return false
    tag == _B_TRUE && return true
    tag == _B_INT && return _read_le(io, Int64)
    tag == _B_UINT64 && return _read_le(io, UInt64)
    tag == _B_FLOAT64 && return _read_le(io, Float64)
    tag == _B_FLOAT32 && return _read_le(io, Float32)
    if tag in (_B_STRING, _B_LIST, _B_DICT, _B_TYPED)
        code = tag == _B_TYPED ? read(io, UInt8) : 0x00
        n = _read_le(io, Int64)
        n >= 0 || _throw_corrupt("negative length")
        # Every element takes at least one byte, so a length beyond the bytes
        # left is damage, caught before anything is allocated.
        width = tag == _B_TYPED && 1 <= code <= length(_B_ELTYPE_CODES) ?
            sizeof(_B_ELTYPE_CODES[code]) : 1
        n <= bytesavailable(io) ÷ width || _throw_corrupt("a length exceeds the record")
        tag == _B_STRING && return String(read(io, n))
        tag == _B_LIST && return Any[_read_binary(io) for _ in 1:n]
        if tag == _B_DICT
            dict = Dict{String, Any}()
            for _ in 1:n
                key = _read_binary(io)
                key isa String || _throw_corrupt("a dictionary key is not a string")
                dict[key] = _read_binary(io)
            end
            return dict
        end
        1 <= code <= length(_B_ELTYPE_CODES) || _throw_corrupt("unknown element type code")
        E = _B_ELTYPE_CODES[code]
        return E[_read_le(io, E) for _ in 1:n]
    end
    _throw_corrupt("unknown binary tag $tag")
end

# ─── JSON codec hooks ───────────────────────────────────────────────────────
# The JSON package extension adds methods to these two functions.

function _write_json_document end
function _read_json_document end

# The text form of a float in a JSON record: its shortest decimal, which
# parses back to the same value, or its bits in hexadecimal when it does not
# (a NaN with a payload).
function _json_float_string(x::F) where {F <: Union{Float64, Float32}}
    s = string(x)
    parsed = tryparse(F, s)
    U = F === Float64 ? UInt64 : UInt32
    (parsed !== nothing && reinterpret(U, parsed) == reinterpret(U, x)) && return s
    return "bits:" * string(reinterpret(U, x); base = 16)
end

# ─── Public functions ───────────────────────────────────────────────────────

const _FIT_FILE_FORMATS = (:binary, :json)

"""
    save_fit(path_or_io, fit; format = :binary)

Write a fit in the package's versioned format, from which [`load_fit`](@ref)
rebuilds an equal fit: for a [`BARTFit`](@ref) the retained trees, cutpoint
grids, binned training predictors, response transform, preprocessing map,
configurations, fingerprints, draws and sampler statistics, and for the
other fit types every field they hold. Predictions and summaries of the
loaded fit are bit-identical to those of the original, on any platform.

Every fit type of the package can be saved: `BARTFit`, `BasisFit`,
`RandomEffectsFit`, `HeteroskedasticFit`, `CompositeFit`, `BCFFit`, `CloglogFit`,
`MultinomialFit`, `SurvivalFit`, `CompetingRisksFit`, `RecurrentFit`,
`AFTFit`, `FixedDepthFit`, `MultivariateFit`, `SoftFit`, `SoftVaryingFit`,
`SoftPartialLinearFit`, `FlexFit`, `MIAFit`, `BMAFit`, `ShardedFit`,
`LogLinearMultinomialFit`, `LogLinearCountFit` and `ParticleGibbsFit` (whose likelihood, the caller's function, is not part of
the fit and is not saved).

`format = :binary` (the default) uses only the standard library; numbers
are stored little-endian, so a file written on one platform reads on any
other. `format = :json` writes a JSON text document instead and needs the
JSON package to be loaded (`using JSON`); floating-point values are stored
as decimal strings that parse back to the same bits. The layout and the
version policy are described in the "Serialization" section of the manual.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.0:0.05:1.95), 40, 1);

julia> fit = bart(X, sin.(3 .* vec(X)); ntrees = 5, nburn = 10, nsave = 10, seed = 1);

julia> io = IOBuffer(); save_fit(io, fit);

julia> loaded = load_fit(seekstart(io));

julia> loaded == fit, predict(loaded, X) == predict(fit, X)
(true, true)
```
"""
function save_fit(io::IO, fit::_SavableFit; format = :binary)
    _check_choice("format", format, _FIT_FILE_FORMATS)
    document = _fit_document(fit)
    if format === :binary
        write(io, _BINARY_MAGIC)
        _write_binary(io, document)
    else
        applicable(_write_json_document, io, document) || throw(
            ArgumentError(
                "format = :json needs the JSON package: run `using JSON` first"
            )
        )
        _write_json_document(io, document)
    end
    return nothing
end

function save_fit(path::AbstractString, fit::_SavableFit; format = :binary)
    open(io -> save_fit(io, fit; format = format), path, "w")
    return path
end

"""
    load_fit(path_or_io)

Read a fit written by [`save_fit`](@ref), of whatever fit type it holds
(records of format versions 1 and 2 hold a [`BARTFit`](@ref); records of
versions 1 to 3 are read as fits with fixed leaf variances, and records of
versions 1 to 4 as fits without grow-from-root sweeps in the models other
than `bart`). The format (binary or JSON) is
recognised from the first bytes; a JSON record needs the JSON package to be
loaded. A record of an unknown format version is an error that names the
version, and a record whose contents do not match its recorded fingerprints
and digests is rejected as corrupt.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> load_fit(IOBuffer("not a fit"))
ERROR: ArgumentError: not a fit record: the data start with neither the binary marker nor '{'
[...]
```
"""
function load_fit(io::IO)
    bytes = read(io)
    if length(bytes) >= length(_BINARY_MAGIC) &&
            view(bytes, 1:length(_BINARY_MAGIC)) == _BINARY_MAGIC
        stream = IOBuffer(view(bytes, (length(_BINARY_MAGIC) + 1):length(bytes)))
        document = try
            _read_binary(stream)
        catch err
            err isa EOFError || rethrow()
            _throw_corrupt("the binary record ends early")
        end
        eof(stream) || _throw_corrupt("trailing bytes after the record")
        return _fit_from_document(document)
    end
    first_byte = findfirst(b -> !(b in (0x20, 0x09, 0x0a, 0x0d)), bytes)
    if first_byte !== nothing && bytes[first_byte] == UInt8('{')
        applicable(_read_json_document, "") || throw(
            ArgumentError(
                "this is a JSON fit record, which needs the JSON package: run `using JSON` first"
            )
        )
        return _fit_from_document(_read_json_document(String(bytes)))
    end
    throw(
        ArgumentError(
            "not a fit record: the data start with neither the binary marker nor '{'"
        )
    )
end

load_fit(path::AbstractString) = open(load_fit, path, "r")
