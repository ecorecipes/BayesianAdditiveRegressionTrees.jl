# Configuration types and fingerprints.
#
# Two separate identities (the review's AGENTS.md, "Mission"):
# the model fingerprint identifies the posterior target, the transition
# fingerprint identifies the sampler and its schedule. Changing a prior, the
# tree support, the cutpoint measure, routing, preprocessing or the likelihood
# changes the target. Changing the proposal mix, the initial state, the seed
# or the run length does not.
#
# The fields cover `canonical_gaussian_template` and
# `canonical_transition_template` in
# test/fixtures/bart-review/benchmark-kit/benchmark-spec.json;
# test/test_benchmark_kit.jl checks that no template field is left unmapped.

# ─── Supported and planned option values ────────────────────────────────────
# First tuple: implemented. Second tuple: named by the roadmap, not
# implemented, rejected with `NotImplementedError`.

const _MODEL_OPTIONS = (
    likelihood = ((:gaussian_identity, :probit_bernoulli, :logit_bernoulli), ()),
    routing = ((:hard_le_left_gt_right,), (:soft,)),
    # The three kinds a `ResponseTransform` records and the two cutpoint
    # sources a `BARTData` records (data.jl).
    response_transform = (
        (
            :training_range_half_unit, :constant_response_unit_scale,
            :supplied_affine,
        ), (),
    ),
    cutpoints = (
        (:training_midpoints, :training_quantiles, :training_uniform, :supplied_grid),
        (:equally_spaced,),
    ),
    variable_mass = (
        (:uniform_eligible_variables, :uniform_all_variables),
        (:fixed_eligible_weights, :explicit_profile),
    ),
    cutpoint_mass = ((:uniform_eligible_cuts,), (:explicit_profile,)),
    labelled_rule_multiplicity = ((:retain_labelled_rules,), ()),
    forced_terminal_policy = ((:no_legal_rule_or_max_depth, :no_grid_rule_or_max_depth), ()),
    constraint_policy = (
        (:local_legal_rule_prior, :globally_conditioned_prior),
        (:proposal_only_constraints,),
    ),
    # The preprocessing map of preprocessing.jl (M5 interface strand).
    # Backlog gap 6: R BART's hot deck, once per chain, inside `bart`.
    missing_predictors = (
        (
            :reject, :impute_train_fitted, :indicator_and_impute_train_fitted,
            :hotdeck_per_chain,
        ), (:explicit_missing_level, :missing_in_attributes),
    ),
    categorical_predictors = ((:reject, :one_hot_train_fitted), (:subset_rules,)),
    # M5: known observation weights, as precision weights (variance
    # sigma2 / w) or standard-deviation multipliers (standard deviation
    # sigma * w), and the Dirichlet sparse split prior.
    weights = ((:none, :precision, :sd_multiplier), (:observation_weights,)),
    sparsity = ((:off, :dirichlet), ()),
    leaf_model = ((:constant,), (:linear_basis,)),
    # Backlog gap 1 (src/leafscale.jl): a fixed leaf variance, or an
    # inverse-gamma prior on it sampled at every sweep. The half-Cauchy prior
    # of Hahn, Murray and Carvalho (2020) is implemented inside `bcf` by
    # parameter expansion (src/bcf.jl); as a value of this option it is planned.
    leaf_variance_prior = ((:fixed, :inverse_gamma), (:half_cauchy,)),
)

const _TRANSITION_OPTIONS = (
    algorithm = (
        (:local_mh_gibbs,),
        (:particle_gibbs, :grow_from_root_approximate, :greedy_model_averaging),
    ),
    unavailable_moves = ((:renormalize_available,), (:retain_as_self_loop,)),
    grow_node_selection = ((:uniform_legal_grow_leaves,), ()),
    prune_node_selection = ((:uniform_cherry_parents,), ()),
    rule_proposal = ((:prior_rule_mass,), ()),
    tree_update_order = ((:fixed_sequential,), ()),
    leaf_update = ((:conditional_after_structure_attempt,), ()),
    variance_update = ((:inverse_gamma_after_sweep,), (:fixed_variance,)),
    initialization = ((:root_only, :supplied_ensemble, :resumed), ()),
    adaptation = ((:none, :grow_from_root_warm_start), ()),
    save_schedule = ((:burn_then_thin_times_nsave,), ()),
)

_model_option(name::Symbol, value) =
    _check_option(String(name), value, getfield(_MODEL_OPTIONS, name)...)
_transition_option(name::Symbol, value) =
    _check_option(String(name), value, getfield(_TRANSITION_OPTIONS, name)...)

# The alternative tree-prior policies are declared by several fields that
# must agree. The forced-terminal convention follows the constraint policy,
# and the two policies that refer to the grid (the all-variables mass and the
# small-node factor) exist only under the globally conditioned prior.
function _check_tree_policies(
        constraint_policy::Symbol, forced_terminal_policy::Symbol,
        variable_mass::Symbol, small_node_n, small_node_split_factor
    )
    expected = constraint_policy === :globally_conditioned_prior ?
        :no_grid_rule_or_max_depth : :no_legal_rule_or_max_depth
    forced_terminal_policy === expected || throw(
        ArgumentError(
            "forced_terminal_policy must be $(repr(expected)) with constraint_policy = " *
                "$(repr(constraint_policy)), got $(repr(forced_terminal_policy))"
        )
    )
    conditioned = constraint_policy === :globally_conditioned_prior
    (variable_mass === :uniform_all_variables && !conditioned) && throw(
        ArgumentError(
            "variable_mass = :uniform_all_variables requires constraint_policy = " *
                ":globally_conditioned_prior, got constraint_policy = $(repr(constraint_policy))"
        )
    )
    small_n = _check_integer("small_node_n", small_node_n; min = 0)
    factor = _check_positive("small_node_split_factor", small_node_split_factor)
    factor <= 1 || throw(
        ArgumentError(
            "small_node_split_factor must satisfy 0 < factor <= 1, got " *
                "$(repr(small_node_split_factor))"
        )
    )
    (small_n > 0 && !conditioned) && throw(
        ArgumentError(
            "small_node_n > 0 requires constraint_policy = :globally_conditioned_prior, got " *
                "small_node_n = $(repr(small_node_n)) with constraint_policy = " *
                "$(repr(constraint_policy))"
        )
    )
    (small_n > 0) == (factor < 1) || throw(
        ArgumentError(
            "small_node_n and small_node_split_factor must be given together (a positive " *
                "small_node_n with a factor below one) or both left at their defaults, got " *
                "small_node_n = $(repr(small_node_n)) and small_node_split_factor = " *
                "$(repr(small_node_split_factor))"
        )
    )
    return (small_n, factor)
end

# ─── Model target ───────────────────────────────────────────────────────────

"""
    AbstractModelConfig

The supertype of the realized model configurations:
[`GaussianModelConfig`](@ref) and [`ProbitModelConfig`](@ref). A
configuration holds no data; it is the record of one posterior target that
[`model_fingerprint`](@ref) hashes.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> GaussianModelConfig <: AbstractModelConfig
true
```
"""
abstract type AbstractModelConfig end

"""
    GaussianModelConfig(; response_offset, response_scale, sigest_transformed,
                        lambda, cutpoints_sha256, features_sha256, kwargs...)

Immutable, validated description of one realized Gaussian BART posterior
target: the likelihood, the priors with their numeric calibration, the tree
support and the frozen cutpoint grid. It holds no data and fits nothing; it is
the record that [`model_fingerprint`](@ref) hashes.

The six keywords in the signature have no default because they depend on the
training data. The rest default to the package's finite-grid contract, which
is a target of its own and not a claim of equivalence with any other engine's
defaults. Every option accepts only the values listed; a value planned for a
later milestone raises `NotImplementedError` and any other value raises
`ArgumentError`.

# Arguments

Realized from the training data (required):

- `response_offset`, `response_scale`: the affine map
  `y* = (y - response_offset) / response_scale`; the scale must be positive.
- `sigest_transformed`: positive noise standard deviation used for
  calibration, on the transformed response scale.
- `lambda`: positive scale parameter of the noise prior on the transformed
  scale. It is stored as supplied; the constructor does not cross-check it
  against `sigest_transformed`, `nu` and `calibration_q`.
  [`check_calibration`](@ref) does, and [`gaussian_model_config`](@ref)
  builds a configuration in which the four agree.
- `cutpoints_sha256`: SHA-256 (64 lowercase hex characters) of the frozen
  cutpoint artifact.
- `features_sha256`: SHA-256 of the ordered feature names.

Hyperparameters:

- `ntrees = 200`: number of trees `m`, at least 1.
- `alpha = 0.95`, `beta = 2.0`: a node at depth `d` splits with prior
  probability `alpha / (1 + d)^beta`; `0 < alpha < 1`, `beta >= 0`.
- `k = 2.0`: leaf prior variance is `0.25 / (k^2 * ntrees)`; positive.
- `nu = 3.0`: the noise variance has an inverse-gamma prior with shape
  `nu / 2` and scale `nu * lambda / 2`; positive.
- `calibration_q = 0.9`: prior probability that the noise standard deviation
  is below `sigest_transformed`; strictly between 0 and 1.
- `min_leaf_n = 1`: minimum training observations in a leaf. Zero (empty
  leaves allowed) exists only with `constraint_policy =
  :globally_conditioned_prior`, where it is the grid prior without a support
  indicator (the fixed-depth model); the pointer-based samplers refuse it.
- `max_depth = nothing`: `nothing` for no limit, or an integer `D >= 0` at
  which nodes are forced terminal. The root has depth 0.

Options recording how the data were prepared:

- `response_transform = :training_range_half_unit`: the training range of the
  response mapped to `[-0.5, 0.5]`. Also `:constant_response_unit_scale` (the
  fallback for a constant response) and `:supplied_affine` (a transform
  chosen by the caller); see [`ResponseTransform`](@ref).
- `cutpoints = :training_midpoints`: midpoints of adjacent sorted distinct
  training values. Also `:training_quantiles` and `:training_uniform`
  ([`QuantileGrid`](@ref), [`UniformGrid`](@ref)) and `:supplied_grid` for
  grids chosen by the caller; see [`BARTData`](@ref).

Alternative tree-prior policies. The defaults are the package's contract; the
other values exist so that the target of a classic reference engine can be
stated, and each changes the model fingerprint. [`TreePrior`](@ref) defines
them.

- `constraint_policy = :local_legal_rule_prior`: at every node the rule
  measure is normalized over the rules that leave `min_leaf_n` training rows
  on both sides. With `:globally_conditioned_prior` the rule measure is
  normalized over the cutpoints of the grid that the node's ancestors leave
  available, whatever the training rows, and the prior is then restricted to
  trees whose leaves each hold at least `min_leaf_n` training rows.
- `forced_terminal_policy = :no_legal_rule_or_max_depth`, or
  `:no_grid_rule_or_max_depth`. It follows the constraint policy and must be
  given consistently: the first with `:local_legal_rule_prior`, the second
  with `:globally_conditioned_prior`.
- `variable_mass = :uniform_eligible_variables`: the variable of a rule is
  uniform over the variables that have an eligible rule at the node.
  `:uniform_all_variables` (only with `:globally_conditioned_prior`) gives
  every predictor that has a cutpoint the mass `1 / p'`, with `p'` the number
  of such predictors, at every node, so the rule masses of a node sum to less
  than one where a predictor has no cutpoint left.
- `small_node_n = 0`, `small_node_split_factor = 1.0`: with
  `small_node_n = s > 0` (only with `:globally_conditioned_prior`) a node that
  holds fewer than `s` training rows has its split probability multiplied by
  `small_node_split_factor`, a number in `(0, 1)`.

Options with one supported value:

- `model_id = "julia_mvp_local_legal_finite_grid"`: a nonempty label.
- `likelihood = :gaussian_identity`
- `routing = :hard_le_left_gt_right`: `x[v] <= c` goes left.
- `cutpoint_mass = :uniform_eligible_cuts`
- `labelled_rule_multiplicity = :retain_labelled_rules`
- `missing_predictors = :reject`: also `:impute_train_fitted` and
  `:indicator_and_impute_train_fitted`, realized from the
  [`PredictorMap`](@ref) of the data, and `:hotdeck_per_chain`, recorded by
  `bart(...; missing_values = :hotdeck)` when a predictor value is missing.
- `categorical_predictors = :reject`: also `:one_hot_train_fitted` (dummy
  coding of unordered and integer codes of ordered categoricals), realized
  from the [`PredictorMap`](@ref) of the data.
- `leaf_model = :constant`

Split prior and observation weights (M5):

- `split_prior = UniformSplitPrior()`: the weights of the split variables,
  an [`AbstractSplitPrior`](@ref) realized for the number of predictors
  (a [`DirichletSplitPrior`](@ref) must have its `groups` and `rho` filled
  in, as [`gaussian_model_config`](@ref) does). `sparsity` is `:off`, or
  `:dirichlet` for the Dirichlet prior; it follows `split_prior` and need not
  be given.
- `weights = :none`: or `:precision` (observation `i` has noise variance
  `σ² / w_i`) or `:sd_multiplier` (noise standard deviation `σ w_i`), with
  `weights_sha256` the SHA-256 of the weight vector
  ([`BARTSampler`](@ref) describes the digest).

A configuration with a split prior other than the uniform one, or with
weights, is serialized in the format `bart-gaussian-model/3`; every other
configuration keeps the format and the fingerprint it had before these
options existed.

Per-row offsets (the `offset` of [`bart`](@ref)):

- `offset_sha256 = nothing`: the SHA-256 of the offset vector of a model
  `y_i = offset_i + c + s f(x_i) + ε_i` (the digest is that of
  [`BARTSampler`](@ref)'s weights, applied to the offsets).

Sampled leaf variance (backlog gap 1, [`InverseGammaLeafScale`](@ref)):

- `leaf_variance_prior = :fixed`: the leaf variance is `0.25 / (k^2 *
  ntrees)`. With `:inverse_gamma` it has the prior
  `InverseGamma(leaf_variance_shape, leaf_variance_scale)` on the
  transformed scale (both positive, required) and is sampled; `0.25 / (k^2 *
  ntrees)` is then its initial value. `:half_cauchy` is planned.

A configuration with offsets, with `leaf_variance_prior = :inverse_gamma`, or
with both, is serialized in the format `bart-gaussian-model/4`: the keys of
format 3 followed by `offset_sha256`, `leaf_variance_prior`,
`leaf_variance_shape` and `leaf_variance_scale`, each always present. A
configuration with neither keeps its format and fingerprint.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> config = GaussianModelConfig(; response_offset = 0.0, response_scale = 1.0,
           sigest_transformed = 0.25, lambda = 0.012,
           cutpoints_sha256 = "0"^64, features_sha256 = "f"^64);

julia> config.ntrees, config.alpha, config.max_depth
(200, 0.95, nothing)

julia> GaussianModelConfig(; response_offset = 0.0, response_scale = 1.0,
           sigest_transformed = 0.25, lambda = 0.012,
           cutpoints_sha256 = "0"^64, features_sha256 = "f"^64, alpha = 1.5)
ERROR: ArgumentError: alpha must satisfy 0 < alpha < 1, got 1.5
[...]
```
"""
struct GaussianModelConfig <: AbstractModelConfig
    model_id::String
    likelihood::Symbol
    routing::Symbol
    ntrees::Int
    alpha::Float64
    beta::Float64
    k::Float64
    nu::Float64
    calibration_q::Float64
    response_transform::Symbol
    response_offset::Float64
    response_scale::Float64
    sigest_transformed::Float64
    lambda::Float64
    cutpoints::Symbol
    cutpoints_sha256::String
    features_sha256::String
    variable_mass::Symbol
    cutpoint_mass::Symbol
    labelled_rule_multiplicity::Symbol
    min_leaf_n::Int
    max_depth::Union{Nothing, Int}
    forced_terminal_policy::Symbol
    constraint_policy::Symbol
    small_node_n::Int
    small_node_split_factor::Float64
    missing_predictors::Symbol
    categorical_predictors::Symbol
    weights::Symbol
    sparsity::Symbol
    leaf_model::Symbol
    split_prior::AbstractSplitPrior
    weights_sha256::Union{Nothing, String}
    # Superset gap 18: the digest of per-row offsets, or `nothing`.
    offset_sha256::Union{Nothing, String}
    leaf_variance_prior::Symbol
    leaf_variance_shape::Union{Nothing, Float64}
    leaf_variance_scale::Union{Nothing, Float64}

    # The only constructor: an instance cannot exist without passing
    # validation.
    function GaussianModelConfig(;
            response_offset,
            response_scale,
            sigest_transformed,
            lambda,
            cutpoints_sha256,
            features_sha256,
            model_id = "julia_mvp_local_legal_finite_grid",
            likelihood = :gaussian_identity,
            routing = :hard_le_left_gt_right,
            ntrees = 200,
            alpha = 0.95,
            beta = 2.0,
            k = 2.0,
            nu = 3.0,
            calibration_q = 0.9,
            response_transform = :training_range_half_unit,
            cutpoints = :training_midpoints,
            variable_mass = :uniform_eligible_variables,
            cutpoint_mass = :uniform_eligible_cuts,
            labelled_rule_multiplicity = :retain_labelled_rules,
            min_leaf_n = 1,
            max_depth = nothing,
            forced_terminal_policy = :no_legal_rule_or_max_depth,
            constraint_policy = :local_legal_rule_prior,
            small_node_n = 0,
            small_node_split_factor = 1.0,
            missing_predictors = :reject,
            categorical_predictors = :reject,
            weights = :none,
            sparsity = nothing,
            leaf_model = :constant,
            split_prior = UniformSplitPrior(),
            weights_sha256 = nothing,
            offset_sha256 = nothing,
            leaf_variance_prior = :fixed,
            leaf_variance_shape = nothing,
            leaf_variance_scale = nothing,
        )
        ntrees_checked = _check_integer("ntrees", ntrees; min = 1)
        k_checked = _check_positive("k", k)
        # A very large `k` or `ntrees` underflows the leaf variance to zero,
        # which is a degenerate prior and not the model that was asked for.
        leaf_var = 0.25 / (k_checked * k_checked * ntrees_checked)
        (isfinite(leaf_var) && leaf_var > 0) || throw(
            ArgumentError(
                "k and ntrees must give a positive finite leaf variance 0.25 / (k^2 * ntrees), " *
                    "got k = $(repr(k)), ntrees = $(repr(ntrees))"
            )
        )
        nu_checked = _check_positive("nu", nu)
        lambda_checked = _check_positive("lambda", lambda)
        noise_scale = nu_checked * lambda_checked / 2
        (isfinite(noise_scale) && noise_scale > 0) || throw(
            ArgumentError(
                "nu and lambda must give a positive finite noise scale nu * lambda / 2, " *
                    "got nu = $(repr(nu)), lambda = $(repr(lambda))"
            )
        )
        min_leaf_checked = _check_integer("min_leaf_n", min_leaf_n; min = 0)
        max_depth_checked =
            max_depth === nothing ? nothing : _check_integer("max_depth", max_depth; min = 0)
        variable_mass_checked = _model_option(:variable_mass, variable_mass)
        forced_checked = _model_option(:forced_terminal_policy, forced_terminal_policy)
        constraint_checked = _model_option(:constraint_policy, constraint_policy)
        # The contract disallows empty training leaves (AGENTS.md, "MVP
        # contract"); an empty-leaf support policy is a different prior. It
        # exists only under the globally conditioned prior (backlog gap 7, the
        # fixed-depth model): there the rule measure never looks at the
        # training rows, and `min_leaf_n = 0` drops the indicator on the leaf
        # counts, leaving the grid prior itself, normalized for every split
        # weight vector. The pointer-based samplers refuse it (`TreePrior`).
        min_leaf_checked >= 1 || constraint_checked === :globally_conditioned_prior ||
            throw(NotImplementedError("min_leaf_n", repr(min_leaf_n), "integers >= 1"))
        small_n_checked, small_factor_checked = _check_tree_policies(
            constraint_checked,
            forced_checked, variable_mass_checked, small_node_n, small_node_split_factor
        )
        split_prior_checked, sparsity_checked, weights_checked, weights_digest =
            _check_split_and_weights(
            split_prior, sparsity, weights, weights_sha256,
            constraint_checked; min_leaf_n = min_leaf_checked,
            variable_mass = variable_mass_checked, small_node_n = small_n_checked
        )
        _model_option(:likelihood, likelihood) === :gaussian_identity || throw(
            ArgumentError(
                "a GaussianModelConfig has likelihood = :gaussian_identity, got " *
                    "$(repr(likelihood)); a probit model is a ProbitModelConfig and a logit model a " *
                    "LogitModelConfig"
            )
        )
        return new(
            _check_label("model_id", model_id),
            _model_option(:likelihood, likelihood),
            _model_option(:routing, routing),
            ntrees_checked,
            _check_open_unit("alpha", alpha),
            _check_nonnegative("beta", beta),
            k_checked,
            nu_checked,
            _check_open_unit("calibration_q", calibration_q),
            _model_option(:response_transform, response_transform),
            _check_finite("response_offset", response_offset),
            _check_positive("response_scale", response_scale),
            _check_positive("sigest_transformed", sigest_transformed),
            lambda_checked,
            _model_option(:cutpoints, cutpoints),
            _check_sha256_hex("cutpoints_sha256", cutpoints_sha256),
            _check_sha256_hex("features_sha256", features_sha256),
            variable_mass_checked,
            _model_option(:cutpoint_mass, cutpoint_mass),
            _model_option(:labelled_rule_multiplicity, labelled_rule_multiplicity),
            min_leaf_checked,
            max_depth_checked,
            forced_checked,
            constraint_checked,
            small_n_checked,
            small_factor_checked,
            _model_option(:missing_predictors, missing_predictors),
            _model_option(:categorical_predictors, categorical_predictors),
            weights_checked,
            sparsity_checked,
            _model_option(:leaf_model, leaf_model),
            split_prior_checked,
            weights_digest,
            offset_sha256 === nothing ? nothing :
                _check_sha256_hex("offset_sha256", offset_sha256),
            _check_leaf_variance_prior(
                leaf_variance_prior, leaf_variance_shape,
                leaf_variance_scale
            )...,
        )
    end
end


# The leaf-variance prior with its hyperparameters on the transformed scale:
# none for `:fixed`, a positive shape and scale for `:inverse_gamma`. Shared
# by every configuration type.
function _check_leaf_variance_prior(prior, shape, scale)
    checked = _model_option(:leaf_variance_prior, prior)
    if checked === :fixed
        (shape === nothing && scale === nothing) || throw(
            ArgumentError(
                "leaf_variance_shape and leaf_variance_scale must be nothing with " *
                    "leaf_variance_prior = :fixed, got $(repr(shape)) and $(repr(scale))"
            )
        )
        return (checked, nothing, nothing)
    end
    (shape === nothing || scale === nothing) && throw(
        ArgumentError(
            "leaf_variance_prior = :inverse_gamma needs a realized leaf_variance_shape and " *
                "leaf_variance_scale, got $(repr(shape)) and $(repr(scale))"
        )
    )
    return (
        checked, _check_positive("leaf_variance_shape", shape),
        _check_positive("leaf_variance_scale", scale),
    )
end

# The keys of a sampled leaf variance, appended to the canonical string of a
# configuration that has one.
_leaf_variance_entries(c) = (
    "leaf_variance_prior" => c.leaf_variance_prior,
    "leaf_variance_shape" => c.leaf_variance_shape,
    "leaf_variance_scale" => c.leaf_variance_scale,
)

_samples_leaf_variance(c::AbstractModelConfig) = c.leaf_variance_prior !== :fixed

# The split prior, the sparsity flag that follows it, and the weights with
# their digest, checked together. Shared by the Gaussian and probit
# configurations.
function _check_split_and_weights(
        split_prior, sparsity, weights, weights_sha256,
        constraint_policy::Symbol; min_leaf_n::Int = 1,
        variable_mass::Symbol = :uniform_eligible_variables, small_node_n::Int = 0
    )
    split_prior isa AbstractSplitPrior || throw(
        ArgumentError(
            "split_prior must be an AbstractSplitPrior, got $(repr(split_prior))"
        )
    )
    if split_prior isa DirichletSplitPrior
        (split_prior.groups !== nothing && split_prior.rho !== nothing) || throw(
            ArgumentError(
                "a DirichletSplitPrior in a model configuration must be realized (groups and " *
                    "rho given), got $(repr(split_prior))"
            )
        )
        # Under the globally conditioned prior the tree prior is normalized
        # by `Z(s)`, the prior probability that every leaf holds `min_leaf_n`
        # rows, which depends on the split weights and is not computable; with
        # `min_leaf_n = 0` (and no small-node factor, and the eligible-variable
        # mass) there is no such indicator and `Z(s) = 1` exactly
        # (design note specs/dirichlet-split-prior, addendum of backlog gap 7).
        exact_grid = constraint_policy === :globally_conditioned_prior && min_leaf_n == 0 &&
            variable_mass === :uniform_eligible_variables && small_node_n == 0
        (constraint_policy === :local_legal_rule_prior || exact_grid) ||
            throw(
            NotImplementedError(
                "split_prior",
                "DirichletSplitPrior with constraint_policy = $(repr(constraint_policy)), " *
                    "min_leaf_n = $min_leaf_n, variable_mass = $(repr(variable_mass)) and " *
                    "small_node_n = $small_node_n (the tree prior's normalizing constant " *
                    "depends on the split probabilities)",
                "DirichletSplitPrior with constraint_policy = :local_legal_rule_prior, or " *
                    "with :globally_conditioned_prior and min_leaf_n = 0"
            )
        )
        # Backlog gap 24: `augment` chooses between the two updates of `s`
        # under the default tree prior. The grid prior's (fixed-depth) update
        # is always bartz's data augmentation, so there is nothing to choose.
        constraint_policy === :globally_conditioned_prior && split_prior.augment &&
            throw(
            ArgumentError(
                "augment = true is not an option of DirichletSplitPrior " *
                    "with constraint_policy = :globally_conditioned_prior (the fixed-depth " *
                    "model), whose update of the split probabilities is always a data " *
                    "augmentation; use DirichletSplitPrior(; augment = false) there"
            )
        )
    end
    expected = split_prior isa DirichletSplitPrior ? :dirichlet : :off
    sparsity_checked = sparsity === nothing ? expected : _model_option(:sparsity, sparsity)
    sparsity_checked === expected || throw(
        ArgumentError(
            "sparsity must be $(repr(expected)) with split_prior = $(repr(split_prior)), got " *
                "$(repr(sparsity))"
        )
    )
    weights_checked = _model_option(:weights, weights)
    digest = if weights_checked === :none
        weights_sha256 === nothing || throw(
            ArgumentError(
                "weights_sha256 must be nothing with weights = :none, got $(repr(weights_sha256))"
            )
        )
        nothing
    else
        _check_sha256_hex("weights_sha256", weights_sha256)
    end
    return (split_prior, sparsity_checked, weights_checked, digest)
end

# Derived prior parameters on the transformed response scale (AGENTS.md,
# "Model, transformation and prior calibration"). `tau^2 = 0.25 / (k^2 m)` is
# the leaf variance; the noise variance is InverseGamma(nu/2, nu*lambda/2)
# with density proportional to v^(-shape-1) * exp(-scale/v).
_leaf_variance(c::GaussianModelConfig) = 0.25 / (c.k * c.k * c.ntrees)
_noise_shape(c::GaussianModelConfig) = c.nu / 2
_noise_scale(c::GaussianModelConfig) = c.nu * c.lambda / 2

"""
    ProbitModelConfig(; offset, cutpoints_sha256, features_sha256, kwargs...)

Immutable, validated description of one realized probit BART posterior
target, the binary counterpart of [`GaussianModelConfig`](@ref): an outcome
`y ∈ {0, 1}` with

```math
P(y_i = 1 \\mid f) = \\Phi(o + f(x_i)), \\qquad f = \\sum_{j=1}^m g(x; T_j, M_j),
```

`Φ` the standard normal distribution function and `o` a fixed offset. It is
sampled through the latent `z_i = o + f(x_i) + ε_i`, `ε_i ~ N(0, 1)`,
`y_i = [z_i > 0]` (Albert and Chib 1993): the latent variance is one and is
not sampled, and nothing is rescaled by the range of the response. Each leaf
value has the prior `N(0, τ²)` on the latent scale with
`τ = 3 / (k * sqrt(ntrees))`, so that the prior of `f` at a point has
standard deviation `3 / k`.

# Arguments

- `offset`: the fixed offset `o`, finite. `offset_source` records how it was
  chosen: `:supplied`, or `:normal_quantile_of_mean`, `Φ⁻¹(mean(y))` on the
  training labels ([`ProbitOutcome`](@ref)).
- `cutpoints_sha256`, `features_sha256`: as in `GaussianModelConfig`.
- `ntrees = 50`, `k = 2.0`, `alpha = 0.95`, `beta = 2.0`, `min_leaf_n = 1`,
  `max_depth = nothing`, `cutpoints`, the tree-prior policies, `model_id`,
  `missing_predictors`, `categorical_predictors`, `split_prior` and
  `sparsity`: as in `GaussianModelConfig`.
- `leaf_scale = :three_over_k_sqrt_ntrees`: the one supported calibration of
  the leaf scale.

- `leaf_variance_prior = :fixed`, `leaf_variance_shape = nothing`,
  `leaf_variance_scale = nothing`: a sampled leaf variance on the latent
  scale, as in `GaussianModelConfig`.

Observation weights are not part of the probit model. The canonical
serialization has the format `bart-probit-model/1`, or
`bart-probit-model/2` (those keys followed by the three of the leaf-variance
prior) with a sampled leaf variance.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> config = ProbitModelConfig(; offset = 0.0, cutpoints_sha256 = "0"^64,
           features_sha256 = "f"^64, ntrees = 4);

julia> config.likelihood, config.offset, BayesianAdditiveRegressionTrees._leaf_variance(config)
(:probit_bernoulli, 0.0, 0.5625)

julia> ProbitModelConfig(; offset = Inf, cutpoints_sha256 = "0"^64, features_sha256 = "f"^64)
ERROR: ArgumentError: offset must be finite, got Inf
[...]
```
"""
struct ProbitModelConfig <: AbstractModelConfig
    model_id::String
    likelihood::Symbol
    routing::Symbol
    ntrees::Int
    alpha::Float64
    beta::Float64
    k::Float64
    leaf_scale::Symbol
    offset::Float64
    offset_source::Symbol
    cutpoints::Symbol
    cutpoints_sha256::String
    features_sha256::String
    variable_mass::Symbol
    cutpoint_mass::Symbol
    labelled_rule_multiplicity::Symbol
    min_leaf_n::Int
    max_depth::Union{Nothing, Int}
    forced_terminal_policy::Symbol
    constraint_policy::Symbol
    small_node_n::Int
    small_node_split_factor::Float64
    missing_predictors::Symbol
    categorical_predictors::Symbol
    sparsity::Symbol
    leaf_model::Symbol
    split_prior::AbstractSplitPrior
    leaf_variance_prior::Symbol
    leaf_variance_shape::Union{Nothing, Float64}
    leaf_variance_scale::Union{Nothing, Float64}

    function ProbitModelConfig(;
            offset, cutpoints_sha256, features_sha256,
            model_id = "julia_probit_local_legal_finite_grid", likelihood = :probit_bernoulli,
            routing = :hard_le_left_gt_right, ntrees = 50, alpha = 0.95, beta = 2.0, k = 2.0,
            leaf_scale = :three_over_k_sqrt_ntrees, offset_source = :supplied,
            cutpoints = :training_midpoints, variable_mass = :uniform_eligible_variables,
            cutpoint_mass = :uniform_eligible_cuts,
            labelled_rule_multiplicity = :retain_labelled_rules, min_leaf_n = 1,
            max_depth = nothing, forced_terminal_policy = :no_legal_rule_or_max_depth,
            constraint_policy = :local_legal_rule_prior, small_node_n = 0,
            small_node_split_factor = 1.0, missing_predictors = :reject,
            categorical_predictors = :reject, sparsity = nothing, leaf_model = :constant,
            split_prior = UniformSplitPrior(), leaf_variance_prior = :fixed,
            leaf_variance_shape = nothing, leaf_variance_scale = nothing
        )
        _model_option(:likelihood, likelihood) === :probit_bernoulli || throw(
            ArgumentError(
                "a ProbitModelConfig has likelihood = :probit_bernoulli, got $(repr(likelihood))"
            )
        )
        ntrees_checked = _check_integer("ntrees", ntrees; min = 1)
        k_checked = _check_positive("k", k)
        leaf_sd = 3 / (k_checked * sqrt(ntrees_checked))
        (isfinite(leaf_sd) && leaf_sd * leaf_sd > 0) || throw(
            ArgumentError(
                "k and ntrees must give a positive finite leaf variance (3 / (k sqrt(ntrees)))^2, " *
                    "got k = $(repr(k)), ntrees = $(repr(ntrees))"
            )
        )
        leaf_scale === :three_over_k_sqrt_ntrees || throw(
            ArgumentError(
                "leaf_scale must be :three_over_k_sqrt_ntrees, got $(repr(leaf_scale))"
            )
        )
        offset_source in (:supplied, :normal_quantile_of_mean) || throw(
            ArgumentError(
                "offset_source must be :supplied or :normal_quantile_of_mean, got " *
                    "$(repr(offset_source))"
            )
        )
        min_leaf_checked = _check_integer("min_leaf_n", min_leaf_n; min = 0)
        min_leaf_checked >= 1 ||
            throw(NotImplementedError("min_leaf_n", repr(min_leaf_n), "integers >= 1"))
        max_depth_checked =
            max_depth === nothing ? nothing : _check_integer("max_depth", max_depth; min = 0)
        variable_mass_checked = _model_option(:variable_mass, variable_mass)
        forced_checked = _model_option(:forced_terminal_policy, forced_terminal_policy)
        constraint_checked = _model_option(:constraint_policy, constraint_policy)
        small_n_checked, small_factor_checked = _check_tree_policies(
            constraint_checked,
            forced_checked, variable_mass_checked, small_node_n, small_node_split_factor
        )
        split_checked, sparsity_checked, _, _ = _check_split_and_weights(
            split_prior,
            sparsity, :none, nothing, constraint_checked
        )
        return new(
            _check_label("model_id", model_id), :probit_bernoulli,
            _model_option(:routing, routing), ntrees_checked, _check_open_unit("alpha", alpha),
            _check_nonnegative("beta", beta), k_checked, leaf_scale,
            _check_finite("offset", offset), offset_source, _model_option(:cutpoints, cutpoints),
            _check_sha256_hex("cutpoints_sha256", cutpoints_sha256),
            _check_sha256_hex("features_sha256", features_sha256), variable_mass_checked,
            _model_option(:cutpoint_mass, cutpoint_mass),
            _model_option(:labelled_rule_multiplicity, labelled_rule_multiplicity),
            min_leaf_checked, max_depth_checked, forced_checked, constraint_checked,
            small_n_checked, small_factor_checked,
            _model_option(:missing_predictors, missing_predictors),
            _model_option(:categorical_predictors, categorical_predictors), sparsity_checked,
            _model_option(:leaf_model, leaf_model), split_checked,
            _check_leaf_variance_prior(
                leaf_variance_prior, leaf_variance_shape,
                leaf_variance_scale
            )...
        )
    end
end

# The leaf variance on the latent scale, (3 / (k sqrt(m)))^2.
_leaf_variance(c::ProbitModelConfig) = (3 / (c.k * sqrt(c.ntrees)))^2

# ─── Transition and schedule ────────────────────────────────────────────────

"""
    TransitionConfig(; seed, initial_sigma2, kwargs...)

Immutable, validated description of one sampler run: the tree kernel, its
proposal weights, the initial state, the schedule and the seed. It runs
nothing; it is the record that [`transition_fingerprint`](@ref) hashes.

`seed` and `initial_sigma2` have no default: a run is identified only once
both are declared. Every option accepts only the value listed; a value planned
for a later milestone raises `NotImplementedError` and any other value raises
`ArgumentError`.

# Arguments

- `seed`: integer in `0:typemax(UInt64)`.
- `initial_sigma2`: positive initial noise variance on the transformed
  response scale.
- `grow_weight = 0.5`, `prune_weight = 0.5`: positive weights of the grow and
  prune proposals, stored as given and renormalized over the moves available
  in each state.
- `change_weight = 0.0`, `swap_weight = 0.0`: nonnegative weights of the
  change and swap moves ([`MoveProposal`](@ref)), renormalized with the grow
  and prune weights over the moves available in each state. Zero switches a
  move type off.
- `nburn = 1000`: discarded sweeps, at least 0.
- `nsave = 1000`: retained draws per chain, at least 1.
- `nthin = 1`: after `nburn` sweeps the sampler runs `nthin * nsave` sweeps
  and keeps every `nthin`-th; at least 1.
- `nchains = 1`: number of chains, at least 1.
- `ngfr = 0`: grow-from-root sweeps ([`grow_from_root!`](@ref)) that each
  chain runs before its `nburn` exact sweeps, an approximate warm start; at
  least 0.
- `adaptation`: `:none` when `ngfr = 0` and `:grow_from_root_warm_start`
  otherwise. It follows from `ngfr` and need not be given; a value that
  contradicts `ngfr` raises `ArgumentError`.
- `num_features_subsample = nothing`: the number of predictors each tree of
  a grow-from-root sweep is grown from (see [`grow_from_root!`](@ref)), a
  positive integer, only with `ngfr > 0`. A configuration with one is
  serialized in the format `bart-transition/5`; every other
  one keeps its format and digest.
- `nosplit_penalty = 1.0`: XBART's positive multiplier of the weight of "no
  split" in the grow-from-root sweeps (see [`grow_from_root!`](@ref)), only
  other than one with `ngfr > 0`. A configuration with a value other than
  one is serialized in the format `bart-transition/6` (the keys of format 2,
  then `num_features_subsample`, null when absent, and `nosplit_penalty`
  after `ngfr`); every other one keeps its format and digest, so a
  subsample without a multiplier stays in format 5.
- `row_block = nothing`: the row block of within-chain threading (see
  [`bart`](@ref)), a positive integer, which changes the last bits of the
  leaf statistics of nodes of more rows. A configuration with one is
  serialized with the key `row_block` after `seed` and the suffix
  `+row-block-1` on the format it would have without it (for example
  `bart-transition/1+row-block-1` or `bart-transition/6+row-block-1`);
  every other one keeps its format and digest.
- `sparse_augment = false`: `true` when the run updates the split
  probabilities of a [`DirichletSplitPrior`](@ref) by data augmentation
  (its `augment = true`; set by the fitting functions from the prior). Both
  updates leave the same posterior invariant, so the choice is recorded
  here and not in the model fingerprint. A configuration with it is
  serialized with the key `sparse_augment` last and the suffix
  `+sparse-augment-1` on the format it would have without it (after
  `+row-block-1` when both are set); every other one keeps its format and
  digest.
- `initialization = :root_only`: every chain starts from root-only trees.
  `:supplied_ensemble` (the `initial_trees` of [`bart`](@ref)) starts every
  chain from the trees the caller supplied; `initial_trees_sha256`, the
  SHA-256 of their canonical form, is then required and is `nothing`
  otherwise. A configuration with a supplied ensemble is serialized in the
  format `bart-transition/3`; every other one keeps its format and digest.
  `:resumed` (a run made by [`resume`](@ref)) starts every chain from the
  final state of the corresponding chain of a parent fit; it requires
  `parent_transition_sha256` (the parent's [`transition_fingerprint`](@ref))
  and `initial_state_sha256` (the SHA-256 of the canonical text of the
  starting states, `bart-chain-state/1`) and `ngfr = 0`, and is serialized
  in the format `bart-transition/4`. Both digests are `nothing` with
  any other initialization. `initial_sigma2` is then the starting noise
  variance of the first chain.

Options with one supported value:

- `algorithm = :local_mh_gibbs`
- `unavailable_moves = :renormalize_available`: weights are renormalized over
  available move types, with a self-loop when none is available and no hidden
  redraw.
- `grow_node_selection = :uniform_legal_grow_leaves`
- `prune_node_selection = :uniform_cherry_parents`
- `rule_proposal = :prior_rule_mass`
- `tree_update_order = :fixed_sequential`
- `leaf_update = :conditional_after_structure_attempt`
- `variance_update = :inverse_gamma_after_sweep`
- `save_schedule = :burn_then_thin_times_nsave`

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> transition = TransitionConfig(; seed = 2026112701, initial_sigma2 = 0.0625);

julia> transition.grow_weight, transition.nburn, transition.nsave, transition.nthin
(0.5, 1000, 1000, 1)

julia> TransitionConfig(; seed = 1, initial_sigma2 = 0.0625, swap_weight = 0.1).swap_weight
0.1

julia> TransitionConfig(; seed = 1, initial_sigma2 = 0.0625, swap_weight = -0.1)
ERROR: ArgumentError: swap_weight must be nonnegative, got -0.1
[...]
```
"""
struct TransitionConfig
    algorithm::Symbol
    grow_weight::Float64
    prune_weight::Float64
    change_weight::Float64
    swap_weight::Float64
    unavailable_moves::Symbol
    grow_node_selection::Symbol
    prune_node_selection::Symbol
    rule_proposal::Symbol
    tree_update_order::Symbol
    leaf_update::Symbol
    variance_update::Symbol
    initialization::Symbol
    initial_sigma2::Float64
    adaptation::Symbol
    nburn::Int
    nsave::Int
    nthin::Int
    save_schedule::Symbol
    nchains::Int
    seed::UInt64
    # M10: the number of grow-from-root warm-start sweeps per chain. Written
    # to the canonical string (format 2) only when positive, so every
    # configuration without them keeps format 1 and its digest.
    ngfr::Int
    # Gap 15 of the superset audit: the digest of a supplied starting
    # ensemble (`initialization = :supplied_ensemble`), or `nothing`. Written
    # to the canonical string (format 3) only when set.
    initial_trees_sha256::Union{Nothing, String}
    # Gap 12 (design note plan/resume-from-fit): with `initialization =
    # :resumed`, the parent's transition fingerprint and the digest of the
    # starting states; `nothing` otherwise. Written to the canonical string
    # (format `bart-transition/4`) only when set.
    parent_transition_sha256::Union{Nothing, String}
    initial_state_sha256::Union{Nothing, String}
    # Backlog gap 11: the feature subsample of the grow-from-root sweeps, or
    # `nothing`. Written to the canonical string (format `bart-transition/5`)
    # only when set.
    num_features_subsample::Union{Nothing, Int}
    # Backlog gap 22: XBART's multiplier of the "no split" weight of the
    # grow-from-root sweeps; 1.0 without one. Written to the canonical string
    # (format `bart-transition/6`) only when it is not 1.0.
    nosplit_penalty::Float64
    # Backlog gap 9: the row block of within-chain threading, or `nothing`.
    # Written to the canonical string (format suffix `+row-block-1`) only
    # when set.
    row_block::Union{Nothing, Int}
    # Backlog gap 24: the split probabilities of a Dirichlet split prior are
    # updated by data augmentation. Written to the canonical string (format
    # suffix `+sparse-augment-1`) only when true.
    sparse_augment::Bool

    function TransitionConfig(;
            seed,
            initial_sigma2,
            algorithm = :local_mh_gibbs,
            grow_weight = 0.5,
            prune_weight = 0.5,
            change_weight = 0.0,
            swap_weight = 0.0,
            unavailable_moves = :renormalize_available,
            grow_node_selection = :uniform_legal_grow_leaves,
            prune_node_selection = :uniform_cherry_parents,
            rule_proposal = :prior_rule_mass,
            tree_update_order = :fixed_sequential,
            leaf_update = :conditional_after_structure_attempt,
            variance_update = :inverse_gamma_after_sweep,
            initialization = :root_only,
            adaptation = nothing,
            nburn = 1000,
            nsave = 1000,
            nthin = 1,
            save_schedule = :burn_then_thin_times_nsave,
            nchains = 1,
            ngfr = 0,
            initial_trees_sha256 = nothing,
            parent_transition_sha256 = nothing,
            initial_state_sha256 = nothing,
            num_features_subsample = nothing,
            nosplit_penalty = 1.0,
            row_block = nothing,
            sparse_augment = false,
        )
        ngfr_checked = _check_integer("ngfr", ngfr; min = 0)
        penalty_checked = _check_nosplit_penalty("nosplit_penalty", nosplit_penalty)
        _check_penalty_needs_gfr("nosplit_penalty", penalty_checked, ngfr_checked)
        subsample_checked = num_features_subsample === nothing ? nothing :
            _check_integer(
                "num_features_subsample", num_features_subsample;
                min = 1
            )
        subsample_checked === nothing || ngfr_checked > 0 || throw(
            ArgumentError(
                "num_features_subsample applies to grow-from-root sweeps only and needs " *
                    "ngfr > 0, got num_features_subsample = $subsample_checked with ngfr = 0"
            )
        )
        initialization_checked = _transition_option(:initialization, initialization)
        parent_digest, state_digest = if initialization_checked === :resumed
            (parent_transition_sha256 === nothing || initial_state_sha256 === nothing) &&
                throw(
                ArgumentError(
                    "initialization = :resumed needs " *
                        "parent_transition_sha256 and initial_state_sha256, got " *
                        "$(repr(parent_transition_sha256)) and $(repr(initial_state_sha256))"
                )
            )
            ngfr_checked > 0 && throw(
                ArgumentError(
                    "a resumed run cannot be combined with grow-from-root sweeps, got ngfr = " *
                        "$ngfr_checked"
                )
            )
            (
                _check_sha256_hex("parent_transition_sha256", parent_transition_sha256),
                _check_sha256_hex("initial_state_sha256", initial_state_sha256),
            )
        else
            (parent_transition_sha256 === nothing && initial_state_sha256 === nothing) ||
                throw(
                ArgumentError(
                    "parent_transition_sha256 and initial_state_sha256 " *
                        "must be nothing with initialization = " *
                        "$(repr(initialization_checked)), got " *
                        "$(repr(parent_transition_sha256)) and $(repr(initial_state_sha256))"
                )
            )
            (nothing, nothing)
        end
        trees_digest = if initialization_checked === :supplied_ensemble
            initial_trees_sha256 === nothing && throw(
                ArgumentError(
                    "initialization = :supplied_ensemble needs initial_trees_sha256, got nothing"
                )
            )
            ngfr_checked > 0 && throw(
                ArgumentError(
                    "a supplied starting ensemble cannot be combined with grow-from-root sweeps, " *
                        "got ngfr = $ngfr_checked"
                )
            )
            _check_sha256_hex("initial_trees_sha256", initial_trees_sha256)
        else
            initial_trees_sha256 === nothing || throw(
                ArgumentError(
                    "initial_trees_sha256 must be nothing with initialization = " *
                        "$(repr(initialization_checked)), got $(repr(initial_trees_sha256))"
                )
            )
            nothing
        end
        implied = ngfr_checked > 0 ? :grow_from_root_warm_start : :none
        adaptation_checked = adaptation === nothing ? implied :
            _transition_option(:adaptation, adaptation)
        adaptation_checked === implied || throw(
            ArgumentError(
                "adaptation = $(repr(adaptation_checked)) contradicts ngfr = $ngfr_checked; " *
                    "adaptation is :grow_from_root_warm_start exactly when ngfr > 0"
            )
        )
        change_checked = _check_nonnegative("change_weight", change_weight)
        swap_checked = _check_nonnegative("swap_weight", swap_weight)
        nsave_checked = _check_integer("nsave", nsave; min = 1)
        nthin_checked = _check_integer("nthin", nthin; min = 1)
        _, overflowed = Base.Checked.mul_with_overflow(nsave_checked, nthin_checked)
        overflowed && throw(
            ArgumentError(
                "nthin * nsave must not overflow Int, got nthin = $(repr(nthin)), nsave = $(repr(nsave))"
            )
        )
        return new(
            _transition_option(:algorithm, algorithm),
            _check_positive("grow_weight", grow_weight),
            _check_positive("prune_weight", prune_weight),
            change_checked,
            swap_checked,
            _transition_option(:unavailable_moves, unavailable_moves),
            _transition_option(:grow_node_selection, grow_node_selection),
            _transition_option(:prune_node_selection, prune_node_selection),
            _transition_option(:rule_proposal, rule_proposal),
            _transition_option(:tree_update_order, tree_update_order),
            _transition_option(:leaf_update, leaf_update),
            _transition_option(:variance_update, variance_update),
            initialization_checked,
            _check_positive("initial_sigma2", initial_sigma2),
            adaptation_checked,
            _check_integer("nburn", nburn; min = 0),
            nsave_checked,
            nthin_checked,
            _transition_option(:save_schedule, save_schedule),
            _check_integer("nchains", nchains; min = 1),
            _check_seed("seed", seed),
            ngfr_checked,
            trees_digest,
            parent_digest,
            state_digest,
            subsample_checked,
            penalty_checked,
            row_block === nothing ? nothing : _check_integer("row_block", row_block; min = 1),
            sparse_augment isa Bool ? sparse_augment : throw(
                    ArgumentError(
                        "sparse_augment must be true or false, got $(repr(sparse_augment))"
                    )
                ),
        )
    end
end

# ─── Canonical serialization ────────────────────────────────────────────────
# One line of JSON with a fixed key order and no whitespace, written by hand
# so that the bytes do not depend on a JSON package, on `hash`, on `repr` of a
# struct or on field layout. The leading "format" entry versions the layout:
# any change to keys, order or number formatting must bump it.

const _MODEL_FORMAT = "bart-gaussian-model/2"
# Models with a split prior other than the uniform one or with observation
# weights: the keys of format 2 followed by those of the new options. Every
# other model keeps format 2 and its digest.
const _MODEL_FORMAT_V3 = "bart-gaussian-model/3"
# Models with per-row offsets (superset gap 18), a sampled leaf variance
# (backlog gap 1) or both: the keys of format 3 followed by `offset_sha256`
# and the three keys of the leaf-variance prior, all always present (null, or
# `fixed` with null hyperparameters, for the option not in use). Every model
# with neither keeps its format and digest. (The two features were developed
# apart, each with its own `/4`; they were merged into this one layout before
# any release.)
const _MODEL_FORMAT_V4 = "bart-gaussian-model/4"
const _PROBIT_FORMAT = "bart-probit-model/1"
# Backlog gap 1: a probit or logit model with a sampled leaf variance: the keys
# of format 1 followed by those of the leaf-variance prior. Every model with a
# fixed leaf variance keeps its format and its digest. (Per-row offsets are
# refused for binary outcomes, so these formats carry no offset key.)
const _PROBIT_FORMAT_V2 = "bart-probit-model/2"
const _TRANSITION_FORMAT = "bart-transition/1"
# Runs with grow-from-root warm-start sweeps (M10): the keys of format 1 with
# `ngfr` after `adaptation`. Every other run keeps format 1 and its digest.
const _TRANSITION_FORMAT_V2 = "bart-transition/2"
# Runs from a supplied starting ensemble: the keys of format 2 (with `ngfr`,
# which is then zero) and `initial_trees_sha256` after `initialization`.
const _TRANSITION_FORMAT_V3 = "bart-transition/3"
# Runs resumed from a fit (gap 12, `resume`): the keys of format 2 (with
# `ngfr`, which is then zero) and `parent_transition_sha256` and
# `initial_state_sha256` after `initialization`.
const _TRANSITION_FORMAT_V4 = "bart-transition/4"
# Runs whose grow-from-root sweeps subsample the predictors (backlog gap 11):
# the keys of format 2 with `num_features_subsample` after `ngfr`.
#
# Formats 3, 4 and 5 never combine, nor do 3, 4 and 6: a subsample and a
# no-split multiplier other than one need `ngfr > 0`, and both a supplied
# ensemble and a resumed run refuse grow-from-root sweeps; a run is resumed or
# starts from a supplied ensemble, not both (one `initialization`). Format 6
# below takes precedence over 5. Each configuration therefore has exactly one
# format, and one without any of these options keeps format 1 or 2 and its
# digest.
const _TRANSITION_FORMAT_V5 = "bart-transition/5"
# Runs whose grow-from-root sweeps weigh "no split" by XBART's multiplier
# (backlog gap 22): the keys of format 2, then `num_features_subsample` (null
# without a subsample) and `nosplit_penalty`, after `ngfr`. A multiplier needs
# `ngfr > 0`, so this format never combines with formats 3 and 4; it replaces
# format 5 when both a subsample and a multiplier are set, and a subsample
# without a multiplier stays in format 5. Every configuration with the
# multiplier at one keeps its format and digest.
const _TRANSITION_FORMAT_V6 = "bart-transition/6"
# Runs with within-chain threading (`row_block`, backlog gap 9): the format
# of the run without it with this suffix, and the key `row_block` last. A
# suffix rather than a version because it combines with every numbered
# format (1 to 6), including a resumed run (4), which inherits its parent's
# block. Each configuration therefore still has one canonical string, and one
# without a block keeps its format and digest.
const _TRANSITION_ROW_BLOCK_SUFFIX = "+row-block-1"
# Runs that update a Dirichlet split prior by the data augmentation of
# Linero (2018, supplement, Algorithm 1) rather than the independence
# Metropolis-Hastings step (`DirichletSplitPrior(; augment = true)`, backlog
# gap 24): the format of the run without it (with the row-block suffix if
# any) with this suffix, and the key `sparse_augment` last. The two updates
# leave the same posterior invariant, so the choice belongs to the
# transition, and the model fingerprint does not see it. Every run without
# it keeps its format and digest.
const _TRANSITION_SPARSE_AUGMENT_SUFFIX = "+sparse-augment-1"

function _write_json_string(io::IO, s::AbstractString)
    print(io, '"')
    for c in s
        if c == '"'
            print(io, "\\\"")
        elseif c == '\\'
            print(io, "\\\\")
        elseif c < ' '
            print(io, "\\u", string(UInt32(c); base = 16, pad = 4))
        else
            print(io, c)
        end
    end
    print(io, '"')
    return nothing
end

_write_json_value(io::IO, x::AbstractString) = _write_json_string(io, x)
_write_json_value(io::IO, x::Symbol) = _write_json_string(io, String(x))
_write_json_value(io::IO, ::Nothing) = (print(io, "null"); nothing)
_write_json_value(io::IO, x::Int) = (print(io, x); nothing)
_write_json_value(io::IO, x::Bool) = (print(io, x ? "true" : "false"); nothing)
function _write_json_value(io::IO, x::Vector{<:Union{Int, Float64}})
    print(io, '[')
    for (i, value) in enumerate(x)
        i > 1 && print(io, ',')
        _write_json_value(io, value)
    end
    print(io, ']')
    return nothing
end
# A 64-bit seed does not fit a JSON number that other languages read as a
# double, so it is written as a decimal string.
_write_json_value(io::IO, x::UInt64) = _write_json_string(io, string(x; base = 10))
# `print(::Float64)` is the shortest decimal that round-trips (Ryu), computed
# in integer arithmetic and so identical on every platform. Validation has
# already excluded NaN, infinities and negative zero.
function _write_json_value(io::IO, x::Float64)
    isfinite(x) || error("non-finite value reached canonical serialization: $x")
    print(io, x)
    return nothing
end

function _canonical_json(entries)
    io = IOBuffer()
    print(io, '{')
    first_entry = true
    for (key, value) in entries
        first_entry || print(io, ',')
        first_entry = false
        _write_json_string(io, key)
        print(io, ':')
        _write_json_value(io, value)
    end
    print(io, '}')
    return String(take!(io))
end

function _canonical_string(c::GaussianModelConfig)
    # Format 4 when the model has per-row offsets or a sampled leaf variance
    # (or both): one layout, so each configuration has one canonical string.
    v4 = c.offset_sha256 !== nothing || _samples_leaf_variance(c)
    v3 = v4 || !(c.split_prior isa UniformSplitPrior) || c.weights !== :none
    entries = (
        "format" => v4 ? _MODEL_FORMAT_V4 : v3 ? _MODEL_FORMAT_V3 : _MODEL_FORMAT,
        "model_id" => c.model_id,
        "likelihood" => c.likelihood,
        "routing" => c.routing,
        "m" => c.ntrees,
        "alpha" => c.alpha,
        "beta" => c.beta,
        "k" => c.k,
        "nu" => c.nu,
        "calibration_q" => c.calibration_q,
        "response_transform" => c.response_transform,
        "response_offset" => c.response_offset,
        "response_scale" => c.response_scale,
        "sigest_transformed" => c.sigest_transformed,
        "lambda" => c.lambda,
        "leaf_variance" => _leaf_variance(c),
        "noise_shape" => _noise_shape(c),
        "noise_scale" => _noise_scale(c),
        "cutpoints" => c.cutpoints,
        "cutpoints_sha256" => c.cutpoints_sha256,
        "features_sha256" => c.features_sha256,
        "variable_mass" => c.variable_mass,
        "cutpoint_mass" => c.cutpoint_mass,
        "labelled_rule_multiplicity" => c.labelled_rule_multiplicity,
        "min_leaf_n" => c.min_leaf_n,
        "max_depth" => c.max_depth,
        "forced_terminal_policy" => c.forced_terminal_policy,
        "constraint_policy" => c.constraint_policy,
        "small_node_n" => c.small_node_n,
        "small_node_split_factor" => c.small_node_split_factor,
        "missing_predictors" => c.missing_predictors,
        "categorical_predictors" => c.categorical_predictors,
        "weights" => c.weights,
        "sparsity" => c.sparsity,
        "leaf_model" => c.leaf_model,
    )
    v3 || return _canonical_json(entries)
    v4 || return _canonical_json(
        (
            entries..., _split_prior_entries(c.split_prior)...,
            "weights_sha256" => c.weights_sha256,
        )
    )
    return _canonical_json(
        (
            entries..., _split_prior_entries(c.split_prior)...,
            "weights_sha256" => c.weights_sha256, "offset_sha256" => c.offset_sha256,
            _leaf_variance_entries(c)...,
        )
    )
end

# The keys that describe a split prior, the same for every prior so that the
# layout is fixed: unused entries are null.
function _split_prior_entries(prior::AbstractSplitPrior)
    fixed = prior isa FixedSplitPrior
    sparse = prior isa DirichletSplitPrior
    return (
        "split_prior" => _split_prior_kind(prior),
        "split_weights" => fixed ? prior.weights : nothing,
        "sparse_a" => sparse ? prior.a : nothing,
        "sparse_b" => sparse ? prior.b : nothing,
        "sparse_rho" => sparse ? prior.rho : nothing,
        "sparse_concentration" => sparse ? prior.concentration : nothing,
        "split_groups" => sparse ? prior.groups : nothing,
    )
end

function _canonical_string(c::ProbitModelConfig)
    sampled = _samples_leaf_variance(c)
    return _canonical_json(
        (
            "format" => sampled ? _PROBIT_FORMAT_V2 : _PROBIT_FORMAT,
            "model_id" => c.model_id,
            "likelihood" => c.likelihood,
            "routing" => c.routing,
            "m" => c.ntrees,
            "alpha" => c.alpha,
            "beta" => c.beta,
            "k" => c.k,
            "leaf_scale" => c.leaf_scale,
            "leaf_variance" => _leaf_variance(c),
            "offset" => c.offset,
            "offset_source" => c.offset_source,
            "cutpoints" => c.cutpoints,
            "cutpoints_sha256" => c.cutpoints_sha256,
            "features_sha256" => c.features_sha256,
            "variable_mass" => c.variable_mass,
            "cutpoint_mass" => c.cutpoint_mass,
            "labelled_rule_multiplicity" => c.labelled_rule_multiplicity,
            "min_leaf_n" => c.min_leaf_n,
            "max_depth" => c.max_depth,
            "forced_terminal_policy" => c.forced_terminal_policy,
            "constraint_policy" => c.constraint_policy,
            "small_node_n" => c.small_node_n,
            "small_node_split_factor" => c.small_node_split_factor,
            "missing_predictors" => c.missing_predictors,
            "categorical_predictors" => c.categorical_predictors,
            "sparsity" => c.sparsity,
            "leaf_model" => c.leaf_model,
            _split_prior_entries(c.split_prior)...,
            (sampled ? _leaf_variance_entries(c) : ())...,
        )
    )
end

function _canonical_string(t::TransitionConfig)
    base = _canonical_entries(t)
    # Within-chain threading (backlog gap 9): the entries of the
    # configuration without it, its format marked, and the block last. The
    # suffix composes with every format above, so each configuration still
    # has one canonical string.
    if t.row_block !== nothing
        format = "format" => last(first(base)) * _TRANSITION_ROW_BLOCK_SUFFIX
        base = (format, Base.tail(base)..., "row_block" => t.row_block)
    end
    # The data augmentation of the Dirichlet split prior (backlog gap 24):
    # likewise a suffix after the row block's, and its key last.
    if t.sparse_augment
        format = "format" => last(first(base)) * _TRANSITION_SPARSE_AUGMENT_SUFFIX
        base = (format, Base.tail(base)..., "sparse_augment" => true)
    end
    return _canonical_json(base)
end

function _canonical_entries(t::TransitionConfig)
    supplied = t.initial_trees_sha256 !== nothing
    resumed = t.parent_transition_sha256 !== nothing
    subsampled = t.num_features_subsample !== nothing
    penalized = t.nosplit_penalty != 1.0
    warm = (t.ngfr > 0 || supplied || resumed) ? ("ngfr" => t.ngfr,) : ()
    subsample = penalized ? (
            "num_features_subsample" => t.num_features_subsample,
            "nosplit_penalty" => t.nosplit_penalty,
        ) :
        subsampled ? ("num_features_subsample" => t.num_features_subsample,) : ()
    start = supplied ? ("initial_trees_sha256" => t.initial_trees_sha256,) :
        resumed ? (
            "parent_transition_sha256" => t.parent_transition_sha256,
            "initial_state_sha256" => t.initial_state_sha256,
        ) : ()
    return (
        (
            "format" => supplied ? _TRANSITION_FORMAT_V3 :
                resumed ? _TRANSITION_FORMAT_V4 :
                penalized ? _TRANSITION_FORMAT_V6 :
                subsampled ? _TRANSITION_FORMAT_V5 :
                t.ngfr > 0 ? _TRANSITION_FORMAT_V2 : _TRANSITION_FORMAT,
            "algorithm" => t.algorithm,
            "grow_weight" => t.grow_weight,
            "prune_weight" => t.prune_weight,
            "change_weight" => t.change_weight,
            "swap_weight" => t.swap_weight,
            "unavailable_moves" => t.unavailable_moves,
            "grow_node_selection" => t.grow_node_selection,
            "prune_node_selection" => t.prune_node_selection,
            "rule_proposal" => t.rule_proposal,
            "tree_update_order" => t.tree_update_order,
            "leaf_update" => t.leaf_update,
            "variance_update" => t.variance_update,
            "initialization" => t.initialization,
            start...,
            "initial_sigma2" => t.initial_sigma2,
            "adaptation" => t.adaptation,
            warm...,
            subsample...,
            "nburn" => t.nburn,
            "nsave" => t.nsave,
            "nthin" => t.nthin,
            "save_schedule" => t.save_schedule,
            "nchains" => t.nchains,
            "seed" => t.seed,
        )
    )
end

"""
    model_fingerprint(config::GaussianModelConfig) -> String
    model_fingerprint(config::ProbitModelConfig) -> String

Return the SHA-256 of the canonical serialization of `config`, as 64 lowercase
hexadecimal characters. Two configurations have the same fingerprint exactly
when every declared field of the posterior target agrees.

The serialization is one line of JSON with a fixed key order and floats in
their shortest round-trip decimal form, so the digest is the same in every
session and on every platform. It takes no [`TransitionConfig`](@ref): the
seed, the initial state, the proposal weights and the run length do not enter.

The fingerprint identifies the configuration as declared. Two declarations of
the same mathematical target (for example the same `lambda` reached from a
different `sigest_transformed` and `calibration_q`) have different
fingerprints.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> config = GaussianModelConfig(; response_offset = 0.0, response_scale = 1.0,
           sigest_transformed = 0.25, lambda = 0.012,
           cutpoints_sha256 = "0"^64, features_sha256 = "f"^64);

julia> model_fingerprint(config)
"ce99ae4d978a7514aba82991212e28d442e60f9c336ee67e42bfde5d0b3d70b1"
```
"""
model_fingerprint(config::AbstractModelConfig) = bytes2hex(sha256(_canonical_string(config)))

"""
    transition_fingerprint(config::TransitionConfig) -> String

Return the SHA-256 of the canonical serialization of `config`, as 64 lowercase
hexadecimal characters. It changes with the kernel, the proposal weights, the
initial state, the schedule, the number of chains and the seed.

The serialization follows the same rules as [`model_fingerprint`](@ref).
Proposal weights enter as given, so `grow_weight = prune_weight = 1` and the
default `0.5` have different fingerprints although they renormalize to the
same kernel.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> transition = TransitionConfig(; seed = 2026112701, initial_sigma2 = 0.0625);

julia> transition_fingerprint(transition)
"9424b95195d9c2ef18d6985049bedc169829d4c410682c14f4626f9cefdcede9"
```
"""
transition_fingerprint(config::TransitionConfig) =
    bytes2hex(sha256(_canonical_string(config)))
