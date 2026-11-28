# Configuration types and fingerprints.
#
# Two separate identities (lab/reviews/bart-review/AGENTS.md, "Mission"):
# the model fingerprint identifies the posterior target, the transition
# fingerprint identifies the sampler and its schedule. Changing a prior, the
# tree support, the cutpoint measure, routing, preprocessing or the likelihood
# changes the target. Changing the proposal mix, the initial state, the seed
# or the run length does not.
#
# The fields cover `canonical_gaussian_template` and
# `canonical_transition_template` in
# lab/reviews/bart-review/benchmark-kit/benchmark-spec.json;
# test/test_benchmark_kit.jl checks that no template field is left unmapped.

# ─── Supported and planned option values ────────────────────────────────────
# First tuple: implemented. Second tuple: named by the roadmap, not
# implemented, rejected with `NotImplementedError`.

const _MODEL_OPTIONS = (
    likelihood = ((:gaussian_identity,), (:probit_bernoulli, :logit_bernoulli)),
    routing = ((:hard_le_left_gt_right,), (:soft,)),
    # The three kinds a `ResponseTransform` records and the two cutpoint
    # sources a `BARTData` records (data.jl).
    response_transform = ((:training_range_half_unit, :constant_response_unit_scale,
            :supplied_affine), ()),
    cutpoints = ((:training_midpoints, :supplied_grid), (:equally_spaced,)),
    variable_mass = ((:uniform_eligible_variables, :uniform_all_variables),
        (:fixed_eligible_weights, :explicit_profile)),
    cutpoint_mass = ((:uniform_eligible_cuts,), (:explicit_profile,)),
    labelled_rule_multiplicity = ((:retain_labelled_rules,), ()),
    forced_terminal_policy = ((:no_legal_rule_or_max_depth, :no_grid_rule_or_max_depth), ()),
    constraint_policy = ((:local_legal_rule_prior, :globally_conditioned_prior),
        (:proposal_only_constraints,)),
    missing_predictors = ((:reject,), (:explicit_missing_level, :missing_in_attributes)),
    categorical_predictors = ((:reject,), (:one_hot_train_fitted, :subset_rules)),
    weights = ((:none,), (:observation_weights,)),
    sparsity = ((:off,), (:dirichlet,)),
    leaf_model = ((:constant,), (:linear_basis,)),
)

const _TRANSITION_OPTIONS = (
    algorithm = ((:local_mh_gibbs,),
        (:particle_gibbs, :grow_from_root_approximate, :greedy_model_averaging)),
    unavailable_moves = ((:renormalize_available,), (:retain_as_self_loop,)),
    grow_node_selection = ((:uniform_legal_grow_leaves,), ()),
    prune_node_selection = ((:uniform_cherry_parents,), ()),
    rule_proposal = ((:prior_rule_mass,), ()),
    tree_update_order = ((:fixed_sequential,), ()),
    leaf_update = ((:conditional_after_structure_attempt,), ()),
    variance_update = ((:inverse_gamma_after_sweep,), (:fixed_variance,)),
    initialization = ((:root_only,), ()),
    adaptation = ((:none,), (:grow_from_root_warm_start,)),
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
function _check_tree_policies(constraint_policy::Symbol, forced_terminal_policy::Symbol,
    variable_mass::Symbol, small_node_n, small_node_split_factor)
    expected = constraint_policy === :globally_conditioned_prior ?
               :no_grid_rule_or_max_depth : :no_legal_rule_or_max_depth
    forced_terminal_policy === expected || throw(ArgumentError(
        "forced_terminal_policy must be $(repr(expected)) with constraint_policy = " *
        "$(repr(constraint_policy)), got $(repr(forced_terminal_policy))"))
    conditioned = constraint_policy === :globally_conditioned_prior
    (variable_mass === :uniform_all_variables && !conditioned) && throw(ArgumentError(
        "variable_mass = :uniform_all_variables requires constraint_policy = " *
        ":globally_conditioned_prior, got constraint_policy = $(repr(constraint_policy))"))
    small_n = _check_integer("small_node_n", small_node_n; min = 0)
    factor = _check_positive("small_node_split_factor", small_node_split_factor)
    factor <= 1 || throw(ArgumentError(
        "small_node_split_factor must satisfy 0 < factor <= 1, got " *
        "$(repr(small_node_split_factor))"))
    (small_n > 0 && !conditioned) && throw(ArgumentError(
        "small_node_n > 0 requires constraint_policy = :globally_conditioned_prior, got " *
        "small_node_n = $(repr(small_node_n)) with constraint_policy = " *
        "$(repr(constraint_policy))"))
    (small_n > 0) == (factor < 1) || throw(ArgumentError(
        "small_node_n and small_node_split_factor must be given together (a positive " *
        "small_node_n with a factor below one) or both left at their defaults, got " *
        "small_node_n = $(repr(small_node_n)) and small_node_split_factor = " *
        "$(repr(small_node_split_factor))"))
    return (small_n, factor)
end

# ─── Model target ───────────────────────────────────────────────────────────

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
  leaves) is not implemented.
- `max_depth = nothing`: `nothing` for no limit, or an integer `D >= 0` at
  which nodes are forced terminal. The root has depth 0.

Options recording how the data were prepared:

- `response_transform = :training_range_half_unit`: the training range of the
  response mapped to `[-0.5, 0.5]`. Also `:constant_response_unit_scale` (the
  fallback for a constant response) and `:supplied_affine` (a transform
  chosen by the caller); see [`ResponseTransform`](@ref).
- `cutpoints = :training_midpoints`: midpoints of adjacent sorted distinct
  training values. Also `:supplied_grid` for grids chosen by the caller; see
  [`BARTData`](@ref).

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
- `missing_predictors = :reject`
- `categorical_predictors = :reject`
- `weights = :none`
- `sparsity = :off`
- `leaf_model = :constant`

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
struct GaussianModelConfig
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
    max_depth::Union{Nothing,Int}
    forced_terminal_policy::Symbol
    constraint_policy::Symbol
    small_node_n::Int
    small_node_split_factor::Float64
    missing_predictors::Symbol
    categorical_predictors::Symbol
    weights::Symbol
    sparsity::Symbol
    leaf_model::Symbol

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
        sparsity = :off,
        leaf_model = :constant,
    )
        ntrees_checked = _check_integer("ntrees", ntrees; min = 1)
        k_checked = _check_positive("k", k)
        # A very large `k` or `ntrees` underflows the leaf variance to zero,
        # which is a degenerate prior and not the model that was asked for.
        leaf_var = 0.25 / (k_checked * k_checked * ntrees_checked)
        (isfinite(leaf_var) && leaf_var > 0) || throw(ArgumentError(
            "k and ntrees must give a positive finite leaf variance 0.25 / (k^2 * ntrees), " *
            "got k = $(repr(k)), ntrees = $(repr(ntrees))"))
        nu_checked = _check_positive("nu", nu)
        lambda_checked = _check_positive("lambda", lambda)
        noise_scale = nu_checked * lambda_checked / 2
        (isfinite(noise_scale) && noise_scale > 0) || throw(ArgumentError(
            "nu and lambda must give a positive finite noise scale nu * lambda / 2, " *
            "got nu = $(repr(nu)), lambda = $(repr(lambda))"))
        min_leaf_checked = _check_integer("min_leaf_n", min_leaf_n; min = 0)
        # The contract disallows empty training leaves (AGENTS.md, "MVP
        # contract"); an empty-leaf support policy is a different prior.
        min_leaf_checked >= 1 ||
            throw(NotImplementedError("min_leaf_n", repr(min_leaf_n), "integers >= 1"))
        max_depth_checked =
            max_depth === nothing ? nothing : _check_integer("max_depth", max_depth; min = 0)
        variable_mass_checked = _model_option(:variable_mass, variable_mass)
        forced_checked = _model_option(:forced_terminal_policy, forced_terminal_policy)
        constraint_checked = _model_option(:constraint_policy, constraint_policy)
        small_n_checked, small_factor_checked = _check_tree_policies(constraint_checked,
            forced_checked, variable_mass_checked, small_node_n, small_node_split_factor)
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
            _model_option(:weights, weights),
            _model_option(:sparsity, sparsity),
            _model_option(:leaf_model, leaf_model),
        )
    end
end

# Derived prior parameters on the transformed response scale (AGENTS.md,
# "Model, transformation and prior calibration"). `tau^2 = 0.25 / (k^2 m)` is
# the leaf variance; the noise variance is InverseGamma(nu/2, nu*lambda/2)
# with density proportional to v^(-shape-1) * exp(-scale/v).
_leaf_variance(c::GaussianModelConfig) = 0.25 / (c.k * c.k * c.ntrees)
_noise_shape(c::GaussianModelConfig) = c.nu / 2
_noise_scale(c::GaussianModelConfig) = c.nu * c.lambda / 2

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
- `change_weight = 0.0`, `swap_weight = 0.0`: must be zero; change and swap
  moves are not implemented.
- `nburn = 1000`: discarded sweeps, at least 0.
- `nsave = 1000`: retained draws per chain, at least 1.
- `nthin = 1`: after `nburn` sweeps the sampler runs `nthin * nsave` sweeps
  and keeps every `nthin`-th; at least 1.
- `nchains = 1`: number of chains, at least 1.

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
- `initialization = :root_only`
- `adaptation = :none`
- `save_schedule = :burn_then_thin_times_nsave`

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> transition = TransitionConfig(; seed = 2026112701, initial_sigma2 = 0.0625);

julia> transition.grow_weight, transition.nburn, transition.nsave, transition.nthin
(0.5, 1000, 1000, 1)

julia> TransitionConfig(; seed = 1, initial_sigma2 = 0.0625, swap_weight = 0.1)
ERROR: NotImplementedError: swap_weight = 0.1 is not implemented; supported: 0.0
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
        adaptation = :none,
        nburn = 1000,
        nsave = 1000,
        nthin = 1,
        save_schedule = :burn_then_thin_times_nsave,
        nchains = 1,
    )
        change_checked = _check_nonnegative("change_weight", change_weight)
        swap_checked = _check_nonnegative("swap_weight", swap_weight)
        # AGENTS.md, "Grow/prune Metropolis-Hastings": the first kernel is
        # grow/prune only.
        change_checked == 0 ||
            throw(NotImplementedError("change_weight", repr(change_weight), "0.0"))
        swap_checked == 0 ||
            throw(NotImplementedError("swap_weight", repr(swap_weight), "0.0"))
        nsave_checked = _check_integer("nsave", nsave; min = 1)
        nthin_checked = _check_integer("nthin", nthin; min = 1)
        _, overflowed = Base.Checked.mul_with_overflow(nsave_checked, nthin_checked)
        overflowed && throw(ArgumentError(
            "nthin * nsave must not overflow Int, got nthin = $(repr(nthin)), nsave = $(repr(nsave))"))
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
            _transition_option(:initialization, initialization),
            _check_positive("initial_sigma2", initial_sigma2),
            _transition_option(:adaptation, adaptation),
            _check_integer("nburn", nburn; min = 0),
            nsave_checked,
            nthin_checked,
            _transition_option(:save_schedule, save_schedule),
            _check_integer("nchains", nchains; min = 1),
            _check_seed("seed", seed),
        )
    end
end

# ─── Canonical serialization ────────────────────────────────────────────────
# One line of JSON with a fixed key order and no whitespace, written by hand
# so that the bytes do not depend on a JSON package, on `hash`, on `repr` of a
# struct or on field layout. The leading "format" entry versions the layout:
# any change to keys, order or number formatting must bump it.

const _MODEL_FORMAT = "bart-gaussian-model/2"
const _TRANSITION_FORMAT = "bart-transition/1"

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
    return _canonical_json((
        "format" => _MODEL_FORMAT,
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
    ))
end

function _canonical_string(t::TransitionConfig)
    return _canonical_json((
        "format" => _TRANSITION_FORMAT,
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
        "initial_sigma2" => t.initial_sigma2,
        "adaptation" => t.adaptation,
        "nburn" => t.nburn,
        "nsave" => t.nsave,
        "nthin" => t.nthin,
        "save_schedule" => t.save_schedule,
        "nchains" => t.nchains,
        "seed" => t.seed,
    ))
end

"""
    model_fingerprint(config::GaussianModelConfig) -> String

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
model_fingerprint(config::GaussianModelConfig) = bytes2hex(sha256(_canonical_string(config)))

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
