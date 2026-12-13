# The backfitting sampler: one chain's state, one sweep, and the embedding
# interface.
#
# Written from the review's AGENTS.md, sections "Integrated leaf
# likelihood and conditional draws", "Grow/prune Metropolis-Hastings (MH)"
# (last paragraph) and "Architecture" (`Sampler.jl`). One sweep is:
#
#   0. probit only: draw every latent `z_i` given the current fit
#      (outcomes.jl) and set the working response to `z - offset`;
#   then, for each tree `j` in fixed order:
#   1. add the tree's fit back to the cached residual, which becomes the
#      partial residual `r_i = y*_i - sum_{h != j} g_h(x_i)`;
#   2. recompute the sufficient statistics of its leaves from `r` (with the
#      precision weights, when there are any);
#   3. one Metropolis-Hastings step on its structure (grow, prune, change or
#      swap), with the leaf values integrated out (`structure_step!`);
#   4. draw every leaf value from its conditional `N(m_mu, V_mu)`, whatever
#      the outcome of step 3: an acceptance, a rejection and a self-loop are
#      all followed by the draw;
#   5. subtract the new fit from the cached residual.
#
# After the last tree the cached residual is `y* - f` for the *sampled*
# ensemble. Gaussian: the noise variance is drawn from
# `InverseGamma((nu + n) / 2, (nu lambda + RSS) / 2)` with
# `RSS = sum(w r^2)` (unit weights without weights). Probit: the latent
# variance is one and is not sampled. Then, with a Dirichlet split prior, the
# split probabilities and their concentration are updated given the trees
# (splitupdates.jl). With a sampled leaf variance (`sample_leaf_scale`,
# src/leafscale.jl), it is drawn after the noise variance from its
# inverse-gamma conditional given every leaf value.
#
# Everything is on the transformed response scale (the latent scale for
# probit). Original units appear only where draws are stored for the caller.

# ─── Deterministic per-chain random streams ─────────────────────────────────
# One 64-bit seed determines every chain. SplitMix64 (Steele, Lea and Flood,
# "Fast splittable pseudorandom number generators", OOPSLA 2014; the constants
# are those of the public-domain reference by Vigna) is used as a mixing
# function: the seed is mixed, the chain index is folded in and mixed again,
# and four further outputs fill the 256-bit state of a Xoshiro256++
# generator. Chains therefore start from unrelated states, and the stream of
# chain `c` depends on `(seed, c)` only: not on the number of chains, the
# number of threads or the order in which tasks run.

@inline function _splitmix64(x::UInt64)
    z = x + 0x9e3779b97f4a7c15
    z = (z ⊻ (z >> 30)) * 0xbf58476d1ce4e5b9
    z = (z ⊻ (z >> 27)) * 0x94d049bb133111eb
    return z ⊻ (z >> 31)
end

function _chain_rng(seed::UInt64, chain::Integer)
    chain >= 1 || throw(ArgumentError("chain must be a positive integer, got $(repr(chain))"))
    h = _splitmix64(_splitmix64(seed) ⊻ UInt64(chain))
    s0 = _splitmix64(h)
    s1 = _splitmix64(s0)
    s2 = _splitmix64(s1)
    s3 = _splitmix64(s2)
    # The all-zero state is the one fixed point of the generator.
    (s0 | s1 | s2 | s3) == 0 && (s0 = 0x9e3779b97f4a7c15)
    return Xoshiro(s0, s1, s2, s3)
end

# The seed of a run. `seed` and `rng` are alternatives; with neither, the
# seed is drawn from the task-local default generator, so the run is
# unseeded unless the caller seeded that generator (CLAUDE.md, "Randomness").
# The realized seed is always recorded.
function _resolve_seed(seed, rng)
    if seed !== nothing
        rng === nothing || throw(
            ArgumentError(
                "supply at most one of seed and rng, got seed = $(repr(seed)) and an rng of " *
                    "type $(typeof(rng))"
            )
        )
        return _check_seed("seed", seed)
    end
    rng === nothing && return rand(default_rng(), UInt64)
    rng isa AbstractRNG || throw(
        ArgumentError(
            "rng must be an AbstractRNG, got $(repr(rng)) of type $(typeof(rng))"
        )
    )
    return rand(rng, UInt64)
end

# ─── Move counters ──────────────────────────────────────────────────────────

mutable struct _MoveCounters
    steps::Int
    grow_proposed::Int
    grow_accepted::Int
    prune_proposed::Int
    prune_accepted::Int
    no_move::Int
    grow_unavailable::Int
    prune_unavailable::Int
    change_proposed::Int
    change_accepted::Int
    swap_proposed::Int
    swap_accepted::Int
end

_MoveCounters() = _MoveCounters(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)

const _MOVE_COUNT_NAMES = (
    :steps, :grow_proposed, :grow_accepted, :prune_proposed,
    :prune_accepted, :no_move, :grow_unavailable, :prune_unavailable, :change_proposed,
    :change_accepted, :swap_proposed, :swap_accepted,
)

_snapshot(c::_MoveCounters) = (
    steps = c.steps, grow_proposed = c.grow_proposed,
    grow_accepted = c.grow_accepted, prune_proposed = c.prune_proposed,
    prune_accepted = c.prune_accepted, no_move = c.no_move,
    grow_unavailable = c.grow_unavailable, prune_unavailable = c.prune_unavailable,
    change_proposed = c.change_proposed, change_accepted = c.change_accepted,
    swap_proposed = c.swap_proposed, swap_accepted = c.swap_accepted,
)

@inline function _record!(counters::_MoveCounters, trace::ProposalTrace, accepted::Bool)
    counters.steps += 1
    counters.grow_unavailable += trace.n_grow_from == 0
    counters.prune_unavailable += trace.n_prune_from == 0
    if trace.move === :grow
        counters.grow_proposed += 1
        counters.grow_accepted += accepted
    elseif trace.move === :prune
        counters.prune_proposed += 1
        counters.prune_accepted += accepted
    elseif trace.move === :change
        counters.change_proposed += 1
        counters.change_accepted += accepted
    elseif trace.move === :swap
        counters.swap_proposed += 1
        counters.swap_accepted += accepted
    else
        counters.no_move += 1
    end
    return nothing
end

# ─── Model realization shared by `BARTSampler` and `bart` ───────────────────

const _SIGEST_METHODS = (:supplied, :ols, :sample_sd_no_residual_df, :sample_sd_zero_residual)

# The noise scale in original units and how it was obtained.
function _resolve_sigest(X, y, sigest)
    if sigest === nothing
        estimate = noise_scale_estimate(X, y)
        return (estimate.sigest, estimate.method)
    end
    return (_check_positive("sigest", sigest), :supplied)
end

# ─── Observation weights ────────────────────────────────────────────────────

const _WEIGHT_CONVENTIONS = (:precision, :sd_multiplier)

function _check_weight_convention(convention)
    convention in _WEIGHT_CONVENTIONS || throw(
        ArgumentError(
            "weight_convention must be one of $(_list_options(_WEIGHT_CONVENTIONS)), got " *
                "$(repr(convention))"
        )
    )
    return convention
end

# The precision weights of known observation weights: `w` itself for
# precision weights (variance sigma2 / w) and `1 / w^2` for standard-deviation
# multipliers (standard deviation sigma * w).
function _precision_weights!(dest::Vector{T}, raw::Vector{T}, convention::Symbol) where {T}
    resize!(dest, length(raw))
    for i in eachindex(raw)
        dest[i] = convention === :precision ? raw[i] : inv(raw[i] * raw[i])
        (dest[i] > 0 && isfinite(dest[i])) || throw(
            ArgumentError(
                "the weights must give positive finite precisions, got $(raw[i]) at $i with " *
                    "weight_convention = $(repr(convention))"
            )
        )
    end
    return dest
end

# SHA-256 of the weights as given, written as the shortest round-trip decimal
# of each value converted to Float64, separated by commas.
function _weights_digest(weights::AbstractVector)
    io = IOBuffer()
    for (i, w) in enumerate(weights)
        i > 1 && print(io, ',')
        print(io, Float64(w))
    end
    return bytes2hex(sha256(take!(io)))
end

# ─── The sampler ────────────────────────────────────────────────────────────

"""
    BARTSampler(X, y; kwargs...)
    BARTSampler(data::BARTData; sigest, kwargs...)

One chain of the BART sampler as a mutable object: the ensemble of trees,
the cached residual, the noise variance and the random stream. It is
created at the initial state (every tree a root with value zero) and advanced
by [`sample!`](@ref); it can be advanced again at any time, which continues
the same chain. [`bart`](@ref) runs one sampler per chain and stores draws;
use a sampler directly to embed BART in a larger scheme or to inspect the
state between sweeps.

The model is the one described under [`bart`](@ref), and the keywords that
define it are the same: `outcome`, `ntrees`, `k`, `nu`, `calibration_q`,
`alpha`, `beta`, `min_leaf_n`, `max_depth`, `sigest`, `split_prior`,
`weights` with `weight_convention`, `sample_leaf_scale`, the alternative
tree-prior policies
`constraint_policy`, `variable_mass`, `small_node_n` and
`small_node_split_factor` with the label `model_id`, and, for the first
method, `float_type`, `cutpoints`, `response_transform` and `feature_names`,
which are passed to [`BARTData`](@ref). The second method takes prepared
data and then requires `sigest` for a Gaussian model, in the original units
of the response, because a `BARTData` does not keep the predictor matrix that
[`noise_scale_estimate`](@ref) needs.

# Arguments

- `seed = nothing`, `chain = 1`: the random stream is the deterministic
  stream of chain number `chain` of the run with this seed, the same stream
  [`bart`](@ref) gives that chain. Without a seed one is drawn from the
  default generator and recorded in the field `seed`.
- `rng = nothing`: alternatively an `AbstractRNG` to use as the stream
  itself. It is used in place, not copied. Supplying both `seed` and `rng` is
  an error.
- `grow_weight = 0.5`, `prune_weight = 0.5`, `change_weight = 0.0`,
  `swap_weight = 0.0`: move weights ([`MoveProposal`](@ref)).
- `initial_sigma2 = nothing`: initial noise variance on the transformed
  scale; the default is the square of the calibration scale. Not used by a
  probit model, whose latent variance is one.
- `check_every = 100`: every this many sweeps the cached residual is compared
  with a full recomputation ([`validate_sampler`](@ref) describes the
  tolerance), an error is raised if they disagree, and the cache is replaced
  by the recomputed value so that rounding does not accumulate. `0` disables
  the check.
- `prior_only = false`: with `true` the likelihood is switched off and the
  chain targets the prior: tree structures from the tree prior, leaf values
  from `N(0, tau2)`, the noise variance from its inverse-gamma prior and the
  split probabilities of a Dirichlet split prior from their prior given the
  trees. The structure step then accepts on the prior and proposal ratios
  alone. This mode exists to check the prior by simulation.
- `row_block = nothing`: within-chain threading, as in [`bart`](@ref). With
  `nothing` a sweep runs on one thread. With a positive integer `B` the row
  work of each tree's update is shared among the available threads in blocks
  of `B` rows; the draws depend on `B` but not on the number of threads.

# Embedding

Between calls of [`sample!`](@ref) the data the chain conditions on can be
replaced: [`set_response!`](@ref), [`set_offset!`](@ref),
[`set_weights!`](@ref) and [`set_predictor!`](@ref). [`fitted`](@ref fitted(::BARTSampler)) returns the
current fit of the ensemble at the training rows and `predict(sampler, X)`
at new rows; the trees are `sampler.trees[j].tree`. The `model` record
describes the response, offsets and weights the sampler was created with.

# Fields

Read these; change the state only through [`sample!`](@ref) and the
functions above.

- `data`, `model` (the realized [`GaussianModelConfig`](@ref) or
  [`ProbitModelConfig`](@ref)), `prior`, `proposal`, `tau2` (the leaf
  variance; with `sample_leaf_scale` its current draw), `sigest` (original units; `NaN` for probit) and `sigest_method`
  (`:supplied`, a method of [`noise_scale_estimate`](@ref), or
  `:not_applicable`).
- `trees`: one [`TreeState`](@ref) per tree; leaf values are in
  `trees[j].tree.value`.
- `residual`: the cached `y* - f` on the transformed scale; `target`: the
  working response `y*` (for probit, the latents minus the offsets).
- `sigma2`: the current noise variance on the transformed scale (one for
  probit).
- `split_probabilities`, `concentration`: see [`DirichletSplitPrior`](@ref);
  read them with [`split_state`](@ref).
- `nsweeps`: the number of sweeps performed so far.
- `rng`, `seed`, `chain`.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.0:0.1:1.9), 20, 1);

julia> y = sin.(3 .* vec(X));

julia> sampler = BARTSampler(X, y; ntrees = 5, seed = 1)
BARTSampler{Float64}(20 observations, 1 predictors, 5 trees, 0 sweeps, sigma2 = 0.05245)

julia> sample!(sampler, 10);

julia> sampler.nsweeps, validate_sampler(sampler)
(10, true)

julia> sampler.sigest_method
:ols
```
"""
mutable struct BARTSampler{T <: AbstractFloat, B <: Unsigned, R <: AbstractRNG, M <: AbstractModelConfig}
    # Not `const`: `set_predictor!` installs data with replaced columns, and
    # `set_response!(...; update_scale = true)` a new response transform with
    # the model record carried to it (src/live_updates.jl, backlog gap 16).
    data::BARTData{T, B}
    model::M
    const prior::TreePrior
    const proposal::MoveProposal
    # The leaf variance; it changes only with a sampled leaf scale.
    tau2::T
    const sigest::Float64
    const sigest_method::Symbol
    const prior_only::Bool
    const check_every::Int
    const trees::Vector{TreeState{T}}
    const residual::Vector{T}
    const target::Vector{T}
    # The response in original units (probit: the 0/1 labels as numbers),
    # the labels, and the per-row offsets in original units (empty: none).
    const response::Vector{T}
    const labels::Vector{Bool}
    const offsets::Vector{T}
    # The observation weights as supplied (empty: none); their precisions are
    # in `workspace.weights`.
    const raw_weights::Vector{T}
    const workspace::ProposalWorkspace{T}
    const scratch::Vector{T}
    const counters::_MoveCounters
    const split::_SplitState
    const rng::R
    const seed::Union{Nothing, UInt64}
    const chain::Int
    weight_convention::Symbol
    sigma2::T
    nsweeps::Int
    sweeps_since_check::Int
    # Largest |residual| seen since the last check; part of the tolerance.
    magnitude::T
end

const _DATA_KEYWORDS = (:float_type, :cutpoints, :response_transform, :feature_names)

# The keywords of `_sampler`, which `bart` and `bart_heteroskedastic` forward;
# `test/test_validation.jl` checks the list against the method.
const _SAMPLER_KEYWORDS = (
    :outcome, :labels, :ntrees, :k, :nu, :calibration_q, :alpha,
    :beta, :min_leaf_n, :max_depth, :grow_weight, :prune_weight, :change_weight,
    :swap_weight, :initial_sigma2, :check_every, :prior_only, :seed, :rng, :chain,
    :constraint_policy, :forced_terminal_policy, :variable_mass, :small_node_n,
    :small_node_split_factor, :model_id, :split_prior, :weights, :weight_convention,
    :sample_leaf_scale,
)
# Keywords of `_sampler` that only the package's own entry points pass (the
# offset digest of `bart(...; offset)`, the parent's model of `resume`); never
# forwarded from a caller.
const _INTERNAL_SAMPLER_KEYWORDS = (:offset_sha256, :realized_model)
# Within-chain threading (backlog gap 9): taken by `BARTSampler` and `bart`
# only, which record it; not forwarded by the models built on the sampler.
const _THREADING_SAMPLER_KEYWORDS = (:row_block,)

function _refuse_internal_keywords(kwargs, caller::AbstractString)
    _refuse_dart_omega(kwargs, caller)
    for key in keys(kwargs)
        key === :offset_sha256 && throw(
            ArgumentError(
                "$key is recorded by bart(...; offset) and cannot be passed to $caller, got " *
                    "$key = $(repr(kwargs[key])); use set_offset! on a sampler"
            )
        )
        key in _INTERNAL_SAMPLER_KEYWORDS && throw(
            ArgumentError(
                "$key is internal to resume and cannot be passed to $caller"
            )
        )
    end
    return nothing
end

# Per-row offsets of `bart(...; offset)`, in the float type of the fit.
function _check_offsets(::Type{T}, offset, n::Int, rows::AbstractString = "training row") where {T}
    values = _materialize_vector(T, "offset", offset)
    length(values) == n || throw(
        ArgumentError(
            "offset must have one element per $rows ($n), got length $(length(values))"
        )
    )
    all(isfinite, values) || throw(ArgumentError("offset must be finite"))
    return values
end

function _resolve_stream(seed, rng, chain::Int)
    if rng === nothing
        s = _resolve_seed(seed, nothing)
        return (_chain_rng(s, chain), s)
    end
    seed === nothing || throw(
        ArgumentError(
            "supply at most one of seed and rng, got seed = $(repr(seed)) and an rng of " *
                "type $(typeof(rng))"
        )
    )
    rng isa AbstractRNG || throw(
        ArgumentError(
            "rng must be an AbstractRNG, got $(repr(rng)) of type $(typeof(rng))"
        )
    )
    return (rng, nothing)
end

# Gaussian: the realized model and everything a chain needs.
function _sampler(
        data::BARTData{T, B}, sigest_value::Float64, sigest_method::Symbol;
        outcome::AbstractOutcome = GaussianOutcome(), labels = nothing,
        ntrees = nothing, k = nothing, nu = 3.0, calibration_q = 0.9, alpha = 0.95, beta = 2.0,
        min_leaf_n = 1, max_depth = nothing, grow_weight = 0.5, prune_weight = 0.5,
        change_weight = 0.0, swap_weight = 0.0, initial_sigma2 = nothing, check_every = 100,
        prior_only = false, seed = nothing, rng = nothing, chain = 1,
        constraint_policy = :local_legal_rule_prior, forced_terminal_policy = nothing,
        variable_mass = :uniform_eligible_variables, small_node_n = 0,
        small_node_split_factor = 1.0, model_id = nothing, split_prior = UniformSplitPrior(),
        weights = nothing, weight_convention = :precision, offset_sha256 = nothing,
        sample_leaf_scale = false, row_block = nothing, realized_model = nothing
    ) where {T, B}
    # The forced-terminal convention follows the constraint policy unless the
    # caller states it, in which case the configuration checks the pair.
    forced = forced_terminal_policy !== nothing ? forced_terminal_policy :
        constraint_policy === :globally_conditioned_prior ?
        :no_grid_rule_or_max_depth : :no_legal_rule_or_max_depth
    label = model_id !== nothing ? (; model_id = model_id) : (;)
    tree_policies = (
        alpha = alpha, beta = beta, min_leaf_n = min_leaf_n,
        max_depth = max_depth, constraint_policy = constraint_policy,
        forced_terminal_policy = forced, variable_mass = variable_mass,
        small_node_n = small_node_n, small_node_split_factor = small_node_split_factor,
        split_prior = split_prior,
    )
    n = length(data.y)
    raw = weights === nothing ? T[] : _check_precision_weights(T, weights, n)
    convention = _check_weight_convention(weight_convention)
    model, bits = if outcome isa GaussianOutcome
        labels === nothing || throw(ArgumentError("labels belong to a probit model"))
        weight_fields = weights === nothing ? (;) :
            (weights = convention, weights_sha256 = _weights_digest(weights))
        offset_sha256 === nothing ||
            (weight_fields = (; weight_fields..., offset_sha256 = offset_sha256))
        (
            realized_model !== nothing ? realized_model :
                gaussian_model_config(
                    data; sigest = sigest_value,
                    ntrees = ntrees === nothing ? 200 : ntrees, k = k, nu = nu,
                    calibration_q = calibration_q, tree_policies..., weight_fields..., label...
                ),
            Bool[],
        )
    elseif outcome isa ProbitOutcome
        weights === nothing || throw(
            NotImplementedError(
                "weights", "observation weights " *
                    "with a probit outcome", "weights = nothing with ProbitOutcome"
            )
        )
        initial_sigma2 === nothing || throw(
            ArgumentError(
                "a probit model has latent variance one; initial_sigma2 must not be given, got " *
                    "$(repr(initial_sigma2))"
            )
        )
        bits = _check_binary_labels(labels)
        (
            realized_model !== nothing ? realized_model :
                probit_model_config(
                    data, bits; offset = outcome.offset,
                    ntrees = ntrees === nothing ? 50 : ntrees, k = k === nothing ? 2.0 : k,
                    tree_policies..., label...
                ), bits,
        )
    elseif outcome isa LogitOutcome
        # M8 (src/logit.jl): the precision weights are the Polya-Gamma
        # variables of the augmentation, drawn by the sampler.
        weights === nothing || throw(
            NotImplementedError(
                "weights", "observation weights " *
                    "with a logit outcome", "weights = nothing with LogitOutcome"
            )
        )
        initial_sigma2 === nothing || throw(
            ArgumentError(
                "a logit model has no noise variance; initial_sigma2 must not be given, got " *
                    "$(repr(initial_sigma2))"
            )
        )
        bits = _check_binary_labels(labels)
        (
            realized_model !== nothing ? realized_model :
                logit_model_config(
                    data, bits; offset = outcome.offset,
                    tau_numerator = outcome.tau_numerator,
                    ntrees = ntrees === nothing ? 50 : ntrees, k = k === nothing ? 2.0 : k,
                    tree_policies..., label...
                ), bits,
        )
    else
        throw(
            ArgumentError(
                "outcome must be GaussianOutcome(), ProbitOutcome() or " *
                    "LogitOutcome(), got $(repr(outcome))"
            )
        )
    end
    leaf_prior = _leaf_scale_option("sample_leaf_scale", sample_leaf_scale)
    # `resume` (src/resume.jl) passes the parent's realized model, whose
    # leaf-variance prior is already realized; it must be of the outcome's type.
    if realized_model !== nothing
        leaf_prior === nothing ||
            error("internal: sample_leaf_scale passed with a realized model")
        model === realized_model || error("internal: a realized model was replaced")
        model isa (
            outcome isa GaussianOutcome ? GaussianModelConfig :
                outcome isa ProbitOutcome ? ProbitModelConfig : LogitModelConfig
        ) ||
            error("internal: the realized model does not match the outcome")
    end
    if leaf_prior !== nothing
        shape, scale = _realize_leaf_scale(
            leaf_prior, _leaf_variance(model),
            model isa _BinaryConfig ? 1.0 : model.response_scale
        )
        model = _with_model_fields(
            model; leaf_variance_prior = :inverse_gamma,
            leaf_variance_shape = shape, leaf_variance_scale = scale
        )
    end
    prior_only isa Bool || throw(
        ArgumentError(
            "prior_only must be true or false, got $(repr(prior_only))"
        )
    )
    check = _check_integer("check_every", check_every; min = 0)
    chain_checked = _check_integer("chain", chain; min = 1)
    proposal = MoveProposal(;
        grow_weight = grow_weight, prune_weight = prune_weight,
        change_weight = change_weight, swap_weight = swap_weight
    )
    tau2 = T(_leaf_variance(model))
    (isfinite(tau2) && tau2 > 0) || throw(
        ArgumentError(
            "k and ntrees must give a positive leaf variance in $T, got k = $(model.k), " *
                "ntrees = $(model.ntrees)"
        )
    )
    sigma2_start = if model isa _BinaryConfig
        1.0
    else
        initial_sigma2 === nothing ? model.sigest_transformed^2 :
            _check_positive("initial_sigma2", initial_sigma2)
    end
    sigma2 = T(sigma2_start)
    (isfinite(sigma2) && sigma2 > 0) || throw(
        ArgumentError(
            "the initial noise variance must be positive and finite in $T, got $sigma2_start"
        )
    )
    stream, realized_seed = _resolve_stream(seed, rng, chain_checked)
    p = size(data.bins, 2)
    realized_split = model.split_prior
    split = realized_split isa DirichletSplitPrior ? _SplitState(realized_split, p) :
        _SplitState(p)
    prior = _tree_prior_with(TreePrior(model), realized_split, split)
    trees = [TreeState(data, prior) for _ in 1:model.ntrees]
    workspace = ProposalWorkspace(data)
    block = _check_row_block(row_block)
    block > 0 && (workspace.rowpar = _RowParallel{T}(n, block))
    weight_symbol = weights === nothing ? :none : convention
    weights === nothing || _precision_weights!(workspace.weights, raw, convention)
    # Logit: unit precision weights until the first sweep draws them.
    model isa LogitModelConfig && append!(workspace.weights, ones(T, n))
    response, target = if model isa _BinaryConfig
        # The latents are drawn at the start of the first sweep; until then
        # the working response is zero, the fit of the root-only ensemble.
        (T[b ? one(T) : zero(T) for b in bits], zeros(T, n))
    else
        (T[mean_to_original(data.transform, value) for value in data.y], copy(data.y))
    end
    sampler = BARTSampler{T, B, typeof(stream), typeof(model)}(
        data, model, prior, proposal,
        tau2, model isa _BinaryConfig ? NaN : sigest_value, sigest_method, prior_only,
        check, trees, copy(target), target, response, bits, T[], raw, workspace, zeros(T, n),
        _MoveCounters(), split, stream, realized_seed, chain_checked, weight_symbol, sigma2,
        0, 0, maximum(abs, target; init = zero(T))
    )
    return sampler
end

# A configuration with some fields replaced, through its validating keyword
# constructor (every field of a configuration type is one of its keywords).
function _with_model_fields(model::AbstractModelConfig; overrides...)
    names = fieldnames(typeof(model))
    current = NamedTuple{names}(Tuple(getfield(model, n) for n in names))
    return typeof(model)(; merge(current, NamedTuple(overrides))...)
end

# The hot deck (gap 6) imputes once per chain inside `bart`; a sampler holds
# one chain on complete data, and its live updates (gap 16) refuse missing
# values, so the option is refused by name here rather than left to the
# keyword check.
function _refuse_sampler_hotdeck(kwargs)
    haskey(kwargs, :missing_values) && throw(
        NotImplementedError(
            "missing_values",
            repr(kwargs[:missing_values]) * " in BARTSampler",
            "bart(X, y; missing_values = :hotdeck), or a matrix completed with hotdeck_impute"
        )
    )
    return nothing
end

function BARTSampler(
        X::AbstractMatrix, y::AbstractVector; sigest = nothing,
        outcome::AbstractOutcome = GaussianOutcome(), float_type = Float64, cutpoints = nothing,
        response_transform = nothing, feature_names = nothing, kwargs...
    )
    _refuse_internal_keywords(kwargs, "BARTSampler")
    _refuse_sampler_hotdeck(kwargs)
    if outcome isa _BinaryOutcome
        sigest === nothing || throw(
            ArgumentError(
                "a $(_link_name(outcome)) model has no " *
                    "noise scale; sigest must not be given, got $(repr(sigest))"
            )
        )
        response_transform === nothing || throw(
            ArgumentError(
                "a $(_link_name(outcome)) " *
                    "model has no response transform; got $(repr(response_transform))"
            )
        )
        T = _check_float_type(float_type)
        labels = _check_binary_labels(y)
        data = BARTData(
            X, T[b ? one(T) : zero(T) for b in labels]; float_type = float_type,
            cutpoints = cutpoints, response_transform = ResponseTransform{T}(0, 1),
            feature_names = feature_names
        )
        return _sampler(
            data, NaN, :not_applicable; outcome = outcome, labels = labels,
            kwargs...
        )
    end
    data = BARTData(
        X, y; float_type = float_type, cutpoints = cutpoints,
        response_transform = response_transform, feature_names = feature_names
    )
    sigest_value, sigest_method = _resolve_sigest(X, y, sigest)
    return _sampler(data, sigest_value, sigest_method; kwargs...)
end

function BARTSampler(
        data::BARTData; sigest = nothing,
        outcome::AbstractOutcome = GaussianOutcome(), kwargs...
    )
    _refuse_internal_keywords(kwargs, "BARTSampler")
    _refuse_sampler_hotdeck(kwargs)
    for key in keys(kwargs)
        key in _DATA_KEYWORDS && throw(
            ArgumentError(
                "$key belongs to the construction of the BARTData and cannot be passed with " *
                    "one, got $key = $(repr(kwargs[key]))"
            )
        )
    end
    if outcome isa _BinaryOutcome
        sigest === nothing || throw(
            ArgumentError(
                "a $(_link_name(outcome)) model has no " *
                    "noise scale; sigest must not be given, got $(repr(sigest))"
            )
        )
        rest = Base.structdiff(NamedTuple(kwargs), NamedTuple{(:labels,)})
        return _sampler(
            data, NaN, :not_applicable; outcome = outcome,
            labels = get(kwargs, :labels, data.y), rest...
        )
    end
    sigest === nothing && throw(
        ArgumentError(
            "sigest must be supplied, in original response units, when a sampler is built " *
                "from a BARTData, which does not keep the predictor matrix; got sigest = nothing"
        )
    )
    return _sampler(data, _check_positive("sigest", sigest), :supplied; kwargs...)
end

BARTSampler(X, y; kwargs...) = throw(
    ArgumentError(
        "X must be an AbstractMatrix (rows are observations) and y an AbstractVector, got " *
            "$(typeof(X)) and $(typeof(y))"
    )
)

function Base.show(io::IO, sampler::BARTSampler{T}) where {T}
    n, p = size(sampler.data.bins)
    print(
        io, "BARTSampler{", T, "}(", n, " observations, ", p, " predictors, ",
        length(sampler.trees), " trees, ", sampler.nsweeps, " sweeps"
    )
    if sampler.model isa _BinaryConfig
        print(io, ", ", _link_name(sampler.model))
    else
        print(io, ", sigma2 = ", round(Float64(sampler.sigma2); sigdigits = 4))
    end
    print(io, sampler.prior_only ? ", prior only)" : ")")
    return nothing
end

# A binary model (probit or logit, src/logit.jl): latents, no noise variance.
_is_probit(sampler::BARTSampler) = sampler.model isa _BinaryConfig

# ─── One sweep ──────────────────────────────────────────────────────────────

# Step 1 and 2 for one tree: add its fit back to `r` and refresh the cached
# statistics of its leaves from the result.
function _restore_fit!(r::Vector{T}, state::TreeState{T}, weights::Vector{T}) where {T}
    tree = state.tree
    for node in _node_ids(tree)
        (tree.used[node] && _is_leaf(tree, node)) || continue
        # `r[i] += value` for the leaf's rows and their statistics, in one
        # pass over them.
        state.stats[node] = _shift_stats_of!(
            r, weights, _node_rows(state, node),
            tree.value[node]
        )
    end
    return nothing
end

_restore_fit!(r::Vector{T}, state::TreeState{T}) where {T} = _restore_fit!(r, state, T[])

# Step 3: the structure update. With the likelihood switched off the
# acceptance uses the prior and proposal terms of the trace only.
function _structure_update!(
        rng::AbstractRNG, state::TreeState{T},
        workspace::ProposalWorkspace{T}, data::BARTData{T}, prior::TreePrior,
        proposal::MoveProposal, r::Vector{T}, v::T, tau2::T, prior_only::Bool
    ) where {T}
    prior_only || return structure_step!(
        rng, state, workspace, data, prior, proposal, r, v,
        tau2
    )
    trace = propose!(rng, state, workspace, data, prior, proposal, r, v, tau2)
    trace.move === :none && return (trace, false)
    log_accept = trace.log_prior_ratio + trace.log_q_reverse - trace.log_q_forward
    accepted = log(rand(rng)) < min(0.0, log_accept)
    if accepted
        commit!(state, workspace)
    else
        rollback!(state, workspace)
    end
    return (trace, accepted)
end

# Steps 4 and 5: draw every leaf value from its conditional and subtract the
# new fit. The statistics of every leaf are current for `r` after the
# structure step. Leaves are visited in increasing node id.
function _draw_leaves!(
        rng::AbstractRNG, r::Vector{T}, state::TreeState{T}, v::T, tau2::T,
        prior_only::Bool
    ) where {T}
    tree = state.tree
    for node in _node_ids(tree)
        (tree.used[node] && _is_leaf(tree, node)) || continue
        value = prior_only ? sqrt(tau2) * randn(rng, T) :
            draw_leaf_mean(rng, state.stats[node], v, tau2)
        tree.value[node] = value
        for i in _node_rows(state, node)
            r[i] -= value
        end
    end
    return nothing
end

@noinline _throw_sigma2(draw, T) = throw(
    NumericalStateError(
        "the noise variance draw $draw is not a positive finite number in $T"
    )
)

# The noise-variance update from the residual of the sampled ensemble, with
# the residual sum of squares weighted by the precision weights.
function _draw_sigma2!(sampler::BARTSampler{T}) where {T}
    r = sampler.residual
    w = sampler.workspace.weights
    rss = 0.0
    largest = zero(T)
    if isempty(w)
        for x in r
            rss += Float64(x)^2
            largest = max(largest, abs(x))
        end
    else
        for i in eachindex(r)
            x = r[i]
            rss += Float64(w[i]) * Float64(x)^2
            largest = max(largest, abs(x))
        end
    end
    sampler.magnitude = max(sampler.magnitude, largest)
    _is_probit(sampler) && return sampler.sigma2
    model = sampler.model
    draw = sampler.prior_only ?
        draw_noise_variance(sampler.rng, model.nu, model.lambda, 0, 0.0) :
        draw_noise_variance(sampler.rng, model.nu, model.lambda, length(r), rss)
    sigma2 = T(draw)
    (isfinite(sigma2) && sigma2 > 0) || _throw_sigma2(draw, T)
    sampler.sigma2 = sigma2
    return sigma2
end

@noinline _throw_tau2(draw, T) = throw(
    NumericalStateError(
        "the leaf variance draw $draw is not a positive finite number in $T"
    )
)

# A sampled leaf variance: its inverse-gamma conditional given every leaf
# value of the ensemble (src/leafscale.jl). The same draw with the
# likelihood switched off, since `tau2` sees the leaves only.
function _draw_leaf_variance!(sampler::BARTSampler{T}) where {T}
    model = sampler.model
    _samples_leaf_variance(model) || return sampler.tau2
    count, sumsq = _forest_leaf_sumsq(sampler.trees)
    draw = draw_leaf_variance(
        sampler.rng, model.leaf_variance_shape,
        model.leaf_variance_scale, count, sumsq
    )
    tau2 = T(draw)
    (isfinite(tau2) && tau2 > 0) || _throw_tau2(draw, T)
    sampler.tau2 = tau2
    return tau2
end

# Probit, step 0: draw every latent given the current fit `f = y* - r` and
# set the working response and the residual from it.
function _draw_latents!(sampler::BARTSampler{T}) where {T}
    (_is_probit(sampler) && !sampler.prior_only) || return nothing
    sampler.model isa LogitModelConfig && return _draw_logit_latents!(sampler)
    r = sampler.residual
    target = sampler.target
    labels = sampler.labels
    offsets = sampler.offsets
    o = sampler.model.offset
    rng = sampler.rng
    for i in eachindex(r)
        f = target[i] - r[i]
        shift = isempty(offsets) ? o : o + Float64(offsets[i])
        z = _draw_probit_latent(rng, labels[i], shift + Float64(f))
        target[i] = T(z - shift)
        r[i] = target[i] - f
    end
    return nothing
end

function _sweep!(sampler::BARTSampler{T}) where {T}
    _draw_latents!(sampler)
    r = sampler.residual
    v = sampler.sigma2
    tau2 = sampler.tau2
    rng = sampler.rng
    weights = sampler.workspace.weights
    rowpar = sampler.workspace.rowpar
    for state in sampler.trees
        _restore_fit!(r, state, weights, rowpar)
        trace, accepted = _structure_update!(
            rng, state, sampler.workspace, sampler.data,
            sampler.prior, sampler.proposal, r, v, tau2, sampler.prior_only
        )
        _record!(sampler.counters, trace, accepted)
        _draw_leaves!(rng, r, state, v, tau2, sampler.prior_only, rowpar)
    end
    _draw_sigma2!(sampler)
    _draw_leaf_variance!(sampler)
    workspace = sampler.workspace
    _update_split_state!(
        rng, sampler.split, sampler.trees, sampler.data.bins, sampler.prior,
        workspace.legal_first, workspace.legal_count, workspace.hist
    )
    sampler.nsweeps += 1
    sampler.sweeps_since_check += 1
    if sampler.check_every > 0 && sampler.sweeps_since_check >= sampler.check_every
        _check_residual!(sampler, true)
    end
    return sampler
end

# ─── Residual cache ─────────────────────────────────────────────────────────

# The fit of the ensemble at the training rows, on the transformed scale:
# for each row the leaf values are added in tree order, starting from zero.
# The retained trees are summed in the same order at prediction, so a stored
# fitted draw and its re-prediction agree bit for bit.
function _ensemble_fit!(f::Vector{T}, trees::Vector{TreeState{T}}) where {T}
    fill!(f, zero(T))
    for state in trees
        tree = state.tree
        for node in _node_ids(tree)
            (tree.used[node] && _is_leaf(tree, node)) || continue
            value = tree.value[node]
            for i in _node_rows(state, node)
                f[i] += value
            end
        end
    end
    return f
end

@noinline _throw_residual_cache(deviation, tolerance, row, nsweeps) = throw(
    NumericalStateError(
        "the cached residual differs from y* minus the sum of the tree fits by $deviation at " *
            "row $row after $nsweeps sweeps; the tolerance is $tolerance"
    )
)

# Compare the cache with a full recomputation. Every sweep performs
# `2 * ntrees` additions on each cached entry, each with a relative rounding
# error of at most `eps / 2` of a quantity no larger than `magnitude`, so
# `eps * (2 * ntrees * sweeps + 8) * magnitude` bounds what rounding alone can
# produce since the cache was last exact; `magnitude` is the largest absolute
# working response plus the largest absolute residual seen in that time plus
# the sum over trees of the largest absolute leaf value. A wrong update (a
# leaf value applied to the wrong rows, a fit added twice) is of the size of
# a leaf value, far above it.
function _check_residual!(sampler::BARTSampler{T}, refresh::Bool) where {T}
    f = _ensemble_fit!(sampler.scratch, sampler.trees)
    y = sampler.target
    r = sampler.residual
    leaf_magnitude = zero(T)
    for state in sampler.trees
        tree = state.tree
        largest = zero(T)
        for node in _node_ids(tree)
            (tree.used[node] && _is_leaf(tree, node)) || continue
            largest = max(largest, abs(tree.value[node]))
        end
        leaf_magnitude += largest
    end
    magnitude = maximum(abs, y; init = zero(T)) + sampler.magnitude + leaf_magnitude
    tolerance = eps(T) * (2 * length(sampler.trees) * sampler.sweeps_since_check + 8) *
        magnitude
    worst = zero(T)
    worst_row = 0
    for i in eachindex(r)
        deviation = abs(r[i] - (y[i] - f[i]))
        if !(deviation <= worst)
            worst = deviation
            worst_row = i
        end
    end
    worst <= tolerance || _throw_residual_cache(worst, tolerance, worst_row, sampler.nsweeps)
    if refresh
        largest = zero(T)
        for i in eachindex(r)
            r[i] = y[i] - f[i]
            largest = max(largest, abs(r[i]))
        end
        sampler.sweeps_since_check = 0
        sampler.magnitude = largest
    end
    return worst
end

"""
    validate_sampler(sampler::BARTSampler) -> true

Check the state of `sampler` against slow full recomputations and return
`true`, or raise an error naming the first disagreement. Two things are
checked, and nothing is changed:

- every tree, with [`validate_state`](@ref): the tree invariants, the
  partition of the training rows against a full routing, and the legal-rule
  flags;
- the cached residual against `y* - f`, with `y*` the working response and
  `f` the sum over trees of the leaf value of each row's leaf. The largest
  absolute difference must not exceed `eps(T) * (2 * ntrees * s + 8) * M`,
  where `s` is the number of sweeps since the cache was last recomputed and
  `M` is the largest absolute working response, plus the largest absolute
  residual seen since then, plus the sum over trees of the largest absolute
  leaf value. That bounds what the rounding of `2 * ntrees` additions per
  sweep can produce; a wrong update is of the size of a leaf value.

The second check is also made automatically every `check_every` sweeps while
sampling. The first is far slower than a sweep and is meant for tests.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.0:0.1:1.9), 20, 1);

julia> sampler = BARTSampler(X, sin.(3 .* vec(X)); ntrees = 5, seed = 1);

julia> sample!(sampler, 25);

julia> validate_sampler(sampler)
true

julia> sampler.residual[3] += 0.01;

julia> try validate_sampler(sampler) catch err; err isa Exception end
true
```
"""
function validate_sampler(sampler::BARTSampler)
    for state in sampler.trees
        validate_state(state, sampler.data, sampler.prior)
    end
    _check_residual!(sampler, false)
    return true
end

"""
    sample!(sampler::BARTSampler, nsweeps::Integer) -> sampler

Advance `sampler` by `nsweeps` backfitting sweeps. One sweep updates every
tree once, in fixed order, and then the noise variance:

1. the tree's fit is added back to the cached residual, giving the partial
   residual of that tree;
2. one Metropolis-Hastings step is made on its structure
   ([`structure_step!`](@ref)), with the leaf values integrated out;
3. every leaf value is drawn from its conditional normal distribution
   ([`draw_leaf_mean`](@ref)), after an accepted move, a rejected move and a
   step with no available move alike;
4. the new fit is subtracted from the cached residual.

Then the noise variance is drawn from its inverse-gamma conditional given
the residual sum of squares of the sampled ensemble
([`draw_noise_variance`](@ref)), weighted by the precision weights when
there are any. A probit model first draws its latent variables and has no
noise variance to draw. With `sample_leaf_scale` the leaf variance is drawn
next from its inverse-gamma conditional given every leaf value
([`draw_leaf_variance`](@ref)). With a [`DirichletSplitPrior`](@ref) the split
probabilities and the concentration are updated last.

The sampler keeps no draws; read its fields between calls. Calling
`sample!(sampler, a)` and then `sample!(sampler, b)` leaves exactly the state
that `sample!(sampler, a + b)` would. After the first sweeps have compiled
the code and while no tree outgrows its reserved capacity (63 nodes by
default), a sweep allocates nothing.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.0:0.1:1.9), 20, 1);

julia> y = sin.(3 .* vec(X));

julia> a = sample!(BARTSampler(X, y; ntrees = 5, seed = 1), 30);

julia> b = BARTSampler(X, y; ntrees = 5, seed = 1);

julia> sample!(b, 10); sample!(b, 20);

julia> a.sigma2 == b.sigma2 && a.residual == b.residual
true

julia> sample!(a, -1)
ERROR: ArgumentError: nsweeps must be an integer >= 0, got -1
[...]
```
"""
function sample!(sampler::BARTSampler, nsweeps)
    count = _check_integer("nsweeps", nsweeps; min = 0)
    par = sampler.workspace.rowpar
    if par.block == 0
        for _ in 1:count
            _sweep!(sampler)
        end
    else
        # Within-chain threading: the sweeps share a pool of worker tasks
        # (src/rowthreads.jl), started here unless a chain of `bart` runs one.
        _with_row_pool(par) do
            for _ in 1:count
                _sweep!(sampler)
            end
        end
    end
    return sampler
end

"""
    move_counts(sampler::BARTSampler)
    move_counts(fit::BARTFit)

Return the counts of structure steps by kind as a named tuple. For a sampler
the entries are integers accumulated since it was created; for a fit each
entry is a vector with one element per chain, counted over the sweeps after
burn-in.

- `steps`: structure steps, one per tree per sweep.
- `grow_proposed`, `grow_accepted`, `prune_proposed`, `prune_accepted`,
  `change_proposed`, `change_accepted`, `swap_proposed`, `swap_accepted`.
- `no_move`: steps in which no move was available (the root had no legal
  rule), which are self-loops and not rejections.
- `grow_unavailable`, `prune_unavailable`: steps that started from a tree
  with no growable leaf, or with no prunable node. In such a step the other
  move types, if any exists, are proposed with renormalized probabilities.

`steps == grow_proposed + prune_proposed + change_proposed + swap_proposed +
no_move` always holds.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.0:0.1:1.9), 20, 1);

julia> sampler = sample!(BARTSampler(X, sin.(3 .* vec(X)); ntrees = 5, seed = 1,
           change_weight = 0.2, swap_weight = 0.1), 40);

julia> c = move_counts(sampler);

julia> c.steps, c.steps == c.grow_proposed + c.prune_proposed + c.change_proposed +
           c.swap_proposed + c.no_move
(200, true)
```
"""
move_counts(sampler::BARTSampler) = _snapshot(sampler.counters)

# ─── Embedding ──────────────────────────────────────────────────────────────

# Recompute the working response of a Gaussian sampler from its response and
# offsets, and move the cached residual with it so that the fit is kept.
function _refresh_target!(sampler::BARTSampler{T}) where {T}
    _is_probit(sampler) && return sampler
    transform = sampler.data.transform
    for i in eachindex(sampler.target)
        shifted = isempty(sampler.offsets) ? sampler.response[i] :
            sampler.response[i] - sampler.offsets[i]
        value = transform_response(transform, shifted)
        isfinite(value) || throw(
            ArgumentError(
                "the working response is not finite at $i: response $(sampler.response[i])"
            )
        )
        sampler.residual[i] += value - sampler.target[i]
        sampler.target[i] = value
    end
    sampler.magnitude = max(sampler.magnitude, maximum(abs, sampler.residual; init = zero(T)))
    return sampler
end

"""
    set_response!(sampler::BARTSampler, y; update_scale = false) -> sampler

Replace the training response of `sampler` between sweeps, keeping the trees,
leaf values and noise variance. For a Gaussian model `y` is in the original
units and is mapped by the sampler's frozen response transform (its scale
and offset were fixed from the response the sampler was created with); for
a probit model `y` holds 0/1 labels and the latents are drawn from them at
the next sweep. Use it when BART is one block of a larger Gibbs sampler and
the response it sees changes, for example a latent quantity drawn by the
other blocks.

The calibration of the priors (the response transform, `lambda`) and the
`model` record are not changed.

With `update_scale = true` (Gaussian only, dbarts' `setResponse`) the
response transform is refitted to `y` minus the offsets by the rule of
[`BARTData`](@ref) (the range mapped to `[-0.5, 0.5]`); the noise variance
and the scale of its prior (`lambda`) are held fixed in original units, so
their transformed values change by the squared ratio of the old and new
scales; the leaf values and the leaf prior stay on the transformed scale, so
the fit in original units is mapped affinely, `c' + (s'/s)(f - c)`. The
`model` record then describes the new transform. This makes the prior depend
on the response and is meant for burn-in. A sampler built with a supplied
`response_transform` refuses it.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.0:0.1:1.9), 20, 1);

julia> sampler = sample!(BARTSampler(X, sin.(3 .* vec(X)); ntrees = 5, seed = 1), 5);

julia> before = fitted(sampler);

julia> set_response!(sampler, cos.(3 .* vec(X)));

julia> fitted(sampler) ≈ before     # the fit is kept until the next sweep
true

julia> sample!(sampler, 5); validate_sampler(sampler)
true
```
"""
function set_response!(
        sampler::BARTSampler{T}, y::AbstractVector;
        update_scale = false
    ) where {T}
    n = length(sampler.target)
    length(y) == n || throw(
        ArgumentError(
            "y must have one element per training row ($n), got length $(length(y))"
        )
    )
    update_scale isa Bool || throw(
        ArgumentError(
            "update_scale must be true or false, got $(repr(update_scale))"
        )
    )
    update_scale && return _rescale_response!(
        sampler, _materialize_vector(T, "y", y),
        copy(sampler.offsets)
    )
    if _is_probit(sampler)
        bits = _check_binary_labels(y)
        copyto!(sampler.labels, bits)
        for i in 1:n
            sampler.response[i] = bits[i] ? one(T) : zero(T)
        end
        return sampler
    end
    copyto!(sampler.response, _materialize_vector(T, "y", y))
    return _refresh_target!(sampler)
end

"""
    set_offset!(sampler::BARTSampler, offset; update_scale = false) -> sampler

Set known per-row offsets, in the original units of the response, between
sweeps: the model becomes `y_i = offset_i + c + s f(x_i) + ε_i` for a
Gaussian model and `P(y_i = 1) = Φ(o + offset_i + f(x_i))` for a probit
model, where the trees fit what the offsets leave. `offset` is a vector with
one finite value per training row, a number (used for every row), or
`nothing` to remove the offsets. The trees and leaf values are kept, and so
is the response transform: the fit of the trees at a zero offset does not
change. With `update_scale = true` (Gaussian only; dbarts'
`setOffset(updateScale = TRUE)`) the response transform is refitted to the
response minus the new offsets, as [`set_response!`](@ref) describes; it is
meant for burn-in.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.0:0.1:1.9), 20, 1);

julia> sampler = BARTSampler(X, sin.(3 .* vec(X)) .+ 1.0; ntrees = 5, seed = 1);

julia> set_offset!(sampler, fill(1.0, 20));

julia> sample!(sampler, 10); validate_sampler(sampler)
true
```
"""
function set_offset!(sampler::BARTSampler{T}, offset; update_scale = false) where {T}
    n = length(sampler.target)
    update_scale isa Bool || throw(
        ArgumentError(
            "update_scale must be true or false, got $(repr(update_scale))"
        )
    )
    values = if offset === nothing
        T[]
    else
        v = offset isa Real && !(offset isa Bool) ? fill(offset, n) : offset
        v isa AbstractVector || throw(
            ArgumentError(
                "offset must be a vector, a number or nothing, got $(typeof(offset))"
            )
        )
        values = _materialize_vector(T, "offset", v)
        length(values) == n || throw(
            ArgumentError(
                "offset must have one element per training row ($n), got length " *
                    "$(length(values))"
            )
        )
        all(isfinite, values) || throw(ArgumentError("offset must be finite"))
        values
    end
    update_scale && return _rescale_response!(sampler, copy(sampler.response), values)
    if isempty(values)
        empty!(sampler.offsets)
    else
        resize!(sampler.offsets, n)
        copyto!(sampler.offsets, values)
    end
    return _refresh_target!(sampler)
end

"""
    set_weights!(sampler::BARTSampler, weights; weight_convention = nothing) -> sampler

Replace the known observation weights of a Gaussian sampler between sweeps:
`weights` has one positive finite value per training row, or is `nothing`
for none. `weight_convention` is `:precision` (observation `i` has noise
variance `σ² / weights[i]`) or `:sd_multiplier` (standard deviation
`σ weights[i]`); by default the sampler's current convention, or
`:precision` if it has none. The leaf statistics are recomputed from the new
weights at the next sweep. They are precision weights, not frequency
weights, as described under [`bart`](@ref).

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.0:0.1:1.9), 20, 1);

julia> sampler = BARTSampler(X, sin.(3 .* vec(X)); ntrees = 5, seed = 1);

julia> set_weights!(sampler, fill(2.0, 20); weight_convention = :sd_multiplier);

julia> sampler.weight_convention, sampler.workspace.weights[1]
(:sd_multiplier, 0.25)
```
"""
function set_weights!(sampler::BARTSampler{T}, weights; weight_convention = nothing) where {T}
    _is_probit(sampler) && throw(
        NotImplementedError(
            "weights",
            "observation weights with a $(_link_name(sampler.model)) outcome",
            "weights = nothing with a binary outcome"
        )
    )
    if weights === nothing
        empty!(sampler.raw_weights)
        empty!(sampler.workspace.weights)
        sampler.weight_convention = :none
        return sampler
    end
    convention = weight_convention !== nothing ? _check_weight_convention(weight_convention) :
        sampler.weight_convention === :none ? :precision : sampler.weight_convention
    raw = _check_precision_weights(T, weights, length(sampler.target))
    _precision_weights!(sampler.workspace.weights, raw, convention)
    resize!(sampler.raw_weights, length(raw))
    copyto!(sampler.raw_weights, raw)
    sampler.weight_convention = convention
    return sampler
end

"""
    fitted(sampler::BARTSampler) -> Vector

Return the current fit of the tree ensemble at the training rows. For a
Gaussian model it is `c + s f(x_i)`, in the original units of the response
and without the offsets of [`set_offset!`](@ref); for a probit model it is
`f(x_i)` on the latent scale, without the probit offset and the per-row
offsets. It is a function of the current state only (the last sweep's
draw), not a posterior mean.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.0:0.1:1.9), 20, 1);

julia> sampler = sample!(BARTSampler(X, sin.(3 .* vec(X)); ntrees = 5, seed = 1), 10);

julia> length(fitted(sampler))
20
```
"""
function fitted(sampler::BARTSampler{T}) where {T}
    f = _ensemble_fit!(similar(sampler.target), sampler.trees)
    _is_probit(sampler) && return f
    transform = sampler.data.transform
    return T[mean_to_original(transform, value) for value in f]
end

"""
    predict(sampler::BARTSampler, Xnew) -> Vector

Return the current fit of the tree ensemble at the rows of `Xnew`, on the
scale of [`fitted`](@ref fitted(::BARTSampler)): `c + s f(x)` for a Gaussian
model, `f(x)` for a probit model. `Xnew` is binned on the frozen grids of the
sampler's data.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.0:0.1:1.9), 20, 1);

julia> sampler = sample!(BARTSampler(X, sin.(3 .* vec(X)); ntrees = 5, seed = 1), 10);

julia> predict(sampler, X) ≈ fitted(sampler)
true
```
"""
function predict(sampler::BARTSampler{T}, Xnew::AbstractMatrix) where {T}
    bins = bin_predictors(sampler.data, Xnew)
    out = Vector{T}(undef, size(bins, 1))
    probit = _is_probit(sampler)
    for i in axes(bins, 1)
        g = zero(T)
        for state in sampler.trees
            g += state.tree.value[leaf_node(state.tree, bins, i)]
        end
        out[i] = probit ? g : mean_to_original(sampler.data.transform, g)
    end
    return out
end

"""
    split_state(sampler::BARTSampler) -> (; probabilities, concentration, groups,
                                           accepted, proposed)

Return the current state of the split prior of `sampler`: under a
[`DirichletSplitPrior`](@ref), the group probabilities `s` (a copy; one per
group), the concentration `α`, the group of each predictor, and the number
of accepted and proposed updates of `s`. Under a deterministic split prior
the probabilities are the normalized weights of the predictors, the
concentration is `NaN` and the counts are zero.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = hcat(collect(0.0:0.1:1.9), ones(20), collect(1:20));

julia> sampler = BARTSampler(X, sin.(3 .* X[:, 1]); ntrees = 5, seed = 1,
           split_prior = DirichletSplitPrior());

julia> sample!(sampler, 20);

julia> state = split_state(sampler);

julia> length(state.probabilities), sum(state.probabilities) ≈ 1, state.concentration > 0
(3, true, true)
```
"""
function split_state(sampler::BARTSampler)
    split = sampler.split
    if split.dirichlet
        return (
            probabilities = exp.(split.log_s), concentration = split.concentration,
            groups = copy(split.group), accepted = split.accepted, proposed = split.proposed,
        )
    end
    p = size(sampler.data.bins, 2)
    lw = sampler.prior.log_weights
    weights = lw === nothing ? fill(1.0 / p, p) : exp.(lw .- maximum(lw))
    return (
        probabilities = weights ./ sum(weights), concentration = NaN,
        groups = collect(1:p), accepted = 0, proposed = 0,
    )
end
