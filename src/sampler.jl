# The Gaussian backfitting sampler: one chain's state, one sweep, and the
# high-level fit.
#
# Written from lab/reviews/bart-review/AGENTS.md, sections "Integrated leaf
# likelihood and conditional draws", "Grow/prune Metropolis-Hastings (MH)"
# (last paragraph) and "Architecture" (`Sampler.jl`). One sweep is, for each
# tree `j` in fixed order:
#
#   1. add the tree's fit back to the cached residual, which becomes the
#      partial residual `r_i = y*_i - sum_{h != j} g_h(x_i)`;
#   2. recompute the sufficient statistics of its leaves from `r`;
#   3. one grow/prune Metropolis-Hastings step on its structure, with the
#      leaf values integrated out (`structure_step!`);
#   4. draw every leaf value from its conditional `N(m_mu, V_mu)`, whatever
#      the outcome of step 3: an acceptance, a rejection and a self-loop are
#      all followed by the draw;
#   5. subtract the new fit from the cached residual.
#
# After the last tree the cached residual is `y* - f` for the *sampled*
# ensemble, and the noise variance is drawn from
# `InverseGamma((nu + n) / 2, (nu lambda + RSS) / 2)` with `RSS = sum(r^2)`.
#
# Everything is on the transformed response scale. Original units appear only
# where draws are stored for the caller (output.jl).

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
        rng === nothing || throw(ArgumentError(
            "supply at most one of seed and rng, got seed = $(repr(seed)) and an rng of " *
            "type $(typeof(rng))"))
        return _check_seed("seed", seed)
    end
    rng === nothing && return rand(default_rng(), UInt64)
    rng isa AbstractRNG || throw(ArgumentError(
        "rng must be an AbstractRNG, got $(repr(rng)) of type $(typeof(rng))"))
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
end

_MoveCounters() = _MoveCounters(0, 0, 0, 0, 0, 0, 0, 0)

const _MOVE_COUNT_NAMES = (:steps, :grow_proposed, :grow_accepted, :prune_proposed,
    :prune_accepted, :no_move, :grow_unavailable, :prune_unavailable)

_snapshot(c::_MoveCounters) = (steps = c.steps, grow_proposed = c.grow_proposed,
    grow_accepted = c.grow_accepted, prune_proposed = c.prune_proposed,
    prune_accepted = c.prune_accepted, no_move = c.no_move,
    grow_unavailable = c.grow_unavailable, prune_unavailable = c.prune_unavailable)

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

# ─── The sampler ────────────────────────────────────────────────────────────

"""
    BARTSampler(X, y; kwargs...)
    BARTSampler(data::BARTData; sigest, kwargs...)

One chain of the Gaussian BART sampler as a mutable object: the ensemble of
trees, the cached residual, the noise variance and the random stream. It is
created at the initial state (every tree a root with value zero) and advanced
by [`sample!`](@ref); it can be advanced again at any time, which continues
the same chain. [`bart`](@ref) runs one sampler per chain and stores draws;
use a sampler directly to embed BART in a larger scheme or to inspect the
state between sweeps.

The model is the one described under [`bart`](@ref), and the keywords that
define it are the same: `ntrees`, `k`, `nu`, `calibration_q`, `alpha`,
`beta`, `min_leaf_n`, `max_depth`, `sigest`, the alternative tree-prior
policies `constraint_policy`, `variable_mass`, `small_node_n` and
`small_node_split_factor` with the label `model_id`, and, for the first method,
`float_type`, `cutpoints`, `response_transform` and `feature_names`, which
are passed to [`BARTData`](@ref). The second method takes prepared data and
then requires `sigest`, in the original units of the response, because a
`BARTData` does not keep the predictor matrix that
[`noise_scale_estimate`](@ref) needs.

# Arguments

- `seed = nothing`, `chain = 1`: the random stream is the deterministic
  stream of chain number `chain` of the run with this seed, the same stream
  [`bart`](@ref) gives that chain. Without a seed one is drawn from the
  default generator and recorded in the field `seed`.
- `rng = nothing`: alternatively an `AbstractRNG` to use as the stream
  itself. It is used in place, not copied. Supplying both `seed` and `rng` is
  an error.
- `grow_weight = 0.5`, `prune_weight = 0.5`: move weights
  ([`GrowPruneProposal`](@ref)).
- `initial_sigma2 = nothing`: initial noise variance on the transformed
  scale; the default is the square of the calibration scale.
- `check_every = 100`: every this many sweeps the cached residual is compared
  with a full recomputation ([`validate_sampler`](@ref) describes the
  tolerance), an error is raised if they disagree, and the cache is replaced
  by the recomputed value so that rounding does not accumulate. `0` disables
  the check.
- `prior_only = false`: with `true` the likelihood is switched off and the
  chain targets the prior: tree structures from the tree prior, leaf values
  from `N(0, tau2)` and the noise variance from its inverse-gamma prior. The
  structure step then accepts on the prior and proposal ratios alone. This
  mode exists to check the prior by simulation.

# Fields

Read these; change the state only through [`sample!`](@ref).

- `data`, `model` (the realized [`GaussianModelConfig`](@ref)), `prior`,
  `proposal`, `tau2` (the leaf variance), `sigest` (original units) and
  `sigest_method` (`:supplied` or a method of
  [`noise_scale_estimate`](@ref)).
- `trees`: one [`TreeState`](@ref) per tree; leaf values are in
  `trees[j].tree.value`.
- `residual`: the cached `y* - f` on the transformed scale.
- `sigma2`: the current noise variance on the transformed scale.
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
mutable struct BARTSampler{T<:AbstractFloat,B<:Unsigned,R<:AbstractRNG}
    const data::BARTData{T,B}
    const model::GaussianModelConfig
    const prior::TreePrior
    const proposal::GrowPruneProposal
    const tau2::T
    const sigest::Float64
    const sigest_method::Symbol
    const prior_only::Bool
    const check_every::Int
    const trees::Vector{TreeState{T}}
    const residual::Vector{T}
    const workspace::ProposalWorkspace{T}
    const scratch::Vector{T}
    const counters::_MoveCounters
    const rng::R
    const seed::Union{Nothing,UInt64}
    const chain::Int
    sigma2::T
    nsweeps::Int
    sweeps_since_check::Int
    # Largest |residual| seen since the last check; part of the tolerance.
    magnitude::T
end

const _DATA_KEYWORDS = (:float_type, :cutpoints, :response_transform, :feature_names)

function _sampler(data::BARTData{T,B}, sigest_value::Float64, sigest_method::Symbol;
    ntrees = 200, k = nothing, nu = 3.0, calibration_q = 0.9, alpha = 0.95, beta = 2.0,
    min_leaf_n = 1, max_depth = nothing, grow_weight = 0.5, prune_weight = 0.5,
    initial_sigma2 = nothing, check_every = 100, prior_only = false, seed = nothing,
    rng = nothing, chain = 1, constraint_policy = :local_legal_rule_prior,
    forced_terminal_policy = nothing, variable_mass = :uniform_eligible_variables,
    small_node_n = 0, small_node_split_factor = 1.0,
    model_id = nothing) where {T,B}
    # The forced-terminal convention follows the constraint policy unless the
    # caller states it, in which case the configuration checks the pair.
    forced = forced_terminal_policy !== nothing ? forced_terminal_policy :
             constraint_policy === :globally_conditioned_prior ?
             :no_grid_rule_or_max_depth : :no_legal_rule_or_max_depth
    label = model_id !== nothing ? (; model_id = model_id) : (;)
    model = gaussian_model_config(data; sigest = sigest_value, ntrees = ntrees, k = k,
        nu = nu, calibration_q = calibration_q, alpha = alpha, beta = beta,
        min_leaf_n = min_leaf_n, max_depth = max_depth,
        constraint_policy = constraint_policy, forced_terminal_policy = forced,
        variable_mass = variable_mass, small_node_n = small_node_n,
        small_node_split_factor = small_node_split_factor, label...)
    prior_only isa Bool || throw(ArgumentError(
        "prior_only must be true or false, got $(repr(prior_only))"))
    check = _check_integer("check_every", check_every; min = 0)
    chain_checked = _check_integer("chain", chain; min = 1)
    proposal = GrowPruneProposal(; grow_weight = grow_weight, prune_weight = prune_weight)
    tau2 = T(_leaf_variance(model))
    (isfinite(tau2) && tau2 > 0) || throw(ArgumentError(
        "k and ntrees must give a positive leaf variance in $T, got k = $(model.k), " *
        "ntrees = $(model.ntrees)"))
    sigma2_start = initial_sigma2 === nothing ? model.sigest_transformed^2 :
                   _check_positive("initial_sigma2", initial_sigma2)
    sigma2 = T(sigma2_start)
    (isfinite(sigma2) && sigma2 > 0) || throw(ArgumentError(
        "the initial noise variance must be positive and finite in $T, got $sigma2_start"))
    stream, realized_seed = if rng === nothing
        s = _resolve_seed(seed, nothing)
        (_chain_rng(s, chain_checked), s)
    else
        seed === nothing || throw(ArgumentError(
            "supply at most one of seed and rng, got seed = $(repr(seed)) and an rng of " *
            "type $(typeof(rng))"))
        rng isa AbstractRNG || throw(ArgumentError(
            "rng must be an AbstractRNG, got $(repr(rng)) of type $(typeof(rng))"))
        (rng, nothing)
    end
    prior = TreePrior(model)
    n = length(data.y)
    trees = [TreeState(data, prior) for _ in 1:model.ntrees]
    return BARTSampler{T,B,typeof(stream)}(data, model, prior, proposal, tau2, sigest_value,
        sigest_method, prior_only, check, trees, copy(data.y), ProposalWorkspace(data),
        zeros(T, n), _MoveCounters(), stream, realized_seed, chain_checked, sigma2, 0, 0,
        maximum(abs, data.y))
end

function BARTSampler(X::AbstractMatrix, y::AbstractVector; sigest = nothing,
    float_type = Float64, cutpoints = nothing, response_transform = nothing,
    feature_names = nothing, kwargs...)
    data = BARTData(X, y; float_type = float_type, cutpoints = cutpoints,
        response_transform = response_transform, feature_names = feature_names)
    sigest_value, sigest_method = _resolve_sigest(X, y, sigest)
    return _sampler(data, sigest_value, sigest_method; kwargs...)
end

function BARTSampler(data::BARTData; sigest = nothing, kwargs...)
    sigest === nothing && throw(ArgumentError(
        "sigest must be supplied, in original response units, when a sampler is built " *
        "from a BARTData, which does not keep the predictor matrix; got sigest = nothing"))
    for key in keys(kwargs)
        key in _DATA_KEYWORDS && throw(ArgumentError(
            "$key belongs to the construction of the BARTData and cannot be passed with " *
            "one, got $key = $(repr(kwargs[key]))"))
    end
    return _sampler(data, _check_positive("sigest", sigest), :supplied; kwargs...)
end

BARTSampler(X, y; kwargs...) = throw(ArgumentError(
    "X must be an AbstractMatrix (rows are observations) and y an AbstractVector, got " *
    "$(typeof(X)) and $(typeof(y))"))

function Base.show(io::IO, sampler::BARTSampler{T}) where {T}
    n, p = size(sampler.data.bins)
    print(io, "BARTSampler{", T, "}(", n, " observations, ", p, " predictors, ",
        length(sampler.trees), " trees, ", sampler.nsweeps, " sweeps, sigma2 = ",
        round(Float64(sampler.sigma2); sigdigits = 4),
        sampler.prior_only ? ", prior only)" : ")")
    return nothing
end

# ─── One sweep ──────────────────────────────────────────────────────────────

# Step 1 and 2 for one tree: add its fit back to `r` and refresh the cached
# statistics of its leaves from the result.
function _restore_fit!(r::Vector{T}, state::TreeState{T}) where {T}
    tree = state.tree
    for node in _node_ids(tree)
        (tree.used[node] && _is_leaf(tree, node)) || continue
        value = tree.value[node]
        rows = _node_rows(state, node)
        for i in rows
            r[i] += value
        end
        state.stats[node] = _leaf_sufficient_stats(r, rows)
    end
    return nothing
end

# Step 3: the structure update. With the likelihood switched off the
# acceptance uses the prior and proposal terms of the trace only.
function _structure_update!(rng::AbstractRNG, state::TreeState{T},
    workspace::ProposalWorkspace{T}, data::BARTData{T}, prior::TreePrior,
    proposal::GrowPruneProposal, r::Vector{T}, v::T, tau2::T, prior_only::Bool) where {T}
    prior_only || return structure_step!(rng, state, workspace, data, prior, proposal, r, v,
        tau2)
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
function _draw_leaves!(rng::AbstractRNG, r::Vector{T}, state::TreeState{T}, v::T, tau2::T,
    prior_only::Bool) where {T}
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

@noinline _throw_sigma2(draw, T) = throw(NumericalStateError(
    "the noise variance draw $draw is not a positive finite number in $T"))

# The noise-variance update from the residual of the sampled ensemble.
function _draw_sigma2!(sampler::BARTSampler{T}) where {T}
    r = sampler.residual
    rss = 0.0
    largest = zero(T)
    for x in r
        rss += Float64(x)^2
        largest = max(largest, abs(x))
    end
    sampler.magnitude = max(sampler.magnitude, largest)
    model = sampler.model
    draw = sampler.prior_only ?
           draw_noise_variance(sampler.rng, model.nu, model.lambda, 0, 0.0) :
           draw_noise_variance(sampler.rng, model.nu, model.lambda, length(r), rss)
    sigma2 = T(draw)
    (isfinite(sigma2) && sigma2 > 0) || _throw_sigma2(draw, T)
    sampler.sigma2 = sigma2
    return sigma2
end

function _sweep!(sampler::BARTSampler{T}) where {T}
    r = sampler.residual
    v = sampler.sigma2
    tau2 = sampler.tau2
    rng = sampler.rng
    for state in sampler.trees
        _restore_fit!(r, state)
        trace, accepted = _structure_update!(rng, state, sampler.workspace, sampler.data,
            sampler.prior, sampler.proposal, r, v, tau2, sampler.prior_only)
        _record!(sampler.counters, trace, accepted)
        _draw_leaves!(rng, r, state, v, tau2, sampler.prior_only)
    end
    _draw_sigma2!(sampler)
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

@noinline _throw_residual_cache(deviation, tolerance, row, nsweeps) = throw(NumericalStateError(
    "the cached residual differs from y* minus the sum of the tree fits by $deviation at " *
    "row $row after $nsweeps sweeps; the tolerance is $tolerance"))

# Compare the cache with a full recomputation. Every sweep performs
# `2 * ntrees` additions on each cached entry, each with a relative rounding
# error of at most `eps / 2` of a quantity no larger than `magnitude`, so
# `eps * (2 * ntrees * sweeps + 8) * magnitude` bounds what rounding alone can
# produce since the cache was last exact; `magnitude` is the largest absolute
# response plus the largest absolute residual seen in that time plus the sum
# over trees of the largest absolute leaf value. A wrong update (a leaf value
# applied to the wrong rows, a fit added twice) is of the size of a leaf
# value, far above it.
function _check_residual!(sampler::BARTSampler{T}, refresh::Bool) where {T}
    f = _ensemble_fit!(sampler.scratch, sampler.trees)
    y = sampler.data.y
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
    magnitude = maximum(abs, y) + sampler.magnitude + leaf_magnitude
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
- the cached residual against `y* - f`, with `f` the sum over trees of the
  leaf value of each row's leaf. The largest absolute difference must not
  exceed `eps(T) * (2 * ntrees * s + 8) * M`, where `s` is the number of
  sweeps since the cache was last recomputed and `M` is the largest absolute
  transformed response, plus the largest absolute residual seen since then,
  plus the sum over trees of the largest absolute leaf value. That bounds
  what the rounding of `2 * ntrees` additions per sweep can produce; a wrong
  update is of the size of a leaf value.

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
2. one grow or prune Metropolis-Hastings step is made on its structure
   ([`structure_step!`](@ref)), with the leaf values integrated out;
3. every leaf value is drawn from its conditional normal distribution
   ([`draw_leaf_mean`](@ref)), after an accepted move, a rejected move and a
   step with no available move alike;
4. the new fit is subtracted from the cached residual.

Then the noise variance is drawn from its inverse-gamma conditional given
the residual sum of squares of the sampled ensemble
([`draw_noise_variance`](@ref)).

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
    for _ in 1:count
        _sweep!(sampler)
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
- `grow_proposed`, `grow_accepted`, `prune_proposed`, `prune_accepted`.
- `no_move`: steps in which neither move was available (the root had no
  legal rule), which are self-loops and not rejections.
- `grow_unavailable`, `prune_unavailable`: steps that started from a tree
  with no growable leaf, or with no prunable node. In such a step the other
  move type, if it exists, is proposed with probability one.

`steps == grow_proposed + prune_proposed + no_move` always holds.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.0:0.1:1.9), 20, 1);

julia> sampler = sample!(BARTSampler(X, sin.(3 .* vec(X)); ntrees = 5, seed = 1), 40);

julia> counts = move_counts(sampler);

julia> counts.steps, counts.steps == counts.grow_proposed + counts.prune_proposed + counts.no_move
(200, true)
```
"""
move_counts(sampler::BARTSampler) = _snapshot(sampler.counters)
