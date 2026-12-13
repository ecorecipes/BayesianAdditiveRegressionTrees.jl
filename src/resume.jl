# Resuming the chains of a fit (gap 12 of the feature-superset audit,
# design note plan/open-items; StochTree's `previous_model_json`). Own design,
# recorded in design note plan/resume-from-fit; no engine's code was read.
# Provenance record: design note provenance/resume-from-fit.
#
# A resumed run is a new run with its own seed (definition (b) of the design
# page): every chain starts at the final state the parent fit recorded for it
# (`BARTFit.final_state`: trees and leaf values, the noise variance, the leaf
# variance and the state of a Dirichlet split prior, which is the whole state
# of the Markov chain) and runs the parent's transition kernel. It is a
# continuation in law, not a replay of the parent's random numbers.

# Keywords of `bart` that define the model, the data or the kernel: the
# parent's, never changed by `resume`.
const _RESUME_INHERITED = (
    :ntrees, :k, :nu, :calibration_q, :alpha, :beta, :min_leaf_n,
    :max_depth, :constraint_policy, :forced_terminal_policy, :variable_mass, :small_node_n,
    :small_node_split_factor, :model_id, :split_prior, :weights, :weight_convention,
    :sample_leaf_scale, :sigest, :float_type, :cutpoints, :response_transform,
    :feature_names, :preprocessing, :outcome, :offset, :nchains, :grow_weight,
    :prune_weight, :change_weight, :swap_weight, :initial_sigma2, :row_block, :missing_values,
)
# Keywords of `bart` that would replace the state being resumed.
const _RESUME_REFUSED = (
    :ngfr, :keep_gfr, :num_features_subsample, :nosplit_penalty,
    :initial_trees,
)
const _RESUME_KEYWORDS = (
    :nsave, :nburn, :nthin, :seed, :rng, :retain, :probes,
    :keep_burnin, :check_every,
)

"""
    resume(fit::BARTFit; nsave, nburn = 0, nthin, seed = nothing, rng = nothing,
           retain = fit.retain, probes, keep_burnin = false, check_every = 100) -> BARTFit

Continue the chains of `fit` (StochTree's `previous_model_json`): a new run
whose chain `c` starts at the state in which chain `c` of `fit` stopped (its
trees and leaf values, its noise variance, its leaf variance under
`sample_leaf_scale`, and the split probabilities and concentration of a
[`DirichletSplitPrior`](@ref)) and runs the same transition kernel on the
same model and data. `fit` may have been loaded with [`load_fit`](@ref); it
may itself be a resumed fit. A fit loaded from a record older than fit
format 5 holds no final state and is refused.

The resumed run is a new run with its own seed, not a replay of the
parent's random numbers: its draws are draws of the same Markov chain from
the same point, but they do not equal the corresponding sweeps of one
longer run. As for [`bart`](@ref), it is unseeded unless given `seed` (an
integer in `0:typemax(UInt64)`) or `rng`; a seed equal to the parent's is
refused, since chain `c` would then reuse the random numbers that produced
its starting state. Its `transition` records `initialization = :resumed`,
the parent's transition fingerprint (`parent_transition_sha256`) and the
digest of the starting states (`initial_state_sha256`); its model, and so
its model fingerprint, is the parent's.

# Arguments

- `nsave = fit.transition.nsave`, `nthin = fit.transition.nthin`: as in
  [`bart`](@ref).
- `nburn = 0`: sweeps discarded before the first saved one; the parent has
  already done the warm-up.
- `seed`, `rng`: the seed of the resumed run, as in [`bart`](@ref).
- `retain = fit.retain`, `probes`: what is kept of each draw, as in
  [`bart`](@ref); `probes` defaults to the parent's probes when `retain`
  contains `:probes`.
- `keep_burnin = false`: keep the draws of the `nburn` sweeps
  ([`warmup_draws`](@ref)).
- `check_every = 100`: as in [`BARTSampler`](@ref).

Everything else is the parent's and cannot be passed: the data, the outcome,
the priors, weights and offsets, `ntrees`, `nchains` and the move weights.
`ngfr`, `keep_gfr`, `num_features_subsample`, `nosplit_penalty` and
`initial_trees` are refused, since they would replace the state being resumed. A parent made
with grow-from-root sweeps (with or without a feature subsample) resumes like
any other: its sweeps are over, and the resumed run continues its exact
kernel, with `ngfr = 0` and no subsample in its transition.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.0:0.05:1.95), 40, 1);

julia> fit = bart(X, sin.(3 .* vec(X)); ntrees = 10, nburn = 50, nsave = 20, seed = 1);

julia> more = resume(fit; nsave = 30, seed = 2);

julia> size(sigma(more)), more.transition.initialization
((30, 1), :resumed)

julia> more.transition.parent_transition_sha256 == fit.transition_fingerprint
true

julia> more.model_fingerprint == fit.model_fingerprint
true
```
"""
function resume(
        fit::BARTFit; nsave = fit.transition.nsave, nburn = 0,
        nthin = fit.transition.nthin, seed = nothing, rng = nothing, retain = fit.retain,
        probes = missing, keep_burnin = false, check_every = 100, kwargs...
    )
    for key in keys(kwargs)
        value = repr(kwargs[key])
        key in _RESUME_REFUSED && throw(
            ArgumentError(
                "$key cannot be passed to resume, got $key = $value: a resumed chain starts " *
                    "from the final state of its parent's chain, which grow-from-root sweeps or a " *
                    "supplied ensemble would replace"
            )
        )
        key in _RESUME_INHERITED && throw(
            ArgumentError(
                "$key is fixed by the fit being resumed and cannot be passed to resume, got " *
                    "$key = $value: the model, the data and the transition kernel of a resumed " *
                    "run are its parent's"
            )
        )
        throw(
            ArgumentError(
                "resume does not take the keyword $key, got $key = $value; " *
                    "it takes $(join(_RESUME_KEYWORDS, ", "))"
            )
        )
    end
    states = fit.final_state
    states === nothing && throw(
        ArgumentError(
            "this fit holds no final chain state, so its chains cannot be resumed: it was " *
                "loaded from a record older than fit format 5 (refit it with this version of the " *
                "package), or it is the inner fit of bart_aft, whose chains also impute the " *
                "censored responses"
        )
    )
    keep_burnin isa Bool || throw(
        ArgumentError(
            "keep_burnin must be true or false, got $(repr(keep_burnin))"
        )
    )
    probe_value = probes === missing ?
        (
            (
                retain === :probes || (
                    retain isa Union{Tuple, AbstractVector} &&
                    :probes in retain
                )
            ) ? fit.probes : nothing
        ) :
        probes
    retained = _check_retain(retain, probe_value)
    fit.offset !== nothing && :probes in retained && throw(
        ArgumentError(
            "offset cannot be combined with retain = :probes, whose rows have no offset; " *
                "use predict(fit, probes; offset) instead"
        )
    )
    parent = fit.transition
    # Validate the schedule before any sampler is built.
    TransitionConfig(;
        seed = 0, initial_sigma2 = 1.0, nburn = nburn, nsave = nsave,
        nthin = nthin
    )
    realized_seed = _resolve_seed(seed, rng)
    realized_seed == parent.seed && throw(
        ArgumentError(
            "the seed of a resumed run must differ from its parent's, got $realized_seed for " *
                "both: chain c would reuse the random numbers that produced its starting state"
        )
    )
    samplers = _resume_samplers(fit, realized_seed, check_every)
    transition = TransitionConfig(;
        seed = realized_seed,
        initial_sigma2 = Float64(samplers[1].sigma2), grow_weight = parent.grow_weight,
        prune_weight = parent.prune_weight, change_weight = parent.change_weight,
        swap_weight = parent.swap_weight, nburn = nburn, nsave = nsave, nthin = nthin,
        nchains = parent.nchains, ngfr = 0, initialization = :resumed,
        parent_transition_sha256 = fit.transition_fingerprint,
        initial_state_sha256 = _chain_states_digest(states), row_block = parent.row_block,
        sparse_augment = parent.sparse_augment
    )
    offsets = fit.offset === nothing ? nothing : copy(fit.offset)
    # A fit with the hot deck (gap 6): each chain keeps its own imputation,
    # of the training rows and of the fit's own probes.
    chain_probes = probes === missing && probe_value !== nothing ? _chain_probes(fit) : nothing
    return _run_and_assemble(
        fit.data, fit.model, transition, samplers, retained,
        probe_value, false, keep_burnin, offsets, copy(fit.y), fit.sigest,
        fit.sigest_method, fit.weights !== nothing; imputation = fit.imputation,
        chain_probes = chain_probes
    )
end

resume(fit::_SavableFit; kwargs...) = throw(
    NotImplementedError(
        "resume",
        "a $(nameof(typeof(fit)))", "a BARTFit made by bart; the other fit types do not " *
            "record the final state of their chains"
    )
)

resume(fit; kwargs...) = throw(
    ArgumentError(
        "resume continues the chains of a fit, got a value of type $(typeof(fit))"
    )
)

# One sampler per chain of `fit`, each at the final state of that chain, with
# the random stream of chain `c` of the run with `seed`.
function _resume_samplers(fit::BARTFit{T}, seed::UInt64, check_every) where {T}
    model = fit.model
    states = fit.final_state
    parent = fit.transition
    length(states) == parent.nchains || _throw_corrupt(
        "the fit records $(length(states)) final chain states for $(parent.nchains) chains"
    )
    outcome = model isa GaussianModelConfig ? GaussianOutcome() :
        model isa ProbitModelConfig ? ProbitOutcome() :
        model isa LogitModelConfig ? LogitOutcome() :
        throw(
            ArgumentError(
                "resume needs a fit of bart, got a model of type " *
                "$(typeof(model))"
            )
        )
    labels = model isa _BinaryConfig ? Bool[v == one(T) for v in fit.data.y] : nothing
    samplers = map(1:parent.nchains) do chain
        _sampler(
            _chain_data(fit, chain), fit.sigest, fit.sigest_method; outcome = outcome,
            labels = labels, grow_weight = parent.grow_weight,
            prune_weight = parent.prune_weight, change_weight = parent.change_weight,
            swap_weight = parent.swap_weight, weights = fit.weights,
            weight_convention = fit.weights === nothing ? :precision : fit.weight_convention,
            check_every = check_every, seed = seed, chain = chain, realized_model = model,
            row_block = parent.row_block
        )
    end
    fit.offset === nothing ||
        foreach(sampler -> _attach_offsets!(sampler, fit.y, fit.offset), samplers)
    for (sampler, state) in zip(samplers, states)
        _restore_state!(sampler, state)
    end
    return samplers
end

# Put a fresh sampler at a recorded chain state: the split-prior state first
# (the tree prior reads its weights), then the trees (checked as a supplied
# starting ensemble is, and the cached residual recomputed from them), then
# the variances.
function _restore_state!(sampler::BARTSampler{T}, state::_ChainState{T}) where {T}
    (isfinite(state.sigma2) && state.sigma2 > 0) ||
        _throw_corrupt("a final noise variance is $(state.sigma2)")
    (isfinite(state.tau2) && state.tau2 > 0) ||
        _throw_corrupt("a final leaf variance is $(state.tau2)")
    _samples_leaf_variance(sampler.model) || state.tau2 == sampler.tau2 ||
        _throw_corrupt("a final leaf variance differs from the model's fixed one")
    _is_probit(sampler) && (
        state.sigma2 == one(T) ||
            _throw_corrupt("a binary model's final noise variance is not one")
    )
    split = sampler.split
    if split.dirichlet
        length(state.log_s) == length(split.log_s) && all(isfinite, state.log_s) &&
            isfinite(state.concentration) && state.concentration > 0 ||
            _throw_corrupt("a final split-prior state does not fit the model")
        copyto!(split.log_s, state.log_s)
        copyto!(split.proposal_log_s, state.log_s)
        # As the update sets them: the group's log-probability shared out
        # equally among its predictors.
        for v in eachindex(split.log_weights)
            g = split.group[v]
            split.log_weights[v] = split.log_s[g] - log(split.group_size[g])
        end
        copyto!(split.proposal_log_weights, split.log_weights)
        split.concentration = state.concentration
    else
        (isempty(state.log_s) && state.concentration == 0) ||
            _throw_corrupt("a final split-prior state is recorded for a fixed split prior")
    end
    forest = state.trees
    trees = _check_initial_trees(
        [_tree_from_forest(forest, j) for j in 1:forest.ntrees], T,
        length(sampler.trees)
    )
    _set_initial_trees!(sampler, trees)
    sampler.sigma2 = state.sigma2
    sampler.tau2 = state.tau2
    return sampler
end

# SHA-256 of the canonical text of the starting states of a resumed run
# (`bart-chain-state/1`): for each chain, the bits (as Float64, in
# hexadecimal) of its noise variance, leaf variance, group log-probabilities
# and concentration, then its ensemble in the canonical text of
# `initial_trees` (`_write_ensemble_text`).
function _chain_states_digest(states::AbstractVector{<:_ChainState})
    bits(x) = string(reinterpret(UInt64, Float64(x)); base = 16)
    io = IOBuffer()
    print(io, "bart-chain-state/1")
    for (chain, state) in enumerate(states)
        print(
            io, ";chain ", chain, ":sigma2=", bits(state.sigma2), ",tau2=",
            bits(state.tau2), ",log_s=", join((bits(x) for x in state.log_s), ' '),
            ",concentration=", bits(state.concentration), ",trees"
        )
        forest = state.trees
        _write_ensemble_text(io, [_tree_from_forest(forest, j) for j in 1:forest.ntrees])
    end
    return bytes2hex(sha256(take!(io)))
end
