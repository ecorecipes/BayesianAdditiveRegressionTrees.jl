# Retained draws, the fitted-model object and the high-level `bart`.
#
# Written from the review's AGENTS.md, "Architecture and
# illustrative public API" (`n_saved` semantics, separate chain and draw
# axes, explicit retention) and design note plan/performance, "Memory"
# (retention policies, compact trees).

# ─── Compact retained trees ─────────────────────────────────────────────────
# Every retained tree is a block of nodes in breadth-first order. A node is
# `(variable, cutpoint, left, value)`: for an internal node the predictor
# index, the one-based cutpoint index and the position, within the block, of
# its left child (the right child is the next position); for a leaf
# `variable == 0` and `value` is the leaf value on the transformed scale.
# `offset[(draw - 1) * ntrees + tree]` is the number of nodes stored before
# that tree's block. No floating-point threshold is stored: prediction bins
# new rows on the frozen grids and compares integers, exactly as training
# does.

struct _ForestDraws{T <: AbstractFloat}
    ntrees::Int
    variable::Vector{Int32}
    cutpoint::Vector{Int32}
    left::Vector{Int32}
    value::Vector{T}
    offset::Vector{Int}
    queue::Vector{Int32}
end

function _ForestDraws{T}(ntrees::Int, ndraws::Int) where {T}
    forest = _ForestDraws{T}(ntrees, Int32[], Int32[], Int32[], T[], Int[0], Int32[])
    # Three nodes per tree is a guess at the typical size; the vectors grow
    # when a run needs more.
    reserve = 3 * ntrees * ndraws
    sizehint!(forest.variable, reserve)
    sizehint!(forest.cutpoint, reserve)
    sizehint!(forest.left, reserve)
    sizehint!(forest.value, reserve)
    sizehint!(forest.offset, ntrees * ndraws + 1)
    return forest
end

function _push_tree!(forest::_ForestDraws{T}, tree::Tree{T}) where {T}
    queue = forest.queue
    empty!(queue)
    push!(queue, ROOT_NODE)
    position = 0
    while position < length(queue)
        position += 1
        node = queue[position]
        if _is_leaf(tree, node)
            push!(forest.variable, Int32(0))
            push!(forest.cutpoint, Int32(0))
            push!(forest.left, Int32(0))
            push!(forest.value, tree.value[node])
        else
            push!(forest.variable, tree.variable[node])
            push!(forest.cutpoint, tree.cutpoint[node])
            push!(forest.left, Int32(length(queue) + 1))
            push!(forest.value, zero(T))
            push!(queue, tree.left[node])
            push!(queue, tree.right[node])
        end
    end
    push!(forest.offset, length(forest.variable))
    return forest
end

# Release the spare capacity that growing the vectors left (about half
# again of what they hold; milestone M6). The stored values are unchanged.
function _trim!(forest::_ForestDraws)
    for v in (forest.variable, forest.cutpoint, forest.left, forest.value, forest.offset)
        sizehint!(v, length(v); shrink = true)
    end
    empty!(forest.queue)
    sizehint!(forest.queue, 0; shrink = true)
    return forest
end

# The value of retained tree number `index` (counted over draws and trees) at
# row `i` of a bin matrix.
@inline function _retained_value(
        forest::_ForestDraws, index::Int, bins::AbstractMatrix,
        i::Integer
    )
    base = forest.offset[index]
    k = 1
    while true
        variable = forest.variable[base + k]
        variable == 0 && return forest.value[base + k]
        left = Int(forest.left[base + k])
        k = _routes_left(bins[i, variable], forest.cutpoint[base + k]) ? left : left + 1
    end
    return
end

# The ensemble fit of draw `draw` at row `i`: leaf values added in tree
# order, starting from zero, as `_ensemble_fit!` does for training rows.
@inline function _retained_fit(
        forest::_ForestDraws{T}, draw::Int, bins::AbstractMatrix,
        i::Integer
    ) where {T}
    f = zero(T)
    first = (draw - 1) * forest.ntrees
    for tree in 1:forest.ntrees
        f += _retained_value(forest, first + tree, bins, i)
    end
    return f
end

# The ensemble fit of draw `draw` at every row of `bins`, into
# `acc[1:size(bins, 1)]`: tree by tree, each tree routing all the rows
# (milestone M6). Each row still receives its leaf values in tree order,
# starting from zero, so `acc[i]` equals `_retained_fit(forest, draw, bins, i)`
# bit for bit; visiting one tree for a block of rows keeps the tree and a
# column of `bins` in cache, and a tree that is a single leaf adds its value
# without routing.
function _retained_fits!(
        acc::AbstractVector{T}, forest::_ForestDraws{T}, draw::Int,
        bins::AbstractMatrix
    ) where {T}
    nrows = size(bins, 1)
    length(acc) >= nrows || throw(
        DimensionMismatch(
            "the work vector has $(length(acc)) elements, fewer than the $nrows rows"
        )
    )
    for i in 1:nrows
        acc[i] = zero(T)
    end
    first = (draw - 1) * forest.ntrees
    for tree in 1:forest.ntrees
        index = first + tree
        base = forest.offset[index]
        if forest.variable[base + 1] == 0
            value = forest.value[base + 1]
            for i in 1:nrows
                acc[i] += value
            end
        else
            for i in 1:nrows
                acc[i] += _retained_value(forest, index, bins, i)
            end
        end
    end
    return acc
end

# ─── Retention policy ───────────────────────────────────────────────────────

const _RETAIN_OPTIONS = (:trees, :fitted, :probes, :summary)

function _check_retain(retain, probes)
    items = retain isa Symbol ? (retain,) : retain
    (
        items isa Union{Tuple, AbstractVector} && !isempty(items) &&
            all(item -> item isa Symbol, items)
    ) || throw(
        ArgumentError(
            "retain must be one of $(_list_options(_RETAIN_OPTIONS)) or a tuple of them, got " *
                "$(repr(retain))"
        )
    )
    for item in items
        item in _RETAIN_OPTIONS || throw(
            ArgumentError(
                "retain must be one of $(_list_options(_RETAIN_OPTIONS)) or a tuple of them, " *
                    "got $(repr(retain))"
            )
        )
    end
    length(unique(items)) == length(items) || throw(
        ArgumentError(
            "retain must not repeat an entry, got $(repr(retain))"
        )
    )
    (:summary in items && length(items) > 1) && throw(
        ArgumentError(
            ":summary means that no draws of the function are retained and cannot be combined " *
                "with another entry, got retain = $(repr(retain))"
        )
    )
    (:probes in items) == (probes !== nothing) || throw(
        ArgumentError(
            "retain contains :probes exactly when a probes matrix is supplied, got retain = " *
                "$(repr(retain)) and " * (probes === nothing ? "probes = nothing" : "a probes matrix")
        )
    )
    # Stored in a fixed order, whatever order the caller wrote.
    return Tuple(item for item in _RETAIN_OPTIONS if item in items)
end

# ─── Warm-up draws ──────────────────────────────────────────────────────────

# The draws of the sweeps before the retained ones (superset gap 28, as
# StochTree's `keep_gfr` and `keep_burnin`): one per grow-from-root sweep and
# one per burn-in sweep, in the order they were run, with the same content as
# a retained draw (no probes). `phase[d]` is `:gfr` or `:burnin`. With a
# sampled leaf variance (backlog gap 1) its draws are kept too, on the
# transformed scale as `BARTFit.leaf_variance`; `nothing` for a fixed one.
struct _WarmupDraws{T <: AbstractFloat}
    phase::Vector{Symbol}
    sigma::Matrix{T}
    fitted_draws::Union{Nothing, Array{T, 3}}
    forests::Union{Nothing, Vector{_ForestDraws{T}}}
    nleaves::Matrix{Int}
    depth_sum::Matrix{Int}
    varcounts::Array{Int, 3}
    leaf_variance::Union{Nothing, Matrix{Float64}}
end

function Base.:(==)(a::_WarmupDraws, b::_WarmupDraws)
    return a.phase == b.phase && isequal(a.sigma, b.sigma) &&
        _same_optional(a.fitted_draws, b.fitted_draws) &&
        (a.forests === nothing) == (b.forests === nothing) &&
        (
        a.forests === nothing || (
            length(a.forests) == length(b.forests) &&
                all(_same_forest(x, y) for (x, y) in zip(a.forests, b.forests))
        )
    ) &&
        a.nleaves == b.nleaves && a.depth_sum == b.depth_sum && a.varcounts == b.varcounts &&
        _same_optional(a.leaf_variance, b.leaf_variance)
end

# ─── Final chain state ──────────────────────────────────────────────────────

# The state of one chain after its last sweep (gap 12,
# design note plan/resume-from-fit): the whole Markov chain state, from which
# `resume` continues it. The ensemble is in the compact form of the retained
# trees (one draw), `sigma2` and `tau2` on the transformed scale in the fit's
# float type (`sigma2` is one for a binary outcome; `tau2` is the fixed leaf
# variance without a sampled leaf scale), and, under a Dirichlet split prior,
# the group log-probabilities and the concentration (empty and zero
# otherwise). Probit and logit latents are not state: every sweep redraws
# them given the trees.
struct _ChainState{T <: AbstractFloat}
    trees::_ForestDraws{T}
    sigma2::T
    tau2::T
    log_s::Vector{Float64}
    concentration::Float64
end

# Backlog gap 6: what `bart(...; missing_values = :hotdeck)` imputed. The
# missing training entries are `(rows[e], columns[e])`, in the hot deck's
# order (by row, then by column), and `values[e, c]` is the value chain `c`
# gave entry `e`, in the units of `X`. The same for the probes, whose
# entries take the training values when `probes_shared` (a probe matrix
# equal to `X`, missing entries included).
struct _HotDeckRecord{T <: AbstractFloat}
    rows::Vector{Int}
    columns::Vector{Int}
    values::Matrix{T}
    probe_rows::Vector{Int}
    probe_columns::Vector{Int}
    probe_values::Matrix{T}
    probes_shared::Bool
end

Base.:(==)(a::_HotDeckRecord, b::_HotDeckRecord) =
    all(isequal(getfield(a, name), getfield(b, name)) for name in fieldnames(_HotDeckRecord))
Base.hash(r::_HotDeckRecord, h::UInt) = hash(r.values, hash(r.rows, h))

function _ChainState(sampler)
    T = typeof(sampler.sigma2)
    forest = _ForestDraws{T}(length(sampler.trees), 1)
    for state in sampler.trees
        _push_tree!(forest, state.tree)
    end
    _trim!(forest)
    split = sampler.split
    return _ChainState{T}(
        forest, sampler.sigma2, sampler.tau2,
        split.dirichlet ? copy(split.log_s) : Float64[],
        split.dirichlet ? split.concentration : 0.0
    )
end

Base.:(==)(a::_ChainState, b::_ChainState) =
    _same_forest(a.trees, b.trees) && isequal(a.sigma2, b.sigma2) &&
    isequal(a.tau2, b.tau2) && isequal(a.log_s, b.log_s) &&
    isequal(a.concentration, b.concentration)
Base.isequal(a::_ChainState, b::_ChainState) = a == b
Base.hash(a::_ChainState, h::UInt) = hash(a.sigma2, hash(a.tau2, hash(a.log_s, h)))

# ─── The fit ────────────────────────────────────────────────────────────────

"""
    BARTFit{T}

The result of [`bart`](@ref): the specification of the model and of the run,
the training data, the retained posterior draws and the sampler statistics.
All draws are in the original units of the response. Arrays of draws have the
draw index first and the chain index second, so chains are never mixed
unless the caller mixes them.

# Fields

- `model`: the realized [`GaussianModelConfig`](@ref) or
  [`ProbitModelConfig`](@ref), and `model_fingerprint`, its
  [`model_fingerprint`](@ref). The type parameter `M` is its type.
- `transition`: the [`TransitionConfig`](@ref) of the run, including the
  realized seed, and `transition_fingerprint`.
- `data`: the [`BARTData`](@ref) (transformed response, bins, cutpoint
  grids, response transform). `y` is the response in original units.
- `sigest`, `sigest_method`: the noise scale used for calibration, in
  original units, and how it was obtained (`:supplied` or a method of
  [`noise_scale_estimate`](@ref)); `NaN` and `:not_applicable` for probit.
- `retain`: the retention policy, a tuple of symbols (see [`bart`](@ref)).
- `sigma`: `nsave × nchains` draws of the noise standard deviation; empty
  (`0 × 0`) for probit, which has no noise variance.
- `fitted_mean`, `fitted_sd`: posterior mean and standard deviation of the
  regression function at each training row, pooled over chains. Always
  present. For probit the function is the probability `Φ(o + f(x))`, and
  `fitted_draws` and `probe_draws` hold probabilities too.
- `fitted_draws`: `nsave × nchains × n` draws of the regression function at
  the training rows, or `nothing` unless `:fitted` is retained.
- `probes`, `probe_draws`, `probe_mean`, `probe_sd`: the probe matrix, the
  `nsave × nchains × nprobes` draws of the regression function at its rows
  and their pooled mean and standard deviation, or `nothing` unless
  `:probes` is retained.
- `nleaves`, `depth_sum`: `nsave × nchains` matrices with the total number of
  leaves in the ensemble and the sum over trees of the depth of each tree
  (the largest depth of a leaf), at each retained draw.
- `varcounts`: `nsave × nchains × p` array; the number of split rules in the
  ensemble that use each predictor, at each retained draw.
- `move_counts`: see [`move_counts`](@ref).
- `nsweeps`: the total number of sweeps each chain performed,
  `nburn + nthin * nsave`.
- `split_probabilities`, `concentration`: under a
  [`DirichletSplitPrior`](@ref), the `nsave × nchains × G` draws of the group
  probabilities and the `nsave × nchains` draws of the concentration;
  `nothing` otherwise.
- `weights`, `weight_convention`: the observation weights as supplied and
  their convention (`:precision` or `:sd_multiplier`), or `nothing` and
  `:none`.
- `warmup`: the draws of the grow-from-root and burn-in sweeps kept by
  `bart(...; keep_gfr, keep_burnin)`, read with [`warmup_draws`](@ref), or
  `nothing`.
- `offset`: the per-row offsets of `bart(...; offset)`, or `nothing`. With
  offsets, `fitted_mean`, `fitted_draws` and `fitted` include them (they
  describe the mean of `y_i`), and the draws of `sigma` are those of the
  model with offsets.
- `leaf_variance`: with `sample_leaf_scale`, the `nsave × nchains` draws of
  the leaf variance `τ²` on the transformed scale (the latent scale for a
  binary outcome); `nothing` for a fixed leaf scale. [`leaf_scale`](@ref
  leaf_scale(::BARTFit)) returns their square roots.
- `imputation`: with `bart(...; missing_values = :hotdeck)` and a missing
  predictor value, the values the hot deck gave each missing entry of `X`
  (and of `probes`) in each chain; `nothing` otherwise. `data` then holds
  the first chain's completed predictors, and `probes` the probe matrix as
  given, with `NaN` at its missing entries.
- `final_state`: the state of each chain after its last sweep (its trees,
  noise variance, leaf variance and split-prior state), kept whatever
  `retain` says, from which [`resume`](@ref) continues the chains; `nothing`
  in a fit loaded from a record older than fit format 5 and in the inner fit
  of [`bart_aft`](@ref), whose chains also impute the censored responses.

Retained trees are held in an internal compact form and are used through
[`predict`](@ref predict(::BARTFit, ::Any)).

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.0:0.1:1.9), 20, 1);

julia> fit = bart(X, sin.(3 .* vec(X)); ntrees = 5, nburn = 20, nsave = 10, seed = 1);

julia> size(fit.sigma), fit.retain, fit.nsweeps
((10, 1), (:trees,), [30])

julia> fit.model_fingerprint == model_fingerprint(fit.model)
true
```
"""
struct BARTFit{T <: AbstractFloat, B <: Unsigned, M <: AbstractModelConfig}
    model::M
    transition::TransitionConfig
    model_fingerprint::String
    transition_fingerprint::String
    data::BARTData{T, B}
    y::Vector{T}
    sigest::Float64
    sigest_method::Symbol
    retain::Tuple{Vararg{Symbol}}
    sigma::Matrix{T}
    fitted_mean::Vector{T}
    fitted_sd::Vector{T}
    fitted_draws::Union{Nothing, Array{T, 3}}
    probes::Union{Nothing, Matrix{T}}
    probe_draws::Union{Nothing, Array{T, 3}}
    probe_mean::Union{Nothing, Vector{T}}
    probe_sd::Union{Nothing, Vector{T}}
    forests::Union{Nothing, Vector{_ForestDraws{T}}}
    nleaves::Matrix{Int}
    depth_sum::Matrix{Int}
    varcounts::Array{Int, 3}
    move_counts::NamedTuple{_MOVE_COUNT_NAMES, NTuple{12, Vector{Int}}}
    nsweeps::Vector{Int}
    split_probabilities::Union{Nothing, Array{Float64, 3}}
    concentration::Union{Nothing, Matrix{Float64}}
    weights::Union{Nothing, Vector{T}}
    weight_convention::Symbol
    # Superset gap 18: per-row offsets in original units, or `nothing`.
    offset::Union{Nothing, Vector{T}}
    # Superset gap 28: kept grow-from-root and burn-in draws, or `nothing`.
    warmup::Union{Nothing, _WarmupDraws{T}}
    leaf_variance::Union{Nothing, Matrix{Float64}}
    # Gap 6: the hot-deck imputation of each chain (fit format 9), or
    # `nothing` for a fit without missing predictors.
    imputation::Union{Nothing, _HotDeckRecord{T}}
    # Gap 12: the final state of each chain, read by `resume`, or `nothing`
    # in a record older than fit format 5.
    final_state::Union{Nothing, Vector{_ChainState{T}}}
end

# Everything the chains write into while sampling. Each chain writes only the
# slices of its own index, so the chains can run on different threads.
struct _Output{T <: AbstractFloat, B <: Unsigned}
    transform::ResponseTransform{T}
    # Binary: values are stored as probabilities F(offset + f), with F the
    # normal (probit) or logistic (logit) distribution function.
    probit::Bool
    offset::Float64
    logit::Bool
    split::Array{Float64, 3}
    concentration::Matrix{Float64}
    keep_trees::Bool
    keep_fitted::Bool
    keep_probes::Bool
    sigma::Matrix{T}
    fit_sum::Matrix{Float64}
    fit_sumsq::Matrix{Float64}
    fitted_draws::Array{T, 3}
    # The bins of the probes for each chain (the same matrix for every chain
    # unless the hot deck imputed missing probe entries per chain).
    probe_bins::Vector{Matrix{B}}
    probe_sum::Matrix{Float64}
    probe_sumsq::Matrix{Float64}
    probe_draws::Array{T, 3}
    forests::Vector{_ForestDraws{T}}
    nleaves::Matrix{Int}
    depth_sum::Matrix{Int}
    varcounts::Array{Int, 3}
    # The draws of a sampled leaf variance (0 x 0 for a fixed one).
    leaf_variance::Matrix{Float64}
end

function _Output(
        data::BARTData{T, B}, model::AbstractModelConfig, nsave::Int,
        nchains::Int, retain::Tuple, probe_bins::Matrix{B}, ngroups::Int
    ) where {T, B}
    return _Output(data, model, nsave, nchains, retain, fill(probe_bins, nchains), ngroups)
end

function _Output(
        data::BARTData{T, B}, model::AbstractModelConfig, nsave::Int,
        nchains::Int, retain::Tuple, probe_bins::Vector{Matrix{B}}, ngroups::Int
    ) where {T, B}
    n, p = size(data.bins)
    ntrees = model.ntrees
    length(probe_bins) == nchains || error("internal: one probe bin matrix per chain")
    nprobes = size(probe_bins[1], 1)
    keep_trees = :trees in retain
    keep_fitted = :fitted in retain
    keep_probes = :probes in retain
    probit = model isa _BinaryConfig
    return _Output{T, B}(
        data.transform, probit, probit ? model.offset : 0.0,
        model isa LogitModelConfig,
        zeros(nsave, nchains, ngroups), zeros(ngroups > 0 ? nsave : 0, nchains),
        keep_trees, keep_fitted, keep_probes,
        zeros(T, probit ? 0 : nsave, probit ? 0 : nchains), zeros(n, nchains), zeros(n, nchains),
        zeros(T, keep_fitted ? nsave : 0, keep_fitted ? nchains : 0, keep_fitted ? n : 0),
        probe_bins, zeros(nprobes, nchains), zeros(nprobes, nchains),
        zeros(T, keep_probes ? nsave : 0, keep_probes ? nchains : 0, nprobes),
        [_ForestDraws{T}(ntrees, keep_trees ? nsave : 0) for _ in 1:nchains],
        zeros(Int, nsave, nchains), zeros(Int, nsave, nchains),
        zeros(Int, nsave, nchains, p),
        _samples_leaf_variance(model) ? zeros(nsave, nchains) : zeros(0, 0)
    )
end

# The depth of a tree: the largest depth of a node in use.
function _tree_depth(tree::Tree)
    depth = 0
    for node in _node_ids(tree)
        tree.used[node] || continue
        depth = max(depth, Int(tree.depth[node]))
    end
    return depth
end

# Store the current state of `sampler` as draw `draw` of chain `chain`.
function _save_draw!(
        output::_Output{T}, sampler::BARTSampler{T}, draw::Int,
        chain::Int
    ) where {T}
    transform = output.transform
    output.probit ||
        (output.sigma[draw, chain] = sigma_to_original(transform, sqrt(sampler.sigma2)))

    f = _ensemble_fit!(sampler.scratch, sampler.trees)
    for i in eachindex(f)
        value = _stored_value(output, f[i])
        output.fit_sum[i, chain] += value
        output.fit_sumsq[i, chain] += value * value
    end
    if output.keep_fitted
        for i in eachindex(f)
            output.fitted_draws[draw, chain, i] = _original_value(output, f[i])
        end
    end
    split = sampler.split
    if split.dirichlet
        for g in eachindex(split.log_s)
            output.split[draw, chain, g] = exp(split.log_s[g])
        end
        output.concentration[draw, chain] = split.concentration
    end

    nleaves = 0
    depth_sum = 0
    for state in sampler.trees
        tree = state.tree
        nleaves += tree.nleaves
        depth_sum += _tree_depth(tree)
        for node in _node_ids(tree)
            (tree.used[node] && !_is_leaf(tree, node)) || continue
            output.varcounts[draw, chain, tree.variable[node]] += 1
        end
    end
    output.nleaves[draw, chain] = nleaves
    output.depth_sum[draw, chain] = depth_sum
    isempty(output.leaf_variance) || (output.leaf_variance[draw, chain] = Float64(sampler.tau2))

    forest = output.forests[chain]
    if output.keep_trees
        for state in sampler.trees
            _push_tree!(forest, state.tree)
        end
    end
    if output.keep_probes
        bins = output.probe_bins[chain]
        for i in axes(bins, 1)
            g = zero(T)
            for state in sampler.trees
                g += state.tree.value[leaf_node(state.tree, bins, i)]
            end
            value = _stored_value(output, g)
            output.probe_sum[i, chain] += value
            output.probe_sumsq[i, chain] += value * value
            output.probe_draws[draw, chain, i] = _original_value(output, g)
        end
    end
    return nothing
end

# The value accumulated for the pooled moments: the fit on the transformed
# scale, or the probability for probit.
@inline _stored_value(output::_Output, f) =
    output.probit ? _output_cdf(output, output.offset + Float64(f)) : Float64(f)
@inline _output_cdf(output::_Output, x::Float64) =
    output.logit ? _logistic_cdf(x) : _normal_cdf(x)
# The value of a stored draw: original units, or the probability.
@inline _original_value(output::_Output{T}, f) where {T} =
    output.probit ? T(_output_cdf(output, output.offset + Float64(f))) :
    mean_to_original(output.transform, f)

# Pooled mean and standard deviation, in original units, from per-chain sums
# accumulated on the transformed scale (where magnitudes are of order one, so
# the subtraction below loses little).
function _pooled_moments(
        transform::ResponseTransform{T}, sums::Matrix{Float64},
        sumsqs::Matrix{Float64}, ndraws::Int
    ) where {T}
    count = size(sums, 1)
    mean = Vector{T}(undef, count)
    sd = Vector{T}(undef, count)
    scale = Float64(transform.scale)
    for i in 1:count
        total = 0.0
        total_sq = 0.0
        for chain in axes(sums, 2)
            total += sums[i, chain]
            total_sq += sumsqs[i, chain]
        end
        m = total / ndraws
        variance = ndraws > 1 ? max(total_sq - ndraws * m * m, 0.0) / (ndraws - 1) : 0.0
        mean[i] = mean_to_original(transform, m)
        sd[i] = T(scale * sqrt(variance))
    end
    return mean, sd
end

# Where kept warm-up draws go: their output and which sweeps are kept.
struct _WarmOutput{O <: _Output}
    output::O
    keep_gfr::Bool
    keep_burnin::Bool
end

function _run_chain!(
        output::_Output, sampler::BARTSampler, chain::Int, ngfr::Int,
        nburn::Int, nsave::Int, nthin::Int, warm::Union{Nothing, _WarmOutput} = nothing;
        subsample::Union{Nothing, Int} = nothing, nosplit_penalty::Float64 = 1.0
    )
    if warm === nothing
        # The approximate warm start (M10); with ngfr = 0 nothing is drawn, so
        # the chain is exactly the one of a run without it.
        ngfr > 0 && grow_from_root!(
            sampler, ngfr; num_features_subsample = subsample,
            nosplit_penalty = nosplit_penalty
        )
        sample!(sampler, nburn)
    else
        # The same sweeps one at a time, each saved after it is run when its
        # phase is kept (saving reads the state and draws no random number).
        row = 0
        if warm.keep_gfr && ngfr > 0
            sampler.prior.grid && throw(
                NotImplementedError(
                    "constraint_policy of " *
                        "grow_from_root!", repr(sampler.prior.constraint_policy),
                    ":local_legal_rule_prior"
                )
            )
            workspace = _GFRWorkspace(sampler.data; nosplit_penalty = nosplit_penalty)
            for _ in 1:ngfr
                _gfr_sweep!(sampler, workspace, subsample)
                row += 1
                _save_draw!(warm.output, sampler, row, chain)
            end
        elseif ngfr > 0
            grow_from_root!(
                sampler, ngfr; num_features_subsample = subsample,
                nosplit_penalty = nosplit_penalty
            )
        end
        for _ in 1:nburn
            sample!(sampler, 1)
            if warm.keep_burnin
                row += 1
                _save_draw!(warm.output, sampler, row, chain)
            end
        end
    end
    before = move_counts(sampler)
    for draw in 1:nsave
        sample!(sampler, nthin)
        _save_draw!(output, sampler, draw, chain)
    end
    after = move_counts(sampler)
    return map(-, after, before)
end

"""
    bart(X, y; kwargs...) -> BARTFit

Fit a Bayesian additive regression tree model by Markov chain Monte Carlo
and return a [`BARTFit`](@ref). The default is Gaussian regression; a binary
response is fitted with `outcome = ProbitOutcome()`. `X` is a real matrix with observations
in rows and predictors in columns (zero columns give an intercept-only
model); `y` is a real vector with one continuous response per row.

The model, on the transformed response `y* = (y - c) / s` (by default the
training range mapped to `[-0.5, 0.5]`), is

```math
y^*_i = \\sum_{j=1}^{m} g(x_i; T_j, M_j) + \\varepsilon_i, \\qquad
\\varepsilon_i \\sim N(0, \\sigma_*^2),
```

with `m = ntrees` trees, each leaf value `N(0, 0.25 / (k^2 m))`, the tree
prior of [`TreePrior`](@ref) on the cutpoint grids of [`BARTData`](@ref), and
`σ*² ~ InverseGamma(nu / 2, nu λ / 2)` with `λ` set so that
`P(σ < sigest) = calibration_q` ([`calibrate_lambda`](@ref)). This is the
package's own finite-grid model with its own defaults; it is not claimed to
be equivalent to the defaults of any other BART implementation.

# Arguments

Model:

- `ntrees = 200`, `k = 2.0`, `nu = 3.0`, `calibration_q = 0.9`,
  `alpha = 0.95`, `beta = 2.0`, `min_leaf_n = 1`, `max_depth = nothing`: as
  in [`GaussianModelConfig`](@ref).
- `constraint_policy = :local_legal_rule_prior`,
  `variable_mass = :uniform_eligible_variables`, `small_node_n = 0`,
  `small_node_split_factor = 1.0`: alternative tree-prior policies, described
  under [`TreePrior`](@ref). The defaults are the package's model. The other
  values state the tree priors that classic reference engines target; they
  change the posterior and the model fingerprint. `model_id` sets the label
  recorded in the configuration.
- `sigest = nothing`: the noise standard deviation used to calibrate the
  noise prior, in the original units of `y`. With `nothing` it is estimated
  by [`noise_scale_estimate`](@ref) (ordinary least squares with written
  fallbacks). The value used and its origin are recorded in the fit, and the
  value enters the model fingerprint.
- `float_type`, `cutpoints`, `response_transform`, `feature_names`: passed to
  [`BARTData`](@ref). A supplied response transform requires an explicit
  `k`.
- `outcome = GaussianOutcome()`: or [`ProbitOutcome`](@ref) for a binary
  response of exact 0/1 labels. A probit model has no noise variance, no
  `sigest` and no response transform, uses `ntrees = 50` by default and the
  leaf prior `N(0, (3 / (k sqrt(ntrees)))²)` on the latent scale
  ([`ProbitModelConfig`](@ref)); its fitted values and predictions are
  probabilities. [`LogitOutcome`](@ref) is the same with the logistic link
  and the leaf prior `N(0, (tau_numerator / (k sqrt(ntrees)))²)`
  ([`LogitModelConfig`](@ref)).
- `split_prior = UniformSplitPrior()`: the weights of the split variables;
  [`FixedSplitPrior`](@ref) or the sparse [`DirichletSplitPrior`](@ref),
  whose draws are kept in the fit.
- `sample_leaf_scale = false`: with `true` or an
  [`InverseGammaLeafScale`](@ref), the leaf variance `τ²` is not fixed at
  the value above but has an inverse-gamma prior (by default with shape 1.5
  and harmonic mean that value) and is drawn at every sweep from its
  conditional given the leaf values; its draws are kept in the fit
  ([`leaf_scale`](@ref leaf_scale(::BARTFit))). This is the default of
  StochTree's mean forest and bartz's `sigma_mu_df`. It applies to every
  outcome, changes the model fingerprint, and cannot be combined with
  `ngfr > 0`.
- `weights = nothing`, `weight_convention = :precision`: known observation
  weights for a Gaussian model, one positive value per row. With
  `:precision`, observation `i` has noise variance `σ² / weights[i]`; with
  `:sd_multiplier` it has standard deviation `σ weights[i]`. The convention
  and a digest of the weights enter the model fingerprint. The default
  `sigest` estimate ignores the weights. These are precision weights, not
  frequency weights: the conditional of `σ²` has shape `(ν + n)/2` with `n`
  the number of rows, whatever the weights, so integer weights do not
  reproduce a fit to rows repeated that many times (only the conditionals
  given `σ²` agree with it).
- `offset = nothing`: known per-row offsets for a Gaussian model, one finite
  value per row in the units of `y`: the model becomes
  `y_i = offset_i + c + s f(x_i) + ε_i`, as [`set_offset!`](@ref) sets it on
  a sampler. The response transform and the default `sigest` are calibrated
  on `y - offset`, what the trees fit, and a digest of the offsets enters the
  model fingerprint. The fitted values (`fitted`, `fit.fitted_mean`,
  `fit.fitted_draws`) include the offsets; a prediction at new rows must be
  given their offsets (`predict(fit, Xnew; offset)`, zeros for the ensemble
  alone), and [`partial_dependence`](@ref) is of the ensemble `c + s f`. Not
  available for a binary outcome (use the outcome's common offset) or with
  `retain = :probes`.

- `missing_values = :error`: missing predictor values (`missing` or `NaN`
  in `X`) are an error. With `:hotdeck` they are imputed once per chain, as
  R BART's `gbart` does: each column's cutpoint grid is built from its
  observed values, the default `sigest` is estimated from the rows with
  every predictor observed, and then each chain fills every missing entry
  by the column-wise hot deck of [`hotdeck_impute`](@ref) (a donor drawn
  uniformly from all rows until one with the value present, entries in row
  then column order), from a random stream of its own determined by the
  seed. The completed matrix is fixed for the chain: nothing is redrawn
  during the sweeps, and the imputed values are not conditioned on the
  response. A missing entry of `probes` takes the training imputation when
  `probes` equals `X` (missing entries in the same places), and otherwise is
  filled the same way from donors among the probe rows. The model record
  states `missing_predictors = :hotdeck_per_chain`; the imputed values are
  in `fit.imputation`. A column with no observed value, and a fit with no
  complete row and no `sigest` for a Gaussian model, are errors.
  [`predict`](@ref predict(::BARTFit, ::Any)) does not impute.

Run:

- `nburn = 1000`, `nsave = 1000`, `nthin = 1`: each chain performs `nburn`
  sweeps that are discarded and then `nthin * nsave` sweeps, saving the state
  after every `nthin`-th. Exactly `nsave` draws per chain are saved.
- `nchains = 1`: independent chains from the same initial state with
  different random streams. With more than one thread they run in parallel;
  the result does not depend on the number of threads.
- `ngfr = 0`: grow-from-root sweeps ([`grow_from_root!`](@ref)) that each
  chain runs before its `nburn` sweeps, an approximate warm start (the
  `num_gfr` of StochTree, with the package's own tree prior). The sweeps are
  never saved; the saved draws come from the exact sampler that follows, so
  `nburn` may be short but should not be zero for draws to be from near the
  posterior. Recorded in `fit.transition` (`ngfr`, and
  `adaptation = :grow_from_root_warm_start`); only the default
  `constraint_policy` is supported.
- `num_features_subsample = nothing`: with `ngfr > 0`, the number of
  predictors each tree of a grow-from-root sweep is grown from, drawn afresh
  for every tree in proportion to the predictors' weights in the tree prior
  (StochTree's `num_features_subsample`; see [`grow_from_root!`](@ref)). The
  exact sweeps use every predictor. Recorded in `fit.transition`; given
  without `ngfr > 0` it raises `ArgumentError`.
- `nosplit_penalty = 1.0`: with `ngfr > 0`, XBART's multiplier of the weight
  of "no split" in the grow-from-root sweeps (see [`grow_from_root!`](@ref)):
  above one the warm start grows smaller trees, below one larger ones. It
  changes the warm start only, never the posterior. A value other than one
  is recorded in `fit.transition` (format `bart-transition/6`);
  given without `ngfr > 0` it raises `ArgumentError`.
- `seed = nothing`, `rng = nothing`: `seed` (an integer in
  `0:typemax(UInt64)`) determines every chain. With `rng`, the seed is one
  `UInt64` drawn from it; with neither, one drawn from the default generator.
  The realized seed is in `fit.transition.seed`.
- `grow_weight = 0.5`, `prune_weight = 0.5`, `change_weight = 0.0`,
  `swap_weight = 0.0`: the move weights of the tree kernel
  ([`MoveProposal`](@ref)); they change the transition, not the posterior.
- `initial_sigma2 = nothing`, `check_every = 100`: as in
  [`BARTSampler`](@ref).
- `initial_trees = nothing`: a vector of `ntrees` [`Tree`](@ref)s (of the
  fit's float type) from which every chain starts, instead of root-only
  trees; for example [`retained_trees`](@ref) of an earlier fit on the same
  predictors. Their rules are predictor and cutpoint indices on the grids of
  this fit's data and their leaf values are on its transformed scale (only
  the first sweep's partial residuals use them: every leaf value is redrawn
  in that sweep). A tree the prior gives no mass, such as one with a leaf
  holding fewer than `min_leaf_n` training rows, is refused. The run records
  `initialization = :supplied_ensemble` and the digest of the trees in
  `fit.transition`; it cannot be combined with `ngfr > 0`.
- `row_block = nothing`: within-chain threading. With `nothing` each chain's
  sweep runs on one thread. With a positive integer `B` the row work of each
  tree's update (the add-back of its fit and the leaf statistics, the
  partition of a grow, the merge of a prune, the legal cutpoints of the
  drawn variable and the subtraction of the new fit) is shared among the
  available threads in blocks of `B` consecutive rows of a node. The leaf
  statistics of a node of more than `B` rows are summed block by block and
  the block sums are added in block order, which changes their last bits: the
  draws then depend on `B` but not on the number of threads or the chains
  beside them, and equal those of `row_block = nothing` when no node holds
  more than `B` rows. `B` is recorded in `fit.transition` and its
  fingerprint. Grow-from-root sweeps are not threaded. While a chain samples,
  its worker tasks spin between steps and keep their cores busy. It pays
  only when nodes hold many thousands of rows; the manual's page "Threads
  Within a Chain" gives measured speedups.

Retention:

- `keep_gfr = false`, `keep_burnin = false`: also keep a draw after each
  grow-from-root sweep and each burn-in sweep (StochTree's `keep_gfr` and
  `keep_burnin`), for trace plots of the warm-up. They are kept apart from
  the `nsave` retained draws, which are unchanged, as are the chain and every
  summary of the fit; read them with [`warmup_draws`](@ref). A kept draw holds
  what a retained draw holds under `retain` (the noise standard deviation,
  the tree statistics, and the trees and the training-row draws when
  `:trees` and `:fitted` are retained; never probes).

- `retain = :trees`: what is kept of each saved draw, one of the following or
  a tuple of them. `:trees` keeps every tree in a compact form (predictor
  index, cutpoint index and leaf values), which allows prediction at new
  points. `:fitted` keeps the draws of the regression function at the
  training rows. `:probes` keeps its draws at the rows of `probes`.
  `:summary` keeps none of these and cannot be combined with the others.
  The draws of the noise standard deviation, the posterior mean and standard
  deviation at the training rows and the tree statistics are always kept.
  A fit without `:trees` cannot predict at new points and says so.
- `probes = nothing`: a matrix of fixed points, with the columns of `X`,
  required by `:probes`.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.0:0.05:1.95), 40, 1);

julia> y = sin.(3 .* vec(X));

julia> fit = bart(X, y; ntrees = 20, nburn = 50, nsave = 50, seed = 7);

julia> fit.retain, size(sigma(fit)), fit.sigest_method
((:trees,), (50, 1), :ols)

julia> size(predict(fit, [0.5 ; 1.0 ;;]))
(2,)

julia> fit == bart(X, y; ntrees = 20, nburn = 50, nsave = 50, seed = 7)
true
```
"""
function bart(
        X::AbstractMatrix, y::AbstractVector;
        nburn = 1000, nsave = 1000, nthin = 1, nchains = 1, ngfr = 0, seed = nothing, rng = nothing,
        retain = :trees, probes = nothing, sigest = nothing, float_type = Float64,
        cutpoints = nothing, response_transform = nothing, feature_names = nothing,
        preprocessing = nothing, outcome::AbstractOutcome = GaussianOutcome(),
        grow_weight = 0.5, prune_weight = 0.5, change_weight = 0.0, swap_weight = 0.0,
        initial_sigma2 = nothing, weights = nothing, weight_convention = :precision,
        initial_trees = nothing, offset = nothing, keep_burnin = false, keep_gfr = false,
        num_features_subsample = nothing, nosplit_penalty = 1.0, row_block = nothing,
        missing_values = :error, kwargs...
    )
    for key in keys(kwargs)
        key in (:chain, :prior_only, :labels) && throw(
            ArgumentError(
                "$key is an option of BARTSampler and cannot be passed to bart, got $key = " *
                    "$(repr(kwargs[key]))"
            )
        )
    end
    _check_forwarded_keywords(
        kwargs,
        filter(!in((:chain, :prior_only, :labels)), _SAMPLER_KEYWORDS), "bart"
    )
    retained = _check_retain(retain, probes)
    keep_burnin isa Bool || throw(
        ArgumentError(
            "keep_burnin must be true or false, got $(repr(keep_burnin))"
        )
    )
    keep_gfr isa Bool || throw(
        ArgumentError(
            "keep_gfr must be true or false, got $(repr(keep_gfr))"
        )
    )
    probit = outcome isa _BinaryOutcome
    labels = nothing
    offsets = nothing
    # Gap 6: missing predictors imputed once per chain by the hot deck. With
    # no missing entry at all the fit is the plain one, bit for bit.
    hotdeck = _check_missing_values_option(missing_values)
    prepared = hotdeck ? _hotdeck_prepare(X, probes, float_type, cutpoints) : nothing
    if prepared !== nothing && !prepared.any_missing
        X = prepared.values
        probes === nothing || (probes = prepared.probe_values)
        prepared = nothing
    end
    if offset !== nothing
        probit && throw(
            NotImplementedError(
                "offset", "per-row offsets with a " *
                    "$(_link_name(outcome)) outcome in bart", "offset = nothing with a binary " *
                    "outcome (its outcome type takes a common offset; set_offset! sets per-row " *
                    "offsets on a BARTSampler)"
            )
        )
        :probes in retained && throw(
            ArgumentError(
                "offset cannot be combined with retain = :probes, whose rows have no offset; " *
                    "use predict(fit, probes; offset) instead"
            )
        )
        offsets = _check_offsets(_check_float_type(float_type), offset, length(y))
    end
    if probit
        sigest === nothing || throw(
            ArgumentError(
                "a $(_link_name(outcome)) model has no " *
                    "noise scale; sigest must not be given, got $(repr(sigest))"
            )
        )
        response_transform === nothing || throw(
            ArgumentError(
                "a $(_link_name(outcome)) " *
                    "model has no response transform, got $(repr(response_transform))"
            )
        )
        labels = _check_binary_labels(y)
        F = _check_float_type(float_type)
        working = F[b ? one(F) : zero(F) for b in labels]
        data_keywords = (;
            float_type = float_type, cutpoints = cutpoints,
            response_transform = ResponseTransform{F}(0, 1), feature_names = feature_names,
            preprocessing = preprocessing,
        )
        sigest_value, sigest_method = (NaN, :not_applicable)
    else
        # With offsets, the response transform and the default noise scale are
        # calibrated on `y - offset`, what the trees fit.
        working = offsets === nothing ? y :
            _materialize_vector(eltype(offsets), "y", y) .- offsets
        data_keywords = (;
            float_type = float_type, cutpoints = cutpoints,
            response_transform = response_transform, feature_names = feature_names,
            preprocessing = preprocessing,
        )
        # With the hot deck, the default noise scale is estimated from the
        # complete rows (R BART's order of a fit; gap 6).
        sigest_value, sigest_method = prepared === nothing ?
            _resolve_sigest(X, working, sigest) :
            _hotdeck_sigest(prepared, working, sigest)
    end
    realized_seed = _resolve_seed(seed, rng)
    chain_data = nothing
    chain_probes = nothing
    if prepared === nothing
        data = BARTData(X, working; data_keywords...)
    else
        completed = [
            _hotdeck_complete(prepared, realized_seed, chain)
                for chain in 1:_check_integer("nchains", nchains; min = 1)
        ]
        chain_data = [
            _hotdeck_data(prepared, c.X, working; data_keywords...)
                for c in completed
        ]
        data = chain_data[1]
        probes === nothing || (chain_probes = [c.probes for c in completed])
    end
    T = typeof(data.transform.offset)
    chain_keywords = (;
        outcome = outcome, labels = labels, grow_weight = grow_weight,
        prune_weight = prune_weight, change_weight = change_weight,
        swap_weight = swap_weight, initial_sigma2 = initial_sigma2, weights = weights,
        weight_convention = weight_convention, row_block = row_block,
        (offsets === nothing ? (;) : (; offset_sha256 = _weights_digest(offsets)))...,
    )
    first_sampler = _sampler(
        data, sigest_value, sigest_method; seed = realized_seed,
        chain = 1, chain_keywords..., kwargs...
    )
    model = first_sampler.model
    start = initial_trees === nothing ? nothing :
        _check_initial_trees(initial_trees, T, model.ntrees)
    transition = TransitionConfig(;
        seed = realized_seed,
        initial_sigma2 = Float64(first_sampler.sigma2), grow_weight = grow_weight,
        prune_weight = prune_weight, change_weight = change_weight,
        swap_weight = swap_weight, nburn = nburn, nsave = nsave, nthin = nthin,
        nchains = nchains, ngfr = ngfr,
        num_features_subsample = _check_features_subsample(
            "num_features_subsample",
            num_features_subsample, size(data.bins, 2)
        ),
        nosplit_penalty = _check_nosplit_penalty("nosplit_penalty", nosplit_penalty),
        initialization = start === nothing ? :root_only : :supplied_ensemble,
        initial_trees_sha256 = start === nothing ? nothing : _ensemble_digest(start),
        row_block = row_block, sparse_augment = _sparse_augment(model)
    )
    if transition.ngfr > 0 && first_sampler.prior.grid
        throw(
            NotImplementedError(
                "constraint_policy with ngfr > 0",
                repr(first_sampler.prior.constraint_policy), ":local_legal_rule_prior"
            )
        )
    end
    if transition.ngfr > 0 && _samples_leaf_variance(model)
        throw(
            NotImplementedError(
                "sample_leaf_scale with ngfr > 0",
                repr(kwargs[:sample_leaf_scale]), "sample_leaf_scale = false with ngfr > 0"
            )
        )
    end
    imputation = nothing
    if chain_data === nothing
        samplers = [first_sampler]
        for chain in 2:transition.nchains
            push!(
                samplers, _sampler(
                    data, sigest_value, sigest_method; seed = realized_seed,
                    chain = chain, chain_keywords..., kwargs...
                )
            )
        end
    else
        # Every chain samples its own completed data under one model record,
        # which states the imputation.
        model = _with_model_fields(model; missing_predictors = :hotdeck_per_chain)
        realized = Base.structdiff(NamedTuple(kwargs), NamedTuple{(:sample_leaf_scale,)})
        samplers = [
            _sampler(
                chain_data[chain], sigest_value, sigest_method;
                seed = realized_seed, chain = chain, chain_keywords..., realized...,
                realized_model = model
            ) for chain in 1:transition.nchains
        ]
        imputation = _hotdeck_record(prepared, chain_data, completed, T)
        probes === nothing || (probes = T.(prepared.probe_values))
    end
    offsets === nothing ||
        foreach(sampler -> _attach_offsets!(sampler, y, offsets), samplers)
    start === nothing || foreach(sampler -> _set_initial_trees!(sampler, start), samplers)

    y_original = probit ? copy(data.y) : _materialize_vector(T, "y", y)
    return _run_and_assemble(
        data, model, transition, samplers, retained, probes, keep_gfr,
        keep_burnin, offsets, y_original, sigest_value, sigest_method, weights !== nothing;
        imputation = imputation, chain_probes = chain_probes
    )
end

# Run the chains of `samplers` (one per chain, at their starting states) under
# `transition` and assemble the fit; shared by `bart` and `resume`.
function _run_and_assemble(
        data::BARTData, model::AbstractModelConfig,
        transition::TransitionConfig, samplers::Vector{<:BARTSampler}, retained, probes,
        keep_gfr::Bool, keep_burnin::Bool, offsets, y_original, sigest_value, sigest_method,
        has_weights::Bool; imputation = nothing, chain_probes = nothing
    )
    T = typeof(data.transform.offset)
    first_sampler = samplers[1]
    # With the hot deck (gap 6) the probes are recorded as given, with `NaN`
    # at missing entries, and each chain bins its own completed copy.
    probe_matrix = probes === nothing ? nothing : chain_probes !== nothing ? probes : begin
            probes isa AbstractMatrix || throw(
                ArgumentError(
                    "probes must be an AbstractMatrix with the columns of X, got $(typeof(probes))"
                )
            )
            size(probes, 2) == size(data.bins, 2) || throw(
                ArgumentError(
                    "probes must have the $(size(data.bins, 2)) columns of X, got size " *
                    "$(size(probes))"
                )
            )
            _materialize_matrix(T, "probes", probes)
        end
    probe_bins = probe_matrix === nothing ?
        similar(data.bins, 0, size(data.bins, 2)) :
        chain_probes !== nothing ? [bin_predictors(data, M) for M in chain_probes] :
        bin_predictors(data, probe_matrix)
    ngroups = first_sampler.split.dirichlet ? length(first_sampler.split.log_s) : 0
    output = _Output(
        data, model, transition.nsave, transition.nchains, retained,
        probe_bins, ngroups
    )

    warm = nothing
    if keep_burnin || keep_gfr
        nwarm = (keep_gfr ? transition.ngfr : 0) + (keep_burnin ? transition.nburn : 0)
        warm_retain = Tuple(item for item in retained if item in (:trees, :fitted))
        warm = _WarmOutput(
            _Output(
                data, model, nwarm, transition.nchains, warm_retain,
                similar(data.bins, 0, size(data.bins, 2)), ngroups
            ), keep_gfr, keep_burnin
        )
    end
    counts = _run_chains!(output, samplers, transition, warm)
    output.keep_trees && foreach(_trim!, output.forests)
    warmup = warm === nothing ? nothing : _warmup_draws(warm, transition, offsets)

    ndraws = transition.nsave * transition.nchains
    fitted_mean, fitted_sd = _pooled_moments(
        data.transform, output.fit_sum,
        output.fit_sumsq, ndraws
    )
    offsets === nothing || _add_offsets!(output, fitted_mean, offsets)
    probe_mean, probe_sd = probe_matrix === nothing ? (nothing, nothing) :
        _pooled_moments(
            data.transform, output.probe_sum,
            output.probe_sumsq, ndraws
        )
    move_totals = NamedTuple{_MOVE_COUNT_NAMES}(
        ntuple(
            index -> [counts[chain][index] for chain in eachindex(counts)],
            length(_MOVE_COUNT_NAMES)
        )
    )
    return BARTFit{T, eltype(data.bins), typeof(model)}(
        model, transition,
        model_fingerprint(model),
        transition_fingerprint(transition), data, y_original, sigest_value, sigest_method,
        retained, output.sigma, fitted_mean, fitted_sd,
        output.keep_fitted ? output.fitted_draws : nothing,
        probe_matrix, output.keep_probes ? output.probe_draws : nothing, probe_mean,
        probe_sd, output.keep_trees ? output.forests : nothing, output.nleaves,
        output.depth_sum, output.varcounts, move_totals,
        [sampler.nsweeps for sampler in samplers],
        ngroups > 0 ? output.split : nothing, ngroups > 0 ? output.concentration : nothing,
        has_weights ? copy(first_sampler.raw_weights) : nothing,
        first_sampler.weight_convention, offsets, warmup,
        isempty(output.leaf_variance) ? nothing : output.leaf_variance, imputation,
        [_ChainState(sampler) for sampler in samplers]
    )
end

function _warmup_draws(warm::_WarmOutput, transition::TransitionConfig, offsets)
    o = warm.output
    o.keep_trees && foreach(_trim!, o.forests)
    offsets === nothing || _add_offsets!(o, zeros(eltype(o.sigma), 0), offsets; mean = false)
    phase = vcat(
        fill(:gfr, warm.keep_gfr ? transition.ngfr : 0),
        fill(:burnin, warm.keep_burnin ? transition.nburn : 0)
    )
    return _WarmupDraws(
        phase, o.sigma, o.keep_fitted ? o.fitted_draws : nothing,
        o.keep_trees ? o.forests : nothing, o.nleaves, o.depth_sum, o.varcounts,
        isempty(o.leaf_variance) ? nothing : o.leaf_variance
    )
end

# The sampler of `bart(...; offset)`: its data were built from `y - offset`,
# so its working response is already `(y - offset - c) / s`; record the
# response and the offsets as `set_offset!` would, which leaves the working
# response bit for bit as it is.
function _attach_offsets!(sampler::BARTSampler{T}, y, offsets::Vector{T}) where {T}
    copyto!(sampler.response, _materialize_vector(T, "y", y))
    resize!(sampler.offsets, length(offsets))
    copyto!(sampler.offsets, offsets)
    target = copy(sampler.target)
    _refresh_target!(sampler)
    sampler.target == target || error("internal: the offset changed the working response")
    return sampler
end

# The fitted values of a fit with offsets describe the mean of `y_i`: the
# offset is added to the pooled mean and to every retained draw at the
# training rows (the standard deviation is unchanged).
function _add_offsets!(
        output::_Output{T}, fitted_mean::Vector{T},
        offsets::Vector{T}; mean::Bool = true
    ) where {T}
    mean && (fitted_mean .+= offsets)
    if output.keep_fitted
        for i in eachindex(offsets), chain in axes(output.fitted_draws, 2),
                draw in axes(output.fitted_draws, 1)
            output.fitted_draws[draw, chain, i] += offsets[i]
        end
    end
    return nothing
end

# A Tables.jl table, or a clear error (src/preprocessing.jl).
bart(X, y; kwargs...) = _bart_nonmatrix(X, y; kwargs...)

# Run the chains, on separate threads when there are several of each. A chain
# reads the shared immutable data and writes only its own sampler and its own
# slices of the output, so the result is the same however the tasks are
# scheduled.
function _run_chains!(
        output::_Output, samplers::Vector{<:BARTSampler},
        transition::TransitionConfig, warm::Union{Nothing, _WarmOutput} = nothing
    )
    nburn, nsave, nthin = transition.nburn, transition.nsave, transition.nthin
    ngfr = transition.ngfr
    subsample = transition.num_features_subsample
    nosplit_penalty = transition.nosplit_penalty
    nchains = length(samplers)
    # Within-chain threading (`row_block`): each chain's sweeps share
    # `ntasks` tasks, its share of the threads. The draws do not depend on it.
    ntasks = max(1, fld(Threads.nthreads(), nchains))
    run(chain) = _with_row_pool(samplers[chain].workspace.rowpar, ntasks) do
        _run_chain!(
            output, samplers[chain], chain, ngfr, nburn, nsave, nthin, warm;
            subsample, nosplit_penalty
        )
    end
    if nchains == 1 || Threads.nthreads() == 1
        return [run(chain) for chain in 1:nchains]
    end
    tasks = [Threads.@spawn run(chain) for chain in 1:nchains]
    results = map(tasks) do task
        try
            fetch(task)
        catch err
            # Report the chain's own error, not the task wrapper.
            err isa TaskFailedException ? throw(err.task.exception) : rethrow()
        end
    end
    return results
end

function _same_forest(a::_ForestDraws, b::_ForestDraws)
    return a.ntrees == b.ntrees && a.variable == b.variable && a.cutpoint == b.cutpoint &&
        a.left == b.left && isequal(a.value, b.value) && a.offset == b.offset
end

_same_optional(a, b) = (a === nothing) == (b === nothing) && (a === nothing || isequal(a, b))

# Two fits are equal when they hold the same specification and the same
# draws; `isequal` on the arrays, so that the comparison is of values.
function Base.:(==)(a::BARTFit, b::BARTFit)
    return a.model_fingerprint == b.model_fingerprint &&
        a.transition_fingerprint == b.transition_fingerprint &&
        a.retain == b.retain && isequal(a.sigest, b.sigest) &&
        a.sigest_method == b.sigest_method && isequal(a.y, b.y) &&
        isequal(a.data.y, b.data.y) && a.data.bins == b.data.bins &&
        isequal(a.sigma, b.sigma) &&
        isequal(a.fitted_mean, b.fitted_mean) && isequal(a.fitted_sd, b.fitted_sd) &&
        _same_optional(a.fitted_draws, b.fitted_draws) &&
        _same_optional(a.probes, b.probes) &&
        _same_optional(a.probe_draws, b.probe_draws) &&
        _same_optional(a.probe_mean, b.probe_mean) &&
        _same_optional(a.probe_sd, b.probe_sd) &&
        (a.forests === nothing) == (b.forests === nothing) &&
        (
        a.forests === nothing || (
            length(a.forests) == length(b.forests) &&
                all(_same_forest(x, y) for (x, y) in zip(a.forests, b.forests))
        )
    ) &&
        a.nleaves == b.nleaves && a.depth_sum == b.depth_sum &&
        a.varcounts == b.varcounts && a.move_counts == b.move_counts &&
        a.nsweeps == b.nsweeps &&
        _same_optional(a.split_probabilities, b.split_probabilities) &&
        _same_optional(a.concentration, b.concentration) &&
        _same_optional(a.weights, b.weights) && a.weight_convention == b.weight_convention &&
        _same_optional(a.offset, b.offset) && _same_optional(a.warmup, b.warmup) &&
        _same_optional(a.leaf_variance, b.leaf_variance) &&
        _same_optional(a.imputation, b.imputation) &&
        _same_optional(a.final_state, b.final_state)
end

# The fit as a record older than fit format 5 holds it, without the final
# chain states; for comparisons with such records in the tests.
function _without_final_state(fit::BARTFit{T, B, M}) where {T, B, M}
    values = Any[getfield(fit, name) for name in fieldnames(BARTFit)]
    values[end] = nothing
    return BARTFit{T, B, M}(values...)
end

Base.hash(fit::BARTFit, h::UInt) =
    hash(fit.transition_fingerprint, hash(fit.model_fingerprint, hash(fit.sigma, h)))

move_counts(fit::BARTFit) = fit.move_counts

"""
    leaf_scale(fit::BARTFit) -> Matrix{Float64}

The `nsave × nchains` draws of the leaf standard deviation `τ` of a fit made
with `sample_leaf_scale` ([`InverseGammaLeafScale`](@ref)), on the
transformed scale of the response (the latent scale for a binary outcome),
the scale of [`leaf_scale(k, ntrees)`](@ref leaf_scale). Multiply by
`fit.data.transform.scale` for the units of a Gaussian response. A fit with
a fixed leaf scale has no draws and raises an `ArgumentError`.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.0:0.05:1.95), 40, 1);

julia> fit = bart(X, sin.(3 .* vec(X)); ntrees = 10, nburn = 20, nsave = 30, seed = 3,
           sample_leaf_scale = true);

julia> size(leaf_scale(fit)), all(>(0), leaf_scale(fit))
((30, 1), true)
```
"""
function leaf_scale(fit::BARTFit)
    fit.leaf_variance === nothing && throw(
        ArgumentError(
            "this fit has a fixed leaf scale (it was made without sample_leaf_scale); its value " *
                "is leaf_scale(k, ntrees) for a Gaussian model"
        )
    )
    return sqrt.(fit.leaf_variance)
end
