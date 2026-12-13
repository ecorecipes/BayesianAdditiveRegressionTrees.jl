# Fixed-depth (heap-layout) BART: a distinct model and its sampler
# (milestone M9, "Fixed-depth and GPU").
#
# Ported from bartz 0.14.0 (https://github.com/bartz-org/bartz, PyPI sdist
# bartz-0.14.0.tar.gz, SHA-256
# 6739c7db0e73407ab978bea747025a2929d6c04cd872ffbbe80241a16741bae4),
# Copyright (c) 2024-2026 The Bartz Contributors, MIT License (notice in
# THIRD_PARTY_NOTICES.md). Ported: the heap layout of a tree
# (bartz/grove/_grove.py), the grow/prune proposal and its Metropolis-Hastings
# ratio (bartz/mcmcstep/_moves.py: propose_moves, choose_leaf,
# choose_leaf_parent, split_range, compute_partial_ratio; _step.py:
# complete_ratio), the univariate likelihood ratio and leaf conditional
# (_step.py: _precompute_leaf_terms_uv, _precompute_likelihood_terms_uv,
# _compute_likelihood_ratio_uv, accept_move_and_sample_leaves) and the
# deferred update of the cached leaf indices (apply_grow_to_indices,
# apply_moves_to_leaf_indices). Not ported: JAX-specific storage units,
# quantization, multivariate leaves (src/fixeddepth_mv.jl). bartz's sharding of
# the rows across devices is reproduced by the KernelAbstractions extension
# for device lists (backlog gap 21; own code after bartz's design,
# design note provenance/fixed-depth-sharded-rows). The split
# priors (sparsity) are in src/fixeddepth_split.jl (backlog gap 7). The random-number
# streams and their order of use are this package's own, so the port is
# compared with bartz at the kernel level (P0) and statistically (P2), not
# draw for draw. Provenance: design note provenance/fixed-depth-heap-sampler.
#
# The model is the package's Gaussian model with the tree prior of
# `TreePrior(; constraint_policy = :globally_conditioned_prior, max_depth = D,
# min_leaf_n)`: rule eligibility from the cutpoint grids and the ancestors
# alone, the variable chosen uniformly among the variables with an eligible
# cutpoint, nodes at depth D forced terminal, and the indicator that every
# leaf holds at least `min_leaf_n` training rows. The maximum depth is part of
# the model; it is never applied silently.

# ─── Heap layout ────────────────────────────────────────────────────────────
#
# A tree of maximum depth D (root at depth 0) lives in arrays indexed by heap
# position: the root is 1 and node `u` has children `2u` and `2u + 1`, as in
# bartz (whose index 0 is unused, so the indices coincide). Nodes 1 to
# 2^D - 1 may be internal; nodes up to 2^(D+1) - 1 may be leaves. `cut[u] ==
# 0` marks a leaf. Each training row carries the heap index of its leaf in
# every tree, so that routing is never repeated.

const _FD_MAX_DEPTH = 15

@inline _fd_depth(node::Integer) = 8 * sizeof(node) - leading_zeros(node) - 1
_fd_ninternal(D::Int) = (1 << D) - 1
_fd_nnodes(D::Int) = (1 << (D + 1)) - 1
_fd_index_type(D::Int) = D <= 7 ? UInt8 : UInt16

@inline _fd_is_internal(cut::AbstractMatrix, ninternal::Int, node::Integer, t::Integer) =
    node <= ninternal && cut[node, t] != 0

#     _fd_split_range(var, cut, ncuts, node, v) -> (l, r)
#
# The cutpoint indices of variable `v` eligible at heap node `node` of one tree,
# as the half-open range `l:(r - 1)`: those strictly inside the cuts that the
# ancestors of `node` made on `v`. bartz `split_range`.
function _fd_split_range(
        var::AbstractVector, cut::AbstractVector,
        ncuts::AbstractVector, node::Integer, v::Integer
    )
    l = Int32(1)
    r = Int32(ncuts[v]) + Int32(1)
    a = Int(node)
    while a > 1
        parent = a >> 1
        if var[parent] == v
            if isodd(a)
                l = max(l, Int32(cut[parent]) + Int32(1))
            else
                r = min(r, Int32(cut[parent]))
            end
        end
        a = parent
    end
    return l, r
end

# The number of variables with an eligible cutpoint at `node`.
function _fd_num_available(
        var::AbstractVector, cut::AbstractVector, ncuts::AbstractVector,
        node::Integer
    )
    count = 0
    for v in eachindex(ncuts)
        l, r = _fd_split_range(var, cut, ncuts, node, v)
        count += l < r
    end
    return count
end

# The `j`-th variable (in index order) with an eligible cutpoint at `node`.
function _fd_nth_available(
        var::AbstractVector, cut::AbstractVector, ncuts::AbstractVector,
        node::Integer, j::Integer
    )
    for v in eachindex(ncuts)
        l, r = _fd_split_range(var, cut, ncuts, node, v)
        if l < r
            j -= 1
            j == 0 && return v, l, r
        end
    end
    error("internal error: fewer than the counted eligible variables at node $node")
end

# ─── Metropolis-Hastings ratio (bartz compute_partial_ratio, complete_ratio)

#     _fd_partial_ratio(prob_choose, num_prunable, node) -> T
#
# The partial transition ratio of a grow move at `node`:
# `1 / (P(choose grow) * P(choose node) * num_prunable)`, where the grow is
# chosen with probability one half unless the tree is a root, and
# `num_prunable` counts the nodes with two leaf children after the grow. A
# prune move uses the same expression for the reverse grow. bartz
# `compute_partial_ratio`.
function _fd_partial_ratio(prob_choose::T, num_prunable::Integer, node::Integer) where {T}
    p_grow = node != 1 ? T(0.5) : one(T)
    inv_ratio = p_grow * prob_choose * T(num_prunable)
    return inv(inv_ratio != 0 ? inv_ratio : one(T))
end

#     _fd_log_trans_prior(partial, grow, num_growable, affluent_left, affluent_right,
#                         rule_left, rule_right, pnt_node, pnt_left, pnt_right) -> T
#
# The log of the transition and prior terms of the ratio of a grow move (for a
# prune move the same quantity of the reverse grow, negated later). `affluent_*`
# says whether a child would be a growable leaf (an eligible rule and below the
# maximum depth), `rule_*` whether it has an eligible rule at all. bartz
# `complete_ratio`.
function _fd_log_trans_prior(
        partial::T, grow::Bool, num_growable::Integer,
        affluent_left::Bool, affluent_right::Bool, rule_left::Bool, rule_right::Bool,
        pnt_node::T, pnt_left::T, pnt_right::T
    ) where {T}
    p_prune = if grow
        (num_growable >= 2 || affluent_left || affluent_right) ? T(0.5) : one(T)
    else
        num_growable != 0 ? T(0.5) : one(T)
    end
    children = (one(T) - pnt_left * T(rule_left)) * (one(T) - pnt_right * T(rule_right))
    prior_ratio = pnt_node / (one(T) - pnt_node) * children
    return log(partial * prior_ratio * p_prune)
end

# ─── Gaussian kernels (bartz _precompute_leaf_terms_uv and friends) ────────

#     _fd_leaf_terms(count, error_precision, leaf_precision) -> (var_post, mean_factor)
#
# The conditional variance of a leaf holding `count` rows and the factor that
# turns the sum of its partial residuals into its conditional mean.
@inline function _fd_leaf_terms(
        count::Real, error_precision::T,
        leaf_precision::T
    ) where {T}
    var_post = inv(T(count) * error_precision + leaf_precision)
    return var_post, var_post * error_precision
end

#     _fd_log_likelihood_ratio(sums, counts, error_precision, leaf_precision) -> T
#
# The log integrated-likelihood ratio of splitting a node with partial-residual
# sum `sums[3]` and `counts[3]` rows into children with `sums[1:2]` and
# `counts[1:2]`: `log m(left) + log m(right) - log m(node)` up to the terms that
# cancel. bartz `_compute_likelihood_ratio_uv`, evaluated in the same order.
function _fd_log_likelihood_ratio(
        sums::NTuple{3, T}, counts::NTuple{3, <:Real},
        error_precision::T, leaf_precision::T
    ) where {T}
    lrt = ntuple(Val(3)) do j
        _, mean_factor = _fd_leaf_terms(counts[j], error_precision, leaf_precision)
        error_precision * mean_factor
    end
    prior_lrt = error_precision * (inv(leaf_precision) * error_precision)
    log_sqrt_term = log(lrt[1] * lrt[2] / (prior_lrt * lrt[3])) / 2
    qf = ntuple(j -> sums[j] * sums[j] * lrt[j], Val(3))
    return log_sqrt_term + T(0.5) * (qf[1] + qf[2] - qf[3])
end

# ─── The sampler ────────────────────────────────────────────────────────────

# One proposed move, drawn for every tree at the start of a sweep (a move
# depends only on its own tree, which no other tree changes).
struct _FDMove{T}
    grow::Bool          # the move is a grow (else a prune, or nothing)
    allowed::Bool       # some move is possible
    node::Int           # the leaf to grow or the node to prune; 0 for no move
    var::Int32
    cut::Int32
    num_growable::Int
    rule_left::Bool     # the children have an eligible rule
    rule_right::Bool
    affluent_left::Bool # ... and lie above the maximum depth
    affluent_right::Bool
    log_trans_prior::T
    logu::T
end

# The operations on the rows that a backend carries out (host loops here, or
# KernelAbstractions kernels in the package extension).
abstract type _FDEngine end

# A chain whose trees are heaps of this file's layout, with the fields the
# proposal reads (`max_depth`, `var`, `cut`, `growable`, `p_split`, `ncuts`,
# `slot`, `slot_nodes`, `stack`): `FixedDepthSampler` and the multivariate
# sampler of src/fixeddepth_mv.jl.
abstract type _FDHeapSampler{T <: AbstractFloat} end

"""
    FixedDepthSampler(X, y; max_depth = 5, kwargs...)

One chain of **fixed-depth BART**, a distinct model in which every tree is
stored in heap layout with a hard maximum depth `max_depth` (the root has
depth 0): nodes at that depth are always leaves. The maximum depth restricts
the support of the tree prior and so changes the posterior; it is part of the
model, not a speed setting. The representation and the sampler are ported
from bartz 0.14.0 (MIT): all moves of a sweep are proposed first, then each
tree is accepted or rejected and its leaves drawn in turn, with the leaf of
every training row in every tree cached as a small integer.

The model is the package's Gaussian model on the transformed response (see
[`bart`](@ref)) with the tree prior of
`TreePrior(; constraint_policy = :globally_conditioned_prior, max_depth,
min_leaf_n)` ([`TreePrior`](@ref)): a node's eligible rules are the cutpoints
left by its ancestors, the variable is uniform over the variables with an
eligible cutpoint, and a tree with a leaf of fewer than `min_leaf_n` training
rows has prior mass zero. `bart(X, y; max_depth, min_leaf_n,
constraint_policy = :globally_conditioned_prior)` targets the same posterior
with the package's pointer-based sampler. bartz's `maxdepth` counts levels,
so its `maxdepth = 6` is `max_depth = 5` here.

# Arguments

- `max_depth = 5`: an integer from 0 to 15.
- `ntrees = 200`, `k = 2.0`, `nu = 3.0`, `calibration_q = 0.9`,
  `alpha = 0.95`, `beta = 2.0`, `min_leaf_n = 1`, `sigest = nothing`: as for
  [`bart`](@ref).
- `sample_sigma2 = true`, `initial_sigma2 = nothing`: with `false` the noise
  variance stays at its initial value (transformed scale; default the square
  of the calibrated noise scale).
- `float_type = Float64`: the type of the data, residuals, leaves and the
  per-tree arithmetic. Sums over rows are finished in `Float64` on the host.
- `device = nothing`: `nothing` runs the row loops on the host. A
  KernelAbstractions backend runs them as kernels (package extension, loaded
  with `using KernelAbstractions`): `KernelAbstractions.CPU()`, or
  `Metal.MetalBackend()` on an Apple GPU with `float_type = Float32`. Every
  backend runs the same kernels with the same fixed reduction order, and the
  per-tree decisions stay on the host, so a seed gives the same chain on
  every KernelAbstractions backend. The host loops sum in a different order
  and give a different chain for the same seed. A list (vector or tuple) of
  KernelAbstractions backends splits the training rows across them (backlog
  gap 21; bartz's `num_data_devices`): the kernel's work groups, one per
  4096 rows up to 1024, are divided into contiguous blocks, one per device;
  each device sums its rows by leaf, and the host adds the group totals in
  the single-device order. A seed gives the same chain bit for bit as on one
  device. A list may mix backends (for example Metal and the CPU backend in
  `Float32`); it may not be longer than the number of work groups, and the
  host loops (`nothing`) cannot be part of it. Lists are tested with
  several CPU-backend instances and with Metal mixed with the CPU backend;
  runs on several physical GPUs are untested.
- `refresh_every = 100`: every this many sweeps the residuals are recomputed
  from the trees, which removes the rounding drift of their running update.
- `split_prior = UniformSplitPrior()` (backlog gap 7): the weights of the
  split variables, as for [`bart`](@ref). [`FixedSplitPrior`](@ref) chooses
  the variable of a grow in proportion to its weight among those with a
  cutpoint left (a weight of zero removes it). [`DirichletSplitPrior`](@ref)
  needs `min_leaf_n = 0`, the model whose tree prior is normalized for every
  weight vector; its probabilities are updated after every sweep by bartz's
  exact data augmentation (`SparseConfig(augment = True)`), its
  concentration by slice sampling. bartz with a minimum number of rows per
  leaf or decision node samples a different target (the normalizing constant
  of the truncated tree prior is ignored there), so that combination is
  refused.
- `min_leaf_n`: also `0`, which allows empty leaves (bartz's
  `min_points_per_leaf = None`); a leaf without rows is drawn from its prior.
- `weights = nothing`, `weight_convention = :precision`: known observation
  weights with the conventions of [`bart`](@ref): row `i` has noise variance
  `σ² / ω_i`, `ω_i = w_i` for `:precision` and `1 / w_i²` for
  `:sd_multiplier` (bartz's `error_scale`). Precision weights, not frequency
  weights: the noise variance's conditional counts rows. The default `sigest`
  ignores the weights. Host loops only (refused with a `device`); unit weights
  give the unweighted chain bit for bit.
- `sample_leaf_scale = false`: `true` or an [`InverseGammaLeafScale`](@ref)
  samples the leaf variance after every sweep (bartz's `sigma_mu_df = d` is
  `InverseGammaLeafScale(; shape = d / 2)`, whose default scale gives the
  fixed leaf variance as the prior's harmonic mean).
- `seed = nothing`, `rng = nothing`, `chain = 1`, `cutpoints = nothing`: as
  for [`BARTSampler`](@ref) and [`BARTData`](@ref); chain `c` of a seed uses
  the random stream of `(seed, c)`.

Advance the chain with [`sample!`](@ref); [`bart_fixed_depth`](@ref) runs
chains and keeps draws.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.0:0.05:1.95), 40, 1);

julia> sampler = FixedDepthSampler(X, sin.(3 .* vec(X)); max_depth = 3, ntrees = 10, seed = 1)
FixedDepthSampler(40 observations, 1 predictors, 10 trees of maximum depth 3, 0 sweeps, Float64, host)

julia> sample!(sampler, 50);

julia> maximum(tree_depths(sampler)) <= 3
true
```
"""
mutable struct FixedDepthSampler{T <: AbstractFloat, B <: Unsigned, R <: AbstractRNG, E <: _FDEngine} <:
    _FDHeapSampler{T}
    const data::BARTData{T, B}
    const model::GaussianModelConfig
    const max_depth::Int
    const ncuts::Vector{Int32}
    const p_split::Vector{T}         # by depth 0..max_depth; zero at max_depth
    const var::Matrix{Int32}         # ninternal x ntrees
    const cut::Matrix{Int32}         # ninternal x ntrees; 0 marks a leaf
    const growable::Matrix{Bool}     # ninternal x ntrees: leaf with an eligible rule
    const leaf::Matrix{T}            # nnodes x ntrees
    const count::Matrix{Int32}       # nnodes x ntrees; valid at the leaves
    const engine::E
    const rng::R
    const seed::UInt64
    const sigest::Float64
    const sample_sigma2::Bool
    leaf_precision::T
    const refresh_every::Int
    # Per-sweep and per-tree scratch, shared with the engine.
    const moves::Vector{_FDMove{T}}
    const slot::Vector{Int32}        # node -> slot of the grown tree (current tree)
    const slot_nodes::Vector{Int32}  # slot -> node
    const sums::Vector{Float64}      # slot -> sum of residuals
    const slot_count::Vector{Int}    # slot -> rows (grown tree)
    const slot_old::Vector{T}        # slot -> leaf value before the move
    const delta::Vector{T}           # node -> residual increment (previous tree)
    const newidx::Vector{Int32}      # node -> final node (previous tree)
    const stack::Vector{Int32}
    sigma2::T
    nsweeps::Int
    grow_proposed::Int
    grow_accepted::Int
    prune_proposed::Int
    prune_accepted::Int
    # Backlog gap 7. The split-variable prior (`ncuts` above is zero for a
    # predictor of fixed weight zero, so that it is never eligible).
    const split::_FDSplit
    # Known observation weights: the weights as supplied (or `nothing`), their
    # convention, and the precisions `omega` (empty when there are no weights
    # or every precision is one, which takes the unweighted path); with
    # precisions, the precision total of every slot of the grown tree.
    const weights::Union{Nothing, Vector{T}}
    const weight_convention::Symbol
    const precision::Vector{T}
    const slot_weight::Vector{Float64}
    # A sampled leaf variance: the prior's (shape, scale) on the transformed
    # scale, or `nothing`; the current draw is `1 / leaf_precision`.
    const leaf_prior::Union{Nothing, NTuple{2, Float64}}
    leaf_variance::Float64
end

_fd_weighted(s::FixedDepthSampler) = !isempty(s.precision)

# The split-variable prior the proposal reads: the multivariate sampler has
# the uniform one only.
_fd_split(s::FixedDepthSampler) = s.split
_fd_split(::_FDHeapSampler) = nothing

function Base.show(io::IO, s::FixedDepthSampler{T}) where {T}
    n, p = size(s.data.bins)
    print(
        io, "FixedDepthSampler(", n, " observations, ", p, " predictors, ",
        size(s.cut, 2), " trees of maximum depth ", s.max_depth, ", ", s.nsweeps,
        " sweeps, ", T, ", ", _fd_engine_name(s.engine), ")"
    )
    return nothing
end

# ─── Host engine ────────────────────────────────────────────────────────────

struct _FDHost{T, I <: Unsigned} <: _FDEngine
    y::Vector{T}
    residual::Vector{T}
    index::Matrix{I}     # n x ntrees
    acc::Vector{Float64}
end

_fd_engine_name(::_FDHost) = "host"

# A device list (backlog gap 21): the rows are split across its devices by
# the extension's `_fd_sharded_engine`, which `_fd_is_backend` admits.
const _FDDeviceList = Union{Tuple, AbstractVector}

_fd_is_backend(device) = false
function _fd_sharded_engine end

# The elements of a device list as a `Vector{Any}`, after checking that each
# is a KernelAbstractions backend (which needs the extension loaded).
function _fd_check_device_list(device::_FDDeviceList)
    isempty(device) && throw(
        ArgumentError(
            "device = $(repr(device)) is an empty list: pass nothing for the host loops, one " *
                "KernelAbstractions backend, or a list of them to split the rows across"
        )
    )
    for (j, d) in enumerate(device)
        _fd_is_backend(d) || throw(
            ArgumentError(
                "device = $(repr(device)): element $j, $(repr(d)), is not a KernelAbstractions " *
                    "backend; a device list splits the rows across KernelAbstractions backends " *
                    "(load the extension with `using KernelAbstractions`; the host loops, " *
                    "device = nothing, cannot be part of a list)"
            )
        )
    end
    return Any[d for d in device]
end

function _fd_engine(
        device::_FDDeviceList, ::Type{T}, ::Type{I}, data::BARTData,
        ntrees::Int, maxslots::Int
    ) where {T, I}
    return _fd_sharded_engine(_fd_check_device_list(device), T, I, data, ntrees, maxslots)
end

# The extension adds a method for KernelAbstractions backends.
function _fd_engine(
        device, ::Type{T}, ::Type{I}, data::BARTData, ntrees::Int,
        maxslots::Int
    ) where {T, I}
    device === nothing && return _FDHost{T, I}(
        copy(data.y), copy(data.y),
        fill(one(I), length(data.y), ntrees), zeros(Float64, maxslots)
    )
    throw(
        ArgumentError(
            "device = $(repr(device)) is not supported: pass nothing for the " *
                "host loops, or a KernelAbstractions backend with KernelAbstractions loaded " *
                "(for example `using KernelAbstractions` and `device = KernelAbstractions.CPU()`, " *
                "or `using Metal` and `device = Metal.MetalBackend()` with float_type = Float32)"
        )
    )
end

# Apply the decision on tree `prev` (if `prev > 0`) to the residuals and its
# leaf indices, then route the rows of tree `cur` through its proposed grow
# (if any) and sum the residuals by leaf slot of the grown tree. Returns the
# number of rows in node `count_node` (the left child of a grow).
function _fd_pass!(
        e::_FDHost{T}, s::FixedDepthSampler, prev::Int, cur::Int,
        move::_FDMove, nslots::Int, count_node::Int
    ) where {T}
    _fd_weighted(s) && return _fd_pass_weighted!(e, s, prev, cur, move, nslots, count_node)
    bins = s.data.bins
    residual = e.residual
    index = e.index
    delta = s.delta
    newidx = s.newidx
    slot = s.slot
    acc = e.acc
    fill!(view(acc, 1:nslots), 0.0)
    grow = move.grow
    u = move.node
    v = Int(move.var)
    c = move.cut
    left = 2u
    count = 0
    n = length(residual)
    for i in 1:n
        r = residual[i]
        if prev > 0
            b = Int(index[i, prev])
            r = r + delta[b]
            residual[i] = r
            index[i, prev] = newidx[b]
        end
        b = Int(index[i, cur])
        if grow && b == u
            b = left + (bins[i, v] >= c)
            index[i, cur] = b
        end
        acc[slot[b]] += r
        count += b == count_node
    end
    copyto!(s.sums, 1, acc, 1, nslots)
    return count
end

# `_fd_pass!` with known precisions `omega` (backlog gap 7,
# design note specs/observation-weights): the slot sums are `sum omega_i r_i`,
# and the precision total `sum omega_i` of every slot is summed with them
# (the row count of the left child of a grow is still counted, for
# `min_leaf_n`). Both are recomputed from the rows at every pass, so nothing
# is derived by difference.
function _fd_pass_weighted!(
        e::_FDHost{T}, s::FixedDepthSampler, prev::Int, cur::Int,
        move::_FDMove, nslots::Int, count_node::Int
    ) where {T}
    bins = s.data.bins
    residual = e.residual
    index = e.index
    delta = s.delta
    newidx = s.newidx
    slot = s.slot
    omega = s.precision
    acc = e.acc
    wacc = s.slot_weight
    fill!(view(acc, 1:nslots), 0.0)
    fill!(view(wacc, 1:nslots), 0.0)
    grow = move.grow
    u = move.node
    v = Int(move.var)
    c = move.cut
    left = 2u
    count = 0
    for i in eachindex(residual)
        r = residual[i]
        if prev > 0
            b = Int(index[i, prev])
            r = r + delta[b]
            residual[i] = r
            index[i, prev] = newidx[b]
        end
        b = Int(index[i, cur])
        if grow && b == u
            b = left + (bins[i, v] >= c)
            index[i, cur] = b
        end
        k = slot[b]
        acc[k] += Float64(omega[i] * r)
        wacc[k] += Float64(omega[i])
        count += b == count_node
    end
    copyto!(s.sums, 1, acc, 1, nslots)
    return count
end

# Apply the decision on the last tree and return the sum of squared residuals
# (weighted by the precisions, if any).
function _fd_finish!(e::_FDHost{T}, s::FixedDepthSampler, prev::Int) where {T}
    _fd_weighted(s) && return _fd_finish_weighted!(e, s, prev)
    residual = e.residual
    index = e.index
    delta = s.delta
    newidx = s.newidx
    ssr = 0.0
    for i in eachindex(residual)
        b = Int(index[i, prev])
        r = residual[i] + delta[b]
        residual[i] = r
        index[i, prev] = newidx[b]
        ssr += Float64(r) * Float64(r)
    end
    return ssr
end

function _fd_finish_weighted!(e::_FDHost{T}, s::FixedDepthSampler, prev::Int) where {T}
    residual = e.residual
    index = e.index
    delta = s.delta
    newidx = s.newidx
    omega = s.precision
    ssr = 0.0
    for i in eachindex(residual)
        b = Int(index[i, prev])
        r = residual[i] + delta[b]
        residual[i] = r
        index[i, prev] = newidx[b]
        ssr += Float64(omega[i]) * Float64(r) * Float64(r)
    end
    return ssr
end

# Recompute the residuals from the trees, summing over trees in order.
function _fd_refresh!(e::_FDHost{T}, s::FixedDepthSampler) where {T}
    leaf = s.leaf
    index = e.index
    for i in eachindex(e.residual)
        f = zero(T)
        for t in axes(index, 2)
            f += leaf[index[i, t], t]
        end
        e.residual[i] = e.y[i] - f
    end
    return nothing
end

_fd_residual(e::_FDHost) = copy(e.residual)
_fd_leaf_index(e::_FDHost) = copy(e.index)

# ─── Construction ───────────────────────────────────────────────────────────

function _fd_check_depth(max_depth)
    D = _check_integer("max_depth", max_depth; min = 0)
    D <= _FD_MAX_DEPTH || throw(
        ArgumentError(
            "max_depth must be at most $_FD_MAX_DEPTH for the fixed-depth model (heap arrays of " *
                "2^(max_depth + 1) - 1 nodes per tree), got $D"
        )
    )
    return D
end

function FixedDepthSampler(
        X::AbstractMatrix, y::AbstractVector; max_depth = 5,
        ntrees = 200, k = 2.0, nu = 3.0, calibration_q = 0.9, alpha = 0.95, beta = 2.0,
        min_leaf_n = 1, sigest = nothing, sample_sigma2 = true, initial_sigma2 = nothing,
        float_type = Float64, device = nothing, refresh_every = 100, seed = nothing,
        rng = nothing, cutpoints = nothing, chain::Integer = 1,
        split_prior = UniformSplitPrior(), weights = nothing, weight_convention = :precision,
        sample_leaf_scale = false
    )
    data = BARTData(X, y; float_type = float_type, cutpoints = cutpoints)
    sigest_value, _ = _resolve_sigest(X, y, sigest)
    realized_seed = _resolve_seed(seed, rng)
    return _fd_sampler(
        data, sigest_value; max_depth = max_depth, ntrees = ntrees, k = k,
        nu = nu, calibration_q = calibration_q, alpha = alpha, beta = beta,
        min_leaf_n = min_leaf_n, sample_sigma2 = sample_sigma2,
        initial_sigma2 = initial_sigma2, device = device, refresh_every = refresh_every,
        seed = realized_seed, chain = chain, split_prior = split_prior, weights = weights,
        weight_convention = weight_convention, sample_leaf_scale = sample_leaf_scale
    )
end

function _fd_sampler(
        data::BARTData{T, B}, sigest_value::Float64; max_depth, ntrees, k, nu,
        calibration_q, alpha, beta, min_leaf_n, sample_sigma2, initial_sigma2, device,
        refresh_every, seed::UInt64, chain::Integer, split_prior = UniformSplitPrior(),
        weights = nothing, weight_convention = :precision, sample_leaf_scale = false
    ) where {T, B}
    D = _fd_check_depth(max_depth)
    n = length(data.y)
    convention = _check_weight_convention(weight_convention)
    raw = weights === nothing ? nothing : _check_precision_weights(T, weights, n)
    weight_fields = weights === nothing ? (;) :
        (weights = convention, weights_sha256 = _weights_digest(weights))
    if weights !== nothing && device !== nothing
        throw(
            NotImplementedError(
                "weights", "observation weights with device = " *
                    "$(repr(device))", "weights with device = nothing (the host loops); the " *
                    "KernelAbstractions kernels sum unweighted residuals only"
            )
        )
    end
    model = gaussian_model_config(
        data; sigest = sigest_value, ntrees = ntrees, k = k,
        nu = nu, calibration_q = calibration_q, alpha = alpha, beta = beta,
        min_leaf_n = min_leaf_n, max_depth = D,
        constraint_policy = :globally_conditioned_prior,
        forced_terminal_policy = :no_grid_rule_or_max_depth,
        model_id = "fixed_depth_heap_grid_conditioned", split_prior = split_prior,
        weight_fields...
    )
    leaf_option = _leaf_scale_option("sample_leaf_scale", sample_leaf_scale)
    leaf_prior = nothing
    if leaf_option !== nothing
        leaf_prior = _realize_leaf_scale(
            leaf_option, _leaf_variance(model),
            model.response_scale
        )
        model = _with_model_fields(
            model; leaf_variance_prior = :inverse_gamma,
            leaf_variance_shape = leaf_prior[1], leaf_variance_scale = leaf_prior[2]
        )
    end
    sample_sigma2 isa Bool ||
        throw(ArgumentError("sample_sigma2 must be true or false, got $(repr(sample_sigma2))"))
    refresh = _check_integer("refresh_every", refresh_every; min = 1)
    sigma2 = initial_sigma2 === nothing ? model.sigest_transformed^2 :
        _check_positive("initial_sigma2", initial_sigma2)
    m = model.ntrees
    ninternal = _fd_ninternal(D)
    nnodes = _fd_nnodes(D)
    maxslots = 1 << D
    ncuts = Int32[length(c) for c in data.cutpoints]
    split = _FDSplit(model.split_prior, length(ncuts))
    # A predictor of fixed weight zero has no rule anywhere: it is never
    # eligible, as if it had no cutpoint.
    if model.split_prior isa FixedSplitPrior
        for v in eachindex(ncuts)
            model.split_prior.weights[v] > 0 || (ncuts[v] = 0)
        end
    end
    p_split = T[d < D ? T(model.alpha) / T(1 + d)^T(model.beta) : zero(T) for d in 0:D]
    I = _fd_index_type(D)
    engine = _fd_engine(device, T, I, data, m, maxslots)
    precision = T[]
    if raw !== nothing
        _precision_weights!(precision, raw, convention)
        # Unit precisions take the unweighted path, bit for bit.
        all(isone, precision) && empty!(precision)
    end
    count = zeros(Int32, nnodes, m)
    count[1, :] .= length(data.y)
    growable = zeros(Bool, ninternal, m)
    root_growable = D > 0 && any(>(0), ncuts)
    ninternal > 0 && (growable[1, :] .= root_growable)
    zero_move = _FDMove{T}(
        false, false, 0, 0, 0, 0, false, false, false, false, zero(T),
        zero(T)
    )
    return FixedDepthSampler{T, B, Xoshiro, typeof(engine)}(
        data, model, D, ncuts, p_split,
        zeros(Int32, ninternal, m), zeros(Int32, ninternal, m), growable,
        zeros(T, nnodes, m), count, engine, _chain_rng(seed, chain), seed, sigest_value,
        sample_sigma2, inv(T(_leaf_variance(model))), refresh, fill(zero_move, m),
        zeros(Int32, nnodes), zeros(Int32, maxslots), zeros(Float64, maxslots),
        zeros(Int, maxslots), zeros(T, maxslots), zeros(T, nnodes), Int32.(1:nnodes), Int32[], T(sigma2), 0, 0, 0, 0,
        0, split, raw, weights === nothing ? :none : convention, precision,
        zeros(Float64, maxslots), leaf_prior, _leaf_variance(model)
    )
end

# ─── Proposal (bartz propose_moves) ─────────────────────────────────────────

function _fd_propose(rng::AbstractRNG, s::_FDHeapSampler{T}, t::Int) where {T}
    ninternal = _fd_ninternal(s.max_depth)
    var = view(s.var, :, t)
    cut = view(s.cut, :, t)
    growable = view(s.growable, :, t)
    p_split = s.p_split
    total, num_growable, num_prunable = _fd_tree_counts(s, t)
    grow_allowed = num_growable > 0
    prune_allowed = ninternal > 0 && cut[1] != 0
    logu = log1p(-rand(rng, T))
    !grow_allowed && !prune_allowed && return _fd_no_move(T, num_growable, logu)
    p_grow = grow_allowed && prune_allowed ? T(0.5) : T(grow_allowed)
    grow = rand(rng, T) < p_grow
    if grow
        # bartz `choose_leaf`: a growable leaf with probability proportional to
        # the split probability of its depth (`p_propose_grow`).
        target = rand(rng, T) * total
        node = 0
        cumulative = zero(T)
        for candidate in 1:ninternal
            growable[candidate] || continue
            cumulative += p_split[_fd_depth(candidate) + 1]
            node = candidate
            cumulative > target && break
        end
        # A variable among those with an eligible cutpoint, uniformly or in
        # proportion to its split weight (bartz `choose_variable`), then one of
        # its cutpoints uniformly. The variable's proposal mass equals its
        # prior mass, so the ratio has no variable term.
        split = _fd_split(s)
        v, l, r = if split === nothing || split.kind === :uniform
            navail = _fd_num_available(var, cut, s.ncuts, node)
            _fd_nth_available(var, cut, s.ncuts, node, rand(rng, 1:navail))
        else
            _fd_weighted_available(rng, split.log_weights, var, cut, s.ncuts, node)
        end
        c = Int32(rand(rng, l:(r - Int32(1))))
        return _fd_move(s, t, true, node, v, c, logu)
    end
    # bartz `choose_leaf_parent`: uniformly among the nodes with two leaf
    # children.
    j = rand(rng, 1:num_prunable)
    node = 0
    for candidate in 1:ninternal
        if _fd_leaf_parent(cut, ninternal, candidate)
            j -= 1
            if j == 0
                node = candidate
                break
            end
        end
    end
    return _fd_move(s, t, false, node, Int(var[node]), cut[node], logu)
end

_fd_no_move(::Type{T}, num_growable::Int, logu::T) where {T} =
    _FDMove{T}(false, false, 0, 0, 0, num_growable, false, false, false, false, zero(T), logu)

# The total proposal weight of the growable leaves of tree `t`, their number,
# and the number of nodes with two leaf children.
function _fd_tree_counts(s::_FDHeapSampler{T}, t::Int) where {T}
    ninternal = _fd_ninternal(s.max_depth)
    cut = view(s.cut, :, t)
    total = zero(T)
    num_growable = 0
    num_prunable = 0
    for node in 1:ninternal
        if s.growable[node, t]
            total += s.p_split[_fd_depth(node) + 1]
            num_growable += 1
        end
        num_prunable += _fd_leaf_parent(cut, ninternal, node)
    end
    return total, num_growable, num_prunable
end

# bartz `choose_leaf`: the probability that the grow proposal picks leaf
# `node` of tree `t`, and the number of nodes with two leaf children once it
# has two (`node` becomes one, and its parent stops being one if it was).
function _fd_grow_choice(s::_FDHeapSampler{T}, t::Int, node::Int) where {T}
    ninternal = _fd_ninternal(s.max_depth)
    total, _, num_prunable = _fd_tree_counts(s, t)
    prob_choose = s.p_split[_fd_depth(node) + 1] / total
    parent = node >> 1
    cut = view(s.cut, :, t)
    after = num_prunable + 1 -
        (parent >= 1 && _fd_leaf_parent(cut, ninternal, parent) ? 1 : 0)
    return prob_choose, after
end

# bartz `choose_leaf_parent`: the probability that the grow proposal of the
# tree pruned at `node` picks `node` (its growable leaves are those of tree
# `t` less the two children, plus `node`), and the number of nodes with two
# leaf children before the prune.
function _fd_prune_choice(s::_FDHeapSampler{T}, t::Int, node::Int) where {T}
    ninternal = _fd_ninternal(s.max_depth)
    _, _, num_prunable = _fd_tree_counts(s, t)
    after = zero(T)
    for candidate in 1:ninternal
        (candidate == node || (s.growable[candidate, t] && (candidate >> 1) != node)) ||
            continue
        after += s.p_split[_fd_depth(candidate) + 1]
    end
    prob_choose = s.p_split[_fd_depth(node) + 1] / (after != 0 ? after : one(T))
    return prob_choose, num_prunable
end

#     _fd_move(s, t, grow, node, v, c, logu) -> _FDMove
#
# The move of tree `t` that grows leaf `node` with rule `(v, c)` (`grow =
# true`) or prunes `node` (`grow = false`, `v` and `c` its rule), with the
# transition and prior terms of its Metropolis-Hastings ratio. Deterministic:
# the choices are made by `_fd_propose`.
function _fd_move(
        s::_FDHeapSampler{T}, t::Int, grow::Bool, node::Int, v::Integer,
        c::Int32, logu::T
    ) where {T}
    ninternal = _fd_ninternal(s.max_depth)
    var = view(s.var, :, t)
    cut = view(s.cut, :, t)
    p_split = s.p_split
    _, num_growable, _ = _fd_tree_counts(s, t)
    prob_choose, prunable = grow ? _fd_grow_choice(s, t, node) : _fd_prune_choice(s, t, node)
    partial = _fd_partial_ratio(prob_choose, prunable, node)
    l, r = _fd_split_range(var, cut, s.ncuts, node, v)
    navail = _fd_num_available(var, cut, s.ncuts, node)
    # Eligibility of the children as leaves, ignoring row counts: another
    # variable, or room left on this one (bartz `lrt_growable`).
    rule_left = navail > 1 || l < c
    rule_right = navail > 1 || c + Int32(1) < r
    child_internal = 2node <= ninternal
    depth = _fd_depth(node)
    log_tp = _fd_log_trans_prior(
        partial, grow, num_growable, child_internal && rule_left,
        child_internal && rule_right, rule_left, rule_right, p_split[depth + 1],
        p_split[depth + 2], p_split[depth + 2]
    )
    return _FDMove{T}(
        grow, true, node, Int32(v), c, num_growable, rule_left, rule_right,
        child_internal && rule_left, child_internal && rule_right, log_tp, logu
    )
end

@inline function _fd_leaf_parent(cut::AbstractVector, ninternal::Int, node::Int)
    cut[node] == 0 && return false
    left = 2node
    return left > ninternal || (cut[left] == 0 && cut[left + 1] == 0)
end

# The leaves of tree `t` with the grow of `move` applied, in depth-first
# order, as slots: `slot[node] = k` and `slot_nodes[k] = node`.
function _fd_slots!(s::_FDHeapSampler, t::Int, move::_FDMove)
    ninternal = _fd_ninternal(s.max_depth)
    cut = view(s.cut, :, t)
    stack = s.stack
    empty!(stack)
    push!(stack, Int32(1))
    k = 0
    grown = move.grow ? move.node : 0
    while !isempty(stack)
        node = Int(pop!(stack))
        if (node <= ninternal && cut[node] != 0) || node == grown
            push!(stack, Int32(2node + 1))
            push!(stack, Int32(2node))
        else
            k += 1
            s.slot[node] = k
            s.slot_nodes[k] = node
        end
    end
    return k
end

# ─── Decision and leaves (bartz accept_move_and_sample_leaves) ─────────────

function _fd_decide!(
        s::FixedDepthSampler{T}, t::Int, move::_FDMove{T}, nslots::Int,
        count_left::Int
    ) where {T}
    rng = s.rng
    error_precision = inv(s.sigma2)
    leaf_precision = s.leaf_precision
    u = move.node
    leaf = view(s.leaf, :, t)
    count = view(s.count, :, t)
    # Counts, old values and partial-residual sums of the leaves of the grown
    # tree, read before anything is overwritten; the children of a proposed
    # grow carry the old value of the leaf they split (bartz
    # `adapt_leaf_trees_to_grow_indices`).
    sums = s.sums
    slot_count = s.slot_count
    slot_old = s.slot_old
    # With observation weights the precision total of a slot (`sum omega`)
    # takes the place of its row count in every Gaussian term
    # (design note specs/observation-weights); the row counts still decide
    # `min_leaf_n`.
    weighted = _fd_weighted(s)
    wslot = s.slot_weight
    for k in 1:nslots
        node = Int(s.slot_nodes[k])
        nb, old = _fd_node_count_old(s, t, move, node, count_left)
        slot_count[k] = nb
        slot_old[k] = old
        sums[k] = weighted ? Float64(T(sums[k]) + T(wslot[k]) * old) :
            Float64(T(sums[k]) + T(nb) * old)
    end
    acc = false
    if move.allowed
        kl = Int(s.slot[2u])
        kr = Int(s.slot[2u + 1])
        nl, nr = slot_count[kl], slot_count[kr]
        sl, sr = T(sums[kl]), T(sums[kr])
        if nl >= s.model.min_leaf_n && nr >= s.model.min_leaf_n
            llk = weighted ?
                _fd_log_likelihood_ratio(
                    (sl, sr, sl + sr),
                    (T(wslot[kl]), T(wslot[kr]), T(wslot[kl]) + T(wslot[kr])), error_precision,
                    leaf_precision
                ) :
                _fd_log_likelihood_ratio(
                    (sl, sr, sl + sr), (nl, nr, nl + nr),
                    error_precision, leaf_precision
                )
            log_ratio = move.log_trans_prior + llk
            log_ratio = move.grow ? log_ratio : -log_ratio
            acc = move.logu <= log_ratio
        end
        if move.grow
            s.grow_proposed += 1
            s.grow_accepted += acc
        else
            s.prune_proposed += 1
            s.prune_accepted += acc
        end
    end
    to_prune = u > 0 && (acc ⊻ move.grow)
    # New leaf values of the final tree, drawn in slot order; a pruned pair
    # draws once, at the slot of its left child.
    for k in 1:nslots
        node = Int(s.slot_nodes[k])
        if to_prune && (node >> 1) == u
            if node == 2u
                kr = Int(s.slot[2u + 1])
                prec = weighted ? T(wslot[k]) + T(wslot[kr]) : slot_count[k] + slot_count[kr]
                leaf[u] = _fd_draw_leaf(
                    rng, T(sums[k]) + T(sums[kr]), prec, error_precision,
                    leaf_precision
                )
                count[u] = slot_count[k] + slot_count[kr]
            end
            s.newidx[node] = u
        else
            prec = weighted ? T(wslot[k]) : slot_count[k]
            leaf[node] = _fd_draw_leaf(
                rng, T(sums[k]), prec, error_precision,
                leaf_precision
            )
            count[node] = slot_count[k]
            s.newidx[node] = node
        end
    end
    for k in 1:nslots
        node = Int(s.slot_nodes[k])
        s.delta[node] = slot_old[k] - leaf[Int(s.newidx[node])]
    end
    # The structure.
    ninternal = _fd_ninternal(s.max_depth)
    if u > 0 && acc
        if move.grow
            s.var[u, t] = move.var
            s.cut[u, t] = move.cut
            s.growable[u, t] = false
            if 2u <= ninternal
                s.growable[2u, t] = move.affluent_left
                s.growable[2u + 1, t] = move.affluent_right
            end
        else
            s.cut[u, t] = 0
            s.growable[u, t] = true
            if 2u <= ninternal
                s.growable[2u, t] = false
                s.growable[2u + 1, t] = false
            end
        end
    end
    return nothing
end

# The row count and the old leaf value of `node` in the grown version of tree
# `t`. Before `_fd_decide!` overwrites them, `count` and `leaf` hold the
# values of the tree before the move.
@inline function _fd_node_count_old(
        s::FixedDepthSampler{T}, t::Int, move::_FDMove{T},
        node::Int, count_left::Int
    ) where {T}
    u = move.node
    if move.grow && (node >> 1) == u && u > 0
        total = Int(s.count[u, t])
        return (node == 2u ? count_left : total - count_left), s.leaf[u, t]
    end
    return Int(s.count[node, t]), s.leaf[node, t]
end

@inline _fd_draw_leaf(
    rng::AbstractRNG, sum_residual::T, count::Real,
    error_precision::T, leaf_precision::T
) where {T} =
    _fd_leaf_value(sum_residual, count, error_precision, leaf_precision, randn(rng, T))

# The conditional draw of a leaf from a standard normal variate `z`: the mean
# `sum * mean_factor` plus `z * sqrt(var_post)` (bartz: `mean_post +
# centered_leaves`).
@inline function _fd_leaf_value(
        sum_residual::T, count::Real, error_precision::T,
        leaf_precision::T, z::T
    ) where {T}
    var_post, mean_factor = _fd_leaf_terms(count, error_precision, leaf_precision)
    return sum_residual * mean_factor + z * sqrt(var_post)
end

# ─── Sweeps ─────────────────────────────────────────────────────────────────

function _fd_sweep!(s::FixedDepthSampler{T}) where {T}
    m = size(s.cut, 2)
    for t in 1:m
        s.moves[t] = _fd_propose(s.rng, s, t)
    end
    prev = 0
    for t in 1:m
        move = s.moves[t]
        nslots = _fd_slots!(s, t, move)
        count_node = move.grow ? 2 * move.node : 0
        count_left = _fd_pass!(s.engine, s, prev, t, move, nslots, count_node)
        _fd_decide!(s, t, move, nslots, count_left)
        prev = t
    end
    ssr = _fd_finish!(s.engine, s, prev)
    # bartz `step`: the leaf prior, then the error, then the split
    # probabilities (each only when the model has it).
    _fd_step_leaf_variance!(s)
    if s.sample_sigma2
        sigma2 = draw_noise_variance(s.rng, s.model.nu, s.model.lambda, length(s.data.y), ssr)
        s.sigma2 = T(sigma2)
    end
    _fd_update_split!(s.rng, s)
    s.nsweeps += 1
    s.nsweeps % s.refresh_every == 0 && _fd_refresh!(s.engine, s)
    return nothing
end

"""
    sample!(sampler::FixedDepthSampler, nsweeps) -> sampler

Advance a [`FixedDepthSampler`](@ref) by `nsweeps` sweeps. A sweep proposes a
grow or prune move for every tree, then for each tree in turn accepts or
rejects its move and draws its leaves from their conditional distribution
given the other trees, and finally draws the noise variance (unless it is
fixed).

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.0:0.1:1.9), 20, 1);

julia> sampler = FixedDepthSampler(X, vec(X) .^ 2; max_depth = 2, ntrees = 5, seed = 2);

julia> sample!(sampler, 10).nsweeps
10
```
"""
function sample!(s::FixedDepthSampler, nsweeps)
    count = _check_integer("nsweeps", nsweeps; min = 0)
    for _ in 1:count
        _fd_sweep!(s)
    end
    return s
end

"""
    fitted(sampler::FixedDepthSampler) -> Vector

The current fit of a [`FixedDepthSampler`](@ref) at the training rows, in the
original units of the response.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.0:0.1:1.9), 20, 1);

julia> sampler = sample!(FixedDepthSampler(X, vec(X); max_depth = 2, ntrees = 5, seed = 2), 5);

julia> length(fitted(sampler))
20
```
"""
function fitted(s::FixedDepthSampler{T}) where {T}
    residual = _fd_residual(s.engine)
    return [
        mean_to_original(s.data.transform, s.data.y[i] - residual[i])
            for i in eachindex(residual)
    ]
end

"""
    tree_depths(sampler::FixedDepthSampler) -> Vector{Int}

The depth of each tree of a [`FixedDepthSampler`](@ref) (a root-only tree has
depth 0). Never more than its `max_depth`.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.0:0.1:1.9), 20, 1);

julia> sampler = FixedDepthSampler(X, vec(X); max_depth = 2, ntrees = 3, seed = 2);

julia> tree_depths(sampler)
3-element Vector{Int64}:
 0
 0
 0
```
"""
function tree_depths(s::FixedDepthSampler)
    ninternal = _fd_ninternal(s.max_depth)
    return [
        maximum(
            (_fd_depth(node) + 1 for node in 1:ninternal if s.cut[node, t] != 0);
            init = 0
        ) for t in axes(s.cut, 2)
    ]
end

# Recompute leaf indices, counts and residuals from the trees and compare
# them with the cached ones (tests).
function _fd_check(s::FixedDepthSampler{T}) where {T}
    bins = s.data.bins
    n = length(s.data.y)
    ninternal = _fd_ninternal(s.max_depth)
    index = _fd_leaf_index(s.engine)
    residual = _fd_residual(s.engine)
    for t in axes(s.cut, 2)
        counts = zeros(Int, _fd_nnodes(s.max_depth))
        for i in 1:n
            node = 1
            while node <= ninternal && s.cut[node, t] != 0
                node = 2node + (bins[i, s.var[node, t]] >= s.cut[node, t])
            end
            Int(index[i, t]) == node || error(
                "tree $t row $i: cached leaf " *
                    "$(Int(index[i, t])), routed $node"
            )
            counts[node] += 1
        end
        for node in eachindex(counts)
            leafnode = (node == 1 || s.cut[node >> 1, t] != 0) &&
                !(node <= ninternal && s.cut[node, t] != 0)
            leafnode || continue
            counts[node] == s.count[node, t] ||
                error(
                "tree $t node $node: cached count $(s.count[node, t]), routed " *
                    "$(counts[node])"
            )
            counts[node] >= s.model.min_leaf_n || node == 1 ||
                error("tree $t node $node holds $(counts[node]) rows")
        end
        for node in 1:ninternal
            leafnode = (node == 1 || s.cut[node >> 1, t] != 0) && s.cut[node, t] == 0
            leafnode || continue
            eligible = _fd_depth(node) < s.max_depth &&
                _fd_num_available(
                view(s.var, :, t), view(s.cut, :, t), s.ncuts,
                node
            ) > 0
            s.growable[node, t] == eligible ||
                error("tree $t node $node: cached growable $(s.growable[node, t])")
        end
    end
    worst = 0.0
    for i in 1:n
        f = 0.0
        for t in axes(s.cut, 2)
            f += Float64(s.leaf[index[i, t], t])
        end
        worst = max(worst, abs(Float64(s.data.y[i]) - f - Float64(residual[i])))
    end
    return worst
end

# ─── Prediction ─────────────────────────────────────────────────────────────

# Sum over trees, in tree order and in `T`, of the leaf value at row `i` of
# `bins` (the same order as the device kernel of the extension).
@inline function _fd_forest_value(
        bins::AbstractMatrix, i::Integer, var::AbstractArray,
        cut::AbstractArray, leaf::AbstractArray{T}, d::Integer, ninternal::Int
    ) where {T}
    f = zero(T)
    for t in axes(cut, 2)
        node = 1
        while node <= ninternal && cut[node, t, d] != 0
            node = 2node + (bins[i, var[node, t, d]] >= cut[node, t, d])
        end
        f += leaf[node, t, d]
    end
    return f
end

# ─── Fits ───────────────────────────────────────────────────────────────────

"""
    FixedDepthFit

What [`bart_fixed_depth`](@ref) returns: the retained draws of the
fixed-depth model ([`FixedDepthSampler`](@ref)).

- `data`, `model`: the training [`BARTData`](@ref) and the
  [`GaussianModelConfig`](@ref) (its `max_depth`, `min_leaf_n` and
  `constraint_policy = :globally_conditioned_prior` state the tree prior).
- `max_depth`: the maximum depth, a property of the model.
- `var`, `cut`, `leaf`: the trees of every draw in heap layout, arrays of
  size `(2^max_depth - 1, ntrees, ndraws)`, `(2^max_depth - 1, ntrees,
  ndraws)` and `(2^(max_depth + 1) - 1, ntrees, ndraws)` (leaves on the
  transformed scale; `cut = 0` marks a leaf). Draw `d` is draw
  `(d - 1) % nsave + 1` of chain `(d - 1) ÷ nsave + 1`.
- `sigma`: the noise standard deviation in original units, `nsave × nchains`.
- `seed`, `nsave`, `nburn`, `nthin`, `nchains`, `device` (a description of
  the engine that ran the chains: `"host"`, or `"KernelAbstractions "` and
  the backend name or names; a device list does not change the draws).
- `move_counts`: grow and prune moves proposed and accepted in each chain
  over the sweeps after burn-in (vectors with one entry per chain), read by
  [`acceptance_rates`](@ref); `nothing` for a fit loaded from a record of
  fit format 3, which did not keep them.
- `split_probabilities`, `concentration`: under a
  [`DirichletSplitPrior`](@ref), the `nsave × nchains × G` draws of the group
  probabilities and the `nsave × nchains` draws of the concentration;
  `nothing` otherwise.
- `weights`, `weight_convention`: the observation weights as supplied and
  their convention, or `nothing` and `:none`. With weights, `sigma` is the
  noise standard deviation of a row of unit precision.
- `leaf_variance`: with `sample_leaf_scale`, the `nsave × nchains` draws of
  the leaf variance on the transformed scale; `nothing` otherwise.

Use `predict(fit, X)`, [`fitted`](@ref fitted(::FixedDepthFit)) and
[`sigma`](@ref).

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.0:0.05:1.95), 40, 1);

julia> fit = bart_fixed_depth(X, sin.(3 .* vec(X)); max_depth = 3, ntrees = 10,
           nburn = 20, nsave = 20, seed = 5)
FixedDepthFit(20 draws x 1 chains, 10 trees of maximum depth 3, Float64)

julia> size(fit.leaf), size(sigma(fit))
((15, 10, 20), (20, 1))
```
"""
struct FixedDepthFit{T <: AbstractFloat, B <: Unsigned}
    data::BARTData{T, B}
    model::GaussianModelConfig
    max_depth::Int
    var::Array{Int32, 3}
    cut::Array{Int32, 3}
    leaf::Array{T, 3}
    sigma::Matrix{T}
    seed::UInt64
    nsave::Int
    nburn::Int
    nthin::Int
    nchains::Int
    device::String
    move_counts::Union{
        Nothing, NamedTuple{
            (
                :grow_proposed, :grow_accepted, :prune_proposed,
                :prune_accepted,
            ), NTuple{4, Vector{Int}},
        },
    }
    # Backlog gap 7 (fit format 5).
    split_probabilities::Union{Nothing, Array{Float64, 3}}
    concentration::Union{Nothing, Matrix{Float64}}
    weights::Union{Nothing, Vector{T}}
    weight_convention::Symbol
    leaf_variance::Union{Nothing, Matrix{Float64}}
end

function Base.show(io::IO, fit::FixedDepthFit{T}) where {T}
    print(
        io, "FixedDepthFit(", fit.nsave, " draws x ", fit.nchains, " chains, ",
        size(fit.cut, 2), " trees of maximum depth ", fit.max_depth, ", ", T, ")"
    )
    return nothing
end

"""
    bart_fixed_depth(X, y; nburn = 1000, nsave = 1000, nthin = 1, nchains = 1,
                     kwargs...) -> FixedDepthFit

Fit the fixed-depth model of [`FixedDepthSampler`](@ref), whose keywords are
accepted (`max_depth = 5` by default; the depth limit is part of the model).
Each chain runs `nburn` sweeps that are discarded and then keeps `nsave`
draws, one every `nthin` sweeps, as [`bart`](@ref) does. Chain `c` uses the
random stream of `(seed, c)`. With `device = nothing` and more than one
thread the chains run in parallel; with a device, or a list of devices that
share the rows, they run one after another.
Without `seed` or `rng` the run is unseeded and the seed it drew is recorded
in the fit.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.0:0.025:1.975), 80, 1);

julia> fit = bart_fixed_depth(X, ifelse.(vec(X) .< 1, -1.0, 1.0); max_depth = 2,
           ntrees = 20, nburn = 100, nsave = 100, nchains = 2, seed = 11);

julia> f = predict(fit, [0.5; 1.5;;]);

julia> f[1] < -0.8 && f[2] > 0.8
true
```
"""
function bart_fixed_depth(
        X::AbstractMatrix, y::AbstractVector; nburn = 1000, nsave = 1000,
        nthin = 1, nchains = 1, seed = nothing, rng = nothing, float_type = Float64,
        cutpoints = nothing, sigest = nothing, device = nothing, kwargs...
    )
    for key in keys(kwargs)
        key === :chain && throw(
            ArgumentError(
                "chain is an option of FixedDepthSampler and cannot be passed to " *
                    "bart_fixed_depth, got chain = $(repr(kwargs[key]))"
            )
        )
    end
    draws = _check_integer("nsave", nsave; min = 1)
    warmup = _check_integer("nburn", nburn; min = 0)
    step = _check_integer("nthin", nthin; min = 1)
    chains = _check_integer("nchains", nchains; min = 1)
    data = BARTData(X, y; float_type = float_type, cutpoints = cutpoints)
    sigest_value, _ = _resolve_sigest(X, y, sigest)
    realized_seed = _resolve_seed(seed, rng)
    samplers = [
        _fd_sampler(
            data, sigest_value; seed = realized_seed, chain = c,
            device = device, _fd_sampler_defaults(kwargs)...
        ) for c in 1:chains
    ]
    first = samplers[1]
    T = eltype(data.y)
    D = first.max_depth
    m = size(first.cut, 2)
    var = zeros(Int32, _fd_ninternal(D), m, draws * chains)
    cut = zeros(Int32, _fd_ninternal(D), m, draws * chains)
    leaf = zeros(T, _fd_nnodes(D), m, draws * chains)
    sigmas = Matrix{T}(undef, draws, chains)
    dirichlet = first.split.kind === :dirichlet
    G = dirichlet ? length(first.split.state.log_s) : 0
    split_draws = dirichlet ? zeros(Float64, draws, chains, G) : nothing
    concentration = dirichlet ? zeros(Float64, draws, chains) : nothing
    leaf_variance = first.leaf_prior === nothing ? nothing : zeros(Float64, draws, chains)
    scale = data.transform.scale
    # Move counts over the saved sweeps: each chain's counters after its
    # burn-in are subtracted at the end (the counters are only read).
    counts_after_burn = [zeros(Int, 4) for _ in 1:chains]
    run_chain = function (c)
        s = samplers[c]
        sample!(s, warmup)
        counts_after_burn[c] .= (
            s.grow_proposed, s.grow_accepted, s.prune_proposed,
            s.prune_accepted,
        )
        for d in 1:draws
            sample!(s, step)
            slot = (c - 1) * draws + d
            var[:, :, slot] .= s.var
            cut[:, :, slot] .= s.cut
            leaf[:, :, slot] .= s.leaf
            sigmas[d, c] = scale * sqrt(s.sigma2)
            if split_draws !== nothing
                for g in 1:G
                    split_draws[d, c, g] = exp(s.split.state.log_s[g])
                end
                concentration[d, c] = s.split.state.concentration
            end
            leaf_variance === nothing || (leaf_variance[d, c] = s.leaf_variance)
        end
        return nothing
    end
    if device === nothing && chains > 1 && Threads.nthreads() > 1
        tasks = [Threads.@spawn run_chain(c) for c in 1:chains]
        for task in tasks
            try
                fetch(task)
            catch err
                err isa TaskFailedException ? throw(err.task.exception) : rethrow()
            end
        end
    else
        foreach(run_chain, 1:chains)
    end
    move_counts = (
        grow_proposed = [samplers[c].grow_proposed - counts_after_burn[c][1] for c in 1:chains],
        grow_accepted = [samplers[c].grow_accepted - counts_after_burn[c][2] for c in 1:chains],
        prune_proposed = [samplers[c].prune_proposed - counts_after_burn[c][3] for c in 1:chains],
        prune_accepted = [samplers[c].prune_accepted - counts_after_burn[c][4] for c in 1:chains],
    )
    return FixedDepthFit{T, eltype(data.bins)}(
        data, first.model, D, var, cut, leaf,
        sigmas, realized_seed, draws, warmup, step, chains, _fd_engine_name(first.engine),
        move_counts, split_draws, concentration, first.weights, first.weight_convention,
        leaf_variance
    )
end

const _FD_SAMPLER_KEYWORDS = (
    :max_depth, :ntrees, :k, :nu, :calibration_q, :alpha,
    :beta, :min_leaf_n, :sample_sigma2, :initial_sigma2, :refresh_every, :split_prior,
    :weights, :weight_convention, :sample_leaf_scale,
)

function _fd_sampler_defaults(kwargs)
    for key in keys(kwargs)
        key in _FD_SAMPLER_KEYWORDS || throw(
            ArgumentError(
                "unsupported keyword $key = $(repr(kwargs[key])) for bart_fixed_depth; supported: " *
                    "nburn, nsave, nthin, nchains, seed, rng, float_type, cutpoints, sigest, device, " *
                    join(_FD_SAMPLER_KEYWORDS, ", ")
            )
        )
    end
    return (;
        max_depth = 5, ntrees = 200, k = 2.0, nu = 3.0, calibration_q = 0.9,
        alpha = 0.95, beta = 2.0, min_leaf_n = 1, sample_sigma2 = true,
        initial_sigma2 = nothing, refresh_every = 100, split_prior = UniformSplitPrior(),
        weights = nothing, weight_convention = :precision, sample_leaf_scale = false,
        kwargs...,
    )
end

# The transformed-scale forest values of every draw at the rows of `bins`,
# `nrows × ndraws`. The extension adds a method for KernelAbstractions
# backends; every method sums over trees in tree order in `T`.
function _fd_forest_draws(device, fit::FixedDepthFit{T}, bins::AbstractMatrix) where {T}
    device === nothing || _fd_engine(device, T, UInt8, fit.data, 0, 0)
    return _fd_forest_draws_host(fit, bins)
end

# A device list (backlog gap 21): contiguous blocks of rows, one per device.
# Every row is computed as on a single device, so the result is the same bit
# for bit.
function _fd_forest_draws(
        device::_FDDeviceList, fit::FixedDepthFit{T},
        bins::AbstractMatrix
    ) where {T}
    devices = _fd_check_device_list(device)
    nrows = size(bins, 1)
    ndraws = size(fit.leaf, 3)
    out = Matrix{T}(undef, nrows, ndraws)
    base, extra = divrem(nrows, length(devices))
    start = 1
    for (j, d) in enumerate(devices)
        len = base + (j <= extra ? 1 : 0)
        rows = start:(start + len - 1)
        len > 0 && (out[rows, :] = _fd_forest_draws(d, fit, bins[rows, :]))
        start += len
    end
    return out
end

function _fd_forest_draws_host(fit::FixedDepthFit{T}, bins::AbstractMatrix) where {T}
    nrows = size(bins, 1)
    ndraws = size(fit.leaf, 3)
    ninternal = _fd_ninternal(fit.max_depth)
    out = Matrix{T}(undef, nrows, ndraws)
    for d in 1:ndraws, i in 1:nrows
        out[i, d] = _fd_forest_value(bins, i, fit.var, fit.cut, fit.leaf, d, ninternal)
    end
    return out
end

"""
    predict(fit::FixedDepthFit, Xnew; draws = false, device = nothing)

The regression function of a fixed-depth fit at the rows of `Xnew`, in the
original units of the response: the posterior mean, or with `draws = true`
the array of draws of size `(nsave, nchains, nrows)`. `Xnew` is binned on the
training grids and routed by the training rule.

With `device` set to a KernelAbstractions backend (package extension) the
sums over trees run as a kernel on that device. Each draw is the sum over
trees in tree order in the fit's float type on every backend, so the draws
equal those computed on the host bit for bit. A list of backends splits the
rows of `Xnew` into contiguous blocks, one per device, with the same result.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.0:0.05:1.95), 40, 1);

julia> fit = bart_fixed_depth(X, sin.(3 .* vec(X)); max_depth = 3, ntrees = 10,
           nburn = 10, nsave = 10, seed = 3);

julia> size(predict(fit, X)), size(predict(fit, X; draws = true))
((40,), (10, 1, 40))
```
"""
function predict(fit::FixedDepthFit, Xnew; draws::Bool = false, device = nothing)
    Xnew isa AbstractMatrix || throw(
        ArgumentError(
            "Xnew must be a matrix with the $(size(fit.data.bins, 2)) columns of X, got " *
                "$(typeof(Xnew))"
        )
    )
    size(Xnew, 2) == size(fit.data.bins, 2) || throw(
        ArgumentError(
            "Xnew must have the $(size(fit.data.bins, 2)) columns of X, got size $(size(Xnew))"
        )
    )
    bins = bin_predictors(fit.data, Xnew)
    values = _fd_forest_draws(device, fit, bins)
    return _fd_original(fit, values, draws)
end

function _fd_original(fit::FixedDepthFit{T}, values::Matrix{T}, draws::Bool) where {T}
    transform = fit.data.transform
    nrows = size(values, 1)
    if draws
        out = Array{T, 3}(undef, fit.nsave, fit.nchains, nrows)
        for i in 1:nrows, c in 1:fit.nchains, d in 1:fit.nsave
            out[d, c, i] = mean_to_original(transform, values[i, (c - 1) * fit.nsave + d])
        end
        return out
    end
    ndraws = size(values, 2)
    return [
        mean_to_original(transform, T(sum(Float64, view(values, i, :)) / ndraws))
            for i in 1:nrows
    ]
end

"""
    fitted(fit::FixedDepthFit; device = nothing) -> Vector

The posterior mean of the regression function at the training rows of a
[`FixedDepthFit`](@ref), in original units: `predict` on the training
design, computed from the stored trees.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.0:0.05:1.95), 40, 1);

julia> fit = bart_fixed_depth(X, vec(X); max_depth = 2, ntrees = 5, nburn = 5, nsave = 5,
           seed = 3);

julia> length(fitted(fit))
40
```
"""
function fitted(fit::FixedDepthFit{T}; device = nothing) where {T}
    return _fd_original(fit, _fd_forest_draws(device, fit, fit.data.bins), false)
end

"""
    sigma(fit::FixedDepthFit) -> Matrix

The draws of the noise standard deviation of a [`FixedDepthFit`](@ref) in
original units, `nsave × nchains` (a copy).

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.0:0.05:1.95), 40, 1);

julia> fit = bart_fixed_depth(X, vec(X); max_depth = 2, ntrees = 5, nburn = 5, nsave = 5,
           nchains = 2, seed = 3);

julia> size(sigma(fit))
(5, 2)
```
"""
sigma(fit::FixedDepthFit) = copy(fit.sigma)
