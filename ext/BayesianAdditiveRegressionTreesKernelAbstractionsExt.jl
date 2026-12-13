# KernelAbstractions backends of the fixed-depth model (milestone M9), its
# rows split across several devices (backlog gap 21, sharded section), the
# multivariate fixed-depth model (decision 0021 item 5a, in
# BayesianAdditiveRegressionTreesKernelAbstractionsExt/multivariate.jl), and
# MIA prediction (backlog gap 21, at the end of this file): the
# row loops of the sampler and the sums over trees of prediction, as kernels
# that run on any KernelAbstractions backend. Developed and tested on Apple
# Metal (`Metal.MetalBackend()`, Float32 only) and on the CPU backend
# (`KernelAbstractions.CPU()`). Other backends are untested.
#
# The device design follows bartz 0.14.0 (https://github.com/bartz-org/bartz,
# Copyright (c) 2024-2026 The Bartz Contributors, MIT License; notice in
# THIRD_PARTY_NOTICES.md): an integer leaf index per row and tree, updated in
# place by the accepted move, and per-leaf sums of the residuals by a
# reduction over the rows. Unlike bartz, the decision on each tree (ratio,
# acceptance, leaf draws) is made on the host from the reduced sums, and every
# reduction has a fixed order: each work item sums its rows (a grid-stride
# loop) in order, the items of a work group are combined by a fixed binary
# tree, and the host adds the group totals in group order. The number of
# groups depends only on the number of rows. A seed therefore gives the same
# chain, bit for bit, on every backend whose arithmetic is IEEE on `+` and `-`.
# Provenance: design note provenance/fixed-depth-heap-sampler.

module BayesianAdditiveRegressionTreesKernelAbstractionsExt

using BayesianAdditiveRegressionTrees
using KernelAbstractions
const BART = BayesianAdditiveRegressionTrees
const KA = KernelAbstractions

const _WG = 256

# Work groups for `n` rows: a function of `n` only, so that the order of every
# reduction is the same on every backend.
_fd_ngroups(n::Int) = clamp(cld(n, _WG * 16), 1, 1024)

struct _FDKernel{T, I, BK, VT, MI, MB, VI, MT, MT2} <: BART._FDEngine
    backend::BK
    y::VT
    residual::VT
    index::MI
    bins::MB
    params::VI          # 8 integers: prev, cur, grow, node, var, cut, count node, slots
    tables::VI          # node -> slot (current tree), then node -> final node (previous)
    delta::VT           # node -> residual increment (previous tree)
    partial::MT         # slot x group sums
    partial_count::VI   # group counts
    leafbuf::MT2        # nnodes x ntrees leaf values, for the residual refresh
    hparams::Vector{Int32}
    htables::Vector{Int32}
    hpartial::Matrix{T}
    hcount::Vector{Int32}
    ngroups::Int
    nnodes::Int
end

BART._fd_engine_name(e::_FDKernel) = "KernelAbstractions " * string(nameof(typeof(e.backend)))

function _fd_check_backend(device::KA.Backend, ::Type{T}) where {T}
    T === Float64 && !KA.supports_float64(device) && throw(
        ArgumentError(
            "device $(nameof(typeof(device))) has no Float64 support; use float_type = Float32"
        )
    )
    return nothing
end

function BART._fd_engine(
        device::KA.Backend, ::Type{T}, ::Type{I}, data::BART.BARTData,
        ntrees::Int, maxslots::Int
    ) where {T, I}
    n = length(data.y)
    return _fd_kernel_engine(
        device, T, I, data.y, data.bins, ntrees, maxslots,
        _fd_ngroups(n)
    )
end

# The engine of one device holding the rows `y`, `bins` and running `ngroups`
# work groups over them (a grid-stride loop of stride `ngroups * _WG`).
function _fd_kernel_engine(
        device::KA.Backend, ::Type{T}, ::Type{I}, yrows::AbstractVector,
        binrows::AbstractMatrix, ntrees::Int, maxslots::Int, ngroups::Int
    ) where {T, I}
    _fd_check_backend(device, T)
    n = length(yrows)
    # `maxslots = 2^max_depth`, the most leaves a tree can have.
    nnodes = BART._fd_nnodes(trailing_zeros(maxslots))
    upload(x) = (a = KA.allocate(device, eltype(x), size(x)); copyto!(a, x); a)
    y = upload(Vector{T}(yrows))
    residual = upload(Vector{T}(yrows))
    index = upload(fill(one(I), n, ntrees))
    bins = upload(Matrix(binrows))
    params = KA.zeros(device, Int32, 8)
    tables = KA.zeros(device, Int32, 2 * nnodes)
    delta = KA.zeros(device, T, nnodes)
    partial = KA.zeros(device, T, max(maxslots, 1), ngroups)
    partial_count = KA.zeros(device, Int32, ngroups)
    leafbuf = KA.zeros(device, T, nnodes, ntrees)
    KA.synchronize(device)
    return _FDKernel{
        T, I, typeof(device), typeof(y), typeof(index), typeof(bins),
        typeof(params), typeof(partial), typeof(leafbuf),
    }(
        device, y, residual, index, bins,
        params, tables, delta, partial, partial_count, leafbuf, zeros(Int32, 8),
        zeros(Int32, 2 * nnodes), zeros(T, max(maxslots, 1), ngroups), zeros(Int32, ngroups),
        ngroups, nnodes
    )
end

# One pass over the rows. `MODE = 0`: apply the decision on the previous tree
# (if `prev > 0`), then route the current tree through its proposed grow and
# sum the residuals by slot, counting the rows of `count_node`. `MODE = 1`:
# apply the decision on the previous tree and sum the squared residuals.
@kernel function _fd_pass_kernel!(
        partial, partial_count, residual, index, @Const(bins),
        @Const(params), @Const(tables), @Const(delta), n::Int, G::Int, nnodes::Int, ::Val{S},
        ::Val{W}, ::Val{MODE}
    ) where {S, W, MODE}
    lid = @index(Local, Linear)
    gid = @index(Group, Linear)
    item = @index(Global, Linear)
    prev = Int(params[1])
    cur = Int(params[2])
    grow = params[3] != 0
    u = Int(params[4])
    v = Int(params[5])
    c = params[6]
    count_node = Int(params[7])
    nslots = Int(params[8])
    acc = @private eltype(partial) (S,)
    for k in 1:S
        acc[k] = zero(eltype(partial))
    end
    count = Int32(0)
    i = item
    while i <= n
        r = residual[i]
        if prev > 0
            b = Int(index[i, prev])
            r = r + delta[b]
            residual[i] = r
            index[i, prev] = tables[nnodes + b] % eltype(index)
        end
        if MODE == 0
            b = Int(index[i, cur])
            if grow && b == u
                b = 2u + (bins[i, v] >= c ? 1 : 0)
                index[i, cur] = b % eltype(index)
            end
            k = Int(tables[b])
            acc[k] = acc[k] + r
            count += b == count_node ? Int32(1) : Int32(0)
        else
            square = r * r
            acc[1] = acc[1] + square
        end
        i += G
    end
    buf = @localmem eltype(partial) (W,)
    cbuf = @localmem Int32 (W,)
    nred = MODE == 0 ? nslots : 1
    for k in 1:nred
        buf[lid] = acc[k]
        @synchronize
        stride = W ÷ 2
        while stride >= 1
            if lid <= stride
                buf[lid] = buf[lid] + buf[lid + stride]
            end
            @synchronize
            stride = stride ÷ 2
        end
        if lid == 1
            partial[k, gid] = buf[1]
        end
        @synchronize
    end
    cbuf[lid] = count
    @synchronize
    stride = W ÷ 2
    while stride >= 1
        if lid <= stride
            cbuf[lid] = cbuf[lid] + cbuf[lid + stride]
        end
        @synchronize
        stride = stride ÷ 2
    end
    if lid == 1
        partial_count[gid] = cbuf[1]
    end
end

# Upload the tables of one pass and launch its kernel, without waiting.
function _fd_start!(
        e::_FDKernel{T}, s, prev::Int, cur::Int, move, nslots::Int,
        count_node::Int, mode::Int
    ) where {T}
    hp = e.hparams
    hp[1] = prev
    hp[2] = cur
    hp[3] = move === nothing ? 0 : Int32(move.grow)
    hp[4] = move === nothing ? 0 : move.node
    hp[5] = move === nothing ? 0 : move.var
    hp[6] = move === nothing ? 0 : move.cut
    hp[7] = count_node
    hp[8] = nslots
    nnodes = e.nnodes
    copyto!(e.htables, 1, s.slot, 1, nnodes)
    copyto!(e.htables, nnodes + 1, s.newidx, 1, nnodes)
    copyto!(e.params, hp)
    copyto!(e.tables, e.htables)
    copyto!(e.delta, s.delta)
    S = size(e.partial, 1)
    kernel! = _fd_pass_kernel!(e.backend, _WG)
    kernel!(
        e.partial, e.partial_count, e.residual, e.index, e.bins, e.params, e.tables,
        e.delta, length(e.y), e.ngroups * _WG, nnodes, Val(S), Val(_WG), Val(mode);
        ndrange = e.ngroups * _WG
    )
    return nothing
end

# Wait for the pass and copy its group totals to the host.
function _fd_collect!(e::_FDKernel)
    KA.synchronize(e.backend)
    copyto!(e.hpartial, e.partial)
    copyto!(e.hcount, e.partial_count)
    return nothing
end

# The totals over the rows of every engine in `engines`, added in Float64 in
# engine order and, within an engine, in group order: one device, or the
# shards of a device list in the order of the list (backlog gap 21).
function _fd_fold_sums!(sums::Vector{Float64}, engines, nslots::Int)
    for k in 1:nslots
        total = 0.0
        for e in engines
            total = _fd_add_groups(total, e, k)
        end
        sums[k] = total
    end
    count = 0
    for e in engines
        for g in 1:e.ngroups
            count += Int(e.hcount[g])
        end
    end
    return count
end

# `total` plus the group totals of slot `k` of one engine, in group order (a
# function barrier for the shards of a list, whose types may differ).
function _fd_add_groups(total::Float64, e::_FDKernel, k::Int)
    for g in 1:e.ngroups
        total += Float64(e.hpartial[k, g])
    end
    return total
end

function BART._fd_pass!(
        e::_FDKernel{T}, s::BART.FixedDepthSampler, prev::Int, cur::Int,
        move::BART._FDMove, nslots::Int, count_node::Int
    ) where {T}
    _fd_start!(e, s, prev, cur, move, nslots, count_node, 0)
    _fd_collect!(e)
    return _fd_fold_sums!(s.sums, (e,), nslots)
end

function BART._fd_finish!(e::_FDKernel{T}, s::BART.FixedDepthSampler, prev::Int) where {T}
    _fd_start!(e, s, prev, 0, nothing, 1, 0, 1)
    _fd_collect!(e)
    return _fd_fold_ssr((e,))
end

function _fd_fold_ssr(engines)
    total = 0.0
    for e in engines
        total = _fd_add_groups(total, e, 1)
    end
    return total
end

@kernel function _fd_refresh_kernel!(
        residual, @Const(y), @Const(index), @Const(leaf),
        ntrees::Int
    )
    i = @index(Global, Linear)
    f = zero(eltype(residual))
    for t in 1:ntrees
        f = f + leaf[Int(index[i, t]), t]
    end
    residual[i] = y[i] - f
end

function BART._fd_refresh!(e::_FDKernel{T}, s::BART.FixedDepthSampler) where {T}
    copyto!(e.leafbuf, s.leaf)
    kernel! = _fd_refresh_kernel!(e.backend, _WG)
    kernel!(e.residual, e.y, e.index, e.leafbuf, size(s.leaf, 2); ndrange = length(e.y))
    KA.synchronize(e.backend)
    return nothing
end

function BART._fd_residual(e::_FDKernel)
    KA.synchronize(e.backend)
    return Array(e.residual)
end

function BART._fd_leaf_index(e::_FDKernel)
    KA.synchronize(e.backend)
    return Array(e.index)
end

# ─── Rows split across several devices (backlog gap 21) ────────────────────
# bartz shards the rows over the `data` axis of a device mesh, sums the
# residuals by leaf on each device and adds the per-device sums (`psum`); the
# trees and the decisions are replicated. Here the decisions are on the host
# already, so a device list needs only the row passes split. The split is
# made along the work groups of the single-device kernel: the `ngroups`
# groups of `n` rows (a function of `n` only) are divided into contiguous
# blocks, one per device, and a device holds exactly the rows that its groups
# visit, in row order. Its grid-stride loop of stride `ngroups_d * _WG` then
# visits, item by item, the rows that the single-device loop of stride
# `ngroups * _WG` visits, in the same order: row `i = q G + a + r + 1` (`G`
# the single-device stride, `a` the first item of the block before the
# device's first group, `0 <= r < G_d`) is local row `q G_d + r + 1`, and
# every cycle `q` but the last is complete. Each group total is therefore the
# same floating-point sum, and the host adds the group totals in global group
# order, so the chain equals the single-device chain bit for bit.
# Provenance: design note provenance/fixed-depth-sharded-rows.

BART._fd_is_backend(::KA.Backend) = true

struct _FDShards{T, I} <: BART._FDEngine
    shards::Vector{_FDKernel}
    rows::Vector{Vector{Int}}   # the global rows of each shard, in local order
    n::Int
    ntrees::Int
end

function BART._fd_engine_name(e::_FDShards)
    names = [string(nameof(typeof(shard.backend))) for shard in e.shards]
    k = length(names)
    return "KernelAbstractions " * join(names, " + ") * " (rows split over " * string(k) *
        (k == 1 ? " device)" : " devices)")
end

# The rows of the work groups `groups` of the single-device kernel over `n`
# rows with `ngroups` groups, in row order.
function _fd_shard_rows(n::Int, ngroups::Int, groups::UnitRange{Int})
    G = ngroups * _WG
    a = (first(groups) - 1) * _WG
    b = last(groups) * _WG
    return [i for i in 1:n if a <= (i - 1) % G < b]
end

# Contiguous blocks of groups, as even as possible, the larger ones first.
function _fd_group_blocks(ngroups::Int, ndevices::Int)
    base, extra = divrem(ngroups, ndevices)
    blocks = UnitRange{Int}[]
    start = 1
    for d in 1:ndevices
        len = base + (d <= extra ? 1 : 0)
        push!(blocks, start:(start + len - 1))
        start += len
    end
    return blocks
end

function BART._fd_sharded_engine(
        devices::Vector{Any}, ::Type{T}, ::Type{I},
        data::BART.BARTData, ntrees::Int, maxslots::Int
    ) where {T, I}
    n = length(data.y)
    ngroups = _fd_ngroups(n)
    ndevices = length(devices)
    ndevices <= ngroups || throw(
        ArgumentError(
            "device lists $ndevices devices, but the $n training rows make $ngroups work " *
                "group$(ngroups == 1 ? "" : "s") (one per $(_WG * 16) rows, at most 1024) and each " *
                "device needs at least one, so at most $ngroups device$(ngroups == 1 ? "" : "s") " *
                "can share these rows; pass a single device or a shorter list"
        )
    )
    shards = _FDKernel[]
    rows = Vector{Int}[]
    for (device, groups) in zip(devices, _fd_group_blocks(ngroups, ndevices))
        r = _fd_shard_rows(n, ngroups, groups)
        push!(
            shards, _fd_kernel_engine(
                device, T, I, view(data.y, r), view(data.bins, r, :),
                ntrees, maxslots, length(groups)
            )
        )
        push!(rows, r)
    end
    return _FDShards{T, I}(shards, rows, n, ntrees)
end

function BART._fd_pass!(
        e::_FDShards, s::BART.FixedDepthSampler, prev::Int, cur::Int,
        move::BART._FDMove, nslots::Int, count_node::Int
    )
    for shard in e.shards
        _fd_start!(shard, s, prev, cur, move, nslots, count_node, 0)
    end
    foreach(_fd_collect!, e.shards)
    return _fd_fold_sums!(s.sums, e.shards, nslots)
end

function BART._fd_finish!(e::_FDShards, s::BART.FixedDepthSampler, prev::Int)
    for shard in e.shards
        _fd_start!(shard, s, prev, 0, nothing, 1, 0, 1)
    end
    foreach(_fd_collect!, e.shards)
    return _fd_fold_ssr(e.shards)
end

function BART._fd_refresh!(e::_FDShards, s::BART.FixedDepthSampler)
    for shard in e.shards
        copyto!(shard.leafbuf, s.leaf)
        kernel! = _fd_refresh_kernel!(shard.backend, _WG)
        kernel!(
            shard.residual, shard.y, shard.index, shard.leafbuf, size(s.leaf, 2);
            ndrange = length(shard.y)
        )
    end
    foreach(shard -> KA.synchronize(shard.backend), e.shards)
    return nothing
end

function BART._fd_residual(e::_FDShards{T}) where {T}
    out = Vector{T}(undef, e.n)
    for (shard, r) in zip(e.shards, e.rows)
        out[r] = BART._fd_residual(shard)
    end
    return out
end

function BART._fd_leaf_index(e::_FDShards{T, I}) where {T, I}
    out = Matrix{I}(undef, e.n, e.ntrees)
    for (shard, r) in zip(e.shards, e.rows)
        out[r, :] = BART._fd_leaf_index(shard)
    end
    return out
end

# ─── Prediction ─────────────────────────────────────────────────────────────

@kernel function _fd_predict_kernel!(
        out, @Const(bins), @Const(var), @Const(cut),
        @Const(leaf), ninternal::Int, ntrees::Int
    )
    i, d = @index(Global, NTuple)
    f = zero(eltype(out))
    for t in 1:ntrees
        node = 1
        while node <= ninternal && cut[node, t, d] != 0
            node = 2node + (bins[i, Int(var[node, t, d])] >= cut[node, t, d] ? 1 : 0)
        end
        f = f + leaf[node, t, d]
    end
    out[i, d] = f
end

function BART._fd_forest_draws(
        device::KA.Backend, fit::BART.FixedDepthFit{T},
        bins::AbstractMatrix
    ) where {T}
    _fd_check_backend(device, T)
    upload(x) = (a = KA.allocate(device, eltype(x), size(x)); copyto!(a, x); a)
    nrows = size(bins, 1)
    ndraws = size(fit.leaf, 3)
    out = KA.zeros(device, T, nrows, ndraws)
    kernel! = _fd_predict_kernel!(device)
    kernel!(
        out, upload(Matrix(bins)), upload(fit.var), upload(fit.cut), upload(fit.leaf),
        BART._fd_ninternal(fit.max_depth), size(fit.leaf, 2); ndrange = (nrows, ndraws)
    )
    KA.synchronize(device)
    return Array(out)
end

# ─── The multivariate model (decision 0021 item 5a) ─────────────────────────

include(joinpath("BayesianAdditiveRegressionTreesKernelAbstractionsExt", "multivariate.jl"))

# ─── Prediction of an MIA fit (backlog gap 21) ──────────────────────────────
# The rules are compared as integer ranks computed on the host
# (src/mia_device.jl), so the path of a row is the host's on every device;
# the sum over trees is made from zero in tree order in `T`, as on the host.
# Provenance: design note provenance/mia-device-prediction.

@kernel function _mia_predict_kernel!(
        out, @Const(rank), @Const(var), @Const(cutrank),
        @Const(missleft), @Const(left), @Const(right), @Const(value), @Const(start), ntrees::Int
    )
    i, d = @index(Global, NTuple)
    f = zero(eltype(out))
    for t in 1:ntrees
        k = Int(start[t, d])
        node = k
        while left[node] != 0
            r = rank[i, Int(var[node])]
            goleft = r == 0 ? missleft[node] != 0 : r <= cutrank[node]
            node = k + Int(goleft ? left[node] : right[node])
        end
        f = f + value[node]
    end
    out[i, d] = f
end

function BART._mia_device_values(device::KA.Backend, enc::BART._MIAEncoded{T}) where {T}
    _fd_check_backend(device, T)
    upload(x) = (a = KA.allocate(device, eltype(x), size(x)); copyto!(a, x); a)
    nrows = size(enc.rank, 1)
    ntrees, ndraws = size(enc.start)
    out = KA.zeros(device, T, nrows, ndraws)
    (nrows == 0 || ndraws == 0) && return Array(out)
    kernel! = _mia_predict_kernel!(device)
    kernel!(
        out, upload(enc.rank), upload(enc.var), upload(enc.cutrank), upload(enc.missleft),
        upload(enc.left), upload(enc.right), upload(enc.value), upload(enc.start), ntrees;
        ndrange = (nrows, ndraws)
    )
    KA.synchronize(device)
    return Array(out)
end

end # module
