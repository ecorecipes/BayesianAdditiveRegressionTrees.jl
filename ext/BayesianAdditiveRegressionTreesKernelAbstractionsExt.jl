# KernelAbstractions backends of the fixed-depth model (milestone M9) and of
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
# Provenance: lab/wiki/provenance/fixed-depth-heap-sampler.md.

module BayesianAdditiveRegressionTreesKernelAbstractionsExt

using BayesianAdditiveRegressionTrees
using KernelAbstractions
const BART = BayesianAdditiveRegressionTrees
const KA = KernelAbstractions

const _WG = 256

# Work groups for `n` rows: a function of `n` only, so that the order of every
# reduction is the same on every backend.
_fd_ngroups(n::Int) = clamp(cld(n, _WG * 16), 1, 1024)

struct _FDKernel{T,I,BK,VT,MI,MB,VI,MT,MT2} <: BART._FDEngine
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
    T === Float64 && !KA.supports_float64(device) && throw(ArgumentError(
        "device $(nameof(typeof(device))) has no Float64 support; use float_type = Float32"))
    return nothing
end

function BART._fd_engine(device::KA.Backend, ::Type{T}, ::Type{I}, data::BART.BARTData,
    ntrees::Int, maxslots::Int) where {T,I}
    _fd_check_backend(device, T)
    n = length(data.y)
    # `maxslots = 2^max_depth`, the most leaves a tree can have.
    nnodes = BART._fd_nnodes(trailing_zeros(maxslots))
    ngroups = _fd_ngroups(n)
    upload(x) = (a = KA.allocate(device, eltype(x), size(x)); copyto!(a, x); a)
    y = upload(Vector{T}(data.y))
    residual = upload(Vector{T}(data.y))
    index = upload(fill(one(I), n, ntrees))
    bins = upload(data.bins)
    params = KA.zeros(device, Int32, 8)
    tables = KA.zeros(device, Int32, 2 * nnodes)
    delta = KA.zeros(device, T, nnodes)
    partial = KA.zeros(device, T, max(maxslots, 1), ngroups)
    partial_count = KA.zeros(device, Int32, ngroups)
    leafbuf = KA.zeros(device, T, nnodes, ntrees)
    KA.synchronize(device)
    return _FDKernel{T,I,typeof(device),typeof(y),typeof(index),typeof(bins),
        typeof(params),typeof(partial),typeof(leafbuf)}(device, y, residual, index, bins,
        params, tables, delta, partial, partial_count, leafbuf, zeros(Int32, 8),
        zeros(Int32, 2 * nnodes), zeros(T, max(maxslots, 1), ngroups), zeros(Int32, ngroups),
        ngroups, nnodes)
end

# One pass over the rows. `MODE = 0`: apply the decision on the previous tree
# (if `prev > 0`), then route the current tree through its proposed grow and
# sum the residuals by slot, counting the rows of `count_node`. `MODE = 1`:
# apply the decision on the previous tree and sum the squared residuals.
@kernel function _fd_pass_kernel!(partial, partial_count, residual, index, @Const(bins),
    @Const(params), @Const(tables), @Const(delta), n::Int, G::Int, nnodes::Int, ::Val{S},
    ::Val{W}, ::Val{MODE}) where {S,W,MODE}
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

function _fd_launch!(e::_FDKernel{T}, s, prev::Int, cur::Int, move, nslots::Int,
    count_node::Int, mode::Int) where {T}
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
    kernel!(e.partial, e.partial_count, e.residual, e.index, e.bins, e.params, e.tables,
        e.delta, length(e.y), e.ngroups * _WG, nnodes, Val(S), Val(_WG), Val(mode);
        ndrange = e.ngroups * _WG)
    KA.synchronize(e.backend)
    copyto!(e.hpartial, e.partial)
    copyto!(e.hcount, e.partial_count)
    return nothing
end

function BART._fd_pass!(e::_FDKernel{T}, s::BART.FixedDepthSampler, prev::Int, cur::Int,
    move::BART._FDMove, nslots::Int, count_node::Int) where {T}
    _fd_launch!(e, s, prev, cur, move, nslots, count_node, 0)
    for k in 1:nslots
        total = 0.0
        for g in 1:e.ngroups
            total += Float64(e.hpartial[k, g])
        end
        s.sums[k] = total
    end
    count = 0
    for g in 1:e.ngroups
        count += Int(e.hcount[g])
    end
    return count
end

function BART._fd_finish!(e::_FDKernel{T}, s::BART.FixedDepthSampler, prev::Int) where {T}
    _fd_launch!(e, s, prev, 0, nothing, 1, 0, 1)
    total = 0.0
    for g in 1:e.ngroups
        total += Float64(e.hpartial[1, g])
    end
    return total
end

@kernel function _fd_refresh_kernel!(residual, @Const(y), @Const(index), @Const(leaf),
    ntrees::Int)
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

# ─── Prediction ─────────────────────────────────────────────────────────────

@kernel function _fd_predict_kernel!(out, @Const(bins), @Const(var), @Const(cut),
    @Const(leaf), ninternal::Int, ntrees::Int)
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

function BART._fd_forest_draws(device::KA.Backend, fit::BART.FixedDepthFit{T},
    bins::AbstractMatrix) where {T}
    _fd_check_backend(device, T)
    upload(x) = (a = KA.allocate(device, eltype(x), size(x)); copyto!(a, x); a)
    nrows = size(bins, 1)
    ndraws = size(fit.leaf, 3)
    out = KA.zeros(device, T, nrows, ndraws)
    kernel! = _fd_predict_kernel!(device)
    kernel!(out, upload(Matrix(bins)), upload(fit.var), upload(fit.cut), upload(fit.leaf),
        BART._fd_ninternal(fit.max_depth), size(fit.leaf, 2); ndrange = (nrows, ndraws))
    KA.synchronize(device)
    return Array(out)
end

# ─── Prediction of an MIA fit (backlog gap 21) ──────────────────────────────
# The rules are compared as integer ranks computed on the host
# (src/mia_device.jl), so the path of a row is the host's on every device;
# the sum over trees is made from zero in tree order in `T`, as on the host.
# Provenance: lab/wiki/provenance/mia-device-prediction.md.

@kernel function _mia_predict_kernel!(out, @Const(rank), @Const(var), @Const(cutrank),
    @Const(missleft), @Const(left), @Const(right), @Const(value), @Const(start), ntrees::Int)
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
    kernel!(out, upload(enc.rank), upload(enc.var), upload(enc.cutrank), upload(enc.missleft),
        upload(enc.left), upload(enc.right), upload(enc.value), upload(enc.start), ntrees;
        ndrange = (nrows, ndraws))
    KA.synchronize(device)
    return Array(out)
end

end # module
