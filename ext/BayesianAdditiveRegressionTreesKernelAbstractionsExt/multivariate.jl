# KernelAbstractions backends of the multivariate fixed-depth model
# (decision 0021 item 5a), included by
# ext/BayesianAdditiveRegressionTreesKernelAbstractionsExt.jl.
#
# The device design is that of the fixed-depth model in that file, after
# bartz 0.14.0 (https://github.com/bartz-org/bartz, PyPI sdist
# bartz-0.14.0.tar.gz, Copyright (c) 2024-2026 The Bartz Contributors, MIT
# License; notice in THIRD_PARTY_NOTICES.md): an integer leaf index per row
# and tree updated in place by the accepted move, and per-leaf sums of the
# residual vectors (bartz `sum_resid` of `resid * prec_scale`, and
# `compute_prec_trees`) by a reduction over the rows. As for the fixed-depth
# model, the decision on each tree is made on the host from the reduced sums
# (src/fixeddepth_mv.jl, `_mv_decide!`), and every reduction has a fixed
# order: each work item sums its rows (a grid-stride loop) in order, the
# items of a work group are combined by a fixed binary tree, and the host
# adds the group totals in group order. The latent variables of the binary
# components and the updates of the precisions also stay on the host, which
# holds a copy of the residuals between sweeps. A seed therefore gives the
# same chain, bit for bit, on every backend whose arithmetic is IEEE on `+`,
# `-` and `*`. Provenance: design note provenance/fixed-depth-multivariate-device.

# What a pass sums by leaf slot: `MODE = 0` the residual vector (`K`
# quantities); `MODE = 1` the weighted residuals `w_j r_j` and the weights
# `w_j` of the entries (`2K`; a mask, one weight per row, or one per entry
# with a diagonal error precision; `w` is zero at a masked entry); `MODE = 2`
# the `K x K` totals `d_a d_b r_b` and `d_a d_b` (`2K^2`; one weight per entry
# with a dense error precision, `d` the reciprocal error scales).
_mv_nquantities(mode::Int, K::Int) = mode == 0 ? K : mode == 1 ? 2K : 2K * K

struct _MVKernel{T, I, BK, MT, MI, MB, VI, AT, LT} <: BART._MVEngine
    backend::BK
    target::MT          # K x n
    residual::MT        # K x n
    index::MI           # n x ntrees
    bins::MB
    weight::MT          # K x n entry weights (MODE 1) or reciprocal scales (MODE 2)
    offset::MT          # K x 1
    params::VI          # prev, cur, grow, node, var, cut, count node, slots
    tables::VI          # node -> slot (current tree), then node -> final node
    delta::MT           # K x nnodes
    partial::AT         # quantity x slot x group sums
    partial_count::VI   # group counts
    leafbuf::LT         # K x nnodes x ntrees leaf values, for the refresh
    hparams::Vector{Int32}
    htables::Vector{Int32}
    hpartial::Array{T, 3}
    hcount::Vector{Int32}
    ngroups::Int
    nnodes::Int
    mode::Int
    nq::Int
end

BART._mv_engine_name(e::_MVKernel) =
    "KernelAbstractions " * string(nameof(typeof(e.backend)))

function BART._mv_engine(device::KA.Backend, s::BART.MultivariateSampler{T}) where {T}
    _fd_check_backend(device, T)
    upload(x) = (a = KA.allocate(device, eltype(x), size(x)); copyto!(a, x); a)
    K, n = size(s.residual)
    mode = s.weight_mode === :het ? 2 :
        (s.mask_mode === :none && s.weight_mode === :none) ? 0 : 1
    weight = if mode == 0
        zeros(T, 1, 1)
    elseif mode == 2
        copy(s.entry_invsd)
    else
        w = ones(T, K, n)
        for i in 1:n, j in 1:K
            if s.mask_mode !== :none && !s.observed[j, i]
                w[j, i] = zero(T)
            elseif s.weight_mode === :rows
                w[j, i] = s.precision[i]
            elseif s.weight_mode === :entries
                w[j, i] = s.entry_precision[j, i]
            end
        end
        w
    end
    ntrees = size(s.cut, 2)
    nnodes = BART._fd_nnodes(s.max_depth)
    maxslots = 1 << s.max_depth
    ngroups = _fd_ngroups(n)
    nq = _mv_nquantities(mode, K)
    I = eltype(s.index)
    params = KA.zeros(device, Int32, 8)
    tables = KA.zeros(device, Int32, 2 * nnodes)
    delta = KA.zeros(device, T, K, nnodes)
    partial = KA.zeros(device, T, nq, maxslots, ngroups)
    partial_count = KA.zeros(device, Int32, ngroups)
    leafbuf = KA.zeros(device, T, K, nnodes, ntrees)
    target = upload(s.target)
    residual = upload(s.residual)
    index = upload(copy(s.index))
    bins = upload(Matrix(s.data.bins))
    wdev = upload(weight)
    offset = upload(reshape(copy(s.offset), K, 1))
    KA.synchronize(device)
    return _MVKernel{
        T, I, typeof(device), typeof(target), typeof(index), typeof(bins),
        typeof(params), typeof(partial), typeof(leafbuf),
    }(
        device, target, residual, index,
        bins, wdev, offset, params, tables, delta, partial, partial_count, leafbuf,
        zeros(Int32, 8), zeros(Int32, 2 * nnodes), zeros(T, nq, maxslots, ngroups),
        zeros(Int32, ngroups), ngroups, nnodes, mode, nq
    )
end

# One pass over the rows: apply the decision on the previous tree (if
# `prev > 0`) to the residuals and its leaf indices, route the current tree
# through its proposed grow, and sum the quantities of `MODE` by slot,
# counting the rows of `count_node`.
@kernel function _mv_pass_kernel!(
        partial, partial_count, residual, index, @Const(bins),
        @Const(weight), @Const(params), @Const(tables), @Const(delta), n::Int, G::Int,
        nnodes::Int, ::Val{K}, ::Val{NQ}, ::Val{S}, ::Val{W},
        ::Val{MODE}
    ) where {K, NQ, S, W, MODE}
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
    acc = @private eltype(partial) (NQ * S,)
    for k in 1:(NQ * S)
        acc[k] = zero(eltype(partial))
    end
    count = Int32(0)
    i = item
    while i <= n
        if prev > 0
            b = Int(index[i, prev])
            for j in 1:K
                residual[j, i] = residual[j, i] + delta[j, b]
            end
            index[i, prev] = tables[nnodes + b] % eltype(index)
        end
        b = Int(index[i, cur])
        if grow && b == u
            b = 2u + (bins[i, v] >= c ? 1 : 0)
            index[i, cur] = b % eltype(index)
        end
        base = (Int(tables[b]) - 1) * NQ
        if MODE == 0
            for j in 1:K
                acc[base + j] = acc[base + j] + residual[j, i]
            end
        elseif MODE == 1
            for j in 1:K
                w = weight[j, i]
                if w != 0
                    wr = w * residual[j, i]
                    acc[base + j] = acc[base + j] + wr
                    acc[base + K + j] = acc[base + K + j] + w
                end
            end
        else
            for bb in 1:K, a in 1:K
                w = weight[a, i] * weight[bb, i]
                wr = w * residual[bb, i]
                q = (bb - 1) * K + a
                acc[base + q] = acc[base + q] + wr
                acc[base + K * K + q] = acc[base + K * K + q] + w
            end
        end
        count += b == count_node ? Int32(1) : Int32(0)
        i += G
    end
    buf = @localmem eltype(partial) (W,)
    cbuf = @localmem Int32 (W,)
    for idx in 1:(nslots * NQ)
        buf[lid] = acc[idx]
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
            partial[(idx - 1) % NQ + 1, (idx - 1) ÷ NQ + 1, gid] = buf[1]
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

# Apply the decision on the last tree of a sweep to every row.
@kernel function _mv_apply_kernel!(
        residual, index, @Const(tables), @Const(delta),
        prev::Int, nnodes::Int, ::Val{K}
    ) where {K}
    i = @index(Global, Linear)
    b = Int(index[i, prev])
    for j in 1:K
        residual[j, i] = residual[j, i] + delta[j, b]
    end
    index[i, prev] = tables[nnodes + b] % eltype(index)
end

# Recompute the residuals from the targets and the trees, in the host's order
# (`src/fixeddepth_mv.jl`, `_mv_refresh!`).
@kernel function _mv_refresh_kernel!(
        residual, @Const(target), @Const(offset),
        @Const(index), @Const(leaf), ntrees::Int, ::Val{K}
    ) where {K}
    i = @index(Global, Linear)
    for j in 1:K
        f = zero(eltype(residual))
        for t in 1:ntrees
            f = f + leaf[j, Int(index[i, t]), t]
        end
        residual[j, i] = target[j, i] - offset[j, 1] - f
    end
end

function _mv_upload_tables!(
        e::_MVKernel, s, prev::Int, cur::Int, move, nslots::Int,
        count_node::Int
    )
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
    return nothing
end

function BART._mv_dev_pass!(
        e::_MVKernel{T}, s::BART.MultivariateSampler, prev::Int,
        cur::Int, move::BART._FDMove, nslots::Int, count_node::Int
    ) where {T}
    _mv_upload_tables!(e, s, prev, cur, move, nslots, count_node)
    K = size(s.residual, 1)
    S = size(e.partial, 2)
    kernel! = _mv_pass_kernel!(e.backend, _WG)
    kernel!(
        e.partial, e.partial_count, e.residual, e.index, e.bins, e.weight, e.params,
        e.tables, e.delta, size(e.residual, 2), e.ngroups * _WG, e.nnodes, Val(K),
        Val(e.nq), Val(S), Val(_WG), Val(e.mode); ndrange = e.ngroups * _WG
    )
    KA.synchronize(e.backend)
    copyto!(e.hpartial, e.partial)
    copyto!(e.hcount, e.partial_count)
    _mv_fold!(s, e, nslots, K)
    count = 0
    for g in 1:e.ngroups
        count += Int(e.hcount[g])
    end
    return count
end

# The totals of the groups, added in Float64 in group order, into the
# sampler's slot sums.
function _mv_fold!(s::BART.MultivariateSampler, e::_MVKernel, nslots::Int, K::Int)
    hp = e.hpartial
    total(q, k) = (
        x = 0.0; for g in 1:e.ngroups
            x += Float64(hp[q, k, g])
        end; x
    )
    for k in 1:nslots
        if e.mode == 2
            for bb in 1:K, a in 1:K
                q = (bb - 1) * K + a
                s.het_sums[a, bb, k] = total(q, k)
                s.het_valid[a, bb, k] = total(K * K + q, k)
            end
        else
            for j in 1:K
                s.sums[j, k] = total(j, k)
                e.mode == 1 && (s.slot_valid[j, k] = total(K + j, k))
            end
        end
    end
    return nothing
end

function BART._mv_dev_finish!(e::_MVKernel, s::BART.MultivariateSampler, prev::Int)
    _mv_upload_tables!(e, s, prev, 0, nothing, 1, 0)
    kernel! = _mv_apply_kernel!(e.backend, _WG)
    kernel!(
        e.residual, e.index, e.tables, e.delta, prev, e.nnodes,
        Val(size(s.residual, 1)); ndrange = size(e.residual, 2)
    )
    KA.synchronize(e.backend)
    copyto!(s.residual, e.residual)
    return nothing
end

function BART._mv_dev_refresh!(e::_MVKernel, s::BART.MultivariateSampler)
    copyto!(e.leafbuf, s.leaf)
    kernel! = _mv_refresh_kernel!(e.backend, _WG)
    kernel!(
        e.residual, e.target, e.offset, e.index, e.leafbuf, size(s.leaf, 3),
        Val(size(s.residual, 1)); ndrange = size(e.residual, 2)
    )
    KA.synchronize(e.backend)
    copyto!(s.residual, e.residual)
    return nothing
end

# The host's targets and residuals (current between sweeps: the latent draws,
# or a caller's change followed by a refresh) to the device.
function BART._mv_dev_upload!(e::_MVKernel, s::BART.MultivariateSampler)
    copyto!(e.target, s.target)
    copyto!(e.residual, s.residual)
    return nothing
end

function BART._mv_dev_index(e::_MVKernel)
    KA.synchronize(e.backend)
    return Array(e.index)
end

# ─── Prediction ─────────────────────────────────────────────────────────────

# The offset plus the forest of every draw, in the host's order
# (`_mv_forest_draws`): from zero, tree by tree, then the offset.
@kernel function _mv_predict_kernel!(
        out, @Const(bins), @Const(var), @Const(cut),
        @Const(leaf), @Const(offset), ninternal::Int, ntrees::Int, ::Val{K}
    ) where {K}
    i, d = @index(Global, NTuple)
    for j in 1:K
        out[j, i, d] = zero(eltype(out))
    end
    for t in 1:ntrees
        node = 1
        while node <= ninternal && cut[node, t, d] != 0
            node = 2node + (bins[i, Int(var[node, t, d])] >= cut[node, t, d] ? 1 : 0)
        end
        for j in 1:K
            out[j, i, d] = out[j, i, d] + leaf[j, node, t, d]
        end
    end
    for j in 1:K
        out[j, i, d] = out[j, i, d] + offset[j]
    end
end

function BART._mv_dev_forest_draws(
        device::KA.Backend, fit::BART.MultivariateFit{T},
        bins::AbstractMatrix
    ) where {T}
    _fd_check_backend(device, T)
    upload(x) = (a = KA.allocate(device, eltype(x), size(x)); copyto!(a, x); a)
    K = length(fit.outcome_types)
    nrows = size(bins, 1)
    ndraws = size(fit.leaf, 4)
    out = KA.zeros(device, T, K, nrows, ndraws)
    (nrows == 0 || ndraws == 0) && return Array(out)
    kernel! = _mv_predict_kernel!(device)
    kernel!(
        out, upload(Matrix(bins)), upload(fit.var), upload(fit.cut), upload(fit.leaf),
        upload(T.(fit.priors.offset)), BART._fd_ninternal(fit.max_depth),
        size(fit.cut, 2), Val(K); ndrange = (nrows, ndraws)
    )
    KA.synchronize(device)
    return Array(out)
end
