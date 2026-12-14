# Within-chain threading of the classic sweep (backlog gap 9; design in
# design note plan/within-chain-threading). Own design, no engine source.
#
# The option `row_block = B` of `bart` and `BARTSampler` splits the row work
# of a sweep over threads. Every row-parallel computation here works on a
# fixed partition of a node's row range into consecutive blocks of `B`
# positions, decided by the node's rows and `B` alone, never by the number of
# threads or by scheduling:
#
# - Exact kernels, whose result does not depend on how the rows are divided:
#   the residual subtraction after the leaf draws, the stable partition of a
#   grow, the merge of a prune and the extremes of a variable's bins (the
#   legal range under `min_leaf_n = 1`). They give the bits of the serial
#   code for every `B`.
# - The leaf statistics, two compensated sums per pass. A node of at most
#   `B` rows is summed by the serial kernel. A larger node is summed block by
#   block, each block from zero, and the block results are added in block
#   order by one more step of Neumaier's algorithm (the error terms added
#   last), on one task. The result depends on `B` and not on the number of
#   threads. Both orders are compensated and usually round alike, but a badly
#   conditioned sum can differ from the serial one in the last bits, so the
#   option is recorded in the transition fingerprint.
#
# Work items (one block of one node) are taken from an atomic counter by the
# chain's task and the workers of its pool, whose number depends on the
# threads available; each item writes only its own slot, and every reduction
# over items runs afterwards on the chain's task in item order. Which task
# computed an item therefore never reaches a result. With one thread no pool
# is started, and a region of at most `B` rows in all runs on the chain's
# task alone.

# The worker pool of a chain (see "The worker pool" below).
const _POOL_SPIN_NS = 500_000

mutable struct _RowPool
    nworkers::Int
    # `counter` holds the generation of the current region in its high 32
    # bits and the next unclaimed item in its low 32; `tag` the generation
    # and the region's number of items; `done` the items finished.
    counter::Threads.Atomic{Int}
    tag::Threads.Atomic{Int}
    done::Threads.Atomic{Int}
    stop::Threads.Atomic{Int}
    sleeping::Threads.Atomic{Int}
    # The workers that have started, so that `_start_pool!` returns only
    # once every worker has made its one allocation (its generation `Ref`).
    started::Threads.Atomic{Int}
    cond::Threads.Condition
    work::Any
    tasks::Vector{Task}
    failure::Any
    # One `Ref` per kernel type, reused for every region of that kernel, so
    # that handing a kernel to the workers allocates nothing.
    refs::Vector{Any}
end

_RowPool() = _RowPool(
    0, Threads.Atomic{Int}(0), Threads.Atomic{Int}(0),
    Threads.Atomic{Int}(0), Threads.Atomic{Int}(0), Threads.Atomic{Int}(0),
    Threads.Atomic{Int}(0), Threads.Condition(), nothing, Task[], nothing, Any[]
)

# The settings and scratch of one chain. `block == 0`: the option is off and
# none of this is used.
mutable struct _RowParallel{T <: AbstractFloat}
    block::Int
    # Upper bound on the tasks of a pool that `_with_row_pool` starts by
    # default (`typemax(Int)`: one per thread).
    maxtasks::Int
    # The segments (row ranges `lo:hi` of one source vector) of the current
    # region, with a shift for the add-back of the restore or a value for the
    # subtraction.
    seg_lo::Vector{Int}
    seg_hi::Vector{Int}
    seg_value::Vector{T}
    seg_first_item::Vector{Int}
    seg_nitems::Vector{Int}
    seg_mean::Vector{T}
    seg_stats::Vector{LeafSufficientStats{T}}
    # The items: one block of one segment each.
    item_seg::Vector{Int}
    item_lo::Vector{Int}
    item_hi::Vector{Int}
    # Per-item results: the four lanes of the first pass, the two of the
    # second, and integers (left counts of a partition, extremes of bins).
    p1::Vector{NTuple{4, _Pair{T}}}
    p2::Vector{NTuple{2, _Pair{T}}}
    ints::Vector{Int}
    ints2::Vector{Int}
    pool::_RowPool
end

function _RowParallel{T}(n::Int, block::Int) where {T}
    nitems = block == 0 ? 0 : cld(n, block) + 64
    nseg = block == 0 ? 0 : 64
    z = _pair(zero(T), zero(T))
    return _RowParallel{T}(
        block, typemax(Int), zeros(Int, nseg), zeros(Int, nseg),
        zeros(T, nseg), zeros(Int, nseg), zeros(Int, nseg), zeros(T, nseg),
        fill(_empty_leaf_stats(T), nseg), zeros(Int, nitems), zeros(Int, nitems),
        zeros(Int, nitems), fill((z, z, z, z), nitems), fill((z, z), nitems),
        zeros(Int, nitems), zeros(Int, nitems), _RowPool()
    )
end

_RowParallel{T}() where {T} = _RowParallel{T}(0, 0)

# Whether a node of `count` rows takes the blocked statistics (the option
# is on and the node has more than `block` rows), and whether the exact
# kernels, whose result is the serial one, share its rows among the workers
# of a running pool (without one they run the serial code).
@inline _row_parallel(par::_RowParallel, count::Integer) = par.block > 0 && count > par.block
@inline _row_shared(par::_RowParallel, count::Integer) =
    par.pool.nworkers > 0 && _row_parallel(par, count)

# The `row_block` option: `nothing` (off) or a positive integer.
function _check_row_block(row_block)
    row_block === nothing && return 0
    return _check_integer("row_block", row_block; min = 1)
end

# ─── Regions ────────────────────────────────────────────────────────────────

@inline function _ensure_segments!(par::_RowParallel{T}, nseg::Int) where {T}
    length(par.seg_lo) >= nseg && return nothing
    for v in (par.seg_lo, par.seg_hi, par.seg_first_item, par.seg_nitems)
        resize!(v, nseg)
    end
    resize!(par.seg_value, nseg)
    resize!(par.seg_mean, nseg)
    resize!(par.seg_stats, nseg)
    return nothing
end

@inline function _ensure_items!(par::_RowParallel, nitems::Int)
    length(par.item_seg) >= nitems && return nothing
    for v in (par.item_seg, par.item_lo, par.item_hi, par.ints, par.ints2)
        resize!(v, nitems)
    end
    resize!(par.p1, nitems)
    resize!(par.p2, nitems)
    return nothing
end

@inline function _set_segment!(
        par::_RowParallel{T}, s::Int, lo::Int, hi::Int,
        value::T
    ) where {T}
    par.seg_lo[s] = lo
    par.seg_hi[s] = hi
    par.seg_value[s] = value
    return nothing
end

# Divide segments `1:nseg` into items: a segment of at most `block` rows is
# one item, a larger one `cld(count, block)` items of `block` consecutive
# positions (the last one shorter). Returns the number of items and of rows.
function _plan_items!(par::_RowParallel, nseg::Int)
    B = par.block
    nitems = 0
    nrows = 0
    for s in 1:nseg
        lo, hi = par.seg_lo[s], par.seg_hi[s]
        count = hi - lo + 1
        nrows += count
        K = count <= B ? 1 : cld(count, B)
        _ensure_items!(par, nitems + K)
        par.seg_first_item[s] = nitems + 1
        par.seg_nitems[s] = K
        for k in 1:K
            nitems += 1
            par.item_seg[nitems] = s
            par.item_lo[nitems] = lo + (k - 1) * B
            par.item_hi[nitems] = K == 1 ? hi : min(lo + k * B - 1, hi)
        end
    end
    return (nitems, nrows)
end

# ─── The worker pool ────────────────────────────────────────────────────────
# Spawning tasks for each region costs about 17 us on Apple M3 (spawn, wake
# a sleeping thread, wait), against tens of microseconds of work per region
# at n = 100,000; a sweep has several regions per tree. So a chain keeps a
# pool of worker tasks for the duration of a `sample!` call (or of a whole
# chain of `bart`). Between regions they spin on the region counter, and
# after `_POOL_SPIN_NS` without work they sleep on a condition until the next
# region. While they spin they use their cores; that is the price of the
# option.
#
# A region is published by writing its kernel and its number of items under
# a new generation and then opening the counter at item 1 of that
# generation. A task claims an item by a compare-and-swap that succeeds only
# while the counter is in the task's generation and below the item count, so
# a worker that wakes late can never take an item of a later region or read
# a later region's kernel (it reads the kernel only after a successful
# claim, and the kernel is not replaced before every item of the region is
# done). The chain's task claims items too and then waits until every item
# is done; it never waits for a worker that took no item, so a worker the
# operating system has descheduled delays a region only if it holds an item.
# The pool changes who computes an item, never the result.

const _ITEM_MASK = (1 << 32) - 1

@inline function _pause()
    ccall(:jl_cpu_pause, Cvoid, ())
    GC.safepoint()
    return nothing
end

# Claim the next item of generation `gen`: its index, or 0 when the region
# is exhausted or no longer current.
@inline function _claim!(pool::_RowPool, gen::Int)
    counter = pool.counter
    while true
        c = counter[]
        c >>> 32 == gen || return 0
        tag = pool.tag[]
        tag >>> 32 == gen || return 0
        k = c & _ITEM_MASK
        k > tag & _ITEM_MASK && return 0
        Threads.atomic_cas!(counter, c, c + 1) === c && return k
    end
    return
end

# A worker's share of generation `gen[]`, with the kernel read from `ref`
# after each claim. (`gen` is a `Ref` so that the dynamic call that reaches
# this method boxes no integer.)
function _drain_generation!(
        ref::Base.RefValue{F}, pool::_RowPool,
        generation::Base.RefValue{Int}
    ) where {F}
    gen = generation[]
    while true
        k = _claim!(pool, gen)
        k == 0 && return nothing
        try
            ref[](k)
        catch err
            pool.failure = err
        end
        Threads.atomic_add!(pool.done, 1)
    end
    return
end

_drain_generation!(::Any, ::_RowPool, ::Base.RefValue{Int}) = nothing

function _pool_worker(pool::_RowPool, seen::Int)
    generation = Ref(seen)
    Threads.atomic_add!(pool.started, 1)
    spins = 0
    idle_since = time_ns()
    while true
        gen = pool.counter[] >>> 32
        if gen == seen
            pool.stop[] != 0 && return nothing
            spins += 1
            if spins & 255 == 0
                if time_ns() - idle_since > _POOL_SPIN_NS
                    lock(pool.cond)
                    try
                        Threads.atomic_add!(pool.sleeping, 1)
                        while pool.counter[] >>> 32 == seen && pool.stop[] == 0
                            wait(pool.cond)
                        end
                        Threads.atomic_sub!(pool.sleeping, 1)
                    finally
                        unlock(pool.cond)
                    end
                    idle_since = time_ns()
                else
                    # Let other tasks on this thread run.
                    yield()
                end
            else
                _pause()
            end
            continue
        end
        seen = gen
        generation[] = gen
        # One dynamic call per region; the loop inside is compiled for the
        # kernel. `pool.work` may already belong to a later region, whose
        # claims under `gen` then fail.
        _drain_generation!(pool.work, pool, generation)
        spins = 0
        idle_since = time_ns()
    end
    return
end

# `seen` is the generation when the pool starts, read before the workers are
# spawned, so that a worker that starts late still takes part in the first
# region. The pool is returned only when every worker has started: a worker
# allocates when it starts (its task's first run and its generation `Ref`),
# and on a loaded machine a worker may otherwise first run, and allocate,
# in the middle of a later sweep. (`yield` lets a worker that shares this
# thread start.)
function _start_pool!(pool::_RowPool, nworkers::Int)
    pool.nworkers = nworkers
    pool.stop[] = 0
    pool.started[] = 0
    pool.failure = nothing
    empty!(pool.tasks)
    seen = pool.counter[] >>> 32
    for _ in 1:nworkers
        push!(pool.tasks, Threads.@spawn _pool_worker(pool, seen))
    end
    while pool.started[] < nworkers
        yield()
    end
    return pool
end

function _stop_pool!(pool::_RowPool)
    pool.stop[] = 1
    lock(pool.cond)
    try
        notify(pool.cond)
    finally
        unlock(pool.cond)
    end
    foreach(wait, pool.tasks)
    empty!(pool.tasks)
    pool.nworkers = 0
    pool.work = nothing
    return pool
end

# Run `f()` with a pool of `ntasks - 1` workers for the option of `par`; the
# calling task is the last one. Does nothing more than `f()` when the option
# is off, a pool is already running (an outer scope started it) or there is
# one task.
function _with_row_pool(
        f::F, par::_RowParallel,
        ntasks::Int = min(Threads.nthreads(), par.maxtasks)
    ) where {F}
    (par.block == 0 || par.pool.nworkers > 0 || ntasks <= 1) && return f()
    _start_pool!(par.pool, ntasks - 1)
    try
        return f()
    finally
        _stop_pool!(par.pool)
    end
end

# The cached `Ref` of kernel type `F`. When a kernel type is first seen, the
# calling task also makes the workers' dynamic call of `_drain_generation!`
# for it once, under a generation that matches no region (so it claims
# nothing), which compiles that method and caches the dispatch here.
# Otherwise the first worker to meet the kernel compiles it while holding an
# item, which stalls the region for the length of a compilation and
# allocates on the worker's thread in the middle of a later sweep.
@inline function _work_ref!(pool::_RowPool, ::Type{F}) where {F}
    for ref in pool.refs
        ref isa Base.RefValue{F} && return ref
    end
    ref = Base.RefValue{F}()
    push!(pool.refs, ref)
    _drain_generation!(Base.inferencebarrier(ref), pool, Ref(-1))
    return ref
end

# Run `work(k)` for every item `k` in `1:nitems`: on the calling task alone
# when no pool is running or the region has at most `block` rows in all
# (`nrows`, too little work to share), otherwise on the calling task and the
# pool's workers, which claim items one at a time. `work` writes only to
# slots of item `k`, so the result does not depend on which task ran which
# item.
function _parallel_items!(work::F, par::_RowParallel, nitems::Int, nrows::Int) where {F}
    pool = par.pool
    if pool.nworkers == 0 || nitems <= 1 || nrows <= par.block
        for k in 1:nitems
            work(k)
        end
        return nothing
    end
    ref = _work_ref!(pool, F)
    ref[] = work
    pool.work = ref
    pool.done[] = 0
    gen = (pool.counter[] >>> 32 + 1) & _ITEM_MASK
    pool.tag[] = gen << 32 | nitems
    # Opening the counter publishes everything written above.
    pool.counter[] = gen << 32 | 1
    if pool.sleeping[] > 0
        lock(pool.cond)
        try
            notify(pool.cond)
        finally
            unlock(pool.cond)
        end
    end
    while true
        k = _claim!(pool, gen)
        k == 0 && break
        work(k)
        Threads.atomic_add!(pool.done, 1)
    end
    # Every unfinished item is held by a running worker (a worker claims
    # items only while it runs and does not yield inside one), so this wait
    # needs no `yield`, which can allocate.
    while pool.done[] < nitems
        _pause()
    end
    failure = pool.failure
    failure === nothing || (pool.failure = nothing; throw(failure))
    return nothing
end

# ─── Blocked statistics ─────────────────────────────────────────────────────

@inline _pair_add(a::_Pair{T}, b::_Pair{T}) where {T} =
    _pair(a[1].value + b[1].value, a[2].value + b[2].value)

# The first pass over one block, from zero: the lanes (sum of w r, sum of
# w r^2) and (sum of w, sum of log w), or (sum of r, sum of r^2) without
# weights, each with its compensation; `shift` as in `_leaf_sufficient_stats`.
@inline function _block_pass1!(
        r::AbstractVector{T}, w::AbstractVector{T}, rows,
        shift::Union{Nothing, T}
    ) where {T}
    z = _pair(zero(T), zero(T))
    a, a_err, b, b_err = z, z, z, z
    if isempty(w)
        for i in rows
            x = _shifted!(r, i, shift)
            a, a_err = _compensated_add2(a, a_err, _pair(x, x * x))
        end
    else
        for i in rows
            x = _shifted!(r, i, shift)
            wi = w[i]
            wx = wi * x
            a, a_err = _compensated_add2(a, a_err, _pair(wx, wx * x))
            b, b_err = _compensated_add2(b, b_err, _pair(wi, log(wi)))
        end
    end
    return (a, a_err, b, b_err)
end

# The second pass over one block: the deviations from `mean` and their
# squares (weighted when there are weights), with compensation.
@inline function _block_pass2(
        r::AbstractVector{T}, w::AbstractVector{T}, rows,
        mean::T
    ) where {T}
    z = _pair(zero(T), zero(T))
    d, d_err = z, z
    if isempty(w)
        for i in rows
            dev_i = r[i] - mean
            d, d_err = _compensated_add2(d, d_err, _pair(dev_i, dev_i * dev_i))
        end
    else
        for i in rows
            dev_i = r[i] - mean
            wd = w[i] * dev_i
            d, d_err = _compensated_add2(d, d_err, _pair(wd, wd * dev_i))
        end
    end
    return (d, d_err)
end

# Item `k` of the first phase: the whole statistics of a one-item segment
# (the serial kernel), or the first pass over one block.
struct _StatsPass1{T, S, R <: AbstractVector{T}}
    par::_RowParallel{T}
    r::R
    w::Vector{T}
    src::Vector{Int32}
end

@inline function (f::_StatsPass1{T, S})(k::Int) where {T, S}
    par = f.par
    s = par.item_seg[k]
    rows = view(f.src, par.item_lo[k]:par.item_hi[k])
    shift = S ? par.seg_value[s] : nothing
    if par.seg_nitems[s] == 1
        par.seg_stats[s] = isempty(f.w) ? _leaf_sufficient_stats(f.r, rows, shift) :
            _leaf_sufficient_stats(f.r, f.w, rows, shift)
    else
        par.p1[k] = _block_pass1!(f.r, f.w, rows, shift)
    end
    return nothing
end

struct _StatsPass2{T, R <: AbstractVector{T}}
    par::_RowParallel{T}
    r::R
    w::Vector{T}
    src::Vector{Int32}
end

@inline function (f::_StatsPass2{T})(k::Int) where {T}
    par = f.par
    s = par.item_seg[k]
    par.seg_nitems[s] == 1 && return nothing
    rows = view(f.src, par.item_lo[k]:par.item_hi[k])
    par.p2[k] = _block_pass2(f.r, f.w, rows, par.seg_mean[s])
    return nothing
end

# The leaf statistics of segments `1:nseg` of `src`, into `par.seg_stats`.
# With `shift`, `r[i] += seg_value[s]` first for every row of segment `s`
# (the add-back of the restore, fused into the first pass as in the serial
# kernel). A segment of more than `block` rows is summed block by block and
# the blocks are combined in block order (see the top of the file).
function _segment_stats!(
        par::_RowParallel{T}, r::AbstractVector{T}, w::Vector{T},
        src::Vector{Int32}, nseg::Int, shift::Bool
    ) where {T}
    nitems, nrows = _plan_items!(par, nseg)
    weighted = !isempty(w)
    if shift
        _parallel_items!(_StatsPass1{T, true, typeof(r)}(par, r, w, src), par, nitems, nrows)
    else
        _parallel_items!(_StatsPass1{T, false, typeof(r)}(par, r, w, src), par, nitems, nrows)
    end
    blocked = false
    for s in 1:nseg
        K = par.seg_nitems[s]
        K == 1 && continue
        blocked = true
        k0 = par.seg_first_item[s]
        a, a_err, b, b_err = par.p1[k0]
        for k in (k0 + 1):(k0 + K - 1)
            ak, ak_err, bk, bk_err = par.p1[k]
            a, a_err = _compensated_add2(a, a_err, ak)
            a_err = _pair_add(a_err, ak_err)
            b, b_err = _compensated_add2(b, b_err, bk)
            b_err = _pair_add(b_err, bk_err)
        end
        n = par.seg_hi[s] - par.seg_lo[s] + 1
        total = _lane_sum(a, a_err, 1)
        wsum = weighted ? _lane_sum(b, b_err, 1) : T(n)
        par.seg_mean[s] = weighted ? total / wsum : total / n
        # Keep the first-pass sums for the final statistics.
        par.p1[k0] = (a, a_err, b, b_err)
    end
    blocked || return nothing
    _parallel_items!(_StatsPass2{T, typeof(r)}(par, r, w, src), par, nitems, nrows)
    for s in 1:nseg
        K = par.seg_nitems[s]
        K == 1 && continue
        k0 = par.seg_first_item[s]
        d, d_err = par.p2[k0]
        for k in (k0 + 1):(k0 + K - 1)
            dk, dk_err = par.p2[k]
            d, d_err = _compensated_add2(d, d_err, dk)
            d_err = _pair_add(d_err, dk_err)
        end
        a, a_err, b, b_err = par.p1[k0]
        n = par.seg_hi[s] - par.seg_lo[s] + 1
        total = _lane_sum(a, a_err, 1)
        total_sq = _lane_sum(a, a_err, 2)
        mean = par.seg_mean[s]
        dev = _lane_sum(d, d_err, 1)
        dev_sq = _lane_sum(d, d_err, 2)
        par.seg_stats[s] = if weighted
            wsum = _lane_sum(b, b_err, 1)
            logw = _lane_sum(b, b_err, 2)
            m2 = max(dev_sq - dev * (dev / wsum), zero(T))
            _leaf_stats_unchecked(n, total, total_sq, mean + dev / wsum, m2, wsum, logw)
        else
            m2 = max(dev_sq - dev * (dev / n), zero(T))
            _leaf_stats_unchecked(n, total, total_sq, mean + dev / n, m2)
        end
    end
    return nothing
end

# The statistics of the rows `src[lo:hi]` under the option: the serial
# kernel for at most `block` rows (and whenever the option is off).
@inline function _rows_stats(
        par::_RowParallel{T}, r::AbstractVector{T},
        w::Vector{T}, src::Vector{Int32}, lo::Int, hi::Int
    ) where {T}
    _row_parallel(par, hi - lo + 1) || return _stats_of(r, w, view(src, lo:hi))
    _ensure_segments!(par, 1)
    _set_segment!(par, 1, lo, hi, zero(T))
    _segment_stats!(par, r, w, src, 1, false)
    return par.seg_stats[1]
end

# The statistics of two adjacent ranges (the children of a grow).
@inline function _rows_stats2(
        par::_RowParallel{T}, r::AbstractVector{T},
        w::Vector{T}, src::Vector{Int32}, lo::Int, mid::Int, hi::Int
    ) where {T}
    if !(_row_parallel(par, mid - lo + 1) || _row_parallel(par, hi - mid))
        return (_stats_of(r, w, view(src, lo:mid)), _stats_of(r, w, view(src, (mid + 1):hi)))
    end
    _ensure_segments!(par, 2)
    _set_segment!(par, 1, lo, mid, zero(T))
    _set_segment!(par, 2, mid + 1, hi, zero(T))
    _segment_stats!(par, r, w, src, 2, false)
    return (par.seg_stats[1], par.seg_stats[2])
end

# ─── Exact kernels ──────────────────────────────────────────────────────────

# `r[i] -= value` for the rows of each segment.
struct _Subtract{T}
    par::_RowParallel{T}
    r::Vector{T}
    src::Vector{Int32}
end

@inline function (f::_Subtract{T})(k::Int) where {T}
    par = f.par
    value = par.seg_value[par.item_seg[k]]
    r = f.r
    for i in view(f.src, par.item_lo[k]:par.item_hi[k])
        r[i] -= value
    end
    return nothing
end

# Stable partition, phase 1: the number of rows of each block that go left.
struct _CountLeft{T, M <: AbstractMatrix}
    par::_RowParallel{T}
    src::Vector{Int32}
    bins::M
    variable::Int
    cutpoint::Int
end

@inline function (f::_CountLeft)(k::Int)
    par = f.par
    bins = f.bins
    v = f.variable
    c = f.cutpoint
    nleft = 0
    for position in par.item_lo[k]:par.item_hi[k]
        nleft += _routes_left(bins[f.src[position], v], c)
    end
    par.ints[k] = nleft
    return nothing
end

# Phase 2: block `k` writes its left rows from `scratch[ints[k] + 1]` and its
# right rows from `scratch[nleft + ints2[k] + 1]`, in their order.
struct _WriteSplit{T, M <: AbstractMatrix}
    par::_RowParallel{T}
    scratch::Vector{Int32}
    src::Vector{Int32}
    bins::M
    variable::Int
    cutpoint::Int
    nleft::Int
end

@inline function (f::_WriteSplit)(k::Int)
    par = f.par
    bins = f.bins
    v = f.variable
    c = f.cutpoint
    l = par.ints[k]
    rt = f.nleft + par.ints2[k]
    scratch = f.scratch
    for position in par.item_lo[k]:par.item_hi[k]
        i = f.src[position]
        if _routes_left(bins[i, v], c)
            l += 1
            scratch[l] = i
        else
            rt += 1
            scratch[rt] = i
        end
    end
    return nothing
end

# `_split_into!` under the option: the same output (the left rows in their
# order, then the right rows in theirs), computed block by block.
function _split_rows!(
        par::_RowParallel, scratch::Vector{Int32}, indices::Vector{Int32},
        first::Int, count::Int, bins::AbstractMatrix, variable::Integer, cutpoint::Integer
    )
    _row_shared(par, count) ||
        return _split_into!(scratch, indices, first, count, bins, variable, cutpoint)
    _ensure_segments!(par, 1)
    par.seg_lo[1] = first
    par.seg_hi[1] = first + count - 1
    nitems, nrows = _plan_items!(par, 1)
    v, c = Int(variable), Int(cutpoint)
    _parallel_items!(_CountLeft(par, indices, bins, v, c), par, nitems, nrows)
    nleft = 0
    nright = 0
    for k in 1:nitems
        left = par.ints[k]
        par.ints[k] = nleft
        par.ints2[k] = nright
        nleft += left
        nright += par.item_hi[k] - par.item_lo[k] + 1 - left
    end
    _parallel_items!(_WriteSplit(par, scratch, indices, bins, v, c, nleft), par, nitems, nrows)
    return nleft
end

# The merge of a prune, block by block of the output: block `k` of the merged
# run starts at output position `o` (0-based) with the first `i` rows of run
# `a` and the first `o - i` of run `b`, where `i` is the co-rank of `o`
# (rows are distinct, so the merged run, the sorted union, is unique).
@inline function _co_rank(
        indices::Vector{Int32}, first_a::Int, count_a::Int, first_b::Int,
        count_b::Int, o::Int
    )
    lo = max(0, o - count_b)
    hi = min(o, count_a)
    # Smallest i in lo:hi with a[i] (1-based, the (i+1)-th of a) > b[o - i]
    # (the (o - i)-th of b), i.e. taking i rows of a is consistent.
    while lo < hi
        i = (lo + hi) >>> 1
        j = o - i
        # a[i+1] vs b[j]: if a's next row is smaller than b's j-th, take more
        # of a.
        if indices[first_a + i] < indices[first_b + j - 1]
            lo = i + 1
        else
            hi = i
        end
    end
    return lo
end

struct _MergeBlock{T}
    par::_RowParallel{T}
    scratch::Vector{Int32}
    indices::Vector{Int32}
    first_a::Int
    count_a::Int
    first_b::Int
    count_b::Int
end

@inline function (f::_MergeBlock)(k::Int)
    par = f.par
    indices = f.indices
    scratch = f.scratch
    o = par.item_lo[k] - 1
    last = par.item_hi[k]
    i = _co_rank(indices, f.first_a, f.count_a, f.first_b, f.count_b, o)
    a = f.first_a + i
    b = f.first_b + (o - i)
    end_a = f.first_a + f.count_a
    end_b = f.first_b + f.count_b
    for position in (o + 1):last
        if b >= end_b || (a < end_a && indices[a] < indices[b])
            scratch[position] = indices[a]
            a += 1
        else
            scratch[position] = indices[b]
            b += 1
        end
    end
    return nothing
end

# `_merge_into!` under the option.
function _merge_rows!(
        par::_RowParallel, scratch::Vector{Int32}, indices::Vector{Int32},
        first_a::Int, count_a::Int, first_b::Int, count_b::Int
    )
    count = count_a + count_b
    _row_shared(par, count) ||
        return _merge_into!(scratch, indices, first_a, count_a, first_b, count_b)
    _ensure_segments!(par, 1)
    par.seg_lo[1] = 1
    par.seg_hi[1] = count
    nitems, nrows = _plan_items!(par, 1)
    _parallel_items!(
        _MergeBlock(par, scratch, indices, first_a, count_a, first_b, count_b),
        par, nitems, nrows
    )
    return count
end

# The smallest and largest bin of variable `v` over each block.
struct _BinExtremes{T, M <: AbstractMatrix}
    par::_RowParallel{T}
    src::Vector{Int32}
    bins::M
    variable::Int
end

@inline function (f::_BinExtremes)(k::Int)
    par = f.par
    bins = f.bins
    v = f.variable
    lo = typemax(Int)
    hi = -1
    for position in par.item_lo[k]:par.item_hi[k]
        b = Int(bins[f.src[position], v])
        lo = min(lo, b)
        hi = max(hi, b)
    end
    par.ints[k] = lo
    par.ints2[k] = hi
    return nothing
end

# `_resolve_legal!` for rows that are a contiguous range of a vector, under
# the option: with `min_leaf_n = 1` the legal range comes from the extremes
# of the bins, which are found block by block; otherwise the serial code.
@inline _resolve_legal_rows!(
    par::_RowParallel, legal_first::Vector{Int32},
    legal_count::Vector{Int32}, hist::Vector{Int32}, bins::AbstractMatrix, rows,
    prior::TreePrior, v::Integer
) =
    _resolve_legal!(legal_first, legal_count, hist, bins, rows, prior, v)

function _resolve_legal_rows!(
        par::_RowParallel, legal_first::Vector{Int32},
        legal_count::Vector{Int32}, hist::Vector{Int32}, bins::AbstractMatrix,
        rows::SubArray{Int32, 1, Vector{Int32}, Tuple{UnitRange{Int}}, true}, prior::TreePrior,
        v::Integer
    )
    if !(_row_shared(par, length(rows)) && prior.min_leaf_n == 1 && prior.arm_rule === nothing)
        return _resolve_legal!(legal_first, legal_count, hist, bins, rows, prior, v)
    end
    (legal_count[v] > 0 && legal_first[v] == 0) || return nothing
    range = parentindices(rows)[1]
    _ensure_segments!(par, 1)
    par.seg_lo[1] = first(range)
    par.seg_hi[1] = last(range)
    nitems, nrows = _plan_items!(par, 1)
    _parallel_items!(_BinExtremes(par, parent(rows), bins, Int(v)), par, nitems, nrows)
    lo = typemax(Int)
    hi = -1
    for k in 1:nitems
        lo = min(lo, par.ints[k])
        hi = max(hi, par.ints2[k])
    end
    # As `_legal_cut_range` with `m = 1` (at least two rows here).
    first_cut, count = hi > lo ? (lo + 1, hi - lo) : (0, 0)
    legal_first[v] = first_cut
    legal_count[v] = count
    return nothing
end

# ─── The sweep's steps under the option ─────────────────────────────────────

# Step 1 and 2 of a tree (`_restore_fit!`): the add-back and the statistics
# of every leaf, all leaves in one region.
function _restore_fit!(
        r::Vector{T}, state::TreeState{T}, weights::Vector{T},
        par::_RowParallel{T}
    ) where {T}
    par.block == 0 && return _restore_fit!(r, state, weights)
    tree = state.tree
    nseg = 0
    for node in _node_ids(tree)
        (tree.used[node] && _is_leaf(tree, node)) || continue
        nseg += 1
        _ensure_segments!(par, nseg)
        first = Int(state.first[node])
        _set_segment!(
            par, nseg, first, first + Int(state.count[node]) - 1,
            tree.value[node]
        )
    end
    _segment_stats!(par, r, weights, state.indices, nseg, true)
    s = 0
    for node in _node_ids(tree)
        (tree.used[node] && _is_leaf(tree, node)) || continue
        s += 1
        state.stats[node] = par.seg_stats[s]
    end
    return nothing
end

# Steps 4 and 5 (`_draw_leaves!`): the leaf values are drawn in increasing
# node id on the calling task, as in the serial code, then subtracted from
# the residual of their rows in one region.
function _draw_leaves!(
        rng::AbstractRNG, r::Vector{T}, state::TreeState{T}, v::T, tau2::T,
        prior_only::Bool, par::_RowParallel{T}
    ) where {T}
    par.pool.nworkers == 0 && return _draw_leaves!(rng, r, state, v, tau2, prior_only)
    tree = state.tree
    nseg = 0
    for node in _node_ids(tree)
        (tree.used[node] && _is_leaf(tree, node)) || continue
        value = prior_only ? sqrt(tau2) * randn(rng, T) :
            draw_leaf_mean(rng, state.stats[node], v, tau2)
        tree.value[node] = value
        nseg += 1
        _ensure_segments!(par, nseg)
        first = Int(state.first[node])
        _set_segment!(par, nseg, first, first + Int(state.count[node]) - 1, value)
    end
    nitems, nrows = _plan_items!(par, nseg)
    _parallel_items!(_Subtract{T}(par, r, state.indices), par, nitems, nrows)
    return nothing
end
