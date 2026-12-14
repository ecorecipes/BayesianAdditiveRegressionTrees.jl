# Several chains for the model entry points that run their own samplers
# (milestone M11, design note milestones/m11-uniform-models).
#
# The convention is the one of `bart` (src/fit.jl): a run has one seed; chain
# `c` draws from the stream `_chain_rng(seed, c)`, which depends on `(seed, c)`
# only, so a seed alone reproduces a run whatever the number of threads or the
# order in which the chains' tasks run. One chain keeps the behaviour each
# entry point had before M11: with `seed` its stream is `_chain_rng(seed, 1)`
# (the same as chain 1 of a run with several chains); with `rng` the chain
# draws from `rng` itself and no seed is recorded. With several chains and
# `rng`, the seed is drawn from `rng` and recorded.

# The random streams of `nchains` chains and the seed recorded in the fit.
function _chain_streams(seed, rng, nchains::Int)
    if nchains == 1
        stream, realized = _resolve_stream(seed, rng, 1)
        return (AbstractRNG[stream], realized)
    end
    realized = _resolve_seed(seed, rng)
    return (AbstractRNG[_chain_rng(realized, c) for c in 1:nchains], realized)
end

# `f(c)` for every chain `c`, one task per chain when Julia has several
# threads. The chains share nothing mutable, so the results do not depend on
# the schedule.
function _run_chains(f, nchains::Int)
    (nchains == 1 || Threads.nthreads() == 1) && return [f(c) for c in 1:nchains]
    tasks = [Threads.@spawn f(c) for c in 1:nchains]
    return [fetch(t) for t in tasks]
end

# Chain results concatenated chain by chain: draw `d` of chain `c` is element
# `(c - 1) * nsave + d` of the pooled vector.
_pool_chains(parts::Vector{<:AbstractVector}) = reduce(vcat, parts)

# Arrays whose last dimension is the draw, concatenated along it.
_pool_chains_last(parts::Vector{<:AbstractArray{T, N}}) where {T, N} = cat(parts...; dims = N)

# A vector of per-chain draw vectors as an `nsave × nchains` matrix.
_chain_matrix(parts::Vector{<:AbstractVector}) = reduce(hcat, parts)

# ─── Draw-based verbs shared by the fit types (M11) ──────────────────────────
# A fit type with retained draws of its mean function supplies them as an
# array of size `(nsave, nchains, nrows)` in the units of the response; the
# credible interval, the posterior predictive draws and the predictive
# interval are then formed here, as for `BARTFit` (src/predict.jl): quantiles
# of the draws pooled over chains (type 7), and noise variates consumed in the
# storage order of the result.

# Equal-tailed intervals of the pooled draws at each row.
function _draws_interval(draws::AbstractArray{T, 3}, level) where {T}
    probability = _check_level(level)
    nrows = size(draws, 3)
    lower = Vector{T}(undef, nrows)
    upper = Vector{T}(undef, nrows)
    column = Vector{T}(undef, size(draws, 1) * size(draws, 2))
    tail = (1 - probability) / 2
    for row in 1:nrows
        copyto!(column, view(draws, :, :, row))
        sort!(column)
        lower[row] = _sorted_quantile(column, tail)
        upper[row] = _sorted_quantile(column, 1 - tail)
    end
    return (lower = lower, upper = upper)
end

# Add `sd[draw, chain, row] * z` (a common `sd[draw, chain]` when `sd` is a
# matrix) to every element, with standard normal `z` drawn in storage order.
function _add_gaussian_noise!(
        draws::AbstractArray{T, 3}, sd::AbstractMatrix,
        rng::AbstractRNG
    ) where {T}
    size(sd) == (size(draws, 1), size(draws, 2)) ||
        error("internal: noise scales of size $(size(sd)) for draws of size $(size(draws))")
    for row in axes(draws, 3), chain in axes(draws, 2), draw in axes(draws, 1)
        draws[draw, chain, row] += T(sd[draw, chain]) * randn(rng, T)
    end
    return draws
end

function _add_gaussian_noise!(
        draws::AbstractArray{T, 3}, sd::AbstractArray{<:Real, 3},
        rng::AbstractRNG
    ) where {T}
    size(sd) == size(draws) ||
        error("internal: noise scales of size $(size(sd)) for draws of size $(size(draws))")
    for row in axes(draws, 3), chain in axes(draws, 2), draw in axes(draws, 1)
        draws[draw, chain, row] += T(sd[draw, chain, row]) * randn(rng, T)
    end
    return draws
end

# The posterior mean over draws and chains of a `(nsave, nchains, nrows)` array.
_draws_mean(draws::AbstractArray{T, 3}) where {T} =
    vec(sum(draws; dims = (1, 2))) ./ (size(draws, 1) * size(draws, 2))
