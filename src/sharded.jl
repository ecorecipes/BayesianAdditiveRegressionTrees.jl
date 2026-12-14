# Backlog gap 31: R BART's divide-and-combine probit model (`rs.pbart`) and its
# stratified shard assignment (`stratrs`), from the approved specification
# design note specs/bart-r-rs-pbart-srstepwise (implementer role; no engine
# source read). The shards are fitted by `bart` with a probit outcome on one
# cutpoint grid built from all rows, and their draws are pooled with equal
# weight: the result is the equal-weight mixture of the shard posteriors, an
# approximation of a different object than the full-data posterior. The
# engine's quirks (every row of a stratum of one row sent to shard 2, `P > 0`
# collapsing to two strata, non-integer shard counts, a constant column with a
# cutpoint) are recorded as divergences in design note parity/bart-r-rs-pbart,
# not copied.

# A uniformly random permutation of `1:n` (Fisher and Yates).
function _shuffle_indices(rng::AbstractRNG, n::Int)
    order = collect(1:n)
    for i in n:-1:2
        j = rand(rng, 1:i)
        order[i], order[j] = order[j], order[i]
    end
    return order
end

# The quantiles are R's default definition, `_quantile_type7` (src/survival.jl).

# The stratum of each row: its rank among the distinct values (`bands = 0`)
# or its quantile band (`bands >= 1`).
function _strata(y::AbstractVector, bands::Int)
    n = length(y)
    for (i, value) in enumerate(y)
        ismissing(value) && throw(ArgumentError("y must not hold missing values, got missing at $i"))
        value isa Real && !isfinite(value) && throw(
            ArgumentError(
                "y must hold finite values, got $(repr(value)) at $i"
            )
        )
    end
    if bands == 0
        levels = sort!(unique(y))
        index = Dict(level => k for (k, level) in enumerate(levels))
        return [index[value] for value in y], length(levels)
    end
    all(value -> value isa Real, y) || throw(
        ArgumentError(
            "bands = $bands needs a real-valued y, got an element type $(eltype(y))"
        )
    )
    sorted = sort!(Float64[value for value in y])
    cuts = [_quantile_type7(sorted, b / bands) for b in 1:(bands - 1)]
    # Band b holds the rows with Q_{(b-1)/P} < y <= Q_{b/P}; the first band
    # includes the minimum and the last the maximum.
    return [searchsortedfirst(cuts, Float64(value)) for value in y], bands
end

"""
    stratified_shards(y, nshards; bands = 0, seed = nothing, rng = nothing) -> Vector{Int}

Assign the rows of `y` to `nshards` shards so that every stratum of `y` is
spread over the shards as evenly as possible (the shard assignment of R
BART's `stratrs`, behind its `rs.pbart`). Returns a vector of shard labels in
`1:nshards`, one per row.

The strata are the distinct values of `y` with `bands = 0` (the default, for a
binary or categorical outcome), or with `bands = P >= 1` the `P` bands between
consecutive sample quantiles `Q_{b/P}` of a real `y` (R's default quantile
definition; band `b` holds `Q_{(b-1)/P} < y <= Q_{b/P}`), so `bands = 1` is one
stratum. The strata are taken in increasing order; within each, the rows are
put in a uniformly random order and dealt to the shards in turn, the turn
continuing from one stratum to the next and starting at a uniformly random
shard. Every shard therefore receives the floor or the ceiling of
`M / nshards` rows of each stratum of `M` rows, and the floor or the ceiling
of `n / nshards` rows in all.

This differs from `stratrs` in two recorded ways: the engine restarts the
deal at shard 2 in every stratum, so a continuous `y` with distinct values
sends every row to shard 2, and its `P > 0` gives exactly two strata (the
rows at or below `Q_{(P-1)/P}` and those above), not `P`.

The assignment is random: unseeded unless `seed` (an integer) or `rng` is
given. Missing or non-finite values of `y`, `nshards < 1` and a negative
`bands` are errors.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> y = [0, 0, 0, 0, 0, 0, 1, 1, 1];

julia> shards = stratified_shards(y, 3; seed = 1);

julia> [count(==(h), shards[y .== 0]) for h in 1:3], [count(==(h), shards[y .== 1]) for h in 1:3]
([2, 2, 2], [1, 1, 1])
```
"""
function stratified_shards(y, nshards; bands = 0, seed = nothing, rng = nothing)
    y isa AbstractVector || throw(ArgumentError("y must be a vector, got $(typeof(y))"))
    Base.require_one_based_indexing(y)
    C = _check_integer("nshards", nshards; min = 1)
    P = _check_integer("bands", bands; min = 0)
    isempty(y) && throw(ArgumentError("y must not be empty"))
    stratum, nstrata = _strata(y, P)
    generator = Xoshiro(_resolve_seed(seed, rng))
    turn = rand(generator, 0:(C - 1))
    shards = Vector{Int}(undef, length(y))
    for s in 1:nstrata
        rows = findall(==(s), stratum)
        for k in _shuffle_indices(generator, length(rows))
            shards[rows[k]] = turn + 1
            turn = (turn + 1) % C
        end
    end
    return shards
end

"""
    ShardedFit

The result of [`bart_sharded`](@ref): one probit [`BARTFit`](@ref) per shard
(`fits`), fitted to the rows `findall(==(h), shards)` only, all on one
cutpoint grid built from every training row and with one common offset
(`offset`). `seed` is the seed that determined the shard assignment and every
shard's chains (shard `h` uses a seed derived from `(seed, h)`).

The pooled draws, read by [`predict`](@ref predict(::ShardedFit, ::Any)) and
[`predict_latent`](@ref predict_latent(::ShardedFit, ::Any)), are the draws of
all shards together with equal weight: the mixture
`(1/C) Σ_h p(f | y_{S_h})` of the shard posteriors, not the posterior given
all rows. Its spread at a point is about that of a fit to `n / C` rows plus
the spread between the shard means, wider than the full-data posterior's.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(range(0, 1; length = 40)), 40, 1);

julia> fit = bart_sharded(X, Int.(vec(X) .> 0.5); nshards = 2, ntrees = 5, nburn = 10,
           nsave = 5, seed = 2);

julia> fit isa ShardedFit, length(fit.fits), fit.fits[1].data.cutpoints == fit.fits[2].data.cutpoints
(true, 2, true)
```
"""
struct ShardedFit{F <: BARTFit}
    fits::Vector{F}
    shards::Vector{Int}
    offset::Float64
    seed::UInt64
end

"""
    bart_sharded(X, y; nshards = fld(length(y), 2000), shards = nothing,
                 outcome = ProbitOutcome(), cutpoints = UniformGrid(100),
                 nchains = 2, nburn = 100, nsave = 500, seed = nothing, rng = nothing,
                 kwargs...) -> ShardedFit

Divide-and-combine probit BART for large `n` (R BART's `rs.pbart`): the rows
are split into `nshards` shards by [`stratified_shards`](@ref) on the labels,
so that each shard holds the floor or the ceiling of its share of each label;
each shard gets its own probit [`bart`](@ref) fit with `nchains` chains on its
own rows only, with the full model and unmodified priors (no power `1/C` on
the prior, no inflated likelihood); and the draws of all shards are pooled
with equal weight.

The pooled draws describe the equal-weight mixture of the shard posteriors,
an approximation that is **not** the posterior given all `n` rows: each shard
conditions on about `n / C` rows, so the mixture is wider than the full-data
posterior, and with `C` growing in proportion to `n` (as the default does)
it does not concentrate as `n` grows. Its mean is the average of the shard
posterior means.

- `y`: labels exactly 0 or 1.
- `nshards`: at least 2. The default is R BART's `floor(n/2000)`, which is
  an error below `n = 4000`.
- `shards`: a supplied assignment instead, one label in `1:C` per row with
  every shard non-empty; `nshards` is then `C` (giving both requires them to
  agree).
- `outcome`: a [`ProbitOutcome`](@ref). With `offset = nothing` (the
  default) the common offset is `Φ⁻¹(mean(y))` over all rows, as `bart`
  computes it on one data set; R BART's `rs.pbart` uses `offset = 0`, which
  `ProbitOutcome(offset = 0)` gives. Other outcomes are not implemented.
- `cutpoints`: the cutpoint rule ([`UniformGrid`](@ref) with R BART's
  `numcut = 100`, [`MidpointGrid`](@ref), [`QuantileGrid`](@ref)) or the
  grids themselves, applied once to all rows; every shard gets these grids,
  so the trees of all shards are on one grid. A constant column has no
  cutpoint.
- `nchains`, `nburn`, `nsave`, `nthin`: per shard, as in [`bart`](@ref); the
  defaults are R BART's (`mc.cores = 2`, `nskip = 100`, `ndpost = 1000`
  split over the two chains). The fit holds `nshards × nchains × nsave`
  pooled draws.
- `seed`, `rng`: one seed determines the assignment (from a seed derived
  from `(seed, 0)`) and every shard (from `(seed, h)`); unseeded otherwise.
- The other keywords (`ntrees`, which is 50 by default for a binary outcome,
  `k`, `alpha`, `beta`, `retain`, ...) are passed to every shard's
  [`bart`](@ref); `retain` must keep `:trees`.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(range(0, 1; length = 60)), 60, 1);

julia> y = Int.(vec(X) .> 0.5);

julia> fit = bart_sharded(X, y; nshards = 3, ntrees = 10, nburn = 20, nsave = 10, seed = 1);

julia> length(fit.fits), [count(==(h), fit.shards) for h in 1:3]
(3, [20, 20, 20])

julia> size(predict(fit, [0.2; 0.8;;]; draws = true))   # nsave × (nchains · nshards) × rows
(10, 6, 2)
```
"""
function bart_sharded(
        X::AbstractMatrix, y::AbstractVector; nshards = nothing,
        shards = nothing, outcome::AbstractOutcome = ProbitOutcome(),
        cutpoints = UniformGrid(100), nchains = 2, nburn = 100, nsave = 500, nthin = 1,
        seed = nothing, rng = nothing, retain = :trees, float_type = Float64, kwargs...
    )
    outcome isa ProbitOutcome || throw(
        NotImplementedError(
            "outcome",
            repr(outcome), "ProbitOutcome() (R BART's rs.pbart is a probit model)"
        )
    )
    for key in (:preprocessing, :weights, :offset, :initial_trees)
        haskey(kwargs, key) && throw(
            NotImplementedError(
                String(key),
                repr(kwargs[key]), "$key = nothing in bart_sharded"
            )
        )
    end
    # The hot deck of `bart` (gap 6) imputes from the rows of one fit; with
    # shards its grids and donors would have to be shared, which is not
    # specified.
    haskey(kwargs, :missing_values) && throw(
        NotImplementedError(
            "missing_values",
            repr(kwargs[:missing_values]) * " in bart_sharded",
            "complete predictors (impute them first, for example with hotdeck_impute)"
        )
    )
    n = length(y)
    size(X, 1) == n || throw(
        ArgumentError(
            "X must have one row per label ($n), got $(size(X, 1)) rows"
        )
    )
    labels = _check_binary_labels(y)
    _check_keeps_trees(retain, kwargs)
    realized = _resolve_seed(seed, rng)
    assignment, C = if shards === nothing
        C = nshards === nothing ? fld(n, 2000) : nshards
        (C isa Integer && !(C isa Bool) && C >= 2) || throw(
            ArgumentError(
                "nshards must be an integer >= 2, got $(repr(C))" *
                    (nshards === nothing ? " (the default floor(n / 2000) with n = $n)" : "")
            )
        )
        C > n && throw(
            ArgumentError(
                "nshards must not exceed the number of rows ($n), got $C"
            )
        )
        stratified_shards(labels, C; seed = _component_seed(realized, 0)), Int(C)
    else
        _check_shards(shards, n, nshards)
    end
    F = _check_float_type(float_type)
    offset = outcome.offset === nothing ?
        first(_probit_offset(outcome, labels)) : outcome.offset
    grids = if cutpoints === nothing || cutpoints isa Union{MidpointGrid, QuantileGrid, UniformGrid}
        BARTData(X, zeros(F, n); float_type = F, cutpoints = cutpoints).cutpoints
    else
        _supplied_cutpoints(F, cutpoints, size(X, 2))
    end
    shard_outcome = ProbitOutcome(; offset = offset)
    fits = map(1:C) do h
        rows = findall(==(h), assignment)
        bart(
            X[rows, :], labels[rows]; outcome = shard_outcome, cutpoints = grids,
            nchains = nchains, nburn = nburn, nsave = nsave, nthin = nthin,
            seed = _component_seed(realized, h), retain = retain, float_type = F, kwargs...
        )
    end
    return ShardedFit(fits, assignment, offset, realized)
end

bart_sharded(X, y; kwargs...) = throw(
    ArgumentError(
        "bart_sharded takes a numeric matrix X and a vector of 0/1 labels y, got " *
            "$(typeof(X)) and $(typeof(y))"
    )
)

function _check_shards(shards, n::Int, nshards)
    shards isa AbstractVector || throw(
        ArgumentError(
            "shards must be a vector of shard labels, got $(typeof(shards))"
        )
    )
    length(shards) == n || throw(
        ArgumentError(
            "shards must have one label per row ($n), got $(length(shards))"
        )
    )
    for (i, s) in enumerate(shards)
        (s isa Integer && !(s isa Bool) && s >= 1) || throw(
            ArgumentError(
                "shards must hold positive integer labels, got $(repr(s)) at $i"
            )
        )
    end
    C = Int(maximum(shards))
    C >= 2 || throw(ArgumentError("shards must name at least 2 shards, got $C"))
    nshards === nothing || nshards == C || throw(
        ArgumentError(
            "nshards = $(repr(nshards)) disagrees with the $C shards of the supplied assignment"
        )
    )
    for h in 1:C
        any(==(h), shards) || throw(
            ArgumentError(
                "shards must give every shard in 1:$C at least one row; shard $h has none"
            )
        )
    end
    return Int[s for s in shards], C
end

nobs(fit::ShardedFit) = length(fit.shards)

function Base.show(io::IO, fit::ShardedFit)
    print(
        io, "ShardedFit(probit, ", length(fit.fits), " shards, ", length(fit.shards),
        " rows, ", sum(f -> f.transition.nsave * f.transition.nchains, fit.fits),
        " pooled draws)"
    )
    return nothing
end

# The draws of every shard side by side: nsave × (nchains · nshards) × nrows,
# shard by shard and chain by chain.
function _pooled_draws(fit::ShardedFit, Xnew, latent::Bool)
    parts = [
        latent ? predict_latent(f, Xnew; draws = true) : predict(f, Xnew; draws = true)
            for f in fit.fits
    ]
    return cat(parts...; dims = 2)
end

function _pooled_mean(draws::Array{<:Real, 3})
    m = size(draws, 1) * size(draws, 2)
    return vec(sum(draws; dims = (1, 2))) ./ m
end

"""
    predict(fit::ShardedFit, Xnew; draws = false)

The probability `Φ(o + f(x))` at the rows of `Xnew` under the pooled draws of
a [`ShardedFit`](@ref): their mean (a vector) or, with `draws = true`, the
draws, an `nsave × (nchains · nshards) × nrows` array with the chains of
shard 1 first. Every shard's draws count equally; see
[`bart_sharded`](@ref) for what the pooled draws describe.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(range(0, 1; length = 40)), 40, 1);

julia> fit = bart_sharded(X, Int.(vec(X) .> 0.5); nshards = 2, ntrees = 5, nburn = 10,
           nsave = 5, seed = 2);

julia> p = predict(fit, [0.1; 0.9;;]); length(p), all(0 .< p .< 1)
(2, true)
```
"""
function predict(fit::ShardedFit, Xnew; draws::Bool = false)
    pooled = _pooled_draws(fit, Xnew, false)
    return draws ? pooled : _pooled_mean(pooled)
end

"""
    predict_latent(fit::ShardedFit, Xnew; draws = false)

The latent value `o + f(x)` at the rows of `Xnew` under the pooled draws of a
[`ShardedFit`](@ref) (R BART's `yhat.test`): the mean or, with
`draws = true`, the `nsave × (nchains · nshards) × nrows` draws, laid out as
in [`predict`](@ref predict(::ShardedFit, ::Any)).

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(range(0, 1; length = 40)), 40, 1);

julia> fit = bart_sharded(X, Int.(vec(X) .> 0.5); nshards = 2, ntrees = 5, nburn = 10,
           nsave = 5, seed = 2);

julia> size(predict_latent(fit, [0.5;;]; draws = true))
(5, 4, 1)
```
"""
function predict_latent(fit::ShardedFit, Xnew; draws::Bool = false)
    pooled = _pooled_draws(fit, Xnew, true)
    return draws ? pooled : _pooled_mean(pooled)
end

"""
    fitted(fit::ShardedFit)

The posterior mean probability at each training row from the fit of **its
own shard** only (the in-shard fit of R BART's `yhat.shard`, useful for
checking each shard's chains). The pooled draws at the training rows are
`predict(fit, X)`.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(range(0, 1; length = 40)), 40, 1);

julia> fit = bart_sharded(X, Int.(vec(X) .> 0.5); nshards = 2, ntrees = 5, nburn = 10,
           nsave = 5, seed = 2);

julia> length(fitted(fit))
40
```
"""
function fitted(fit::ShardedFit)
    out = Vector{Float64}(undef, length(fit.shards))
    for (h, f) in enumerate(fit.fits)
        out[findall(==(h), fit.shards)] = fitted(f)
    end
    return out
end
