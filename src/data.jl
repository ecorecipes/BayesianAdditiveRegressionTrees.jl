# Validated training data: response transform, frozen cutpoint grids and
# binned predictors.
#
# Written from the review's AGENTS.md, sections "MVP contract",
# "Model, transformation and prior calibration" and "Tree prior, rule measure
# and legal support" (the cutpoint paragraph). Everything a model needs from
# the training predictors after construction is the bin matrix and the grids:
# routing `x[v] <= c` is decided exactly by an integer comparison (see
# `_bin_index`).

# The floating-point types the data layer is tested with. The code is generic
# in `T`, but a type is accepted only once its path is exercised by the suite.
const _DATA_FLOAT_TYPES = (Float64, Float32)

# ─── Response transform ─────────────────────────────────────────────────────

const _TRANSFORM_KINDS =
    (:training_range_half_unit, :constant_response_unit_scale, :supplied_affine)

"""
    ResponseTransform(offset, scale)
    ResponseTransform{T}(offset, scale)

The affine map between the original response `y` and the transformed response
`y* = (y - offset) / scale` on which every internal quantity lives. `offset`
must be finite and `scale` positive and finite. `T` defaults to `Float64`.

Constructed directly, the transform has `kind == :supplied_affine`: an
explicit choice by the caller, who is then responsible for priors that
correspond to that scale. [`BARTData`](@ref) fits the default transform from
the training response instead and records one of two other kinds:

- `:training_range_half_unit`: `offset = (min(y) + max(y)) / 2` and
  `scale = max(y) - min(y)`, which maps the training range to `[-0.5, 0.5]`
  (up to rounding).
- `:constant_response_unit_scale`: the fallback for a constant response,
  `offset = y[1]` and `scale = 1` in original units.

Use [`transform_response`](@ref), [`mean_to_original`](@ref),
[`sigma_to_original`](@ref), [`variance_to_original`](@ref),
[`sigma_to_transformed`](@ref) and [`loglikelihood_to_original`](@ref) to
move between the scales.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> transform = ResponseTransform(10.0, 4.0);

julia> transform.kind
:supplied_affine

julia> transform_response(transform, 12.0)
0.5

julia> ResponseTransform(0.0, 0.0)
ERROR: ArgumentError: response scale must be positive, got 0.0
[...]
```
"""
struct ResponseTransform{T <: AbstractFloat}
    offset::T
    scale::T
    kind::Symbol

    # The three-argument form is for the data layer, which records the kind
    # of a transform it fitted. Callers use the two-argument methods.
    function ResponseTransform{T}(offset::Real, scale::Real, kind::Symbol) where {T <: AbstractFloat}
        kind in _TRANSFORM_KINDS ||
            throw(
            ArgumentError(
                "response transform kind must be one of " *
                    "$(_list_options(_TRANSFORM_KINDS)), got $(repr(kind))"
            )
        )
        (offset isa Bool || scale isa Bool) && throw(
            ArgumentError(
                "response offset and scale must be real numbers, got " *
                    "$(repr(offset)) and $(repr(scale))"
            )
        )
        offset_t = T(offset) + zero(T)
        scale_t = T(scale)
        isfinite(offset_t) ||
            throw(ArgumentError("response offset must be finite as $T, got $(repr(offset))"))
        scale_t > 0 ||
            throw(ArgumentError("response scale must be positive, got $(repr(scale))"))
        isfinite(scale_t) ||
            throw(ArgumentError("response scale must be finite as $T, got $(repr(scale))"))
        return new{T}(offset_t, scale_t, kind)
    end
end

ResponseTransform{T}(offset::Real, scale::Real) where {T <: AbstractFloat} =
    ResponseTransform{T}(offset, scale, :supplied_affine)
ResponseTransform(offset::Real, scale::Real) = ResponseTransform{Float64}(offset, scale)

function Base.show(io::IO, transform::ResponseTransform{T}) where {T}
    print(
        io, "ResponseTransform{", T, "}(offset = ", transform.offset, ", scale = ",
        transform.scale, ", kind = ", repr(transform.kind), ")"
    )
    return nothing
end

"""
    transform_response(transform::ResponseTransform, y::Real)

Return the transformed response `y* = (y - offset) / scale`. Broadcast it over
a vector with `transform_response.(Ref(transform), y)`.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> transform_response(ResponseTransform(10.0, 4.0), 8.0)
-0.5
```
"""
@inline transform_response(transform::ResponseTransform{T}, y::Real) where {T} =
    (T(y) - transform.offset) / transform.scale

"""
    mean_to_original(transform::ResponseTransform, f::Real)

Return a mean-function value on the original response scale,
`offset + scale * f`. It is the inverse of [`transform_response`](@ref).

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> mean_to_original(ResponseTransform(10.0, 4.0), -0.5)
8.0
```
"""
@inline mean_to_original(transform::ResponseTransform{T}, f::Real) where {T} =
    transform.offset + transform.scale * T(f)

"""
    sigma_to_original(transform::ResponseTransform, sigma::Real)

Return a noise standard deviation on the original response scale,
`scale * sigma`. The offset does not enter.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> sigma_to_original(ResponseTransform(10.0, 4.0), 0.25)
1.0
```
"""
@inline sigma_to_original(transform::ResponseTransform{T}, sigma::Real) where {T} =
    transform.scale * T(sigma)

"""
    variance_to_original(transform::ResponseTransform, v::Real)

Return a noise variance on the original response scale, `scale^2 * v`.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> variance_to_original(ResponseTransform(10.0, 4.0), 0.0625)
1.0
```
"""
@inline variance_to_original(transform::ResponseTransform{T}, v::Real) where {T} =
    transform.scale * (transform.scale * T(v))

"""
    sigma_to_transformed(transform::ResponseTransform, sigma::Real)

Return a noise standard deviation given in original response units on the
transformed scale, `sigma / scale`. This is how a noise estimate supplied in
the units of `y` enters prior calibration.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> sigma_to_transformed(ResponseTransform(10.0, 4.0), 1.0)
0.25
```
"""
@inline sigma_to_transformed(transform::ResponseTransform{T}, sigma::Real) where {T} =
    T(sigma) / transform.scale

"""
    loglikelihood_to_original(transform::ResponseTransform, loglik::Real, n::Integer)

Return the Gaussian log likelihood of `n` observations on the original
response scale, given its value `loglik` on the transformed scale:
`loglik - n * log(scale)`. The term is the Jacobian of the change of variable
from `y` to `y*`.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> loglikelihood_to_original(ResponseTransform(0.0, 1.0), -3.5, 10)
-3.5

julia> loglikelihood_to_original(ResponseTransform(0.0, exp(1.0)), -3.5, 10)
-13.5
```
"""
@inline function loglikelihood_to_original(
        transform::ResponseTransform{T}, loglik::Real, n::Integer
    ) where {T}
    n >= 0 || throw(ArgumentError("n must be nonnegative, got $(repr(n))"))
    return T(loglik) - T(n) * log(transform.scale)
end

# AGENTS.md, "Model, transformation and prior calibration": midpoint and range
# are computed safely and an overflow is rejected, not replaced by another
# transform. `y` is already finite.
function _fit_response_transform(y::Vector{T}) where {T <: AbstractFloat}
    lo, hi = extrema(y)
    if lo == hi
        # Constant response: the offset is `y[1]` and the scale is one
        # original unit. The kind records the fallback, and calibration
        # (`gaussian_model_config`) always requires a supplied positive noise
        # scale, so nothing is divided by a zero range.
        return ResponseTransform{T}(y[1], one(T), :constant_response_unit_scale)
    end
    scale = hi - lo
    isfinite(scale) || throw(
        ArgumentError(
            "the range of y overflows $T: max(y) - min(y) is not finite for " *
                "min(y) = $lo, max(y) = $hi; rescale the response or supply a response transform"
        )
    )
    # `lo + hi` overflows only when both have the same sign and are huge; the
    # halved form is exact there. Otherwise the sum is the better-rounded form
    # (halving first would lose a bit for subnormal values).
    total = lo + hi
    offset = isfinite(total) ? total / 2 : lo / 2 + hi / 2
    return ResponseTransform{T}(offset, scale, :training_range_half_unit)
end

# ─── Input validation and materialization ───────────────────────────────────

function _check_real_eltype(name::AbstractString, E::Type)
    # AGENTS.md, "MVP contract": missing values and categoricals error rather
    # than being routed or numerically encoded. `Bool <: Real`, and a Bool
    # column is a category, not a measurement.
    if Missing <: E
        throw(
            ArgumentError(
                "$name must not allow missing values, got element type $E" *
                    (
                    name == "X" ? " (a matrix cannot carry the missing-value options; pass the " *
                        "predictors as a Tables.jl table with missing_values = :impute " *
                        "or :indicator, see PredictorMap, or use bart(X, y; " *
                        "missing_values = :hotdeck))" : ""
                )
            )
        )
    end
    (E <: Real && E !== Bool) || throw(
        ArgumentError(
            "$name must have a real, non-Bool element type, got element type $E"
        )
    )
    return nothing
end

# Convert to `T`, normalize negative zero and reject anything nonfinite. A
# value that is finite in its own type but overflows `T` is rejected too.
@inline function _to_finite(::Type{T}, name::AbstractString, value, position) where {T}
    (value isa Real && !(value isa Bool)) || throw(
        ArgumentError(
            "$name must contain real numbers, got $(repr(value)) of type $(typeof(value)) " *
                "at $position"
        )
    )
    # `+ zero(T)` maps -0.0 to 0.0, so that two values that compare equal have
    # one representation: distinct-value detection and the cutpoint hash then
    # cannot tell them apart either.
    x = T(value) + zero(T)
    isfinite(x) || throw(
        ArgumentError(
            "$name must be finite as $T, got $(repr(value)) at $position"
        )
    )
    return x
end

function _materialize_matrix(::Type{T}, name::AbstractString, X::AbstractMatrix) where {T}
    Base.require_one_based_indexing(X)
    _check_real_eltype(name, eltype(X))
    n, p = size(X)
    out = Matrix{T}(undef, n, p)
    for j in 1:p, i in 1:n
        out[i, j] = _to_finite(T, name, X[i, j], (i, j))
    end
    return out
end

function _materialize_vector(::Type{T}, name::AbstractString, y::AbstractVector) where {T}
    Base.require_one_based_indexing(y)
    _check_real_eltype(name, eltype(y))
    out = Vector{T}(undef, length(y))
    for i in eachindex(y)
        out[i] = _to_finite(T, name, y[i], i)
    end
    return out
end

function _check_float_type(float_type)
    float_type in _DATA_FLOAT_TYPES || throw(
        ArgumentError(
            "float_type must be one of $(join(_DATA_FLOAT_TYPES, ", ")), got $(repr(float_type))"
        )
    )
    return float_type
end

function _check_feature_names(feature_names, p::Int)
    feature_names === nothing && return String["x$j" for j in 1:p]
    feature_names isa AbstractVector || throw(
        ArgumentError(
            "feature_names must be a vector of strings, got $(repr(feature_names)) " *
                "of type $(typeof(feature_names))"
        )
    )
    length(feature_names) == p || throw(
        ArgumentError(
            "feature_names must have one name per column of X ($p), got $(length(feature_names))"
        )
    )
    names = String[
        _check_label("feature name", name isa Symbol ? String(name) : name)
            for name in feature_names
    ]
    allunique(names) ||
        throw(ArgumentError("feature_names must be unique, got $(repr(names))"))
    return names
end

# ─── Cutpoint grids ─────────────────────────────────────────────────────────

# Cutpoints of one predictor from its training values (AGENTS.md, "Tree
# prior, rule measure and legal support"). For adjacent sorted distinct values
# `a < b` the cutpoint `c` must satisfy `a <= c < b`, so that under `x <= c`
# the value `a` goes left and `b` goes right. The rounded midpoint is used
# when it lies strictly inside `(a, b)`. When it does not, which happens
# exactly when `b == nextfloat(a)` and no representable interior value
# exists, the lower endpoint `a` is the threshold and its index is recorded.
# A constant column yields no cutpoint and therefore no rule.
function _midpoint_cutpoints(column::AbstractVector{T}) where {T <: AbstractFloat}
    values = sort(column)
    cutpoints = T[]
    lower_endpoint = Int[]
    for i in 2:length(values)
        a, b = values[i - 1], values[i]
        a == b && continue
        # `a + b` overflows only for two huge values of the same sign, where
        # halving first is exact.
        total = a + b
        mid = isfinite(total) ? total / 2 : a / 2 + b / 2
        if a < mid < b
            push!(cutpoints, mid)
        else
            push!(cutpoints, a)
            push!(lower_endpoint, length(cutpoints))
        end
    end
    return cutpoints, lower_endpoint
end

# An explicitly supplied grid: one ordered, duplicate-free, finite vector per
# predictor. Order is checked after conversion to `T`, because two distinct
# `Float64` values can collapse to one `Float32`.
function _supplied_cutpoints(::Type{T}, cutpoints, p::Int) where {T}
    cutpoints isa AbstractVector || throw(
        ArgumentError(
            "cutpoints must be a vector with one vector of cutpoints per column of X, " *
                "got $(typeof(cutpoints))"
        )
    )
    length(cutpoints) == p || throw(
        ArgumentError(
            "cutpoints must have one vector per column of X ($p), got $(length(cutpoints))"
        )
    )
    grids = Vector{Vector{T}}(undef, p)
    for j in 1:p
        grid = cutpoints[j]
        grid isa AbstractVector || throw(
            ArgumentError(
                "cutpoints[$j] must be a vector of real numbers, got $(typeof(grid))"
            )
        )
        converted = _materialize_vector(T, "cutpoints[$j]", grid)
        for k in 2:length(converted)
            converted[k - 1] < converted[k] || throw(
                ArgumentError(
                    "cutpoints[$j] must be strictly increasing as $T, got $(converted[k - 1]) " *
                        "followed by $(converted[k]) at position $k"
                )
            )
        end
        grids[j] = converted
    end
    return grids
end

# ─── Grid rules with a maximum count ────────────────────────────────────────
# Added for roadmap M5. The quantile rule keeps a subset of the midpoint grid
# chosen by the empirical distribution of the training values; the uniform
# rule spaces cutpoints evenly over the training range, the convention the
# manuals of R's BART (`numcut`) and dbarts (`numcut`, `usequants = FALSE`)
# describe. Both fall back to the full midpoint grid when it has no more than
# the maximum number of cutpoints, and both depend on the training column
# alone.

"""
    MidpointGrid()

The default cutpoint rule of [`BARTData`](@ref): one cutpoint between each
pair of adjacent distinct training values of a predictor (the midpoint, or
the lower value when the two are adjacent floating-point numbers). Recorded
as `:training_midpoints`. Passing it is the same as passing nothing.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> BARTData(reshape([0.0, 1.0, 2.0, 4.0], 4, 1), [1.0, 2.0, 3.0, 4.0];
                cutpoints = MidpointGrid()).cutpoints[1]
3-element Vector{Float64}:
 0.5
 1.5
 3.0
```
"""
struct MidpointGrid end

"""
    QuantileGrid(max_cutpoints)

A cutpoint rule for [`BARTData`](@ref) with at most `max_cutpoints`
cutpoints per predictor, placed by the empirical distribution of the
training values. When the midpoint grid of a predictor has at most
`max_cutpoints` cutpoints it is used whole. Otherwise, for
`j = 1, ..., max_cutpoints`, let `a` be the training value of rank
`ceil(j n / (max_cutpoints + 1))` among the `n` sorted training values; the
cutpoint is the midpoint between `a` and the next larger distinct value
(none when `a` is the largest). Duplicates are dropped, so the grid is a
subset of the midpoint grid with roughly equal numbers of training rows
between consecutive cutpoints, and it can have fewer than `max_cutpoints`
entries when values repeat. Recorded as `:training_quantiles`.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(1.0:9.0), 9, 1);

julia> BARTData(X, collect(1.0:9.0); cutpoints = QuantileGrid(2)).cutpoints[1]
2-element Vector{Float64}:
 3.5
 6.5
```
"""
struct QuantileGrid
    max_cutpoints::Int
    function QuantileGrid(max_cutpoints::Integer)
        return new(_check_integer("max_cutpoints", max_cutpoints; min = 1))
    end
end
QuantileGrid(max_cutpoints) = throw(
    ArgumentError(
        "max_cutpoints must be a positive integer, got $(repr(max_cutpoints))"
    )
)

"""
    UniformGrid(max_cutpoints)

A cutpoint rule for [`BARTData`](@ref) with at most `max_cutpoints`
cutpoints per predictor, evenly spaced over the training range. When the
midpoint grid of a predictor has at most `max_cutpoints` cutpoints it is
used whole. Otherwise the cutpoints are `lo + k (hi - lo) / (max_cutpoints + 1)`
for `k = 1, ..., max_cutpoints`, with `lo` and `hi` the smallest and largest
training values; some of them may separate no two training values. A
constant predictor has no cutpoint. Recorded as `:training_uniform`.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape([0.0, 1.0, 2.0, 3.0, 4.0, 10.0], 6, 1);

julia> BARTData(X, collect(1.0:6.0); cutpoints = UniformGrid(4)).cutpoints[1]
4-element Vector{Float64}:
 2.0
 4.0
 6.0
 8.0
```
"""
struct UniformGrid
    max_cutpoints::Int
    function UniformGrid(max_cutpoints::Integer)
        return new(_check_integer("max_cutpoints", max_cutpoints; min = 1))
    end
end
UniformGrid(max_cutpoints) = throw(
    ArgumentError(
        "max_cutpoints must be a positive integer, got $(repr(max_cutpoints))"
    )
)

function _quantile_cutpoints(column::AbstractVector{T}, m::Int) where {T <: AbstractFloat}
    midpoints, lower_endpoint = _midpoint_cutpoints(column)
    length(midpoints) <= m && return midpoints, lower_endpoint
    sorted = sort(column)
    n = length(sorted)
    distinct = unique(sorted)
    selected = Int[]
    for j in 1:m
        rank = max(cld(j * n, m + 1), 1)
        # The midpoint grid has one cutpoint per adjacent pair of distinct
        # values, in order, so the pair starting at `a` has the index of `a`.
        d = searchsortedfirst(distinct, sorted[rank])
        d < length(distinct) && push!(selected, d)
    end
    unique!(sort!(selected))
    lower = Int[position for (position, d) in enumerate(selected) if d in lower_endpoint]
    return midpoints[selected], lower
end

function _uniform_cutpoints(column::AbstractVector{T}, m::Int) where {T <: AbstractFloat}
    midpoints, lower_endpoint = _midpoint_cutpoints(column)
    length(midpoints) <= m && return midpoints, lower_endpoint
    lo, hi = extrema(column)
    span = hi - lo
    step = isfinite(span) ? span / (m + 1) : hi / (m + 1) - lo / (m + 1)
    cuts = T[]
    for k in 1:m
        c = lo + k * step
        # Rounding can only repeat a value or reach `hi`; neither is a new
        # cutpoint that separates training values.
        (lo <= c < hi && (isempty(cuts) || c > cuts[end])) && push!(cuts, c)
    end
    return cuts, Int[]
end

# The cutpoint grids of every column under one rule, with the source a
# `GaussianModelConfig` records.
function _training_cutpoints(X::Matrix{T}, rule) where {T}
    p = size(X, 2)
    grids = Vector{Vector{T}}(undef, p)
    lower_endpoint = Vector{Vector{Int}}(undef, p)
    for j in 1:p
        column = view(X, :, j)
        grids[j], lower_endpoint[j] = if rule isa QuantileGrid
            _quantile_cutpoints(column, rule.max_cutpoints)
        elseif rule isa UniformGrid
            _uniform_cutpoints(column, rule.max_cutpoints)
        else
            _midpoint_cutpoints(column)
        end
    end
    source = rule isa QuantileGrid ? :training_quantiles :
        rule isa UniformGrid ? :training_uniform : :training_midpoints
    return grids, lower_endpoint, source
end

# ─── Binning ────────────────────────────────────────────────────────────────

# The bin of `x` is the number of cutpoints strictly below it, a value in
# `0:K` for a grid of `K` cutpoints. Because the grid is strictly increasing,
# `c[j] < x` for `j <= bin` and `c[j] >= x` for `j > bin`, hence for every
# one-based cutpoint index `k`
#
#     x <= c[k]   if and only if   bin < k.
#
# The equivalence is exact: it involves comparisons only, no arithmetic. It
# holds for values equal to a cutpoint, below the smallest and above the
# largest, so new observations route by the same rule as training rows
# (AGENTS.md, "MVP contract": no clamping, no extrapolation smoothing).
@inline _bin_index(cutpoints::AbstractVector{T}, x::T) where {T} =
    searchsortedfirst(cutpoints, x) - 1

# Whether an observation in `bin` goes left at the rule with one-based
# cutpoint index `k` of the same predictor.
@inline _routes_left(bin::Integer, k::Integer) = bin < k

# Bins take the values `0:K`, so `K` itself must be representable:
# `UInt8` holds grids of up to 255 cutpoints (256 bins), `UInt16` up to
# 65535, and so on. The type is chosen from the largest grid of the data set.
function _bin_type(max_cutpoints::Integer)
    max_cutpoints <= typemax(UInt8) && return UInt8
    max_cutpoints <= typemax(UInt16) && return UInt16
    max_cutpoints <= typemax(UInt32) && return UInt32
    return UInt64
end

function _bin_matrix(::Type{B}, X::Matrix{T}, grids::Vector{Vector{T}}) where {B, T}
    n, p = size(X)
    bins = Matrix{B}(undef, n, p)
    for j in 1:p
        grid = grids[j]
        for i in 1:n
            bins[i, j] = _bin_index(grid, X[i, j]) % B
        end
    end
    return bins
end

# ─── Canonical hashes ───────────────────────────────────────────────────────
# One line of JSON with a fixed layout, written by hand for the reasons given
# in fingerprints.jl. Floats are printed in their shortest round-trip decimal
# form, which is computed in integer arithmetic and is the same on every
# platform; the float type is part of the bytes because the same decimals
# denote different grids in `Float32` and `Float64`. Changing the layout must
# bump the format string.

const _CUTPOINTS_FORMAT = "bart-cutpoints/1"
const _FEATURES_FORMAT = "bart-features/1"

function _cutpoints_canonical_string(grids::Vector{Vector{T}}) where {T}
    io = IOBuffer()
    print(io, "{\"format\":")
    _write_json_string(io, _CUTPOINTS_FORMAT)
    print(io, ",\"float_type\":")
    _write_json_string(io, string(T))
    print(io, ",\"cutpoints\":[")
    for (j, grid) in enumerate(grids)
        j == 1 || print(io, ',')
        print(io, '[')
        for (k, c) in enumerate(grid)
            k == 1 || print(io, ',')
            isfinite(c) || error("non-finite cutpoint reached canonical serialization: $c")
            # `+ zero(T)`: one representation of zero, as for the data.
            print(io, c + zero(T))
        end
        print(io, ']')
    end
    print(io, "]}")
    return String(take!(io))
end

# Every predictor is numeric in this version. The kind is written out so that
# a later categorical or missing-aware layout cannot share a digest with it.
function _features_canonical_string(names::Vector{String})
    io = IOBuffer()
    print(io, "{\"format\":")
    _write_json_string(io, _FEATURES_FORMAT)
    print(io, ",\"features\":[")
    for (j, name) in enumerate(names)
        j == 1 || print(io, ',')
        print(io, "{\"name\":")
        _write_json_string(io, name)
        print(io, ",\"kind\":\"numeric\"}")
    end
    print(io, "]}")
    return String(take!(io))
end

# ─── BARTData ───────────────────────────────────────────────────────────────

"""
    BARTData(X, y; float_type = Float64, cutpoints = nothing,
             response_transform = nothing, feature_names = nothing,
             preprocessing = nothing)
    BARTData(table, y; missing_values = :error, impute = :median,
             unseen_levels = :error, categorical = nothing, ordered = nothing,
             kwargs...)

Validated, frozen training data for a Gaussian BART model: the transformed
response, the cutpoint grid of every predictor, and the predictors stored as
bin indices. `X` is a real matrix with observations in rows and predictors in
columns; `y` is a real vector with one continuous response per row.

Construction converts the data to `float_type` once and rejects, with an
`ArgumentError` that states what was received: zero rows, a length of `y`
different from the number of rows, element types that allow `missing` or are
not real (including `Bool`), and any value that is not finite in
`float_type`. A matrix with zero columns is allowed and describes an
intercept-only model.

With a Tables.jl `table` in place of `X`, a [`PredictorMap`](@ref) is fitted
on its columns with the given options and the encoded matrix is used, with
the map as `preprocessing`.

# Arguments

- `float_type = Float64`: `Float64` or `Float32`. Every stored number and
  every later computation uses it.
- `cutpoints = nothing`: by default each predictor's grid is built from its
  sorted distinct training values, one cutpoint between each adjacent pair:
  the midpoint, or the lower value of the pair when the two are adjacent
  floating-point numbers and nothing lies between them. A constant predictor
  has no cutpoint ([`MidpointGrid`](@ref)). [`QuantileGrid`](@ref) and
  [`UniformGrid`](@ref) cap the number of cutpoints per predictor. Pass a
  vector with one strictly increasing vector per column to supply the grids
  instead.
- `response_transform = nothing`: by default the training range of `y` is
  mapped to `[-0.5, 0.5]`; a constant `y` uses offset `y[1]` and scale 1. A
  range that overflows `float_type` is an error. Pass a
  [`ResponseTransform`](@ref) to supply the affine map instead.
- `feature_names = nothing`: unique nonempty names, one per column; the
  default is `"x1"`, `"x2"`, and so on.
- `preprocessing = nothing`: the [`PredictorMap`](@ref) that produced the
  columns of `X` from a table. Its model column names become the feature
  names (so `feature_names` must then be `nothing`) and, unless it is a plain
  map of numeric columns, it enters the feature digest. Without one, a plain
  map of the numeric columns of `X` is recorded.

# Fields

- `y`: the transformed response, a `Vector{T}`.
- `bins`: an `n × p` matrix of bin indices. The bin of a value is the number
  of cutpoints of its column strictly below it, so for the `k`-th cutpoint
  `c` of column `j`, `X[i, j] <= c` holds exactly when `bins[i, j] < k`. The
  element type `B` is the smallest unsigned integer type that holds the
  largest grid: `UInt8` when no column has more than 255 cutpoints, `UInt16`
  up to 65535, and so on.
- `cutpoints`: one strictly increasing `Vector{T}` per column.
- `lower_endpoint_cutpoints`: for each column, the indices of the cutpoints
  that are the lower value of an adjacent pair instead of a midpoint.
- `transform`: the [`ResponseTransform`](@ref).
- `feature_names`, `cutpoint_source` (`:training_midpoints`,
  `:training_quantiles`, `:training_uniform` or `:supplied_grid`).
- `cutpoints_sha256`, `features_sha256`: SHA-256 digests of canonical
  serializations of the grids and of the ordered feature layout (including
  the preprocessing map when it is not plain), in the form
  [`GaussianModelConfig`](@ref) records.
- `preprocessing`: the [`PredictorMap`](@ref) from input variables to model
  columns; [`predictor_groups`](@ref) reads the grouping from it.

The original predictor matrix is not kept: the bins and the grids determine
every routing decision. The struct is immutable; its arrays must not be
modified. Use [`bin_predictors`](@ref) to bin new observations on the same
grids.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = [0.0 5.0; 1.0 5.0; 2.0 5.0; 3.0 5.0];

julia> data = BARTData(X, [1.0, 2.0, 4.0, 5.0]);

julia> data.cutpoints
2-element Vector{Vector{Float64}}:
 [0.5, 1.5, 2.5]
 []

julia> data.bins
4×2 Matrix{UInt8}:
 0x00  0x00
 0x01  0x00
 0x02  0x00
 0x03  0x00

julia> data.y
4-element Vector{Float64}:
 -0.5
 -0.25
  0.25
  0.5

julia> BARTData(X, [1.0, 2.0, NaN, 5.0])
ERROR: ArgumentError: y must be finite as Float64, got NaN at 3
[...]
```
"""
struct BARTData{T <: AbstractFloat, B <: Unsigned}
    y::Vector{T}
    bins::Matrix{B}
    cutpoints::Vector{Vector{T}}
    lower_endpoint_cutpoints::Vector{Vector{Int}}
    transform::ResponseTransform{T}
    feature_names::Vector{String}
    cutpoint_source::Symbol
    cutpoints_sha256::String
    features_sha256::String
    preprocessing::PredictorMap

    function BARTData(
            X::AbstractMatrix, y::AbstractVector;
            float_type = Float64, cutpoints = nothing, response_transform = nothing,
            feature_names = nothing, preprocessing = nothing
        )
        T = _check_float_type(float_type)
        n, p = size(X)
        n >= 1 || throw(
            ArgumentError(
                "X must have at least one row, got size $(size(X))"
            )
        )
        length(y) == n || throw(
            ArgumentError(
                "y must have one element per row of X ($n), got length $(length(y))"
            )
        )
        X_t = _materialize_matrix(T, "X", X)
        y_t = _materialize_vector(T, "y", y)
        map = if preprocessing === nothing
            _plain_predictor_map(_check_feature_names(feature_names, p), X_t)
        elseif preprocessing isa PredictorMap
            feature_names === nothing || throw(
                ArgumentError(
                    "feature_names must be nothing when a preprocessing map is supplied, whose " *
                        "column names are the feature names; got $(repr(feature_names))"
                )
            )
            length(preprocessing.column_names) == p || throw(
                ArgumentError(
                    "the preprocessing map has $(length(preprocessing.column_names)) model " *
                        "columns, but X has $p"
                )
            )
            preprocessing
        else
            throw(
                ArgumentError(
                    "preprocessing must be nothing or a PredictorMap, got " *
                        "$(repr(preprocessing)) of type $(typeof(preprocessing))"
                )
            )
        end
        names = copy(map.column_names)

        transform = if response_transform === nothing
            _fit_response_transform(y_t)
        elseif response_transform isa ResponseTransform
            # Whatever its history, a transform passed in was not fitted to
            # this response, so it is recorded as supplied.
            ResponseTransform{T}(
                response_transform.offset, response_transform.scale,
                :supplied_affine
            )
        else
            throw(
                ArgumentError(
                    "response_transform must be nothing or a ResponseTransform, got " *
                        "$(repr(response_transform)) of type $(typeof(response_transform))"
                )
            )
        end
        y_star = Vector{T}(undef, n)
        for i in 1:n
            value = transform_response(transform, y_t[i])
            isfinite(value) || throw(
                ArgumentError(
                    "the transformed response is not finite as $T for y = $(y_t[i]) at $i " *
                        "with offset $(transform.offset) and scale $(transform.scale)"
                )
            )
            y_star[i] = value
        end

        if cutpoints === nothing || cutpoints isa Union{MidpointGrid, QuantileGrid, UniformGrid}
            grids, lower_endpoint, source = _training_cutpoints(X_t, cutpoints)
        else
            grids = _supplied_cutpoints(T, cutpoints, p)
            lower_endpoint = [Int[] for _ in 1:p]
            source = :supplied_grid
        end

        B = _bin_type(maximum(length, grids; init = 0))
        bins = _bin_matrix(B, X_t, grids)
        return new{T, B}(
            y_star, bins, grids, lower_endpoint, transform, names, source,
            bytes2hex(sha256(_cutpoints_canonical_string(grids))),
            _features_sha256(map), map
        )
    end

    # Reassembly from stored fields (serialization.jl). The digests are
    # recomputed and must equal the stored ones, so a damaged or edited
    # record is rejected instead of loaded.
    function BARTData{T, B}(
            ::Val{:restore}, y::Vector{T}, bins::Matrix{B},
            cutpoints::Vector{Vector{T}}, lower_endpoint::Vector{Vector{Int}},
            transform::ResponseTransform{T}, names::Vector{String}, source::Symbol,
            cutpoints_sha256::String, features_sha256::String,
            map::PredictorMap
        ) where {T <: AbstractFloat, B <: Unsigned}
        size(bins, 1) == length(y) && size(bins, 2) == length(cutpoints) ==
            length(lower_endpoint) == length(names) == length(map.column_names) ||
            throw(ArgumentError("stored training data have inconsistent sizes"))
        names == map.column_names || throw(
            ArgumentError(
                "stored feature names differ from the stored preprocessing map"
            )
        )
        bytes2hex(sha256(_cutpoints_canonical_string(cutpoints))) == cutpoints_sha256 ||
            throw(ArgumentError("stored cutpoints do not match their recorded digest"))
        _features_sha256(map) == features_sha256 || throw(
            ArgumentError(
                "stored preprocessing map does not match its recorded feature digest"
            )
        )
        return new{T, B}(
            y, bins, cutpoints, lower_endpoint, transform, names, source,
            cutpoints_sha256, features_sha256, map
        )
    end
end

_features_sha256(map::PredictorMap) = bytes2hex(
    sha256(
        _is_plain(map) ?
            _features_canonical_string(map.column_names) : _preprocessing_canonical_string(map)
    )
)

# A table is encoded by a map fitted on it. Anything else gets a clear message
# instead of a `MethodError` (a vector of vectors, a scalar response).
function BARTData(X, y; kwargs...)
    if !(X isa AbstractMatrix) && Tables.istable(X) && y isa AbstractVector
        haskey(kwargs, :preprocessing) && throw(
            ArgumentError(
                "preprocessing cannot be passed with a table, whose map is fitted from its " *
                    "columns"
            )
        )
        map = PredictorMap(
            X; (
                key => kwargs[key] for key in keys(kwargs)
                    if key in _PREPROCESSING_KEYWORDS
            )...
        )
        return BARTData(
            encode_predictors(map, X), y; preprocessing = map,
            (
                key => kwargs[key] for key in keys(kwargs)
                    if !(key in _PREPROCESSING_KEYWORDS)
            )...
        )
    end
    throw(
        ArgumentError(
            "X must be an AbstractMatrix (rows are observations) and y an AbstractVector, got " *
                "$(typeof(X)) and $(typeof(y))"
        )
    )
end

function Base.show(io::IO, data::BARTData{T, B}) where {T, B}
    n, p = size(data.bins)
    print(
        io, "BARTData{", T, ", ", B, "}(", n, " observations, ", p, " predictors, ",
        sum(length, data.cutpoints; init = 0), " cutpoints)"
    )
    return nothing
end

"""
    bin_predictors(data::BARTData, X) -> Matrix

Bin the rows of a new predictor matrix `X` on the frozen cutpoint grids of
`data`. The result has the element type of `data.bins`, and entry `[i, j]` is
the number of cutpoints of column `j` strictly below `X[i, j]`, so
`X[i, j] <= data.cutpoints[j][k]` holds exactly when the entry is `< k`.

New observations never change the grids. A value equal to a cutpoint, below
the smallest training value or above the largest is binned by the same rule;
nothing is clamped. `X` is validated like training predictors and converted
to the float type of `data` before it is compared with the cutpoints.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> data = BARTData(reshape([0.0, 1.0, 2.0, 3.0], 4, 1), [1.0, 2.0, 4.0, 5.0]);

julia> data.cutpoints[1]
3-element Vector{Float64}:
 0.5
 1.5
 2.5

julia> bin_predictors(data, reshape([-10.0, 0.5, 0.6, 99.0], 4, 1))
4×1 Matrix{UInt8}:
 0x00
 0x00
 0x01
 0x03
```
"""
function bin_predictors(data::BARTData, X)
    # One method for every `X`, so that a non-matrix gets a clear message and
    # no second method can be ambiguous with this one.
    X isa AbstractMatrix || throw(
        ArgumentError(
            "X must be an AbstractMatrix (rows are observations), got $(typeof(X))"
        )
    )
    return _bin_new_predictors(data, X)
end

function _bin_new_predictors(data::BARTData{T, B}, X::AbstractMatrix) where {T, B}
    p = length(data.cutpoints)
    size(X, 2) == p || throw(
        ArgumentError(
            "X must have the $p columns of the training data, got size $(size(X))"
        )
    )
    return _bin_matrix(B, _materialize_matrix(T, "X", X), data.cutpoints)
end
