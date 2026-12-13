# Hot-deck imputation of missing predictor values (milestone M8).
#
# Written from design note specs/bart-r-hotdeck-and-weights, part 1 (R BART
# 2.9.10's imputation in `gbart`; approved). Each missing entry is filled
# independently of the response and of the other columns: entries are
# visited in row order and, within a row, by column; for entry (i, j) a donor
# row is drawn uniformly from all rows, again until the donor's current value
# in column j is present, and the entry takes that value (a donor filled
# earlier carries its imputed value). The r-th missing entry of a column is
# therefore uniform over the n_obs + r - 1 values then present: each imputed
# value has the empirical distribution of the column's observed values, and
# within a column the imputed values follow a Polya urn. A row missing two
# columns gets them from separately chosen donors. The imputation is single:
# the completed matrix is fixed for the chain.
#
# Where the package departs from R BART on purpose: a column whose values are
# all missing has no donor, and R's search then does not terminate
# (specification, "Edge cases"); the package raises an error.

"""
    hotdeck_impute(X; seed = nothing, rng = nothing) -> (; X, imputed)
    hotdeck_impute(Xtrain, Xtest; seed = nothing, rng = nothing) -> (; X, Xtest, imputed, imputed_test)

Fill the missing entries (`missing` or `NaN`) of the predictor matrix `X` by
the column-wise hot deck of R BART's `gbart` and return the completed
`Float64` matrix and a `BitMatrix` marking the entries that were filled.

Entries are filled in row order and, within a row, by column. For entry
`(i, j)` a donor row is drawn uniformly from all rows until one with a value
present in column `j` is found (an entry filled earlier counts as present),
and its value is copied. Each imputed value thus has the empirical
distribution of the observed values of its column; within a column the
imputed values are exchangeable and positively dependent (a Pólya urn);
columns are imputed independently; the response is not used. This is single
imputation: fit the completed matrix, or impute again per chain (with
different seeds) for a form of multiple imputation.

With a test matrix: if `Xtest` equals `Xtrain` entry by entry, with missing
entries in the same places, it is replaced by the completed training matrix;
otherwise its missing entries are filled by the same rule with donors drawn
from the test rows only. A column with no value present has no donor and is
an error.

The donor draws are random: pass `seed` (an integer) or `rng`; with
neither, the default generator is used.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = [1.0 10.0; missing 20.0; 3.0 missing; 4.0 40.0];

julia> result = hotdeck_impute(X; seed = 1);

julia> result.imputed
4×2 BitMatrix:
 0  0
 1  0
 0  1
 0  0

julia> result.X[2, 1] in (1.0, 3.0, 4.0), result.X[3, 2] in (10.0, 20.0, 40.0)
(true, true)
```
"""
function hotdeck_impute(X::AbstractMatrix; seed = nothing, rng = nothing)
    stream = _hotdeck_stream(seed, rng)
    values, missing_mask = _hotdeck_matrix("X", X)
    _hotdeck!(stream, values, missing_mask, "X")
    return (X = values, imputed = missing_mask)
end

function hotdeck_impute(
        Xtrain::AbstractMatrix, Xtest::AbstractMatrix; seed = nothing,
        rng = nothing
    )
    stream = _hotdeck_stream(seed, rng)
    train, train_mask = _hotdeck_matrix("Xtrain", Xtrain)
    test, test_mask = _hotdeck_matrix("Xtest", Xtest)
    size(test, 2) == size(train, 2) || throw(
        ArgumentError(
            "Xtest must have the $(size(train, 2)) columns of Xtrain, got $(size(test, 2))"
        )
    )
    same = size(test) == size(train) && test_mask == train_mask &&
        all(test[i] == train[i] for i in eachindex(test) if !test_mask[i])
    _hotdeck!(stream, train, train_mask, "Xtrain")
    if same
        test = copy(train)
    else
        _hotdeck!(stream, test, test_mask, "Xtest")
    end
    return (X = train, Xtest = test, imputed = train_mask, imputed_test = test_mask)
end

function _hotdeck_stream(seed, rng)
    seed === nothing && rng === nothing && return default_rng()
    rng === nothing && return Xoshiro(_check_seed("seed", seed))
    seed === nothing || throw(
        ArgumentError(
            "supply at most one of seed and rng, got seed = $(repr(seed)) and an rng"
        )
    )
    rng isa AbstractRNG || throw(
        ArgumentError(
            "rng must be an AbstractRNG, got $(repr(rng)) of type $(typeof(rng))"
        )
    )
    return rng
end

_is_absent(x) = x === missing || (x isa AbstractFloat && isnan(x))

function _hotdeck_matrix(name, X::AbstractMatrix)
    n, p = size(X)
    values = Matrix{Float64}(undef, n, p)
    mask = falses(n, p)
    for j in 1:p, i in 1:n
        x = X[i, j]
        if _is_absent(x)
            mask[i, j] = true
            values[i, j] = NaN
        else
            (x isa Real && isfinite(x)) || throw(
                ArgumentError(
                    "$name must hold finite real numbers, missing or NaN, got $(repr(x)) at ($i, $j)"
                )
            )
            values[i, j] = Float64(x)
        end
    end
    return values, mask
end

function _hotdeck!(rng::AbstractRNG, values::Matrix{Float64}, mask::BitMatrix, name)
    n, p = size(values)
    for j in 1:p
        any(view(mask, :, j)) && all(view(mask, :, j)) && throw(
            ArgumentError(
                "column $j of $name has no value present, so it has no donor for the hot deck"
            )
        )
    end
    present = .!mask
    for i in 1:n, j in 1:p
        mask[i, j] || continue
        while true
            h = rand(rng, 1:n)
            if present[h, j]
                values[i, j] = values[h, j]
                present[i, j] = true
                break
            end
        end
    end
    return values
end

# ─── The hot deck inside `bart` (backlog gap 6) ─────────────────────────────
#
# Written from design note specs/bart-r-hotdeck-and-weights-addendum-1
# (approved 2026-12-01 after its review), which places R BART's imputation
# in the order of a `gbart` fit: the cutpoint grid of each column from its
# observed values; the default noise scale from the rows with every
# predictor observed (R's least squares drops the incomplete rows); then the
# hot deck, training rows first and test rows after, once per chain from the
# chain's own stream; then the sampler, which never revisits the imputed
# entries. Where the package departs from R BART on purpose is listed on
# design note parity/bart-r-hotdeck-in-fit.

const _MISSING_VALUE_OPTIONS = (:error, :hotdeck)

function _check_missing_values_option(option)
    option in _MISSING_VALUE_OPTIONS || throw(
        ArgumentError(
            "missing_values must be one of $(_list_options(_MISSING_VALUE_OPTIONS)) for a " *
                "matrix, got $(repr(option))"
        )
    )
    return option === :hotdeck
end

# The predictors with their missing entries marked, the probes likewise, and
# the cutpoint grids built from each column's observed values by the rule
# `cutpoints`, in the float type of the fit.
function _hotdeck_prepare(X, probes, float_type, cutpoints)
    X isa AbstractMatrix || throw(
        ArgumentError(
            "X must be an AbstractMatrix (rows are observations), got $(typeof(X))"
        )
    )
    T = _check_float_type(float_type)
    values, mask = _hotdeck_matrix("X", X)
    n, p = size(values)
    n >= 1 || throw(ArgumentError("X must have at least one row, got size $(size(values))"))
    probe_values, probe_mask = if probes === nothing
        (nothing, nothing)
    else
        probes isa AbstractMatrix || throw(
            ArgumentError(
                "probes must be an AbstractMatrix with the columns of X, got $(typeof(probes))"
            )
        )
        size(probes, 2) == p || throw(
            ArgumentError(
                "probes must have the $p columns of X, got size $(size(probes))"
            )
        )
        _hotdeck_matrix("probes", probes)
    end
    any_missing = any(mask) || (probe_mask !== nothing && any(probe_mask))
    any_missing || return (; values, probe_values, any_missing)
    for j in 1:p
        all(view(mask, :, j)) && throw(
            ArgumentError(
                "column $j of X has no observed value, so the hot deck has no donor for it " *
                    "(R BART drops such a column; remove it)"
            )
        )
    end
    # A probe matrix equal to X, missing entries included, shares the
    # training imputation; the comparison is of the values as given.
    probes_same = probe_values !== nothing && size(probe_values) == size(values) &&
        probe_mask == mask &&
        all(probe_values[i] == values[i] for i in eachindex(values) if !mask[i])
    if probe_values !== nothing && !probes_same
        for j in 1:p
            column = view(probe_mask, :, j)
            any(column) && all(column) && throw(
                ArgumentError(
                    "column $j of probes has no observed value, so the hot deck has no donor " *
                        "for it among the probe rows"
                )
            )
        end
    end
    grids, lower, source = _observed_cutpoints(T, values, mask, cutpoints)
    return (;
        values, mask, probe_values, probe_mask, probes_same, grids, lower, source,
        any_missing, T,
    )
end

function _observed_cutpoints(
        ::Type{T}, values::Matrix{Float64}, mask::BitMatrix,
        cutpoints
    ) where {T}
    p = size(values, 2)
    if !(cutpoints === nothing || cutpoints isa Union{MidpointGrid, QuantileGrid, UniformGrid})
        return _supplied_cutpoints(T, cutpoints, p), [Int[] for _ in 1:p], :supplied_grid
    end
    grids = Vector{Vector{T}}(undef, p)
    lower = Vector{Vector{Int}}(undef, p)
    for j in 1:p
        observed = T[
            _to_finite(T, "X", values[i, j], (i, j))
                for i in axes(values, 1) if !mask[i, j]
        ]
        grids[j], lower[j] = cutpoints isa QuantileGrid ?
            _quantile_cutpoints(observed, cutpoints.max_cutpoints) :
            cutpoints isa UniformGrid ?
            _uniform_cutpoints(observed, cutpoints.max_cutpoints) :
            _midpoint_cutpoints(observed)
    end
    source = cutpoints isa QuantileGrid ? :training_quantiles :
        cutpoints isa UniformGrid ? :training_uniform : :training_midpoints
    return grids, lower, source
end

# The default noise scale on the complete rows, or the one supplied.
function _hotdeck_sigest(prepared, working, sigest)
    sigest === nothing || return (_check_positive("sigest", sigest), :supplied)
    complete = [i for i in axes(prepared.mask, 1) if !any(view(prepared.mask, i, :))]
    isempty(complete) && throw(
        ArgumentError(
            "no row of X has every predictor observed, so the default sigest (a least-squares " *
                "fit on the complete rows) cannot be computed; supply sigest"
        )
    )
    return _resolve_sigest(prepared.values[complete, :], collect(working)[complete], nothing)
end

# The random stream of chain `chain`'s hot deck: a stream of its own, so that
# the sampler's stream is the one a complete-data fit would use.
_hotdeck_rng(seed::UInt64, chain::Int) = _chain_rng(_splitmix64(seed ⊻ 0x686f746465636b31), chain)

# Chain `chain`'s completed predictors and probes.
function _hotdeck_complete(prepared, seed::UInt64, chain::Int)
    rng = _hotdeck_rng(seed, chain)
    X = copy(prepared.values)
    _hotdeck!(rng, X, prepared.mask, "X")
    probes = prepared.probe_values === nothing ? nothing : begin
            if prepared.probes_same
                copy(X)
        else
                P = copy(prepared.probe_values)
                any(prepared.probe_mask) && _hotdeck!(rng, P, prepared.probe_mask, "probes")
                P
        end
        end
    return (; X, probes)
end

# The data of one chain: its completed predictors on the grids built from
# the observed values.
function _hotdeck_data(
        prepared, X::Matrix{Float64}, working; float_type, cutpoints,
        response_transform, feature_names, preprocessing
    )
    data = BARTData(
        X, working; float_type = float_type, cutpoints = prepared.grids,
        response_transform = response_transform, feature_names = feature_names,
        preprocessing = preprocessing
    )
    T, B = typeof(data.transform.offset), eltype(data.bins)
    return BARTData{T, B}(
        Val(:restore), data.y, data.bins, data.cutpoints, prepared.lower,
        data.transform, data.feature_names, prepared.source, data.cutpoints_sha256,
        data.features_sha256, data.preprocessing
    )
end

function _hotdeck_record(prepared, chain_data, completed, ::Type{T}) where {T}
    entries(mask) = [(i, j) for i in axes(mask, 1) for j in axes(mask, 2) if mask[i, j]]
    train = entries(prepared.mask)
    values = T[c.X[i, j] for (i, j) in train, c in completed]
    probe_entries = prepared.probe_mask === nothing ? Tuple{Int, Int}[] :
        entries(prepared.probe_mask)
    probe_values = T[c.probes[i, j] for (i, j) in probe_entries, c in completed]
    return _HotDeckRecord{T}(
        first.(train), last.(train), values, first.(probe_entries),
        last.(probe_entries), probe_values, prepared.probes_same
    )
end

# The training data of chain `chain` of a fit: `fit.data` (the first chain's)
# with the imputed entries of that chain.
function _chain_data(fit::BARTFit{T, B}, chain::Int) where {T, B}
    record = fit.imputation
    (record === nothing || chain == 1) && return fit.data
    data = fit.data
    bins = copy(data.bins)
    for e in eachindex(record.rows)
        i, j = record.rows[e], record.columns[e]
        bins[i, j] = _bin_index(data.cutpoints[j], record.values[e, chain]) % B
    end
    return BARTData{T, B}(
        Val(:restore), data.y, bins, data.cutpoints,
        data.lower_endpoint_cutpoints, data.transform, data.feature_names,
        data.cutpoint_source, data.cutpoints_sha256, data.features_sha256,
        data.preprocessing
    )
end

# The completed probes of each chain of a fit with the hot deck.
function _chain_probes(fit::BARTFit{T}) where {T}
    record = fit.imputation
    (record === nothing || fit.probes === nothing) && return nothing
    return map(1:fit.transition.nchains) do chain
        P = copy(fit.probes)
        for e in eachindex(record.probe_rows)
            P[record.probe_rows[e], record.probe_columns[e]] = record.probe_values[e, chain]
        end
        P
    end
end

# The training bins of every chain, for the functions that route the
# training rows through a chain's trees.
_training_bins(fit::BARTFit) = fit.imputation === nothing ? fit.data.bins :
    [_chain_data(fit, c).bins for c in 1:fit.transition.nchains]
