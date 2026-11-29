# Hot-deck imputation of missing predictor values (milestone M8).
#
# Written from lab/wiki/specs/bart-r-hotdeck-and-weights.md, part 1 (R BART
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

function hotdeck_impute(Xtrain::AbstractMatrix, Xtest::AbstractMatrix; seed = nothing,
    rng = nothing)
    stream = _hotdeck_stream(seed, rng)
    train, train_mask = _hotdeck_matrix("Xtrain", Xtrain)
    test, test_mask = _hotdeck_matrix("Xtest", Xtest)
    size(test, 2) == size(train, 2) || throw(ArgumentError(
        "Xtest must have the $(size(train, 2)) columns of Xtrain, got $(size(test, 2))"))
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
    seed === nothing || throw(ArgumentError(
        "supply at most one of seed and rng, got seed = $(repr(seed)) and an rng"))
    rng isa AbstractRNG || throw(ArgumentError(
        "rng must be an AbstractRNG, got $(repr(rng)) of type $(typeof(rng))"))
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
            (x isa Real && isfinite(x)) || throw(ArgumentError(
                "$name must hold finite real numbers, missing or NaN, got $(repr(x)) at ($i, $j)"))
            values[i, j] = Float64(x)
        end
    end
    return values, mask
end

function _hotdeck!(rng::AbstractRNG, values::Matrix{Float64}, mask::BitMatrix, name)
    n, p = size(values)
    for j in 1:p
        any(view(mask, :, j)) && all(view(mask, :, j)) && throw(ArgumentError(
            "column $j of $name has no value present, so it has no donor for the hot deck"))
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
