# The default noise-scale estimate used to calibrate the noise prior when the
# caller supplies none.
#
# the review's AGENTS.md, "Model, transformation and prior
# calibration": "An optional OLS-derived estimate needs a written
# rank-deficiency/high-dimensional/zero-residual fallback". This file is that
# written rule. The estimate is an empirical prior convention; the value it
# produces is recorded in the `GaussianModelConfig` of the model
# (`sigest_transformed`, `lambda`), so the realized target is explicit
# whichever route produced the number.

"""
    noise_scale_estimate(X, y) -> (; sigest, method, rank, residual_df)

Estimate the residual standard deviation of `y`, in the original units of the
response, for the calibration of the noise prior. [`bart`](@ref) and
[`BARTSampler`](@ref) call it when no `sigest` is supplied. The rule is:

1. A constant `y` has no estimate: an `ArgumentError` asks for a supplied
   `sigest`.
2. Otherwise fit ordinary least squares of `y` on an intercept and the columns
   of `X`. Each column is centred and scaled to unit length (a constant column
   becomes zero), and the rank `r` of the centred design is the number of
   diagonal entries of the triangular factor of a column-pivoted QR
   factorization that exceed `max(n, p) * eps() * |R[1, 1]|`. The residual
   degrees of freedom are `n - 1 - r`, and the estimate is
   `sqrt(RSS / (n - 1 - r))` with `RSS` the residual sum of squares of the
   projection on the rank-`r` column space. A rank-deficient design (constant,
   duplicated or collinear columns) is therefore handled by its rank, not by
   its number of columns. `method` is `:ols`.
3. If no residual degree of freedom is left (`n - 1 - r <= 0`, which includes
   every design with `p >= n - 1` of full row rank), the estimate is the
   sample standard deviation of `y` (denominator `n - 1`) and `method` is
   `:sample_sd_no_residual_df`.
4. If the least-squares estimate is not above `sqrt(eps())` times the sample
   standard deviation of `y` (the response is a linear function of the
   predictors up to rounding), the estimate is again the sample standard
   deviation and `method` is `:sample_sd_zero_residual`.

`rank` is `r + 1`, counting the intercept, and `residual_df` is `n - 1 - r`.
The computation is done in `Float64` whatever the float type of the model.
This is the package's own convention; it is not claimed to reproduce the
default of any other BART implementation.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape([0.0, 1.0, 2.0, 3.0, 4.0], 5, 1);

julia> estimate = noise_scale_estimate(X, [0.1, 0.9, 2.2, 2.9, 4.1]);

julia> estimate.method, estimate.rank, estimate.residual_df
(:ols, 2, 3)

julia> round(estimate.sigest; digits = 4)
0.1549

julia> noise_scale_estimate(X, [1.0, 3.0, 5.0, 7.0, 9.0]).method
:sample_sd_zero_residual

julia> noise_scale_estimate(X[1:2, :], [1.0, 4.0]).method
:sample_sd_no_residual_df

julia> noise_scale_estimate(X, fill(2.0, 5))
ERROR: ArgumentError: the noise scale cannot be estimated from a constant response (every y equals 2.0); supply a positive sigest
[...]
```
"""
function noise_scale_estimate(X, y)
    (X isa AbstractMatrix && y isa AbstractVector) || throw(
        ArgumentError(
            "X must be an AbstractMatrix (rows are observations) and y an AbstractVector, got " *
                "$(typeof(X)) and $(typeof(y))"
        )
    )
    n, p = size(X)
    n >= 1 || throw(ArgumentError("X must have at least one row, got size $(size(X))"))
    length(y) == n || throw(
        ArgumentError(
            "y must have one element per row of X ($n), got length $(length(y))"
        )
    )
    A = _materialize_matrix(Float64, "X", X)
    yf = _materialize_vector(Float64, "y", y)
    lo, hi = extrema(yf)
    lo == hi && throw(
        ArgumentError(
            "the noise scale cannot be estimated from a constant response (every y equals " *
                "$lo); supply a positive sigest"
        )
    )
    range = hi - lo
    isfinite(range) || throw(
        ArgumentError(
            "the range of y overflows Float64 for min(y) = $lo, max(y) = $hi; supply a " *
                "positive sigest"
        )
    )
    # Work on (y - lo) / range, which lies in [0, 1], so that no sum of
    # squares can overflow; the estimate is scaled back at the end.
    ys = Vector{Float64}(undef, n)
    for i in 1:n
        ys[i] = (yf[i] - lo) / range
    end
    ybar = sum(ys) / n
    ys .-= ybar
    tss = sum(abs2, ys)
    sample_sd = sqrt(tss / (n - 1))

    r = 0
    rss = tss
    if p > 0
        for j in 1:p
            column = view(A, :, j)
            cmin, cmax = extrema(column)
            if cmin == cmax
                # Exactly constant: centring by a rounded mean would leave
                # noise that normalization turns into a spurious direction.
                fill!(column, 0.0)
                continue
            end
            big = max(abs(cmin), abs(cmax))
            column ./= big
            column .-= sum(column) / n
            length_j = sqrt(sum(abs2, column))
            if length_j > 0
                column ./= length_j
            else
                fill!(column, 0.0)
            end
        end
        factorization = qr!(A, ColumnNorm())
        R = factorization.R
        ndiag = min(n, p)
        top = abs(R[1, 1])
        tolerance = max(n, p) * eps(Float64) * top
        for d in 1:ndiag
            abs(R[d, d]) > tolerance && top > 0 || break
            r += 1
        end
        if r > 0
            rotated = factorization.Q' * ys
            rss = 0.0
            for i in (r + 1):n
                rss += rotated[i]^2
            end
        end
    end
    df = n - 1 - r
    if df <= 0
        return (
            sigest = range * sample_sd, method = :sample_sd_no_residual_df,
            rank = r + 1, residual_df = df,
        )
    end
    ols = sqrt(rss / df)
    if !(ols > sqrt(eps(Float64)) * sample_sd)
        return (
            sigest = range * sample_sd, method = :sample_sd_zero_residual,
            rank = r + 1, residual_df = df,
        )
    end
    return (sigest = range * ols, method = :ols, rank = r + 1, residual_df = df)
end
