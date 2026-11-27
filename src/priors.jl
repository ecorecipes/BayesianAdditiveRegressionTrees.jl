# Prior calibration for the Gaussian model: the leaf scale, the scale `lambda`
# of the noise-variance prior, the consistency check deferred from M0 and the
# constructor of a fully realized `GaussianModelConfig`.
#
# Written from lab/reviews/bart-review/AGENTS.md, section "Model,
# transformation and prior calibration". All quantities are on the
# transformed response scale unless a name says otherwise.

"""
    leaf_scale(k, ntrees) -> Float64

Return the prior standard deviation of one leaf value on the transformed
response scale, `τ = 0.5 / (k * sqrt(ntrees))`. Each leaf has the prior
`μ ~ N(0, τ²)`, so at a fixed point the sum of `ntrees` leaves has prior
standard deviation `0.5 / k`: with `k = 2`, about 95% of the prior mass of the
mean function lies inside the transformed training range `[-0.5, 0.5]`.

The value is a standard deviation, not a variance; the leaf variance is
`leaf_scale(k, ntrees)^2 = 0.25 / (k^2 * ntrees)`. `k` must be positive and
`ntrees` an integer of at least 1.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> leaf_scale(2.0, 100)
0.025

julia> leaf_scale(2.0, 0)
ERROR: ArgumentError: ntrees must be an integer >= 1, got 0
[...]
```
"""
function leaf_scale(k, ntrees)
    k_checked = _check_positive("k", k)
    ntrees_checked = _check_integer("ntrees", ntrees; min = 1)
    tau = 0.5 / (k_checked * sqrt(ntrees_checked))
    # Same guard as `GaussianModelConfig`: an underflowing scale is a
    # degenerate prior, not the model that was asked for.
    (isfinite(tau) && tau * tau > 0) || throw(ArgumentError(
        "k and ntrees must give a positive finite leaf variance 0.25 / (k^2 * ntrees), " *
        "got k = $(repr(k)), ntrees = $(repr(ntrees))"))
    return tau
end

# ─── Chi-squared distribution ───────────────────────────────────────────────
# A chi-squared variable with `nu` degrees of freedom is Gamma(shape = nu/2,
# scale = 2), so its distribution function is the regularized lower incomplete
# gamma function P(nu/2, x/2). SpecialFunctions.jl supplies P (`gamma_inc`)
# and its inverse (`gamma_inc_inv`) as separate routines, which is what makes
# the check in `_chisq_quantile` meaningful.

# (lower, upper) tail probabilities of a chi-squared variable at `x`.
_chisq_tails(nu::Float64, x::Float64) = gamma_inc(nu / 2, x / 2)

# The `p`-quantile, with `upper = 1 - p` passed separately so that neither
# tail loses precision. AGENTS.md asks for the direction of the quantile to be
# validated by an independent distribution-function check: the forward
# function must return the probabilities the inverse was asked for.
function _chisq_quantile(nu::Float64, p::Float64, upper::Float64)
    x = 2 * gamma_inc_inv(nu / 2, p, upper)
    (isfinite(x) && x > 0) || return x  # the caller reports the inputs
    lower_back, upper_back = _chisq_tails(nu, x)
    # Measured error of the inverse is below 1e-14 relative to the smaller
    # tail (test/test_priors.jl); 1e-9 separates rounding from a wrong tail,
    # which would be off by |p - upper|, or from a failed iteration.
    tolerance = 1e-9 * min(p, upper)
    (abs(lower_back - p) <= tolerance || abs(upper_back - upper) <= tolerance) || error(
        "chi-squared quantile failed its distribution-function check: nu = $nu, " *
        "p = $p, quantile = $x, P(X <= quantile) = $lower_back")
    return x
end

"""
    calibrate_lambda(sigest_transformed, nu, calibration_q) -> Float64

Return the scale `λ` of the noise-variance prior
`v ~ InverseGamma(ν/2, νλ/2)` (density proportional to
`v^(-ν/2 - 1) * exp(-νλ / (2v))`) for which the prior probability that the
noise standard deviation `sqrt(v)` is below `sigest_transformed` equals
`calibration_q`:

```math
\\lambda = \\frac{\\mathrm{sigest}^2}{\\nu}\\, F^{-1}_{\\chi^2_\\nu}(1 - q).
```

The quantile is taken at `1 - q`, not at `q`: under the prior `νλ / v` is
chi-squared with `ν` degrees of freedom, and a small `v` is a large `νλ / v`.
`sigest_transformed` is on the transformed response scale; divide an estimate
in original units by the response scale first
([`sigma_to_transformed`](@ref)). All three arguments must be positive and
`calibration_q` strictly inside `(0, 1)`. Hyperparameters for which the
quantile underflows to zero raise an `ArgumentError`.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> lambda = calibrate_lambda(0.25, 3.0, 0.9);

julia> round(lambda; sigdigits = 6)
0.0121745

julia> calibrate_lambda(0.25, 3.0, 1.0)
ERROR: ArgumentError: calibration_q must satisfy 0 < calibration_q < 1, got 1.0
[...]
```
"""
function calibrate_lambda(sigest_transformed, nu, calibration_q)
    sigest = _check_positive("sigest_transformed", sigest_transformed)
    nu_checked = _check_positive("nu", nu)
    q = _check_open_unit("calibration_q", calibration_q)
    quantile = _chisq_quantile(nu_checked, 1 - q, q)
    lambda = sigest * sigest * quantile / nu_checked
    (isfinite(lambda) && lambda > 0) || throw(ArgumentError(
        "sigest_transformed, nu and calibration_q must give a positive finite lambda, got " *
        "lambda = $lambda from sigest_transformed = $(repr(sigest_transformed)), " *
        "nu = $(repr(nu)), calibration_q = $(repr(calibration_q))"))
    return lambda
end

"""
    check_calibration(config::GaussianModelConfig; rtol = 1e-10) -> GaussianModelConfig

Verify that `config.lambda` is the value [`calibrate_lambda`](@ref) gives for
`config.sigest_transformed`, `config.nu` and `config.calibration_q`, to
relative tolerance `rtol`, and return `config`. An inconsistent configuration
raises an `ArgumentError` that states the stored and the expected value.

[`GaussianModelConfig`](@ref) stores `lambda` as supplied, so a configuration
built by hand can describe a noise prior that its own calibration inputs do
not produce. A configuration built by [`gaussian_model_config`](@ref) always
passes.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> config = GaussianModelConfig(; response_offset = 0.0, response_scale = 1.0,
           sigest_transformed = 0.25, lambda = calibrate_lambda(0.25, 3.0, 0.9),
           cutpoints_sha256 = "0"^64, features_sha256 = "f"^64);

julia> check_calibration(config) === config
true

julia> inconsistent = GaussianModelConfig(; response_offset = 0.0, response_scale = 1.0,
           sigest_transformed = 0.25, lambda = 0.5,
           cutpoints_sha256 = "0"^64, features_sha256 = "f"^64);

julia> check_calibration(inconsistent)
ERROR: ArgumentError: lambda = 0.5 is not consistent with sigest_transformed = 0.25, nu = 3.0, calibration_q = 0.9, which give lambda = 0.012174466128232983 (rtol = 1.0e-10)
[...]
```
"""
function check_calibration(config::GaussianModelConfig; rtol = 1e-10)
    rtol_checked = _check_nonnegative("rtol", rtol)
    expected = calibrate_lambda(config.sigest_transformed, config.nu, config.calibration_q)
    abs(config.lambda - expected) <= rtol_checked * max(abs(config.lambda), abs(expected)) ||
        throw(ArgumentError(
            "lambda = $(config.lambda) is not consistent with sigest_transformed = " *
            "$(config.sigest_transformed), nu = $(config.nu), calibration_q = " *
            "$(config.calibration_q), which give lambda = $expected (rtol = $rtol_checked)"))
    return config
end

# Keywords of `GaussianModelConfig` that `gaussian_model_config` realizes
# itself; a caller who passes one is asking for an inconsistent record.
const _REALIZED_CONFIG_KEYWORDS = (:response_offset, :response_scale, :response_transform,
    :lambda, :cutpoints, :cutpoints_sha256, :features_sha256)

"""
    gaussian_model_config(data::BARTData; sigest = nothing, sigest_transformed = nothing,
                          ntrees = 200, k = 2.0, nu = 3.0, calibration_q = 0.9,
                          kwargs...) -> GaussianModelConfig

Build the fully realized [`GaussianModelConfig`](@ref) of a model on `data`:
the response transform and the cutpoint and feature digests are taken from
`data`, and `lambda` is computed by [`calibrate_lambda`](@ref), so the result
passes [`check_calibration`](@ref).

The noise scale used for calibration must be supplied, as exactly one of
`sigest` (in the original units of the response; it is divided by the
response scale) or `sigest_transformed`. No estimate is derived from the
data. Further keywords (`alpha`, `beta`, `min_leaf_n`, `max_depth`,
`model_id`) are passed to `GaussianModelConfig`.

When `data` carries a caller-supplied response transform, the default `k`
would silently assume a response range of one unit, so `k` must then be
passed explicitly.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> data = BARTData(reshape([0.0, 1.0, 2.0, 3.0], 4, 1), [1.0, 2.0, 4.0, 5.0]);

julia> config = gaussian_model_config(data; sigest = 1.0);

julia> config.response_offset, config.response_scale, config.sigest_transformed
(3.0, 4.0, 0.25)

julia> config.lambda == calibrate_lambda(0.25, 3.0, 0.9)
true

julia> config.cutpoints_sha256 == data.cutpoints_sha256
true
```
"""
function gaussian_model_config(data::BARTData;
    sigest = nothing, sigest_transformed = nothing,
    ntrees = 200, k = nothing, nu = 3.0, calibration_q = 0.9, kwargs...)
    for key in keys(kwargs)
        key in _REALIZED_CONFIG_KEYWORDS && throw(ArgumentError(
            "$key is realized from the data and the calibration and cannot be passed to " *
            "gaussian_model_config, got $key = $(repr(kwargs[key]))"))
    end
    transform = data.transform
    scale = Float64(transform.scale)
    sigest_star = if sigest === nothing && sigest_transformed === nothing
        throw(ArgumentError(
            "a positive noise scale must be supplied as sigest (original units) or " *
            "sigest_transformed, got neither"))
    elseif sigest !== nothing && sigest_transformed !== nothing
        throw(ArgumentError(
            "supply exactly one of sigest and sigest_transformed, got sigest = " *
            "$(repr(sigest)) and sigest_transformed = $(repr(sigest_transformed))"))
    elseif sigest !== nothing
        # AGENTS.md: a supplied `sigest` in original units is divided by s_y.
        _check_positive("sigest", sigest) / scale
    else
        _check_positive("sigest_transformed", sigest_transformed)
    end
    (isfinite(sigest_star) && sigest_star > 0) || throw(ArgumentError(
        "sigest divided by the response scale $scale must be positive and finite, got " *
        "$sigest_star from sigest = $(repr(sigest))"))
    k_checked = if k === nothing
        # AGENTS.md: an explicit affine transform is allowed only with
        # explicitly corresponding priors.
        transform.kind === :supplied_affine && throw(ArgumentError(
            "k must be passed explicitly when the response transform is supplied by the " *
            "caller, because the default assumes a transformed response range of one unit; " *
            "got k = nothing with $(transform)"))
        2.0
    else
        k
    end
    # Validates `k` and `ntrees` together before anything else is built.
    leaf_scale(k_checked, ntrees)
    lambda = calibrate_lambda(sigest_star, nu, calibration_q)
    return GaussianModelConfig(;
        response_offset = Float64(transform.offset),
        response_scale = scale,
        response_transform = transform.kind,
        sigest_transformed = sigest_star,
        lambda = lambda,
        cutpoints = data.cutpoint_source,
        cutpoints_sha256 = data.cutpoints_sha256,
        features_sha256 = data.features_sha256,
        ntrees = ntrees, k = k_checked, nu = nu, calibration_q = calibration_q,
        kwargs...)
end
