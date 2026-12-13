# Gaussian constant-leaf model: sufficient statistics, the integrated
# likelihood of one leaf, the conditional of the leaf value and the
# conditional of the noise variance.
#
# Written from the review's AGENTS.md, section "Integrated leaf
# likelihood and conditional draws". `v` is the noise variance and `tau2` the
# leaf prior variance, both on the transformed response scale; both are
# variances, never standard deviations.

"""
    NumericalStateError(message)

Thrown when a computation reaches a state that is numerically invalid for
valid-looking inputs: a centered sum of squares that is substantially
negative, or a variance draw that is not a positive finite number. It is not
exported; refer to it as
`BayesianAdditiveRegressionTrees.NumericalStateError`.

Such a state is reported, never repaired by clamping, because a sampler that
continues from it no longer targets the stated posterior.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> stats = LeafSufficientStats(4, 4.0, 3.0);  # impossible: Q < S^2 / n

julia> leaf_log_marginal(stats, 1.0, 0.25)
ERROR: NumericalStateError: centered sum of squares is substantially negative: m2 = -1.0 with n = 4, sum = 4.0, sum of squares = 3.0
[...]
```
"""
struct NumericalStateError <: Exception
    message::String
end

function Base.showerror(io::IO, err::NumericalStateError)
    print(io, "NumericalStateError: ", err.message)
    return nothing
end

# ─── Sufficient statistics ──────────────────────────────────────────────────

"""
    LeafSufficientStats{T}

Sufficient statistics of the residuals `r` in one leaf, in two equivalent
forms: the count `n`, sum `sum` and sum of squares `sumsq`, and the mean
`mean` with the centered sum of squares `m2 = Σ (r - mean)^2`. The centered
form is what [`leaf_log_marginal`](@ref) uses, because `sumsq - sum^2 / n`
cancels catastrophically for residuals that are nearly constant.

With known precision weights `ω` (observation `i` has noise variance
`v / ω_i`) every sum is weighted: `sum = Σ ω r`, `sumsq = Σ ω r²`,
`mean = sum / wsum` and `m2 = Σ ω (r - mean)²`, with `wsum = Σ ω` and
`logw = Σ log ω`. Without weights `wsum = n` and `logw = 0`, and every
formula reduces to the unweighted one exactly.

Build it with [`leaf_sufficient_stats`](@ref), which accumulates both forms
stably from the residuals. The constructor `LeafSufficientStats(n, sum,
sumsq)` builds it from the sums alone and derives `mean = sum / n` and
`m2 = sumsq - sum^2 / n`, which is exact only up to that cancellation; it is
meant for fixtures and tests. An empty leaf has every field zero.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> stats = LeafSufficientStats(4, 0.0, 2.5);

julia> stats.n, stats.mean, stats.m2, stats.wsum
(4, 0.0, 2.5, 4.0)

julia> LeafSufficientStats(0, 1.0, 1.0)
ERROR: ArgumentError: an empty leaf must have sum = 0 and sum of squares = 0, got 1.0 and 1.0
[...]
```
"""
struct LeafSufficientStats{T <: AbstractFloat}
    n::Int
    sum::T
    sumsq::T
    mean::T
    m2::T
    wsum::T
    logw::T

    # Unchecked: for `leaf_sufficient_stats`, which constructs consistent
    # values.
    global function _leaf_stats_unchecked(
            n::Int, sum::T, sumsq::T, mean::T, m2::T
        ) where {T <: AbstractFloat}
        return new{T}(n, sum, sumsq, mean, m2, T(n), zero(T))
    end
    global function _leaf_stats_unchecked(
            n::Int, sum::T, sumsq::T, mean::T, m2::T,
            wsum::T, logw::T
        ) where {T <: AbstractFloat}
        return new{T}(n, sum, sumsq, mean, m2, wsum, logw)
    end
end

function LeafSufficientStats{T}(n::Integer, sum::Real, sumsq::Real) where {T <: AbstractFloat}
    n >= 0 || throw(ArgumentError("n must be nonnegative, got $(repr(n))"))
    s, q = T(sum), T(sumsq)
    (isfinite(s) && isfinite(q)) || throw(
        ArgumentError(
            "sum and sum of squares must be finite, got $(repr(sum)) and $(repr(sumsq))"
        )
    )
    q >= 0 || throw(ArgumentError("sum of squares must be nonnegative, got $(repr(sumsq))"))
    if n == 0
        (s == 0 && q == 0) || throw(
            ArgumentError(
                "an empty leaf must have sum = 0 and sum of squares = 0, got " *
                    "$(repr(sum)) and $(repr(sumsq))"
            )
        )
        return _leaf_stats_unchecked(0, zero(T), zero(T), zero(T), zero(T))
    end
    mean = s / n
    # Not clamped: a negative value here is either rounding, which
    # `leaf_log_marginal` tolerates, or an invalid state, which it reports.
    return _leaf_stats_unchecked(Int(n), s, q, mean, q - s * mean)
end

LeafSufficientStats(n::Integer, sum::Real, sumsq::Real) =
    LeafSufficientStats{float(promote_type(typeof(sum), typeof(sumsq)))}(n, sum, sumsq)

# One step of Neumaier's compensated summation (Neumaier 1974, an improvement
# of Kahan's algorithm that also handles a term larger than the running sum).
# The running sum is `s`, the accumulated rounding error is `c`, and the
# result is `s + c` at the end.
#
# M6 measured two alternatives that give the same bits and kept neither:
# Knuth's TwoSum for the error term (exact, like the select below, so the
# results agree bit for bit) and `@inbounds` on the loops that call this.
# Both made the compiled statistics kernel slower on Apple M3 (1.96 ns per
# row and pass pair as written, 2.7 with TwoSum, 2.6 with `@inbounds`);
# design note milestones/m6-performance.
@inline function _compensated_add(s::T, c::T, x::T) where {T <: AbstractFloat}
    t = s + x
    c += ifelse(abs(s) >= abs(x), (s - t) + x, (x - t) + s)
    return t, c
end

"""
    leaf_sufficient_stats(r::AbstractVector{T}; weights = nothing) -> LeafSufficientStats{T}
    leaf_sufficient_stats(r::AbstractVector{T}, indices; weights = nothing)
        -> LeafSufficientStats{T}

Accumulate the sufficient statistics of the residuals of one leaf: all of `r`,
or the elements `r[i]` for `i` in `indices` (a vector or range of integer
indices into `r`, such as the observation indices of a tree node). The
residuals are read in place; without weights nothing is copied and nothing
is allocated.

`weights`, when given, are known precision weights, one per element of `r`
and each positive: observation `i` has noise variance `v / weights[i]` (see
[`LeafSufficientStats`](@ref)). Weights of exactly one give the unweighted
statistics bit for bit.

Sums are compensated (Neumaier), so the result does not degrade with the
number of observations. The mean and the centered sum of squares come from a
second pass over deviations from the first-pass mean, which keeps them
accurate when the residuals are large and nearly constant. The loops are
sequential, so the result does not depend on vectorization or on the number
of threads. The residuals are assumed finite.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> r = [1.0, 2.0, -0.5, 10.0];

julia> stats = leaf_sufficient_stats(r, 1:3);

julia> stats.n, stats.sum, stats.sumsq
(3, 2.5, 5.25)

julia> leaf_sufficient_stats(Float64[]).n
0

julia> weighted = leaf_sufficient_stats(r, 1:3; weights = [2.0, 1.0, 1.0, 1.0]);

julia> weighted.wsum, weighted.sum
(4.0, 3.5)

julia> leaf_sufficient_stats(r; weights = ones(4)) === leaf_sufficient_stats(r)
true
```
"""
leaf_sufficient_stats(r::AbstractVector{T}; weights = nothing) where {T <: AbstractFloat} =
    leaf_sufficient_stats(r, eachindex(r); weights = weights)

function leaf_sufficient_stats(
        r::AbstractVector{T}, indices::AbstractVector{<:Integer};
        weights = nothing
    ) where {T <: AbstractFloat}
    weights === nothing && return _leaf_sufficient_stats(r, indices)
    w = _check_precision_weights(T, weights, length(r))
    return _leaf_sufficient_stats(r, w, indices)
end

# Precision weights as a vector of `T`, checked: one per element of `r`,
# each positive and finite.
function _check_precision_weights(::Type{T}, weights, n::Int) where {T}
    weights isa AbstractVector{<:Real} || throw(
        ArgumentError(
            "weights must be a vector of positive numbers, got $(typeof(weights))"
        )
    )
    length(weights) == n || throw(
        ArgumentError(
            "weights must have one element per observation ($n), got length $(length(weights))"
        )
    )
    w = Vector{T}(undef, n)
    for (i, x) in enumerate(weights)
        value = T(x)
        (value > 0 && isfinite(value)) || throw(
            ArgumentError(
                "weights must be positive and finite, got $(repr(x)) at $i"
            )
        )
        w[i] = value
    end
    return w
end

# ─── Two compensated sums at once (milestone M6) ────────────────────────────
# Each pass of the statistics kernels carries two independent compensated
# sums (the sum and the sum of squares; the deviations and their squares).
# For Float64 and Float32 they are carried as the two lanes of one SIMD
# vector, so that each step of Neumaier's algorithm is one vector instruction
# for both sums instead of one scalar instruction for each. The vector code
# is exactly the scalar `_compensated_add` lane by lane: IEEE addition,
# subtraction, absolute value, comparison and select, with no fast-math
# flags and no fused operations, so every lane rounds as the scalar code
# does and the sums are identical bit for bit (checked in
# test/test_leafmodels.jl). Other float types use the scalar code.
const _Pair{T} = NTuple{2, VecElement{T}}

@inline _pair(a::T, b::T) where {T} = (VecElement(a), VecElement(b))

for (T, ty, fabs) in ((Float64, "double", "llvm.fabs.v2f64"), (Float32, "float", "llvm.fabs.v2f32"))
    add_ir = """
    %r = fadd <2 x $ty> %0, %1
    ret <2 x $ty> %r"""
    err_ir = """
    declare <2 x $ty> @$fabs(<2 x $ty>)
    define <2 x $ty> @entry(<2 x $ty> %s, <2 x $ty> %c, <2 x $ty> %x, <2 x $ty> %t) #0 {
      %as = call <2 x $ty> @$fabs(<2 x $ty> %s)
      %ax = call <2 x $ty> @$fabs(<2 x $ty> %x)
      %ge = fcmp oge <2 x $ty> %as, %ax
      %st = fsub <2 x $ty> %s, %t
      %e1 = fadd <2 x $ty> %st, %x
      %xt = fsub <2 x $ty> %x, %t
      %e2 = fadd <2 x $ty> %xt, %s
      %e = select <2 x i1> %ge, <2 x $ty> %e1, <2 x $ty> %e2
      %c2 = fadd <2 x $ty> %c, %e
      ret <2 x $ty> %c2
    }
    attributes #0 = { alwaysinline }
    """
    @eval @inline function _compensated_add2(s::_Pair{$T}, c::_Pair{$T}, x::_Pair{$T})
        t = Base.llvmcall($add_ir, _Pair{$T}, Tuple{_Pair{$T}, _Pair{$T}}, s, x)
        c2 = Base.llvmcall(
            ($err_ir, "entry"), _Pair{$T},
            Tuple{_Pair{$T}, _Pair{$T}, _Pair{$T}, _Pair{$T}}, s, c, x, t
        )
        return t, c2
    end
end

@inline function _compensated_add2(s::_Pair{T}, c::_Pair{T}, x::_Pair{T}) where {T}
    t1, c1 = _compensated_add(s[1].value, c[1].value, x[1].value)
    t2, c2 = _compensated_add(s[2].value, c[2].value, x[2].value)
    return _pair(t1, t2), _pair(c1, c2)
end

# The value `s + c` of a lane, the result of a compensated sum.
@inline _lane_sum(s::_Pair, c::_Pair, k::Int) = s[k].value + c[k].value

# The first pass of the kernels below reads `r[i]`, or, with a `shift`,
# first replaces `r[i]` by `r[i] + shift` and reads the result: the sampler
# adds a tree's leaf value back to the residual of the leaf's rows and takes
# the leaf's statistics in one pass over them instead of two (milestone M6).
# The stored values and the statistics are those of the two separate passes,
# bit for bit.
@inline _shifted!(r::AbstractVector, i, ::Nothing) = r[i]
@inline function _shifted!(
        r::AbstractVector{T}, i,
        shift::T
    ) where {T}
    x = r[i] + shift
    r[i] = x
    return x
end

# The weighted form: the same passes with each term multiplied by its
# weight. Every product is written so that a weight of exactly one leaves
# the term unchanged (`(w * x) * x` is `x * x` when `w == 1`), and the
# weight total and log-weight total of unit weights are `n` and `0` exactly,
# so unit weights reproduce the unweighted statistics bit for bit.
@inline function _leaf_sufficient_stats(
        r::AbstractVector{T}, w::AbstractVector{T},
        indices, shift::Union{Nothing, T} = nothing
    ) where {T <: AbstractFloat}
    n = length(indices)
    n == 0 && return _leaf_stats_unchecked(0, zero(T), zero(T), zero(T), zero(T))
    z = _pair(zero(T), zero(T))
    # Lanes: (sum of w r, sum of w r^2) and (sum of w, sum of log w).
    a, a_err, b, b_err = z, z, z, z
    for i in indices
        x = _shifted!(r, i, shift)
        wi = w[i]
        wx = wi * x
        a, a_err = _compensated_add2(a, a_err, _pair(wx, wx * x))
        b, b_err = _compensated_add2(b, b_err, _pair(wi, log(wi)))
    end
    total = _lane_sum(a, a_err, 1)
    total_sq = _lane_sum(a, a_err, 2)
    wsum = _lane_sum(b, b_err, 1)
    logw = _lane_sum(b, b_err, 2)
    mean = total / wsum
    # Lanes: (sum of w d, sum of w d^2).
    d, d_err = z, z
    for i in indices
        dev_i = r[i] - mean
        wd = w[i] * dev_i
        d, d_err = _compensated_add2(d, d_err, _pair(wd, wd * dev_i))
    end
    dev = _lane_sum(d, d_err, 1)
    dev_sq = _lane_sum(d, d_err, 2)
    m2 = max(dev_sq - dev * (dev / wsum), zero(T))
    return _leaf_stats_unchecked(n, total, total_sq, mean + dev / wsum, m2, wsum, logw)
end

@inline function _leaf_sufficient_stats(
        r::AbstractVector{T}, indices,
        shift::Union{Nothing, T} = nothing
    ) where {T <: AbstractFloat}
    n = length(indices)
    n == 0 && return _leaf_stats_unchecked(0, zero(T), zero(T), zero(T), zero(T))
    z = _pair(zero(T), zero(T))
    # Lanes: (sum of r, sum of r^2).
    a, a_err = z, z
    for i in indices
        x = _shifted!(r, i, shift)
        a, a_err = _compensated_add2(a, a_err, _pair(x, x * x))
    end
    total = _lane_sum(a, a_err, 1)
    total_sq = _lane_sum(a, a_err, 2)
    mean = total / n
    # Second pass on deviations from the first-pass mean. `d1 = Σ d` is zero
    # in exact arithmetic and of rounding size otherwise; it corrects both the
    # mean and the centered sum of squares (Σ (d - d1/n)^2 = Σ d^2 - d1^2/n).
    # Lanes: (sum of d, sum of d^2).
    d, d_err = z, z
    for i in indices
        dev_i = r[i] - mean
        d, d_err = _compensated_add2(d, d_err, _pair(dev_i, dev_i * dev_i))
    end
    dev = _lane_sum(d, d_err, 1)
    dev_sq = _lane_sum(d, d_err, 2)
    # By the Cauchy-Schwarz inequality Σ d^2 >= (Σ d)^2 / n for the computed
    # deviations, so a negative difference can only be rounding of size
    # eps * Σ d^2 (it occurs for exactly constant residuals). That is not the
    # substantially negative state AGENTS.md says must not be clamped.
    m2 = max(dev_sq - dev * (dev / n), zero(T))
    return _leaf_stats_unchecked(n, total, total_sq, mean + dev / n, m2)
end

# The statistics of `rows` with optional precision weights. The samplers
# hold the weights as a vector that is empty when there are none, so that
# the type does not change with the option.
@inline _stats_of(r::AbstractVector, ::Nothing, rows) = _leaf_sufficient_stats(r, rows)
@inline _stats_of(r::AbstractVector{T}, w::AbstractVector{T}, rows) where {T} =
    isempty(w) ? _leaf_sufficient_stats(r, rows) : _leaf_sufficient_stats(r, w, rows)

# The sampler's add-back: `r[i] += shift` for each of `rows`, and the
# statistics of the result.
@inline _shift_stats_of!(r::AbstractVector{T}, w::AbstractVector{T}, rows, shift::T) where {T} =
    isempty(w) ? _leaf_sufficient_stats(r, rows, shift) :
    _leaf_sufficient_stats(r, w, rows, shift)

# ─── Integrated likelihood ──────────────────────────────────────────────────

@noinline _throw_variances(v, tau2) = throw(
    ArgumentError(
        "the noise variance and the leaf variance must be positive and finite, got " *
            "v = $(repr(v)) and tau2 = $(repr(tau2))"
    )
)

@inline function _check_variances(v::T, tau2::T) where {T <: AbstractFloat}
    # A NaN fails both comparisons and is rejected.
    ((v > 0) & (tau2 > 0) & (v < T(Inf)) & (tau2 < T(Inf))) || _throw_variances(v, tau2)
    return nothing
end

@noinline _throw_negative_bracket(name, value, n, sum, sumsq) = throw(
    NumericalStateError(
        "$name is substantially negative: $value with n = $n, sum = $sum, " *
            "sum of squares = $sumsq"
    )
)

# A sum of squares that is negative by more than this is an invalid numerical
# state. Rounding in a difference of two quantities of size `sumsq` is of
# order `n * eps * sumsq` even for naively accumulated sums, far below
# `sqrt(eps) * sumsq`; anything larger cannot be explained by rounding.
@inline _negative_tolerance(sumsq::T) where {T <: AbstractFloat} = sqrt(eps(T)) * sumsq

# log(2π), to full Float64 precision.
const _LOG_TWO_PI = 1.8378770664093454835606594728112

"""
    leaf_log_marginal(stats::LeafSufficientStats, v, tau2)

Return the log marginal likelihood of the residuals of one leaf, with the
leaf value integrated out under its prior `μ ~ N(0, tau2)` and noise variance
`v`, including every constant:

```math
\\ell = -\\frac n2 \\log(2\\pi v) - \\frac12 \\log\\!\\left(1 + \\frac{n\\tau^2}{v}\\right)
       - \\frac{1}{2v}\\left[M_2 + n\\bar r^2 \\frac{v}{v + n\\tau^2}\\right].
```

This is the optimized form: it reads the mean `r̄` and the centered sum of
squares `M₂` of `stats`, uses `log1p`, and does not allocate. The bracket is
algebraically `Q - τ²S² / (v + nτ²)`, written as a sum of two nonnegative
terms so that nearly constant residuals do not cancel. An empty leaf
contributes exactly zero. `v` and `tau2` must be positive and finite.

A centered sum of squares that is negative by more than rounding, which only
statistics built from inconsistent sums can produce, raises the internal
`NumericalStateError`; it is not clamped.

With precision weights (statistics from `leaf_sufficient_stats` with
`weights`, observation `i` having variance `v / ω_i`) the same formula holds
with `n` replaced by `W = Σ ω` in the two places where it multiplies `τ²` or
`r̄²`, the weighted mean and centered sum of squares, and the Jacobian
`+ Σ log(ω) / 2`.

[`leaf_log_marginal_reference`](@ref) is an independent slow form of the same
quantity.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> stats = leaf_sufficient_stats([-1.0, -0.5, 0.5, 1.0]);

julia> leaf_log_marginal(stats, 0.5, 0.0625) ≈ -4.992192325752883
true

julia> leaf_log_marginal(leaf_sufficient_stats(Float64[]), 0.5, 0.0625)
0.0
```
"""
@inline function leaf_log_marginal(
        stats::LeafSufficientStats{T}, v::T, tau2::T
    ) where {T <: AbstractFloat}
    _check_variances(v, tau2)
    n = stats.n
    n == 0 && return zero(T)
    m2 = stats.m2
    if m2 < 0
        m2 < -_negative_tolerance(stats.sumsq) && _throw_negative_bracket(
            "centered sum of squares", "m2 = $m2", n, stats.sum, stats.sumsq
        )
        m2 = zero(T)
    end
    count = T(n)
    # The weight total: `n` without weights.
    weight = stats.wsum
    ratio = weight * tau2 / v
    # v / (v + W tau2), the factor by which the leaf prior shrinks the
    # between-mean term.
    shrink = inv(one(T) + ratio)
    bracket = m2 + weight * stats.mean * stats.mean * shrink
    # `- logw` is the Jacobian of the precision weights, zero without them.
    return -(count * (T(_LOG_TWO_PI) + log(v)) - stats.logw + log1p(ratio) + bracket / v) / 2
end

@inline leaf_log_marginal(stats::LeafSufficientStats{T}, v::Real, tau2::Real) where {T} =
    leaf_log_marginal(stats, T(v), T(tau2))

# The formula exactly as printed in AGENTS.md, from `n`, `S` and `Q`. Kept for
# the fixtures, which state those three numbers, and to show in the tests what
# the centered form avoids: the bracket `Q - tau2 S^2 / (v + n tau2)` is a
# difference of nearly equal numbers when the residuals are nearly constant.
function _leaf_log_marginal_sums(n::Integer, sum::T, sumsq::T, v::T, tau2::T) where {T <: AbstractFloat}
    _check_variances(v, tau2)
    n >= 0 || throw(ArgumentError("n must be nonnegative, got $(repr(n))"))
    n == 0 && return zero(T)
    count = T(n)
    bracket = sumsq - tau2 * sum * sum / (v + count * tau2)
    if bracket < 0
        bracket < -_negative_tolerance(sumsq) && _throw_negative_bracket(
            "likelihood bracket", "Q - tau2 S^2 / (v + n tau2) = $bracket", n, sum, sumsq
        )
        bracket = zero(T)
    end
    return -(count * log(2 * T(pi) * v) + log1p(count * tau2 / v) + bracket / v) / 2
end

"""
    leaf_log_marginal_reference(r::AbstractVector, v, tau2)

Return the same log marginal likelihood as [`leaf_log_marginal`](@ref),
computed from the residuals `r` by a slow, independent route: the chain rule
`p(r) = Π p(r_i | r_1, …, r_{i-1})`. Each factor is a normal density whose
mean and variance are the current conditional mean and variance of the leaf
value plus the noise variance, and the conditional is updated one observation
at a time. No sufficient statistic and no closed-form bracket is used, so it
shares no intermediate quantity with the optimized form.

It is the reference the optimized form is tested against and is not meant for
use inside a sampler.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> r = [1.0, 2.0, -0.5];

julia> leaf_log_marginal_reference(r, 0.7, 0.2) ≈ leaf_log_marginal(leaf_sufficient_stats(r), 0.7, 0.2)
true
```
"""
function leaf_log_marginal_reference(r::AbstractVector{<:Real}, v::Real, tau2::Real)
    T = float(promote_type(eltype(r), typeof(v), typeof(tau2)))
    noise = T(v)
    _check_variances(noise, T(tau2))
    # Conditional mean of the leaf value given r[1:i-1], kept as a compensated
    # sum `mu_mean + mu_err`: for residuals that are large and nearly constant
    # the deviation `x - mean` is small, and a mean carried to working
    # precision only would lose it.
    mu_mean = zero(T)
    mu_err = zero(T)
    mu_var = T(tau2)     # conditional variance of the leaf value
    loglik = zero(T)
    loglik_err = zero(T)
    for x in r
        predictive_var = noise + mu_var
        deviation = (T(x) - mu_mean) - mu_err
        term = -(log(2 * T(pi) * predictive_var) + deviation * deviation / predictive_var) / 2
        loglik, loglik_err = _compensated_add(loglik, loglik_err, term)
        # The updated mean is `mean + gain * deviation`, which is also
        # `x - (1 - gain) * deviation`. Whichever form adds the smaller
        # correction is used, so that the rounding error of the product is
        # small relative to the next deviation.
        keep = noise / predictive_var    # 1 - gain
        if keep < T(0.5)
            mu_mean, mu_err = _compensated_add(T(x), zero(T), -keep * deviation)
        else
            gain = mu_var / predictive_var
            mu_mean, mu_err = _compensated_add(mu_mean, mu_err, gain * deviation)
        end
        mu_var *= keep
    end
    return loglik + loglik_err
end

# ─── Leaf conditional ───────────────────────────────────────────────────────

"""
    leaf_conditional(stats::LeafSufficientStats, v, tau2) -> (; mean, variance)

Return the mean and variance of the conditional distribution of a leaf value
given the residuals in the leaf, the noise variance `v` and the leaf prior
variance `tau2`:

```math
V_\\mu = \\frac{v\\tau^2}{v + n\\tau^2}, \\qquad m_\\mu = \\frac{\\tau^2 S}{v + n\\tau^2}.
```

The conditional is normal. For an empty leaf it is the prior, with mean zero
and variance `tau2`. `tau2` is the variance of one leaf; no further factor of
the number of trees enters. With precision weights `n` is replaced by the
weight total `W = Σ ω` and `S` is the weighted sum `Σ ω r`.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> conditional = leaf_conditional(leaf_sufficient_stats([0.75]), 1.0, 0.25);

julia> conditional.mean ≈ 0.15 && conditional.variance ≈ 0.2
true

julia> leaf_conditional(leaf_sufficient_stats(Float64[]), 1.0, 0.25)
(mean = 0.0, variance = 0.25)
```
"""
@inline function leaf_conditional(
        stats::LeafSufficientStats{T}, v::T, tau2::T
    ) where {T <: AbstractFloat}
    _check_variances(v, tau2)
    ratio = stats.wsum * tau2 / v  # n tau2 / v without weights
    shrink = inv(one(T) + ratio)   # v / (v + W tau2)
    # tau2 S / (v + n tau2) = mean * (n tau2 / v) * shrink, which stays
    # accurate when the ratio is tiny (a weak leaf prior).
    return (mean = stats.mean * ratio * shrink, variance = tau2 * shrink)
end

@inline leaf_conditional(stats::LeafSufficientStats{T}, v::Real, tau2::Real) where {T} =
    leaf_conditional(stats, T(v), T(tau2))

"""
    leaf_conditional_reference(r::AbstractVector, v, tau2) -> (; mean, variance)

Return the same conditional mean and variance as [`leaf_conditional`](@ref),
computed from the residuals `r` in the precision form
`V = (n / v + 1 / tau2)^(-1)`, `m = V * sum(r) / v`. It is the slow reference
for the optimized form.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> conditional = leaf_conditional_reference([0.75], 1.0, 0.25);

julia> conditional.mean ≈ 0.15 && conditional.variance ≈ 0.2
true
```
"""
function leaf_conditional_reference(r::AbstractVector{<:Real}, v::Real, tau2::Real)
    T = float(promote_type(eltype(r), typeof(v), typeof(tau2)))
    noise, leaf_var = T(v), T(tau2)
    _check_variances(noise, leaf_var)
    variance = inv(length(r) / noise + inv(leaf_var))
    total = zero(T)
    for x in r
        total += T(x)
    end
    # `total / noise` first: the product `variance * total` can overflow or
    # underflow at extreme scales where the result is representable.
    return (mean = variance * (total / noise), variance = variance)
end

"""
    draw_leaf_mean(rng, stats::LeafSufficientStats, v, tau2)

Draw a leaf value from its conditional distribution
`N(m_μ, V_μ)` ([`leaf_conditional`](@ref)) as `m_μ + sqrt(V_μ) * z` with one
standard normal variate `z` from `rng`. For an empty leaf this is a draw from
the prior `N(0, tau2)`.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees, Random

julia> stats = leaf_sufficient_stats([0.2, 0.3, 0.1]);

julia> draw = draw_leaf_mean(Xoshiro(1), stats, 0.01, 0.25);

julia> draw isa Float64 && isfinite(draw)
true
```
"""
@inline function draw_leaf_mean(
        rng::AbstractRNG,
        stats::LeafSufficientStats{T}, v::T, tau2::T
    ) where {T <: AbstractFloat}
    conditional = leaf_conditional(stats, v, tau2)
    return conditional.mean + sqrt(conditional.variance) * randn(rng, T)
end

@inline draw_leaf_mean(
    rng::AbstractRNG,
    stats::LeafSufficientStats{T}, v::Real, tau2::Real
) where {T} =
    draw_leaf_mean(rng, stats, T(v), T(tau2))

# ─── Noise variance conditional ─────────────────────────────────────────────

"""
    noise_variance_conditional(nu, lambda, n, rss) -> (; shape, scale)

Return the parameters of the conditional distribution of the noise variance
given the sampled ensemble: with prior `v ~ InverseGamma(ν/2, νλ/2)` and
residual sum of squares `rss = Σ (y* - f)^2` over `n` observations,

```math
v \\mid \\cdot \\sim \\mathrm{InverseGamma}\\!\\left(\\frac{\\nu + n}{2}, \\frac{\\nu\\lambda + \\mathrm{rss}}{2}\\right),
```

with density proportional to `v^(-shape - 1) * exp(-scale / v)`. `scale` is
the inverse-gamma scale, which is the *rate* of the gamma distribution of the
precision `1 / v`. `nu` and `lambda` must be positive, `n` a nonnegative
integer and `rss` nonnegative and finite.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> noise_variance_conditional(3.0, 0.5, 4, 2.5)
(shape = 3.5, scale = 2.0)
```
"""
function noise_variance_conditional(nu::Real, lambda::Real, n::Integer, rss::Real)
    T = float(promote_type(typeof(nu), typeof(lambda), typeof(rss)))
    nu_t, lambda_t, rss_t = T(nu), T(lambda), T(rss)
    (nu_t > 0 && isfinite(nu_t)) ||
        throw(ArgumentError("nu must be positive and finite, got $(repr(nu))"))
    (lambda_t > 0 && isfinite(lambda_t)) ||
        throw(ArgumentError("lambda must be positive and finite, got $(repr(lambda))"))
    n >= 0 || throw(ArgumentError("n must be nonnegative, got $(repr(n))"))
    (rss_t >= 0 && isfinite(rss_t)) ||
        throw(ArgumentError("rss must be nonnegative and finite, got $(repr(rss))"))
    shape = (nu_t + T(n)) / 2
    scale = (nu_t * lambda_t + rss_t) / 2
    (isfinite(shape) && isfinite(scale) && scale > 0) || throw(
        ArgumentError(
            "nu, lambda, n and rss must give a finite shape and a positive finite scale, got " *
                "nu = $(repr(nu)), lambda = $(repr(lambda)), n = $(repr(n)), rss = $(repr(rss))"
        )
    )
    return (shape = shape, scale = scale)
end

# A Gamma(shape, 1) variate by the method of Marsaglia and Tsang, "A simple
# method for generating gamma variables", ACM Transactions on Mathematical
# Software 26(3), 2000, 363-372, written from the paper.
#
# For shape a >= 1: with d = a - 1/3 and c = 1 / sqrt(9 d), draw a standard
# normal x and set w = (1 + c x)^3; reject w <= 0; accept d w when a uniform u
# satisfies the cheap squeeze u < 1 - 0.0331 x^4, or else the exact test
# log(u) < x^2 / 2 + d (1 - w + log(w)).
#
# For a < 1 the paper's closing remark applies: if g ~ Gamma(a + 1, 1) and
# u ~ Uniform(0, 1) then g u^(1/a) ~ Gamma(a, 1). `u^(1/a)` is computed as
# exp(-e / a) with e a standard exponential variate, which has the same
# distribution and cannot be exactly zero from a zero uniform.
function _rand_gamma(rng::AbstractRNG, shape::T) where {T <: AbstractFloat}
    if shape < 1
        boost = exp(-randexp(rng, T) / shape)
        return _rand_gamma(rng, shape + one(T)) * boost
    end
    d = shape - one(T) / 3
    c = inv(sqrt(9 * d))
    while true
        x = randn(rng, T)
        w = one(T) + c * x
        w > 0 || continue
        w = w * w * w
        u = rand(rng, T)
        x2 = x * x
        u < one(T) - T(0.0331) * x2 * x2 && return d * w
        log(u) < x2 / 2 + d * (one(T) - w + log(w)) && return d * w
    end
    return
end

"""
    draw_noise_variance(rng, nu, lambda, n, rss)

Draw the noise variance from its conditional distribution
([`noise_variance_conditional`](@ref)). The draw is the reciprocal of a gamma
variate: the precision `1 / v` is `Gamma(shape, rate = scale)`, so
`v = scale / g` with `g ~ Gamma(shape, 1)`. The variance, not the standard
deviation, is what is drawn.

The gamma variate is generated by the method of Marsaglia and Tsang (2000)
from normal, uniform and exponential variates of `rng`. A draw that is not a
positive finite number, which a very small shape can produce by underflow,
raises the internal `NumericalStateError`.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees, Random

julia> draw = draw_noise_variance(Xoshiro(1), 3.0, 0.5, 4, 2.5);

julia> draw > 0 && isfinite(draw)
true
```
"""
function draw_noise_variance(rng::AbstractRNG, nu::Real, lambda::Real, n::Integer, rss::Real)
    conditional = noise_variance_conditional(nu, lambda, n, rss)
    precision_unit = _rand_gamma(rng, conditional.shape)
    draw = conditional.scale / precision_unit
    (isfinite(draw) && draw > 0) || throw(
        NumericalStateError(
            "noise variance draw is not a positive finite number: $draw from shape = " *
                "$(conditional.shape), scale = $(conditional.scale), gamma variate = $precision_unit"
        )
    )
    return draw
end
