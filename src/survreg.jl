# Backlog gap 31, second half: a stepwise covariate selection for parametric
# survival regression, the package's counterpart of R BART's `srstepwise`
# (approved specification design note specs/bart-r-rs-pbart-srstepwise). It
# involves no BART. The survival regression is the accelerated failure time
# model of `survival::survreg`, fitted here by maximum likelihood from the
# standard statistics (Kalbfleisch and Prentice 2002, chapter 3; Klein and
# Moeschberger 2003, chapter 12), not from any engine's code, and tested in
# closed form. The selection is the classical forward-backward procedure
# (Efroymson 1960) with two-sided Wald tests: minimum-p entry, maximum-p
# removal, and termination guaranteed. The engine's rank-based choices,
# one-sided tests, misaligned removal p-values, errors and endless cycles are
# recorded as divergences (design note parity/bart-r-rs-pbart), not copied.

using LinearAlgebra: Symmetric, cholesky, inv, issuccess, diag, I
using SpecialFunctions: erfcx

# Distribution name => (error family, transform of the time, fixed scale).
const _SURVREG_DISTRIBUTIONS = (
    weibull = (:extreme, :log, nothing),
    exponential = (:extreme, :log, 1.0),
    rayleigh = (:extreme, :log, 0.5),
    lognormal = (:normal, :log, nothing),
    loglogistic = (:logistic, :log, nothing),
    extreme = (:extreme, :identity, nothing),
    gaussian = (:normal, :identity, nothing),
    logistic = (:logistic, :identity, nothing),
)

"""
    SurvivalRegressionFit

The result of [`survival_regression`](@ref): the maximum-likelihood fit of
the accelerated failure time model `g(T) = β₀ + x'β + σ W`.

Fields: `distribution`; `coef`, the intercept followed by one coefficient per
column of `X`; `scale`, `σ` (fixed for `:exponential` and `:rayleigh`);
`fixed_scale`; `vcov`, the inverse observed information of the coefficients
and, when the scale is estimated, of `log σ` (last row and column);
`stderror`, the square roots of the diagonal of `vcov`; `z` and `pvalue`, the
Wald statistic `coef / stderror` of each coefficient and its **two-sided**
p-value `2Φ(-|z|)`; `loglikelihood`, on the scale of the times (with the
Jacobian of the log for the log-time distributions, as `survreg` reports
it); `nobs`, `nevents` and `iterations`.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> fit = survival_regression([0.0, 1.0, 0.0, 1.0, 0.0, 1.0], [2.0, 5.0, 3.0, 9.0, 4.0, 6.0],
           [1, 1, 1, 0, 1, 1]; distribution = :weibull);

julia> fit isa SurvivalRegressionFit, length(fit.coef), size(fit.vcov), fit.fixed_scale
(true, 2, (3, 3), false)
```
"""
struct SurvivalRegressionFit
    distribution::Symbol
    coef::Vector{Float64}
    scale::Float64
    fixed_scale::Bool
    vcov::Matrix{Float64}
    stderror::Vector{Float64}
    z::Vector{Float64}
    pvalue::Vector{Float64}
    loglikelihood::Float64
    nobs::Int
    nevents::Int
    iterations::Int
end

nobs(fit::SurvivalRegressionFit) = fit.nobs

function Base.show(io::IO, fit::SurvivalRegressionFit)
    print(
        io, "SurvivalRegressionFit(", fit.distribution, ", ", length(fit.coef) - 1,
        " covariates, ", fit.nobs, " rows, ", fit.nevents, " events, loglikelihood ",
        round(fit.loglikelihood; sigdigits = 8), ")"
    )
    return nothing
end

# Upper tail of the standard normal and the hazard phi/Phibar, accurate far
# into both tails: for z >= 0 through the scaled complementary error function.
function _normal_upper(z::Float64)
    if z < 0
        lower = erfc(-z / sqrt(2.0)) / 2
        return log1p(-lower), exp(-z^2 / 2) / sqrt(2pi) / (1 - lower)
    end
    e = erfcx(z / sqrt(2.0))
    return log(e / 2) - z^2 / 2, sqrt(2 / pi) / e
end

_log1pexp(z::Float64) = z > 0 ? z + log1p(exp(-z)) : log1p(exp(z))
_logistic(z::Float64) = z >= 0 ? 1 / (1 + exp(-z)) : exp(z) / (1 + exp(z))

# The log density (event) or log survivor function (censored) of the error
# `W` at `z`, with its first and second derivatives in `z`.
function _survreg_terms(family::Symbol, z::Float64, event::Bool)
    if family === :extreme
        e = exp(z)
        return event ? (z - e, 1 - e, -e) : (-e, -e, -e)
    elseif family === :normal
        event && return (-z^2 / 2 - log(2pi) / 2, -z, -1.0)
        logS, m = _normal_upper(z)
        return (logS, -m, -m * (m - z))
    else
        F = _logistic(z)
        event && return (z - 2 * _log1pexp(z), 1 - 2F, -2F * (1 - F))
        return (-_log1pexp(z), -F, -F * (1 - F))
    end
end

# Log-likelihood (without the Jacobian of the time transform), gradient and
# Hessian in θ = (β, log σ) (or β alone with a fixed scale).
function _survreg_eval(
        A::Matrix{Float64}, y::Vector{Float64}, event::Vector{Bool},
        family::Symbol, θ::Vector{Float64}, fixed_log_scale
    )
    n, q = size(A)
    estimate = fixed_log_scale === nothing
    s = estimate ? θ[end] : fixed_log_scale
    σ = exp(s)
    k = length(θ)
    ll = 0.0
    g = zeros(k)
    H = zeros(k, k)
    for i in 1:n
        η = 0.0
        for a in 1:q
            η += A[i, a] * θ[a]
        end
        z = (y[i] - η) / σ
        l, gz, hz = _survreg_terms(family, z, event[i])
        ll += l - (event[i] ? s : 0.0)
        for a in 1:q
            g[a] -= gz * A[i, a] / σ
            for b in 1:a
                H[a, b] += hz * A[i, a] * A[i, b] / σ^2
            end
        end
        if estimate
            g[k] -= gz * z + (event[i] ? 1.0 : 0.0)
            for a in 1:q
                H[k, a] += A[i, a] * (hz * z + gz) / σ
            end
            H[k, k] += hz * z^2 + gz * z
        end
    end
    for a in 1:k, b in (a + 1):k
        H[a, b] = H[b, a]
    end
    return ll, g, H
end

# The rank of a design by column-pivoted QR, with R's `lm` tolerance.
function _design_rank(A::Matrix{Float64})
    F = qr!(copy(A), ColumnNorm())
    d = abs.(diag(F.R))
    isempty(d) && return 0
    return count(>(1.0e-7 * d[1]), d)
end

# Newton-Raphson with step halving for the maximum-likelihood estimate;
# `nothing` when the design is rank deficient.
function _survreg_ml(
        A::Matrix{Float64}, y::Vector{Float64}, event::Vector{Bool},
        family::Symbol, fixed_scale; maxiter::Int = 200
    )
    n, q = size(A)
    _design_rank(A) == q || return nothing
    β = A \ y
    r = y .- A * β
    s0 = sqrt(sum(abs2, r) / n)
    estimate = fixed_scale === nothing
    fixed_log_scale = estimate ? nothing : log(fixed_scale)
    θ = estimate ? vcat(β, log(s0 > 0 ? s0 : 1.0)) : β
    ll, g, H = _survreg_eval(A, y, event, family, θ, fixed_log_scale)
    if !isfinite(ll)
        θ = estimate ? vcat(zeros(q), 0.0) : zeros(q)
        ll, g, H = _survreg_eval(A, y, event, family, θ, fixed_log_scale)
    end
    last_decrement = Inf
    for iteration in 1:maxiter
        N = Symmetric(-H)
        factor = cholesky(N; check = false)
        shift = 0.0
        while !issuccess(factor)
            shift = shift == 0 ? 1.0e-8 * max(1.0, maximum(abs, N)) : 10 * shift
            factor = cholesky(Symmetric(Matrix(N) + shift * I); check = false)
        end
        step = factor \ g
        decrement = sum(g .* step)
        last_decrement = shift == 0 ? decrement : Inf
        if shift == 0 && decrement <= 1.0e-20 * max(1.0, abs(ll))
            return θ, ll, H, iteration
        end
        if shift == 0 && decrement <= 1.0e-6 * max(1.0, abs(ll))
            # Near the maximum, where Newton's method converges quadratically,
            # the full step is taken: the change of the log-likelihood is then
            # below its rounding and cannot decide a line search.
            candidate = θ .+ step
            ll_new, g_new, H_new = _survreg_eval(
                A, y, event, family, candidate,
                fixed_log_scale
            )
            if isfinite(ll_new)
                θ, ll, g, H = candidate, ll_new, g_new, H_new
                continue
            end
        end
        t = 1.0
        accepted = false
        for _ in 1:60
            candidate = θ .+ t .* step
            ll_new, g_new, H_new = _survreg_eval(
                A, y, event, family, candidate,
                fixed_log_scale
            )
            if isfinite(ll_new) && ll_new >= ll
                θ, ll, g, H = candidate, ll_new, g_new, H_new
                accepted = true
                break
            end
            t /= 2
        end
        if !accepted
            # No increase in any direction along the step: converged to rounding,
            # provided the step was a Newton step at a negative definite Hessian.
            shift == 0 && decrement <= 1.0e-8 * max(1.0, abs(ll)) &&
                return θ, ll, H, iteration
            throw(
                NumericalStateError(
                    "the survival regression did not converge: no " *
                        "step increased the log-likelihood (decrement $decrement)"
                )
            )
        end
    end
    # Stalled at the rounding level of the gradient.
    last_decrement <= 1.0e-12 * max(1.0, abs(ll)) && return θ, ll, H, maxiter
    throw(
        NumericalStateError(
            "the survival regression did not converge in $maxiter " *
                "Newton iterations; the maximum-likelihood estimate may not exist (for example " *
                "a covariate that separates the events from the censored rows)"
        )
    )
end

function _survreg_inputs(X, times, status, transform::Symbol)
    t = if transform === :log
        _check_times("times", times)
    else
        times isa AbstractVector{<:Real} || throw(
            ArgumentError(
                "times must be a vector of finite real numbers, got $(typeof(times))"
            )
        )
        _materialize_vector(Float64, "times", times)
    end
    n = length(t)
    codes = _check_status(status, n, (0, 1))
    event = Bool[c == 1 for c in codes]
    any(event) || throw(
        ArgumentError(
            "status must record at least one event; with every row censored the " *
                "maximum-likelihood estimate does not exist"
        )
    )
    covariates = if X === nothing
        zeros(n, 0)
    else
        X isa AbstractVector && (X = reshape(X, :, 1))
        X isa AbstractMatrix || throw(
            ArgumentError(
                "X must be a numeric matrix or vector, got $(typeof(X))"
            )
        )
        size(X, 1) == n || throw(
            ArgumentError(
                "X must have one row per time ($n), got $(size(X, 1))"
            )
        )
        _materialize_matrix(Float64, "X", X)
    end
    y = transform === :log ? log.(t) : t
    jacobian = transform === :log ? -sum(y[i] for i in 1:n if event[i]; init = 0.0) : 0.0
    return covariates, y, event, jacobian
end

function _survreg_distribution(distribution)
    distribution isa Symbol && haskey(_SURVREG_DISTRIBUTIONS, distribution) ||
        throw(
        ArgumentError(
            "distribution must be one of " *
                "$(_list_options(keys(_SURVREG_DISTRIBUTIONS))), got $(repr(distribution))"
        )
    )
    return _SURVREG_DISTRIBUTIONS[distribution]
end

function _survreg_fit(
        distribution::Symbol, covariates::Matrix{Float64}, columns,
        y::Vector{Float64}, event::Vector{Bool}, jacobian::Float64
    )
    family, _, fixed = _SURVREG_DISTRIBUTIONS[distribution]
    n = length(y)
    A = hcat(ones(n), covariates[:, columns])
    size(A, 1) > size(A, 2) + (fixed === nothing) || return nothing
    result = _survreg_ml(A, y, event, family, fixed)
    result === nothing && return nothing
    θ, ll, H, iterations = result
    V = Matrix(inv(Symmetric(-H)))
    q = size(A, 2)
    coef = θ[1:q]
    se = [sqrt(V[a, a]) for a in 1:q]
    z = coef ./ se
    p = [erfc(abs(v) / sqrt(2.0)) for v in z]
    scale = fixed === nothing ? exp(θ[end]) : fixed
    return SurvivalRegressionFit(
        distribution, coef, scale, fixed !== nothing, V, se, z, p,
        ll + jacobian, n, count(event), iterations
    )
end

"""
    survival_regression(X, times, status; distribution = :lognormal) -> SurvivalRegressionFit

Maximum-likelihood fit of the parametric accelerated failure time model of
R's `survival::survreg` with right censoring: `g(T_i) = β₀ + x_i'β + σ W_i`,
with `g = log` and `W` standard extreme value (minimum), normal or logistic
for `distribution = :weibull`, `:lognormal` or `:loglogistic`;
`:exponential` and `:rayleigh` are the Weibull with `σ` fixed at 1 and 1/2;
`:extreme`, `:gaussian` and `:logistic` use `g` the identity. `status` is 1
for an event and 0 for a right-censored time; at least one event is needed.
`X` is a matrix (or a vector, one covariate), or `nothing` for the intercept
alone; an intercept is always included. A rank-deficient design is an error.

The estimate is found by Newton-Raphson in `(β₀, β, log σ)` with step
halving, from the least-squares start, to a Newton decrement below `1e-20`
relative to the log-likelihood; failure to converge is a `NumericalStateError`
(the estimate need not exist, for example when a covariate separates events
from censored rows). Standard errors are from the inverse observed
information; the p-values are two-sided Wald p-values (see
[`SurvivalRegressionFit`](@ref)).

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> times = [2.0, 3.0, 5.0, 7.0, 11.0, 13.0];

julia> fit = survival_regression(nothing, times, [1, 1, 0, 1, 0, 1]; distribution = :exponential);

julia> fit.coef[1] ≈ log(sum(times) / 4), fit.stderror[1] ≈ 1 / sqrt(4)
(true, true)
```
"""
function survival_regression(X, times, status; distribution::Symbol = :lognormal)
    _, transform, _ = _survreg_distribution(distribution)
    covariates, y, event, jacobian = _survreg_inputs(X, times, status, transform)
    p = size(covariates, 2)
    fit = _survreg_fit(distribution, covariates, 1:p, y, event, jacobian)
    fit === nothing && throw(
        ArgumentError(
            "the design (an intercept and the $p columns of X) is rank deficient or has no " *
                "more rows than parameters"
        )
    )
    return fit
end

"""
    StepwiseSelection

The result of [`stepwise_survival`](@ref).

- `selected`: the selected columns of `X`, in the order in which they last
  entered.
- `steps`: every entry and removal, in order, as named tuples
  `(action, variable, pvalue)` with `action` `:enter` or `:remove` and the
  two-sided p-value that decided it.
- `aliased`: columns that could not be tested at some entry step because
  adding them made the design rank deficient (each listed once).
- `termination`: why the procedure stopped: `:no_entry` (no candidate has
  p-value below `enter`), `:no_candidates` (every column is selected),
  `:reentry` (the candidate to enter is the variable just removed) or
  `:repeated_set` (the selected set after a step is one already visited).
- `fit`: the [`SurvivalRegressionFit`](@ref) of the selected columns.
- `enter`, `stay`, `distribution`: the settings.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> x = [0.1, 0.9, 0.4, 0.7, 0.2, 0.8, 0.3, 0.6, 0.5, 1.0];

julia> times = exp.(1 .+ 2 .* x .+ 0.1 .* [0.3, -0.2, 0.1, 0.4, -0.5, 0.2, -0.1, 0.0, 0.3, -0.3]);

julia> s = stepwise_survival(x, times, ones(Int, 10));

julia> s isa StepwiseSelection, s.selected, first(s.steps).action
(true, [1], :enter)
```
"""
struct StepwiseSelection
    selected::Vector{Int}
    steps::Vector{@NamedTuple{action::Symbol, variable::Int, pvalue::Float64}}
    aliased::Vector{Int}
    termination::Symbol
    fit::SurvivalRegressionFit
    enter::Float64
    stay::Float64
    distribution::Symbol
end

function Base.show(io::IO, s::StepwiseSelection)
    print(
        io, "StepwiseSelection(selected ", s.selected, ", ", length(s.steps),
        " steps, ", s.termination, ")"
    )
    return nothing
end

"""
    stepwise_survival(X, times, status; enter = 0.15, stay = 0.15,
                      distribution = :lognormal) -> StepwiseSelection

Forward-backward selection of the columns of `X` for the parametric survival
regression [`survival_regression`](@ref) (the purpose of R BART's
`srstepwise`; no BART is involved). Starting from the intercept alone:

1. **Entry.** Each column not selected is added in turn to the selected ones
   and the model refitted; the column with the smallest two-sided Wald
   p-value enters if that p-value is below `enter` (ties go to the lowest
   column index). A column whose addition makes the design rank deficient is
   not tested and is listed in `aliased`.
2. **Removal.** In the model of the selected columns, the column with the
   largest two-sided p-value is removed if that p-value is at least `stay`;
   this repeats until every selected column has p-value below `stay`.

The procedure stops when no column enters, when every column is selected,
when the column to enter is the one removed last (Efroymson's rule, which
prevents the two-step cycle), or when a step returns to a selected set
already visited; it always stops, and never fails because one column is
selected or one candidate is left. The result does not depend on the order
of the columns of `X` (up to exact ties of p-values).

The tests are two-sided. `srstepwise` uses one-sided p-values `Φ(-|z|)`, so
its default levels 0.15 correspond to `enter = stay = 0.30` here; its
rank-based choices make its result depend on the column order, and it can
fail or loop without end. These are recorded divergences, not options.
Missing values are not accepted (`srstepwise` drops them fit by fit).

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> x1 = [0.1, 0.9, 0.4, 0.7, 0.2, 0.8, 0.3, 0.6, 0.5, 1.0, 0.05, 0.95];

julia> x2 = [1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0];

julia> times = exp.(1 .+ 2 .* x1 .+ 0.1 .* [0.3, -0.2, 0.1, 0.4, -0.5, 0.2, -0.1, 0.0, 0.3, -0.3, 0.2, -0.4]);

julia> s = stepwise_survival(hcat(x1, x2), times, ones(Int, 12));

julia> s.selected, s.termination
([1], :no_entry)
```
"""
function stepwise_survival(
        X, times, status; enter = 0.15, stay = 0.15,
        distribution::Symbol = :lognormal
    )
    _, transform, _ = _survreg_distribution(distribution)
    sle = _check_open_unit("enter", enter)
    sls = _check_open_unit("stay", stay)
    X === nothing && throw(ArgumentError("X must hold at least one candidate column"))
    covariates, y, event, jacobian = _survreg_inputs(X, times, status, transform)
    p = size(covariates, 2)
    p >= 1 || throw(ArgumentError("X must hold at least one candidate column"))
    fit_of(columns) = _survreg_fit(distribution, covariates, columns, y, event, jacobian)
    selected = Int[]
    steps = @NamedTuple{action::Symbol, variable::Int, pvalue::Float64}[]
    aliased = Int[]
    visited = Set{Vector{Int}}([Int[]])
    last_removed = 0
    termination = :no_candidates
    while true
        candidates = [c for c in 1:p if !(c in selected)]
        if isempty(candidates)
            termination = :no_candidates
            break
        end
        best, best_p = 0, Inf
        for c in candidates
            fit = fit_of(vcat(selected, c))
            if fit === nothing
                c in aliased || push!(aliased, c)
                continue
            end
            pc = fit.pvalue[end]
            if pc < best_p
                best, best_p = c, pc
            end
        end
        if best == 0 || !(best_p < sle)
            termination = :no_entry
            break
        end
        if best == last_removed
            termination = :reentry
            break
        end
        push!(selected, best)
        push!(steps, (action = :enter, variable = best, pvalue = best_p))
        while !isempty(selected)
            fit = fit_of(selected)
            fit === nothing && error("internal: a selected design is rank deficient")
            pvalues = fit.pvalue[2:end]
            worst = argmax(pvalues)
            pvalues[worst] >= sls || break
            removed = selected[worst]
            deleteat!(selected, worst)
            push!(steps, (action = :remove, variable = removed, pvalue = pvalues[worst]))
            last_removed = removed
        end
        key = sort(selected)
        if key in visited
            termination = :repeated_set
            break
        end
        push!(visited, key)
    end
    final = fit_of(selected)
    final === nothing && error("internal: the selected design is rank deficient")
    return StepwiseSelection(
        selected, steps, sort!(aliased), termination, final, sle, sls,
        distribution
    )
end
