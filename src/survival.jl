# Time-to-event models (milestone M8).
#
# Written from design note specs/bart-r-survival (R BART 2.9.10 `surv.bart`,
# `crisk.bart`, `crisk2.bart`, `recur.bart`, `abart`; approved) and the
# binary page it rests on, with the package paper (Sparapani, Spanbauer and
# McCulloch 2021, JSS 97(1), section 5) for the stated models.
#
# - Discrete-time survival: each subject contributes one binary person-time
#   row per grid time up to its own time, with outcome 1 only at an observed
#   event; the time is the first predictor. p(t, x) = F(o + f(t, x)) is the
#   discrete hazard and S(t_j | x) = prod_{l <= j} (1 - p(t_l, x)).
# - Competing risks, two constructions: cause-specific hazards (crisk) and
#   an any-cause hazard with the cause given an event (crisk2); cumulative
#   incidence functions by the formulas of the specification.
# - Recurrent events: person-time rows with the time since the last event
#   and the number of previous events as predictors; intensity and
#   cumulative intensity.
# - Accelerated failure time: log T = o + f(x) + w sigma eps with right
#   censoring, sampled with censored latents.
#
# Every binary model is the package's exact sampler (probit or logit); the
# departures of R BART's kernels recorded on the specification pages are not
# copied. Where the package's sampler differs from R BART's on purpose:
#
# - AFT, noise variance: the package draws sigma^2 from its full conditional
#   given the completed log times (the latents for censored rows); R BART
#   uses the censoring values instead (specification row 6), which is not a
#   conditional of the augmented model.
# - Recurrent events, sojourn time: by default the time since the END of the
#   last event, as the paper states; `sojourn = :since_event_start` gives R
#   BART's definition. The two agree when events have no duration.

# ─── Grids ──────────────────────────────────────────────────────────────────

# The sample quantile of type 7 of Hyndman and Fan (1996), R's default:
# Q(p) = x_(h) interpolated linearly, h = (n - 1) p + 1, on sorted `x`.
function _quantile_type7(sorted::AbstractVector{Float64}, p::Float64)
    n = length(sorted)
    h = (n - 1) * p + 1
    lo = clamp(floor(Int, h), 1, n)
    hi = clamp(ceil(Int, h), 1, n)
    return sorted[lo] + (h - lo) * (sorted[hi] - sorted[lo])
end

function _check_times(name, times)
    times isa AbstractVector{<:Real} || throw(
        ArgumentError(
            "$name must be a vector of positive finite times, got $(typeof(times))"
        )
    )
    values = Float64.(times)
    all(t -> isfinite(t) && t > 0, values) || throw(
        ArgumentError(
            "$name must hold positive finite times, got $(repr(values[findfirst(t -> !(isfinite(t) && t > 0), values)]))"
        )
    )
    return values
end

function _check_status(status, n, allowed)
    status isa AbstractVector || throw(
        ArgumentError(
            "status must be a vector, got $(typeof(status))"
        )
    )
    length(status) == n || throw(
        ArgumentError(
            "status must have one entry per time ($n), got $(length(status))"
        )
    )
    codes = Int[]
    for (i, s) in enumerate(status)
        (s isa Real && !ismissing(s) && isinteger(s) && Int(s) in allowed) || throw(
            ArgumentError(
                "status must hold $(join(allowed, ", ", " or ")), got $(repr(s)) at $i"
            )
        )
        push!(codes, Int(s))
    end
    return codes
end

# The time grid of a survival expansion and the times and statuses mapped onto
# it (specification, "Time grid"): the sorted distinct times; with `K`, the
# distinct type-7 quantiles of the times at 1/K, ..., K/K with each time
# replaced by the smallest grid point at or above it; with `events`, the
# sorted events, a time beyond the last one becoming a censoring there.
function _survival_grid(
        times::Vector{Float64}, status::Vector{Int}; K = nothing,
        events = nothing
    )
    (K === nothing || events === nothing) || throw(
        ArgumentError(
            "supply at most one of K and events, got K = $(repr(K)) and events = $(repr(events))"
        )
    )
    mapped = copy(times)
    mapped_status = copy(status)
    if events !== nothing
        grid = sort!(_check_times("events", events))
        allunique(grid) || throw(ArgumentError("events must be distinct, got $(repr(events))"))
        for i in eachindex(mapped)
            if mapped[i] > grid[end]
                mapped[i] = grid[end]
                mapped_status[i] = 0
            else
                mapped[i] = grid[searchsortedfirst(grid, mapped[i])]
            end
        end
    elseif K !== nothing
        count = _check_integer("K", K; min = 1)
        sorted = sort(times)
        grid = unique!([_quantile_type7(sorted, j / count) for j in 1:count])
        for i in eachindex(mapped)
            mapped[i] = grid[searchsortedfirst(grid, mapped[i])]
        end
    else
        grid = sort!(unique(times))
    end
    grid[1] > 0 || throw(ArgumentError("the first grid time must be positive, got $(grid[1])"))
    return grid, mapped, mapped_status
end

function _covariates(X, n::Int, name = "X")
    X === nothing && return zeros(n, 0)
    X isa AbstractMatrix{<:Real} || throw(
        ArgumentError(
            "$name must be a real matrix with one row per subject, got $(typeof(X))"
        )
    )
    size(X, 1) == n || throw(
        ArgumentError(
            "$name must have one row per subject ($n), got $(size(X, 1))"
        )
    )
    return Matrix{Float64}(X)
end

# ─── Discrete-time survival ─────────────────────────────────────────────────

"""
    survival_expansion(times, status, X = nothing; K = nothing, events = nothing,
                       time_dependent = nothing)
        -> (; times, y, X, subject, index, design)

Expand right-censored survival data into binary person-time rows, the data
of a discrete-time hazard model. `times` are positive, `status` is 1 for an
event and 0 for a censoring, `X` holds one row of covariates per subject (or
`nothing`).

The grid `times` of the result is the sorted distinct times; with `K`, the
distinct sample quantiles (type 7) of the times at `1/K, ..., K/K`, each time
being replaced by the smallest grid point at or above it; with `events`, the
sorted `events`, a time beyond the last one becoming a censoring there.
Subject `i` with (mapped) time `s_i` contributes one row for each grid time
`t_j <= s_i`, with outcome `y = status_i * (s_i == t_j)` and predictors
`(t_j, X[i, :])`, in the order of subjects and then times. `subject` and
`index` give each row's subject and grid index. `design(Xnew)` returns the
prediction design: every row of `Xnew` at all grid times, row by row.

`time_dependent` declares covariates that switch on at a time of their own
(R BART's `ztimes` and `zdelta`): a pair `a => b`, or a vector of pairs, of
column indices of `X`, column `a` holding the time `u` of the covariate's
event and column `b` its indicator `e` (0 or 1). On the row at grid time
`t_j` the indicator becomes `e 1{t_j >= u}`, and column `a` becomes the time
since the covariate's event, `t_j - u`, when that indicator is 1, and `t_j`
otherwise. The prediction design applies the same rule to each row of
`Xnew`.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> e = survival_expansion([2.5, 1.5, 3.0], [1, 1, 0]);

julia> e.times, e.y, e.X[:, 1]
([1.5, 2.5, 3.0], [0, 1, 1, 0, 0, 0], [1.5, 2.5, 1.5, 1.5, 2.5, 3.0])

julia> X = [1.0 1.0; 5.0 0.0; 2.0 1.0];   # u and e of a time-dependent covariate

julia> z = survival_expansion([2.5, 1.5, 3.0], [1, 1, 0], X; time_dependent = 1 => 2);

julia> z.X[4:6, :]   # the third subject: e switches on at u = 2
3×3 Matrix{Float64}:
 1.5  1.5  0.0
 2.5  0.5  1.0
 3.0  1.0  1.0
```
"""
function survival_expansion(
        times, status, X = nothing; K = nothing, events = nothing,
        time_dependent = nothing
    )
    t = _check_times("times", times)
    n = length(t)
    codes = _check_status(status, n, (0, 1))
    covariates = _covariates(X, n)
    pairs = _check_time_dependent(time_dependent, covariates)
    grid, mapped, mapped_status = _survival_grid(t, codes; K = K, events = events)
    return _expand(grid, mapped, mapped_status, covariates, pairs)
end

# Time-dependent covariates (specification, "Expansion", R BART's `ztimes`
# and `zdelta`): each pair `a => b` names the column `a` of X holding the
# time `u` of a covariate's event and the column `b` holding its indicator
# `e` (0 or 1). On the person-time row at grid time `t_j` the indicator
# becomes `e 1{t_j >= u}`, and column `a` becomes `t_j - u` when that is 1
# (the time since the covariate's event) and `t_j` otherwise. The time
# column itself is unchanged.
function _check_time_dependent(time_dependent, covariates::AbstractMatrix)
    time_dependent === nothing && return Pair{Int, Int}[]
    list = time_dependent isa Pair ? [time_dependent] : time_dependent
    (list isa AbstractVector && all(p -> p isa Pair{<:Integer, <:Integer}, list)) ||
        throw(
        ArgumentError(
            "time_dependent must be a pair or a vector of pairs of column indices " *
                "(time column => indicator column), got $(repr(time_dependent))"
        )
    )
    pairs = Pair{Int, Int}[Int(first(p)) => Int(last(p)) for p in list]
    p = size(covariates, 2)
    columns = Int[]
    for (a, b) in pairs
        (1 <= a <= p && 1 <= b <= p) || throw(
            ArgumentError(
                "time_dependent column indices must lie in 1:$p (the columns of X), got $a => $b"
            )
        )
        append!(columns, (a, b))
    end
    allunique(columns) || throw(
        ArgumentError(
            "the columns of time_dependent must be distinct, got $(repr(pairs))"
        )
    )
    for (a, b) in pairs, i in axes(covariates, 1)
        isfinite(covariates[i, a]) || throw(
            ArgumentError(
                "the time-dependent time column $a must be finite, got $(covariates[i, a]) in row $i"
            )
        )
        covariates[i, b] in (0, 1) || throw(
            ArgumentError(
                "the time-dependent indicator column $b must hold 0 or 1, got " *
                    "$(covariates[i, b]) in row $i"
            )
        )
    end
    return pairs
end

# The predictor row of a person-time row: grid time `tj` first, then the
# covariates of `row`, with the time-dependent pairs applied.
function _person_time_row!(design, r, tj, covariates, row, pairs)
    design[r, 1] = tj
    for c in axes(covariates, 2)
        design[r, c + 1] = covariates[row, c]
    end
    for (a, b) in pairs
        u = covariates[row, a]
        on = covariates[row, b] == 1 && tj >= u
        design[r, a + 1] = on ? tj - u : tj
        design[r, b + 1] = on ? 1.0 : 0.0
    end
    return design
end

function _expand(
        grid, mapped, event::AbstractVector, covariates,
        pairs::Vector{Pair{Int, Int}} = Pair{Int, Int}[]
    )
    n, p = size(covariates)
    y = Int[]
    subject = Int[]
    index = Int[]
    for i in 1:n
        last = searchsortedlast(grid, mapped[i])
        for j in 1:last
            push!(y, Int(event[i] != 0 && mapped[i] == grid[j]))
            push!(subject, i)
            push!(index, j)
        end
    end
    design = Matrix{Float64}(undef, length(y), p + 1)
    for (r, (i, j)) in enumerate(zip(subject, index))
        _person_time_row!(design, r, grid[j], covariates, i, pairs)
    end
    return (
        times = grid, y = y, X = design, subject = subject, index = index,
        design = Xnew -> _grid_design(grid, Xnew, pairs),
    )
end

# Every row of `Xnew` at all grid times, row by row, time first, with the
# time-dependent pairs applied to each row's own event time and indicator.
function _grid_design(
        grid::Vector{Float64}, Xnew,
        pairs::Vector{Pair{Int, Int}} = Pair{Int, Int}[]
    )
    covariates = Xnew === nothing ? zeros(1, 0) : Matrix{Float64}(Xnew)
    isempty(pairs) || _check_time_dependent(pairs, covariates)
    nrows, p = size(covariates)
    K = length(grid)
    design = Matrix{Float64}(undef, nrows * K, p + 1)
    for h in 1:nrows, j in 1:K
        _person_time_row!(design, (h - 1) * K + j, grid[j], covariates, h, pairs)
    end
    return design
end

"""
    SurvivalFit

The result of [`bart_survival`](@ref): a binary [`BARTFit`](@ref) of the
discrete hazard on person-time rows (`fit`), the time grid (`times`), the
number of predictors besides time (`p`) and the time-dependent covariate
pairs (`time_dependent`, empty when there are none). Use
[`survival_function`](@ref) and [`hazard_function`](@ref).

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> fit = bart_survival([1.0, 2.0, 2.0, 3.0, 4.0, 5.0], [1, 1, 0, 1, 1, 1];
           ntrees = 5, nburn = 10, nsave = 10, seed = 1);

julia> fit.times, fit.p
([1.0, 2.0, 3.0, 4.0, 5.0], 0)
```
"""
struct SurvivalFit{F <: BARTFit}
    fit::F
    times::Vector{Float64}
    p::Int
    time_dependent::Vector{Pair{Int, Int}}
end

SurvivalFit(fit::BARTFit, times::Vector{Float64}, p::Int) =
    SurvivalFit(fit, times, p, Pair{Int, Int}[])

"""
    bart_survival(times, status, X = nothing; outcome = ProbitOutcome(), K = nothing,
                  events = nothing, time_dependent = nothing, kwargs...) -> SurvivalFit

Fit the discrete-time survival model of R BART's `surv.bart`: the data are
expanded by [`survival_expansion`](@ref) and a binary BART model (probit by
default, or `outcome = LogitOutcome()`) is fitted to the person-time rows,
with time as the first predictor. Its probability `p(t_j, x) = F(o + f(t_j, x))`
is the discrete hazard at grid time `t_j`, the probability of an event at
`t_j` given none before; the default offset is `F⁻¹` of the mean outcome
over all person-time rows. The model does not assume proportional hazards.

`time_dependent` declares covariates that switch on during follow-up, as in
[`survival_expansion`](@ref); [`survival_function`](@ref) and
[`hazard_function`](@ref) then apply the same rule to each row of `Xnew`,
whose time and indicator columns describe that row's own covariate history.

The other keywords are passed to [`bart`](@ref) (`ntrees` defaults to 50
for binary outcomes). `retain` must keep `:trees`.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> times = [1.0, 2.0, 2.0, 3.0, 4.0, 4.0, 5.0, 6.0, 6.0, 7.0];

julia> status = [1, 1, 0, 1, 1, 0, 1, 1, 0, 1];

julia> fit = bart_survival(times, status; ntrees = 10, nburn = 50, nsave = 50, seed = 1);

julia> S = survival_function(fit);

julia> size(S), all(diff(vec(S)) .<= 0)
((1, 7), true)
```
"""
function bart_survival(
        times, status, X = nothing; outcome::_BinaryOutcome = ProbitOutcome(),
        K = nothing, events = nothing, time_dependent = nothing, retain = :trees, kwargs...
    )
    _refuse_dart_omega(kwargs, "bart_survival")
    expansion = survival_expansion(
        times, status, X; K = K, events = events,
        time_dependent = time_dependent
    )
    _check_keeps_trees(retain, kwargs)
    fit = bart(expansion.X, expansion.y; outcome = outcome, retain = retain, kwargs...)
    pairs = _check_time_dependent(time_dependent, _covariates(X, length(times)))
    return SurvivalFit(fit, expansion.times, size(expansion.X, 2) - 1, pairs)
end

function _check_keeps_trees(retain, kwargs)
    retained = _check_retain(retain, get(kwargs, :probes, nothing))
    :trees in retained || throw(
        ArgumentError(
            "retain must keep :trees, which the survival functions need, got $(repr(retain))"
        )
    )
    return nothing
end

function Base.show(io::IO, fit::SurvivalFit)
    print(
        io, "SurvivalFit(", _link_name(fit.fit.model), ", ", length(fit.times),
        " grid times, ", size(fit.fit.data.bins, 1), " person-time rows)"
    )
    return nothing
end

# The draws of the discrete hazard at every grid time for every row of Xnew,
# nsave × nchains × nrows × K.
function _hazard_draws(
        fit::BARTFit, grid::Vector{Float64}, Xnew, p::Int,
        pairs::Vector{Pair{Int, Int}} = Pair{Int, Int}[]
    )
    covariates = Xnew === nothing ? zeros(1, 0) : Matrix{Float64}(Xnew)
    size(covariates, 2) == p || throw(
        ArgumentError(
            "Xnew must have the $p covariate columns of the training data (time excluded), got " *
                "$(size(covariates, 2))"
        )
    )
    nrows = size(covariates, 1)
    K = length(grid)
    probability = predict(fit, _grid_design(grid, covariates, pairs); draws = true)
    nsave, nchains, _ = size(probability)
    out = Array{Float64, 4}(undef, nsave, nchains, nrows, K)
    for h in 1:nrows, j in 1:K, c in 1:nchains, d in 1:nsave
        out[d, c, h, j] = probability[d, c, (h - 1) * K + j]
    end
    return out
end

_posterior_mean4(draws::Array{Float64, 4}) =
    dropdims(sum(draws; dims = (1, 2)); dims = (1, 2)) ./ (size(draws, 1) * size(draws, 2))

"""
    survival_function(fit::SurvivalFit, Xnew = nothing; draws = false)

The survival function `S(t_j | x) = ∏_{l <= j} (1 - p(t_l, x))` at every grid
time `fit.times` for every row of `Xnew` (covariates without time; `nothing`
when the model has no covariates): the posterior mean, an `nrows × K`
matrix, or with `draws = true` the `nsave × nchains × nrows × K` draws, each
computed from one draw of the hazard. [`hazard_function`](@ref) gives the
discrete hazards `p(t_j, x)`.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> times = [1.0, 2.0, 2.0, 3.0, 4.0, 4.0, 5.0, 6.0, 6.0, 7.0];

julia> x = reshape([0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0], 10, 1);

julia> fit = bart_survival(times, ones(Int, 10), x; ntrees = 10, nburn = 50, nsave = 50,
           seed = 2);

julia> size(survival_function(fit, [0.0; 1.0;;]; draws = true))
(50, 1, 2, 7)
```
"""
function survival_function(fit::SurvivalFit, Xnew; draws::Bool = false)
    out = _hazard_draws(fit.fit, fit.times, Xnew, fit.p, fit.time_dependent)
    for h in axes(out, 3), c in axes(out, 2), d in axes(out, 1)
        s = 1.0
        for j in axes(out, 4)
            s *= 1 - out[d, c, h, j]
            out[d, c, h, j] = s
        end
    end
    return draws ? out : _posterior_mean4(out)
end

# A model without covariates.
survival_function(fit::SurvivalFit; draws::Bool = false) =
    survival_function(fit, nothing; draws = draws)

"""
    hazard_function(fit::SurvivalFit, Xnew = nothing; draws = false)

The discrete hazard `p(t_j, x) = F(o + f(t_j, x))`, the probability of an
event at grid time `t_j` given none before, for every row of `Xnew`; shapes
as in [`survival_function`](@ref).

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> fit = bart_survival([1.0, 2.0, 2.0, 3.0, 4.0, 5.0], [1, 1, 0, 1, 1, 1];
           ntrees = 5, nburn = 20, nsave = 20, seed = 3);

julia> h = hazard_function(fit);

julia> size(h), all(0 .< h .< 1)
((1, 5), true)
```
"""
function hazard_function(fit::SurvivalFit, Xnew = nothing; draws::Bool = false)
    out = _hazard_draws(fit.fit, fit.times, Xnew, fit.p, fit.time_dependent)
    return draws ? out : _posterior_mean4(out)
end

# ─── Competing risks ────────────────────────────────────────────────────────

"""
    CompetingRisksFit

The result of [`bart_competing_risks`](@ref): two binary [`BARTFit`](@ref)s,
`fit1` and `fit2`, whose meaning depends on `construction`:

- `:cause_specific`: the discrete cause-specific hazards of causes 1 and 2
  (`fit2` on the person-time rows without a cause-1 event);
- `:any_cause`: the any-cause discrete hazard (`fit1`) and the probability
  that an event is of cause 1, given an event at time `t` (`fit2`).

`times` is the grid, `p` and `p2` the numbers of covariates of the two
models. Use [`cumulative_incidence`](@ref).

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> fit = bart_competing_risks([1.0, 2.0, 2.0, 3.0, 4.0, 5.0], [1, 2, 0, 1, 2, 1];
           ntrees = 5, nburn = 10, nsave = 10, seed = 1);

julia> fit.construction, size(fit.fit2.data.bins, 1)   # 17 person-time rows, 3 cause-1 events
(:cause_specific, 14)
```
"""
struct CompetingRisksFit{F1 <: BARTFit, F2 <: BARTFit}
    # The two fits may differ in type: each model's design has its own
    # cutpoint count and therefore its own bin type.
    construction::Symbol
    fit1::F1
    fit2::F2
    times::Vector{Float64}
    p::Int
    p2::Int
    seed::UInt64
end

const _CRISK_CONSTRUCTIONS = (:cause_specific, :any_cause)

"""
    bart_competing_risks(times, status, X = nothing; X2 = X,
                         construction = :cause_specific, outcome = ProbitOutcome(),
                         K = nothing, seed = nothing, rng = nothing, kwargs...)
        -> CompetingRisksFit

Fit a discrete-time model of two competing risks. `status` is 0 (censored),
1 or 2 (the cause). `X` are the covariates of the first model and `X2` those
of the second.

- `construction = :cause_specific` (R BART's `crisk.bart`): cause 1 is the
  survival expansion with status `1{status = 1}`; cause 2 is the expansion
  with status `1{status = 2}` and covariates `X2`, restricted to the
  person-time rows with no cause-1 event. The two hazards `p1`, `p2` have
  independent priors and the likelihood factorizes, so two independent fits
  sample the posterior exactly.
- `construction = :any_cause` (`crisk2.bart`): the any-cause hazard
  `p = F(o1 + f1(t, x))` on the survival expansion with status
  `1{status > 0}`, and the cause probability `π = F(o2 + f2(t, x2))` fitted
  to one row per subject with an event, at its event time, with outcome
  `1{status = 1}`.

`K` coarsens the grid as in [`survival_expansion`](@ref). Both models get
the remaining keywords of [`bart`](@ref); `seed` (or `rng`) determines both,
model `j` using a seed derived from `(seed, j)`.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> times = [1.0, 2.0, 2.0, 3.0, 4.0, 4.0, 5.0, 6.0, 6.0, 7.0, 7.0, 8.0];

julia> status = [1, 2, 0, 1, 2, 1, 0, 2, 1, 1, 2, 0];

julia> fit = bart_competing_risks(times, status; ntrees = 5, nburn = 30, nsave = 30,
           seed = 4);

julia> r = cumulative_incidence(fit);

julia> all(r.survival .+ r.cif1 .+ r.cif2 .≈ 1)
true
```
"""
function bart_competing_risks(
        times, status, X = nothing; X2 = X,
        construction = :cause_specific, outcome::_BinaryOutcome = ProbitOutcome(), K = nothing,
        seed = nothing, rng = nothing, retain = :trees, kwargs...
    )
    _refuse_dart_omega(kwargs, "bart_competing_risks")
    construction in _CRISK_CONSTRUCTIONS || throw(
        ArgumentError(
            "construction must be one of $(_list_options(_CRISK_CONSTRUCTIONS)), got " *
                "$(repr(construction))"
        )
    )
    t = _check_times("times", times)
    n = length(t)
    codes = _check_status(status, n, (0, 1, 2))
    covariates = _covariates(X, n)
    covariates2 = _covariates(X2, n, "X2")
    _check_keeps_trees(retain, kwargs)
    grid, mapped, mapped_status = _survival_grid(t, codes; K = K)
    realized = _resolve_seed(seed, rng)
    if construction === :cause_specific
        first = _expand(grid, mapped, mapped_status .== 1, covariates)
        second = _expand(grid, mapped, mapped_status .== 2, covariates2)
        keep = findall(==(0), first.y)
        fit1 = bart(
            first.X, first.y; outcome = outcome, retain = retain,
            seed = _component_seed(realized, 1), kwargs...
        )
        fit2 = bart(
            second.X[keep, :], second.y[keep]; outcome = outcome, retain = retain,
            seed = _component_seed(realized, 2), kwargs...
        )
    else
        first = _expand(grid, mapped, mapped_status .> 0, covariates)
        events = findall(>(0), mapped_status)
        cause_design = hcat(mapped[events], covariates2[events, :])
        cause = Int.(mapped_status[events] .== 1)
        fit1 = bart(
            first.X, first.y; outcome = outcome, retain = retain,
            seed = _component_seed(realized, 1), kwargs...
        )
        fit2 = bart(
            cause_design, cause; outcome = outcome, retain = retain,
            seed = _component_seed(realized, 2), kwargs...
        )
    end
    return CompetingRisksFit(
        construction, fit1, fit2, grid, size(covariates, 2),
        size(covariates2, 2), realized
    )
end

function Base.show(io::IO, fit::CompetingRisksFit)
    print(
        io, "CompetingRisksFit(", fit.construction, ", ", _link_name(fit.fit1.model), ", ",
        length(fit.times), " grid times)"
    )
    return nothing
end

"""
    cumulative_incidence(fit::CompetingRisksFit, Xnew = nothing; X2new = Xnew,
                         draws = false) -> (; survival, cif1, cif2)

The survival function and the two cumulative incidence functions at every
grid time for every row of `Xnew` (covariates of the first model) and
`X2new` (of the second), with `S(t_0) = 1`:

- `:cause_specific`: `S(t_j) = ∏_{l<=j} (1 - p1_l)(1 - p2_l)`,
  `F1(t_j) = Σ_{l<=j} S(t_{l-1}) p1_l`,
  `F2(t_j) = Σ_{l<=j} S(t_{l-1}) (1 - p1_l) p2_l`;
- `:any_cause`: `S(t_j) = ∏_{l<=j} (1 - p_l)`,
  `F1(t_j) = Σ_{l<=j} S(t_{l-1}) p_l π_l`,
  `F2(t_j) = Σ_{l<=j} S(t_{l-1}) p_l (1 - π_l)`.

Each is the posterior mean (`nrows × K`) or, with `draws = true`, the
`nsave × nchains × nrows × K` draws; draw `d` combines draw `d` of both
models. `S + F1 + F2 = 1` holds draw by draw.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> times = [1.0, 2.0, 2.0, 3.0, 4.0, 4.0, 5.0, 6.0, 6.0, 7.0, 7.0, 8.0];

julia> status = [1, 2, 0, 1, 2, 1, 0, 2, 1, 1, 2, 0];

julia> fit = bart_competing_risks(times, status; construction = :any_cause, ntrees = 5,
           nburn = 30, nsave = 30, seed = 5);

julia> size(cumulative_incidence(fit; draws = true).cif1)
(30, 1, 1, 8)
```
"""
function cumulative_incidence(
        fit::CompetingRisksFit, Xnew = nothing; X2new = Xnew,
        draws::Bool = false
    )
    first = _hazard_draws(fit.fit1, fit.times, Xnew, fit.p)
    second = _hazard_draws(fit.fit2, fit.times, X2new, fit.p2)
    size(first) == size(second) || throw(
        ArgumentError(
            "the two models need the same draws and rows, got $(size(first)) and $(size(second))"
        )
    )
    survival = similar(first)
    cif1 = similar(first)
    cif2 = similar(first)
    specific = fit.construction === :cause_specific
    for h in axes(first, 3), c in axes(first, 2), d in axes(first, 1)
        s = 1.0
        a = 0.0
        b = 0.0
        for j in axes(first, 4)
            p1 = first[d, c, h, j]
            p2 = second[d, c, h, j]
            if specific
                a += s * p1
                b += s * (1 - p1) * p2
                s *= (1 - p1) * (1 - p2)
            else
                a += s * p1 * p2
                b += s * p1 * (1 - p2)
                s *= 1 - p1
            end
            survival[d, c, h, j] = s
            cif1[d, c, h, j] = a
            cif2[d, c, h, j] = b
        end
    end
    draws && return (survival = survival, cif1 = cif1, cif2 = cif2)
    return (
        survival = _posterior_mean4(survival), cif1 = _posterior_mean4(cif1),
        cif2 = _posterior_mean4(cif2),
    )
end

# ─── Recurrent events ───────────────────────────────────────────────────────

const _SOJOURN = (:since_event_end, :since_event_start)

function _check_recurrent(times, delta, tstop)
    (times isa AbstractMatrix && delta isa AbstractMatrix) || throw(
        ArgumentError(
            "times and delta must be matrices with one row per subject, got $(typeof(times)) " *
                "and $(typeof(delta))"
        )
    )
    size(times) == size(delta) || throw(
        ArgumentError(
            "times and delta must have the same size, got $(size(times)) and $(size(delta))"
        )
    )
    tstop === nothing || size(tstop) == size(times) || throw(
        ArgumentError(
            "tstop must have the size of times $(size(times)), got $(size(tstop))"
        )
    )
    N, J = size(times)
    records = Vector{Vector{NTuple{3, Float64}}}(undef, N)
    for i in 1:N
        list = NTuple{3, Float64}[]
        for k in 1:J
            t = times[i, k]
            (t === missing || (t isa AbstractFloat && isnan(t))) && continue
            (t isa Real && isfinite(t) && t > 0) || throw(
                ArgumentError(
                    "times must be positive and finite or missing, got $(repr(t)) at ($i, $k)"
                )
            )
            d = delta[i, k]
            (d isa Real && !ismissing(d) && d in (0, 1)) || throw(
                ArgumentError(
                    "delta must be 0 or 1 where a time is recorded, got $(repr(d)) at ($i, $k)"
                )
            )
            stop = tstop === nothing ? 0.0 : Float64(tstop[i, k])
            (stop == 0 || stop >= t) || throw(
                ArgumentError(
                    "tstop must be 0 (no duration) or at least the event time, got $stop at " *
                        "($i, $k) for time $t"
                )
            )
            push!(list, (Float64(t), Float64(d), stop))
        end
        isempty(list) && throw(ArgumentError("subject $i has no recorded time"))
        sort!(list)
        records[i] = list
    end
    return records
end

"""
    recurrent_expansion(times, delta, X = nothing; tstop = nothing,
                        sojourn = :since_event_end)
        -> (; times, y, X, subject, test)

Expand recurrent-event data into person-time rows. `times` and `delta` are
`N × J` matrices: the recorded times of each subject (missing or `NaN` where
there are fewer) and 1 for an event, 0 otherwise; each subject's follow-up
ends at its largest recorded time. The grid `times` is the sorted distinct
recorded times (and nonzero `tstop`). Subject `i` has a row at every grid
time `t_j` up to its follow-up, with outcome 1 if it has an event recorded at
`t_j`, and predictors `(t_j, v, N, X[i, :])`: `N` the number of its events
at grid times before `t_j` and `v` the time since the last of them (`t_j`
if none).

With `tstop` (the end of each event, 0 for none) the rows at times inside
an event, `(start, end]`, are removed from the risk set. `sojourn` decides
what `v` measures from: the end of the last event (`:since_event_end`, the
model of Sparapani et al.) or its recorded start (`:since_event_start`, what
R BART's `recur.pre.bart` computes); the two agree without `tstop`.

`test` is the prediction design of the training subjects: every subject at
every grid time, its `N` and `v` carried forward past its follow-up.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> times = [3.0 8.0 9.0; 3.0 4.0 NaN];

julia> delta = [1 1 0; 0 1 0];

julia> e = recurrent_expansion(times, delta);

julia> e.times, e.y, e.X[:, 2], e.X[:, 3]
([3.0, 4.0, 8.0, 9.0], [1, 0, 1, 0, 0, 1], [3.0, 1.0, 5.0, 1.0, 3.0, 4.0], [0.0, 1.0, 1.0, 2.0, 0.0, 0.0])
```
"""
function recurrent_expansion(
        times, delta, X = nothing; tstop = nothing,
        sojourn = :since_event_end
    )
    sojourn in _SOJOURN || throw(
        ArgumentError(
            "sojourn must be one of $(_list_options(_SOJOURN)), got $(repr(sojourn))"
        )
    )
    records = _check_recurrent(times, delta, tstop)
    N = length(records)
    covariates = _covariates(X, N)
    p = size(covariates, 2)
    grid_values = Float64[]
    for list in records, (t, _, stop) in list
        push!(grid_values, t)
        stop > 0 && push!(grid_values, stop)
    end
    grid = sort!(unique!(grid_values))
    K = length(grid)
    y = Int[]
    subject = Int[]
    rows = Vector{Float64}[]
    test = Matrix{Float64}(undef, N * K, p + 3)
    for i in 1:N
        list = records[i]
        follow = maximum(first(record) for record in list)
        for j in 1:K
            tj = grid[j]
            count = 0
            since = 0.0
            for (t, d, stop) in list
                (d == 1 && t < tj) || continue
                count += 1
                reference = sojourn === :since_event_end && stop > 0 ? min(stop, tj) : t
                since = max(since, reference)
            end
            v = tj - since
            r = (i - 1) * K + j
            test[r, 1] = tj
            test[r, 2] = v
            test[r, 3] = count
            for c in 1:p
                test[r, 3 + c] = covariates[i, c]
            end
            tj <= follow || continue
            any(t < tj <= stop for (t, _, stop) in list if stop > 0) && continue
            push!(y, Int(any(t == tj && d == 1 for (t, d, _) in list)))
            push!(subject, i)
            push!(rows, test[r, :])
        end
    end
    design = isempty(rows) ? zeros(0, p + 3) : permutedims(reduce(hcat, rows))
    return (times = grid, y = y, X = design, subject = subject, test = test)
end

"""
    RecurrentFit

The result of [`bart_recurrent`](@ref): the binary [`BARTFit`](@ref) on
person-time rows (`fit`), the grid (`times`), the prediction design of the
training subjects (`test`) and the sojourn convention. Use
[`cumulative_intensity`](@ref).

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> fit = bart_recurrent([1.0 3.0; 2.0 4.0], [1 0; 1 0]; ntrees = 5, nburn = 10,
           nsave = 10, seed = 1);

julia> fit.times, size(fit.test)
([1.0, 2.0, 3.0, 4.0], (8, 3))
```
"""
struct RecurrentFit{F <: BARTFit}
    fit::F
    times::Vector{Float64}
    test::Matrix{Float64}
    sojourn::Symbol
end

"""
    bart_recurrent(times, delta, X = nothing; tstop = nothing, sojourn = :since_event_end,
                   outcome = ProbitOutcome(), kwargs...) -> RecurrentFit

Fit the discrete-time recurrent-event model of R BART's `recur.bart` to the
rows of [`recurrent_expansion`](@ref): `p_ij = F(o + f(t_j, v_ij, N_ij, x_i))`
is the probability of an event at grid time `t_j`. The other keywords are
passed to [`bart`](@ref).

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> times = [1.0 3.0 6.0; 2.0 5.0 NaN; 2.0 4.0 7.0; 1.0 6.0 NaN];

julia> delta = [1 1 0; 1 0 0; 1 1 0; 1 0 0];

julia> fit = bart_recurrent(times, delta; ntrees = 5, nburn = 20, nsave = 20, seed = 6);

julia> r = cumulative_intensity(fit);

julia> size(r.cumulative), all(diff(r.cumulative; dims = 2) .>= 0)
((4, 7), true)
```
"""
function bart_recurrent(
        times, delta, X = nothing; tstop = nothing,
        sojourn = :since_event_end, outcome::_BinaryOutcome = ProbitOutcome(), retain = :trees,
        kwargs...
    )
    _refuse_dart_omega(kwargs, "bart_recurrent")
    expansion = recurrent_expansion(times, delta, X; tstop = tstop, sojourn = sojourn)
    _check_keeps_trees(retain, kwargs)
    fit = bart(expansion.X, expansion.y; outcome = outcome, retain = retain, kwargs...)
    return RecurrentFit(fit, expansion.times, expansion.test, sojourn)
end

function Base.show(io::IO, fit::RecurrentFit)
    print(
        io, "RecurrentFit(", _link_name(fit.fit.model), ", ", length(fit.times),
        " grid times, ", size(fit.fit.data.bins, 1), " person-time rows)"
    )
    return nothing
end

"""
    cumulative_intensity(fit::RecurrentFit, design = fit.test; draws = false)
        -> (; probability, intensity, cumulative)

For a design of consecutive blocks of `K` rows, each block one subject at
every grid time in order (columns `t, v, N` and the covariates, as the
`test` design of [`recurrent_expansion`](@ref)), the event probability
`p_j`, the intensity `p_j / (t_j - t_{j-1})` (`t_0 = 0`) and the cumulative
intensity `Σ_{l<=j} p_l`, as `nblocks × K` posterior means or, with
`draws = true`, `nsave × nchains × nblocks × K` draws.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> times = [1.0 3.0 6.0; 2.0 5.0 NaN; 2.0 4.0 7.0; 1.0 6.0 NaN];

julia> fit = bart_recurrent(times, [1 1 0; 1 0 0; 1 1 0; 1 0 0]; ntrees = 5, nburn = 20,
           nsave = 20, seed = 7);

julia> r = cumulative_intensity(fit; draws = true);

julia> r.cumulative[:, :, :, end] ≈ dropdims(sum(r.probability; dims = 4); dims = 4)
true
```
"""
function cumulative_intensity(fit::RecurrentFit, design = fit.test; draws::Bool = false)
    K = length(fit.times)
    matrix = Matrix{Float64}(design)
    size(matrix, 1) % K == 0 || throw(
        ArgumentError(
            "the design must hold whole blocks of $K rows, got $(size(matrix, 1)) rows"
        )
    )
    nblocks = size(matrix, 1) ÷ K
    for b in 1:nblocks
        view(matrix, ((b - 1) * K + 1):(b * K), 1) == fit.times || throw(
            ArgumentError(
                "block $b of the design does not run over the grid times in order"
            )
        )
    end
    p = predict(fit.fit, matrix; draws = true)
    nsave, nchains, _ = size(p)
    probability = Array{Float64, 4}(undef, nsave, nchains, nblocks, K)
    intensity = similar(probability)
    cumulative = similar(probability)
    for b in 1:nblocks, c in 1:nchains, d in 1:nsave
        total = 0.0
        for j in 1:K
            value = Float64(p[d, c, (b - 1) * K + j])
            width = fit.times[j] - (j == 1 ? 0.0 : fit.times[j - 1])
            total += value
            probability[d, c, b, j] = value
            intensity[d, c, b, j] = value / width
            cumulative[d, c, b, j] = total
        end
    end
    draws && return (probability = probability, intensity = intensity, cumulative = cumulative)
    return (
        probability = _posterior_mean4(probability), intensity = _posterior_mean4(intensity),
        cumulative = _posterior_mean4(cumulative),
    )
end

# ─── Accelerated failure time ───────────────────────────────────────────────

"""
    AFTFit

The result of [`bart_aft`](@ref): a Gaussian [`BARTFit`](@ref) of the log
time (`fit`; its `y` holds the observed log times, a lower bound for a
censored row, and its draws are of `o + f(x)`), the times and statuses, the
offset `o`, the survival grid (`grid`) and a fingerprint of the censored
model (`model_fingerprint`: the Gaussian model's fingerprint combined with a
digest of the statuses).

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> x = collect(0.05:0.05:1.0);

julia> fit = bart_aft(exp.(x), [isodd(i) ? 1 : 0 for i in 1:20], reshape(x, 20, 1);
           ntrees = 5, nburn = 10, nsave = 10, seed = 1);

julia> fit.offset ≈ sum(x) / 20, count(==(0), fit.status)
(true, 10)
```
"""
struct AFTFit{F <: BARTFit}
    fit::F
    times::Vector{Float64}
    status::Vector{Int}
    offset::Float64
    grid::Vector{Float64}
    model_fingerprint::String
end

"""
    bart_aft(times, status, X; offset = nothing, K = 100, weights = nothing,
             nburn = 100, nsave = 1000, nthin = 1, nchains = 1, seed = nothing,
             rng = nothing, tau_numerator = nothing, kwargs...) -> AFTFit

Fit the accelerated failure time model of R BART's `abart` with right
censoring:

```math
\\log T_i = o + f(x_i) + w_i \\sigma \\varepsilon_i, \\qquad
\\varepsilon_i \\sim N(0, 1),
```

where `status = 1` observes `log T_i = log times[i]` and `status = 0` only
`log T_i > log times[i]`. `o` is `offset`, by default the mean log time over
all subjects; `w` are known standard-deviation multipliers (`weights`, all
one by default), not frequency weights: the conditional of `σ²` counts each
subject once whatever its weight. The prior is the Gaussian model's of [`bart`](@ref) on the
log times centred at `o` and scaled by their range (the leaf standard
deviation is `range / (2 k sqrt(ntrees))`), with `sigest` estimated by least
squares treating censored times as observed unless supplied. With
`tau_numerator` (R BART's `tau.num`) the leaf standard deviation is
`tau_numerator / (k sqrt(ntrees))` in log-time units instead: the log times
are then scaled by `2 tau_numerator`, which leaves the noise prior (calibrated
from `sigest` in log-time units) unchanged.

Each sweep updates the trees given the completed log times, then `σ²` from
its full conditional given them, then each censored log time from its
normal conditional truncated below at the censoring value. This samples the
censored-data posterior; R BART's `abart` instead uses the censoring values
for `σ²` (recorded in its specification), which the package does not copy.

The grid for [`survival_function`](@ref survival_function(::AFTFit, ::Any))
is the sorted distinct times if there are at most `min(n, K)`, otherwise
their type-7 quantiles at `1/K', ..., K'/K'` with `K' = min(n, K)`.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> x = collect(0.05:0.05:2.0);

julia> times = exp.(0.5 .* x .+ 0.1 .* sin.(7 .* x));

julia> status = [isodd(i) ? 1 : 0 for i in 1:40];

julia> fit = bart_aft(times, status, reshape(x, 40, 1); ntrees = 10, nburn = 50,
           nsave = 50, seed = 1);

julia> size(survival_function(fit, [0.5; 1.5;;]))
(2, 40)

julia> wide = bart_aft(times, status, reshape(x, 40, 1); ntrees = 10, nburn = 50,
           nsave = 50, seed = 1, tau_numerator = 1.5);

julia> wide.fit.data.transform.scale    # 2 tau_numerator: leaf sd 1.5 / (k sqrt(10))
3.0
```
"""
function bart_aft(
        times, status, X; offset = nothing, K = 100, weights = nothing,
        nburn = 100, nsave = 1000, nthin = 1, nchains = 1, seed = nothing, rng = nothing,
        sigest = nothing, k = 2.0, tau_numerator = nothing, retain = :trees, kwargs...
    )
    _refuse_dart_omega(kwargs, "bart_aft")
    for key in keys(kwargs)
        key in (
            :outcome, :response_transform, :weight_convention, :probes, :prior_only,
            :labels, :chain,
        ) && throw(
            ArgumentError(
                "$key is not an option of bart_aft, got $key = $(repr(kwargs[key]))"
            )
        )
    end
    t = _check_times("times", times)
    n = length(t)
    codes = _check_status(status, n, (0, 1))
    covariates = _covariates(X, n)
    y = log.(t)
    o = offset === nothing ? sum(y) / n : _check_finite("offset", offset)
    range = maximum(y) - minimum(y)
    range > 0 || throw(ArgumentError("the log times must not all be equal"))
    retained = _check_retain(retain, nothing)
    sigest_value, sigest_method = _resolve_sigest(covariates, y, sigest)
    # The leaf standard deviation is `scale / (2 k sqrt(ntrees))` in log-time
    # units: the range by default, and `2 tau_numerator` for R BART's
    # `tau.num`, which gives `tau_numerator / (k sqrt(ntrees))`
    # (design note specs/bart-r-survival, "Accelerated failure time",
    # "Priors"; superset gap 27).
    scale = tau_numerator === nothing ? range :
        2 * _check_positive("tau_numerator", tau_numerator)
    transform = ResponseTransform{Float64}(o, scale)
    realized_seed = _resolve_seed(seed, rng)
    sampler_keywords = (;
        response_transform = transform, k = k, sigest = sigest_value,
        weights = weights, weight_convention = :sd_multiplier, kwargs...,
    )
    samplers = [
        BARTSampler(
            covariates, y; seed = realized_seed, chain = chain,
            sampler_keywords...
        ) for chain in 1:_check_integer("nchains", nchains; min = 1)
    ]
    first_sampler = samplers[1]
    data = first_sampler.data
    model = first_sampler.model
    transition = TransitionConfig(;
        seed = realized_seed,
        initial_sigma2 = Float64(first_sampler.sigma2),
        grow_weight = first_sampler.proposal.grow_weight,
        prune_weight = first_sampler.proposal.prune_weight,
        change_weight = first_sampler.proposal.change_weight,
        swap_weight = first_sampler.proposal.swap_weight, nburn = nburn, nsave = nsave,
        nthin = nthin, nchains = nchains, sparse_augment = _sparse_augment(model)
    )
    probe_bins = similar(data.bins, 0, size(data.bins, 2))
    output = _Output(data, model, transition.nsave, transition.nchains, retained, probe_bins, 0)
    multipliers = weights === nothing ? ones(n) : Float64.(first_sampler.raw_weights)
    censored = findall(==(0), codes)
    run_chain(chain) = _run_aft_chain!(
        output, samplers[chain], chain, transition, y,
        censored, multipliers
    )
    counts = if transition.nchains == 1 || Threads.nthreads() == 1
        [run_chain(chain) for chain in 1:transition.nchains]
    else
        tasks = [Threads.@spawn run_chain(chain) for chain in 1:transition.nchains]
        map(tasks) do task
            try
                fetch(task)
            catch err
                err isa TaskFailedException ? throw(err.task.exception) : rethrow()
            end
        end
    end
    output.keep_trees && foreach(_trim!, output.forests)
    ndraws = transition.nsave * transition.nchains
    fitted_mean, fitted_sd = _pooled_moments(
        data.transform, output.fit_sum,
        output.fit_sumsq, ndraws
    )
    move_totals = NamedTuple{_MOVE_COUNT_NAMES}(
        ntuple(
            index -> [counts[chain][index] for chain in eachindex(counts)],
            length(_MOVE_COUNT_NAMES)
        )
    )
    fit = BARTFit{Float64, eltype(data.bins), typeof(model)}(
        model, transition,
        model_fingerprint(model), transition_fingerprint(transition), data, copy(y),
        sigest_value, sigest_method, retained, output.sigma, fitted_mean, fitted_sd,
        output.keep_fitted ? output.fitted_draws : nothing, nothing, nothing, nothing,
        nothing, output.keep_trees ? output.forests : nothing, output.nleaves,
        output.depth_sum, output.varcounts, move_totals,
        [sampler.nsweeps for sampler in samplers], nothing, nothing,
        weights === nothing ? nothing : copy(first_sampler.raw_weights),
        first_sampler.weight_convention, nothing, nothing,
        isempty(output.leaf_variance) ? nothing : output.leaf_variance, nothing,
        # No final state (gap 12): the chain's state also holds the imputed
        # censored responses, so this inner fit cannot be resumed alone.
        nothing
    )
    grid = _aft_grid(t, K)
    digest = bytes2hex(
        sha256(
            string(
                "bart-aft-model/1;", fit.model_fingerprint, ";",
                join(codes, ',')
            )
        )
    )
    return AFTFit(fit, t, codes, o, grid, digest)
end

function _aft_grid(t::Vector{Float64}, K)
    count = min(length(t), _check_integer("K", K; min = 1))
    distinct = sort!(unique(t))
    length(distinct) <= count && return distinct
    sorted = sort(t)
    return unique!([_quantile_type7(sorted, j / count) for j in 1:count])
end

# One sweep of the censored model: trees and sigma^2 given the completed log
# times (sample!), then each censored log time from N(f_i, (w_i sigma)^2)
# truncated below at its censoring value, with the new sigma.
function _aft_sweep!(
        sampler::BARTSampler, y::Vector{Float64}, censored::Vector{Int},
        multipliers::Vector{Float64}, completed::Vector{Float64}
    )
    sample!(sampler, 1)
    isempty(censored) && return sampler
    _ensemble_fit!(sampler.scratch, sampler.trees)
    transform = sampler.data.transform
    sigma = sigma_to_original(transform, sqrt(sampler.sigma2))
    for i in censored
        mean = Float64(mean_to_original(transform, sampler.scratch[i]))
        sd = multipliers[i] * sigma
        completed[i] = mean + sd * _rand_normal_above(sampler.rng, (y[i] - mean) / sd)
        completed[i] = max(completed[i], y[i])
    end
    set_response!(sampler, completed)
    return sampler
end

function _run_aft_chain!(
        output::_Output, sampler::BARTSampler, chain::Int,
        transition::TransitionConfig, y::Vector{Float64}, censored::Vector{Int},
        multipliers::Vector{Float64}
    )
    completed = copy(y)
    for _ in 1:transition.nburn
        _aft_sweep!(sampler, y, censored, multipliers, completed)
    end
    before = move_counts(sampler)
    for draw in 1:transition.nsave
        for _ in 1:transition.nthin
            _aft_sweep!(sampler, y, censored, multipliers, completed)
        end
        _save_draw!(output, sampler, draw, chain)
    end
    after = move_counts(sampler)
    return map(-, after, before)
end

function Base.show(io::IO, fit::AFTFit)
    print(
        io, "AFTFit(", length(fit.times), " subjects, ", count(==(0), fit.status),
        " censored, ", fit.fit.model.ntrees, " trees)"
    )
    return nothing
end

"""
    survival_function(fit::AFTFit, Xnew; draws = false, times = fit.grid)

The survival function of the accelerated failure time model,
`S(t | x) = 1 - Φ((log t - (o + f(x))) / σ)`, at `times` for every row of
`Xnew`, from each retained draw of `o + f` and `σ` (the multipliers `w` do
not enter, as in R BART's output): the posterior mean, `nrows × length(times)`,
or with `draws = true` the `nsave × nchains × nrows × length(times)` draws.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> x = collect(0.05:0.05:2.0);

julia> fit = bart_aft(exp.(0.5 .* x), ones(Int, 40), reshape(x, 40, 1); ntrees = 10,
           nburn = 20, nsave = 20, seed = 2);

julia> S = survival_function(fit, [1.0;;]; times = [0.5, 1.0, 2.0, 4.0]);

julia> all(diff(vec(S)) .<= 0), S[1] > S[end]
(true, true)
```
"""
function survival_function(fit::AFTFit, Xnew; draws::Bool = false, times = fit.grid)
    grid = _check_times("times", times)
    mean = predict(fit.fit, Xnew; draws = true)
    sigma = fit.fit.sigma
    nsave, nchains, nrows = size(mean)
    out = Array{Float64, 4}(undef, nsave, nchains, nrows, length(grid))
    for j in eachindex(grid), h in 1:nrows, c in 1:nchains, d in 1:nsave
        z = (log(grid[j]) - Float64(mean[d, c, h])) / Float64(sigma[d, c])
        out[d, c, h, j] = erfc(z / sqrt(2.0)) / 2
    end
    return draws ? out : _posterior_mean4(out)
end
