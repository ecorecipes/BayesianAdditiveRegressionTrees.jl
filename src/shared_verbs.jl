# The fit-summarising verbs for every fit type (backlog gap 2 of the
# feature-superset audit, design note plan/open-items): partial dependence and
# individual conditional expectation curves, two-variable partial dependence
# (gap 17, dbarts' and BayesTree's `pd2bart`), split counts and inclusion,
# acceptance rates and convergence diagnostics.
#
# Own design; no reference engine's source was read. Partial dependence is
# the definition of Friedman (2001), "Greedy function approximation: a
# gradient boosting machine", Annals of Statistics 29(5), section 8.2: for a
# set S of input variables and values g, the average over the rows to
# average over (by default the training rows) of the prediction with the
# variables of S set to g and the others left at their row values,
#
#     PD_S(g) = (1/n) Σ_i f(g, x_{i,C}).
#
# With |S| = 2 it is evaluated on the product of the two grids. It is
# computed for each posterior draw of f (Chipman, George and McCulloch 2010,
# section 6.1), so the credible bands are those of the draws. The draws are
# those that `predict(fit, X; draws = true)` reports, so every method agrees
# with a loop over `predict` by construction; the fit types that `predict`
# from bins are given rows that bin exactly as the training rows did.
#
# The method for a `BARTFit` and one variable (src/summaries.jl) predates
# this file and routes the bins directly; it is kept unchanged.

# Every fit type, for the explicit refusals below.
const _AnyFit = Union{
    BARTFit, BasisFit, RandomEffectsFit, HeteroskedasticFit, CompositeFit,
    BCFFit, CloglogFit, MultinomialFit, SurvivalFit, CompetingRisksFit, RecurrentFit, AFTFit,
    FixedDepthFit, MultivariateFit, SoftFit, SoftVaryingFit, SoftPartialLinearFit, FlexFit, MIAFit,
    BMAFit, ParticleGibbsFit, LogLinearMultinomialFit, LogLinearCountFit,
}

const _TimeToEventFit = Union{SurvivalFit, CompetingRisksFit, RecurrentFit, AFTFit}

function _throw_verb_refused(verb::AbstractString, fit, reason::AbstractString)
    throw(ArgumentError("$verb is not defined for a $(nameof(typeof(fit))): $reason"))
end

# ─── Rows that bin exactly as the training rows ─────────────────────────────

# A matrix whose rows fall in the same bins as the training rows of `data`,
# on its own cutpoint grids: in column j a row in bin b (b cutpoints strictly
# below its value) gets the cutpoint c[b + 1], and a row above the last
# cutpoint the next float after it. `_bin_index` maps these values back to
# the same bins exactly (data.jl), so prediction at them reproduces the
# training rows' routing. A column without a cutpoint gets 0.
function _binned_rows(data::BARTData{T}) where {T}
    n, p = size(data.bins)
    X = Matrix{Float64}(undef, n, p)
    for j in 1:p
        c = data.cutpoints[j]
        K = length(c)
        for i in 1:n
            b = Int(data.bins[i, j])
            X[i, j] = K == 0 ? 0.0 : b < K ? Float64(c[b + 1]) : Float64(nextfloat(c[K]))
        end
    end
    return X
end

# ─── Design: the rows to average over and how to set a variable ─────────────

# `X` holds the rows: a numeric matrix in model columns (with `map`), a
# matrix of the raw predictors, or a column table. `rows` are the indices of
# these rows in the fit's training data (used by the fit types whose
# prediction needs another per-row input), or `nothing` for rows supplied by
# the caller.
struct _PDDesign
    X::Any
    map::Union{Nothing, PredictorMap}
    names::Vector{String}
    rows::Union{Nothing, Vector{Int}}
end

_nrows(d::_PDDesign) = d.X isa AbstractMatrix ? size(d.X, 1) : length(first(d.X))

function _select_rows(X, rows::Vector{Int})
    X isa AbstractMatrix && return X[rows, :]
    return map(column -> column[rows], X)
end

# The fit's own training rows, or `nothing` when it does not keep them.
_pd_training(
    fit::Union{
        BARTFit, FixedDepthFit, MultivariateFit, HeteroskedasticFit, CloglogFit,
        RandomEffectsFit, BasisFit, CompositeFit, LogLinearMultinomialFit, LogLinearCountFit,
    }
) =
    (_binned_rows(fit.data), fit.data.preprocessing)
# A particle-Gibbs fit with subset split rules keeps its training rows coded
# only (as a `FlexFit`, whose predictors it shares): the caller passes `X`.
_pd_training(fit::ParticleGibbsFit) = _pg_is_subset(fit) ? nothing :
    (_binned_rows(fit.ensemble.data), fit.ensemble.data.preprocessing)
_pd_training(fit::BCFFit) = (_binned_rows(fit.tau_data), fit.tau_data.preprocessing)
_pd_training(fit::MultinomialFit) =
    (_binned_rows(first(fit.fits).data), first(fit.fits).data.preprocessing)
_pd_training(fit::SoftFit) = (_soft_untransform(fit), nothing)
function _pd_training(fit::MIAFit)
    raw = _mia_training_raw(fit.design)
    p = size(raw, 2)
    X = Matrix{Union{Missing, Float64}}(undef, size(raw, 1), p)
    for j in 1:p, i in axes(X, 1)
        x = raw[i, j]
        X[i, j] = isnan(x) ? missing : x
    end
    return X, nothing
end
_pd_training(::Union{FlexFit, BMAFit}) = nothing

_pd_names(fit::SoftFit) = ["x$j" for j in eachindex(fit.maps)]
_pd_names(fit::MIAFit) = copy(fit.design.input_names)
_pd_names(fit::FlexFit) = copy(fit.names)
_pd_names(fit::BMAFit) = copy(fit.names)
_pd_names(fit::ParticleGibbsFit) = copy(fit.ensemble.prior.layout.names)

# Raw values that a soft-tree fit's column maps send to its stored
# (normalised) training rows: the map of an `:ecdf` column sends a training
# value to its rank over n, which `sorted[rank]` inverts exactly; a binary
# column holds 0 or 1 for its two values.
function _soft_untransform(fit::SoftFit)
    X = copy(fit.X)
    for (j, m) in enumerate(fit.maps), i in axes(X, 1)
        u = fit.X[i, j]
        X[i, j] = if m.kind === :ecdf
            m.sorted[clamp(round(Int, u * length(m.sorted)), 1, length(m.sorted))]
        elseif m.kind === :binary
            u == 0 ? m.sorted[1] : m.sorted[2]
        else
            u
        end
    end
    return X
end

# The fit types whose prediction needs per-row inputs besides the predictors
# (a basis, group labels, a treatment) take the training rows only.
_pd_takes_new_rows(::Union{BasisFit, RandomEffectsFit, BCFFit}) = false
_pd_takes_new_rows(fit::CompositeFit) = fit.basis === nothing && fit.effects === nothing
_pd_takes_new_rows(fit::ParticleGibbsFit) = !_pg_is_linear(fit)
_pd_takes_new_rows(fit) = true

function _pd_design(fit, X, rows)
    if X === nothing
        training = _pd_training(fit)
        training === nothing && throw(
            ArgumentError(
                "a $(nameof(typeof(fit))) does not keep its training predictors; pass the rows " *
                    "to average over as X (usually the training predictors)"
            )
        )
        Xt, map = training
        names = map === nothing ? _pd_names(fit) : [v.name for v in map.variables]
        selected = _check_rows(rows, size(Xt, 1))
        return _PDDesign(Xt[selected, :], map, names, selected)
    end
    _pd_takes_new_rows(fit) || throw(
        ArgumentError(
            "partial dependence of a $(nameof(typeof(fit))) averages over its training rows, " *
                "whose other inputs it keeps; X cannot be given (use rows to select training rows)"
        )
    )
    if fit isa BARTFit
        map = fit.data.preprocessing
        Xm = Matrix{Float64}(_model_matrix(fit.data, X))
        size(Xm, 2) == length(map.column_names) || throw(
            ArgumentError(
                "X must have the $(length(map.column_names)) model columns of the fit, got " *
                    "$(size(Xm, 2))"
            )
        )
        selected = _check_rows(rows, size(Xm, 1))
        return _PDDesign(Xm[selected, :], map, [v.name for v in map.variables], nothing)
    end
    training = _pd_training(fit)
    map = training === nothing ? nothing : training[2]
    if map !== nothing
        X isa AbstractMatrix || throw(
            ArgumentError(
                "X must be a matrix with the $(length(map.column_names)) columns of the training " *
                    "predictors, got $(typeof(X))"
            )
        )
        size(X, 2) == length(map.column_names) || throw(
            ArgumentError(
                "X must have the $(length(map.column_names)) columns of the training predictors, " *
                    "got $(size(X, 2))"
            )
        )
        selected = _check_rows(rows, size(X, 1))
        return _PDDesign(
            Matrix{Float64}(X[selected, :]), map,
            [v.name for v in map.variables], nothing
        )
    end
    names = _pd_names(fit)
    if X isa AbstractMatrix
        size(X, 2) == length(names) || throw(
            ArgumentError(
                "X must have the $(length(names)) predictors of the fit, got $(size(X, 2)) columns"
            )
        )
        selected = _check_rows(rows, size(X, 1))
        Xs = X[selected, :]
        Xs = any(ismissing, Xs) ? Matrix{Union{Missing, Float64}}(Xs) :
            (eltype(Xs) <: Real ? Matrix{Float64}(Xs) : Xs)
        return _PDDesign(Xs, nothing, names, nothing)
    end
    Tables.istable(X) || throw(
        ArgumentError(
            "X must be a matrix or a Tables.jl table, got $(typeof(X))"
        )
    )
    table = Tables.columntable(X)
    selected = _check_rows(rows, length(first(table)))
    return _PDDesign(
        _select_rows(table, selected), nothing, String.(collect(keys(table))),
        nothing
    )
end

# A variable of the design: its index, its name and its default grid.
function _pd_variable(design::_PDDesign, variable)
    if design.map !== nothing
        index, input = _input_variable(design.map, variable)
        return index, input.name, ngrid -> _default_grid(input, ngrid)
    end
    names = design.names
    index = if variable isa Integer && !(variable isa Bool)
        1 <= variable <= length(names) || throw(
            ArgumentError(
                "variable must be between 1 and $(length(names)), got $variable"
            )
        )
        Int(variable)
    elseif variable isa Union{AbstractString, Symbol}
        k = findfirst(==(String(variable)), names)
        k === nothing && throw(
            ArgumentError(
                "the fit has no input variable $(repr(String(variable))); its variables are " *
                    "$(repr(names))"
            )
        )
        k
    else
        throw(
            ArgumentError(
                "variable must be an index or a name of an input variable, got $(repr(variable))"
            )
        )
    end
    column = _design_column(design, index)
    return index, names[index], ngrid -> _plain_default_grid(column, ngrid)
end

_design_column(d::_PDDesign, j::Int) = d.X isa AbstractMatrix ? view(d.X, :, j) : d.X[j]

# Up to `ngrid` distinct percentiles of a numeric column (missing and NaN
# values left out), or the distinct values of any other column.
function _plain_default_grid(column, ngrid::Int)
    present = collect(skipmissing(column))
    if all(x -> x isa Real, present)
        sorted = sort!(filter(!isnan, Float64.(present)))
        isempty(sorted) && throw(
            ArgumentError(
                "the variable has no present value from which to form a grid; pass grid"
            )
        )
        quantiles = _percentiles(sorted)
        positions = unique(round.(Int, range(1, length(quantiles); length = ngrid)))
        return unique(quantiles[positions])
    end
    levels = unique(present)
    return try
        sort(levels)
    catch err
        err isa MethodError || rethrow()
        levels
    end
end

# A copy of the rows with variable `index` set to `value` in every row.
function _pd_set(design::_PDDesign, X, index::Int, value)
    n = _nrows(design)
    if design.map !== nothing
        input = design.map.variables[index]
        Y = copy(X)
        for j in input.columns, i in 1:n
            Y[i, j] = 0.0
        end
        input.indicator == 0 || (Y[:, input.indicator] .= 0.0)
        _encode_variable!(Y, design.map, input, fill(value, n))
        return Y
    end
    if X isa AbstractMatrix
        E = ismissing(value) ? Union{Missing, eltype(X)} : promote_type(eltype(X), typeof(value))
        Y = Matrix{E}(X)
        Y[:, index] .= Ref(value)
        return Y
    end
    name = Symbol(design.names[index])
    return merge(X, NamedTuple{(name,)}((fill(value, n),)))
end

# ─── Draws at a set of rows: (nsave, nchains, nrows, K) ─────────────────────

_draws4(a::AbstractArray{<:Real, 3}) = reshape(Float64.(a), size(a)..., 1)
_draws4(a::AbstractArray{<:Real, 4}) = Float64.(a)
_draws4(a::AbstractArray) = (a = Float64.(a); ndims(a) == 3 ? reshape(a, size(a)..., 1) : a)

# Draws in the units `predict(fit, X; draws = true)` reports. `rows` are the
# training rows of `X` (for the per-row inputs of a basis, random-effects or
# causal fit).
# A fit made with per-row offsets (superset gap 18) is summarised on its tree
# ensemble `c + s f(x)` alone, as the one-variable method on the training rows
# is: an offset is a known term of a row, not a function of the predictors.
function _pd_predict(fit::BARTFit{T}, X, rows) where {T}
    dest = Array{T, 3}(undef, fit.transition.nsave, fit.transition.nchains, size(X, 1))
    offset = fit.offset === nothing ? nothing : zeros(T, size(X, 1))
    return _draws4(_predict!(dest, fit, X; offset = offset))
end
_pd_predict(
    fit::Union{
        FixedDepthFit, MultivariateFit, HeteroskedasticFit, CloglogFit,
        MultinomialFit, SoftFit, MIAFit, LogLinearMultinomialFit,
    }, X, rows
) =
    _draws4(predict(fit, X; draws = true))
# A particle-Gibbs fit with linear leaves: its own basis at the training rows.
_pd_predict(fit::ParticleGibbsFit, X, rows) = _pg_is_linear(fit) ?
    _draws4(predict(fit, X, fit.ensemble.basis[rows, :]; draws = true)) :
    _draws4(predict(fit, X; draws = true))
# A count fit at exposure 1: an exposure is a known factor of a row, not a
# function of the predictors (as an offset of a `BARTFit` above).
_pd_predict(fit::LogLinearCountFit, X, rows) = _draws4(predict(fit, X; draws = true))
_pd_predict(fit::BasisFit, X, rows) =
    _draws4(predict(fit, X, fit.basis[rows, :]; draws = true))
# A composite fit: its own basis rows and groups at the training rows `rows`
# (`nothing` for the caller's rows of a fit that needs neither).
_pd_predict(fit::CompositeFit, X, rows) = _draws4(
    predict(
        fit, X;
        basis = fit.basis === nothing ? nothing : fit.basis[rows, :],
        groups = fit.effects === nothing ? nothing : fit.labels[fit.groups[rows]],
        rfx_basis = fit.effects === nothing ? nothing : fit.rfx_basis[rows, :], draws = true
    )
)
_pd_predict(fit::RandomEffectsFit, X, rows) =
    _draws4(
    predict(
        fit, X, fit.labels[fit.groups[rows]]; basis = fit.basis[rows, :],
        draws = true
    )
)
# The CATE, `tau(x)`, of a causal fit: its draws are `nrows × ndraws`, chain
# by chain.
function _pd_predict(fit::BCFFit, X, rows)
    # `X` has the treatment forest's columns (the propensity included when
    # that forest uses it, gap 3).
    # A treatment matrix (gap 3) gives one output per treatment column.
    values = _bcf_tau_draws(fit, bin_predictors(fit.tau_data, X))
    q = _bcf_q(fit)
    V = reshape(values, size(values, 1), q, :)
    out = Array{Float64, 4}(undef, fit.nsave, fit.nchains, size(V, 1), q)
    for a in 1:q, i in axes(V, 1), c in 1:fit.nchains, d in 1:fit.nsave
        out[d, c, i, a] = V[i, a, (c - 1) * fit.nsave + d]
    end
    return out
end
# BART-BMA has no draws: its one "draw" is the model-averaged point prediction.
function _pd_predict(fit::BMAFit, X, rows)
    values = predict(fit, X)
    return reshape(Float64.(values), 1, 1, length(values), 1)
end

# FlexFit takes its modifiers as the keyword `Z`, kept with the design.
struct _FlexPD
    fit::FlexFit
    Z::Any
end
_pd_predict(f::_FlexPD, X, rows) = _draws4(predict(f.fit, X; Z = f.Z, draws = true))

_has_draws(::BMAFit) = false
_has_draws(fit) = true

# ─── The computation ────────────────────────────────────────────────────────

function _summarise_draws(draws::Array{Float64}, tail::Float64)
    # draws: (S, C, cells...) -> mean, lower, upper of size (cells...)
    S, C = size(draws, 1), size(draws, 2)
    cells = size(draws)[3:end]
    mean = Array{Float64}(undef, cells)
    lower = Array{Float64}(undef, cells)
    upper = Array{Float64}(undef, cells)
    column = Vector{Float64}(undef, S * C)
    for (k, idx) in enumerate(CartesianIndices(cells))
        copyto!(column, vec(view(draws, :, :, idx)))
        mean[k] = sum(column) / length(column)
        sort!(column)
        lower[k] = _sorted_quantile(column, tail)
        upper[k] = _sorted_quantile(column, 1 - tail)
    end
    return mean, lower, upper
end

# Drop a trailing output dimension of length one.
_drop_k(a::Array{Float64}) = size(a, ndims(a)) == 1 ? dropdims(a; dims = ndims(a)) : a

function _check_grid(values, name)
    (values isa AbstractVector && !isempty(values)) || throw(
        ArgumentError(
            "grid must be a nonempty vector of values of $name, got $(repr(values))"
        )
    )
    return collect(values)
end

function _partial_dependence(
        target, fit, design::_PDDesign, variable; grid, ngrid, level,
        ice
    )
    index, name, default = _pd_variable(design, variable)
    ngrid_checked = _check_integer("ngrid", ngrid; min = 2)
    probability = _check_level(level)
    ice isa Bool || throw(ArgumentError("ice must be true or false, got $(repr(ice))"))
    values = _check_grid(grid === nothing ? default(ngrid_checked) : grid, name)
    G = length(values)
    n = _nrows(design)
    tail = (1 - probability) / 2
    draws = nothing
    ice_draws = nothing
    for g in 1:G
        D = _pd_predict(target, _pd_set(design, design.X, index, values[g]), design.rows)
        S, C, _, K = size(D)
        if draws === nothing
            draws = Array{Float64, 4}(undef, S, C, G, K)
            ice && (ice_draws = Array{Float64, 5}(undef, S, C, n, G, K))
        end
        for k in 1:K, c in 1:C, s in 1:S
            draws[s, c, g, k] = sum(view(D, s, c, :, k)) / n
        end
        ice && (ice_draws[:, :, :, g, :] .= D)
    end
    bands = _has_draws(fit)
    mean, lower, upper = _summarise_draws(draws, tail)
    result = (
        variable = name, grid = values, draws = bands ? _drop_k(draws) : nothing,
        mean = _drop_k(mean), lower = bands ? _drop_k(lower) : nothing,
        upper = bands ? _drop_k(upper) : nothing,
    )
    ice || return result
    ice_mean, ice_lower, ice_upper = _summarise_draws(ice_draws, tail)
    rows = design.rows === nothing ? collect(1:n) : design.rows
    return merge(
        result, (
            rows = rows, ice_mean = _drop_k(ice_mean),
            ice_lower = bands ? _drop_k(ice_lower) : nothing,
            ice_upper = bands ? _drop_k(ice_upper) : nothing,
        )
    )
end

function _partial_dependence2(
        target, fit, design::_PDDesign, variables; grid, ngrid, level,
        ice
    )
    (variables isa Tuple && length(variables) == 2) || throw(
        ArgumentError(
            "variables must be a tuple of two input variables, got $(repr(variables))"
        )
    )
    ice === false || throw(
        ArgumentError(
            "ice curves are offered for one variable only; got ice = $(repr(ice)) with the two " *
                "variables $(repr(variables))"
        )
    )
    index1, name1, default1 = _pd_variable(design, variables[1])
    index2, name2, default2 = _pd_variable(design, variables[2])
    index1 == index2 && throw(
        ArgumentError(
            "the two variables must differ, got $(repr(variables)) (both $(repr(name1)))"
        )
    )
    ngrid_checked = _check_integer("ngrid", ngrid; min = 2)
    probability = _check_level(level)
    grids = if grid === nothing
        (nothing, nothing)
    else
        (grid isa Tuple && length(grid) == 2) || throw(
            ArgumentError(
                "grid must be a tuple of two grids (or nothing in place of either), got " *
                    "$(repr(grid))"
            )
        )
        grid
    end
    values1 = _check_grid(grids[1] === nothing ? default1(ngrid_checked) : grids[1], name1)
    values2 = _check_grid(grids[2] === nothing ? default2(ngrid_checked) : grids[2], name2)
    G1, G2 = length(values1), length(values2)
    n = _nrows(design)
    draws = nothing
    for g1 in 1:G1
        X1 = _pd_set(design, design.X, index1, values1[g1])
        for g2 in 1:G2
            D = _pd_predict(target, _pd_set(design, X1, index2, values2[g2]), design.rows)
            S, C, _, K = size(D)
            draws === nothing && (draws = Array{Float64, 5}(undef, S, C, G1, G2, K))
            for k in 1:K, c in 1:C, s in 1:S
                draws[s, c, g1, g2, k] = sum(view(D, s, c, :, k)) / n
            end
        end
    end
    bands = _has_draws(fit)
    mean, lower, upper = _summarise_draws(draws, (1 - probability) / 2)
    return (
        variables = (name1, name2), grids = (values1, values2),
        draws = bands ? _drop_k(draws) : nothing, mean = _drop_k(mean),
        lower = bands ? _drop_k(lower) : nothing, upper = bands ? _drop_k(upper) : nothing,
    )
end

# The fit types with a generic method (every type with a prediction function
# except `BARTFit`, whose one-variable method is in summaries.jl).
const _PDFit = Union{
    BasisFit, RandomEffectsFit, HeteroskedasticFit, CompositeFit, BCFFit,
    CloglogFit, MultinomialFit, FixedDepthFit, MultivariateFit, SoftFit, MIAFit, BMAFit, ParticleGibbsFit,
    LogLinearMultinomialFit, LogLinearCountFit,
}

"""
    partial_dependence(fit, variable; grid = nothing, ngrid = 20, level = 0.95,
                       ice = false, rows = nothing, X = nothing)
    partial_dependence(fit, (variable1, variable2); grid = (nothing, nothing),
                       ngrid = 10, level = 0.95, rows = nothing, X = nothing)

Partial dependence for every fit type with a prediction function: the
average over rows of the regression function with one input variable (or
two) set to grid values and the other predictors left at their row values
(Friedman 2001), for each posterior draw, with equal-tailed credible bands
from the draws pooled over chains. The draws are those of
`predict(fit, X; draws = true)`: a regression function in the units of the
response, a probability for a probit or categorical model, and for a vector
outcome (a [`MultivariateFit`](@ref), [`CloglogFit`](@ref) or
[`MultinomialFit`](@ref)) one curve per output or category, in a trailing
dimension. The method for a [`BARTFit`](@ref) and one variable is documented
separately and gives the same numbers.

What is averaged, by fit type:

- [`BCFFit`](@ref): the conditional average treatment effect `tau(x)` of
  [`cate`](@ref), over the training rows.
- [`BasisFit`](@ref) and [`RandomEffectsFit`](@ref): the fitted mean, over
  the training rows with their own basis rows and groups.
- [`BMAFit`](@ref): the model-averaged point prediction of `predict`.
  BART-BMA has no posterior draws, so `draws`, `lower` and `upper` (and the
  ICE bands) are `nothing`.
- [`FlexFit`](@ref) and [`BMAFit`](@ref) do not keep their training
  predictors: pass the rows to average over as `X` (a `FlexFit` with
  modifiers takes their rows as `Z`).
- Every other fit: `predict` at the rows.

`rows` selects the rows to average over (indices into the training rows, or
into `X`); `X` replaces the training rows by the caller's rows, except for
the fit types whose prediction needs per-row inputs (`BasisFit`,
`RandomEffectsFit`, `BCFFit`). A variable is an index or a name of an input
variable (for a fit from a table, a factor is one variable). The default
grid is up to `ngrid` distinct training percentiles of a numeric variable,
and the levels of any other. The time-to-event fits refuse with an
`ArgumentError`: their regression function is defined on the person-time
expansion.

With one variable the result is that of the `BARTFit` method: `variable`,
`grid`, `draws` (`nsave × nchains × G`), `mean`, `lower`, `upper`, and with
`ice = true` `rows`, `ice_mean`, `ice_lower` and `ice_upper` (`nrows × G`),
with a trailing output dimension for a vector outcome. With two variables
(the two-variable partial dependence of dbarts' and BayesTree's `pd2bart`)
it is `variables`, `grids` (a pair of grids), `draws`
(`nsave × nchains × G1 × G2`), and `mean`, `lower` and `upper` (`G1 × G2`);
the cost is `G1 G2` predictions at every row, so the default `ngrid` is 10.
Values are `Float64`.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = hcat(collect(0.0:0.05:1.95), repeat([0.0, 1.0], 20));

julia> fit = bart_fixed_depth(X, X[:, 1] .+ X[:, 2]; max_depth = 2, ntrees = 5, nburn = 10,
           nsave = 10, seed = 3);

julia> pd = partial_dependence(fit, 1; grid = [0.5, 1.5]);

julia> X1 = copy(X); X1[:, 1] .= 0.5;

julia> pd.mean[1] ≈ sum(predict(fit, X1)) / 40
true

julia> pd2 = partial_dependence(fit, (1, 2); grid = ([0.5, 1.5], [0.0, 1.0]));

julia> size(pd2.draws), size(pd2.mean)
((10, 1, 2, 2), (2, 2))
```
"""
function partial_dependence(
        fit::_PDFit, variable; grid = nothing, ngrid = nothing,
        level = 0.95, ice = false, rows = nothing, X = nothing
    )
    design = _pd_design(fit, X, rows)
    if variable isa Tuple
        return _partial_dependence2(
            fit, fit, design, variable; grid = grid,
            ngrid = something(ngrid, 10), level = level, ice = ice
        )
    end
    return _partial_dependence(
        fit, fit, design, variable; grid = grid,
        ngrid = something(ngrid, 20), level = level, ice = ice
    )
end

function partial_dependence(
        fit::FlexFit, variable; grid = nothing, ngrid = nothing,
        level = 0.95, ice = false, rows = nothing, X = nothing, Z = nothing
    )
    design = _pd_design(fit, X, rows)
    Zrows = Z === nothing ? nothing : _flex_select_z(Z, rows)
    target = _FlexPD(fit, Zrows)
    if variable isa Tuple
        return _partial_dependence2(
            target, fit, design, variable; grid = grid,
            ngrid = something(ngrid, 10), level = level, ice = ice
        )
    end
    return _partial_dependence(
        target, fit, design, variable; grid = grid,
        ngrid = something(ngrid, 20), level = level, ice = ice
    )
end

function _flex_select_z(Z, rows)
    rows === nothing && return Z
    Z isa AbstractVector && return Z[rows]
    Z isa AbstractMatrix && return Z[rows, :]
    throw(
        ArgumentError(
            "with rows, Z must be a vector or a matrix of modifiers, got $(typeof(Z))"
        )
    )
end

# Two variables of a `BARTFit`, through the same generic computation.
function _bart_partial_dependence2(fit::BARTFit, variables; grid, ngrid, level, ice, rows, X)
    design = _pd_design(fit, X, rows)
    _forests(fit)
    return _partial_dependence2(
        fit, fit, design, variables; grid = grid,
        ngrid = something(ngrid, 10), level = level, ice = ice
    )
end

function _bart_partial_dependence_rows(
        fit::BARTFit, variable; grid, ngrid, level, ice, rows,
        X
    )
    design = _pd_design(fit, X, rows)
    _forests(fit)
    return _partial_dependence(
        fit, fit, design, variable; grid = grid,
        ngrid = something(ngrid, 20), level = level, ice = ice
    )
end

partial_dependence(fit::_TimeToEventFit, variable; kwargs...) = _throw_verb_refused(
    "partial_dependence", fit,
    "its regression function is that of a binary or Gaussian model on the person-time " *
        "expansion of the data, with time as a predictor; summarise it with its survival, " *
        "hazard or incidence functions over a grid of the predictors, or call " *
        "partial_dependence on the underlying BARTFit (field `fit`, or `fit1` and `fit2`) for " *
        "the latent function of the expanded design"
)

# ─── Split counts and inclusion ─────────────────────────────────────────────

# Rules of a heap-indexed fixed-depth tree: node `k` is internal when its
# cut is nonzero and its parent is internal (the root has no parent); a
# nonzero cut below a leaf is not part of the tree.
function _fd_varcounts(
        var::Array{Int32, 3}, cut::Array{Int32, 3}, nsave::Int, nchains::Int,
        p::Int
    )
    ninternal, ntrees, ndraws = size(cut)
    counts = zeros(Int, nsave, nchains, p)
    internal = falses(ninternal)
    for slot in 1:ndraws
        c, d = divrem(slot - 1, nsave)
        for t in 1:ntrees
            for k in 1:ninternal
                internal[k] = cut[k, t, slot] != 0 && (k == 1 || internal[k >> 1])
                internal[k] && (counts[d + 1, c + 1, var[k, t, slot]] += 1)
            end
        end
    end
    return counts
end

"""
    varcount(fit::Union{FixedDepthFit, MultivariateFit, ParticleGibbsFit, SoftFit,
                        FlexFit, LogLinearMultinomialFit,
                        LogLinearCountFit}) -> Array{Int,3}

The number of split rules in the ensemble that use each predictor at each
retained draw, `nsave × nchains × p`, as for a [`BARTFit`](@ref): the sum
over predictors is the number of internal nodes of the ensemble at that
draw (of all the outputs' trees together for a multivariate fit, whose
trees are shared). A fixed-depth tree is stored in heap order; a node counts
when it and all its ancestors split. For a [`SoftFit`](@ref) it is the number
of branches that split on each column, and for a [`FlexFit`](@ref) the
counts of all its ensembles (the intercept's and each modifier's) added
(`fit.varcounts` keeps them per ensemble). For a
[`LogLinearMultinomialFit`](@ref) the rules of every category's trees are
counted together, and for a [`LogLinearCountFit`](@ref) those of the mean's
trees and of the zero-inflation trees. The other fit types refuse with an `ArgumentError` that
says why.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = hcat(collect(0.0:0.05:1.95), ones(40));     # the second is constant

julia> fit = bart_fixed_depth(X, sin.(3 .* X[:, 1]); max_depth = 3, ntrees = 5,
           nburn = 10, nsave = 10, seed = 3);

julia> counts = varcount(fit);

julia> size(counts), sum(counts[:, :, 2])
((10, 1, 2), 0)
```
"""
varcount(fit::Union{FixedDepthFit, MultivariateFit}) =
    _fd_varcounts(fit.var, fit.cut, fit.nsave, fit.nchains, size(fit.data.bins, 2))

function varcount(fit::ParticleGibbsFit)
    _pg_is_subset(fit) && return _pgs_varcount(fit)
    nsave = length(fit.forests) ÷ fit.nchains
    counts = zeros(Int, nsave, fit.nchains, size(fit.ensemble.data.bins, 2))
    # Shared trees (several outputs): the outputs' copies of a tree have one
    # structure, counted once.
    ntrees = fit.separate_trees ? length(first(fit.forests)) : fit.ensemble.ntrees
    for (k, forest) in enumerate(fit.forests)
        c, d = divrem(k - 1, nsave)
        for tree in view(forest, 1:ntrees), node in internal_nodes(tree)
            counts[d + 1, c + 1, tree.variable[node]] += 1
        end
    end
    return counts
end

# A soft-tree fit counts the branches that split on each column; a FlexFit
# counts per ensemble (`nsave × nchains × p × ensembles`), summed here.
varcount(fit::SoftFit) = copy(fit.varcounts)
varcount(fit::FlexFit) = dropdims(sum(fit.varcounts; dims = 4); dims = 4)
varcount(fit::LogLinearMultinomialFit) = _llm_varcounts(fit)
varcount(fit::LogLinearCountFit) = _llc_varcounts(fit)

varcount(fit::_AnyFit) = _throw_verb_refused("varcount", fit, _varcount_reason(fit))

_varcount_reason(::BMAFit) =
    "BART-BMA averages over a window of models, not posterior draws; variable_inclusion " *
    "gives its weighted split counts"
_varcount_reason(::MIAFit) =
    "variable_inclusion(fit) gives the per-draw counts of an MIA fit (its `counts`)"
_varcount_reason(::_TimeToEventFit) =
    "call it on the underlying BARTFit (field `fit`, or `fit1` and `fit2`)"
_varcount_reason(::MultinomialFit) =
    "call it on each binary model in `fit.fits`"
_varcount_reason(fit) =
    "a $(nameof(typeof(fit))) does not record its split counts per draw (they are " *
    "computed by the BARTFit and fixed-depth samplers only)"

"""
    variable_inclusion(fit::Union{FixedDepthFit, MultivariateFit, ParticleGibbsFit,
                                  LogLinearMultinomialFit, LogLinearCountFit};
                       by = :variable)
        -> (; names, counts, proportions, inclusion_probability, mean_count,
              mean_proportion)

The split-count summaries of the method for a [`BARTFit`](@ref), formed from
[`varcount`](@ref) of the fit: counts per draw, proportions of the split
rules of each draw, the fraction of draws in which a variable is used, and
their means. `by = :column` reports the model columns; `by = :variable` maps
them to the input variables (for these fit types, which take a numeric
matrix, the two are the same).

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = hcat(collect(0.0:0.05:1.95), ones(40));

julia> fit = bart_fixed_depth(X, sin.(3 .* X[:, 1]); max_depth = 3, ntrees = 5,
           nburn = 10, nsave = 10, seed = 3);

julia> inclusion = variable_inclusion(fit);

julia> inclusion.names, inclusion.inclusion_probability[2]
(["x1", "x2"], 0.0)
```
"""
function variable_inclusion(
        fit::Union{
            FixedDepthFit, MultivariateFit, ParticleGibbsFit,
            LogLinearMultinomialFit, LogLinearCountFit,
        }; by = :variable
    )
    if fit isa ParticleGibbsFit && _pg_is_subset(fit)
        # Subset split rules: one model column per input variable.
        _check_choice("by", by, _INCLUSION_LEVELS)
        return _inclusion_summary(copy(fit.ensemble.prior.layout.names), varcount(fit))
    end
    data = fit isa ParticleGibbsFit ? fit.ensemble.data : fit.data
    return _variable_inclusion(varcount(fit), data, by)
end

variable_inclusion(fit::_AnyFit; kwargs...) =
    _throw_verb_refused("variable_inclusion", fit, _inclusion_reason(fit))

_inclusion_reason(::SoftFit) =
    "use posterior_inclusion_probabilities(fit), the soft-tree model's own summary"
_inclusion_reason(::FlexFit) = "a FlexFit keeps its counts per ensemble in `fit.varcounts`"
_inclusion_reason(::_TimeToEventFit) =
    "call it on the underlying BARTFit (field `fit`, or `fit1` and `fit2`)"
_inclusion_reason(::MultinomialFit) = "call it on each binary model in `fit.fits`"
_inclusion_reason(fit) =
    "a $(nameof(typeof(fit))) does not record its split counts per draw"

# ─── Acceptance rates ───────────────────────────────────────────────────────

"""
    acceptance_rates(fit::FixedDepthFit) -> (; grow, prune, overall)
    acceptance_rates(fit::MultivariateFit) -> (; grow, prune, overall)
    acceptance_rates(fit::ParticleGibbsFit) -> (; overall)
    acceptance_rates(fit::SoftFit) -> NamedTuple
    acceptance_rates(fit::FlexFit) -> (; grow, prune, overall)
    acceptance_rates(fit::LogLinearMultinomialFit) -> (; grow, prune, change, swap, overall)
    acceptance_rates(fit::LogLinearCountFit) -> (; grow, prune, change, swap, overall, kappa)

Metropolis-Hastings acceptance rates of the tree moves, accepted over
proposed (`NaN` where none was proposed):

- `FixedDepthFit`: grow and prune moves, one rate per chain over the sweeps
  after burn-in, as for a [`BARTFit`](@ref). A fit saved by a version of the
  package before this count was kept (fit format 3) has none, and asking is
  an error.
- `MultivariateFit`: grow and prune moves pooled over chains and over all
  sweeps, burn-in included (the counts the fit keeps).
- `ParticleGibbsFit`: particle Gibbs has no accept step; `overall` is the
  fraction of tree updates, over the saved sweeps and pooled over chains, in
  which the conditional sequential Monte Carlo step selected a new tree
  instead of keeping the reference tree (`1 - fit.kept_fraction`).
- `SoftFit`: one rate per Metropolis-Hastings step the sampler counts (the
  tree moves and the steps of its bandwidth and scale parameters), in
  alphabetical order, pooled over chains and all sweeps.
- `FlexFit`: grow and prune moves and `overall`, pooled over chains and all
  sweeps.
- `LogLinearMultinomialFit`: grow, prune, change and swap moves and
  `overall`, pooled over the categories' trees, chains and all sweeps.
- `LogLinearCountFit`: the same, pooled over the trees of the mean and of
  the zero inflation, and `kappa`, the dispersion step's rate over the
  sweeps after burn-in (`NaN` for the Poisson families).

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.0:0.05:1.95), 40, 1);

julia> fit = bart_fixed_depth(X, sin.(3 .* vec(X)); max_depth = 3, ntrees = 5,
           nburn = 10, nsave = 10, nchains = 2, seed = 3);

julia> rates = acceptance_rates(fit);

julia> keys(rates), length(rates.overall)
((:grow, :prune, :overall), 2)
```
"""
function acceptance_rates(fit::FixedDepthFit)
    fit.move_counts === nothing && throw(
        ArgumentError(
            "this FixedDepthFit was saved in fit format 3, which did not record move counts; " *
                "refit to obtain acceptance rates"
        )
    )
    return _acceptance(fit.move_counts)
end

acceptance_rates(fit::MultivariateFit) = _acceptance(
    (
        grow_proposed = fit.grow_proposed,
        grow_accepted = fit.grow_accepted, prune_proposed = fit.prune_proposed,
        prune_accepted = fit.prune_accepted,
    )
)

acceptance_rates(fit::ParticleGibbsFit) = (overall = 1 - fit.kept_fraction,)

function acceptance_rates(fit::SoftFit)
    moves = Tuple(sort!(collect(keys(fit.acceptance))))
    return NamedTuple{moves}(
        Tuple(
            _rate(fit.acceptance[m][2], fit.acceptance[m][1])
                for m in moves
        )
    )
end

acceptance_rates(fit::FlexFit) = _acceptance(fit.acceptance)

acceptance_rates(fit::LogLinearMultinomialFit) = _acceptance(fit.acceptance)

acceptance_rates(fit::LogLinearCountFit) = _llc_acceptance_rates(fit)

acceptance_rates(fit::_AnyFit) =
    _throw_verb_refused("acceptance_rates", fit, _acceptance_reason(fit))

_acceptance_reason(::BMAFit) =
    "BART-BMA searches for models greedily and has no Markov chain"
_acceptance_reason(::_TimeToEventFit) =
    "call it on the underlying BARTFit (field `fit`, or `fit1` and `fit2`)"
_acceptance_reason(::MultinomialFit) = "call it on each binary model in `fit.fits`"
_acceptance_reason(fit) =
    "a $(nameof(typeof(fit))) does not record the acceptance counts of its tree moves"

# ─── Scalar functionals for convergence diagnostics and Chains ──────────────

# The noise standard deviation draws of a fit (`nsave × nchains`), or nothing.
_sigma_draws(fit::Union{BasisFit, RandomEffectsFit, FixedDepthFit}) =
    Matrix{Float64}(fit.sigma)
_sigma_draws(fit::BCFFit) = fit.outcome === :probit ? nothing : Matrix{Float64}(fit.sigma)
_sigma_draws(fit::FlexFit) = fit.outcome === :gaussian && !_flex_heteroskedastic(fit) ?
    Matrix{Float64}(fit.sigma) : nothing
_sigma_draws(fit::CompositeFit) = fit.sigma === nothing ? nothing : Matrix{Float64}(fit.sigma)
_sigma_draws(fit::SoftFit) = fit.outcome === :gaussian ? Matrix{Float64}(fit.sigma) : nothing
_sigma_draws(fit::MIAFit) = fit.outcome === :gaussian ? Matrix{Float64}(fit.sigmas) : nothing
_sigma_draws(fit) = nothing

_run_shape(fit::MultinomialFit) =
    (first(fit.fits).transition.nsave, first(fit.fits).transition.nchains)
_run_shape(fit::FlexFit) = size(fit.sigma)
_run_shape(fit::ParticleGibbsFit) = (length(_pg_forests(fit)) ÷ fit.nchains, fit.nchains)
_run_shape(fit) = (fit.nsave, fit.nchains)

# Iteration numbers of the saved sweeps, when the fit records its thinning.
function _saved_iterations(fit)
    nsave, _ = _run_shape(fit)
    burn, thin = if fit isa MultinomialFit
        t = first(fit.fits).transition
        (t.nburn, t.nthin)
    elseif hasfield(typeof(fit), :nthin)
        (fit.nburn, fit.nthin)
    else
        return nothing
    end
    return collect(range(burn + thin; step = thin, length = nsave))
end

# The scalar functionals of a fit, each `nsave × nchains`: the noise standard
# deviation where there is one, and the mean over the training rows of each
# output of the regression function (`mean_f`, or `mean_f[k]`), as `predict`
# reports it; for a causal fit also the average treatment effect.
function _scalar_functionals(fit)
    out = Pair{String, Matrix{Float64}}[]
    s = _sigma_draws(fit)
    s === nothing || push!(out, "sigma" => s)
    training = _pd_training(fit)
    if fit isa ParticleGibbsFit && _pg_is_subset(fit)
        # Subset split rules: the draws at the training rows are kept.
        S, C = _run_shape(fit)
        n = size(fit.draws, 1)
        push!(out, "mean_f" => [sum(view(fit.draws, :, (c - 1) * S + s)) / n for s in 1:S, c in 1:C])
    elseif training !== nothing
        X, _ = training
        rows = collect(1:size(X, 1))
        D = fit isa BCFFit ?
            _draws4(_bcf_mean_draws(fit, _bcf_training_rows(fit)...)) :
            _pd_predict(fit, X, rows)
        S, C, n, K = size(D)
        for k in 1:K
            name = K == 1 ? "mean_f" : "mean_f[$k]"
            push!(out, name => [sum(view(D, s, c, :, k)) / n for s in 1:S, c in 1:C])
        end
    end
    # A sampled leaf scale (backlog gap 1): its standard deviation on the
    # transformed scale, as `leaf_scale` reports it.
    if fit isa Union{BasisFit, CompositeFit} && fit.leaf_variance !== nothing
        push!(out, "leaf_scale" => sqrt.(fit.leaf_variance))
    elseif fit isa BCFFit
        fit.mu_leaf_variance === nothing ||
            push!(out, "mu_leaf_scale" => sqrt.(fit.mu_leaf_variance))
        fit.tau_leaf_variance === nothing ||
            push!(out, "tau_leaf_scale" => sqrt.(fit.tau_leaf_variance))
        # Adaptive coding (backlog gap 22): the codings of the two arms.
        if fit.adaptive_coding
            push!(out, "b0" => copy(fit.b0))
            push!(out, "b1" => copy(fit.b1))
        end
        # Variances by arm (gap 22): the treated arm's noise scale.
        fit.arm_variances && push!(out, "sigma1" => copy(fit.sigma1))
        # The treatment intercept (gap 3), on the transformed scale.
        if fit.tau0 !== nothing
            q = size(fit.tau0, 1)
            for a in 1:q
                push!(
                    out, (q == 1 ? "tau0" : "tau0[$a]") =>
                        reshape(fit.tau0[a, :], fit.nsave, fit.nchains)
                )
            end
        end
    end
    # The dispersion of a negative binomial count fit.
    fit isa LogLinearCountFit && fit.kappa !== nothing && push!(out, "kappa" => copy(fit.kappa))
    if fit isa BCFFit
        q = _bcf_q(fit)
        values = reshape(cate(fit), size(fit.tau_data.bins, 1), q, :)
        n = size(values, 1)
        for a in 1:q
            push!(
                out, (q == 1 ? "ate" : "ate[$a]") =>
                    [
                    sum(view(values, :, a, (c - 1) * fit.nsave + d)) / n
                        for d in 1:fit.nsave, c in 1:fit.nchains
                ]
            )
        end
    end
    return out
end

# The MCMC fit types other than `BARTFit`.
const _ChainsFit = Union{
    BasisFit, RandomEffectsFit, HeteroskedasticFit, CompositeFit, BCFFit,
    CloglogFit, MultinomialFit, FixedDepthFit, MultivariateFit, SoftFit, FlexFit, MIAFit, ParticleGibbsFit,
    LogLinearMultinomialFit, LogLinearCountFit,
}

_has_acceptance(
    ::Union{
        MIAFit, MultivariateFit, ParticleGibbsFit, SoftFit, FlexFit,
        LogLinearMultinomialFit, LogLinearCountFit,
    }
) = true
_has_acceptance(fit::FixedDepthFit) = fit.move_counts !== nothing
_has_acceptance(fit) = false

"""
    convergence_diagnostics(fit; rhat_threshold = 1.01, ess_threshold = 400)
        -> (; computed, parameters, rhat, ess_bulk, ess_tail, acceptance, warnings)

Convergence diagnostics of the scalar functionals of a fit other than a
[`BARTFit`](@ref): the noise standard deviation `sigma` where the model has
one, the mean over the training rows of the regression function as
`predict` reports it (`mean_f`, or `mean_f[k]` for each output or category
of a vector outcome; for a causal fit the mean of `mu + tau z`), and for a
[`BCFFit`](@ref) also the average treatment effect `ate`. With a sampled
leaf scale, its draws are checked too: `leaf_scale` for a
[`BasisFit`](@ref), `mu_leaf_scale` and `tau_leaf_scale` for a `BCFFit`
(the forests whose scale is sampled). For a [`LogLinearCountFit`](@ref)
`mean_f` is the expected count at exposure 1, and the dispersion `kappa` of
the negative binomial families is checked too. A [`FlexFit`](@ref) does not
keep its training predictors and is checked on `sigma` only.

`parameters` names the functionals; `rhat`, `ess_bulk` and `ess_tail` are
vectors with one entry per functional, computed as for a `BARTFit`
(rank-normalized split R-hat and bulk and tail effective sample sizes of
Vehtari et al. 2021, with MCMCDiagnosticTools loaded; otherwise `computed`
is `false` and the values are `NaN`). `warnings` holds one sentence per
failed check. `acceptance` is [`acceptance_rates`](@ref) where the fit
records its move counts, and `nothing` otherwise.

Passing these checks is necessary, not sufficient: the functionals are
summaries of the trees, not the trees. [`BMAFit`](@ref) has no Markov chain,
and the time-to-event fits are checked through their underlying `BARTFit`;
both refuse with an `ArgumentError`.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.0:0.05:1.95), 40, 1);

julia> fit = bart_fixed_depth(X, sin.(3 .* vec(X)); max_depth = 3, ntrees = 5,
           nburn = 10, nsave = 20, nchains = 2, seed = 3);

julia> diagnostics = convergence_diagnostics(fit);

julia> diagnostics.parameters, diagnostics.computed   # MCMCDiagnosticTools is not loaded
(["sigma", "mean_f"], false)
```
"""
function convergence_diagnostics(
        fit::_ChainsFit; rhat_threshold = _RHAT_THRESHOLD,
        ess_threshold = _ESS_THRESHOLD
    )
    rhat_limit = _check_positive("rhat_threshold", rhat_threshold)
    ess_limit = _check_positive("ess_threshold", ess_threshold)
    acceptance = _has_acceptance(fit) ? acceptance_rates(fit) : nothing
    functionals = _scalar_functionals(fit)
    names = first.(functionals)
    m = length(functionals)
    rhat = fill(NaN, m)
    ess_bulk = fill(NaN, m)
    ess_tail = fill(NaN, m)
    warnings = String[]
    if !applicable(_rhat_ess, zeros(2, 1))
        push!(
            warnings, "R-hat and effective sample sizes were not computed: load " *
                "MCMCDiagnosticTools (`using MCMCDiagnosticTools`) to compute them."
        )
        return (
            computed = false, parameters = names, rhat = rhat, ess_bulk = ess_bulk,
            ess_tail = ess_tail, acceptance = acceptance, warnings = warnings,
        )
    end
    for (j, (name, draws)) in enumerate(functionals)
        r, b, t = _rhat_ess(draws)
        rhat[j], ess_bulk[j], ess_tail[j] = r, b, t
        if !(isfinite(r) && isfinite(b) && isfinite(t))
            push!(
                warnings, "R-hat or the effective sample sizes of $name could not be " *
                    "computed from $(size(draws, 1)) draws in $(size(draws, 2)) " *
                    "chain(s); save more draws."
            )
        end
        isfinite(r) && r > rhat_limit && push!(
            warnings,
            "R-hat of $name is $(round(r; digits = 3)), above $rhat_limit: the chains " *
                "disagree or have not mixed; run longer chains or more of them before using the fit."
        )
        isfinite(b) && b < ess_limit && push!(
            warnings,
            "The bulk effective sample size of $name is $(round(b; digits = 1)), below " *
                "$ess_limit: posterior means and intervals are imprecise; save more draws."
        )
        isfinite(t) && t < ess_limit && push!(
            warnings,
            "The tail effective sample size of $name is $(round(t; digits = 1)), below " *
                "$ess_limit: interval endpoints are imprecise; save more draws."
        )
    end
    return (
        computed = true, parameters = names, rhat = rhat, ess_bulk = ess_bulk,
        ess_tail = ess_tail, acceptance = acceptance, warnings = warnings,
    )
end

convergence_diagnostics(fit::BMAFit; kwargs...) = _throw_verb_refused(
    "convergence_diagnostics", fit,
    "BART-BMA searches for models greedily and averages over Occam's window; it has no " *
        "Markov chain to diagnose"
)
convergence_diagnostics(fit::_TimeToEventFit; kwargs...) = _throw_verb_refused(
    "convergence_diagnostics", fit,
    "call it on the underlying BARTFit (field `fit`, or `fit1` and `fit2`), which holds " *
        "the chains"
)

# SoftBart's two models (backlog gap 8): their regression function needs the
# modifier z or the linear covariates Z besides X, which the shared summaries
# do not take; the draws are in the fit.
const _SoftModelFit = Union{SoftVaryingFit, SoftPartialLinearFit}
const _SOFT_MODEL_REASON = "its regression function also depends on z or Z; use " *
    "predict(fit, X, z) with chosen rows, varying_coefficients (SoftVaryingFit), or the " *
    "draws in `fit.sigma` and `fit.coefficients`"
convergence_diagnostics(fit::_SoftModelFit; kwargs...) =
    _throw_verb_refused("convergence_diagnostics", fit, _SOFT_MODEL_REASON)
partial_dependence(fit::_SoftModelFit, variable; kwargs...) =
    _throw_verb_refused("partial_dependence", fit, _SOFT_MODEL_REASON)
_chains_functionals(fit::_SoftModelFit) = _throw_verb_refused(
    "Chains", fit,
    _SOFT_MODEL_REASON
)

# For the MCMCChains extension: the functionals and their iteration numbers,
# or an explicit refusal.
function _chains_functionals(fit::_ChainsFit)
    return _scalar_functionals(fit), _saved_iterations(fit)
end
_chains_functionals(fit::BMAFit) = _throw_verb_refused(
    "Chains", fit,
    "BART-BMA has no posterior draws"
)
_chains_functionals(fit::_TimeToEventFit) = _throw_verb_refused(
    "Chains", fit,
    "call Chains on the underlying BARTFit (field `fit`, or `fit1` and `fit2`)"
)

# ─── The sharded probit model (gap 31) ──────────────────────────────────────
# A `ShardedFit` pools the draws of independent fits to different rows; its
# chains do not share a target, so the chain summaries are those of each shard
# (`fit.fits[h]`, a `BARTFit`), and the verbs that would treat the pooled draws
# as one posterior refuse it by name.

const _SHARD_VERB_REASON = "its draws pool independent fits to different shards of " *
    "the rows, whose chains do not share a target; call it on " *
    "each shard's BARTFit in `fit.fits`"

partial_dependence(fit::ShardedFit, variable; kwargs...) =
    _throw_verb_refused("partial_dependence", fit, _SHARD_VERB_REASON)
convergence_diagnostics(fit::ShardedFit; kwargs...) =
    _throw_verb_refused("convergence_diagnostics", fit, _SHARD_VERB_REASON)
varcount(fit::ShardedFit) = _throw_verb_refused("varcount", fit, _SHARD_VERB_REASON)
variable_inclusion(fit::ShardedFit; kwargs...) =
    _throw_verb_refused("variable_inclusion", fit, _SHARD_VERB_REASON)
acceptance_rates(fit::ShardedFit) =
    _throw_verb_refused("acceptance_rates", fit, _SHARD_VERB_REASON)
_chains_functionals(fit::ShardedFit) = _throw_verb_refused("Chains", fit, _SHARD_VERB_REASON)
