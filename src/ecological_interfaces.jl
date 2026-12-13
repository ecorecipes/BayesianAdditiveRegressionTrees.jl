# EcologicalInterfaces.jl adapter methods for BARTFit.
#
# Exposes posterior draws and uniform normalized weights through
# `EcologicalInterfaces.parameter_draws` and `EcologicalInterfaces.draw_weights`
# so fitted BART models plug directly into `DecisionAnalysis.SampleBelief`
# without adding any dependency on `DecisionAnalysis.jl`.

function _clean_ei_symbols(raw_names::AbstractVector{<:AbstractString}, prefix::String)
    seen = Dict{Symbol, Int}()
    out = Vector{Symbol}(undef, length(raw_names))
    for (i, raw) in enumerate(raw_names)
        s = lowercase(replace(strip(raw), r"[^A-Za-z0-9_]+" => "_"))
        s = strip(s, '_')
        isempty(s) && (s = "x$i")
        sym = Symbol(prefix, s)
        cnt = get(seen, sym, 0) + 1
        seen[sym] = cnt
        out[i] = cnt == 1 ? sym : Symbol(sym, :_, cnt)
    end
    return out
end

function _mean_fitted_draws(fit::BARTFit{T}) where {T}
    nsave = fit.transition.nsave
    nchains = fit.transition.nchains
    ndraws = nsave * nchains
    if fit.fitted_draws !== nothing
        nrows = size(fit.fitted_draws, 3)
        out = Vector{Float64}(undef, ndraws)
        k = 0
        for c in 1:nchains, d in 1:nsave
            s = 0.0
            for i in 1:nrows
                s += Float64(fit.fitted_draws[d, c, i])
            end
            k += 1
            out[k] = nrows > 0 ? s / nrows : NaN
        end
        return out
    elseif fit.forests !== nothing
        bins = fit.data.bins
        nrows = size(bins, 1)
        acc = Vector{T}(undef, nrows)
        out = Vector{Float64}(undef, ndraws)
        k = 0
        for forest in fit.forests, d in 1:nsave
            _retained_fits!(acc, forest, d, bins)
            s = 0.0
            for i in 1:nrows
                s += Float64(_draw_value(fit, acc[i]))
            end
            k += 1
            out[k] = nrows > 0 ? s / nrows : NaN
        end
        return out
    end
    return nothing
end

function _subsample_draw_table(tbl::NamedTuple, n::Union{Nothing, Integer}, seed::Integer)
    n === nothing && return tbl
    n >= 1 || throw(ArgumentError("n must be positive, got $n"))
    total = length(first(tbl))
    rng = Xoshiro(seed)
    idx = rand(rng, 1:total, Int(n))
    return map(col -> col[idx], tbl)
end

function _draw_columns_from_3d(arr::AbstractArray{<:Real, 3}, prefix::Symbol, names)
    m = size(arr, 3)
    syms = if names === nothing
        Symbol[Symbol(prefix, :_, j) for j in 1:m]
    else
        length(names) == m ||
            throw(ArgumentError("expected $m column names, got $(length(names))"))
        Symbol[Symbol(nm) for nm in names]
    end
    allunique(syms) || throw(ArgumentError("column names must be distinct, got $syms"))
    cols = Vector{Float64}[Float64.(vec(view(arr, :, :, j))) for j in 1:m]
    return syms, cols
end

"""
    EcologicalInterfaces.parameter_draws(fit::BARTFit; X = nothing,
        predictive = false, n = nothing, seed = 1, include_sigma = true,
        names = nothing) -> NamedTuple
    EcologicalInterfaces.parameter_draws(fit::BARTFit, X; kwargs...) -> NamedTuple

Return posterior draws from `fit` as a `Tables.jl`-compatible column table
(`NamedTuple` of equal-length `Vector{Float64}` columns, one entry per saved
draw across all chains in column-major `(draw, chain)` order).

- When `X !== nothing`, extracts per-draw predictions at the rows of `X`
  (`predict(fit, X; draws = true)`, or `posterior_predictive(fit, X; rng = Xoshiro(seed))`
  when `predictive = true`), named `:f_1, ...` (or `:y_1, ...`), or `names`.
- Otherwise, when `fit.probe_draws !== nothing`, extracts `:probe_1, ...` (or `names`).
- Otherwise, extracts `mean_fitted` (per-draw mean across training rows when
  `:fitted` or `:trees` was retained), `nleaves`, `mean_tree_size`,
  `mean_tree_depth`, and per-variable split counts `varcount_<name>`.
- Appends `sigma` whenever `include_sigma` is true and `!isempty(fit.sigma)`.
- When `n !== nothing`, resamples `n` rows reproducibly using `Xoshiro(seed)`.
"""
function EcologicalInterfaces.parameter_draws(
        fit::BARTFit;
        X = nothing,
        predictive::Bool = false,
        n::Union{Nothing, Integer} = nothing,
        seed::Integer = 1,
        include_sigma::Bool = true,
        names = nothing,
    )
    syms = Symbol[]
    cols = Vector{Float64}[]
    if X !== nothing
        arr = predictive ? posterior_predictive(fit, X; rng = Xoshiro(seed)) :
            predict(fit, X; draws = true)
        s, c = _draw_columns_from_3d(arr, predictive ? :y : :f, names)
        append!(syms, s)
        append!(cols, c)
    elseif fit.probe_draws !== nothing
        s, c = _draw_columns_from_3d(fit.probe_draws, :probe, names)
        append!(syms, s)
        append!(cols, c)
    else
        mf = _mean_fitted_draws(fit)
        if mf !== nothing
            push!(syms, :mean_fitted)
            push!(cols, mf)
        end
        push!(syms, :nleaves)
        push!(cols, Float64.(vec(fit.nleaves)))
        push!(syms, :mean_tree_size)
        push!(cols, Float64.(vec(tree_sizes(fit))))
        push!(syms, :mean_tree_depth)
        push!(cols, Float64.(vec(tree_depths(fit))))
        inc = variable_inclusion(fit)
        vsyms = _clean_ei_symbols(inc.names, "varcount_")
        for (j, vs) in enumerate(vsyms)
            push!(syms, vs)
            push!(cols, Float64.(vec(view(inc.counts, :, :, j))))
        end
    end
    if include_sigma && !isempty(fit.sigma) && !(:sigma in syms)
        push!(syms, :sigma)
        push!(cols, Float64.(vec(fit.sigma)))
    end
    tbl = NamedTuple{Tuple(syms)}(Tuple(cols))
    return _subsample_draw_table(tbl, n, seed)
end

function EcologicalInterfaces.parameter_draws(fit::BARTFit, X; kw...)
    return EcologicalInterfaces.parameter_draws(fit; X = X, kw...)
end

"""
    EcologicalInterfaces.draw_weights(fit::BARTFit) -> Vector{Float64}

Return uniform normalized posterior weights summing to one, matching the rows
of `EcologicalInterfaces.parameter_draws(fit)`.
"""
function EcologicalInterfaces.draw_weights(fit::BARTFit)
    ndraws = fit.transition.nsave * fit.transition.nchains
    ndraws == 0 && return Float64[]
    return fill(1.0 / ndraws, ndraws)
end
