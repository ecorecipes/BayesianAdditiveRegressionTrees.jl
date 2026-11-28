# Plot recipes for a fit (Plots, through RecipesBase, which Plots loads; see
# lab/wiki/decisions/0007-plotting-backend.md). One recipe on `BARTFit`,
# chosen by the `kind` attribute:
#
#     plot(fit)                                   # sigma trace, one line per chain
#     plot(fit; kind = :fitted)                   # posterior mean against observed
#     plot(fit; kind = :inclusion)                # mean split proportion by variable
#     plot(fit; kind = :partial_dependence, variable = :x1, pd_grid = 0:0.1:1, ice = true)
module BayesianAdditiveRegressionTreesRecipesBaseExt

using BayesianAdditiveRegressionTrees: BayesianAdditiveRegressionTrees, BARTFit,
    partial_dependence, variable_inclusion
using RecipesBase: @recipe, @series

const BART = BayesianAdditiveRegressionTrees
const _KINDS = (:sigma, :fitted, :inclusion, :partial_dependence)

# `pd_grid`, not `grid`: `grid` is a Plots attribute (axis grid lines) and
# would never reach the recipe.
@recipe function f(fit::BARTFit; kind = :sigma, variable = 1, pd_grid = nothing, ngrid = 20,
    level = 0.95, ice = false, rows = nothing, by = :variable)
    kind in _KINDS || throw(ArgumentError(
        "kind must be one of $(join(repr.(_KINDS), ", ")), got $(repr(kind))"))
    if kind === :sigma
        sigma = fit.sigma
        isempty(sigma) && throw(ArgumentError(
            "this model has no noise standard deviation to plot; use another kind"))
        xguide --> "saved draw"
        yguide --> "sigma"
        legend --> (size(sigma, 2) > 1 ? :best : false)
        for chain in axes(sigma, 2)
            @series begin
                seriestype := :path
                label --> "chain $chain"
                collect(axes(sigma, 1)), sigma[:, chain]
            end
        end
        nothing
    elseif kind === :fitted
        observed = fit.y
        estimate = fit.fitted_mean
        lo = min(minimum(observed), minimum(estimate))
        hi = max(maximum(observed), maximum(estimate))
        xguide --> "observed response"
        yguide --> "posterior mean of f"
        legend --> false
        @series begin
            seriestype := :path
            linestyle --> :dash
            linecolor --> :gray
            [lo, hi], [lo, hi]
        end
        @series begin
            seriestype := :scatter
            markersize --> 3
            markerstrokewidth --> 0
            observed, estimate
        end
        nothing
    elseif kind === :inclusion
        inclusion = variable_inclusion(fit; by = by)
        positions = collect(1:length(inclusion.names))
        seriestype := :bar
        xguide --> (by === :variable ? "variable" : "model column")
        yguide --> "mean proportion of split rules"
        xticks --> (positions, inclusion.names)
        legend --> false
        positions, inclusion.mean_proportion
    else
        _partial_dependence_series(fit, variable, pd_grid, ngrid, level, ice, rows)
    end
end

# Partial dependence through a second recipe on a wrapper, so that the main
# recipe is one `if` chain (RecipesBase rewrites `return` in a recipe body).
struct _PartialDependencePlot
    fit::BARTFit
    variable::Any
    grid::Any
    ngrid::Int
    level::Float64
    ice::Bool
    rows::Any
end

_partial_dependence_series(fit, variable, grid, ngrid, level, ice, rows) =
    _PartialDependencePlot(fit, variable, grid, ngrid, Float64(level), ice, rows)

@recipe function f(plot_data::_PartialDependencePlot)
    fit = plot_data.fit
    variable = plot_data.variable
    ice = plot_data.ice
    pd = partial_dependence(fit, variable; grid = plot_data.grid, ngrid = plot_data.ngrid,
        level = plot_data.level, ice = ice, rows = plot_data.rows)
    _, input = BART._input_variable(fit.data.preprocessing, variable)
    xguide --> pd.variable
    yguide --> "partial dependence"
    legend --> false
    if input.kind === :numeric && all(x -> x isa Real, pd.grid)
        x = Float64.(pd.grid)
        if ice
            for i in axes(pd.ice_mean, 1)
                @series begin
                    seriestype := :path
                    linecolor --> :gray
                    linealpha --> 0.25
                    linewidth --> 0.5
                    x, pd.ice_mean[i, :]
                end
            end
        end
        @series begin
            seriestype := :path
            linewidth --> 2
            ribbon --> (pd.mean .- pd.lower, pd.upper .- pd.mean)
            fillalpha --> 0.25
            x, pd.mean
        end
    else
        positions = collect(1:length(pd.grid))
        @series begin
            seriestype := :scatter
            xticks --> (positions, string.(pd.grid))
            yerror --> (pd.mean .- pd.lower, pd.upper .- pd.mean)
            positions, pd.mean
        end
    end
    nothing
end

end # module
