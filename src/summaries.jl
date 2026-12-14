# Summaries of a fit in terms of the input variables: grouping of model
# columns, split counts and inclusion, partial dependence and individual
# conditional expectation curves.
#
# Written for roadmap M5. Split counts and inclusion proportions follow the
# definitions in Chipman, George and McCulloch (2010), "BART: Bayesian
# additive regression trees", Annals of Applied Statistics 4(1), section 4.4
# (the proportion of splitting rules that use a variable). Partial
# dependence is Friedman (2001), "Greedy function approximation: a gradient
# boosting machine", Annals of Statistics 29(5), section 8.2, applied to
# each posterior draw (Chipman, George and McCulloch 2010, section 6.1);
# individual conditional expectation curves are Goldstein, Kapelner, Bleich
# and Pitkin (2015), "Peeking inside the black box", Journal of
# Computational and Graphical Statistics 24(1). All are computed on the bin
# matrix of the training rows, which determines every routing decision
# exactly, so no training predictor values need to be kept.

# ─── Groups ─────────────────────────────────────────────────────────────────

"""
    predictor_groups(data::BARTData) -> Vector{Int}
    predictor_groups(fit::BARTFit) -> Vector{Int}

Return, for each model column, the index of the input variable it was
derived from: entry `j` is the variable of column `j`. All the indicator
columns of one unordered categorical, and the missingness indicator of a
variable, share the index of that variable. For a fit from a numeric matrix
it is `1:p`. Variable names are `[v.name for v in data.preprocessing.variables]`.

This is the grouping that [`variable_inclusion`](@ref) uses to report a
factor as one variable, and that a grouped split prior can use to share one
variable's prior mass across its columns.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> data = BARTData((x = [1.0, 2.0, 3.0, 4.0], g = ["a", "b", "c", "a"]),
                       [1.0, 2.0, 3.0, 5.0]);

julia> data.feature_names, predictor_groups(data)
(["x", "g[a]", "g[b]", "g[c]"], [1, 2, 2, 2])
```
"""
predictor_groups(data::BARTData) = copy(data.preprocessing.column_variable)
predictor_groups(fit::BARTFit) = predictor_groups(fit.data)

"""
    bart(table, y; missing_values = :error, impute = :median,
         unseen_levels = :error, categorical = nothing, ordered = nothing,
         kwargs...) -> BARTFit

Fit a model with predictors given as a Tables.jl `table` (every column is a
predictor). A [`PredictorMap`](@ref) is fitted on the table with the given
options, the table is encoded into the numeric model matrix, and the matrix
method of `bart` is called with the remaining keywords and
`preprocessing = map`. The map is kept in the fit (`fit.data.preprocessing`):
its model column names are the feature names, it is applied unchanged by
`predict(fit, newtable)` and the other prediction functions, and when it
encodes a categorical or missing value it enters the model fingerprint
(through `features_sha256`, `categorical_predictors` and
`missing_predictors`). A table of numeric columns with the default options
gives the same model, and the same fingerprint, as the matrix of its
columns.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> x = collect(0.0:0.05:1.95);

julia> table = (x = x, group = repeat(["a", "b"], 20));

julia> y = sin.(3 .* x) .+ (table.group .== "b");

julia> fit = bart(table, y; ntrees = 10, nburn = 20, nsave = 20, seed = 1);

julia> fit.data.feature_names
2-element Vector{String}:
 "x"
 "group[b]"

julia> length(predict(fit, (x = [0.5, 1.0], group = ["a", "b"])))
2
```
"""
bart(table, y)

# ─── Variable inclusion ─────────────────────────────────────────────────────

const _INCLUSION_LEVELS = (:variable, :column)

"""
    variable_inclusion(fit::BARTFit; by = :variable)
        -> (; names, counts, proportions, inclusion_probability, mean_count,
              mean_proportion)

Split counts and inclusion summaries of the predictors, per retained draw
and aggregated over draws and chains. With `by = :variable` (the default)
the model columns are mapped back to the input variables through
[`predictor_groups`](@ref), so a dummy-coded factor is one variable and its
count is the sum over its indicator columns (and its missingness
indicator). With `by = :column` the model columns are reported as they are.

- `names`: the variable (or column) names.
- `counts`: `nsave × nchains × V`, the number of split rules in the
  ensemble that use each variable at each draw ([`varcount`](@ref) summed
  over groups).
- `proportions`: `counts` divided by the total number of split rules of the
  draw, the proportion of Chipman, George and McCulloch (2010, section
  4.4); `NaN` at a draw with no split.
- `inclusion_probability`: the fraction of draws, pooled over chains, in
  which the variable is used by at least one rule.
- `mean_count`: the mean of `counts` over draws and chains.
- `mean_proportion`: the mean of `proportions` over the draws that have at
  least one split (`NaN` if there is none).

Split counts measure how often a variable is used to split, which is not a
measure of its effect on the response, and are affected by the number of
columns a variable has.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> x = collect(0.0:0.05:1.95);

julia> table = (x = x, group = repeat(["a", "b", "c", "d"], 10));

julia> fit = bart(table, sin.(3 .* x); ntrees = 10, nburn = 20, nsave = 30, seed = 2);

julia> inclusion = variable_inclusion(fit);

julia> inclusion.names, size(inclusion.counts)
(["x", "group"], (30, 1, 2))

julia> vec(sum(inclusion.counts; dims = 3)) == vec(sum(varcount(fit); dims = 3))
true
```
"""
variable_inclusion(fit::BARTFit; by = :variable) =
    _variable_inclusion(fit.varcounts, fit.data, by)

# The summaries of `nsave × nchains × p` split counts of the model columns of
# `data` (shared with the fixed-depth and particle Gibbs fits).
function _variable_inclusion(column_counts::Array{Int, 3}, data::BARTData, by)
    _check_choice("by", by, _INCLUSION_LEVELS)
    map = data.preprocessing
    nsave, nchains, p = size(column_counts)
    if by === :column
        names = copy(data.feature_names)
        counts = copy(column_counts)
    else
        names = [variable.name for variable in map.variables]
        counts = zeros(Int, nsave, nchains, length(names))
        for j in 1:p
            v = map.column_variable[j]
            for chain in 1:nchains, draw in 1:nsave
                counts[draw, chain, v] += column_counts[draw, chain, j]
            end
        end
    end
    return _inclusion_summary(names, counts)
end

# The inclusion summaries of `nsave × nchains × V` split counts of the
# variables `names`.
function _inclusion_summary(names::Vector{String}, counts::Array{Int, 3})
    nsave, nchains, V = size(counts)
    proportions = fill(NaN, nsave, nchains, V)
    used = zeros(Int, V)
    proportion_sum = zeros(V)
    nonempty = 0
    for chain in 1:nchains, draw in 1:nsave
        total = 0
        for v in 1:V
            total += counts[draw, chain, v]
            used[v] += counts[draw, chain, v] > 0
        end
        total == 0 && continue
        nonempty += 1
        for v in 1:V
            proportions[draw, chain, v] = counts[draw, chain, v] / total
            proportion_sum[v] += proportions[draw, chain, v]
        end
    end
    ndraws = nsave * nchains
    mean_count = [sum(view(counts, :, :, v)) / ndraws for v in 1:V]
    return (
        names = names, counts = counts, proportions = proportions,
        inclusion_probability = used ./ ndraws, mean_count = mean_count,
        mean_proportion = nonempty == 0 ? fill(NaN, V) : proportion_sum ./ nonempty,
    )
end

# ─── Partial dependence and ICE ─────────────────────────────────────────────

function _input_variable(map::PredictorMap, variable)
    index = if variable isa Integer && !(variable isa Bool)
        1 <= variable <= length(map.variables) || throw(
            ArgumentError(
                "variable must be between 1 and $(length(map.variables)), got $variable"
            )
        )
        Int(variable)
    elseif variable isa Union{AbstractString, Symbol}
        name = String(variable)
        k = findfirst(v -> v.name == name, map.variables)
        k === nothing && throw(
            ArgumentError(
                "the fit has no input variable $(repr(name)); its variables are " *
                    "$(repr([v.name for v in map.variables]))"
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
    return index, map.variables[index]
end

function _default_grid(variable::PredictorVariable, ngrid::Int)
    variable.kind === :numeric || return copy(variable.levels)
    quantiles = variable.quantiles
    positions = unique(round.(Int, range(1, length(quantiles); length = ngrid)))
    return unique(quantiles[positions])
end

function _check_rows(rows, n::Int)
    rows === nothing && return collect(1:n)
    (rows isa AbstractVector{<:Integer} && !isempty(rows)) || throw(
        ArgumentError(
            "rows must be a nonempty vector of training row indices, got $(repr(rows))"
        )
    )
    for i in rows
        1 <= i <= n || throw(
            ArgumentError(
                "rows must be between 1 and the number of training rows $n, got $i"
            )
        )
    end
    return collect(Int, rows)
end

"""
    partial_dependence(fit::BARTFit, variable; grid = nothing, ngrid = 20,
                       level = 0.95, ice = false, rows = nothing, X = nothing)
    partial_dependence(fit::BARTFit, (variable1, variable2); grid = (nothing, nothing),
                       ngrid = 10, level = 0.95, rows = nothing, X = nothing)

Partial dependence of the regression function on one input variable, with
posterior credible bands, on the scale of the draws of
[`predict`](@ref predict(::BARTFit, ::Any)) (the original units of the
response for a Gaussian model). For each grid value `g` and each retained
draw `f` the partial dependence is

```math
\\bar f(g) = \\frac{1}{n} \\sum_{i=1}^{n} f(g, x_{i,C}),
```

the average over the training rows of the prediction with the variable set
to `g` and the other predictors `x_{i,C}` left at their training values
(Friedman 2001): an average over the empirical distribution of the other
predictors, not a conditional expectation given the variable. Where
predictors are dependent it evaluates the function at combinations that
may not occur in the data.

`variable` is the index or name of an input variable (a factor is one
variable; setting it to a level sets all of its indicator columns). The
fit must have retained trees.

# Arguments

- `grid = nothing`: the values at which to evaluate, in the units of the
  variable (levels for a categorical, which may include `missing` when the
  fit models missing values). By default all training levels of a
  categorical, and for a numeric variable up to `ngrid` distinct training
  percentiles from the minimum to the maximum.
- `level = 0.95`: the equal-tailed credible band of each curve, from the
  draws pooled over chains.
- `ice = false`: also return the individual conditional expectation curves
  (Goldstein et al. 2015), one per training row: `f(g, x_{i,C})` for each
  row, with its posterior mean and band.
- `rows = nothing`: the training rows to average over (all by default); a
  subset reduces the cost, which is proportional to the number of rows times
  the number of grid values, draws and trees.
- `X = nothing`: rows to average over in place of the training rows (a
  matrix, or a table for a fit from a table, encoded by the fit's map);
  `rows` then selects rows of `X`. The draws are those of `predict` at the
  rows, in `Float64`.

With a tuple of two variables it is the two-variable partial dependence of
dbarts' and BayesTree's `pd2bart`, on the product of the two grids (a tuple
of two grids, `nothing` for a default one of up to `ngrid = 10` values): the
method for the other fit types describes the result. ICE curves are for one variable only.

For a fit made with per-row offsets (`bart(...; offset)`) the curves are
those of the tree ensemble `c + s f(x)` without the offsets, which are known
terms of the rows and not functions of the predictors (add the mean offset
of the rows for the level of `y`).

The result is a named tuple with `variable` (the name), `grid`, `draws`
(`nsave × nchains × G` draws of the partial dependence), `mean`, `lower`
and `upper` (length `G`), and with `ice = true` also `rows`, `ice_mean`,
`ice_lower` and `ice_upper` (`length(rows) × G`).

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> x = collect(0.0:0.05:1.95);

julia> X = hcat(x, reverse(x));

julia> fit = bart(X, sin.(3 .* x); ntrees = 10, nburn = 20, nsave = 20, seed = 4);

julia> pd = partial_dependence(fit, 1; grid = [0.25, 1.0], ice = true);

julia> size(pd.draws), size(pd.ice_mean)
((20, 1, 2), (40, 2))

julia> X1 = copy(X); X1[:, 1] .= 0.25;

julia> pd.mean[1] ≈ sum(predict(fit, X1)) / 40
true

julia> pd2 = partial_dependence(fit, (1, 2); grid = ([0.25, 1.0], [0.5, 1.5]));

julia> pd2.variables, size(pd2.mean)
(("x1", "x2"), (2, 2))
```
"""
function partial_dependence(
        fit::BARTFit{T}, variable; grid = nothing, ngrid = nothing,
        level = 0.95, ice = false, rows = nothing, X = nothing
    ) where {T}
    # Two variables, or rows supplied by the caller: the generic computation
    # over `predict` (shared_verbs.jl).
    variable isa Tuple && return _bart_partial_dependence2(
        fit, variable; grid = grid,
        ngrid = ngrid, level = level, ice = ice, rows = rows, X = X
    )
    X === nothing || return _bart_partial_dependence_rows(
        fit, variable; grid = grid,
        ngrid = ngrid, level = level, ice = ice, rows = rows, X = X
    )
    ngrid = something(ngrid, 20)
    forests = _forests(fit)
    map = fit.data.preprocessing
    _, input = _input_variable(map, variable)
    ngrid_checked = _check_integer("ngrid", ngrid; min = 2)
    probability = _check_level(level)
    ice isa Bool || throw(ArgumentError("ice must be true or false, got $(repr(ice))"))
    values = grid === nothing ? _default_grid(input, ngrid_checked) : grid
    (values isa AbstractVector && !isempty(values)) || throw(
        ArgumentError(
            "grid must be a nonempty vector of values of $(input.name), got $(repr(grid))"
        )
    )
    data = fit.data
    row_indices = _check_rows(rows, size(data.bins, 1))
    G = length(values)
    # The model columns of the variable at each grid value, encoded by the
    # fit's own map and binned on the training grids.
    encoded = zeros(Float64, G, length(map.column_names))
    _encode_variable!(encoded, map, input, values)
    columns = collect(input.columns)
    grid_bins = Matrix{eltype(data.bins)}(undef, G, length(columns))
    for (c, j) in enumerate(columns), g in 1:G
        grid_bins[g, c] = _bin_index(data.cutpoints[j], T(encoded[g, j])) %
            eltype(data.bins)
    end

    nsave, nchains = fit.transition.nsave, fit.transition.nchains
    nrows = length(row_indices)
    # Each chain's own training rows: they differ between chains only when
    # the hot deck imputed them (gap 6).
    chain_bins = fit.imputation === nothing ? [data.bins[row_indices, :]] :
        [_chain_data(fit, c).bins[row_indices, :] for c in 1:nchains]
    draws = Array{T, 3}(undef, nsave, nchains, G)
    tail = (1 - probability) / 2
    ice_mean = ice ? Matrix{T}(undef, nrows, G) : nothing
    ice_lower = ice ? Matrix{T}(undef, nrows, G) : nothing
    ice_upper = ice ? Matrix{T}(undef, nrows, G) : nothing
    row_draws = ice ? Vector{T}(undef, nsave * nchains) : T[]
    values_by_row = ice ? Matrix{T}(undef, nsave * nchains, nrows) : Matrix{T}(undef, 0, 0)
    acc = Vector{T}(undef, nrows)
    for g in 1:G
        for bins in chain_bins, (c, j) in enumerate(columns), i in 1:nrows
            bins[i, j] = grid_bins[g, c]
        end
        index = 0
        for (chain, forest) in enumerate(forests), draw in 1:nsave
            index += 1
            total = 0.0
            _retained_fits!(acc, forest, draw, chain_bins[min(chain, length(chain_bins))])
            for i in 1:nrows
                # The value `predict` reports for this draw (outcome_predict.jl).
                value = _draw_value(fit, acc[i])
                total += Float64(value)
                ice && (values_by_row[index, i] = value)
            end
            draws[draw, chain, g] = T(total / nrows)
        end
        if ice
            for i in 1:nrows
                copyto!(row_draws, view(values_by_row, :, i))
                ice_mean[i, g] = T(sum(Float64, row_draws) / length(row_draws))
                sort!(row_draws)
                ice_lower[i, g] = _sorted_quantile(row_draws, tail)
                ice_upper[i, g] = _sorted_quantile(row_draws, 1 - tail)
            end
        end
    end
    mean = Vector{T}(undef, G)
    lower = Vector{T}(undef, G)
    upper = Vector{T}(undef, G)
    column = Vector{T}(undef, nsave * nchains)
    for g in 1:G
        copyto!(column, vec(view(draws, :, :, g)))
        mean[g] = T(sum(Float64, column) / length(column))
        sort!(column)
        lower[g] = _sorted_quantile(column, tail)
        upper[g] = _sorted_quantile(column, 1 - tail)
    end
    result = (
        variable = input.name, grid = collect(values), draws = draws, mean = mean,
        lower = lower, upper = upper,
    )
    ice || return result
    return merge(
        result, (
            rows = row_indices, ice_mean = ice_mean, ice_lower = ice_lower,
            ice_upper = ice_upper,
        )
    )
end
