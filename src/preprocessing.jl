# Predictors from tables: a train-fitted, serializable map from the columns of
# a Tables.jl table to the numeric model matrix the sampler sees.
#
# Written for roadmap M5 from the package's own design
# (design note plan/architecture, "Public API": "Categorical and missing
# columns are handled by explicit options and otherwise raise an error";
# the review's AGENTS.md, "MVP contract": preprocessing maps are
# fitted on training rows only). The dummy-coding convention (one indicator
# for a two-level factor, one per level otherwise) is the one described in
# the documentation of R's dbarts (`makeModelMatrixFromDataFrame`) and BART
# (`bartModelMatrix`) packages; it was taken from their manuals, not from
# their code. Trees split a dummy column at 0.5, so a full set of indicators
# lets one split isolate any single level.
#
# Everything a prediction needs is in the map: the variables in input order,
# the model columns derived from each, the training levels of every
# categorical, and the imputation values. The map is fitted once on the
# training table and applied unchanged to new tables; nothing is refitted.

const _MISSING_POLICIES = (:error, :impute, :indicator)
const _IMPUTE_STATISTICS = (:median, :mean)
const _UNSEEN_POLICIES = (:error, :other)
const _VARIABLE_KINDS = (:numeric, :ordered, :unordered)
const _COLUMN_ROLES = (:numeric, :ordered, :dummy, :missing_indicator)
const _PREPROCESSING_FORMAT = "bart-features/2"

# The probabilities at which the training quantiles of a numeric variable are
# kept: every percentile. They are for display (the default grid of
# `partial_dependence`) and do not enter the model fingerprint.
const _QUANTILE_PROBABILITIES = collect(0.0:0.01:1.0)

"""
    PredictorVariable

One input variable of a [`PredictorMap`](@ref): its name, its kind
(`:numeric`, `:ordered` or `:unordered`), its training levels (categorical
variables only, as strings, in level order), the range of model columns
derived from it, the model column of its missingness indicator (`0` for
none), its imputation value or level (`NaN` or `0` for none) and, for a
numeric variable, its training percentiles. Read-only; built by
`PredictorMap`.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> map = PredictorMap((x = [1.0, 2.0, 3.0], g = ["a", "b", "a"]));

julia> variable = map.variables[2];

julia> variable.name, variable.kind, variable.levels, variable.columns
("g", :unordered, ["a", "b"], 2:2)
```
"""
struct PredictorVariable
    name::String
    kind::Symbol
    levels::Vector{String}
    columns::UnitRange{Int}
    indicator::Int
    impute_value::Float64
    impute_level::Int
    quantiles::Vector{Float64}
end

"""
    PredictorMap(table; missing_values = :error, impute = :median,
                 unseen_levels = :error, categorical = nothing, ordered = nothing)

Fit the map from the columns of a Tables.jl `table` to the numeric model
matrix of a BART model, on the training rows only. The map is applied
unchanged to new tables by [`encode_predictors`](@ref); [`bart`](@ref) fits
one when it is given a table and keeps it in the fit
(`fit.data.preprocessing`), so that `predict(fit, newtable)` encodes new rows
exactly as the training rows were encoded. A fit from a matrix carries a
plain map of numeric columns.

Every column of `table` is a predictor; select columns before fitting.

# Column kinds

- **Numeric**: a column of real numbers other than `Bool`. One model column,
  the value itself. `NaN` and infinite values are errors, not missing values.
- **Unordered categorical**: strings, symbols, characters, `Bool`, a
  `CategoricalArray` that is not ordered (with the `CategoricalArrays`
  extension), or a real column named in `categorical`. Its training levels
  are its distinct values in sorted order (for a `CategoricalArray`, its
  declared levels; for `Bool`, `false` then `true`), matched by their string
  representation. It is **dummy coded**: a variable with two levels gives
  one indicator column, for the second level; a variable with one level or
  more than two gives one indicator per level. A tree splits an indicator at
  0.5, so one split separates any single level from the others.
- **Ordered categorical**: a column named in `ordered`, with its levels in
  order, or an ordered `CategoricalArray`. One model column holding the
  integer code `1, 2, ..., K` of the level, so that splits respect the
  order.

The model columns are named `name` for numeric and ordered variables,
`name[level]` for an indicator and `name[missing]` for a missingness
indicator. All the columns derived from one input variable form a group;
[`predictor_groups`](@ref) returns it, so that summaries and split priors
can treat a factor as one variable.

# Arguments

- `missing_values = :error`: what to do with `missing` in a predictor.
  `:error` rejects it. `:impute` replaces it with a value computed from the
  training rows: the `impute` statistic of a numeric variable, the lower
  median code of an ordered variable, the most frequent level of an
  unordered variable (the first in level order on a tie). Every variable
  gets an imputation value, so a `missing` at prediction is imputed even in
  a column that had none in training. `:indicator` adds, for each variable
  that has a `missing` in the training rows, an indicator column that is 1
  where the value was missing; a numeric or ordered variable also receives
  its imputation value there, and for an unordered variable the indicator is
  a level of its own. A `missing` at prediction in a variable that had none
  in training is then an error.
- `impute = :median`: `:median` or `:mean` of the training values of a
  numeric variable.
- `unseen_levels = :error`: a categorical value at prediction that is not a
  training level is an error. With `:other` an unordered variable maps it to
  an implicit OTHER level, coded as zero in every indicator of the variable;
  a two-level variable is then coded with two indicators, so that OTHER
  differs from both levels. An unseen level of an ordered variable is always
  an error.
- `categorical = nothing`: names of real columns to treat as unordered
  categorical.
- `ordered = nothing`: a dictionary or vector of pairs `name => levels`,
  the levels in increasing order.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> table = (size = ["S", "L", "M", "S"], colour = ["red", "blue", "green", "red"],
                weight = [1.5, missing, 2.0, 3.0]);

julia> map = PredictorMap(table; ordered = [:size => ["S", "M", "L"]],
                          missing_values = :indicator);

julia> map.column_names
6-element Vector{String}:
 "size"
 "colour[blue]"
 "colour[green]"
 "colour[red]"
 "weight"
 "weight[missing]"

julia> encode_predictors(map, table)
4×6 Matrix{Float64}:
 1.0  0.0  0.0  1.0  1.5  0.0
 3.0  1.0  0.0  0.0  2.0  1.0
 2.0  0.0  1.0  0.0  2.0  0.0
 1.0  0.0  0.0  1.0  3.0  0.0

julia> PredictorMap((x = [1.0, missing],))
ERROR: ArgumentError: column x has 1 missing value(s) and missing_values = :error; pass missing_values = :impute or :indicator to model them
[...]
```
"""
struct PredictorMap
    variables::Vector{PredictorVariable}
    column_names::Vector{String}
    column_variable::Vector{Int}
    column_role::Vector{Symbol}
    column_level::Vector{Int}
    missing_values::Symbol
    impute::Symbol
    unseen_levels::Symbol
end

function Base.show(io::IO, map::PredictorMap)
    print(
        io, "PredictorMap(", length(map.variables), " variables, ",
        length(map.column_names), " model columns, missing_values = ",
        repr(map.missing_values), ")"
    )
    return nothing
end

function Base.:(==)(a::PredictorMap, b::PredictorMap)
    return a.column_names == b.column_names && a.column_variable == b.column_variable &&
        a.column_role == b.column_role && a.column_level == b.column_level &&
        a.missing_values == b.missing_values && a.impute == b.impute &&
        a.unseen_levels == b.unseen_levels && length(a.variables) == length(b.variables) &&
        all(_same_variable(x, y) for (x, y) in zip(a.variables, b.variables))
end

Base.hash(map::PredictorMap, h::UInt) = hash(map.column_names, hash(map.missing_values, h))

function _same_variable(a::PredictorVariable, b::PredictorVariable)
    return a.name == b.name && a.kind == b.kind && a.levels == b.levels &&
        a.columns == b.columns && a.indicator == b.indicator &&
        isequal(a.impute_value, b.impute_value) && a.impute_level == b.impute_level &&
        isequal(a.quantiles, b.quantiles)
end

# A map with only numeric variables and missing values rejected: the model
# matrix is the input matrix. Its feature digest is the one a matrix fit has
# always had (`bart-features/1`), so that the same model has one fingerprint
# whichever way its predictors were passed.
_is_plain(map::PredictorMap) =
    map.missing_values === :error && all(v -> v.kind === :numeric, map.variables)

# The plain map of a numeric matrix that has already been converted and
# validated. Used by `BARTData` when no map is supplied.
function _plain_predictor_map(names::Vector{String}, X::AbstractMatrix{T}) where {T}
    p = length(names)
    variables = PredictorVariable[]
    for j in 1:p
        sorted = sort!(Float64.(view(X, :, j)))
        push!(
            variables, PredictorVariable(
                names[j], :numeric, String[], j:j, 0, NaN, 0,
                _percentiles(sorted)
            )
        )
    end
    return PredictorMap(
        variables, copy(names), collect(1:p), fill(:numeric, p),
        zeros(Int, p), :error, :median, :error
    )
end

_percentiles(sorted::Vector{Float64}) =
    isempty(sorted) ? Float64[] : [_sorted_quantile(sorted, q) for q in _QUANTILE_PROBABILITIES]

# ─── Column classification ──────────────────────────────────────────────────

# Hooks for package extensions. A categorical array type answers
# `_categorical_info` with its declared levels and whether they are ordered;
# a categorical value answers `_level_string` with its level. The defaults
# know nothing of such types.
_categorical_info(column) = nothing
_level_string(x) = string(x)

_nonmissing_type(column) = Base.nonmissingtype(eltype(column))

function _name_list(option::AbstractString, value)
    value === nothing && return String[]
    items = value isa Union{Symbol, AbstractString} ? (value,) : value
    (items isa Union{Tuple, AbstractVector}) || throw(
        ArgumentError(
            "$option must be a column name or a vector of column names, got $(repr(value))"
        )
    )
    return String[
        item isa Symbol ? String(item) : _check_label("$option entry", item)
            for item in items
    ]
end

function _ordered_spec(ordered)
    ordered === nothing && return Dict{String, Vector{String}}()
    pairs = ordered isa AbstractDict ? collect(ordered) : ordered
    pairs isa Union{Tuple, AbstractVector} || throw(
        ArgumentError(
            "ordered must be a dictionary or a vector of pairs name => levels, got $(repr(ordered))"
        )
    )
    spec = Dict{String, Vector{String}}()
    for entry in pairs
        entry isa Pair || throw(
            ArgumentError(
                "ordered must contain pairs name => levels, got $(repr(entry))"
            )
        )
        name = first(entry) isa Symbol ? String(first(entry)) : first(entry)
        name isa AbstractString || throw(
            ArgumentError(
                "ordered must map column names to levels, got the name $(repr(first(entry)))"
            )
        )
        levels = last(entry)
        (levels isa AbstractVector && !isempty(levels)) || throw(
            ArgumentError(
                "the levels of ordered column $name must be a nonempty vector, got $(repr(levels))"
            )
        )
        strings = String[_level_string(level) for level in levels]
        allunique(strings) || throw(
            ArgumentError(
                "the levels of ordered column $name must be distinct, got $(repr(strings))"
            )
        )
        haskey(spec, name) && throw(
            ArgumentError(
                "ordered names column $name more than once"
            )
        )
        spec[String(name)] = strings
    end
    return spec
end

# Sorted distinct values of a column as strings. Values of one type are
# sorted by `isless` (so 2 comes before 10); a mixture of types that cannot
# be compared is sorted by its string representation.
function _sorted_levels(column)
    values = unique(x for x in column if !ismissing(x))
    sorted = try
        sort(values)
    catch err
        err isa MethodError || rethrow()
        sort(values; by = _level_string)
    end
    strings = String[_level_string(x) for x in sorted]
    allunique(strings) || throw(
        ArgumentError(
            "the values of a categorical column must have distinct string representations, " *
                "got $(repr(strings))"
        )
    )
    return strings
end

function _classify_column(
        name::String, column, categorical::Vector{String},
        ordered::Dict{String, Vector{String}}
    )
    if haskey(ordered, name)
        name in categorical && throw(
            ArgumentError(
                "column $name is named in both categorical and ordered"
            )
        )
        return (:ordered, ordered[name])
    end
    info = _categorical_info(column)
    if info !== nothing
        return (
            info.ordered && !(name in categorical) ? :ordered : :unordered,
            info.levels,
        )
    end
    E = _nonmissing_type(column)
    if name in categorical || E === Bool
        return (:unordered, E === Bool ? ["false", "true"] : _sorted_levels(column))
    end
    E <: Real && return (:numeric, String[])
    (E <: Union{AbstractString, Symbol, AbstractChar}) && return (:unordered, _sorted_levels(column))
    # An abstractly typed column: decide from its values.
    values = [x for x in column if !ismissing(x)]
    if all(x -> x isa Real && !(x isa Bool), values)
        return (:numeric, String[])
    elseif all(x -> x isa Union{AbstractString, Symbol, AbstractChar, Bool}, values)
        return (:unordered, _sorted_levels(column))
    end
    throw(
        ArgumentError(
            "column $name has element type $(eltype(column)), which is neither real nor " *
                "categorical; convert it, or name a real column in categorical"
        )
    )
end

# ─── Fitting the map ────────────────────────────────────────────────────────

function _table_columns(table, what::AbstractString)
    (table isa AbstractMatrix || !Tables.istable(table)) && throw(
        ArgumentError(
            "$what must be a Tables.jl table, got $(typeof(table))"
        )
    )
    columns = Tables.columns(table)
    names = String[String(name) for name in Tables.columnnames(columns)]
    return columns, names
end

function _check_choice(option::AbstractString, value, choices)
    value in choices || throw(
        ArgumentError(
            "$option must be one of $(_list_options(choices)), got $(repr(value))"
        )
    )
    return value
end

function PredictorMap(
        table; missing_values = :error, impute = :median,
        unseen_levels = :error, categorical = nothing, ordered = nothing
    )
    missing_policy = _check_choice("missing_values", missing_values, _MISSING_POLICIES)
    statistic = _check_choice("impute", impute, _IMPUTE_STATISTICS)
    unseen = _check_choice("unseen_levels", unseen_levels, _UNSEEN_POLICIES)
    columns, names = _table_columns(table, "the predictor table")
    isempty(names) && throw(
        ArgumentError(
            "the predictor table must have at least one column, got none"
        )
    )
    allunique(names) || throw(
        ArgumentError(
            "the column names of the predictor table must be unique, got $(repr(names))"
        )
    )
    categorical_names = _name_list("categorical", categorical)
    ordered_spec = _ordered_spec(ordered)
    for name in Iterators.flatten((categorical_names, keys(ordered_spec)))
        name in names || throw(
            ArgumentError(
                "column $name named in categorical or ordered is not in the table; its columns " *
                    "are $(repr(names))"
            )
        )
    end

    variables = PredictorVariable[]
    column_names = String[]
    column_variable = Int[]
    column_role = Symbol[]
    column_level = Int[]
    nrows = nothing
    for (v, name) in enumerate(names)
        column = Tables.getcolumn(columns, Symbol(name))
        n = length(column)
        nrows === nothing && (nrows = n)
        n == nrows || throw(
            ArgumentError(
                "column $name has $n rows, but the first column has $nrows"
            )
        )
        n >= 1 || throw(ArgumentError("the predictor table must have at least one row"))
        nmissing = count(ismissing, column)
        nmissing == n && throw(
            ArgumentError(
                "column $name has no value that is not missing; drop it"
            )
        )
        nmissing > 0 && missing_policy === :error && throw(
            ArgumentError(
                "column $name has $nmissing missing value(s) and missing_values = :error; pass " *
                    "missing_values = :impute or :indicator to model them"
            )
        )
        has_indicator = missing_policy === :indicator && nmissing > 0
        kind, levels = _classify_column(name, column, categorical_names, ordered_spec)
        first_column = length(column_names) + 1
        impute_value = NaN
        impute_level = 0
        quantiles = Float64[]
        if kind === :numeric
            values = Float64[
                _numeric_value(name, x, i) for (i, x) in enumerate(column)
                    if !ismissing(x)
            ]
            sorted = sort(values)
            quantiles = _percentiles(sorted)
            if missing_policy === :impute || has_indicator
                impute_value = statistic === :median ? _sorted_quantile(sorted, 0.5) :
                    sum(values) / length(values)
            end
            push!(column_names, name)
            push!(column_role, :numeric)
            push!(column_level, 0)
        else
            index = Dict(level => k for (k, level) in enumerate(levels))
            counts = zeros(Int, length(levels))
            for x in column
                ismissing(x) && continue
                k = get(index, _level_string(x), 0)
                k == 0 && throw(
                    ArgumentError(
                        "column $name has the value $(repr(_level_string(x))), which is not one " *
                            "of its levels $(repr(levels))"
                    )
                )
                counts[k] += 1
            end
            if kind === :ordered
                if missing_policy === :impute || has_indicator
                    impute_level = _lower_median_code(counts)
                end
                push!(column_names, name)
                push!(column_role, :ordered)
                push!(column_level, 0)
            else
                if missing_policy === :impute
                    impute_level = argmax(counts)
                end
                coded = (length(levels) == 2 && unseen === :error) ? (2:2) : eachindex(levels)
                for k in coded
                    push!(column_names, string(name, "[", levels[k], "]"))
                    push!(column_role, :dummy)
                    push!(column_level, k)
                end
            end
        end
        indicator = 0
        if has_indicator
            push!(column_names, string(name, "[missing]"))
            push!(column_role, :missing_indicator)
            push!(column_level, 0)
            indicator = length(column_names)
        end
        append!(column_variable, fill(v, length(column_names) - first_column + 1))
        push!(
            variables, PredictorVariable(
                name, kind, kind === :numeric ? String[] : levels,
                first_column:length(column_names), indicator, impute_value, impute_level,
                quantiles
            )
        )
    end
    allunique(column_names) || throw(
        ArgumentError(
            "the model column names derived from the table are not unique, got " *
                "$(repr(column_names)); rename the columns or levels that collide"
        )
    )
    return PredictorMap(
        variables, column_names, column_variable, column_role, column_level,
        missing_policy, statistic, unseen
    )
end

PredictorMap(table::AbstractMatrix; kwargs...) = throw(
    ArgumentError(
        "PredictorMap needs a Tables.jl table, got a matrix of type $(typeof(table)); wrap a " *
            "matrix with Tables.table to give its columns names"
    )
)

# The lower median of a variable with level counts `counts`: the smallest
# code whose cumulative count reaches half the total.
function _lower_median_code(counts::Vector{Int})
    total = sum(counts)
    cumulative = 0
    for (k, c) in enumerate(counts)
        cumulative += c
        2 * cumulative >= total && return k
    end
    return length(counts)
end

function _numeric_value(name::AbstractString, x, row)
    (x isa Real && !(x isa Bool)) || throw(
        ArgumentError(
            "column $name must contain real numbers, got $(repr(x)) of type $(typeof(x)) at " *
                "row $row"
        )
    )
    value = Float64(x)
    isfinite(value) || throw(
        ArgumentError(
            "column $name must be finite, got $(repr(x)) at row $row (missing data must be " *
                "`missing`, not NaN)"
        )
    )
    return value
end

# ─── Applying the map ───────────────────────────────────────────────────────

"""
    encode_predictors(map::PredictorMap, table) -> Matrix{Float64}

Apply a fitted [`PredictorMap`](@ref) to the rows of a Tables.jl `table` and
return the numeric model matrix, one column per entry of
`map.column_names`. Columns are found by name; columns of `table` that the
map does not use are ignored, and a missing one is an error. Nothing is
refitted: levels, imputation values and indicator columns are those of the
training table, and the conventions for unseen levels and missing values are
the ones the map was fitted with.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> map = PredictorMap((x = [1.0, 2.0, missing], g = ["a", "b", "c"]);
                          missing_values = :impute);

julia> encode_predictors(map, (g = ["c", "a"], x = [missing, 10.0]))
2×4 Matrix{Float64}:
  1.5  0.0  0.0  1.0
 10.0  1.0  0.0  0.0

julia> encode_predictors(map, (x = [1.0], g = ["z"]))
ERROR: ArgumentError: column g has the level "z" at row 1, which was not seen in training (levels ["a", "b", "c"]); fit with unseen_levels = :other to map unseen levels to an OTHER level
[...]
```
"""
function encode_predictors(map::PredictorMap, table)
    columns, names = _table_columns(table, "the new predictor table")
    nrows = nothing
    for variable in map.variables
        variable.name in names || throw(
            ArgumentError(
                "the table has no column $(variable.name), which the fit uses; its columns are " *
                    "$(repr(names))"
            )
        )
        n = length(Tables.getcolumn(columns, Symbol(variable.name)))
        nrows === nothing && (nrows = n)
        n == nrows || throw(
            ArgumentError(
                "column $(variable.name) has $n rows, but column $(map.variables[1].name) has " *
                    "$nrows"
            )
        )
    end
    nrows === nothing && (nrows = 0)
    X = zeros(Float64, nrows, length(map.column_names))
    for variable in map.variables
        _encode_variable!(X, map, variable, Tables.getcolumn(columns, Symbol(variable.name)))
    end
    return X
end

function _encode_variable!(
        X::Matrix{Float64}, map::PredictorMap, variable::PredictorVariable,
        column
    )
    name = variable.name
    first_column = first(variable.columns)
    if variable.kind === :numeric
        for (i, x) in enumerate(column)
            if ismissing(x)
                isnan(variable.impute_value) && _throw_unexpected_missing(map, name, i)
                X[i, first_column] = variable.impute_value
                variable.indicator == 0 || (X[i, variable.indicator] = 1.0)
            else
                X[i, first_column] = _numeric_value(name, x, i)
            end
        end
        return X
    end
    index = Dict(level => k for (k, level) in enumerate(variable.levels))
    if variable.kind === :ordered
        for (i, x) in enumerate(column)
            if ismissing(x)
                variable.impute_level == 0 && _throw_unexpected_missing(map, name, i)
                X[i, first_column] = variable.impute_level
                variable.indicator == 0 || (X[i, variable.indicator] = 1.0)
            else
                k = get(index, _level_string(x), 0)
                k == 0 && throw(
                    ArgumentError(
                        "column $name has the level $(repr(_level_string(x))) at row $i, which " *
                            "is not one of its ordered training levels $(repr(variable.levels))"
                    )
                )
                X[i, first_column] = k
            end
        end
        return X
    end
    # Unordered: the model column of each level that has one.
    level_column = zeros(Int, length(variable.levels))
    for j in variable.columns
        map.column_role[j] === :dummy && (level_column[map.column_level[j]] = j)
    end
    for (i, x) in enumerate(column)
        k = if ismissing(x)
            if variable.indicator != 0
                X[i, variable.indicator] = 1.0
                0
            elseif variable.impute_level != 0
                variable.impute_level
            else
                _throw_unexpected_missing(map, name, i)
            end
        else
            level = get(index, _level_string(x), 0)
            if level == 0 && map.unseen_levels === :error
                throw(
                    ArgumentError(
                        "column $name has the level $(repr(_level_string(x))) at row $i, which " *
                            "was not seen in training (levels $(repr(variable.levels))); fit with " *
                            "unseen_levels = :other to map unseen levels to an OTHER level"
                    )
                )
            end
            level
        end
        (k != 0 && level_column[k] != 0) && (X[i, level_column[k]] = 1.0)
    end
    return X
end

@noinline function _throw_unexpected_missing(map::PredictorMap, name::AbstractString, row)
    reason = map.missing_values === :error ?
        "the fit rejects missing values (missing_values = :error)" :
        "the column had no missing value in training, so the fit has no indicator for " *
        "it (missing_values = :indicator)"
    throw(ArgumentError("column $name has a missing value at row $row, but $reason"))
end

# ─── Canonical serialization ────────────────────────────────────────────────
# The digest of a map that is not plain. One line of JSON with a fixed
# layout, like the other canonical strings (fingerprints.jl); the training
# percentiles are not part of it, because they do not change the model.

function _preprocessing_canonical_string(map::PredictorMap)
    io = IOBuffer()
    print(io, "{\"format\":")
    _write_json_string(io, _PREPROCESSING_FORMAT)
    print(io, ",\"missing_values\":")
    _write_json_string(io, String(map.missing_values))
    print(io, ",\"impute\":")
    _write_json_string(io, String(map.impute))
    print(io, ",\"unseen_levels\":")
    _write_json_string(io, String(map.unseen_levels))
    print(io, ",\"variables\":[")
    for (v, variable) in enumerate(map.variables)
        v == 1 || print(io, ',')
        print(io, "{\"name\":")
        _write_json_string(io, variable.name)
        print(io, ",\"kind\":")
        _write_json_string(io, String(variable.kind))
        print(io, ",\"levels\":[")
        for (k, level) in enumerate(variable.levels)
            k == 1 || print(io, ',')
            _write_json_string(io, level)
        end
        print(io, "],\"impute_value\":")
        # Shortest round-trip decimal, or the string "none".
        isnan(variable.impute_value) ? _write_json_string(io, "none") :
            print(io, variable.impute_value + 0.0)
        print(io, ",\"impute_level\":", variable.impute_level, "}")
    end
    print(io, "],\"columns\":[")
    for j in eachindex(map.column_names)
        j == 1 || print(io, ',')
        print(io, "{\"name\":")
        _write_json_string(io, map.column_names[j])
        print(io, ",\"variable\":", map.column_variable[j], ",\"role\":")
        _write_json_string(io, String(map.column_role[j]))
        print(io, ",\"level\":", map.column_level[j], "}")
    end
    print(io, "]}")
    return String(take!(io))
end

# The options a model configuration records for the map (fingerprints.jl,
# `missing_predictors` and `categorical_predictors`).
function _missing_predictors_option(map::PredictorMap)
    map.missing_values === :impute && return :impute_train_fitted
    map.missing_values === :indicator && return :indicator_and_impute_train_fitted
    return :reject
end

_categorical_predictors_option(map::PredictorMap) =
    any(v -> v.kind !== :numeric, map.variables) ? :one_hot_train_fitted : :reject

# ─── Table input to `bart` ──────────────────────────────────────────────────

const _PREPROCESSING_KEYWORDS = (
    :missing_values, :impute, :unseen_levels, :categorical,
    :ordered,
)

# Called by the non-matrix method of `bart` (fit.jl): a table is encoded by a
# map fitted on it and the matrix method does the rest.
function _bart_nonmatrix(X, y; kwargs...)
    if !(X isa AbstractMatrix) && Tables.istable(X) && y isa AbstractVector
        get(kwargs, :missing_values, nothing) === :hotdeck && throw(
            NotImplementedError(
                "missing_values = :hotdeck", "a Tables.jl table (its missing values are " *
                    "handled by its PredictorMap: :error, :impute or :indicator)",
                "a matrix with missing or NaN entries"
            )
        )
        for key in (:feature_names, :preprocessing)
            haskey(kwargs, key) && throw(
                ArgumentError(
                    "$key cannot be passed with a table, whose map is fitted from its columns; " *
                        "got $key = $(repr(kwargs[key]))"
                )
            )
        end
        map_kwargs = (
            key => kwargs[key] for key in keys(kwargs)
                if key in _PREPROCESSING_KEYWORDS
        )
        rest = (
            key => kwargs[key] for key in keys(kwargs)
                if !(key in _PREPROCESSING_KEYWORDS)
        )
        map = PredictorMap(X; map_kwargs...)
        return bart(encode_predictors(map, X), y; preprocessing = map, rest...)
    end
    throw(
        ArgumentError(
            "X must be an AbstractMatrix (rows are observations) and y an AbstractVector, got " *
                "$(typeof(X)) and $(typeof(y)); a Tables.jl table is also accepted for X"
        )
    )
end

# New predictors for prediction: a table is encoded with the fit's map; a
# matrix is accepted as it is when the map is plain (its columns are the
# model columns), and otherwise rejected so that an unencoded matrix is not
# read as an encoded one.
function _model_matrix(data, X)
    map = data.preprocessing
    if X isa AbstractMatrix
        _is_plain(map) || throw(
            ArgumentError(
                "this fit was made from a table with categorical or missing-value encoding, so " *
                    "new predictors must be a table with the columns " *
                    "$(repr([v.name for v in map.variables])); to pass an already encoded matrix use " *
                    "encode_predictors on a table, got a matrix of size $(size(X))"
            )
        )
        return X
    end
    Tables.istable(X) || throw(
        ArgumentError(
            "Xnew must be an AbstractMatrix (rows are observations) or a Tables.jl table, got " *
                "$(typeof(X))"
        )
    )
    return encode_predictors(map, X)
end
