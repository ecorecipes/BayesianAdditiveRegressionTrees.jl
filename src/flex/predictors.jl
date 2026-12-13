# Predictors of the categorical-subset model (milestone M9, flexBART
# sub-milestones): numeric columns binned on a frozen cutpoint grid,
# unordered categorical columns coded by level, an optional dedicated level
# for missing categorical values, network adjacency and detected nesting.
#
# Written from the approved specification design note specs/flexbart,
# sections "Predictors", "Dedicated missing level", "Network-structured
# categorical predictors" and "Nested categorical predictors", and from the
# paper it cites (Deshpande 2025, JCGS 34(3)). The package departs from the
# engine where the provenance record design note provenance/flex-subset-rules
# says so: numeric predictors keep the package's finite cutpoint grids
# instead of continuous cutpoints on a padded [-1, 1] scale (D1 to D3), the
# missing level is the last level and must be requested, and nesting is
# detected on training rows only and pair by pair.

# A categorical predictor has at most this many levels: a rule stores its
# left set as the bits of one UInt64.
const _FLEX_MAX_LEVELS = 64

# The label of the dedicated missing level.
const _FLEX_MISSING_LABEL = "missing"

#     _FlexLayout
#
# The frozen description of the predictors of a fit: for predictor `j`,
# `kind[j]` is `:numeric` (an ordered categorical column is numeric, coded by
# the position of its level) or `:categorical`; `cutpoints[j]` the grid of a
# numeric predictor; `levels[j]` the level labels of a categorical predictor
# (code `k` is `levels[j][k + 1]`); `ordered_levels[j]` the levels of an
# ordered column; `missing_code[j]` the zero-based code of the dedicated
# missing level, or -1; `adjacency[j]` the level graph of a network predictor.
# `nesting` holds the detected nested pairs: `(fine, coarse, map)` with
# `map[k + 1]` the coarse code of fine code `k`.
struct _FlexLayout
    names::Vector{String}
    kind::Vector{Symbol}
    cutpoints::Vector{Vector{Float64}}
    levels::Vector{Vector{String}}
    ordered_levels::Vector{Vector{String}}
    missing_code::Vector{Int}
    adjacency::Vector{Union{Nothing, BitMatrix}}
    nesting::Vector{Tuple{Int, Int, Vector{Int}}}
end

_flex_p(layout::_FlexLayout) = length(layout.names)
_flex_nlevels(layout::_FlexLayout, j::Integer) = length(layout.levels[j])

# The columns of a table, or of a matrix (named x1, x2, ...).
function _flex_columns(X, what::AbstractString)
    if X isa AbstractMatrix
        names = ["x$j" for j in axes(X, 2)]
        return names, [view(X, :, j) for j in axes(X, 2)]
    end
    columns, names = _table_columns(X, what)
    return names, [Tables.getcolumn(columns, Symbol(name)) for name in names]
end

function _flex_level_code(
        name::AbstractString, lookup::Dict{String, Int}, missing_code::Int,
        x, row::Integer
    )
    if ismissing(x)
        missing_code >= 0 && return missing_code
        throw(
            ArgumentError(
                "categorical column $name has a missing value at row $row; " *
                    "pass missing_level = true to give missing values their own level"
            )
        )
    end
    s = _level_string(x)
    code = get(lookup, s, -1)
    code >= 0 || throw(
        ArgumentError(
            "categorical column $name has the value $(repr(s)) at " *
                "row $row, which is not one of its levels $(sort!(collect(keys(lookup))))"
        )
    )
    return code
end

function _flex_numeric_value(name::AbstractString, x, row::Integer)
    ismissing(x) && throw(
        ArgumentError(
            "numeric column $name has a missing value at row " *
                "$row; missing numeric predictors are not supported by bart_flex (impute them " *
                "first, or declare the column categorical)"
        )
    )
    return _numeric_value(name, x, row)
end

# Fit the layout from training columns.
function _flex_layout(
        names::Vector{String}, columns::Vector, categorical::Vector{String},
        ordered::Dict{String, Vector{String}}, missing_level::Bool, cutpoints, adjacency
    )
    p = length(names)
    for name in vcat(categorical, collect(keys(ordered)))
        name in names || throw(
            ArgumentError(
                "column $name named in categorical or ordered " *
                    "is not a column of X; its columns are $names"
            )
        )
    end
    kind = Vector{Symbol}(undef, p)
    levels = [String[] for _ in 1:p]
    ordered_levels = [String[] for _ in 1:p]
    missing_code = fill(-1, p)
    numeric_columns = Int[]
    for j in 1:p
        name = names[j]
        k, labels = _classify_column(name, columns[j], categorical, ordered)
        if k === :unordered
            kind[j] = :categorical
            labels = copy(labels)
            if any(ismissing, columns[j])
                missing_level || throw(
                    ArgumentError(
                        "categorical column $name has missing " *
                            "values; pass missing_level = true to give them their own level"
                    )
                )
                _FLEX_MISSING_LABEL in labels && throw(
                    ArgumentError(
                        "categorical column " *
                            "$name has a level labelled $(repr(_FLEX_MISSING_LABEL)), which is " *
                            "reserved for the missing level"
                    )
                )
                push!(labels, _FLEX_MISSING_LABEL)
                missing_code[j] = length(labels) - 1
            end
            length(labels) >= 2 || throw(
                ArgumentError(
                    "categorical column $name has " *
                        "$(length(labels)) level(s); at least two are needed"
                )
            )
            length(labels) <= _FLEX_MAX_LEVELS || throw(
                NotImplementedError(
                    "levels of categorical column $name", string(length(labels)),
                    "at most $_FLEX_MAX_LEVELS levels per categorical predictor"
                )
            )
            levels[j] = labels
        else
            kind[j] = :numeric
            k === :ordered && (ordered_levels[j] = copy(labels))
            push!(numeric_columns, j)
        end
    end
    grids = [Float64[] for _ in 1:p]
    if !isempty(numeric_columns)
        n = length(columns[first(numeric_columns)])
        Xnum = Matrix{Float64}(undef, n, length(numeric_columns))
        for (c, j) in enumerate(numeric_columns)
            for (i, x) in enumerate(columns[j])
                Xnum[i, c] = _flex_ordered_or_numeric(names[j], ordered_levels[j], x, i)
            end
        end
        rule = cutpoints === nothing ? MidpointGrid() : cutpoints
        (rule isa Union{MidpointGrid, QuantileGrid, UniformGrid}) || throw(
            ArgumentError(
                "cutpoints must be nothing, MidpointGrid(), QuantileGrid(m) or UniformGrid(m), " *
                    "got $(repr(cutpoints))"
            )
        )
        found, _, _ = _training_cutpoints(Xnum, rule)
        for (c, j) in enumerate(numeric_columns)
            grids[j] = found[c]
        end
    end
    graphs = _flex_adjacency(names, kind, levels, missing_code, adjacency)
    return _FlexLayout(
        names, kind, grids, levels, ordered_levels, missing_code, graphs,
        Tuple{Int, Int, Vector{Int}}[]
    )
end

function _flex_ordered_or_numeric(
        name::AbstractString, ordered_levels::Vector{String}, x,
        row::Integer
    )
    isempty(ordered_levels) && return _flex_numeric_value(name, x, row)
    ismissing(x) && throw(
        ArgumentError(
            "ordered column $name has a missing value at row " *
                "$row; missing values are not supported in ordered columns"
        )
    )
    position = findfirst(==(_level_string(x)), ordered_levels)
    position === nothing && throw(
        ArgumentError(
            "ordered column $name has the value " *
                "$(repr(_level_string(x))) at row $row, which is not one of its levels " *
                "$ordered_levels"
        )
    )
    return Float64(position)
end

# The adjacency argument: `name => A` with `A` a square 0/1 (or Bool) matrix
# whose rows and columns follow the predictor's levels, or
# `name => (levels, A)` with the levels naming its rows and columns.
function _flex_adjacency(names, kind, levels, missing_code, adjacency)
    graphs = Union{Nothing, BitMatrix}[nothing for _ in names]
    adjacency === nothing && return graphs
    entries = adjacency isa AbstractDict ? collect(adjacency) :
        adjacency isa Pair ? [adjacency] : collect(adjacency)
    for entry in entries
        entry isa Pair || throw(
            ArgumentError(
                "adjacency must hold pairs name => matrix, got $(repr(entry))"
            )
        )
        name = first(entry) isa Symbol ? String(first(entry)) : first(entry)
        j = findfirst(==(name), names)
        j === nothing && throw(
            ArgumentError(
                "adjacency names column $(repr(name)), which " *
                    "is not a column of X"
            )
        )
        kind[j] === :categorical || throw(
            ArgumentError(
                "adjacency names column $name, " *
                    "which is not an unordered categorical predictor"
            )
        )
        graphs[j] === nothing || throw(ArgumentError("adjacency names column $name twice"))
        missing_code[j] >= 0 && throw(
            ArgumentError(
                "column $name has a missing level; a " *
                    "network predictor cannot have one"
            )
        )
        value = last(entry)
        given_levels, A = value isa Tuple ? (String[string(l) for l in value[1]], value[2]) :
            (levels[j], value)
        A isa AbstractMatrix || throw(
            ArgumentError(
                "the adjacency of $name must be a " *
                    "matrix, got $(typeof(A))"
            )
        )
        K = length(levels[j])
        size(A) == (K, K) || throw(
            ArgumentError(
                "the adjacency of $name must be $K x $K " *
                    "(one row and column per level), got $(size(A))"
            )
        )
        sort(given_levels) == sort(levels[j]) || throw(
            ArgumentError(
                "the adjacency of " *
                    "$name names the levels $given_levels, but the column has $(levels[j])"
            )
        )
        order = [findfirst(==(l), given_levels) for l in levels[j]]
        G = falses(K, K)
        for a in 1:K, b in 1:K
            x = A[order[a], order[b]]
            (x == 0 || x == 1) || throw(
                NotImplementedError(
                    "adjacency weights of $name",
                    repr(x), "entries 0 or 1 (an unweighted graph)"
                )
            )
            a == b && x != 0 && throw(
                ArgumentError(
                    "the adjacency of $name has a nonzero " *
                        "diagonal entry for level $(levels[j][a])"
                )
            )
            G[a, b] = x == 1
        end
        G == permutedims(G) || throw(
            ArgumentError(
                "the adjacency of $name must be " *
                    "symmetric (an undirected graph)"
            )
        )
        graphs[j] = G
    end
    return graphs
end

# Encode rows: numeric predictors as bin indices (the number of cutpoints
# strictly below the value), categorical ones as zero-based level codes.
function _flex_encode(layout::_FlexLayout, X, what::AbstractString)
    names, columns = _flex_columns(X, what)
    n = isempty(columns) ? 0 : length(columns[1])
    p = _flex_p(layout)
    codes = Matrix{Int32}(undef, n, p)
    for j in 1:p
        c = findfirst(==(layout.names[j]), names)
        c === nothing && throw(ArgumentError("$what has no column $(layout.names[j])"))
        column = columns[c]
        if layout.kind[j] === :categorical
            lookup = Dict(l => k - 1 for (k, l) in enumerate(layout.levels[j]))
            if layout.missing_code[j] >= 0
                delete!(lookup, _FLEX_MISSING_LABEL)
            end
            for (i, x) in enumerate(column)
                codes[i, j] = _flex_level_code(
                    layout.names[j], lookup, layout.missing_code[j],
                    x, i
                )
            end
        else
            grid = layout.cutpoints[j]
            for (i, x) in enumerate(column)
                v = _flex_ordered_or_numeric(layout.names[j], layout.ordered_levels[j], x, i)
                codes[i, j] = _bin_index(grid, v)
            end
        end
    end
    return codes
end

# ─── Nesting ───────────────────────────────────────────────────────────────

# Detected nested pairs among the categorical predictors, from the coded
# training rows. Predictor `a` is nested in `b` when `a` has more levels than
# `b`, every level of both occurs, and every level of `a` occurs with exactly
# one level of `b`. Pairs are examined independently.
function _flex_detect_nesting(layout::_FlexLayout, codes::Matrix{Int32})
    pairs = Tuple{Int, Int, Vector{Int}}[]
    cats = [j for j in eachindex(layout.kind) if layout.kind[j] === :categorical]
    for a in cats, b in cats
        a == b && continue
        Ka, Kb = _flex_nlevels(layout, a), _flex_nlevels(layout, b)
        Ka > Kb || continue
        map = fill(-1, Ka)
        nested = true
        seen_b = falses(Kb)
        for i in axes(codes, 1)
            la, lb = codes[i, a], codes[i, b]
            seen_b[lb + 1] = true
            if map[la + 1] == -1
                map[la + 1] = lb
            elseif map[la + 1] != lb
                nested = false
                break
            end
        end
        nested && all(>=(0), map) && all(seen_b) && push!(pairs, (a, b, map))
    end
    return pairs
end
