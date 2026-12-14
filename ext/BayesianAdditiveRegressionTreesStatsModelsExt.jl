# The formula interface: `bart(@formula(y ~ x1 + x2), table)`. A formula
# selects the response and the predictor columns; categorical and missing
# columns are encoded by the package's own preprocessing map (PredictorMap),
# not by StatsModels contrasts, so prediction on a new table uses the same
# map.
module BayesianAdditiveRegressionTreesStatsModelsExt

using BayesianAdditiveRegressionTrees: BayesianAdditiveRegressionTrees
using StatsModels: AbstractTerm, ConstantTerm, FormulaTerm, Term
using Tables: Tables

const BART = BayesianAdditiveRegressionTrees

_predictor_names(term::Term) = [term.sym]
_predictor_names(::ConstantTerm) = Symbol[]
_predictor_names(terms::Tuple) = reduce(vcat, map(_predictor_names, terms); init = Symbol[])
_predictor_names(term::AbstractTerm) = throw(
    ArgumentError(
        "a BART formula lists column names only (trees find interactions and transformations " *
            "themselves), got the term $term"
    )
)

"""
    bart(formula::FormulaTerm, table; kwargs...) -> BARTFit

Fit with the response and predictors named by a StatsModels formula, for
example `bart(@formula(y ~ x1 + x2 + group), table)`. The right-hand side
must list column names only; an intercept term is ignored. The selected
predictor columns are passed to `bart(table, y; kwargs...)`, so categorical
and missing values are handled by the options of `PredictorMap`, and
`predict(fit, newtable)` encodes a new table with the same map.
"""
function BART.bart(formula::FormulaTerm, data; kwargs...)
    (data isa AbstractMatrix || !Tables.istable(data)) && throw(
        ArgumentError(
            "the data of a formula must be a Tables.jl table, got $(typeof(data))"
        )
    )
    formula.lhs isa Term || throw(
        ArgumentError(
            "the left side of a BART formula must be one column, got $(formula.lhs)"
        )
    )
    response = formula.lhs.sym
    predictors = unique(_predictor_names(formula.rhs))
    isempty(predictors) && throw(
        ArgumentError(
            "a BART formula must name at least one predictor column, got $formula"
        )
    )
    response in predictors && throw(
        ArgumentError(
            "the response $response is also a predictor in $formula"
        )
    )
    columns = Tables.columns(data)
    available = Tables.columnnames(columns)
    for name in vcat(response, predictors)
        name in available || throw(
            ArgumentError(
                "the table has no column $name; its columns are $(collect(available))"
            )
        )
    end
    # `identity.` narrows a column typed to allow missing values that has none.
    y = identity.(Tables.getcolumn(columns, response))
    X = NamedTuple{Tuple(predictors)}(
        Tuple(
            Tables.getcolumn(columns, name)
                for name in predictors
        )
    )
    return BART.bart(X, y; kwargs...)
end

end # module
