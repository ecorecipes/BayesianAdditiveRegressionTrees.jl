# Columns of CategoricalArrays as categorical predictors: their declared
# levels, in their declared order, and whether they are ordered
# (src/preprocessing.jl, `PredictorMap`).
module BayesianAdditiveRegressionTreesCategoricalArraysExt

using BayesianAdditiveRegressionTrees: BayesianAdditiveRegressionTrees
using CategoricalArrays: CategoricalArray, CategoricalValue, isordered, levels, unwrap

const BART = BayesianAdditiveRegressionTrees

BART._level_string(x::CategoricalValue) = string(unwrap(x))

# Every declared level becomes a level of the variable, used or not, so that
# the coding is the one the array declares.
BART._categorical_info(column::CategoricalArray) =
    (
    levels = String[BART._level_string(level) for level in levels(column)],
    ordered = isordered(column),
)
BART._categorical_info(column::SubArray{<:Any, 1, <:CategoricalArray}) =
    BART._categorical_info(parent(column))

end # module
