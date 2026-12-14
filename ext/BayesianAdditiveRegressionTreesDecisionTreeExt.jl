# The forest backend of the MIA model's random-forest imputation
# (src/mia_imputation.jl, `bart_mia(...; impute_forest = true)`): single trees
# grown by DecisionTree.jl (MIT; pure Julia, no binary dependency), on the
# bootstrap samples that the package draws. The package computes the
# bootstrap and out-of-bag sets, the proximities and both imputation loops;
# this extension only grows a tree, routes rows to its leaves and predicts.
#
# The leaf of a row is found by walking `Root.node` with DecisionTree's own
# rule (`x[featid] < featval` goes left, as `apply_tree` does), so it relies
# on the layout of `Root`, `Node` and `Leaf` of DecisionTree 0.12 (the compat
# bound).
module BayesianAdditiveRegressionTreesDecisionTreeExt

using BayesianAdditiveRegressionTrees: BayesianAdditiveRegressionTrees
import DecisionTree
using Random: AbstractRNG

const BART = BayesianAdditiveRegressionTrees

struct DecisionTreeBackend <: BART._ForestBackend end

# Regression: the mean-squared-error tree; classification: the Gini tree of
# the 0/1 labels (randomForest's criterion). `min_samples_split = 2`, no depth
# limit, no minimum purity gain.
function BART._forest_grow(
        ::DecisionTreeBackend, rng::AbstractRNG, X::Matrix{Float64},
        y::Vector{Float64}, classification::Bool, mtry::Int, min_leaf::Int
    )
    if classification
        return DecisionTree.build_tree(
            round.(Int, y), X, mtry, -1, min_leaf, 2, 0.0;
            loss = DecisionTree.util.gini, rng = rng, impurity_importance = false
        )
    end
    return DecisionTree.build_tree(
        y, X, mtry, -1, min_leaf, 2, 0.0; rng = rng,
        impurity_importance = false
    )
end

function _leaf(node, X::Matrix{Float64}, i::Int)
    while node isa DecisionTree.Node
        node = (node.featid == 0 || X[i, node.featid] < node.featval) ? node.left : node.right
    end
    return node
end

function BART._forest_leaves(::DecisionTreeBackend, tree::DecisionTree.Root, X::Matrix{Float64})
    ids = IdDict{Any, Int}()
    out = Vector{Int}(undef, size(X, 1))
    for i in axes(X, 1)
        out[i] = get!(ids, _leaf(tree.node, X, i), length(ids) + 1)
    end
    return out
end

BART._forest_predict(::DecisionTreeBackend, tree::DecisionTree.Root, X::Matrix{Float64}) =
    Float64[_leaf(tree.node, X, i).majority for i in axes(X, 1)]

function __init__()
    BART._FOREST_BACKEND[] = DecisionTreeBackend()
    return nothing
end

end # module
