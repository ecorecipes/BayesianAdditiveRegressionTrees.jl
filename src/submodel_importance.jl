# Variable importance by submodels of a particle-Gibbs fit (backlog gap 10,
# PyMC-BART's `compute_variable_importance`). Clean room: written from
# Quiroga, Garay, Alonso, Loyola and Martin (2022), "Bayesian additive
# regression trees for probabilistic programming", arXiv:2206.03619,
# section 3.3 and figure 3, from PyMC-BART 0.13.1's documentation, and from
# J. H. Friedman (2001), "Greedy function approximation: a gradient boosting
# machine", Ann. Statist. 29(5), section 8.2. No PyMC-BART source was read.
#
# A submodel keeps a subset S of the predictors. It is not refitted: its
# prediction at a row is that of the posterior trees with the predictors
# outside S marginalized as in Friedman's weighted traversal for partial
# dependence of a tree: at a split on a predictor in S the row follows its
# rule; at a split on a predictor outside S both branches are followed and
# their values averaged with weights proportional to the numbers of
# training rows that reach each child. (The paper describes it as pruning
# the branches of the predictors left out, "similar to the procedure to
# compute the partial dependence plots"; a black-box run of PyMC-BART 0.13.1
# reproduced its submodel predictions with this rule to 2e-15, the record is
# on the M9 particle-Gibbs page.) With S all predictors it is the tree's
# prediction; with S empty, the mean of the tree over the training rows.
#
# A submodel is scored by the squared Pearson correlation (R²) between its
# predictions at the rows and those of the full model, each from a posterior
# draw drawn uniformly with replacement and the two draws independent, so
# that the full model scored against itself gives the reference level of
# the posterior's own variation (the dashed line of PyMC-BART's plot). The
# submodels are nested; the order in which predictors enter is
#
# - `:vi`: decreasing number of splits on the predictor in the saved trees;
# - `:backward`: backward elimination: from all predictors, repeatedly drop
#   the predictor whose removal leaves the submodel with the largest mean
#   R² (common draws for the candidates of a step), until one is left; the
#   predictors enter in the reverse order of their removal;
# - `:backward_vi`: the same with the `fixed` predictors of most splits
#   never removed; they enter first, by splits.
#
# PyMC-BART's documentation states the removal rule ambiguously ("removes
# the one with the lowest R²"); the rule above is the usual definition of
# backward elimination (the predictor whose loss costs least goes), and its
# `backward` and `backward_VI` methods raise an error in 0.13.1 on a
# one-output model, so they could not be compared.

const _SUBMODEL_METHODS = (:vi, :backward, :backward_vi)

"""
    submodel_importance(fit::ParticleGibbsFit; X = nothing, method = :vi, fixed = 0,
                        samples = 50, level = 0.94, output = 1, seed = 1, rng = nothing)
        -> (; names, ranking, r2, r2_mean, r2_lower, r2_upper, predictions,
              reference, method)

Variable importance by nested submodels, as PyMC-BART's
`compute_variable_importance`: predictors enter one at a time, and each
submodel is scored by how well its predictions agree with the full model's.

A submodel keeping the predictors in a set `S` is not refitted: its
prediction is that of the saved trees with the other predictors
marginalized (at a split on a predictor outside `S` both branches are
followed and averaged with weights proportional to their numbers of
training rows, Friedman's partial-dependence traversal). Its score is the
squared Pearson correlation `R²` between its predictions at the rows of `X`
(default the training rows) and the full model's, each computed from a
posterior draw chosen uniformly with replacement, independently; `samples`
pairs per submodel. The full model scored the same way gives the level that
the posterior's own variation allows (the last column). A submodel whose
predictions are constant at the rows scores 0.

The order in which predictors enter (`ranking`, column indices):

- `method = :vi`: by decreasing number of splits on the predictor in the
  saved trees (ties by column);
- `:backward`: backward elimination: starting from all predictors, the one
  whose removal leaves the largest mean `R²` is dropped, until one is left;
  they enter in the reverse order;
- `:backward_vi`: backward elimination that never removes the `fixed`
  predictors with most splits (`1 <= fixed < p`); they enter first.

`fixed` must be 0 for the other methods.

Returns, with `p` predictors: `names` (the column names), `ranking`, `r2`
(`samples × p`: column `k` scores the submodel of the first `k` predictors
of `ranking`), `r2_mean`, `r2_lower` and `r2_upper` (equal-tailed `level`
interval of each column; PyMC-BART reports a highest-density interval),
`predictions` (`samples × nrows × p`, the submodels' predictions) and
`reference` (`samples × nrows`, the full model's, one row per column of
`r2`'s pairs) for scatter plots, and `method`. With several outputs,
`output` selects the one scored (its own trees when they are separate).
The draws are chosen with `seed` (default 1, so a call is reproducible) or
`rng`.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = hcat(collect(range(0, 1; length = 40)), repeat([0.0, 1.0], 20));

julia> y = sin.(4 .* X[:, 1]);

julia> fit = bart_particle_gibbs(X, mu -> -sum(abs2, y .- mu) / 0.02; leaf_sd = 0.3,
           ntrees = 10, nburn = 100, nsave = 100, seed = 1);

julia> vi = submodel_importance(fit);

julia> vi.ranking[1], vi.r2_mean[1] > 0.9
(1, true)
```
"""
function submodel_importance(
        fit::ParticleGibbsFit{T}; X = nothing, method = :vi,
        fixed = 0, samples = 50, level = 0.94, output = 1, seed = nothing,
        rng = nothing
    ) where {T}
    _check_choice("method", method, _SUBMODEL_METHODS)
    _pg_is_linear(fit) && throw(
        NotImplementedError(
            "submodel_importance of a particle-Gibbs fit with linear leaves", "a fit with basis",
            "fits with constant leaves (the weighted traversal of a linear leaf would need the " *
                "basis at every row and is not implemented)"
        )
    )
    # The predictors of the fit: binned (cutpoint rules) or coded (subset
    # rules, src/pgbart_subset.jl), with the routing of a row at a node.
    subset = _pg_is_subset(fit)
    names, training, rule = if subset
        prior = fit.ensemble.prior
        (prior.layout.names, fit.ensemble.codes, prior.numeric)
    else
        (fit.ensemble.data.feature_names, fit.ensemble.data.bins, nothing)
    end
    p = size(training, 2)
    nfixed = _check_integer("fixed", fixed; min = 0)
    if method === :backward_vi
        1 <= nfixed < p || throw(
            ArgumentError(
                "fixed must satisfy 1 <= fixed < $p (the number of predictors) with " *
                    "method = :backward_vi, got $(repr(fixed))"
            )
        )
    else
        nfixed == 0 || throw(
            ArgumentError(
                "fixed applies to method = :backward_vi only, got fixed = $(repr(fixed)) " *
                    "with method = $(repr(method))"
            )
        )
    end
    S = _check_integer("samples", samples; min = 1)
    probability = _check_level(level)
    o = _check_integer("output", output; min = 1)
    o <= fit.noutputs || throw(
        ArgumentError(
            "output must be at most noutputs = $(fit.noutputs), got $(repr(output))"
        )
    )
    # Randomness that is an implementation detail of a reported quantity is
    # seeded by default.
    stream = _resolve_stream(seed === nothing && rng === nothing ? 1 : seed, rng, 1)[1]
    bins = X === nothing ? training :
        subset ? _flex_encode(fit.ensemble.prior.layout, X, "X") :
        bin_predictors(fit.ensemble.data, X)
    nrows = size(bins, 1)
    nrows >= 2 || throw(
        ArgumentError(
            "the R² of a submodel needs at least two rows, got $nrows"
        )
    )
    m = fit.ensemble.ntrees
    forests = _pg_forests(fit)
    trees_of(d) = view(forests[d], ((o - 1) * m + 1):(o * m))
    ndraws = length(forests)
    # Training-row counts of every node of every tree of a draw, on demand.
    counts = Dict{Int, Vector{Vector{Int}}}()
    node_counts(d) = get!(counts, d) do
        [_submodel_node_counts(tree, training, rule) for tree in trees_of(d)]
    end
    predict_draw!(out, d, keep) = _submodel_predict!(
        out, trees_of(d), node_counts(d),
        bins, keep, rule
    )
    # The reference: full-model predictions at independent draws.
    reference = zeros(Float64, S, nrows)
    everything = trues(p)
    row = zeros(Float64, nrows)
    for t in 1:S
        predict_draw!(row, rand(stream, 1:ndraws), everything)
        reference[t, :] = row
    end
    all(t -> _submodel_variance(view(reference, t, :)) > 0, 1:S) || throw(
        ArgumentError(
            "the full model's predictions are constant at the rows in a sampled draw; R² " *
                "is not defined"
        )
    )
    function score!(predictions, keep, draws)
        scores = zeros(S)
        for t in 1:S
            predict_draw!(row, draws[t], keep)
            predictions === nothing || (predictions[t, :] = row)
            scores[t] = _submodel_r2(row, view(reference, t, :))
        end
        return scores
    end
    # Split counts of each predictor in the saved trees of the output.
    splits = zeros(Int, p)
    for d in 1:ndraws, tree in trees_of(d), node in _submodel_internal(tree)
        splits[_submodel_variable(tree, node)] += 1
    end
    by_splits = sortperm(splits; rev = true, alg = MergeSort)
    ranking = if method === :vi
        by_splits
    else
        keep_fixed = method === :backward_vi ? by_splits[1:nfixed] : Int[]
        current = trues(p)
        removed = Int[]
        floor = max(length(keep_fixed), 1)
        while count(current) > floor
            draws = rand(stream, 1:ndraws, S)
            best, best_r2 = 0, -Inf
            for v in 1:p
                (current[v] && !(v in keep_fixed)) || continue
                current[v] = false
                mean_r2 = sum(score!(nothing, current, draws)) / S
                current[v] = true
                mean_r2 > best_r2 && ((best, best_r2) = (v, mean_r2))
            end
            current[best] = false
            push!(removed, best)
        end
        remaining = method === :backward_vi ? keep_fixed : findall(current)
        vcat(remaining, reverse(removed))
    end
    r2 = zeros(S, p)
    predictions = zeros(Float64, S, nrows, p)
    keep = falses(p)
    for k in 1:p
        keep[ranking[k]] = true
        draws = rand(stream, 1:ndraws, S)
        r2[:, k] = score!(view(predictions, :, :, k), keep, draws)
    end
    tail = (1 - probability) / 2
    lower = zeros(p)
    upper = zeros(p)
    for k in 1:p
        sorted = sort(r2[:, k])
        lower[k] = _sorted_quantile(sorted, tail)
        upper[k] = _sorted_quantile(sorted, 1 - tail)
    end
    return (
        names = copy(names), ranking = ranking, r2 = r2,
        r2_mean = vec(sum(r2; dims = 1)) ./ S, r2_lower = lower, r2_upper = upper,
        predictions = predictions, reference = reference, method = method,
    )
end

# The two tree types: a `Tree` with cutpoint rules on bins (`rule` is
# `nothing`), and a `_FlexTree` with cutpoint or subset rules on codes
# (`rule` is the vector of which predictors are numeric).
_submodel_isleaf(tree::Tree, node::Integer) = _is_leaf(tree, node)
_submodel_isleaf(tree::_FlexTree, node::Integer) = _flex_isleaf(tree, node)
_submodel_variable(tree::Tree, node::Integer) = tree.variable[node]
_submodel_variable(tree::_FlexTree, node::Integer) = Int(tree.var[node])
_submodel_internal(tree::Tree) = internal_nodes(tree)
_submodel_internal(tree::_FlexTree) =
    (node for node in eachindex(tree.used) if tree.used[node] && !_flex_isleaf(tree, node))
_submodel_left(tree::Tree, node::Integer, rows::AbstractMatrix, i::Integer, ::Nothing) =
    _routes_left(rows[i, tree.variable[node]], tree.cutpoint[node])
_submodel_left(
    tree::_FlexTree, node::Integer, rows::AbstractMatrix, i::Integer,
    numeric::Vector{Bool}
) = _flex_goes_left(tree, node, rows, i, numeric)

# The number of training rows reaching every node of a tree.
function _submodel_node_counts(tree, bins::AbstractMatrix, rule = nothing)
    counts = zeros(Int, length(tree.parent))
    for i in axes(bins, 1)
        node = 1
        counts[node] += 1
        while !_submodel_isleaf(tree, node)
            node = _submodel_left(tree, node, bins, i, rule) ? tree.left[node] :
                tree.right[node]
            counts[node] += 1
        end
    end
    return counts
end

# The submodel's prediction at every row: the sum over trees of the
# traversal that marginalizes the predictors outside `keep`.
function _submodel_predict!(
        out::Vector{Float64}, trees, counts, bins::AbstractMatrix,
        keep::AbstractVector{Bool}, rule = nothing
    )
    fill!(out, 0.0)
    for (tree, c) in zip(trees, counts), i in axes(bins, 1)
        out[i] += _submodel_value(tree, c, bins, i, keep, 1, rule)
    end
    return out
end

function _submodel_value(
        tree, counts::Vector{Int}, bins::AbstractMatrix, i::Int,
        keep::AbstractVector{Bool}, node::Integer, rule = nothing
    )
    while !_submodel_isleaf(tree, node)
        v = _submodel_variable(tree, node)
        l, r = tree.left[node], tree.right[node]
        if keep[v]
            node = _submodel_left(tree, node, bins, i, rule) ? l : r
        else
            nl, nr = counts[l], counts[r]
            # No training row reaches either child: this cannot occur under
            # legal cutpoint rules, but can under subset rules, whose prior
            # does not look at the rows; the children are weighed equally.
            wl = nl + nr == 0 ? 0.5 : nl / (nl + nr)
            return wl * _submodel_value(tree, counts, bins, i, keep, l, rule) +
                (1 - wl) * _submodel_value(tree, counts, bins, i, keep, r, rule)
        end
    end
    return Float64(tree.value[node])
end

function _submodel_variance(x)
    mean = sum(x) / length(x)
    return sum(v -> abs2(v - mean), x)
end

# The squared Pearson correlation; 0 when `a` is constant (the reference is
# checked not to be).
function _submodel_r2(a::AbstractVector, b::AbstractVector)
    ma = sum(a) / length(a)
    mb = sum(b) / length(b)
    sab = 0.0
    saa = 0.0
    sbb = 0.0
    for i in eachindex(a, b)
        da, db = a[i] - ma, b[i] - mb
        sab += da * db
        saa += da * da
        sbb += db * db
    end
    saa > 0 || return 0.0
    # Rounding can put the square of a correlation of 1 just above 1 (two
    # identical draws); it is at most 1.
    return min(sab^2 / (saa * sbb), 1.0)
end
