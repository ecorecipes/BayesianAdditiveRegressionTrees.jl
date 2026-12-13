# Random-forest imputation of the MIA model's predictors: bartMachine's
# `impute_missingness_with_rf_impute` (feature-superset gap 14).
#
# Written by the implementer role from the approved specification addendum
# design note specs/bartmachine-addendum-1 (section "Random-forest
# imputation", the algorithms of rfImpute and missForest as stated there),
# Stekhoven and Buehlmann (2012), "MissForest - non-parametric missing value
# imputation for mixed-type data", Bioinformatics 28(1), 112-118, section 2 and
# Algorithm 1, and decisions 0019 (item 4) and 0020 (item 3). No source of
# bartMachine, randomForest or missForest was read. Provenance:
# design note provenance/mia-imputation.
#
# Two imputers, as bartMachine uses them:
#
# - at fit, a proximity imputer that uses the response (randomForest's
#   rfImpute): start from the column medians, then `iterations` times grow a
#   forest of the response on the completed predictors and replace each
#   missing value by the proximity-weighted mean of the column's observed
#   values;
# - at prediction, a chained imputer without the response (missForest): the
#   new rows stacked on the training rows, mean-filled, then each incomplete
#   column in turn predicted from the others by a regression forest, until the
#   normalised change stops decreasing.
#
# The trees are grown by a forest backend, which a package extension supplies
# (DecisionTree.jl, MIT; ext/BayesianAdditiveRegressionTreesDecisionTreeExt.jl).
# The bootstrap samples, the out-of-bag sets, the proximities and both
# imputation loops are here. randomForest's normalisation of out-of-bag
# proximities is not documented (specification, "Not established" item 6); the
# package's own is stated at `_oob_proximity`. Neither imputer reproduces
# bartMachine's values draw for draw.

# ─── The forest backend ─────────────────────────────────────────────────────

abstract type _ForestBackend end

const _FOREST_BACKEND = Ref{Union{Nothing, _ForestBackend}}(nothing)

function _forest_backend()
    backend = _FOREST_BACKEND[]
    backend === nothing && throw(
        ArgumentError(
            "forest imputation needs the DecisionTree package (MIT), which grows the trees: " *
                "run `import DecisionTree` first (`using DecisionTree` would also bring its own " *
                "`predict` into scope, which clashes with this package's)"
        )
    )
    return backend
end

# A backend implements three functions:
#
# - `_forest_grow(backend, rng, X, y, classification, mtry, min_leaf)`: one
#   tree of `y` on the rows of `X` (a bootstrap sample, drawn here), trying
#   `mtry` predictors drawn at each node, with at least `min_leaf` rows per
#   leaf; a classification tree of the labels `y` (0.0 and 1.0) when
#   `classification`, otherwise a regression tree;
# - `_forest_leaves(backend, tree, X)`: the leaf of each row of `X`, as integer
#   labels that are equal exactly when two rows share a leaf;
# - `_forest_predict(backend, tree, X)`: the tree's prediction at each row
#   (the leaf mean of a regression tree).
function _forest_grow end
function _forest_leaves end
function _forest_predict end

# ─── Settings ───────────────────────────────────────────────────────────────

# The defaults of the engine's two imputers (specification, "Defaults"):
# rfImpute's `iter = 5`, `ntree = 300`; missForest's `maxiter = 10`,
# `ntree = 100`.
const _MIA_FOREST_DEFAULTS = (iterations = 5, ntree = 300, maxiter = 10, predict_ntree = 100)

function _mia_forest_settings(settings)
    settings isa NamedTuple || throw(
        ArgumentError(
            "forest_options must be a NamedTuple with some of the keys iterations, ntree, " *
                "maxiter and predict_ntree, got $(repr(settings))"
        )
    )
    for key in keys(settings)
        key in keys(_MIA_FOREST_DEFAULTS) || throw(
            ArgumentError(
                "forest_options has the unsupported key $key = $(repr(settings[key])); the keys " *
                    "are iterations, ntree, maxiter and predict_ntree"
            )
        )
    end
    s = merge(_MIA_FOREST_DEFAULTS, settings)
    return (
        iterations = _check_integer("forest_options.iterations", s.iterations; min = 1),
        ntree = _check_integer("forest_options.ntree", s.ntree; min = 1),
        maxiter = _check_integer("forest_options.maxiter", s.maxiter; min = 1),
        predict_ntree = _check_integer("forest_options.predict_ntree", s.predict_ntree; min = 1),
    )
end

# The stream of `_chain_rng` that draws the imputation forests of a fit, far
# from the chains' streams 1, 2, ...
const _MIA_IMPUTATION_STREAM = 0x0000_494d_5055_5445

# The response of the proximity imputer: the labels of a probit outcome
# (classification forests), the response of a Gaussian one (regression).
function _mia_imputation_target(y, outcome, n::Int)
    length(y) == n || throw(ArgumentError("y must have one value per row of X ($n), got $(length(y))"))
    if outcome isa ProbitOutcome
        return Float64.(_check_binary_labels(y)), true
    end
    return Float64[_check_finite("y", v) for v in y], false
end

_mia_median(v::Vector{Float64}) = (
    s = sort(v); m = length(s);
    isodd(m) ? s[(m + 1) ÷ 2] : (s[m ÷ 2] + s[m ÷ 2 + 1]) / 2
)

# ─── Out-of-bag proximities ─────────────────────────────────────────────────

# Grow `ntree` trees of `y` on bootstrap samples of the rows of `Z` and
# return the proximity of each row in `targets` to every row: the package's
# normalisation (randomForest's is not documented) is, for rows `i` and `k`,
# the fraction of the trees in which both are out of bag that put them in the
# same leaf, and 0 when they are never out of bag together. `prox[r, k]` is
# the proximity of row `targets[r]` to row `k`.
function _oob_proximity(
        backend, rng::AbstractRNG, Z::Matrix{Float64}, y::Vector{Float64},
        classification::Bool, targets::Vector{Int}; ntree::Int, mtry::Int, min_leaf::Int
    )
    n = size(Z, 1)
    same = zeros(length(targets), n)
    both = zeros(Int, length(targets), n)
    inbag = falses(n)
    boot = Vector{Int}(undef, n)
    for _ in 1:ntree
        rand!(rng, boot, 1:n)
        fill!(inbag, false)
        @inbounds for i in boot
            inbag[i] = true
        end
        tree = _forest_grow(backend, rng, Z[boot, :], y[boot], classification, mtry, min_leaf)
        leaves = _forest_leaves(backend, tree, Z)
        @inbounds for (r, i) in enumerate(targets)
            inbag[i] && continue
            li = leaves[i]
            for k in 1:n
                inbag[k] && continue
                both[r, k] += 1
                leaves[k] == li && (same[r, k] += 1)
            end
        end
    end
    prox = zeros(length(targets), n)
    @inbounds for k in 1:n, r in eachindex(targets)
        both[r, k] > 0 && (prox[r, k] = same[r, k] / both[r, k])
    end
    return prox
end

# ─── The proximity imputer (fit) ────────────────────────────────────────────

# _rf_impute(backend, rng, X, y, classification; iterations, ntree) -> Matrix{Float64}
#
# The predictors `X` (`NaN` = missing, numeric columns) completed by the
# proximity imputer that uses the response `y` (rfImpute's algorithm as the
# specification states it): each missing value starts at the median of its
# column's observed values; then, `iterations` times, a forest of `ntree` trees
# of `y` on the completed predictors gives the out-of-bag proximities, and each
# missing value of column `j` becomes the proximity-weighted mean of the
# column's observed values, all columns from that iteration's proximities.
# Regression forests (`mtry = max(floor(d/3), 1)`, at least 5 rows a leaf) for a
# numeric response, classification forests (`mtry = floor(sqrt(d))`, 1 row a
# leaf) for labels. A missing value whose row has proximity zero to every
# observed row of its column keeps its current value (rfImpute's weighted mean
# with a `1e-8` guard would give 0; a recorded divergence). Observed values are
# never changed.
function _rf_impute(
        backend, rng::AbstractRNG, X::Matrix{Float64}, y::Vector{Float64},
        classification::Bool; iterations::Int, ntree::Int
    )
    n, d = size(X)
    Z = copy(X)
    missing_cols = [j for j in 1:d if any(isnan, view(X, :, j))]
    isempty(missing_cols) && return Z
    for j in missing_cols
        observed = filter(!isnan, X[:, j])
        isempty(observed) && throw(
            ArgumentError(
                "column $j has no observed value and cannot be imputed"
            )
        )
        med = _mia_median(observed)
        for i in 1:n
            isnan(X[i, j]) && (Z[i, j] = med)
        end
    end
    mtry = classification ? max(floor(Int, sqrt(d)), 1) : max(floor(Int, d / 3), 1)
    min_leaf = classification ? 1 : 5
    targets = [i for i in 1:n if any(isnan, view(X, i, :))]
    row_of = Dict(i => r for (r, i) in enumerate(targets))
    for _ in 1:iterations
        prox = _oob_proximity(
            backend, rng, Z, y, classification, targets; ntree = ntree,
            mtry = mtry, min_leaf = min_leaf
        )
        for j in missing_cols
            observed = [k for k in 1:n if !isnan(X[k, j])]
            for i in 1:n
                isnan(X[i, j]) || continue
                r = row_of[i]
                num = 0.0
                den = 0.0
                for k in observed
                    num += prox[r, k] * X[k, j]
                    den += prox[r, k]
                end
                den > 0 && (Z[i, j] = num / den)
            end
        end
    end
    return Z
end

# ─── The chained imputer (prediction) ───────────────────────────────────────

# _miss_forest(backend, rng, Z; maxiter, ntree) -> Matrix{Float64}
#
# The numeric matrix `Z` (`NaN` = missing) completed by the chained imputer
# without a response (missForest's Algorithm 1 as the specification states
# it): a column missing in every row is left as it is (and not used); every
# other missing value starts at its column's observed mean; the incomplete
# columns are visited in increasing order of their number of missing values
# (ties in column order), and each is predicted at its missing rows by a
# regression forest (`ntree` trees on bootstrap samples of its observed rows,
# `mtry = floor(sqrt(q))` of the other columns with `q` the number of columns of
# `Z`, at least 5 rows a leaf) fitted to its observed rows on the other usable
# columns at their current values. After each pass the change
# `Σ (Z_t - Z_{t-1})² / Σ Z_t²` over the usable columns is compared with the
# previous pass's (the first with `+Inf`): when it has not decreased, the
# previous pass's matrix is returned; otherwise the passes continue up to
# `maxiter`. A column with no other usable column keeps its observed mean.
function _miss_forest(backend, rng::AbstractRNG, Z0::Matrix{Float64}; maxiter::Int, ntree::Int)
    N, q = size(Z0)
    mtry = max(floor(Int, sqrt(q)), 1)
    usable = [j for j in 1:q if !all(isnan, view(Z0, :, j))]
    Z = copy(Z0)
    for j in usable
        observed = filter(!isnan, view(Z0, :, j))
        m = sum(observed) / length(observed)
        for i in 1:N
            isnan(Z0[i, j]) && (Z[i, j] = m)
        end
    end
    counts = [count(isnan, view(Z0, :, j)) for j in usable]
    order = [usable[k] for k in sortperm(counts; alg = MergeSort) if counts[k] > 0]
    isempty(order) && return Z
    previous = Inf
    for _ in 1:maxiter
        old = copy(Z)
        for s in order
            others = [j for j in usable if j != s]
            isempty(others) && continue
            observed = [i for i in 1:N if !isnan(Z0[i, s])]
            missing_rows = [i for i in 1:N if isnan(Z0[i, s])]
            features = Z[:, others]
            target = Z0[observed, s]
            m = length(observed)
            prediction = zeros(length(missing_rows))
            boot = Vector{Int}(undef, m)
            for _ in 1:ntree
                rand!(rng, boot, 1:m)
                rows = observed[boot]
                tree = _forest_grow(
                    backend, rng, features[rows, :], target[boot], false,
                    min(mtry, length(others)), 5
                )
                prediction .+= _forest_predict(backend, tree, features[missing_rows, :])
            end
            Z[missing_rows, s] .= prediction ./ ntree
        end
        num = 0.0
        den = 0.0
        for j in usable, i in 1:N
            num += (Z[i, j] - old[i, j])^2
            den += Z[i, j]^2
        end
        change = den > 0 ? num / den : 0.0
        change < previous || return old
        previous = change
    end
    return Z
end

# The forest-imputed copies of the new rows `raw` (NaN = missing): a copy
# equals the value where it is present; when some value of a copied column is
# missing, the new rows are stacked on the training rows (with their missing
# values) and completed by the chained imputer, without the response, as
# bartMachine does at prediction. `rng = nothing` draws the forests from a
# generator seeded from the fit, so a prediction is reproducible.
function _mia_new_copies(forest::_MIAForestImputation, raw::Matrix{Float64}, rng)
    copies = raw[:, forest.sources]
    any(isnan, copies) || return copies
    generator = rng === nothing ? _chain_rng(forest.seed, _MIA_IMPUTATION_STREAM + 1) : rng
    generator isa AbstractRNG || throw(
        ArgumentError(
            "rng must be an AbstractRNG or nothing, got $(repr(rng))"
        )
    )
    stacked = vcat(raw, forest.training)
    completed = _miss_forest(
        _forest_backend(), generator, stacked; maxiter = forest.maxiter,
        ntree = forest.predict_ntree
    )
    return completed[1:size(raw, 1), forest.sources]
end
