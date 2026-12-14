# bartMachine's workflow functions on refits of the MIA model
# (feature-superset gap 14): inclusion proportions over replicates
# (`investigate_var_importance`), cross-validated permutation selection
# (`var_selection_by_permute_cv`), out-of-sample error against the number of
# trees (`rmse_by_num_trees`), the covariate permutation test
# (`cov_importance_test`), the linearity test (`linearity_test`) and the
# residual diagnostics (`check_bart_error_assumptions`).
#
# Written by the implementer role from the approved specification
# design note specs/bartmachine and its addendum 1 (sections "Workflow
# functions"), Kapelner and Bleich (2016), "bartMachine", Journal of
# Statistical Software 70(4), sections 4.3, 4.6 and 4.9, Bleich, Kapelner,
# George and Jensen (2014), Annals of Applied Statistics 8(3), section 3.5
# (BART-Best), decision 0020 item 4 (a covariate set is permuted jointly), and
# Royston (1992, 1995) for the Shapiro-Wilk test. No source of bartMachine or
# of R's shapiro.test was read. Provenance: design note provenance/mia-workflow.
#
# Where the package departs from bartMachine on purpose (joint permutation;
# null statistics computed like the observed one; valid permutation p-values;
# refits that keep the interaction constraints; seeded refits) is recorded in
# design note parity/bartmachine.

# ─── Shared pieces ──────────────────────────────────────────────────────────

# The design keywords of the workflow functions, passed to `_mia_design`.
function _mia_workflow_design(
        X, y, keywords, realized::UInt64; missing_indicators::Bool,
        impute_mean::Bool, impute_forest::Bool, forest_options, feature_names
    )
    return _mia_design(
        X, feature_names, missing_indicators; y = y,
        outcome = keywords.outcome, impute_mean = impute_mean, impute_forest = impute_forest,
        forest_settings = forest_options, seed = realized
    )
end

# A matrix with `missing` where `raw` holds NaN, the input form of `bart_mia`.
_mia_as_missing(raw::AbstractMatrix{Float64}) =
    Matrix{Union{Missing, Float64}}([isnan(x) ? missing : x for x in raw])

_mia_seed(realized::UInt64, stream::Integer) = rand(_chain_rng(realized, stream), UInt64)

# The in-sample statistic of a fit: the pseudo-R² of the posterior mean
# against the fitted response (Gaussian), or the share of training rows whose
# posterior mean probability, thresholded at 1/2, gives the wrong label
# (probit).
function _mia_insample_statistic(fit::MIAFit)
    f = fitted(fit)
    t = fit.y
    if fit.outcome === :probit
        return count(i -> (f[i] > 0.5) != (t[i] == 1), eachindex(t)) / length(t)
    end
    m = sum(t) / length(t)
    return 1 - sum(abs2, t .- f) / sum(abs2, t .- m)
end

# ─── Inclusion proportions over replicates ──────────────────────────────────

"""
    inclusion_replicates(X, y; nreplicates = 5, ntrees = 20, unit = :splits,
                         missing_indicators = false, impute_mean = false,
                         impute_forest = false, forest_options = (;),
                         feature_names = nothing, seed = nothing, rng = nothing,
                         kwargs...) -> (; names, proportions, mean, sd, ranking)

Variable inclusion proportions averaged over refits, as bartMachine's
`investigate_var_importance` (Kapelner and Bleich 2016, section 4.10): the
[`bart_mia`](@ref) model is fitted `nreplicates` times with `ntrees` trees,
and the pooled inclusion proportions of [`variable_inclusion`](@ref
variable_inclusion(::MIAFit)) (`unit = :splits` or `:trees`) of each refit
are the rows of `proportions` (`nreplicates × p`). `mean` and `sd` are their
mean and standard deviation over refits (divisor `nreplicates - 1`; `NaN`
for one replicate), in model-matrix order; `ranking` lists `(name, mean, sd)`
by decreasing mean. bartMachine's plotted interval is
`mean ± 1.96 sd / sqrt(nreplicates)`.

Unlike bartMachine, every replicate is a refit (none reuses a fit), each with
its own seed derived from `seed`, and the refits keep `interaction_constraints`
when they are given. The other keywords set the refits and the design as in
[`permutation_selection`](@ref), with `sigest = :ols` by default.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = [collect(0.0:0.1:3.0) range(1.0, 0.0; length = 31)];

julia> imp = inclusion_replicates(X, sin.(X[:, 1]); nreplicates = 2, ntrees = 5,
                                  nburn = 10, nsave = 10, seed = 1);

julia> size(imp.proportions), imp.names
((2, 2), ["x1", "x2"])
```
"""
function inclusion_replicates(
        X, y::AbstractVector; nreplicates = 5, ntrees = 20,
        unit::Symbol = :splits, missing_indicators::Bool = false, impute_mean::Bool = false,
        impute_forest::Bool = false, forest_options = (;), feature_names = nothing,
        seed = nothing, rng = nothing, kwargs...
    )
    reps = _check_integer("nreplicates", nreplicates; min = 1)
    _check_option("unit", unit, (:splits, :trees))
    keywords = _mia_refit_keywords(ntrees, (; sigest = :ols, kwargs...))
    realized = _resolve_seed(seed, rng)
    design = _mia_workflow_design(
        X, y, keywords, realized; missing_indicators,
        impute_mean, impute_forest, forest_options, feature_names
    )
    length(y) == size(design.X, 1) || throw(
        ArgumentError(
            "y must have one value per row of X ($(size(design.X, 1))), got $(length(y))"
        )
    )
    seeds = UInt64[_mia_seed(realized, i) for i in 1:reps]
    results = _mia_refits(
        fit -> variable_inclusion(fit; unit = unit).pooled_proportion,
        design, Any[y for _ in 1:reps], seeds, keywords
    )
    p = length(design.names)
    proportions = Matrix{Float64}(undef, reps, p)
    for r in 1:reps
        proportions[r, :] .= results[r]
    end
    means = vec(sum(proportions; dims = 1)) ./ reps
    sds = reps == 1 ? fill(NaN, p) :
        [sqrt(sum(abs2, view(proportions, :, j) .- means[j]) / (reps - 1)) for j in 1:p]
    ranking = [(name = design.names[j], mean = means[j], sd = sds[j]) for j in 1:p]
    sort!(ranking; by = r -> -r.mean, alg = MergeSort)
    return (
        names = copy(design.names), proportions = proportions, mean = means, sd = sds,
        ranking = ranking,
    )
end

# ─── Cross-validated permutation selection (BART-Best) ──────────────────────

const _SELECTION_METHODS = (:local, :global_max, :global_se)

"""
    permutation_selection_cv(X, y; nfolds = 5, folds = nothing, nreplicates = 5,
                             npermutations = 100, ntrees = 20, alpha = 0.05,
                             ntrees_prediction = 50, missing_indicators = false,
                             impute_mean = false, impute_forest = false,
                             forest_options = (;), feature_names = nothing,
                             seed = nothing, rng = nothing, kwargs...)
        -> (; best_method, selected, fold_errors, total_errors, folds, selection)

Cross-validated choice among the three thresholds of
[`permutation_selection`](@ref) (Bleich et al. 2014, section 3.5,
"BART-Best"; bartMachine's `var_selection_by_permute_cv`). For each fold:

1. [`permutation_selection`](@ref) (with `nreplicates`, `npermutations`,
   `ntrees`, `alpha`) is run on the training rows of the fold;
2. for each threshold, a [`bart_mia`](@ref) model with `ntrees_prediction`
   trees, uniform covariate weights and no interaction constraints is fitted
   on the training rows to the selected model-matrix columns only, and its
   squared prediction error is summed over the held-out rows (the error of the
   training mean when the threshold selects nothing).

The threshold with the smallest error summed over folds wins (ties in the
order local, global max, global SE); selection is rerun on all rows and that
threshold's columns are returned, sorted by name, as `selected`.
`best_method` is `:local`, `:global_max` or `:global_se`; `fold_errors` is
`nfolds × 3` and `total_errors` its column sums, in that order; `selection`
is the [`PermutationSelection`](@ref) on all rows.

Folds: `folds` is a vector of fold labels `1, ..., nfolds` (each used), or by
default a random assignment of nearly equal sizes drawn from `seed`. The
design (indicators and imputation) of each fold is built from its training
rows only. Gaussian outcomes only (the held-out error is a squared error).
The other keywords set every refit as in [`permutation_selection`](@ref).

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = [collect(0.0:0.05:2.95) range(1.0, 0.0; length = 60)];

julia> cv = permutation_selection_cv(X, sin.(X[:, 1]); nfolds = 2, nreplicates = 1,
                                     npermutations = 4, ntrees = 5, ntrees_prediction = 5,
                                     nburn = 10, nsave = 10, seed = 1);

julia> cv.best_method in (:local, :global_max, :global_se), size(cv.fold_errors)
(true, (2, 3))
```
"""
function permutation_selection_cv(
        X, y::AbstractVector; nfolds = 5, folds = nothing,
        nreplicates = 5, npermutations = 100, ntrees = 20, alpha = 0.05, ntrees_prediction = 50,
        missing_indicators::Bool = false, impute_mean::Bool = false, impute_forest::Bool = false,
        forest_options = (;), feature_names = nothing, seed = nothing, rng = nothing, kwargs...
    )
    reps = _check_integer("nreplicates", nreplicates; min = 1)
    perms = _check_integer("npermutations", npermutations; min = 2)
    level = _check_open_unit("alpha", alpha)
    mpred = _check_integer("ntrees_prediction", ntrees_prediction; min = 1)
    keywords = _mia_refit_keywords(ntrees, kwargs)
    keywords.outcome isa GaussianOutcome || throw(
        ArgumentError(
            "permutation_selection_cv takes a Gaussian outcome (its held-out error is a squared " *
                "error), got $(repr(keywords.outcome))"
        )
    )
    realized = _resolve_seed(seed, rng)
    raw, names = _mia_input(X, feature_names)
    n = size(raw, 1)
    length(y) == n || throw(ArgumentError("y must have one value per row of X ($n), got $(length(y))"))
    yv = Float64[_check_finite("y", v) for v in y]
    if folds === nothing
        k = _check_integer("nfolds", nfolds; min = 2)
        k <= n || throw(ArgumentError("nfolds must be at most the number of rows ($n), got $k"))
        labels = Vector{Int}(undef, n)
        order = randperm(_chain_rng(realized, 1), n)
        for (i, row) in enumerate(order)
            labels[row] = mod1(i, k)
        end
    else
        (folds isa AbstractVector{<:Integer} && length(folds) == n) || throw(
            ArgumentError(
                "folds must be a vector of one integer fold label per row ($n), got " *
                    "$(repr(folds))"
            )
        )
        k = maximum(folds)
        (minimum(folds) == 1 && all(f -> any(==(f), folds), 1:k) && k >= 2) ||
            throw(
            ArgumentError(
                "folds must use every label 1, ..., k for some k >= 2, got " *
                    "the labels $(sort(unique(folds)))"
            )
        )
        labels = Int.(folds)
    end
    design_kw = (;
        missing_indicators, impute_mean, impute_forest,
        forest_settings = forest_options,
    )
    errors = zeros(k, 3)
    pred_kw = merge(
        keywords, (;
            ntrees = mpred, covariate_weights = nothing,
            interaction_constraints = nothing,
        )
    )
    for f in 1:k
        train = findall(!=(f), labels)
        test = findall(==(f), labels)
        length(train) >= 2 || throw(ArgumentError("fold $f leaves fewer than two training rows"))
        fold_seed = _mia_seed(realized, 1 + f)
        design = _mia_design_raw(
            raw[train, :], names, missing_indicators; y = yv[train],
            outcome = keywords.outcome, impute_mean = impute_mean,
            impute_forest = impute_forest, forest_settings = forest_options, seed = fold_seed
        )
        sel = _permutation_selection(design, yv[train], reps, perms, level, keywords, fold_seed)
        Xtest = _mia_new_rows(design, _mia_as_missing(raw[test, :]))
        for (m, method) in enumerate(_SELECTION_METHODS)
            chosen = getfield(sel, method === :local ? Symbol("local") : method)
            if isempty(chosen)
                prediction = fill(sum(yv[train]) / length(train), length(test))
            else
                cols = [findfirst(==(c), design.names) for c in chosen]
                sub = _MIADesign(design.X[:, cols], design.names[cols], design.names[cols], Int[])
                fit = _mia_fit(
                    sub, yv[train]; pred_kw...,
                    seed = _mia_seed(realized, 1 + k + 3 * (f - 1) + m)
                )
                prediction = _mia_output(fit, _mia_forest_values(fit, Xtest[:, cols]), false)
            end
            errors[f, m] = sum(abs2, yv[test] .- prediction)
        end
    end
    totals = vec(sum(errors; dims = 1))
    best = argmin(totals)   # the first minimum: ties in the order local, global max, global SE
    method = _SELECTION_METHODS[best]
    full_seed = _mia_seed(realized, 2 + 4k)
    design = _mia_design_raw(
        raw, names, missing_indicators; y = yv, outcome = keywords.outcome,
        impute_mean = impute_mean, impute_forest = impute_forest,
        forest_settings = forest_options, seed = full_seed
    )
    selection = _permutation_selection(design, yv, reps, perms, level, keywords, full_seed)
    chosen = sort(getfield(selection, method === :local ? Symbol("local") : method))
    return (
        best_method = method, selected = chosen, fold_errors = errors,
        total_errors = totals, folds = labels, selection = selection,
    )
end

# ─── Out-of-sample error against the number of trees ────────────────────────

"""
    rmse_by_ntrees(X, y; ntrees = [5, 10, 20, 30, 40, 50, 100, 150, 200],
                   nreplicates = 4, holdout = 0.3, missing_indicators = false,
                   impute_mean = false, impute_forest = false, forest_options = (;),
                   feature_names = nothing, seed = nothing, rng = nothing, kwargs...)
        -> (; ntrees, rmse, mean, sd, holdout)

The root mean squared error of [`bart_mia`](@ref) fits against the number of
trees, as bartMachine's `rmse_by_num_trees` (Kapelner and Bleich 2016, section
4.4) shows it. For each of `nreplicates` replicates, a random fraction
`holdout` of the rows (rounded, at least one) is held out; for each number of
trees in `ntrees` a model is fitted on the other rows and its posterior mean
predicts the held-out rows. `rmse` is `nreplicates × length(ntrees)`; `mean`
and `sd` (divisor `nreplicates - 1`, `NaN` for one replicate) are over
replicates. With `holdout = 0` the error is in-sample (the fit's own rows).
The split and every fit draw from generators derived from `seed`; the design
of each replicate is built from its training rows. The grid and the
replicate count are the package's choices for this function, which the
specification does not cover; Gaussian outcomes only. The other keywords set
every fit as in [`permutation_selection`](@ref) (with `sigest = :ols`).

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.0:0.05:2.95), :, 1);

julia> r = rmse_by_ntrees(X, sin.(X[:, 1]); ntrees = [2, 5], nreplicates = 2,
                          nburn = 10, nsave = 20, seed = 1);

julia> size(r.rmse), all(>(0), r.mean)
((2, 2), true)
```
"""
function rmse_by_ntrees(
        X, y::AbstractVector; ntrees = [5, 10, 20, 30, 40, 50, 100, 150, 200],
        nreplicates = 4, holdout = 0.3, missing_indicators::Bool = false,
        impute_mean::Bool = false, impute_forest::Bool = false, forest_options = (;),
        feature_names = nothing, seed = nothing, rng = nothing, kwargs...
    )
    reps = _check_integer("nreplicates", nreplicates; min = 1)
    (ntrees isa AbstractVector && !isempty(ntrees)) || throw(
        ArgumentError(
            "ntrees must be a non-empty vector of tree counts, got $(repr(ntrees))"
        )
    )
    grid = Int[_check_integer("ntrees", m; min = 1) for m in ntrees]
    (holdout isa Real && 0 <= holdout < 1) || throw(
        ArgumentError(
            "holdout must be a fraction in [0, 1), got $(repr(holdout))"
        )
    )
    keywords = _mia_refit_keywords(1, (; sigest = :ols, kwargs...))
    keywords.outcome isa GaussianOutcome || throw(
        ArgumentError(
            "rmse_by_ntrees takes a Gaussian outcome, got $(repr(keywords.outcome))"
        )
    )
    realized = _resolve_seed(seed, rng)
    raw, names = _mia_input(X, feature_names)
    n = size(raw, 1)
    length(y) == n || throw(ArgumentError("y must have one value per row of X ($n), got $(length(y))"))
    yv = Float64[_check_finite("y", v) for v in y]
    nout = holdout == 0 ? 0 : max(1, round(Int, holdout * n))
    n - nout >= 2 || throw(ArgumentError("holdout = $holdout leaves fewer than two training rows"))
    rmse = zeros(reps, length(grid))
    for r in 1:reps
        order = randperm(_chain_rng(realized, r), n)
        test = nout == 0 ? collect(1:n) : sort(order[1:nout])
        train = nout == 0 ? collect(1:n) : sort(order[(nout + 1):end])
        design_seed = _mia_seed(realized, reps + r)
        design = _mia_design_raw(
            raw[train, :], names, missing_indicators; y = yv[train],
            outcome = keywords.outcome, impute_mean = impute_mean,
            impute_forest = impute_forest, forest_settings = forest_options, seed = design_seed
        )
        Xtest = _mia_new_rows(design, _mia_as_missing(raw[test, :]))
        for (g, m) in enumerate(grid)
            fit = _mia_fit(
                design, yv[train]; merge(keywords, (; ntrees = m))...,
                seed = _mia_seed(realized, 2reps + (r - 1) * length(grid) + g)
            )
            prediction = _mia_output(fit, _mia_forest_values(fit, Xtest), false)
            rmse[r, g] = sqrt(sum(abs2, yv[test] .- prediction) / length(test))
        end
    end
    means = vec(sum(rmse; dims = 1)) ./ reps
    sds = reps == 1 ? fill(NaN, length(grid)) :
        [sqrt(sum(abs2, view(rmse, :, g) .- means[g]) / (reps - 1)) for g in eachindex(grid)]
    return (ntrees = grid, rmse = rmse, mean = means, sd = sds, holdout = Float64(holdout))
end

# ─── The covariate permutation test ─────────────────────────────────────────

# The model-matrix columns derived from the input columns `inputs`: the
# predictors themselves, their forest-imputed copies and their indicators.
function _mia_derived_columns(design::_MIADesign, inputs::Vector{Int})
    d = length(design.input_names)
    copies = design.forest === nothing ? Int[] : design.forest.sources
    cols = copy(inputs)
    for (k, j) in enumerate(copies)
        j in inputs && push!(cols, d + k)
    end
    for (k, j) in enumerate(design.indicator_sources)
        j in inputs && push!(cols, d + length(copies) + k)
    end
    return sort!(cols)
end

function _mia_resolve_covariates(covariates, input_names::Vector{String})
    covariates === nothing && return nothing
    list = covariates isa Union{AbstractVector, Tuple} ? covariates : (covariates,)
    isempty(list) && throw(
        ArgumentError(
            "covariates must be nothing or a non-empty list of " *
                "predictors (numbers or names)"
        )
    )
    out = Int[]
    for c in list
        if c isa Integer && !(c isa Bool)
            1 <= c <= length(input_names) || throw(
                ArgumentError(
                    "covariates holds the predictor number $c; the predictors are 1, ..., " *
                        "$(length(input_names)) ($(join(input_names, ", ")))"
                )
            )
            push!(out, Int(c))
        elseif c isa Union{AbstractString, Symbol}
            k = findfirst(==(String(c)), input_names)
            k === nothing && throw(
                ArgumentError(
                    "covariates holds $(repr(String(c))), which is not a predictor; the " *
                        "predictors are $(join(input_names, ", "))"
                )
            )
            push!(out, k)
        else
            throw(
                ArgumentError(
                    "covariates holds $(repr(c)) of type $(typeof(c)); a covariate " *
                        "is a predictor number or name"
                )
            )
        end
    end
    return sort!(unique(out))
end

"""
    covariate_importance_test(X, y; covariates = nothing, npermutations = 100,
                              ntrees = 50, missing_indicators = false,
                              impute_mean = false, impute_forest = false,
                              forest_options = (;), feature_names = nothing,
                              seed = nothing, rng = nothing, kwargs...)
        -> (; statistic, observed, permuted, pvalue, pvalue_bartmachine, covariates)

A permutation test that a set of covariates does not affect the response
under the [`bart_mia`](@ref) model (Kapelner and Bleich 2016, section 4.6;
bartMachine's `cov_importance_test`). The statistic of a fit is its in-sample
pseudo-R², `1 - Σ(t - f)² / Σ(t - t̄)²` of the posterior mean `f` against the
response `t` it was fitted to (`statistic = :pseudo_r2`), or for a probit
outcome its in-sample misclassification rate at the threshold 1/2
(`:misclassification`). The observed statistic is that of a fit to the data;
each of `npermutations` null statistics is that of a refit after

- `covariates = nothing` (the omnibus test): a permutation of the response;
- otherwise (predictor numbers or names, a vector or a single one): **one**
  row permutation applied jointly to every listed predictor, together with
  its forest-imputed copy and its missingness indicator, as the paper permutes
  a set "as a unit"; the response is not permuted.

`pvalue` is the permutation p-value `(1 + #{null ≥ observed}) / (P + 1)`
(`≤` for the misclassification rate); `pvalue_bartmachine` is bartMachine's
`#{null > observed} / (P + 1)` (`<` for the rate), which can be zero.

Every fit (observed and null) has the same settings: `ntrees` and the other
keywords as in [`bart_mia`](@ref) (`nburn = 250`, `nsave = 1000`,
`sigest = :ols`, ...), one chain, with seeds derived from `seed`. bartMachine
differs: it permutes the columns of a set independently on its regression
path, shortens the null chains, compares a null refit on a permuted response
with the original response, and rounds the misclassification rate; these are
recorded as divergences.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = [collect(0.0:0.1:3.0) range(1.0, 0.0; length = 31)];

julia> t = covariate_importance_test(X, sin.(X[:, 1]); covariates = ["x1"],
                                     npermutations = 4, ntrees = 5, nburn = 10,
                                     nsave = 10, seed = 1);

julia> length(t.permuted), 0 < t.pvalue <= 1
(4, true)
```
"""
function covariate_importance_test(
        X, y::AbstractVector; covariates = nothing,
        npermutations = 100, ntrees = 50, missing_indicators::Bool = false,
        impute_mean::Bool = false, impute_forest::Bool = false, forest_options = (;),
        feature_names = nothing, seed = nothing, rng = nothing, kwargs...
    )
    perms = _check_integer("npermutations", npermutations; min = 1)
    keywords = _mia_refit_keywords(ntrees, (; sigest = :ols, kwargs...))
    realized = _resolve_seed(seed, rng)
    design = _mia_workflow_design(
        X, y, keywords, realized; missing_indicators,
        impute_mean, impute_forest, forest_options, feature_names
    )
    n = size(design.X, 1)
    length(y) == n || throw(ArgumentError("y must have one value per row of X ($n), got $(length(y))"))
    inputs = _mia_resolve_covariates(covariates, design.input_names)
    perm_rng = _chain_rng(realized, 1)
    designs = Vector{_MIADesign}(undef, perms + 1)
    ys = Vector{Any}(undef, perms + 1)
    designs[1] = design
    ys[1] = y
    cols = inputs === nothing ? Int[] : _mia_derived_columns(design, inputs)
    for i in 1:perms
        order = randperm(perm_rng, n)
        if inputs === nothing
            designs[i + 1] = design
            ys[i + 1] = y[order]
        else
            Xp = copy(design.X)
            Xp[:, cols] .= design.X[order, cols]
            designs[i + 1] = _MIADesign(
                Xp, design.names, design.input_names,
                design.indicator_sources, design.means, design.forest
            )
            ys[i + 1] = y
        end
    end
    seeds = UInt64[_mia_seed(realized, 1 + i) for i in 1:(perms + 1)]
    stats = Vector{Float64}(undef, perms + 1)
    work = i -> (
        stats[i] = _mia_insample_statistic(
            _mia_fit(
                designs[i], ys[i];
                seed = seeds[i], keywords...
            )
        )
    )
    if Threads.nthreads() > 1
        tasks = [Threads.@spawn work(i) for i in 1:(perms + 1)]
        for task in tasks
            try
                fetch(task)
            catch err
                err isa TaskFailedException ? throw(err.task.exception) : rethrow()
            end
        end
    else
        foreach(work, 1:(perms + 1))
    end
    observed = stats[1]
    permuted = stats[2:end]
    probit = keywords.outcome isa ProbitOutcome
    extreme = probit ? count(<=(observed), permuted) : count(>=(observed), permuted)
    strict = probit ? count(<(observed), permuted) : count(>(observed), permuted)
    return (
        statistic = probit ? :misclassification : :pseudo_r2, observed = observed,
        permuted = permuted, pvalue = (1 + extreme) / (perms + 1),
        pvalue_bartmachine = strict / (perms + 1),
        covariates = inputs === nothing ? nothing : design.input_names[inputs],
    )
end

# ─── The linearity test ─────────────────────────────────────────────────────

"""
    linearity_test(X, y; npermutations = 100, ntrees = 50, feature_names = nothing,
                   seed = nothing, rng = nothing, kwargs...)
        -> (; statistic, observed, permuted, pvalue, pvalue_bartmachine,
              covariates, coefficients, residuals)

A test of a linear regression function (bartMachine's `linearity_test`):
the least-squares fit of `y` on an intercept and the columns of `X` (numeric
and complete) gives residuals `r`; the omnibus
[`covariate_importance_test`](@ref) of the [`bart_mia`](@ref) model of `r`
on `X` then asks whether anything in `X` predicts `r`. Its observed and null
statistics are both in-sample pseudo-R² against the response each fit was
fitted to, so under a linear truth they have the same distribution. (In
bartMachine 1.4.2 the null refits' statistics are computed against the
original residuals, so its test rejects even an exactly linear truth; a
recorded divergence.) `coefficients` are the least-squares coefficients
(intercept first); the other keywords are those of
[`covariate_importance_test`](@ref) (the design keywords other than
`feature_names` do not apply: `X` is complete). Gaussian outcomes only.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = [collect(0.0:0.1:3.0) range(1.0, 0.0; length = 31) .^ 2];

julia> t = linearity_test(X, 2 .* X[:, 1] .+ X[:, 2]; npermutations = 4, ntrees = 5,
                          nburn = 10, nsave = 10, seed = 1);

julia> length(t.coefficients), 0 < t.pvalue <= 1
(3, true)
```
"""
function linearity_test(
        X, y::AbstractVector; npermutations = 100, ntrees = 50,
        feature_names = nothing, seed = nothing, rng = nothing, kwargs...
    )
    for key in (
            :missing_indicators, :impute_mean, :impute_forest, :forest_options,
            :covariates,
        )
        haskey(kwargs, key) && throw(
            ArgumentError(
                "linearity_test does not take $key = $(repr(kwargs[key])): its predictors are " *
                    "complete and its test is the omnibus test"
            )
        )
    end
    haskey(kwargs, :outcome) && !(kwargs[:outcome] isa GaussianOutcome) && throw(
        ArgumentError(
            "linearity_test takes a Gaussian outcome, got $(repr(kwargs[:outcome]))"
        )
    )
    raw, names = _mia_input(X, feature_names)
    any(isnan, raw) && throw(
        ArgumentError(
            "linearity_test fits a least-squares line, which needs complete predictors; X has " *
                "missing values"
        )
    )
    n = size(raw, 1)
    length(y) == n || throw(ArgumentError("y must have one value per row of X ($n), got $(length(y))"))
    yv = Float64[_check_finite("y", v) for v in y]
    A = hcat(ones(n), raw)
    coefficients = qr!(copy(A), ColumnNorm()) \ yv
    residuals = yv .- A * coefficients
    result = covariate_importance_test(
        raw, residuals; covariates = nothing,
        npermutations = npermutations, ntrees = ntrees, feature_names = names, seed = seed,
        rng = rng, kwargs...
    )
    return merge(result, (coefficients = coefficients, residuals = residuals))
end

# ─── Residual diagnostics ───────────────────────────────────────────────────

# The polynomial c[1] + c[2] x + c[3] x^2 + ...
_poly(c, x) = (
    v = 0.0; for k in length(c):-1:1
        v = v * x + c[k]
    end; v
)

# _shapiro_wilk(x) -> (; W, pvalue)
#
# The Shapiro-Wilk W statistic of `x` (3 to 5000 values, not all equal) and its
# p-value, by Royston's approximations: the coefficients of Royston (1992),
# section 2 (`a_n`, `a_{n-1}` by polynomials in `1/sqrt(n)`, the others from
# the normal scores `m_i = Φ⁻¹((i - 3/8)/(n + 1/4))`), and the normalising
# transformations of Royston (1995), Algorithm AS R94 (`n = 3` exact; `4 ≤ n ≤
# 11` by `-log(γ - log(1 - W))`; `n ≥ 12` by `log(1 - W)`).
function _shapiro_wilk(x::AbstractVector{<:Real})
    v = sort(Float64.(x))
    n = length(v)
    3 <= n <= 5000 || throw(ArgumentError("the Shapiro-Wilk test takes 3 to 5000 values, got $n"))
    m = sum(v) / n
    ss = sum(abs2, v .- m)
    ss > 0 || throw(ArgumentError("the Shapiro-Wilk test is undefined for constant values"))
    a = zeros(n)
    if n == 3
        a[1], a[3] = -sqrt(0.5), sqrt(0.5)
    else
        mm = [_normal_quantile((i - 0.375) / (n + 0.25)) for i in 1:n]
        summ2 = sum(abs2, mm)
        u = 1 / sqrt(n)
        an = mm[n] / sqrt(summ2) + _poly(
            (
                0.0, 0.221157, -0.147981, -2.07119, 4.434685,
                -2.706056,
            ), u
        )
        if n > 5
            an1 = mm[n - 1] / sqrt(summ2) + _poly(
                (
                    0.0, 0.042981, -0.293762, -1.752461,
                    5.682633, -3.582633,
                ), u
            )
            phi = (summ2 - 2 * mm[n]^2 - 2 * mm[n - 1]^2) / (1 - 2 * an^2 - 2 * an1^2)
            for i in 3:(n - 2)
                a[i] = mm[i] / sqrt(phi)
            end
            a[1], a[2], a[n - 1], a[n] = -an, -an1, an1, an
        else
            phi = (summ2 - 2 * mm[n]^2) / (1 - 2 * an^2)
            for i in 2:(n - 1)
                a[i] = mm[i] / sqrt(phi)
            end
            a[1], a[n] = -an, an
        end
    end
    W = min(sum(a .* v)^2 / ss, 1.0)
    upper(z) = erfc(z / sqrt(2.0)) / 2
    if n == 3
        p = max(6 / pi * (asin(sqrt(W)) - asin(sqrt(0.75))), 0.0)
    elseif n <= 11
        gamma = _poly((-2.273, 0.459), n)
        w = log1p(-W)
        w >= gamma && return (W = W, pvalue = 0.0)
        mu = _poly((0.544, -0.39978, 0.025054, -6.714e-4), n)
        sigma = exp(_poly((1.3822, -0.77857, 0.062767, -0.0020322), n))
        p = upper((-log(gamma - w) - mu) / sigma)
    else
        ln = log(n)
        mu = _poly((-1.5861, -0.31082, -0.083751, 0.0038915), ln)
        sigma = exp(_poly((-0.4803, -0.082676, 0.0030302), ln))
        p = upper((log1p(-W) - mu) / sigma)
    end
    return (W = W, pvalue = p)
end

"""
    error_assumptions(fit::MIAFit; rng = nothing)
        -> (; residuals, fitted, response, shapiro_wilk)

The residual diagnostics of bartMachine's `check_bart_error_assumptions`
(Kapelner and Bleich 2016, section 4.3) for a Gaussian [`bart_mia`](@ref)
fit: `residuals = response - fitted` with `fitted` the in-sample posterior
mean, in the units of the response, and the Shapiro-Wilk test of the
residuals' normality, `shapiro_wilk = (; W, pvalue, n)` (Royston's
approximations; with more than 5000 rows, of a random subsample of 5000
drawn from `rng`, by default a generator seeded from the fit). Plot
`residuals` against `fitted` (or against `response`) to look for
heteroskedasticity; no test of it is computed, as in bartMachine. A probit
fit has no residual diagnostics.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.0:0.1:3.0), :, 1);

julia> fit = bart_mia(X, sin.(X[:, 1]); ntrees = 5, nburn = 10, nsave = 20, seed = 1);

julia> d = error_assumptions(fit);

julia> length(d.residuals), d.shapiro_wilk.n
(31, 31)
```
"""
function error_assumptions(fit::MIAFit; rng = nothing)
    fit.outcome === :gaussian || throw(
        ArgumentError(
            "error_assumptions checks the noise of a Gaussian fit; a probit MIA fit has no " *
                "residual diagnostics (as in bartMachine)"
        )
    )
    f = fitted(fit)
    residuals = fit.y .- f
    n = length(residuals)
    sample = residuals
    if n > 5000
        generator = rng === nothing ? _chain_rng(fit.seed, _MIA_IMPUTATION_STREAM + 2) : rng
        generator isa AbstractRNG || throw(
            ArgumentError(
                "rng must be an AbstractRNG or nothing, got $(repr(rng))"
            )
        )
        sample = residuals[randperm(generator, n)[1:5000]]
    end
    sw = _shapiro_wilk(sample)
    return (
        residuals = residuals, fitted = f, response = copy(fit.y),
        shapiro_wilk = (W = sw.W, pvalue = sw.pvalue, n = length(sample)),
    )
end
