# Permutation variable selection and interaction detection on refits of the
# MIA model (milestone M9, bartMachine features).
#
# Written by the implementer role from the approved specification
# design note specs/bartmachine (sections "Permutation variable selection"
# and "Interaction detection") and from Bleich, Kapelner, George and Jensen
# (2014), "Variable selection for BART", Annals of Applied Statistics 8(3),
# sections 3.3 to 3.5. No source of bartMachine was read. Provenance:
# design note provenance/mia-selection.

# R's quantile of type 7 (Hyndman and Fan 1996): linear interpolation between
# order statistics at position 1 + (n - 1) prob.
function _quantile7(x::AbstractVector{<:Real}, prob::Real)
    v = sort(Float64.(x))
    n = length(v)
    n == 0 && throw(ArgumentError("the quantile of an empty sample is undefined"))
    h = (n - 1) * prob + 1
    lo = floor(Int, h)
    lo >= n && return v[n]
    return v[lo] + (h - lo) * (v[lo + 1] - v[lo])
end

# The simultaneous multiplier of the global SE threshold: bisection on
# [1, 20] for the C at which the fraction of permutations whose largest
# standardised proportion is at most C equals 1 - alpha. It starts from the
# midpoint, moves towards the side where the fraction is below or above
# 1 - alpha, and stops when the fraction equals 1 - alpha, when the
# half-width falls below 0.01 or after 100 halvings, returning the midpoint.
function _global_se_multiplier(standardised_max::AbstractVector{Float64}, alpha::Float64)
    target = 1 - alpha
    lo, hi = 1.0, 20.0
    for _ in 1:100
        mid = (lo + hi) / 2
        coverage = count(<=(mid), standardised_max) / length(standardised_max)
        coverage == target && return mid
        if coverage < target
            lo = mid
        else
            hi = mid
        end
        (hi - lo) / 2 < 0.01 && return (lo + hi) / 2
    end
    return (lo + hi) / 2
end

"""
    PermutationSelection

The result of [`permutation_selection`](@ref). Fields:

- `names`: the model-matrix columns.
- `observed`: the inclusion proportion of each column, averaged over the
  refits on the data.
- `permuted`: `npermutations × p`, the proportions of the refits on permuted
  responses (the null distribution).
- `local`, `global_max`, `global_se`: the names of the columns each
  threshold selects, in model-matrix order.
- `local_thresholds`: the `1 - alpha` quantile of each column's null
  proportions; `global_max_threshold`: the `1 - alpha` quantile of the
  largest null proportion of each permutation; `global_se_multiplier`: the
  multiplier `C*` of the global SE threshold, whose per-column thresholds are
  in `global_se_thresholds`.
- `alpha`, `seed`.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = [collect(0.0:0.1:3.0) range(1.0, 0.0; length = 31)];

julia> sel = permutation_selection(X, sin.(X[:, 1]); nreplicates = 2, npermutations = 4,
                                   ntrees = 5, nburn = 10, nsave = 10, seed = 1);

julia> sel.names, size(sel.permuted)
(["x1", "x2"], (4, 2))
```
"""
struct PermutationSelection
    names::Vector{String}
    observed::Vector{Float64}
    permuted::Matrix{Float64}
    var"local"::Vector{String}
    global_max::Vector{String}
    global_se::Vector{String}
    local_thresholds::Vector{Float64}
    global_max_threshold::Float64
    global_se_multiplier::Float64
    global_se_thresholds::Vector{Float64}
    alpha::Float64
    seed::UInt64
end

function Base.show(io::IO, sel::PermutationSelection)
    print(
        io, "PermutationSelection(", length(sel.names), " columns, ", size(sel.permuted, 1),
        " permutations; local ", repr(sel.var"local"), ", global max ", repr(sel.global_max),
        ", global SE ", repr(sel.global_se), ")"
    )
    return nothing
end

# Fits of the MIA model on the same design, in parallel on threads when
# available. Fit `i` uses the seed `fit_seeds[i]` and the response `ys[i]`,
# so the results do not depend on the number of threads.
function _mia_refits(f, design::_MIADesign, ys::Vector, fit_seeds::Vector{UInt64}, keywords)
    results = Vector{Any}(undef, length(ys))
    work = i -> (results[i] = f(_mia_fit(design, ys[i]; seed = fit_seeds[i], keywords...)))
    if Threads.nthreads() > 1 && length(ys) > 1
        tasks = [Threads.@spawn work(i) for i in eachindex(ys)]
        for task in tasks
            try
                fetch(task)
            catch err
                err isa TaskFailedException ? throw(err.task.exception) : rethrow()
            end
        end
    else
        foreach(work, eachindex(ys))
    end
    return results
end

const _MIA_REFIT_KEYWORDS = (
    :nburn, :nsave, :nthin, :outcome, :k, :alpha, :beta, :nu,
    :calibration_q, :sigest, :move_probabilities, :covariate_weights,
    :interaction_constraints,
)

function _mia_refit_keywords(ntrees, kwargs)
    for key in keys(kwargs)
        key in _MIA_REFIT_KEYWORDS || throw(
            ArgumentError(
                "unsupported keyword $key = $(repr(kwargs[key])); the refits take " *
                    join(_MIA_REFIT_KEYWORDS, ", ") * ", and missing_indicators, impute_mean, " *
                    "impute_forest, forest_options and feature_names for the design"
            )
        )
    end
    return (;
        nburn = 250, nsave = 1000, nthin = 1, outcome = GaussianOutcome(), k = 2.0,
        alpha = 0.95, beta = 2.0, nu = 3.0, calibration_q = 0.9, sigest = :var,
        move_probabilities = (2.5, 2.5, 4.0), covariate_weights = nothing,
        interaction_constraints = nothing, kwargs...,
        ntrees = _check_integer("ntrees", ntrees; min = 1), nchains = 1,
    )
end

"""
    permutation_selection(X, y; nreplicates = 10, npermutations = 100, ntrees = 20,
                          alpha = 0.05, missing_indicators = false, impute_mean = false,
                          impute_forest = false, forest_options = (;),
                          feature_names = nothing, seed = nothing, rng = nothing,
                          kwargs...) -> PermutationSelection

Variable selection by permutation of the response (Bleich, Kapelner, George
and Jensen 2014), as in bartMachine's `var_selection_by_permute`, on refits
of the [`bart_mia`](@ref) model with `ntrees` trees.

1. The observed proportion `p_j` of each model-matrix column is the
   split-type inclusion proportion ([`variable_inclusion`](@ref variable_inclusion(::MIAFit))) averaged
   over `nreplicates` fits on the data.
2. For each of `npermutations` permutations of `y`, a fit on the permuted
   response gives the null proportions `p*_{j,i}`.
3. With quantiles of R's type 7, the local threshold selects `j` when
   `p_j > Q_{1-alpha}(p*_{j,·})`; the global max threshold when
   `p_j >= Q_{1-alpha}(max_j p*_{j,i})`; and the global SE threshold when
   `p_j >= m_j + C* s_j`, with `m_j` and `s_j` the mean and standard deviation
   of `p*_{j,·}` and `C*` the multiplier in `[1, 20]`, found by bisection to
   about 0.01, at which a fraction `1 - alpha` of the permutations have
   `max_j (p*_{j,i} - m_j) / s_j <= C*`. Every threshold also requires
   `p_j > 0`.

The other keywords set every refit (observed and null alike): `nburn = 250`,
`nsave = 1000`, `nthin`, `outcome`, `k`, `beta`, `nu`,
`calibration_q`, `sigest = :var` (the response's standard deviation, as
bartMachine's regression refits use), `move_probabilities`,
`covariate_weights` and `interaction_constraints` (kept in every refit,
whereas bartMachine drops them). The design keywords `missing_indicators`,
`impute_mean`, `impute_forest`, `forest_options` and `feature_names` are those
of [`bart_mia`](@ref); the design, forest-imputed copies included, is built
once from the data and the observed response and used by every refit. Each refit has one chain with its own seed derived from
`seed`, and the refits run on threads when Julia has more than one; a seed
reproduces the result whatever the number of threads. `alpha` is the
level of the thresholds here, so the refits keep the tree prior's default
`alpha = 0.95`.

A column whose null proportions are all equal (a constant column, which no
rule can use) makes the global SE threshold undefined, and is an error.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = [collect(0.0:0.1:3.0) range(1.0, 0.0; length = 31)];

julia> sel = permutation_selection(X, sin.(X[:, 1]); nreplicates = 2, npermutations = 4,
                                   ntrees = 5, nburn = 10, nsave = 10, seed = 1);

julia> sel.alpha
0.05
```
"""
function permutation_selection(
        X, y::AbstractVector; nreplicates = 10, npermutations = 100,
        ntrees = 20, alpha = 0.05, missing_indicators::Bool = false, impute_mean::Bool = false,
        impute_forest::Bool = false, forest_options = (;), feature_names = nothing,
        seed = nothing, rng = nothing, kwargs...
    )
    reps = _check_integer("nreplicates", nreplicates; min = 1)
    perms = _check_integer("npermutations", npermutations; min = 2)
    level = _check_open_unit("alpha", alpha)
    keywords = _mia_refit_keywords(ntrees, kwargs)
    realized = _resolve_seed(seed, rng)
    design = _mia_design(
        X, feature_names, missing_indicators; y = y,
        outcome = keywords.outcome, impute_mean = impute_mean, impute_forest = impute_forest,
        forest_settings = forest_options, seed = realized
    )
    return _permutation_selection(design, y, reps, perms, level, keywords, realized)
end

function _permutation_selection(
        design::_MIADesign, y::AbstractVector, reps::Int, perms::Int,
        level::Float64, keywords, realized::UInt64
    )
    n = size(design.X, 1)
    length(y) == n || throw(ArgumentError("y must have one value per row of X ($n), got $(length(y))"))
    # Stream 1 draws the permutations; stream 1 + i seeds fit i.
    perm_rng = _chain_rng(realized, 1)
    ys = Vector{Any}(undef, reps + perms)
    for i in 1:reps
        ys[i] = y
    end
    for i in 1:perms
        ys[reps + i] = y[randperm(perm_rng, n)]
    end
    fit_seeds = UInt64[rand(_chain_rng(realized, 1 + i), UInt64) for i in 1:(reps + perms)]
    props = _mia_refits(
        fit -> variable_inclusion(fit).pooled_proportion, design, ys, fit_seeds,
        keywords
    )
    p = length(design.names)
    observed = sum(props[1:reps]) ./ reps
    permuted = Matrix{Float64}(undef, perms, p)
    for i in 1:perms
        permuted[i, :] .= props[reps + i]
    end
    (any(isnan, observed) || any(isnan, permuted)) && throw(
        ArgumentError(
            "a refit has no rule in any retained draw, so its inclusion proportions are " *
                "undefined; lengthen the refits (nsave) or use more trees"
        )
    )
    local_thresholds = [_quantile7(view(permuted, :, j), 1 - level) for j in 1:p]
    global_max_threshold = _quantile7(vec(maximum(permuted; dims = 2)), 1 - level)
    means = vec(sum(permuted; dims = 1)) ./ perms
    sds = [sqrt(sum(abs2, view(permuted, :, j) .- means[j]) / (perms - 1)) for j in 1:p]
    degenerate = [design.names[j] for j in 1:p if !(sds[j] > 0)]
    isempty(degenerate) || throw(
        ArgumentError(
            "the null proportions of $(repr(degenerate)) do not vary over the permutations, so " *
                "the global SE threshold is undefined; drop constant columns"
        )
    )
    standardised_max = [
        maximum((permuted[i, j] - means[j]) / sds[j] for j in 1:p)
            for i in 1:perms
    ]
    multiplier = _global_se_multiplier(standardised_max, level)
    se_thresholds = means .+ multiplier .* sds
    pick(rule) = [design.names[j] for j in 1:p if observed[j] > 0 && rule(j)]
    return PermutationSelection(
        copy(design.names), observed, permuted,
        pick(j -> observed[j] > local_thresholds[j]),
        pick(j -> observed[j] >= global_max_threshold),
        pick(j -> observed[j] >= se_thresholds[j]),
        local_thresholds, global_max_threshold, multiplier, se_thresholds, level, realized
    )
end

"""
    interaction_detection(X, y; nreplicates = 5, ntrees = 20, missing_indicators = false,
                          impute_mean = false, impute_forest = false, forest_options = (;),
                          feature_names = nothing, seed = nothing, rng = nothing,
                          kwargs...) -> (; names, counts, mean, sd, ranking)

Interaction detection as in bartMachine's `interaction_investigator`: the
[`bart_mia`](@ref) model is fitted `nreplicates` times with `ntrees` trees,
and the pairwise counts of [`interaction_counts`](@ref) are kept for each
refit. `counts` is `p × p × nreplicates` (upper triangle, diagonal
included); `mean` and `sd` are their mean and standard deviation (divisor
`nreplicates - 1`; zero for one replicate) over refits; `ranking` lists the
pairs `(a, b, mean, sd)` with `a <= b` by decreasing mean.

bartMachine reports for a pair of distinct columns half of the mean
returned here (its average includes the empty mirror cell); its ranking is
the same.

The other keywords set every refit, and the design keywords the design, as in
[`permutation_selection`](@ref), except that `sigest` defaults to `:ols` as in
[`bart_mia`](@ref).

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = [collect(0.0:0.1:3.0) range(1.0, 0.0; length = 31)];

julia> result = interaction_detection(X, X[:, 1] .* X[:, 2]; nreplicates = 2, ntrees = 5,
                                      nburn = 10, nsave = 10, seed = 1);

julia> size(result.counts), length(result.ranking)
((2, 2, 2), 3)
```
"""
function interaction_detection(
        X, y::AbstractVector; nreplicates = 5, ntrees = 20,
        missing_indicators::Bool = false, impute_mean::Bool = false, impute_forest::Bool = false,
        forest_options = (;), feature_names = nothing, seed = nothing, rng = nothing, kwargs...
    )
    reps = _check_integer("nreplicates", nreplicates; min = 1)
    keywords = _mia_refit_keywords(ntrees, (; sigest = :ols, kwargs...))
    realized = _resolve_seed(seed, rng)
    design = _mia_design(
        X, feature_names, missing_indicators; y = y,
        outcome = keywords.outcome, impute_mean = impute_mean, impute_forest = impute_forest,
        forest_settings = forest_options, seed = realized
    )
    length(y) == size(design.X, 1) || throw(
        ArgumentError(
            "y must have one value per row of X ($(size(design.X, 1))), got $(length(y))"
        )
    )
    fit_seeds = UInt64[rand(_chain_rng(realized, i), UInt64) for i in 1:reps]
    results = _mia_refits(
        fit -> interaction_counts(fit).counts, design, Any[y for _ in 1:reps],
        fit_seeds, keywords
    )
    p = length(design.names)
    counts = zeros(Int, p, p, reps)
    for r in 1:reps
        counts[:, :, r] .= results[r]
    end
    means = dropdims(sum(counts; dims = 3); dims = 3) ./ reps
    sds = reps == 1 ? zeros(p, p) :
        sqrt.(dropdims(sum(abs2, counts .- means; dims = 3); dims = 3) ./ (reps - 1))
    ranking = [
        (a = design.names[a], b = design.names[b], mean = means[a, b], sd = sds[a, b])
            for b in 1:p for a in 1:b
    ]
    sort!(ranking; by = r -> -r.mean)
    return (
        names = copy(design.names), counts = counts, mean = means, sd = sds,
        ranking = ranking,
    )
end
