# Reading a model saved by StochTree (backlog gap 30): the JSON written by
# StochTree 0.4.5's R functions saveBARTModelToJsonFile and
# saveBCFModelToJsonFile, turned into a prediction-only `StochTreeFit`.
#
# PORTED FILE. Translated from
#
#   StochTree, https://github.com/StochasticTree/stochtree
#   tag v0.4.5, commit 1c289728d3410b6c97f2991a9c8e3a4b6ae3325b
#   files src/tree.cpp (`Tree::to_json`, the node arrays), src/container.cpp
#   (`ForestContainer::to_json`), include/stochtree/ensemble.h
#   (`TreeEnsemble::to_json`, `PredictInplace`, `PredictRawInplace`),
#   include/stochtree/tree.h (`EvaluateTree`, `SplitTrueNumeric`: a value
#   goes left when `x <= threshold`; `LeafValue`), R/bart.R
#   (`saveBARTModelToJson`, `predict.bartmodel`), R/bcf.R
#   (`saveBCFModelToJson`, `predict.bcfmodel`) and R/utils.R
#   (`savePreprocessorToJson`)
#   Copyright (c) 2023-2025 stochtree authors, MIT License
#
# The upstream notice is reproduced in THIRD_PARTY_NOTICES.md and the
# provenance record is design note provenance/stochtree-json-import.
#
# The arithmetic follows StochTree's order: each draw sums its trees in tree
# order from zero (a leaf regression adds leaf times basis column, column by
# column), then the R code's rescaling, left to right. The engine is built
# with `-ffp-contract=off` in the reference environment, so no step fuses.

# One StochTree forest container: every tree of every draw in flat arrays.
# `left[k] == 0` marks a leaf; children are absolute indices. A leaf's value
# in basis column `c` of a leaf regression with several columns is
# `vec[vbegin[k] + c]`.
struct _STForest
    ntrees::Int
    nsamples::Int
    dim::Int
    leaf_constant::Bool
    exponentiated::Bool
    split::Vector{Int32}
    threshold::Vector{Float64}
    left::Vector{Int32}
    right::Vector{Int32}
    value::Vector{Float64}
    vbegin::Vector{Int}
    vec::Vector{Float64}
    root::Matrix{Int}               # ntrees × nsamples
end

"""
    StochTreeFit

A model saved by StochTree's R package (version 0.4.5) and read by
[`load_stochtree`](@ref): its forests and the parameters its `predict`
uses. It is a prediction-only fit: it holds no training data, no package
fingerprint and no sampler state, and `save_fit` refuses it (keep the
StochTree file). Use [`predict`](@ref predict(::StochTreeFit, ::Any)).

Fields (read-only): `model` (`:bart` or `:bcf`), `outcome` (`:continuous`
or `:binary`), `link` (`:identity` or `:probit`), `names` (StochTree's
covariate names), `nsamples` (retained draws, in StochTree's order: chains
one after another), `terms` (what `predict` can return), `nbasis` (basis
columns of a leaf regression, else 0) and `provenance`, a named tuple saying
where the draws come from.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees, JSON

julia> path = joinpath(pkgdir(BayesianAdditiveRegressionTrees), "test", "fixtures",
           "stochtree-0.4.5-import", "bart_gaussian.model.json");

julia> fit = load_stochtree(path);

julia> fit.model, fit.nsamples, fit.terms
(:bart, 12, (:y_hat, :mean_forest))
```
"""
struct StochTreeFit
    model::Symbol
    outcome::Symbol
    link::Symbol
    names::Vector{String}
    nsamples::Int
    terms::Tuple{Vararg{Symbol}}
    mean_forest::Union{Nothing, _STForest}      # BCF: the prognostic forest
    tau_forest::Union{Nothing, _STForest}
    variance_forest::Union{Nothing, _STForest}
    outcome_scale::Float64
    outcome_mean::Float64
    sigma2_init::Float64
    sigma2_global::Union{Nothing, Vector{Float64}}
    nbasis::Int
    adaptive_coding::Bool
    b0::Union{Nothing, Vector{Float64}}
    b1::Union{Nothing, Vector{Float64}}
    tau_0::Union{Nothing, Vector{Float64}}
    propensity_covariate::Symbol
    propensity_model::Union{Nothing, StochTreeFit}
    provenance::NamedTuple
end

function Base.show(io::IO, fit::StochTreeFit)
    print(
        io, "StochTreeFit(", fit.model, ", ", fit.outcome, "/", fit.link, ", ",
        fit.nsamples, " draws, ", length(fit.names), " covariates, read from StochTree ",
        fit.provenance.engine_version, ")"
    )
    return nothing
end

# ─── Reading ────────────────────────────────────────────────────────────────

const _ST_VERSIONS = ("0.4.5",)

_st_float(x) = x === nothing ? NaN : Float64(x)   # nlohmann writes a NaN as null
_st_int(x) = (x isa Real && isinteger(x)) ? Int(x) :
    throw(ArgumentError("StochTree file: expected an integer, got $(repr(x))"))

function _st_get(d::AbstractDict, key::AbstractString)
    haskey(d, key) || throw(ArgumentError("StochTree file: the key \"$key\" is missing"))
    return d[key]
end

function _st_forest(c::AbstractDict, what::AbstractString)
    nsamples = _st_int(_st_get(c, "num_samples"))
    ntrees = _st_int(_st_get(c, "num_trees"))
    dim = _st_int(_st_get(c, "output_dimension"))
    leaf_constant = _st_get(c, "is_leaf_constant")::Bool
    exponentiated = _st_get(c, "is_exponentiated")::Bool
    split = Int32[]; threshold = Float64[]; left = Int32[]; right = Int32[]
    value = Float64[]; vbegin = Int[]; vec = Float64[]
    root = Matrix{Int}(undef, ntrees, nsamples)
    for s in 1:nsamples
        f = _st_get(c, "forest_$(s - 1)")
        _st_int(_st_get(f, "num_trees")) == ntrees || throw(
            ArgumentError(
                "StochTree file: draw $(s - 1) of the $what forest has another number of trees"
            )
        )
        for t in 1:ntrees
            tree = _st_get(f, "tree_$(t - 1)")
            _st_get(tree, "has_categorical_split")::Bool && throw(
                NotImplementedError(
                    "a categorical split", "in the $what forest",
                    "numeric splits (StochTree models of numeric covariates)"
                )
            )
            _st_int(_st_get(tree, "output_dimension")) == dim || throw(
                ArgumentError(
                    "StochTree file: a tree of the $what forest has another output dimension"
                )
            )
            nn = _st_int(_st_get(tree, "num_nodes"))
            base = length(split)
            vbase = length(vec)
            append!(vec, (_st_float(x) for x in _st_get(tree, "leaf_vector")))
            types = _st_get(tree, "node_type"); ls = _st_get(tree, "left")
            rs = _st_get(tree, "right"); js = _st_get(tree, "split_index")
            ths = _st_get(tree, "threshold"); vals = _st_get(tree, "leaf_value")
            vbs = _st_get(tree, "leaf_vector_begin")
            for i in 1:nn
                l = _st_int(ls[i])
                if l >= 0
                    _st_int(types[i]) == 1 || throw(
                        NotImplementedError(
                            "a split of node type",
                            string(types[i]), "1 (numeric)"
                        )
                    )
                    (0 <= l < nn && 0 <= _st_int(rs[i]) < nn) || throw(
                        ArgumentError(
                            "StochTree file: a child index of the $what forest is out of range"
                        )
                    )
                end
                push!(left, l < 0 ? Int32(0) : Int32(base + l + 1))
                push!(right, l < 0 ? Int32(0) : Int32(base + _st_int(rs[i]) + 1))
                push!(split, Int32(_st_int(js[i]) + 1))
                push!(threshold, _st_float(ths[i]))
                push!(value, _st_float(vals[i]))
                push!(vbegin, vbase + _st_int(vbs[i]))
            end
            nn >= 1 || throw(ArgumentError("StochTree file: a tree with no node"))
            root[t, s] = base + 1
        end
    end
    return _STForest(
        ntrees, nsamples, dim, leaf_constant, exponentiated, split, threshold,
        left, right, value, vbegin, vec, root
    )
end

function _st_vector(d::AbstractDict, key::AbstractString, n::Int)
    params = _st_get(d, "parameters")
    v = Float64[_st_float(x) for x in _st_get(params, key)]
    length(v) == n || throw(
        ArgumentError(
            "StochTree file: parameters.$key has $(length(v)) values for $n draws"
        )
    )
    return v
end

function _st_names(d::AbstractDict)
    for key in ("num_ordered_cat_vars", "num_unordered_cat_vars")
        _st_int(_st_get(d, key)) == 0 || throw(
            NotImplementedError(
                "categorical covariates",
                "$key = $(_st_get(d, key))", "numeric covariates only"
            )
        )
    end
    p = _st_int(_st_get(d, "num_covariates"))
    names = p == 0 ? String[] : String[string(x) for x in _st_get(d, "numeric_vars")]
    length(names) == p || throw(
        ArgumentError(
            "StochTree file: $(length(names)) numeric covariate names for $p covariates"
        )
    )
    return names
end

function _st_outcome(d::AbstractDict)
    om = _st_get(d, "outcome_model")
    outcome = string(_st_get(om, "outcome")); link = string(_st_get(om, "link"))
    (outcome, link) in (("continuous", "identity"), ("binary", "probit")) ||
        throw(
        NotImplementedError(
            "outcome_model", "$outcome with the $link link",
            "continuous with the identity link, binary with the probit link"
        )
    )
    return Symbol(outcome), Symbol(link)
end

function _st_check_common(d::AbstractDict)
    if !haskey(d, "preprocessor_metadata") && haskey(d, "covariate_preprocessor")
        throw(
            NotImplementedError(
                "a model saved by StochTree's Python package",
                "(its covariate_preprocessor entry)",
                "models saved by the R package (saveBARTModelToJsonFile, saveBCFModelToJsonFile)"
            )
        )
    end
    version = string(_st_get(d, "stochtree_version"))
    version in _ST_VERSIONS || throw(
        NotImplementedError(
            "stochtree_version", repr(version),
            join(repr.(_ST_VERSIONS), ", ")
        )
    )
    _st_get(d, "has_rfx")::Bool && throw(
        NotImplementedError(
            "random effects",
            "has_rfx = true", "models without random effects"
        )
    )
    return version
end

function _st_provenance(d, kind, version, sha)
    return (
        source = "StochTree", engine_version = version,
        writer = kind === :bart ? "saveBARTModelToJson (R)" : "saveBCFModelToJson (R)",
        sha256 = sha, num_gfr = _st_int(_st_get(d, "num_gfr")),
        num_burnin = _st_int(_st_get(d, "num_burnin")),
        num_mcmc = _st_int(_st_get(d, "num_mcmc")),
        num_chains = _st_int(_st_get(d, "num_chains")),
        keep_every = _st_int(_st_get(d, "keep_every")),
        model_fingerprint = nothing,
        note = "The draws were made by StochTree, not by this package. The model has no " *
            "model or transition fingerprint; its priors, seeds and sampler settings are " *
            "those the file records and were not checked. sha256 is that of the file read.",
    )
end

function _st_document(d::AbstractDict, sha::String)
    version = _st_check_common(d)
    names = _st_names(d)
    outcome, link = _st_outcome(d)
    forests = _st_get(d, "forests")
    nsamples = _st_int(_st_get(d, "num_samples"))
    y_std = _st_float(_st_get(d, "outcome_scale"))
    y_bar = _st_float(_st_get(d, "outcome_mean"))
    sigma2_init = _st_float(_st_get(d, "sigma2_init"))
    sigma2 = _st_get(d, "sample_sigma2_global")::Bool ?
        _st_vector(d, "sigma2_global_samples", nsamples) : nothing
    has_variance = _st_get(d, "include_variance_forest")::Bool
    # StochTree 0.4.5 turns the global variance off when it fits a variance
    # forest (bart() and bcf() warn and set sample_sigma2_global to FALSE),
    # so its predict() never scales a variance forest by sampled draws.
    has_variance && sigma2 !== nothing && throw(
        ArgumentError(
            "StochTree file: a variance forest with sampled global variances, which StochTree " *
                "0.4.5 does not write"
        )
    )
    take(i, what) = _st_forest(_st_get(forests, "forest_$i"), what)
    if haskey(d, "include_mean_forest")
        has_mean = _st_get(d, "include_mean_forest")::Bool
        mean_forest = has_mean ? take(0, "mean") : nothing
        variance = has_variance ? take(has_mean ? 1 : 0, "variance") : nothing
        nbasis = 0
        if mean_forest !== nothing
            if mean_forest.leaf_constant
                mean_forest.dim == 1 || throw(
                    ArgumentError(
                        "StochTree file: a constant-leaf mean forest of dimension $(mean_forest.dim)"
                    )
                )
            else
                nbasis = mean_forest.dim
            end
        end
        terms = (
            (has_mean ? (:y_hat, :mean_forest) : ())...,
            (has_variance ? (:variance_forest,) : ())...,
        )
        isempty(terms) && throw(ArgumentError("StochTree file: the model has no forest"))
        fit = StochTreeFit(
            :bart, outcome, link, names, nsamples, terms, mean_forest, nothing,
            variance, y_std, y_bar, sigma2_init, sigma2, nbasis, false, nothing, nothing,
            nothing, :none, nothing, _st_provenance(d, :bart, version, sha)
        )
    elseif haskey(d, "propensity_covariate")
        _st_get(d, "multivariate_treatment")::Bool && throw(
            NotImplementedError(
                "multivariate_treatment", "true", "a single treatment column"
            )
        )
        mu = take(0, "prognostic")
        tau = take(1, "treatment effect")
        variance = has_variance ? take(2, "variance") : nothing
        (mu.leaf_constant && mu.dim == 1) || throw(
            ArgumentError(
                "StochTree file: the prognostic forest is not a constant-leaf forest"
            )
        )
        tau.dim == 1 || throw(
            ArgumentError(
                "StochTree file: the treatment effect forest has dimension $(tau.dim)"
            )
        )
        adaptive = _st_get(d, "adaptive_coding")::Bool
        b0 = adaptive ? _st_vector(d, "b0_samples", nsamples) : nothing
        b1 = adaptive ? _st_vector(d, "b1_samples", nsamples) : nothing
        tau_0 = nothing
        if _st_get(d, "sample_tau_0")::Bool && haskey(_st_get(d, "parameters"), "tau_0_samples")
            _st_int(_st_get(d, "tau_0_dim")) == 1 || throw(
                ArgumentError(
                    "StochTree file: tau_0_dim is not 1 with a single treatment"
                )
            )
            tau_0 = _st_vector(d, "tau_0_samples", nsamples)
        end
        covariate = Symbol(string(_st_get(d, "propensity_covariate")))
        covariate in (:none, :prognostic, :treatment_effect, :both) || throw(
            NotImplementedError(
                "propensity_covariate", repr(string(covariate)),
                "\"none\", \"prognostic\", \"treatment_effect\", \"both\""
            )
        )
        propensity_model = nothing
        if _st_get(d, "internal_propensity_model")::Bool
            text = string(_st_get(d, "bart_propensity_model"))
            inner = _st_document(_read_json_document(text), bytes2hex(sha256(text)))
            (inner.model === :bart && :y_hat in inner.terms && inner.nbasis == 0) ||
                throw(
                ArgumentError(
                    "StochTree file: the internal propensity model is not a " *
                        "BART model with a mean forest"
                )
            )
            propensity_model = inner
        end
        terms = (:y_hat, :prognostic_function, :cate, (has_variance ? (:variance_forest,) : ())...)
        fit = StochTreeFit(
            :bcf, outcome, link, names, nsamples, terms, mu, tau, variance,
            y_std, y_bar, sigma2_init, sigma2, 0, adaptive, b0, b1, tau_0, covariate,
            propensity_model, _st_provenance(d, :bcf, version, sha)
        )
    else
        throw(
            ArgumentError(
                "StochTree file: neither a BART model (include_mean_forest) nor " *
                    "a BCF model (propensity_covariate)"
            )
        )
    end
    for f in (fit.mean_forest, fit.tau_forest, fit.variance_forest)
        f === nothing && continue
        f.nsamples == nsamples || throw(
            ArgumentError(
                "StochTree file: a forest has $(f.nsamples) draws, the model $nsamples"
            )
        )
        ncols = length(names) + (fit.propensity_covariate === :none ? 0 : 1)
        all(k -> f.left[k] == 0 || 1 <= f.split[k] <= ncols, eachindex(f.split)) ||
            throw(ArgumentError("StochTree file: a split on a column the model does not have"))
    end
    return fit
end

"""
    load_stochtree(path_or_io) -> StochTreeFit

Read a model saved by StochTree's R package, version 0.4.5, with
`saveBARTModelToJsonFile` or `saveBCFModelToJsonFile`, for prediction with
[`predict`](@ref predict(::StochTreeFit, ::Any)). Needs the JSON package
(`using JSON`).

Read: BART models with a mean forest (constant leaves or a leaf regression
on basis columns) and optionally a variance forest, with a continuous
outcome or a binary outcome under the probit link; BCF models with one
treatment column, with or without adaptive coding, the treatment intercept
`tau_0`, a propensity covariate (supplied, or StochTree's internal
propensity model, read too) and a variance forest. Refused with an error:
random effects, the cloglog link and ordinal outcomes, categorical
covariates, several treatment columns, files of StochTree's Python package
and other StochTree versions.

The result is a prediction-only [`StochTreeFit`](@ref), not a `BARTFit` or
`BCFFit`: those hold the training data, the package's cutpoint grids and
fingerprints, which a StochTree file does not contain. Its `provenance`
records that the draws were made by StochTree, the file's SHA-256 and the
sampler settings the file states.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees, JSON

julia> dir = joinpath(pkgdir(BayesianAdditiveRegressionTrees), "test", "fixtures",
           "stochtree-0.4.5-import");

julia> fit = load_stochtree(joinpath(dir, "bcf_binary.model.json"));

julia> fit.model, fit.terms
(:bcf, (:y_hat, :prognostic_function, :cate))
```
"""
function load_stochtree(io::IO)
    bytes = read(io)
    applicable(_read_json_document, "") || throw(
        ArgumentError(
            "reading a StochTree model needs the JSON package: run `using JSON` first"
        )
    )
    digest = bytes2hex(sha256(bytes))
    document = _read_json_document(String(bytes))   # String() takes the bytes
    document isa AbstractDict || throw(ArgumentError("not a StochTree model: not a JSON object"))
    return _st_document(document, digest)
end

load_stochtree(path::AbstractString) = open(load_stochtree, path, "r")

save_fit(::Union{IO, AbstractString}, ::StochTreeFit; kwargs...) = throw(
    ArgumentError(
        "a StochTreeFit is read from a StochTree file and is not saved in the package's fit " *
            "format, which records the package's own fits; keep the StochTree JSON file"
    )
)

# ─── Prediction ─────────────────────────────────────────────────────────────

@inline function _st_leaf(f::_STForest, X::Matrix{Float64}, i::Int, t::Int, s::Int)
    node = f.root[t, s]
    @inbounds while f.left[node] != 0
        node = X[i, f.split[node]] <= f.threshold[node] ? Int(f.left[node]) : Int(f.right[node])
    end
    return node
end

@inline _st_leaf_value(f::_STForest, node::Int, c::Int) =
    f.dim == 1 ? f.value[node] : f.vec[f.vbegin[node] + c]

# StochTree's `Predict`: the sum over trees of the leaf value (times the
# basis, column by column, for a leaf regression), exponentiated for a
# variance forest. `raw = true` is `PredictRaw` of a one-column forest: the
# leaf values summed without the basis and without the exponential.
function _st_forest_draws(f::_STForest, X::Matrix{Float64}, basis, raw::Bool)
    n = size(X, 1)
    out = Matrix{Float64}(undef, n, f.nsamples)
    for s in 1:f.nsamples, i in 1:n
        pred = 0.0
        for t in 1:f.ntrees
            node = _st_leaf(f, X, i, t, s)
            if raw || f.leaf_constant
                pred += _st_leaf_value(f, node, 1)
            else
                for c in 1:f.dim
                    pred += _st_leaf_value(f, node, c) * basis[i, c]
                end
            end
        end
        out[i, s] = (!raw && f.exponentiated) ? exp(pred) : pred
    end
    return out
end

function _st_matrix(X, names::Vector{String})
    p = length(names)
    if Tables.istable(X) && !(X isa AbstractMatrix)
        cols = Tables.columns(X)
        given = String[string(c) for c in Tables.columnnames(cols)]
        given == names || throw(
            ArgumentError(
                "the table must have the columns $(repr(names)) in that order, got $(repr(given))"
            )
        )
        X = reduce(
            hcat, [collect(Tables.getcolumn(cols, Symbol(c))) for c in names];
            init = Matrix{Any}(undef, length(Tables.getcolumn(cols, 1)), 0)
        )
    end
    X isa AbstractMatrix || throw(
        ArgumentError(
            "X must be a matrix or a Tables.jl table, got $(typeof(X))"
        )
    )
    size(X, 2) == p || throw(
        ArgumentError(
            "X must have the model's $p covariates as columns, got size $(size(X))"
        )
    )
    return _st_finite("X", X)
end

function _st_finite(name, X::AbstractMatrix)
    out = Matrix{Float64}(undef, size(X))
    for j in axes(X, 2), i in axes(X, 1)
        x = X[i, j]
        (x isa Real && !(x isa Bool) && isfinite(x)) || throw(
            ArgumentError(
                "$name must hold finite real numbers, got $(repr(x)) at ($i, $j)"
            )
        )
        out[i, j] = Float64(x)
    end
    return out
end

function _st_column(name, v, n::Int)
    v isa AbstractVector || throw(
        ArgumentError(
            "$name must be a vector with one element per row ($n), got $(typeof(v))"
        )
    )
    length(v) == n || throw(
        ArgumentError(
            "$name must have one element per row ($n), got $(length(v))"
        )
    )
    return vec(_st_finite(name, reshape(collect(v), n, 1)))
end

# R's rowMeans: the draws of a row added in order, then divided.
function _st_row_means(draws::Matrix{Float64})
    n, m = size(draws)
    out = zeros(n)
    for s in 1:m, i in 1:n
        out[i] += draws[i, s]
    end
    return out ./ m
end

function _st_variance(fit::StochTreeFit, X::Matrix{Float64})
    s_x = _st_forest_draws(fit.variance_forest, X, nothing, false)
    y_std = fit.outcome_scale
    s_x .= s_x .* fit.sigma2_init .* y_std .* y_std
    return s_x
end

"""
    predict(fit::StochTreeFit, X; term = :y_hat, scale = :linear, draws = false,
            treatment = nothing, propensity = nothing, basis = nothing)

The predictions of a model read by [`load_stochtree`](@ref) at the rows of
`X` (a matrix or table of the model's numeric covariates, in StochTree's
column order), as StochTree's `predict` computes them: the posterior mean
over the draws, or with `draws = true` the matrix of draws, rows by draws
(`size(X, 1) × fit.nsamples`, StochTree's layout and order).

`term` is one of `fit.terms`: for BART `:y_hat`, `:mean_forest` (the same
without random effects, which are refused) and `:variance_forest`; for BCF
`:y_hat` (needs `treatment`), `:prognostic_function`, `:cate` and
`:variance_forest`. `scale = :probability` applies the normal distribution
function to a mean term of a probit model. A leaf regression needs `basis`,
a matrix with `fit.nbasis` columns. A BCF model that uses a propensity
covariate takes `propensity`, or computes it with StochTree's internal
propensity model when the file has one (the row means of that model's
`y_hat`).

Each draw is computed in StochTree's order of operations, so the draws
equal StochTree's own up to the last bits of `exp` and of the normal
distribution function, and the means equal R's `rowMeans` where R's long
double is a double (as on Apple silicon). The tests compare them with
StochTree 0.4.5's output at `atol = rtol = 1e-11`.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees, JSON

julia> dir = joinpath(pkgdir(BayesianAdditiveRegressionTrees), "test", "fixtures",
           "stochtree-0.4.5-import");

julia> fit = load_stochtree(joinpath(dir, "bart_probit.model.json"));

julia> X = [0.2 0.5 0.1 0.3; 0.9 0.4 0.6 0.7];

julia> p = predict(fit, X; scale = :probability);

julia> length(p), all(0 .< p .< 1), size(predict(fit, X; draws = true))
(2, true, (2, 8))
```
"""
function predict(
        fit::StochTreeFit, X; term::Symbol = :y_hat, scale::Symbol = :linear,
        draws::Bool = false, treatment = nothing, propensity = nothing, basis = nothing
    )
    term in fit.terms || throw(
        ArgumentError(
            "term = $(repr(term)) is not a term of this model; its terms are $(fit.terms)"
        )
    )
    scale in (:linear, :probability) || throw(
        ArgumentError(
            "scale must be :linear or :probability, got $(repr(scale))"
        )
    )
    if scale === :probability
        fit.link === :probit || throw(
            ArgumentError(
                "scale = :probability needs a probit model; this one has the $(fit.link) link"
            )
        )
        term === :variance_forest && throw(
            ArgumentError(
                "scale = :probability applies to a mean term, not to :variance_forest"
            )
        )
    end
    Xm = _st_matrix(X, fit.names)
    n = size(Xm, 1)
    out = fit.model === :bart ? _st_bart(fit, Xm, term, basis) :
        _st_bcf(fit, Xm, term, treatment, propensity)
    scale === :probability && (out = _normal_cdf.(out))
    return draws ? out : _st_row_means(out)
end

function _st_bart(fit::StochTreeFit, X::Matrix{Float64}, term::Symbol, basis)
    term === :variance_forest && (
        basis === nothing || throw(
            ArgumentError(
                "basis is used by the mean forest; do not pass it for :variance_forest"
            )
        )
    )
    term === :variance_forest && return _st_variance(fit, X)
    f = fit.mean_forest
    W = nothing
    if fit.nbasis > 0
        basis === nothing && throw(
            ArgumentError(
                "this model is a leaf regression: pass basis, a matrix with $(fit.nbasis) columns"
            )
        )
        basis isa AbstractMatrix && size(basis) == (size(X, 1), fit.nbasis) ||
            throw(
            ArgumentError(
                "basis must be a matrix of size $((size(X, 1), fit.nbasis)), " *
                    "got $(basis isa AbstractMatrix ? size(basis) : typeof(basis))"
            )
        )
        W = _st_finite("basis", basis)
    elseif basis !== nothing
        throw(ArgumentError("this model has constant leaves and takes no basis"))
    end
    raw = _st_forest_draws(f, X, W, false)
    y_std = fit.outcome_scale; y_bar = fit.outcome_mean
    return raw .* y_std .+ y_bar
end

function _st_bcf(fit::StochTreeFit, X::Matrix{Float64}, term::Symbol, treatment, propensity)
    n = size(X, 1)
    Xc = X
    if fit.propensity_covariate !== :none
        if propensity === nothing
            fit.propensity_model === nothing && throw(
                ArgumentError(
                    "this model uses a propensity covariate and has no internal propensity " *
                        "model: pass propensity, one value per row"
                )
            )
            pihat = predict(fit.propensity_model, X)
        else
            pihat = _st_column("propensity", propensity, n)
        end
        Xc = hcat(X, pihat)
    elseif propensity !== nothing
        throw(
            ArgumentError(
                "this model has no propensity covariate (propensity_covariate " *
                    "= \"none\"); do not pass propensity"
            )
        )
    end
    term === :variance_forest && return _st_variance(fit, Xc)
    Z = nothing
    if term === :y_hat
        treatment === nothing && throw(
            ArgumentError(
                "term = :y_hat of a BCF model needs treatment, one value per row"
            )
        )
        Z = _st_column("treatment", treatment, n)
    end
    y_std = fit.outcome_scale; y_bar = fit.outcome_mean
    mu = _st_forest_draws(fit.mean_forest, Xc, nothing, false) .* y_std .+ y_bar
    tau_raw = _st_forest_draws(fit.tau_forest, Xc, nothing, true)
    S = fit.nsamples
    cate = similar(tau_raw)
    for s in 1:S, i in 1:n
        r = tau_raw[i, s]
        if fit.adaptive_coding
            cate[i, s] = r * (fit.b1[s] - fit.b0[s]) * y_std
            mu[i, s] = mu[i, s] + r * fit.b0[s] * y_std
        else
            cate[i, s] = r * y_std
        end
    end
    if fit.tau_0 !== nothing
        for s in 1:S, i in 1:n
            if fit.adaptive_coding
                cate[i, s] = cate[i, s] + (fit.b1[s] - fit.b0[s]) * fit.tau_0[s]
                mu[i, s] = mu[i, s] + fit.b0[s] * fit.tau_0[s]
            else
                cate[i, s] = cate[i, s] + fit.tau_0[s]
            end
        end
    end
    term === :prognostic_function && return mu
    term === :cate && return cate
    return [mu[i, s] + cate[i, s] * Z[i] for i in 1:n, s in 1:S]
end

# ─── The shared verbs ───────────────────────────────────────────────────────
# A `StochTreeFit` is a prediction-only record of a model fitted by another
# engine (no training rows, no split counts, no move counts, no chain
# structure), so the verbs that summarise the package's own fits refuse it by
# name rather than with a `MethodError` (merge of the format-6 branches).

const _ST_VERB_REASON = "it is a prediction-only record of a model fitted by StochTree, " *
    "without the training rows, split counts, move counts or chains " *
    "of the package's fits; use predict(fit, X; draws = true)"

partial_dependence(fit::StochTreeFit, variable; kwargs...) =
    _throw_verb_refused("partial_dependence", fit, _ST_VERB_REASON)
convergence_diagnostics(fit::StochTreeFit; kwargs...) =
    _throw_verb_refused("convergence_diagnostics", fit, _ST_VERB_REASON)
varcount(fit::StochTreeFit) = _throw_verb_refused("varcount", fit, _ST_VERB_REASON)
variable_inclusion(fit::StochTreeFit; kwargs...) =
    _throw_verb_refused("variable_inclusion", fit, _ST_VERB_REASON)
acceptance_rates(fit::StochTreeFit) =
    _throw_verb_refused("acceptance_rates", fit, _ST_VERB_REASON)
_chains_functionals(fit::StochTreeFit) = _throw_verb_refused("Chains", fit, _ST_VERB_REASON)
