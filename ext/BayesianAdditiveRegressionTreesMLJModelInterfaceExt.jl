# MLJ models (src/integrations.jl, `BARTRegressor`, `BARTClassifier`). The
# regressor is deterministic: its prediction is the posterior mean of the
# regression function. The classifier is probabilistic: binary probit or
# logit, or a categorical model from binary fits.
module BayesianAdditiveRegressionTreesMLJModelInterfaceExt

using BayesianAdditiveRegressionTrees: BayesianAdditiveRegressionTrees
import MLJModelInterface as MMI

const BART = BayesianAdditiveRegressionTrees

MMI.@mlj_model mutable struct BARTRegressor <: MMI.Deterministic
    ntrees::Int = 200::(_ > 0)
    k::Float64 = 2.0::(_ > 0)
    nu::Float64 = 3.0::(_ > 0)
    calibration_q::Float64 = 0.9::(0 < _ < 1)
    alpha::Float64 = 0.95::(0 < _ < 1)
    beta::Float64 = 2.0::(_ >= 0)
    nburn::Int = 1000::(_ >= 0)
    nsave::Int = 1000::(_ > 0)
    nthin::Int = 1::(_ > 0)
    nchains::Int = 1::(_ > 0)
    seed::Union{Nothing, Int} = nothing
    missing_values::Symbol = :error::(_ in (:error, :impute, :indicator))
    impute::Symbol = :median::(_ in (:median, :mean))
    unseen_levels::Symbol = :error::(_ in (:error, :other))
end

# The keywords of `bart` that every BART model of MLJ shares.
function _bart_keywords(model)
    return (
        ntrees = model.ntrees, k = model.k, nu = model.nu,
        calibration_q = model.calibration_q, alpha = model.alpha, beta = model.beta,
        nburn = model.nburn, nsave = model.nsave, nthin = model.nthin,
        nchains = model.nchains, seed = model.seed, missing_values = model.missing_values,
        impute = model.impute, unseen_levels = model.unseen_levels,
    )
end

function MMI.fit(model::BARTRegressor, verbosity::Integer, X, y)
    fit = BART.bart(X, Float64.(y); _bart_keywords(model)...)
    report = (
        acceptance = BART.acceptance_rates(fit), sigest = fit.sigest,
        sigest_method = fit.sigest_method, seed = fit.transition.seed,
    )
    verbosity > 0 && @info "BARTRegressor: $(fit.model.ntrees) trees, " *
        "$(fit.transition.nchains) × $(fit.transition.nsave) draws"
    return fit, nothing, report
end

MMI.predict(::BARTRegressor, fitresult, Xnew) = BART.predict(fitresult, Xnew)
MMI.fitted_params(::BARTRegressor, fitresult) = (fit = fitresult,)

MMI.metadata_pkg(
    BARTRegressor;
    name = "BayesianAdditiveRegressionTrees",
    uuid = "e29c7508-f4c5-4b16-af77-a4fecfb7735a",
    url = "https://github.com/ecorecipes/BayesianAdditiveRegressionTrees.jl",
    julia = true,
    license = "MIT",
    is_wrapper = false
)

MMI.metadata_model(
    BARTRegressor;
    input_scitype = MMI.Table(
        Union{
            MMI.Continuous, MMI.Count, MMI.Multiclass,
            MMI.OrderedFactor, Missing,
        }
    ),
    target_scitype = AbstractVector{<:MMI.Continuous},
    supports_weights = false,
    load_path = "BayesianAdditiveRegressionTrees._mlj_model_type(:BARTRegressor)"
)

MMI.human_name(::Type{<:BARTRegressor}) = "Bayesian additive regression trees regressor"

# ─── Classifier (M8 follow-up) ──────────────────────────────────────────────
# Two classes: one binary fit (probit or logit) of the second class against
# the first, in the pool order of the target. More classes: `bart_multinomial`
# with `construction` (sequential, R BART's mbart; or one against rest,
# mbart2) on the integer codes of the pool order. The predictors are encoded
# by a `PredictorMap` fitted on the training table and kept in the fitted
# result, so prediction encodes new tables the same way.

MMI.@mlj_model mutable struct BARTClassifier <: MMI.Probabilistic
    link::Symbol = :probit::(_ in (:probit, :logit))
    construction::Symbol = :sequential::(_ in (:sequential, :one_vs_rest))
    ntrees::Int = 50::(_ > 0)
    k::Float64 = 2.0::(_ > 0)
    alpha::Float64 = 0.95::(0 < _ < 1)
    beta::Float64 = 2.0::(_ >= 0)
    nburn::Int = 1000::(_ >= 0)
    nsave::Int = 1000::(_ > 0)
    nthin::Int = 1::(_ > 0)
    nchains::Int = 1::(_ > 0)
    seed::Union{Nothing, Int} = nothing
    missing_values::Symbol = :error::(_ in (:error, :impute, :indicator))
    impute::Symbol = :median::(_ in (:median, :mean))
    unseen_levels::Symbol = :error::(_ in (:error, :other))
end

function MMI.fit(model::BARTClassifier, verbosity::Integer, X, y)
    classes = MMI.classes(y[1])
    codes = MMI.int(y)
    absent = [string(c) for (j, c) in enumerate(classes) if !any(==(j), codes)]
    isempty(absent) || throw(
        ArgumentError(
            "BARTClassifier needs training rows of every class of the target's pool; no row " *
                "has class $(join(absent, ", ")) (of $(join(string.(classes), ", ")))"
        )
    )
    map = BART.PredictorMap(
        X; missing_values = model.missing_values, impute = model.impute,
        unseen_levels = model.unseen_levels
    )
    matrix = BART.encode_predictors(map, X)
    run = (
        ntrees = model.ntrees, k = model.k, alpha = model.alpha, beta = model.beta,
        nburn = model.nburn, nsave = model.nsave, nthin = model.nthin,
        nchains = model.nchains, seed = model.seed,
    )
    if length(classes) == 2
        outcome = model.link === :probit ? BART.ProbitOutcome() : BART.LogitOutcome()
        fit = BART.bart(matrix, Int.(codes .== 2); outcome = outcome, run...)
        seed = fit.transition.seed
    else
        fit = BART.bart_multinomial(
            matrix, Int.(codes); construction = model.construction,
            link = model.link, run...
        )
        seed = fit.seed
    end
    verbosity > 0 && @info "BARTClassifier: $(length(classes)) classes, $(model.link) link"
    fitresult = (fit = fit, preprocessing = map, classes = classes)
    return fitresult, nothing, (seed = seed, nclasses = length(classes))
end

function MMI.predict(::BARTClassifier, fitresult, Xnew)
    matrix = BART.encode_predictors(fitresult.preprocessing, Xnew)
    if length(fitresult.classes) == 2
        p = Float64.(BART.predict(fitresult.fit, matrix))
        probabilities = hcat(1 .- p, p)
    else
        probabilities = BART.predict(fitresult.fit, matrix)
    end
    return MMI.UnivariateFinite(fitresult.classes, probabilities)
end

MMI.fitted_params(::BARTClassifier, fitresult) =
    (fit = fitresult.fit, preprocessing = fitresult.preprocessing)

MMI.metadata_pkg(
    BARTClassifier;
    name = "BayesianAdditiveRegressionTrees",
    uuid = "e29c7508-f4c5-4b16-af77-a4fecfb7735a",
    url = "https://github.com/ecorecipes/BayesianAdditiveRegressionTrees.jl",
    julia = true,
    license = "MIT",
    is_wrapper = false
)

MMI.metadata_model(
    BARTClassifier;
    input_scitype = MMI.Table(
        Union{
            MMI.Continuous, MMI.Count, MMI.Multiclass,
            MMI.OrderedFactor, Missing,
        }
    ),
    target_scitype = AbstractVector{<:MMI.Finite},
    supports_weights = false,
    load_path = "BayesianAdditiveRegressionTrees._mlj_model_type(:BARTClassifier)"
)

MMI.human_name(::Type{<:BARTClassifier}) = "Bayesian additive regression trees classifier"

MMI.docstring(::Type{<:BARTClassifier}) = """
    BARTClassifier

Binary and multiclass Bayesian additive regression trees from
BayesianAdditiveRegressionTrees.jl. A probabilistic classifier: `predict` returns a
`UnivariateFinite` distribution per row whose class probabilities are posterior means.
Two classes: one probit or logit fit (`link`) of the second class of the target's pool
against the first. More classes: `bart_multinomial` with `link` and `construction`
(`:sequential`, R BART's mbart; `:one_vs_rest`, mbart2). Every class of the pool must
have training rows. Hyperparameters: `link`, `construction`, `ntrees`, `k`, `alpha`,
`beta`, `nburn`, `nsave`, `nthin`, `nchains`, `seed` and the `PredictorMap` options
`missing_values`, `impute`, `unseen_levels`. Fitted parameters: `fit` (a `BARTFit` or a
`MultinomialFit`) and `preprocessing` (the `PredictorMap`). Report: `seed`, `nclasses`.
"""

MMI.docstring(::Type{<:BARTRegressor}) = """
    BARTRegressor

Gaussian Bayesian additive regression trees from BayesianAdditiveRegressionTrees.jl.
A deterministic regressor: `predict` returns the posterior mean of the regression
function. Hyperparameters are keywords of `bart` (`ntrees`, `k`, `nu`, `calibration_q`,
`alpha`, `beta`, `nburn`, `nsave`, `nthin`, `nchains`, `seed`) and of `PredictorMap`
(`missing_values`, `impute`, `unseen_levels`). Fitted parameters: `fit`, the `BARTFit`.
Report: `acceptance`, `sigest`, `sigest_method`, `seed`.
"""

# ─── The MIA model (feature-superset gap 14) ────────────────────────────────
# `bart_mia` on a table of numeric columns with missing values; the
# prediction is the posterior mean.

MMI.@mlj_model mutable struct MIARegressor <: MMI.Deterministic
    ntrees::Int = 50::(_ > 0)
    k::Float64 = 2.0::(_ > 0)
    nu::Float64 = 3.0::(_ > 0)
    calibration_q::Float64 = 0.9::(0 < _ < 1)
    alpha::Float64 = 0.95::(0 < _ < 1)
    beta::Float64 = 2.0::(_ >= 0)
    nburn::Int = 250::(_ >= 0)
    nsave::Int = 1000::(_ > 0)
    nthin::Int = 1::(_ > 0)
    nchains::Int = 1::(_ > 0)
    seed::Union{Nothing, Int} = nothing
    missing_indicators::Bool = false
    impute_mean::Bool = false
    impute_forest::Bool = false
    interaction_constraints::Union{Nothing, Vector} = nothing
end

function MMI.fit(model::MIARegressor, verbosity::Integer, X, y)
    fit = BART.bart_mia(
        X, Float64.(y); ntrees = model.ntrees, k = model.k, nu = model.nu,
        calibration_q = model.calibration_q, alpha = model.alpha, beta = model.beta,
        nburn = model.nburn, nsave = model.nsave, nthin = model.nthin,
        nchains = model.nchains, seed = model.seed,
        missing_indicators = model.missing_indicators, impute_mean = model.impute_mean,
        impute_forest = model.impute_forest,
        interaction_constraints = model.interaction_constraints
    )
    report = (
        acceptance = BART.acceptance_rates(fit), names = copy(fit.names),
        seed = fit.seed,
    )
    verbosity > 0 && @info "MIARegressor: $(fit.ntrees) trees, $(length(fit.names)) " *
        "model columns, $(fit.nchains) × $(fit.nsave) draws"
    return fit, nothing, report
end

MMI.predict(::MIARegressor, fitresult, Xnew) = BART.predict(fitresult, Xnew)
MMI.fitted_params(::MIARegressor, fitresult) = (fit = fitresult,)

MMI.metadata_pkg(
    MIARegressor;
    name = "BayesianAdditiveRegressionTrees",
    uuid = "e29c7508-f4c5-4b16-af77-a4fecfb7735a",
    url = "https://github.com/ecorecipes/BayesianAdditiveRegressionTrees.jl",
    julia = true,
    license = "MIT",
    is_wrapper = false
)

MMI.metadata_model(
    MIARegressor;
    input_scitype = MMI.Table(Union{MMI.Continuous, MMI.Count, Missing}),
    target_scitype = AbstractVector{<:MMI.Continuous},
    supports_weights = false,
    load_path = "BayesianAdditiveRegressionTrees._mlj_model_type(:MIARegressor)"
)

MMI.human_name(::Type{<:MIARegressor}) = "BART with missingness incorporated in attributes"

MMI.docstring(::Type{<:MIARegressor}) = """
    MIARegressor

Bayesian additive regression trees with missingness incorporated in attributes (the
missing-data model of bartMachine) from BayesianAdditiveRegressionTrees.jl: `bart_mia`.
A deterministic regressor: `predict` returns the posterior mean. The features are a table
of numeric columns that may hold `missing`. Hyperparameters are keywords of `bart_mia`
(`ntrees`, `k`, `nu`, `calibration_q`, `alpha`, `beta`, `nburn`, `nsave`, `nthin`,
`nchains`, `seed`, `missing_indicators`, `impute_mean`, `impute_forest`,
`interaction_constraints`). Fitted parameters: `fit`, the `MIAFit`. Report: `acceptance`,
`names`, `seed`.
"""

function __init__()
    BART._MLJ_MODEL_TYPES[:MIARegressor] = MIARegressor
    BART._MLJ_MODEL_TYPES[:BARTRegressor] = BARTRegressor
    BART._MLJ_MODEL_TYPES[:BARTClassifier] = BARTClassifier
    return nothing
end

end # module
