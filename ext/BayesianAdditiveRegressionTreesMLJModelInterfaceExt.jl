# MLJ models (src/integrations.jl, `BARTRegressor`). The regressor is
# deterministic: its prediction is the posterior mean of the regression
# function. The fitting code is shared through `_bart_keywords` so that a
# probabilistic classifier can be added beside it when the probit outcome
# exists.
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
    seed::Union{Nothing,Int} = nothing
    missing_values::Symbol = :error::(_ in (:error, :impute, :indicator))
    impute::Symbol = :median::(_ in (:median, :mean))
    unseen_levels::Symbol = :error::(_ in (:error, :other))
end

# The keywords of `bart` that every BART model of MLJ shares.
function _bart_keywords(model)
    return (ntrees = model.ntrees, k = model.k, nu = model.nu,
        calibration_q = model.calibration_q, alpha = model.alpha, beta = model.beta,
        nburn = model.nburn, nsave = model.nsave, nthin = model.nthin,
        nchains = model.nchains, seed = model.seed, missing_values = model.missing_values,
        impute = model.impute, unseen_levels = model.unseen_levels)
end

function MMI.fit(model::BARTRegressor, verbosity::Integer, X, y)
    fit = BART.bart(X, Float64.(y); _bart_keywords(model)...)
    report = (acceptance = BART.acceptance_rates(fit), sigest = fit.sigest,
        sigest_method = fit.sigest_method, seed = fit.transition.seed)
    verbosity > 0 && @info "BARTRegressor: $(fit.model.ntrees) trees, " *
                           "$(fit.transition.nchains) × $(fit.transition.nsave) draws"
    return fit, nothing, report
end

MMI.predict(::BARTRegressor, fitresult, Xnew) = BART.predict(fitresult, Xnew)
MMI.fitted_params(::BARTRegressor, fitresult) = (fit = fitresult,)

MMI.metadata_pkg(BARTRegressor;
    name = "BayesianAdditiveRegressionTrees",
    uuid = "e29c7508-f4c5-4b16-af77-a4fecfb7735a",
    url = "https://github.com/ecorecipes/BayesianAdditiveRegressionTrees.jl",
    julia = true,
    license = "MIT",
    is_wrapper = false)

MMI.metadata_model(BARTRegressor;
    input_scitype = MMI.Table(Union{MMI.Continuous,MMI.Count,MMI.Multiclass,
        MMI.OrderedFactor,Missing}),
    target_scitype = AbstractVector{<:MMI.Continuous},
    supports_weights = false,
    load_path = "BayesianAdditiveRegressionTrees._mlj_model_type(:BARTRegressor)")

MMI.human_name(::Type{<:BARTRegressor}) = "Bayesian additive regression trees regressor"

MMI.docstring(::Type{<:BARTRegressor}) = """
    BARTRegressor

Gaussian Bayesian additive regression trees from BayesianAdditiveRegressionTrees.jl.
A deterministic regressor: `predict` returns the posterior mean of the regression
function. Hyperparameters are keywords of `bart` (`ntrees`, `k`, `nu`, `calibration_q`,
`alpha`, `beta`, `nburn`, `nsave`, `nthin`, `nchains`, `seed`) and of `PredictorMap`
(`missing_values`, `impute`, `unseen_levels`). Fitted parameters: `fit`, the `BARTFit`.
Report: `acceptance`, `sigest`, `sigest_method`, `seed`.
"""

function __init__()
    BART._MLJ_MODEL_TYPES[:BARTRegressor] = BARTRegressor
    return nothing
end

end # module
