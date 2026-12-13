# R-hat and effective sample sizes of the noise standard deviation for
# `convergence_diagnostics` and the display of a fit (src/diagnostics.jl).
module BayesianAdditiveRegressionTreesMCMCDiagnosticToolsExt

using BayesianAdditiveRegressionTrees: BayesianAdditiveRegressionTrees
using MCMCDiagnosticTools: MCMCDiagnosticTools

const BART = BayesianAdditiveRegressionTrees

# `draws` is `nsave × nchains`; MCMCDiagnosticTools takes draws × chains ×
# parameters. Rank-normalized split R-hat, bulk and tail ESS (Vehtari et
# al. 2021). A computation that fails on degenerate draws (too few, or
# constant) gives NaN, which `convergence_diagnostics` reports as a warning.
function BART._rhat_ess(draws::Matrix{Float64})
    samples = reshape(draws, size(draws, 1), size(draws, 2), 1)
    values = try
        (
            only(MCMCDiagnosticTools.rhat(samples)),
            only(MCMCDiagnosticTools.ess(samples; kind = :bulk)),
            only(MCMCDiagnosticTools.ess(samples; kind = :tail)),
        )
    catch err
        err isa Union{ArgumentError, DomainError, DimensionMismatch, BoundsError} || rethrow()
        (NaN, NaN, NaN)
    end
    return map(x -> x === missing ? NaN : Float64(x), values)
end

end # module
