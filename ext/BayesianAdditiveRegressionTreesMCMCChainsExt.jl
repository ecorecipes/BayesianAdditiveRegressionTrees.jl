# Conversion of a fit's scalar functionals to an MCMCChains `Chains`.
module BayesianAdditiveRegressionTreesMCMCChainsExt

using BayesianAdditiveRegressionTrees: BayesianAdditiveRegressionTrees, BARTFit
using MCMCChains: MCMCChains, Chains

const BART = BayesianAdditiveRegressionTrees

"""
    Chains(fit::BARTFit; probes = true)

The scalar functionals of a fit as an MCMCChains `Chains`, with the chains
of the fit kept as separate chains and the iteration numbers of the saved
sweeps (`nburn + nthin`, `nburn + 2 nthin`, ...). Parameters: `sigma` (for a
model that has one), `leaf_scale` (the leaf standard deviation on the
transformed scale, for a fit made with `sample_leaf_scale`) and,
when the fit retained probes and `probes = true`, the regression function
at each probe row, `f_probe[i]`. Internals: `mean_tree_size` (leaves per
tree), `mean_tree_depth` and `total_leaves`.
"""
function MCMCChains.Chains(fit::BARTFit; probes::Bool = true)
    nprobes = (probes && fit.probe_draws !== nothing) ? size(fit.probe_draws, 3) : 0
    # A model without a noise standard deviation (probit) has no `sigma`.
    has_sigma = !isempty(fit.sigma)
    has_leaf = fit.leaf_variance !== nothing
    nsave, nchains = fit.transition.nsave, fit.transition.nchains
    parameters = vcat(
        has_sigma ? ["sigma"] : String[], has_leaf ? ["leaf_scale"] : String[],
        ["f_probe[$i]" for i in 1:nprobes]
    )
    internals = ["mean_tree_size", "mean_tree_depth", "total_leaves"]
    names = vcat(parameters, internals)
    values = Array{Float64, 3}(undef, nsave, length(names), nchains)
    sizes = BART.tree_sizes(fit)
    depths = BART.tree_depths(fit)
    first_probe = has_sigma + has_leaf
    for chain in 1:nchains, draw in 1:nsave
        has_sigma && (values[draw, 1, chain] = fit.sigma[draw, chain])
        has_leaf && (values[draw, has_sigma + 1, chain] = sqrt(fit.leaf_variance[draw, chain]))
        for i in 1:nprobes
            values[draw, first_probe + i, chain] = fit.probe_draws[draw, chain, i]
        end
        last_parameter = first_probe + nprobes
        values[draw, last_parameter + 1, chain] = sizes[draw, chain]
        values[draw, last_parameter + 2, chain] = depths[draw, chain]
        values[draw, last_parameter + 3, chain] = fit.nleaves[draw, chain]
    end
    transition = fit.transition
    iterations = range(
        transition.nburn + transition.nthin; step = transition.nthin,
        length = nsave
    )
    return Chains(
        values, Symbol.(names),
        (parameters = Symbol.(parameters), internals = Symbol.(internals));
        iterations = collect(iterations),
        info = (
            model_fingerprint = fit.model_fingerprint,
            transition_fingerprint = fit.transition_fingerprint,
        )
    )
end

"""
    Chains(fit)

The scalar functionals of any other MCMC fit as an MCMCChains `Chains`,
with the chains of the fit kept as separate chains: the parameters that
[`convergence_diagnostics`](@ref) checks, `sigma` where the model has one,
`mean_f` (or `mean_f[k]` per output or category), the mean over the training
rows of the regression function as `predict` reports it, `ate` for a
`BCFFit`, and the draws of a sampled leaf scale (`leaf_scale`, or
`mu_leaf_scale` and `tau_leaf_scale`). Iteration numbers are those of the saved sweeps where the fit
records its thinning. A `BMAFit` (no posterior draws), the time-to-event
fits (call it on their underlying `BARTFit`), a `ShardedFit` (call it on each
shard's `BARTFit` in `fit.fits`) and a `StochTreeFit` (a prediction-only
record of another engine's model) refuse with an `ArgumentError`.
"""
function MCMCChains.Chains(
        fit::Union{
            BART._ChainsFit, BART.BMAFit, BART._TimeToEventFit,
            BART.StochTreeFit, BART.ShardedFit,
        }
    )
    functionals, iterations = BART._chains_functionals(fit)
    names = first.(functionals)
    nsave, nchains = size(last(first(functionals)))
    values = Array{Float64, 3}(undef, nsave, length(names), nchains)
    for (j, (_, draws)) in enumerate(functionals), chain in 1:nchains, draw in 1:nsave
        values[draw, j, chain] = draws[draw, chain]
    end
    sections = (parameters = Symbol.(names),)
    return iterations === nothing ? Chains(values, Symbol.(names), sections) :
        Chains(values, Symbol.(names), sections; iterations = iterations)
end

end # module
