# Independent exact reference for the M8 accelerated failure time model with
# right censoring: the posterior of the structure of one tree, of the noise
# variance and of the regression function at fixed points.
#
# Nothing here uses the package. Model on the transformed scale (the log
# time centred and scaled): y*_i = mu_leaf(i) + w_i sqrt(v) e_i, e_i ~ N(0, 1),
# each leaf value N(0, tau2), v ~ InverseGamma(nu/2, nu lambda/2), the tree
# prior of tree_reference.jl. A row with status 1 observes y*_i; a row with
# status 0 observes only that its value exceeds y*_i, so it contributes
# 1 - Phi((y*_i - mu) / (w_i sqrt v)). Given the tree and v the leaves are
# independent, so
#
#   P(y | T) = int IG(v) prod_leaves int N(mu; 0, tau2) prod_{i in leaf} L_i(mu, v) dmu dv,
#
# with the inner integrals by the composite Gauss-Legendre rule of
# m5_probit_reference.jl against the normal density and the outer one by
# Gauss-Legendre on log v over a range that holds the posterior mass.

module AFTReference

using LinearAlgebra: SymTridiagonal, eigen
using SpecialFunctions: erfc, loggamma
using ..TreeReference
using ..ProbitReference: hermite, leaves_of

log_normal_sf(z) = log(erfc(z / sqrt(2)) / 2)

function legendre(n, a, b)
    J = SymTridiagonal(zeros(n), [k / sqrt(4k^2 - 1) for k in 1:(n - 1)])
    decomposition = eigen(J)
    x = decomposition.values
    w = decomposition.vectors[1, :] .^ 2 .* 2
    return (a + b) / 2 .+ (b - a) / 2 .* x, w .* (b - a) / 2
end

function loglik(y, observed, w, mu, v)
    total = 0.0
    for i in eachindex(y)
        sd = w[i] * sqrt(v)
        z = (y[i] - mu) / sd
        total += observed[i] ? -z^2 / 2 - log(sd) - log(2pi) / 2 : log_normal_sf(z)
    end
    return total
end

"""
The exact posterior with one tree on support `s` for transformed responses
`y`, statuses `observed` (true for an event), multipliers `w`, leaf variance
`tau2` and noise prior `(nu, lambda)`: tree probabilities, the posterior mean
of the noise variance and of the function at each probe.
"""
function posterior(
        s, y, observed, w, tau2, nu, lambda, probes; nodes = 40, vnodes = 200,
        logv_range = (log(1.0e-4), log(1.0e2))
    )
    t, wt = hermite(nodes)
    tau = sqrt(tau2)
    u, wu = legendre(vnodes, logv_range...)
    shape, scale = nu / 2, nu * lambda / 2
    # log of the IG density of v = exp(u), times the Jacobian v.
    logprior_v = [
        shape * log(scale) - loggamma(shape) - (shape + 1) * ui - scale / exp(ui) + ui
            for ui in u
    ]
    enumerated = TreeReference.enumerate_trees(s)
    trees = first.(enumerated)
    logpost = Float64[]
    mean_v = Float64[]
    probe_mean = Vector{Vector{Float64}}()
    for (tree, mass) in enumerated
        row_leaf = leaves_of(s, tree, s.X)
        probe_leaf = leaves_of(s, tree, probes)
        leaves = unique(row_leaf)
        # For each v: the log marginal of every leaf and the leaf's posterior
        # mean of mu.
        logv = zeros(length(u))
        leaf_mean = Dict(leaf => zeros(length(u)) for leaf in leaves)
        for (a, ua) in enumerate(u)
            v = exp(ua)
            for leaf in leaves
                members = findall(==(leaf), row_leaf)
                values = [
                    loglik(y[members], observed[members], w[members], tau * tk, v)
                        for tk in t
                ]
                top = maximum(values)
                weights = wt .* exp.(values .- top)
                marginal = sum(weights)
                logv[a] += top + log(marginal)
                leaf_mean[leaf][a] = sum(weights .* (tau .* t)) / marginal
            end
        end
        terms = log.(wu) .+ logprior_v .+ logv
        top = maximum(terms)
        weights = exp.(terms .- top)
        evidence = sum(weights)
        push!(logpost, log(mass) + top + log(evidence))
        push!(mean_v, sum(weights .* exp.(u)) / evidence)
        push!(
            probe_mean, [
                probe_leaf[q] in leaves ?
                    sum(weights .* leaf_mean[probe_leaf[q]]) / evidence : 0.0
                    for q in axes(probes, 1)
            ]
        )
    end
    top = maximum(logpost)
    probabilities = exp.(logpost .- top)
    probabilities ./= sum(probabilities)
    return (
        trees = trees, probabilities = probabilities,
        mean_v = sum(probabilities .* mean_v),
        probe_mean = sum(probabilities[k] .* probe_mean[k] for k in eachindex(trees)),
    )
end

end # module
