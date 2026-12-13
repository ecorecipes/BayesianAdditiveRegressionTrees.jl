# Independent exact reference for the M8 binary outcomes with a general link:
# the posterior of the structure of one tree and of the class probability at
# fixed points, with the leaf values integrated out by quadrature.
#
# Nothing here uses the package. Model: P(y_i = 1 | f) = F(o + f(x_i)), F a
# distribution function (the normal for probit, the logistic for logit), f
# the leaf value of one tree, each leaf value N(0, tau2) independently, and
# the tree prior of tree_reference.jl (or the unnormalized masses of
# grid_tree_reference.jl). Given the structure the rows of one leaf share its
# value, so P(y | T) is a product over leaves of one-dimensional integrals
# against N(0, tau2), computed by the composite Gauss-Legendre rule of
# m5_probit_reference.jl (ProbitReference.hermite). The class probability at
# a point is E[F(o + f(x))].

module BinaryReference

using ..TreeReference
using ..ProbitReference: hermite, leaves_of, normal_cdf

logistic_cdf(x) = x >= 0 ? 1 / (1 + exp(-x)) : exp(x) / (1 + exp(x))
# log F(x) and log(1 - F(x)) = log F(-x) for a symmetric F.
log_logistic(x) = x >= 0 ? -log1p(exp(-x)) : x - log1p(exp(x))

function loglik_rows(labels, mean, cdf)
    if cdf === logistic_cdf
        return sum(y ? log_logistic(mean) : log_logistic(-mean) for y in labels; init = 0.0)
    end
    return sum(y ? log(cdf(mean)) : log(cdf(-mean)) for y in labels; init = 0.0)
end

function one_tree(s, @nospecialize(tree), labels, offset, tau2, probes, nodes, cdf)
    t, w = hermite(nodes)
    tau = sqrt(tau2)
    row_leaf = leaves_of(s, tree, s.X)
    probe_leaf = leaves_of(s, tree, probes)
    logp = 0.0
    probe_mean = zeros(size(probes, 1))
    for leaf in unique(row_leaf)
        ys = labels[findall(==(leaf), row_leaf)]
        values = [loglik_rows(ys, offset + tau * tk, cdf) for tk in t]
        top = maximum(values)
        weights = w .* exp.(values .- top)
        marginal = sum(weights)
        logp += top + log(marginal)
        for q in axes(probes, 1)
            probe_leaf[q] == leaf || continue
            probe_mean[q] = sum(weights .* cdf.(offset .+ tau .* t)) / marginal
        end
    end
    for q in axes(probes, 1)
        probe_leaf[q] in row_leaf && continue
        probe_mean[q] = sum(w .* cdf.(offset .+ tau .* t))
    end
    return logp, probe_mean
end

"""
The exact posterior of the binary model with one tree on the support `s`,
link distribution function `cdf`: the trees, their posterior probabilities
and the posterior class probability at each probe.
"""
function posterior(
        s, labels, offset, tau2, probes; cdf, nodes = 80,
        enumerated = TreeReference.enumerate_trees(s)
    )
    trees = first.(enumerated)
    prior = last.(enumerated)
    logpost = Float64[]
    probe_given = Vector{Vector{Float64}}()
    for (i, tree) in enumerate(trees)
        logl, probe = one_tree(s, tree, labels, offset, tau2, probes, nodes, cdf)
        push!(logpost, logl + log(prior[i]))
        push!(probe_given, probe)
    end
    top = maximum(logpost)
    probabilities = exp.(logpost .- top)
    probabilities ./= sum(probabilities)
    probe_mean = sum(probabilities[k] .* probe_given[k] for k in eachindex(trees))
    return (
        trees = trees, states = [(i,) for i in eachindex(trees)],
        probabilities = probabilities, probe_mean = probe_mean,
    )
end

end # module
