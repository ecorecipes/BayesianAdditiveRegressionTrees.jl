# Independent exact reference for the M5 probit outcome: the posterior of
# the tree structures and of the class probability at fixed points, with the
# latent variables and the leaf values integrated out.
#
# Nothing here uses the package. Model (design note specs/probit-outcome):
# y_i = [z_i > 0], z_i = o + f(x_i) + e_i, e_i ~ N(0, 1), f the sum of the
# leaf values of the trees, each leaf value N(0, tau2) independently, and the
# tree prior of tree_reference.jl. Integrating z_i gives
# P(y_i | f) = Phi(o + f(x_i)) for y_i = 1 and 1 - Phi(o + f(x_i)) for
# y_i = 0. Given the structures the rows of one leaf of one tree share its
# value, so
#
#  - one tree: P(y | T) is a product over its leaves of one-dimensional
#    integrals over the leaf value;
#  - two trees: conditionally on the leaf values of the first tree, the
#    integral over the second tree's leaf values factorizes over its leaves,
#    so P(y | T1, T2) is an outer integral over the first tree's leaves (at
#    most two here, max_depth = 1) of a product of one-dimensional integrals.
#
# Every one-dimensional integral against N(0, tau2) is computed by composite
# Gauss-Legendre quadrature against the normal density (`hermite` below),
# and the tests require two numbers of panels to agree, which is the
# validation of the accuracy. The class
# probability at a point is E[Phi(o + f(x))], computed the same way with the
# extra factor Phi(o + f(x)) in the integrand.

module ProbitReference

using LinearAlgebra: SymTridiagonal, eigen
using SpecialFunctions: erfc
using ..TreeReference

normal_cdf(x) = erfc(-x / sqrt(2)) / 2

# Nodes and weights with sum_k w_k g(t_k) ≈ E[g(T)], T ~ N(0, 1): composite
# Gauss-Legendre (16 nodes per panel, by the Golub-Welsch method) on
# [-12, 12] against the normal density, with `panels` equal panels. The
# integrands are analytic but change on the scale of 1 / tau, which
# Gauss-Hermite resolves slowly; the mass beyond 12 standard deviations is
# below 1e-32.
function hermite(panels::Int)
    J = SymTridiagonal(zeros(16), [k / sqrt(4k^2 - 1) for k in 1:15])
    decomposition = eigen(J)
    x = decomposition.values
    w = decomposition.vectors[1, :] .^ 2 .* 2
    h = 24 / panels
    nodes = Float64[]
    weights = Float64[]
    for k in 0:(panels - 1)
        center = -12 + (k + 0.5) * h
        for j in eachindex(x)
            t = center + x[j] * h / 2
            push!(nodes, t)
            push!(weights, w[j] * h / 2 * exp(-t^2 / 2) / sqrt(2pi))
        end
    end
    return nodes, weights
end

# log P(rows | leaf value mu) for the labels.
loglik_rows(labels, mean) = sum(
    y ? log(normal_cdf(mean)) : log(normal_cdf(-mean))
        for y in labels; init = 0.0
)

# The leaf of each row and of each probe, as paths.
function leaves_of(s::TreeReference.Support, @nospecialize(tree), X)
    out = Any[]
    for i in axes(X, 1)
        node = tree
        path = ()
        while node !== nothing
            v, k, left, right = node
            if X[i, v] <= s.cuts[v][k]
                path = (path..., :l)
                node = left
            else
                path = (path..., :r)
                node = right
            end
        end
        push!(out, path)
    end
    return out
end

# One tree: log P(y | T) and E[Phi(o + f(x_q)) | y, T] for each probe.
function one_tree(s, @nospecialize(tree), labels, offset, tau2, probes, nodes)
    t, w = hermite(nodes)
    tau = sqrt(tau2)
    row_leaf = leaves_of(s, tree, s.X)
    probe_leaf = leaves_of(s, tree, probes)
    logp = 0.0
    probe_mean = zeros(size(probes, 1))
    for leaf in unique(row_leaf)
        ys = labels[findall(==(leaf), row_leaf)]
        values = [loglik_rows(ys, offset + tau * tk) for tk in t]
        top = maximum(values)
        weights = w .* exp.(values .- top)
        marginal = sum(weights)
        logp += top + log(marginal)
        for q in axes(probes, 1)
            probe_leaf[q] == leaf || continue
            probe_mean[q] = sum(weights .* normal_cdf.(offset .+ tau .* t)) / marginal
        end
    end
    # A probe in a leaf with no training row: its value has the prior.
    for q in axes(probes, 1)
        probe_leaf[q] in row_leaf && continue
        probe_mean[q] = sum(w .* normal_cdf.(offset .+ tau .* t))
    end
    return logp, probe_mean
end

# Two trees, the first with at most two leaves: log P(y | T1, T2) and the
# class probability at each probe given (T1, T2).
function two_trees(
        s, @nospecialize(tree1), @nospecialize(tree2), labels, offset, tau2,
        probes, nodes
    )
    t, w = hermite(nodes)
    tau = sqrt(tau2)
    rows1 = leaves_of(s, tree1, s.X)
    rows2 = leaves_of(s, tree2, s.X)
    probes1 = leaves_of(s, tree1, probes)
    probes2 = leaves_of(s, tree2, probes)
    leaves1 = unique(vcat(rows1, probes1))
    leaves2 = unique(vcat(rows2, probes2))
    length(leaves1) <= 2 || error("the outer integral is written for at most two leaves")
    nq = size(probes, 1)
    # Outer grid over the first tree's leaf values (a second leaf with no
    # row still gets a dimension when a probe falls in it).
    outer = length(leaves1) == 1 ? [(a,) for a in eachindex(t)] :
        [(a, b) for a in eachindex(t), b in eachindex(t)]
    log_terms = Float64[]
    probe_terms = zeros(length(outer), nq)
    for (index, point) in enumerate(outer)
        mu1 = Dict(leaves1[j] => tau * t[point[j]] for j in eachindex(leaves1))
        weight1 = prod(w[point[j]] for j in eachindex(leaves1))
        total = log(weight1)
        inner_probe = ones(nq)
        for leaf in leaves2
            members = findall(==(leaf), rows2)
            values = [
                sum(
                    (
                        labels[i] ? log(normal_cdf(offset + mu1[rows1[i]] + tau * tk)) :
                            log(normal_cdf(-(offset + mu1[rows1[i]] + tau * tk)))
                    )
                        for i in members; init = 0.0
                ) for tk in t
            ]
            top = maximum(values)
            weights = w .* exp.(values .- top)
            marginal = sum(weights)
            total += top + log(marginal)
            for q in 1:nq
                probes2[q] == leaf || continue
                inner_probe[q] = sum(
                    weights .* normal_cdf.(
                        offset + mu1[probes1[q]] .+
                            tau .* t
                    )
                ) / marginal
            end
        end
        push!(log_terms, total)
        probe_terms[index, :] = inner_probe
    end
    top = maximum(log_terms)
    weights = exp.(log_terms .- top)
    evidence = sum(weights)
    return top + log(evidence), vec(sum(weights .* probe_terms; dims = 1)) ./ evidence
end

"""
The exact posterior of the probit model with `m` trees (1, or 2 with each
tree of at most two leaves) on the support `s`: the trees, the joint states,
their posterior probabilities and the posterior class probability at each
probe. `nodes` is the number of quadrature panels (16 nodes each).
`enumerated` is the one-tree support as `(tree, mass)` pairs, by default the
local legal-rule prior; the masses of the globally conditioned prior of
grid_tree_reference.jl may be passed, unnormalized.
"""
function posterior(
        s, labels, offset, tau2, m, probes; nodes = 80,
        enumerated = TreeReference.enumerate_trees(s)
    )
    trees = first.(enumerated)
    prior = last.(enumerated)
    states = m == 1 ? [(i,) for i in eachindex(trees)] :
        vec([(i, j) for i in eachindex(trees), j in eachindex(trees)])
    logpost = Float64[]
    probe_given = Vector{Vector{Float64}}()
    for state in states
        logl, probe = m == 1 ?
            one_tree(s, trees[state[1]], labels, offset, tau2, probes, nodes) :
            two_trees(
                s, trees[state[1]], trees[state[2]], labels, offset, tau2,
                probes, nodes
            )
        push!(logpost, logl + sum(log(prior[j]) for j in state))
        push!(probe_given, probe)
    end
    top = maximum(logpost)
    probabilities = exp.(logpost .- top)
    probabilities ./= sum(probabilities)
    probe_mean = sum(probabilities[k] .* probe_given[k] for k in eachindex(states))
    return (
        trees = trees, states = states, probabilities = probabilities,
        probe_mean = probe_mean,
    )
end

end # module
