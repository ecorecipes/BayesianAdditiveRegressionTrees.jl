# Independent exact posteriors for the particle-Gibbs tests (M9,
# test_pgbart.jl). Nothing here uses the package: trees and their prior
# masses come from TreeReference (complete enumeration), leaf routing from
# EnsembleReference.leaf_path.
#
# 1. `gaussian_fixed_v`: an ensemble of m trees, every leaf N(0, tau2), the
#    response N(f, v I) with v known. Given the structures,
#    y ~ N(0, v I + tau2 K) with K[a, b] the number of trees in which rows a
#    and b share a leaf, and f(x) at a probe is jointly normal with y; the
#    formulas are those of EnsembleReference.posterior at one value of v.
# 2. `poisson_one_tree`: one tree, leaf value v ~ N(0, tau2), y_i ~
#    Poisson(exp(v)) in the leaf of row i. The leaves are conditionally
#    independent, so the marginal likelihood of a tree is a product of
#    one-dimensional integrals, done by Simpson's rule on a grid of v; the
#    probe moments are posterior moments of the value of the probe's leaf.

module PGReference

using LinearAlgebra: Symmetric, eigen
using SpecialFunctions: loggamma
using ..TreeReference
using ..EnsembleReference: leaf_path

function gaussian_fixed_v(s::TreeReference.Support, y::Vector{Float64}, m::Int,
    tau2::Float64, v::Float64, probes::Matrix{Float64})
    enumerated = TreeReference.enumerate_trees(s)
    trees = first.(enumerated)
    tree_prior = last.(enumerated)
    n = length(y)
    nprobes = size(probes, 1)
    train_leaf = [[leaf_path(s, tree, s.X[i, :]) for i in 1:n] for tree in trees]
    probe_leaf = [[leaf_path(s, tree, probes[q, :]) for q in 1:nprobes] for tree in trees]
    states = vec(collect(Iterators.product(ntuple(_ -> 1:length(trees), m)...)))
    logw = zeros(length(states))
    mean_f = zeros(length(states), nprobes)
    second_f = zeros(length(states), nprobes)
    for (index, state) in enumerate(states)
        K = zeros(n, n)
        for j in state, a in 1:n, b in 1:n
            K[a, b] += train_leaf[j][a] == train_leaf[j][b]
        end
        d, U = eigen(Symmetric(K))
        w = U' * y
        total = v .+ tau2 .* d
        logw[index] = sum(log(tree_prior[j]) for j in state) -
                      sum(log.(2pi .* total)) / 2 - sum(w .^ 2 ./ total) / 2
        for q in 1:nprobes
            k = [sum(Float64(train_leaf[j][a] == probe_leaf[j][q]) for j in state) for a in 1:n]
            a = U' * k
            mean = tau2 * sum(a .* w ./ total)
            variance = m * tau2 - tau2^2 * sum(a .^ 2 ./ total)
            mean_f[index, q] = mean
            second_f[index, q] = variance + mean^2
        end
    end
    p = exp.(logw .- maximum(logw))
    p ./= sum(p)
    return (trees = trees, states = states, probabilities = p,
        probe_mean = vec(p' * mean_f), probe_second = vec(p' * second_f))
end

# 3. `gaussian_fixed_v_outputs`: several outputs whose trees share their
#    structures (backlog gap 10). Given the m structures, the outputs are
#    independent, each the model of 1 with its own column of `Y` and its own
#    leaf values; the structure weight is the prior times the product of the
#    outputs' marginal likelihoods. Probe moments output after output.
function gaussian_fixed_v_outputs(s::TreeReference.Support, Y::Matrix{Float64}, m::Int,
    tau2::Float64, v::Float64, probes::Matrix{Float64})
    enumerated = TreeReference.enumerate_trees(s)
    trees = first.(enumerated)
    tree_prior = last.(enumerated)
    n, k = size(Y)
    nprobes = size(probes, 1)
    train_leaf = [[leaf_path(s, tree, s.X[i, :]) for i in 1:n] for tree in trees]
    probe_leaf = [[leaf_path(s, tree, probes[q, :]) for q in 1:nprobes] for tree in trees]
    states = vec(collect(Iterators.product(ntuple(_ -> 1:length(trees), m)...)))
    logw = zeros(length(states))
    mean_f = zeros(length(states), nprobes * k)
    second_f = zeros(length(states), nprobes * k)
    for (index, state) in enumerate(states)
        K = zeros(n, n)
        for j in state, a in 1:n, b in 1:n
            K[a, b] += train_leaf[j][a] == train_leaf[j][b]
        end
        d, U = eigen(Symmetric(K))
        total = v .+ tau2 .* d
        logw[index] = sum(log(tree_prior[j]) for j in state)
        for o in 1:k
            w = U' * Y[:, o]
            logw[index] += -sum(log.(2pi .* total)) / 2 - sum(w .^ 2 ./ total) / 2
            for q in 1:nprobes
                kq = [sum(Float64(train_leaf[j][a] == probe_leaf[j][q]) for j in state)
                      for a in 1:n]
                a = U' * kq
                mean = tau2 * sum(a .* w ./ total)
                variance = m * tau2 - tau2^2 * sum(a .^ 2 ./ total)
                mean_f[index, (o-1)*nprobes+q] = mean
                second_f[index, (o-1)*nprobes+q] = variance + mean^2
            end
        end
    end
    p = exp.(logw .- maximum(logw))
    p ./= sum(p)
    return (trees = trees, states = states, probabilities = p,
        probe_mean = vec(p' * mean_f), probe_second = vec(p' * second_f))
end

simpson_weights(count) = [i == 1 || i == count ? 1.0 : (iseven(i) ? 4.0 : 2.0) for i in 1:count]

function poisson_one_tree(s::TreeReference.Support, y::Vector{Int}, tau2::Float64,
    probes::Matrix{Float64}; intervals::Int = 4000, lower::Float64 = -12.0,
    upper::Float64 = 12.0)
    enumerated = TreeReference.enumerate_trees(s)
    trees = first.(enumerated)
    tree_prior = last.(enumerated)
    n = length(y)
    grid = collect(range(lower, upper; length = intervals + 1))
    weights = simpson_weights(intervals + 1) .* (step(range(lower, upper;
        length = intervals + 1)) / 3)
    logprior_v = -grid .^ 2 ./ (2tau2) .- log(2pi * tau2) / 2
    # log of the integral over the leaf value and the posterior moments of
    # the value, for the rows `rows` of one leaf.
    function leaf(rows)
        S = sum(y[rows]; init = 0)
        c = length(rows)
        logf = logprior_v .+ S .* grid .- c .* exp.(grid) .-
               sum(loggamma(y[i] + 1) for i in rows; init = 0.0)
        top = maximum(logf)
        h = exp.(logf .- top) .* weights
        Z = sum(h)
        return (logZ = top + log(Z), m1 = sum(h .* grid) / Z, m2 = sum(h .* grid .^ 2) / Z)
    end
    nprobes = size(probes, 1)
    logw = zeros(length(trees))
    m1 = zeros(length(trees), nprobes)
    m2 = zeros(length(trees), nprobes)
    for (t, tree) in enumerate(trees)
        paths = [leaf_path(s, tree, s.X[i, :]) for i in 1:n]
        moments = Dict{Any,Any}()
        for path in unique(paths)
            moments[path] = leaf([i for i in 1:n if paths[i] == path])
        end
        logw[t] = log(tree_prior[t]) + sum(r.logZ for r in values(moments))
        for q in 1:nprobes
            path = leaf_path(s, tree, probes[q, :])
            # A probe's leaf always holds training rows here (no empty leaves).
            m1[t, q] = moments[path].m1
            m2[t, q] = moments[path].m2
        end
    end
    p = exp.(logw .- maximum(logw))
    p ./= sum(p)
    return (trees = trees, probabilities = p, probe_mean = vec(p' * m1),
        probe_second = vec(p' * m2))
end

end # module
