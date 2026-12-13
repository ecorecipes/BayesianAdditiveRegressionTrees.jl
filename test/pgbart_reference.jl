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

using LinearAlgebra: Symmetric, eigen, cholesky, logdet
using SpecialFunctions: loggamma
using ..TreeReference
using ..EnsembleReference: leaf_path

function gaussian_fixed_v(
        s::TreeReference.Support, y::Vector{Float64}, m::Int,
        tau2::Float64, v::Float64, probes::Matrix{Float64}
    )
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
    return (
        trees = trees, states = states, probabilities = p,
        probe_mean = vec(p' * mean_f), probe_second = vec(p' * second_f),
    )
end

# 3. `gaussian_fixed_v_outputs`: several outputs whose trees share their
#    structures (backlog gap 10). Given the m structures, the outputs are
#    independent, each the model of 1 with its own column of `Y` and its own
#    leaf values; the structure weight is the prior times the product of the
#    outputs' marginal likelihoods. Probe moments output after output.
function gaussian_fixed_v_outputs(
        s::TreeReference.Support, Y::Matrix{Float64}, m::Int,
        tau2::Float64, v::Float64, probes::Matrix{Float64}
    )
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
                kq = [
                    sum(Float64(train_leaf[j][a] == probe_leaf[j][q]) for j in state)
                        for a in 1:n
                ]
                a = U' * kq
                mean = tau2 * sum(a .* w ./ total)
                variance = m * tau2 - tau2^2 * sum(a .^ 2 ./ total)
                mean_f[index, (o - 1) * nprobes + q] = mean
                second_f[index, (o - 1) * nprobes + q] = variance + mean^2
            end
        end
    end
    p = exp.(logw .- maximum(logw))
    p ./= sum(p)
    return (
        trees = trees, states = states, probabilities = p,
        probe_mean = vec(p' * mean_f), probe_second = vec(p' * second_f),
    )
end

simpson_weights(count) = [i == 1 || i == count ? 1.0 : (iseven(i) ? 4.0 : 2.0) for i in 1:count]

function poisson_one_tree(
        s::TreeReference.Support, y::Vector{Int}, tau2::Float64,
        probes::Matrix{Float64}; intervals::Int = 4000, lower::Float64 = -12.0,
        upper::Float64 = 12.0
    )
    enumerated = TreeReference.enumerate_trees(s)
    trees = first.(enumerated)
    tree_prior = last.(enumerated)
    n = length(y)
    grid = collect(range(lower, upper; length = intervals + 1))
    weights = simpson_weights(intervals + 1) .* (
        step(
            range(
                lower, upper;
                length = intervals + 1
            )
        ) / 3
    )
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
        moments = Dict{Any, Any}()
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
    return (
        trees = trees, probabilities = p, probe_mean = vec(p' * m1),
        probe_second = vec(p' * m2),
    )
end

# 4. `gaussian_fixed_v_basis`: linear leaves on a basis (backlog gap 10,
#    item 4). Every leaf of every tree has coefficients beta ~ N(0, Sigma0)
#    and row a gets w_a' beta from the leaf it reaches. Given the m
#    structures, y ~ N(0, C), C = v I + sum_j K_j with
#    K_j[a, b] = [a, b share a leaf of tree j] w_a' Sigma0 w_b; f at a probe
#    with basis row u is jointly normal with y, with
#    cov(f, y_a) = sum_j [probe and a share a leaf of tree j] u' Sigma0 w_a
#    and var f = m u' Sigma0 u. `Wp` holds the basis rows of the probes.
#    With `v = Inf` the likelihood is flat and the result is the prior.
function gaussian_fixed_v_basis(
        s::TreeReference.Support, y::Vector{Float64},
        W::Matrix{Float64}, m::Int, Sigma0::Matrix{Float64}, v::Float64,
        probes::Matrix{Float64}, Wp::Matrix{Float64}
    )
    enumerated = TreeReference.enumerate_trees(s)
    trees = first.(enumerated)
    tree_prior = last.(enumerated)
    n = length(y)
    nprobes = size(probes, 1)
    train_leaf = [[leaf_path(s, tree, s.X[i, :]) for i in 1:n] for tree in trees]
    probe_leaf = [[leaf_path(s, tree, probes[q, :]) for q in 1:nprobes] for tree in trees]
    states = vec(collect(Iterators.product(ntuple(_ -> 1:length(trees), m)...)))
    G = W * Sigma0 * W'                  # w_a' Sigma0 w_b
    Gp = Wp * Sigma0 * W'                # u_q' Sigma0 w_a
    prior_var = [m * (Wp[q, :]' * Sigma0 * Wp[q, :]) for q in 1:nprobes]
    logw = zeros(length(states))
    mean_f = zeros(length(states), nprobes)
    second_f = zeros(length(states), nprobes)
    for (index, state) in enumerate(states)
        logw[index] = sum(log(tree_prior[j]) for j in state)
        if v == Inf
            second_f[index, :] = prior_var
            continue
        end
        C = zeros(n, n)
        for j in state, a in 1:n, b in 1:n
            train_leaf[j][a] == train_leaf[j][b] && (C[a, b] += G[a, b])
        end
        for a in 1:n
            C[a, a] += v
        end
        F = cholesky(Symmetric(C))
        z = F.L \ y
        logw[index] += -logdet(F) / 2 - n * log(2pi) / 2 - sum(abs2, z) / 2
        for q in 1:nprobes
            k = [
                sum(train_leaf[j][a] == probe_leaf[j][q] ? Gp[q, a] : 0.0 for j in state)
                    for a in 1:n
            ]
            r = F.L \ k
            mean = sum(r .* z)
            mean_f[index, q] = mean
            second_f[index, q] = prior_var[q] - sum(abs2, r) + mean^2
        end
    end
    p = exp.(logw .- maximum(logw))
    p ./= sum(p)
    return (
        trees = trees, states = states, probabilities = p,
        probe_mean = vec(p' * mean_f), probe_second = vec(p' * second_f),
    )
end

# 5. `poisson_one_tree_basis`: one tree with linear leaves of one or two
#    coefficients, beta ~ N(0, Sigma0), y_i ~ Poisson(exp(w_i' beta)) in the
#    leaf of row i. The leaves are conditionally independent, so the
#    marginal likelihood of a tree is a product of integrals over one or two
#    dimensions, done by (product) Simpson's rule on [lower, upper]^d; the
#    probe moments are those of u' beta in the probe's leaf.
function poisson_one_tree_basis(
        s::TreeReference.Support, y::Vector{Int},
        W::Matrix{Float64}, Sigma0::Matrix{Float64}, probes::Matrix{Float64},
        Wp::Matrix{Float64}; intervals::Int = 300, lower::Float64 = -8.0, upper::Float64 = 8.0
    )
    d = size(W, 2)
    d in (1, 2) || throw(ArgumentError("one or two basis columns"))
    enumerated = TreeReference.enumerate_trees(s)
    trees = first.(enumerated)
    tree_prior = last.(enumerated)
    n = length(y)
    axis = collect(range(lower, upper; length = intervals + 1))
    h = (upper - lower) / intervals
    w1 = simpson_weights(intervals + 1) .* (h / 3)
    points = d == 1 ? [[b] for b in axis] : [[b1, b2] for b1 in axis for b2 in axis]
    weights = d == 1 ? w1 : [a * b for a in w1 for b in w1]
    Pinv = inv(Sigma0)
    logprior = [-(x' * Pinv * x) / 2 - d * log(2pi) / 2 - logdet(Sigma0) / 2 for x in points]
    function leaf(rows)
        logf = copy(logprior)
        for (k, x) in enumerate(points), i in rows
            eta = W[i, :]' * x
            logf[k] += y[i] * eta - exp(eta)
        end
        logf .-= sum(loggamma(y[i] + 1) for i in rows; init = 0.0)
        top = maximum(logf)
        hw = exp.(logf .- top) .* weights
        Z = sum(hw)
        return (logZ = top + log(Z), h = hw ./ Z)
    end
    nprobes = size(probes, 1)
    logw = zeros(length(trees))
    m1 = zeros(length(trees), nprobes)
    m2 = zeros(length(trees), nprobes)
    for (t, tree) in enumerate(trees)
        paths = [leaf_path(s, tree, s.X[i, :]) for i in 1:n]
        moments = Dict{Any, Any}()
        for path in unique(paths)
            moments[path] = leaf([i for i in 1:n if paths[i] == path])
        end
        logw[t] = log(tree_prior[t]) + sum(r.logZ for r in values(moments))
        for q in 1:nprobes
            r = moments[leaf_path(s, tree, probes[q, :])]
            f = [Wp[q, :]' * x for x in points]
            m1[t, q] = sum(r.h .* f)
            m2[t, q] = sum(r.h .* f .^ 2)
        end
    end
    p = exp.(logw .- maximum(logw))
    p ./= sum(p)
    return (
        trees = trees, probabilities = p, probe_mean = vec(p' * m1),
        probe_second = vec(p' * m2),
    )
end

end # module
