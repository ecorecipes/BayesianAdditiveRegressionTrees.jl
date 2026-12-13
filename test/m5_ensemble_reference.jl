# Independent exact reference for the M5 weights and embedding tests: the
# posterior of an ensemble of trees as in ensemble_reference.jl, generalized
# to known precision weights and to an extra Gaussian component of the mean.
#
# Nothing here uses the package. On the transformed scale,
#
#     y = f + g + e,  e ~ N(0, v D^-1),  D = diag(w),
#     f = sum_j Z_j mu_j, mu ~ N(0, tau2),  g ~ N(0, C) independent,
#
# so y | T, v ~ N(0, v D^-1 + tau2 K + C). With y~ = D^(1/2) y and
# M = D^(1/2) (tau2 K + C) D^(1/2) = U diag(d) U', y~ | T, v ~ N(0, v I + M),
# and log p(y | T, v) = 1/2 sum log w - 1/2 sum_i [log(2 pi (v + d_i)) +
# (U'y~)_i^2 / (v + d_i)]. A linear functional `h` jointly normal with y, with
# Var h = s and Cov(h, y) = c, has E[h | y, T, v] = sum_i a_i b_i / (v + d_i)
# and Var[h | ...] = s - sum_i a_i^2 / (v + d_i) with a = U' D^(1/2) c and
# b = U' y~. The noise variance is integrated by Simpson's rule in log v as in
# ensemble_reference.jl.

module M5EnsembleReference

using LinearAlgebra: Symmetric, eigen
using SpecialFunctions: loggamma
using ..TreeReference
using ..EnsembleReference: leaf_path, simpson_weights

"""
`functionals(trees_state)` returns, for a joint state (a tuple of indices
into the enumerated trees), a vector of `(variance, covariance_with_y)`
pairs. Returns the state probabilities and the posterior mean and second
moment of every functional, and the posterior means of `v` and `1 / v`.
"""
function posterior(
        s::TreeReference.Support, y::Vector{Float64}, m::Int, tau2::Float64,
        nu::Float64, lambda::Float64; weights = ones(length(y)), extra_cov = nothing,
        functionals = state -> Tuple{Float64, Vector{Float64}}[], intervals::Int = 1000,
        lower::Float64 = -30.0, upper::Float64 = 20.0,
        enumerated = TreeReference.enumerate_trees(s)
    )
    n = length(y)
    trees = first.(enumerated)
    tree_prior = last.(enumerated)
    train_leaf = [[leaf_path(s, tree, s.X[i, :]) for i in 1:n] for tree in trees]
    u = range(lower, upper; length = intervals + 1)
    quadrature = simpson_weights(intervals + 1) .* (step(u) / 3)
    v = exp.(u)
    shape = nu / 2
    scale = nu * lambda / 2
    log_prior_v = shape * log(scale) - loggamma(shape) .- shape .* u .- scale ./ v
    root = sqrt.(weights)
    ytilde = root .* y
    states = vec(collect(Iterators.product(ntuple(_ -> 1:length(trees), m)...)))
    nf = length(functionals(first(states)))
    log_weight = zeros(length(states), length(u))
    first_moment = zeros(length(states), nf, length(u))
    second_moment = zeros(length(states), nf, length(u))
    for (index, state) in enumerate(states)
        K = zeros(n, n)
        for j in state, a in 1:n, b in 1:n
            K[a, b] += train_leaf[j][a] == train_leaf[j][b]
        end
        covariance = tau2 .* K
        extra_cov === nothing || (covariance .+= extra_cov)
        M = root .* covariance .* root'
        decomposition = eigen(Symmetric(M))
        d = decomposition.values
        U = decomposition.vectors
        b = U' * ytilde
        prior = prod(tree_prior[j] for j in state)
        fs = functionals(state)
        projections = [U' * (root .* c) for (_, c) in fs]
        for (g, vg) in enumerate(v)
            total = vg .+ d
            loglik = -sum(log.(2 * pi .* total)) / 2 - sum(b .^ 2 ./ total) / 2
            log_weight[index, g] = log(prior) + log_prior_v[g] + loglik
            for k in 1:nf
                a = projections[k]
                mean = sum(a .* b ./ total)
                variance = fs[k][1] - sum(a .^ 2 ./ total)
                first_moment[index, k, g] = mean
                second_moment[index, k, g] = variance + mean^2
            end
        end
    end
    top = maximum(log_weight)
    density = exp.(log_weight .- top) .* quadrature'
    evidence = sum(density)
    return (
        trees = trees, states = states,
        probabilities = vec(sum(density; dims = 2)) ./ evidence,
        mean_v = sum(density .* v') / evidence,
        mean_precision = sum(density ./ v') / evidence,
        functional_mean = [sum(density .* first_moment[:, k, :]) / evidence for k in 1:nf],
        functional_second = [sum(density .* second_moment[:, k, :]) / evidence for k in 1:nf],
    )
end

# The functional f(x) for a probe `x`: variance m tau2 and covariance
# tau2 times the number of trees in which `x` shares a leaf with each row.
function probe_functional(s::TreeReference.Support, trees, state, x, tau2, m)
    n = size(s.X, 1)
    c = zeros(n)
    for j in state
        leaf = leaf_path(s, trees[j], x)
        for i in 1:n
            c[i] += tau2 * (leaf_path(s, trees[j], s.X[i, :]) == leaf)
        end
    end
    return (m * tau2, c)
end

end # module
