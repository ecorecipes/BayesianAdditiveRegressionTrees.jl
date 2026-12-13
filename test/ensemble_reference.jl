# Independent exact reference for the M3 sampler tests: the joint posterior
# of an ensemble of `m` trees with the leaf values integrated out and the
# noise variance integrated numerically.
#
# Nothing here uses the package. Trees come from `TreeReference` (complete
# enumeration of a bounded one-tree support with the literal rule `x <= c`).
# The mathematics is the Gaussian model of
# the review's AGENTS.md written as one multivariate normal, which
# is a different route from the sampler's per-tree residual updates.
#
# Model on the transformed scale: `y = f + e`, `e ~ N(0, v I)`,
# `f = sum_j Z_j mu_j` with `Z_j` the n-by-leaves indicator matrix of tree
# `j` and every `mu ~ N(0, tau2)` independently. Given the structures
# `T = (T_1, ..., T_m)` and `v`,
#
#     y | T, v  ~  N(0, v I + tau2 K),      K = sum_j Z_j Z_j',
#
# where `K[i, i']` counts the trees in which rows `i` and `i'` share a leaf.
# With the eigendecomposition `K = U diag(d) U'` and `w = U' y`,
#
#     log p(y | T, v) = -1/2 sum_i [ log(2 pi (v + tau2 d_i)) + w_i^2 / (v + tau2 d_i) ].
#
# For a probe `x`, `f(x)` and `y` are jointly normal with
# `Var f(x) = m tau2` and `Cov(f(x), y) = tau2 k`, `k[i]` counting the trees
# in which `x` shares a leaf with row `i`. With `a = U' k`,
#
#     E[f(x) | T, v, y]   = tau2 sum_i a_i w_i / (v + tau2 d_i),
#     Var[f(x) | T, v, y] = m tau2 - tau2^2 sum_i a_i^2 / (v + tau2 d_i).
#
# The prior of `v` is InverseGamma(nu / 2, nu lambda / 2) and the prior of
# `T` is the product of the one-tree priors. The posterior of `(T, v)` is
# proportional to `p(T) p(v) p(y | T, v)`; `v` is integrated by Simpson's
# rule in `u = log v`. The integrand is analytic in `u` and decays at both
# ends (double-exponentially for small `v`, like `exp(-(nu + n) u / 2)` for
# large `v`), so the rule converges fast: on the test problems 500, 1000 and
# 8000 intervals over [-30, 20] agree to about 1e-16. `posterior` is
# evaluated on two grids in the tests and the two results must agree to a
# stated tolerance.

module EnsembleReference

using LinearAlgebra: Symmetric, eigen
using SpecialFunctions: loggamma
using ..TreeReference

# The leaf of a tree that a raw predictor vector falls in, as its path.
function leaf_path(s::TreeReference.Support, @nospecialize(tree), x)
    path = ()
    while tree !== nothing
        v, k, left, right = tree
        if x[v] <= s.cuts[v][k]
            path = (path..., :l)
            tree = left
        else
            path = (path..., :r)
            tree = right
        end
    end
    return path
end

simpson_weights(count) = [i == 1 || i == count ? 1.0 : (iseven(i) ? 4.0 : 2.0) for i in 1:count]

"""
Exact posterior of an ensemble of `m` trees on the support `s`.

Returns the joint states (tuples of indices into `trees`), their posterior
probabilities, and the posterior means of `v`, of `1 / v`, and of `f(x)` and
`f(x)^2` at each row of `probes`. `intervals` is the number of Simpson
intervals over `log v` in `[lower, upper]`.

`enumerated` is the one-tree support as `(tree, mass)` pairs. The default is
the locally normalized legal-rule prior of `TreeReference`. Any other support
with positive masses may be passed, normalized or not (the masses of the
globally conditioned prior of grid_tree_reference.jl are not): only ratios of
masses enter the posterior, and `log_evidence` is then relative to that
unnormalized prior.
"""
function posterior(
        s::TreeReference.Support, y::Vector{Float64}, m::Int, tau2::Float64,
        nu::Float64, lambda::Float64, probes::Matrix{Float64};
        intervals::Int = 1000, lower::Float64 = -30.0, upper::Float64 = 20.0,
        enumerated = TreeReference.enumerate_trees(s)
    )
    iseven(intervals) || error("Simpson's rule needs an even number of intervals")
    n = length(y)
    trees = first.(enumerated)
    tree_prior = last.(enumerated)
    ntrees = length(trees)
    nprobes = size(probes, 1)
    train_leaf = [[leaf_path(s, tree, s.X[i, :]) for i in 1:n] for tree in trees]
    probe_leaf = [[leaf_path(s, tree, probes[q, :]) for q in 1:nprobes] for tree in trees]

    u = range(lower, upper; length = intervals + 1)
    h = step(u)
    weights = simpson_weights(intervals + 1) .* (h / 3)
    v = exp.(u)
    shape = nu / 2
    scale = nu * lambda / 2
    # log of p(v) dv/du.
    log_prior_v = shape * log(scale) - loggamma(shape) .- shape .* u .- scale ./ v

    states = vec(collect(Iterators.product(ntuple(_ -> 1:ntrees, m)...)))
    nstates = length(states)
    log_weight = zeros(nstates, length(u))
    mean_f = zeros(nstates, nprobes, length(u))
    var_f = zeros(nstates, nprobes, length(u))
    for (index, state) in enumerate(states)
        K = zeros(n, n)
        for j in state, a in 1:n, b in 1:n
            K[a, b] += train_leaf[j][a] == train_leaf[j][b]
        end
        decomposition = eigen(Symmetric(K))
        d = decomposition.values
        U = decomposition.vectors
        w = U' * y
        prior = prod(tree_prior[j] for j in state)
        projections = [
            U' * [
                sum(Float64(train_leaf[j][a] == probe_leaf[j][q]) for j in state)
                    for a in 1:n
            ] for q in 1:nprobes
        ]
        for (g, vg) in enumerate(v)
            total = vg .+ tau2 .* d
            loglik = -sum(log.(2 * pi .* total)) / 2 - sum(w .^ 2 ./ total) / 2
            log_weight[index, g] = log(prior) + log_prior_v[g] + loglik
            for q in 1:nprobes
                a = projections[q]
                mean_f[index, q, g] = tau2 * sum(a .* w ./ total)
                var_f[index, q, g] = m * tau2 - tau2^2 * sum(a .^ 2 ./ total)
            end
        end
    end
    top = maximum(log_weight)
    density = exp.(log_weight .- top) .* weights'
    evidence = sum(density)
    probabilities = vec(sum(density; dims = 2)) ./ evidence
    mean_v = sum(density .* v') / evidence
    mean_precision = sum(density ./ v') / evidence
    probe_mean = [sum(density .* mean_f[:, q, :]) / evidence for q in 1:nprobes]
    probe_second = [
        sum(density .* (var_f[:, q, :] .+ mean_f[:, q, :] .^ 2)) / evidence
            for q in 1:nprobes
    ]
    return (
        trees = trees, states = states, probabilities = probabilities, mean_v = mean_v,
        mean_precision = mean_precision, probe_mean = probe_mean,
        probe_second = probe_second, log_evidence = top + log(evidence),
    )
end

# log p(y | T, v) for a single tree by the multivariate-normal route, for a
# comparison with `TreeReference.loglik`, which uses the per-leaf formula.
function single_tree_loglik(s::TreeReference.Support, @nospecialize(tree), y, v, tau2)
    n = length(y)
    leaf = [leaf_path(s, tree, s.X[i, :]) for i in 1:n]
    K = [Float64(leaf[a] == leaf[b]) for a in 1:n, b in 1:n]
    decomposition = eigen(Symmetric(K))
    total = v .+ tau2 .* decomposition.values
    w = decomposition.vectors' * y
    return -sum(log.(2 * pi .* total)) / 2 - sum(w .^ 2 ./ total) / 2
end

end # module
