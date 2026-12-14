# M9 test support (soft trees): an independent statement of the soft-tree
# model and of the exact posterior of a one-tree problem. It does not use the
# package. Written from Linero and Yang (2018) and the approved specification
# design note specs/softbart (gate, leaf weights, integrated likelihood).

module M9SoftReference

using LinearAlgebra: Symmetric, cholesky, logdet, dot

# A soft tree as a nested NamedTuple: `(leaf = true,)` or
# `(leaf = false, j, c, left, right)`. Leaves are numbered left to right.
leaf() = (leaf = true,)
branch(j, c, left, right) = (leaf = false, j = j, c = c, left = left, right = right)

# Probability of going left at a branch: 1 / (1 + exp((x_j - c) / tau)).
left_probability(x, c, tau) = 1 / (1 + exp((x - c) / tau))

# The leaf weights of `tree` at `x`, left to right.
function weights(tree, x::AbstractVector, tau)
    tree.leaf && return [1.0]
    p = left_probability(x[tree.j], tree.c, tau)
    return vcat(p .* weights(tree.left, x, tau), (1 - p) .* weights(tree.right, x, tau))
end

weight_matrix(tree, X::AbstractMatrix, tau) =
    permutedims(reduce(hcat, [weights(tree, X[i, :], tau) for i in axes(X, 1)]))

# log N(r; 0, sigma^2 I + sigma_mu^2 Phi Phi'): the leaf values integrated out
# directly in the observation space, sharing nothing with the leaf-space form.
# With `precision = p` (backlog gap 8), observation i has variance sigma^2 / p_i.
noise(n, sigma, precision) = precision === nothing ? sigma^2 * one(zeros(n, n)) :
    sigma^2 * [i == j ? 1 / precision[i] : 0.0 for i in 1:n, j in 1:n]

function log_marginal(
        Phi::AbstractMatrix, r::AbstractVector, sigma, sigma_mu;
        precision = nothing
    )
    n = length(r)
    S = Symmetric(noise(n, sigma, precision) + sigma_mu^2 * (Phi * Phi'))
    F = cholesky(S)
    return -n / 2 * log(2pi) - logdet(F) / 2 - dot(r, F \ r) / 2
end

# The conditional mean of the leaf values: sigma_mu^2 Phi' S^-1 r.
function leaf_mean(
        Phi::AbstractMatrix, r::AbstractVector, sigma, sigma_mu;
        precision = nothing
    )
    n = length(r)
    S = Symmetric(noise(n, sigma, precision) + sigma_mu^2 * (Phi * Phi'))
    return sigma_mu^2 * (Phi' * (cholesky(S) \ r))
end

# Conditional covariance: sigma_mu^2 I - sigma_mu^4 Phi' S^-1 Phi.
function leaf_covariance(Phi::AbstractMatrix, sigma, sigma_mu; precision = nothing)
    n, L = size(Phi)
    S = Symmetric(noise(n, sigma, precision) + sigma_mu^2 * (Phi * Phi'))
    return sigma_mu^2 * one(zeros(L, L)) - sigma_mu^4 * (Phi' * (cholesky(S) \ Phi))
end

"""
    one_tree_posterior(X, y, probes; sigma, sigma_mu, alpha, beta, tau = nothing,
                       rate = 10.0, nc = 2000, nu = 200)

The exact posterior of a model of one soft tree that is a single leaf or a
stump (the prior mass of deeper trees, `alpha 2^-beta` per leaf of a stump,
is taken as zero), with `sigma`, `sigma_mu` fixed and uniform split
proportions over the columns of `X`: the probability of a stump and the
posterior means of the function at the probe rows. The stump's cutpoint is
integrated by the midpoint rule on `nc` points of [0, 1]; with `tau =
nothing` the bandwidth has the Exponential(`rate`) prior and is integrated on
`nu` midpoints of its quantile scale, otherwise it is fixed at `tau`. With
`precision = p`, observation i has noise variance `sigma^2 / p_i` (a tempered
likelihood with weights is `p = temperature .* weights`).
"""
function one_tree_posterior(
        X, y, probes; sigma, sigma_mu, alpha, beta, tau = nothing,
        rate = 10.0, nc = 2000, nu = 200, precision = nothing
    )
    n, P = size(X)
    q0 = alpha
    q1 = alpha * 2.0^(-beta)
    # The single leaf.
    Phi0 = ones(n, 1)
    lw_leaf = log1p(-q0) + log_marginal(Phi0, y, sigma, sigma_mu; precision)
    f_leaf = fill(leaf_mean(Phi0, y, sigma, sigma_mu; precision)[1], size(probes, 1))
    taus = tau === nothing ? [-log1p(-(k - 0.5) / nu) / rate for k in 1:nu] : [Float64(tau)]
    logs = Float64[]
    fs = Vector{Vector{Float64}}()
    for j in 1:P, k in 1:nc, t in taus
        c = (k - 0.5) / nc
        tree = branch(j, c, leaf(), leaf())
        Phi = weight_matrix(tree, X, t)
        # Cutpoint density 1, column probability 1/P, bandwidth by its quantile
        # midpoints (equal prior mass 1/nu each), cutpoint step 1/nc.
        lw = log(q0) + 2 * log1p(-q1) - log(P) - log(nc) - log(length(taus)) +
            log_marginal(Phi, y, sigma, sigma_mu; precision)
        m = leaf_mean(Phi, y, sigma, sigma_mu; precision)
        push!(logs, lw)
        push!(fs, weight_matrix(tree, probes, t) * m)
    end
    top = max(lw_leaf, maximum(logs))
    w_leaf = exp(lw_leaf - top)
    w = exp.(logs .- top)
    Z = w_leaf + sum(w)
    f = (w_leaf .* f_leaf .+ sum(w .* fs)) ./ Z
    return (p_stump = sum(w) / Z, f = f)
end

end # module
