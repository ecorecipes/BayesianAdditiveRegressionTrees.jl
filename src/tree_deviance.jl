# The posterior tree deviance of a Gaussian fit, a convergence diagnostic.
#
# Ported from BART.jl (Brandon Butcher, https://github.com/brandondbutcher/BART.jl,
# commit 6aaaf428e0d3c7fc45ec206c6df2f5a387c8b14c, Project.toml version 0.1.0),
# Copyright (c) 2019 Brandon Butcher, University of Iowa, MIT License (notice in
# THIRD_PARTY_NOTICES.md). Ported: `ptd(c::Array)` and `ptd(bc::RegBartChain)`
# of src/proposals.jl, the continuous-response deviance
#
#     -2 [log N(y; 0, σ² I + τ S Sᵀ) + Σ_t log p(T_t) + log p(λ_t) + log p(σ²)]
#
# with `S` the matrix of leaf memberships of the training rows (one column
# per leaf of every tree) and the leaf values integrated out. Adapted to this
# package's model: the trees are hard, so `S` is the 0/1 leaf indicator and
# BART.jl's bandwidth prior `log p(λ_t)` of its soft trees has no counterpart
# and is omitted; the tree prior is the package's (`logprior`); observation
# weights enter as `σ² D` with `D = diag(1 / precision)`; everything is on
# the transformed scale of the model. Not ported: BART.jl's probit variant
# (`_ptd`), whose likelihood term does not depend on the response. The
# determinant and solve use the matrix determinant lemma and Woodbury's
# identity when there are fewer leaves than rows, which is this package's
# own. Provenance: design note provenance/tree-deviance.

# Tree `index` (counted over draws and trees) of a compact forest as a `Tree`.
function _compact_tree(forest::_ForestDraws{T}, index::Int) where {T}
    tree = Tree{T}()
    base = forest.offset[index]
    nodes = forest.offset[index + 1] - base
    id = zeros(Int32, nodes)
    id[1] = ROOT_NODE
    for k in 1:nodes
        variable = forest.variable[base + k]
        if variable == 0
            tree.value[id[k]] = forest.value[base + k]
        else
            left, right = grow!(tree, id[k], variable, forest.cutpoint[base + k])
            child = Int(forest.left[base + k])
            id[child] = left
            id[child + 1] = right
        end
    end
    return tree
end

# log N(y; 0, σ² D + τ S Sᵀ), with `D = diag(1 ./ precision)` and `S` given
# by `columns[i]`, the leaf columns of row `i` (one per tree).
function _tree_marginal_loglik(
        y::Vector{Float64}, precision::Vector{Float64},
        columns::Matrix{Int}, ncolumns::Int, sigma2::Float64, tau::Float64
    )
    n = length(y)
    ntrees = size(columns, 2)
    if n <= ncolumns
        Sigma = zeros(n, n)
        for i in 1:n
            Sigma[i, i] = sigma2 / precision[i]
            for j in 1:n, t in 1:ntrees
                columns[i, t] == columns[j, t] && (Sigma[i, j] += tau)
            end
        end
        F = cholesky!(Symmetric(Sigma))
        quadratic = sum(abs2, F.L \ y)
        return -0.5 * (n * log(2pi) + logdet(F) + quadratic)
    end
    # Woodbury: with V = σ² D, A = I / τ + Sᵀ V⁻¹ S and b = Sᵀ V⁻¹ y,
    # log det Σ = log det V + L log τ + log det A, yᵀ Σ⁻¹ y = yᵀ V⁻¹ y - bᵀ A⁻¹ b.
    A = zeros(ncolumns, ncolumns)
    b = zeros(ncolumns)
    logdet_V = 0.0
    quadratic = 0.0
    for i in 1:n
        v = precision[i] / sigma2
        logdet_V -= log(v)
        quadratic += v * y[i]^2
        for t in 1:ntrees
            a = columns[i, t]
            b[a] += v * y[i]
            for s in 1:ntrees
                A[a, columns[i, s]] += v
            end
        end
    end
    for a in 1:ncolumns
        A[a, a] += 1 / tau
    end
    F = cholesky!(Symmetric(A))
    quadratic -= sum(abs2, F.L \ b)
    return -0.5 * (n * log(2pi) + logdet_V + ncolumns * log(tau) + logdet(F) + quadratic)
end

"""
    tree_deviance(fit::BARTFit) -> Matrix{Float64}

The posterior tree deviance of each retained draw of a Gaussian fit, an
`nsave × nchains` matrix: the convergence diagnostic `ptd` of BART.jl
(Butcher), ported. For draw `(T_1, …, T_m, σ)` it is

```math
-2 \\Bigl[\\log N\\bigl(y^*;\\, 0,\\, \\sigma_*^2 D + \\tau S S^\\top\\bigr)
  + \\sum_{t=1}^m \\log p(T_t) + \\log p(\\sigma_*^2)\\Bigr],
```

on the transformed scale of the model: `y*` the transformed response,
`σ*²` the draw's noise variance, `τ` the leaf variance, `S` the `n × L`
indicator of the leaves (of every tree) that the training rows fall in,
`D = diag(1 / w_i)` for precision weights `w` (the identity without
weights), `p(T)` the tree prior ([`logprior`](@ref)) and `p(σ*²)` the
inverse-gamma noise prior. The leaf values are integrated out, so the
diagnostic is a function of the tree structures and `σ` alone and, unlike
`sigma`, sees the trees move. Trace it across draws and chains like any
other scalar (an R-hat near one, no trend).

BART.jl's bandwidth prior of its soft trees has no counterpart here and is
omitted. Under `constraint_policy = :globally_conditioned_prior` the tree
prior is unnormalized, so the deviance is shifted by a constant. Binary
fits, fits with a [`DirichletSplitPrior`](@ref) and fits with a sampled
leaf scale (`sample_leaf_scale`, whose prior the deviance has no term for)
are not supported (a `NotImplementedError`); the fit must have retained trees. The cost per draw
is that of a Cholesky factor of order `min(n, L)`.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.0:0.05:1.95), 40, 1);

julia> fit = bart(X, sin.(3 .* vec(X)); ntrees = 5, nburn = 20, nsave = 10, seed = 3);

julia> d = tree_deviance(fit); size(d), all(isfinite, d)
((10, 1), true)
```
"""
function tree_deviance(fit::BARTFit{T}) where {T}
    model = fit.model
    model isa GaussianModelConfig || throw(
        NotImplementedError(
            "tree_deviance",
            "the tree deviance of a $(nameof(typeof(model))) fit", "a Gaussian BARTFit"
        )
    )
    model.split_prior isa DirichletSplitPrior && throw(
        NotImplementedError(
            "tree_deviance",
            "the tree deviance under a DirichletSplitPrior", "UniformSplitPrior() or " *
                "FixedSplitPrior"
        )
    )
    # BART.jl's deviance has a fixed leaf variance and no term for its prior;
    # with a sampled one (backlog gap 1) it is not defined.
    _samples_leaf_variance(model) && throw(
        NotImplementedError(
            "tree_deviance",
            "the tree deviance with a sampled leaf variance (sample_leaf_scale)",
            "a fit with a fixed leaf scale"
        )
    )
    forests = _forests(fit)
    data = fit.data
    n, p = size(data.bins)
    prior = _tree_prior_with(TreePrior(model), model.split_prior, _SplitState(p))
    tau = _leaf_variance(model)
    nu, lambda = model.nu, model.lambda
    shape, rate = nu / 2, nu * lambda / 2
    y = Float64[data.y[i] for i in 1:n]
    precision = fit.weights === nothing ? ones(n) :
        Float64[
            fit.weight_convention === :precision ? w : inv(w * w)
            for w in fit.weights
        ]
    ntrees = forests[1].ntrees
    nsave, nchains = size(fit.sigma)
    columns = Matrix{Int}(undef, n, ntrees)
    out = Matrix{Float64}(undef, nsave, nchains)
    for chain in 1:nchains, draw in 1:nsave
        forest = forests[chain]
        log_tree_prior = 0.0
        ncolumns = 0
        for t in 1:ntrees
            index = (draw - 1) * ntrees + t
            tree = _compact_tree(forest, index)
            log_tree_prior += logprior(tree, data, prior)
            # Leaf columns: the compact position of the leaf within the tree,
            # numbered after the leaves of the trees before it.
            base = forest.offset[index]
            position = zeros(Int, forest.offset[index + 1] - base)
            for k in eachindex(position)
                forest.variable[base + k] == 0 && (position[k] = (ncolumns += 1))
            end
            for i in 1:n
                k = 1
                while forest.variable[base + k] != 0
                    left = Int(forest.left[base + k])
                    k = _routes_left(
                            data.bins[i, forest.variable[base + k]],
                            forest.cutpoint[base + k]
                        ) ? left : left + 1
                end
                columns[i, t] = position[k]
            end
        end
        sigma2 = Float64(sigma_to_transformed(data.transform, fit.sigma[draw, chain]))^2
        loglik = _tree_marginal_loglik(y, precision, columns, ncolumns, sigma2, tau)
        log_sigma_prior = shape * log(rate) - loggamma(shape) - (shape + 1) * log(sigma2) -
            rate / sigma2
        out[draw, chain] = -2 * (loglik + log_tree_prior + log_sigma_prior)
    end
    return out
end
