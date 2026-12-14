# The leaf models of StochTree 0.4.5's mean forest: constant leaves, and leaf
# regression on a basis with one or with several basis columns (milestone M7).
#
# PORTED FILE. Translated from
#
#   StochTree, https://github.com/StochasticTree/stochtree
#   tag v0.4.5, commit 1c289728d3410b6c97f2991a9c8e3a4b6ae3325b
#   files include/stochtree/leaf_model.h (`GaussianUnivariateRegressionSuffStat`,
#   `GaussianMultivariateRegressionSuffStat`), src/leaf_model.cpp
#   (`GaussianUnivariateRegressionLeafModel`,
#   `GaussianMultivariateRegressionLeafModel`), include/stochtree/normal_sampler.h
#   (`MultivariateNormalSampler::Sample`), src/tree.cpp
#   (`Tree::PredictFromNode` with a basis) and src/forest.cpp
#   (`initialize_forest_model_active_forest_cpp` for the regression models)
#   Copyright (c) 2023-2025 stochtree authors, MIT License
#
# The upstream notice is reproduced in THIRD_PARTY_NOTICES.md and the
# provenance record is design note provenance/stochtree-leaf-regression-port.
#
# The multivariate model evaluates its expressions with Eigen 3.4.1, which
# StochTree vendors. No Eigen code is translated here. What the profile
# reproduces is the order and kind of the floating-point operations Eigen
# performs for the expressions of src/leaf_model.cpp on 2 x 2 matrices with
# dynamic size, established by reading Eigen's headers for behaviour and
# confirmed bit for bit against a harness compiled with the engine's flags
# (test/reference/stochtree/m7/leaf-kernels.cpp): coefficient-based products
# of small matrices evaluated two rows at a time with a packet multiply-add,
# a partially pivoted LU for the determinant and the inverse (division to
# scale the pivot column, reciprocal and multiplication in the back
# substitution), and an unblocked Cholesky factor. Whether the packet
# multiply-add is fused depends on the platform the engine was built on:
# Eigen fuses it on 64-bit ARM (`vfmaq_f64`) and does not on x86-64 without
# FMA flags.

"""
    StochTreeLeafModel

The leaf model of the mean forest in the StochTree profile:
[`StochTreeConstantLeaf`](@ref), [`StochTreeUnivariateLeaf`](@ref) or
[`StochTreeMultivariateLeaf`](@ref).
"""
abstract type StochTreeLeafModel end

"""
    StochTreeConstantLeaf()

Constant leaves, the engine's `leaf_model_type = 0`: a leaf predicts its
value.
"""
struct StochTreeConstantLeaf <: StochTreeLeafModel end

"""
    StochTreeUnivariateLeaf(basis)

Leaf regression on one basis column, the engine's `leaf_model_type = 1`: a
leaf holds a coefficient `b` and predicts `b * basis[i]` for observation `i`.
The sufficient statistics are `sum(basis[i]^2)` and
`sum(residual[i] * basis[i])` in place of the count and the sum of the
constant model, and every formula is otherwise the same.
"""
struct StochTreeUnivariateLeaf <: StochTreeLeafModel
    basis::Vector{Float64}
end

"""
    StochTreeMultivariateLeaf(basis, sigma0; fused = Sys.ARCH === :aarch64)

Leaf regression on `k = size(basis, 2)` basis columns, the engine's
`leaf_model_type = 2`: a leaf holds a vector `b` of length `k` and predicts
`dot(b, basis[i, :])`. The coefficients have prior `N(0, sigma0)`. The
profile covers `k = 2` only, the dimension whose Eigen arithmetic it
reproduces. `fused` says whether Eigen's packet multiply-add was fused on the
platform the engine was built on (see the file header).
"""
struct StochTreeMultivariateLeaf <: StochTreeLeafModel
    basis::Matrix{Float64}
    sigma0::Matrix{Float64}
    fused::Bool
    function StochTreeMultivariateLeaf(
            basis::AbstractMatrix{<:Real},
            sigma0::AbstractMatrix{<:Real}; fused::Bool = Sys.ARCH === :aarch64
        )
        k = size(basis, 2)
        k == 2 || throw(
            ArgumentError(
                "the StochTree profile reproduces multivariate leaf regression with 2 basis " *
                    "columns only, got $k"
            )
        )
        size(sigma0) == (k, k) ||
            throw(ArgumentError("sigma0 must be $k x $k, got $(size(sigma0))"))
        return new(collect(Float64, basis), collect(Float64, sigma0), fused)
    end
end

leaf_dimension(::StochTreeConstantLeaf) = 1
leaf_dimension(::StochTreeUnivariateLeaf) = 1
leaf_dimension(model::StochTreeMultivariateLeaf) = size(model.basis, 2)

# ─── Sufficient statistics ───────────────────────────────────────────────

# The constant and the univariate model share `StochTreeSuffStat`: for the
# univariate model `sum_w` holds sum(b^2) and `sum_yw` sum(y * b).
@inline _stochtree_add(::StochTreeConstantLeaf, n, w, s, y, i) = (n + 1, w + 1.0, s + y)
@inline function _stochtree_add(model::StochTreeUnivariateLeaf, n, w, s, y, i)
    b = model.basis[i]
    return (n + 1, w + b * b, s + y * b)
end

stochtree_node_stats(::StochTreeConstantLeaf, residual, indices, range) =
    stochtree_node_stats(residual, indices, range)

function stochtree_node_stats(
        model::StochTreeUnivariateLeaf,
        residual::AbstractVector{Float64}, indices::AbstractVector{<:Integer},
        range::AbstractUnitRange{<:Integer}
    )
    n = 0
    w = 0.0
    s = 0.0
    for position in range
        i = indices[position]
        n, w, s = _stochtree_add(model, n, w, s, residual[i], i)
    end
    return StochTreeSuffStat(n, w, s)
end

stochtree_split_stats(
    ::StochTreeConstantLeaf, residual, X, indices, range, variable,
    threshold
) = stochtree_split_stats(residual, X, indices, range, variable, threshold)

function stochtree_split_stats(
        model::StochTreeUnivariateLeaf,
        residual::AbstractVector{Float64}, X::AbstractMatrix{Float64},
        indices::AbstractVector{<:Integer}, range::AbstractUnitRange{<:Integer},
        variable::Integer, threshold::Float64
    )
    n = nl = nr = 0
    w = wl = wr = 0.0
    s = sl = sr = 0.0
    for position in range
        i = indices[position]
        y = residual[i]
        n, w, s = _stochtree_add(model, n, w, s, y, i)
        if X[i, variable] <= threshold
            nl, wl, sl = _stochtree_add(model, nl, wl, sl, y, i)
        else
            nr, wr, sr = _stochtree_add(model, nr, wr, sr, y, i)
        end
    end
    return (
        StochTreeSuffStat(n, w, s), StochTreeSuffStat(nl, wl, sl),
        StochTreeSuffStat(nr, wr, sr),
    )
end

"""
    StochTreeMultivariateStat

The engine's sufficient statistics of a node for multivariate leaf
regression: the count `n`, `XtWX` (the sum of `b * b'` over the node's
observations, `b` the basis row) and `ytWX` (the sum of `residual * b`), each
entry accumulated in the order of the observations.
"""
struct StochTreeMultivariateStat
    n::Int
    XtWX::Matrix{Float64}
    ytWX::Vector{Float64}
end

StochTreeMultivariateStat(k::Integer) = StochTreeMultivariateStat(0, zeros(k, k), zeros(k))

# The engine's IncrementSuffStat: ytWX(i) += y * b_i, then XtWX(i, j) += b_i * b_j
# for j, row by row.
@inline function _stochtree_add!(
        XtWX::Matrix{Float64}, ytWX::Vector{Float64},
        basis::Matrix{Float64}, y::Float64, row::Integer
    )
    k = length(ytWX)
    for a in 1:k
        ytWX[a] = ytWX[a] + y * basis[row, a]
        for c in 1:k
            XtWX[a, c] = XtWX[a, c] + basis[row, a] * basis[row, c]
        end
    end
    return nothing
end

function stochtree_node_stats(
        model::StochTreeMultivariateLeaf,
        residual::AbstractVector{Float64}, indices::AbstractVector{<:Integer},
        range::AbstractUnitRange{<:Integer}
    )
    stat = StochTreeMultivariateStat(leaf_dimension(model))
    for position in range
        i = indices[position]
        _stochtree_add!(stat.XtWX, stat.ytWX, model.basis, residual[i], i)
    end
    return StochTreeMultivariateStat(length(range), stat.XtWX, stat.ytWX)
end

function stochtree_split_stats(
        model::StochTreeMultivariateLeaf,
        residual::AbstractVector{Float64}, X::AbstractMatrix{Float64},
        indices::AbstractVector{<:Integer}, range::AbstractUnitRange{<:Integer},
        variable::Integer, threshold::Float64
    )
    k = leaf_dimension(model)
    node, left, right = (StochTreeMultivariateStat(k) for _ in 1:3)
    nl = 0
    for position in range
        i = indices[position]
        y = residual[i]
        _stochtree_add!(node.XtWX, node.ytWX, model.basis, y, i)
        if X[i, variable] <= threshold
            nl += 1
            _stochtree_add!(left.XtWX, left.ytWX, model.basis, y, i)
        else
            _stochtree_add!(right.XtWX, right.ytWX, model.basis, y, i)
        end
    end
    n = length(range)
    return (
        StochTreeMultivariateStat(n, node.XtWX, node.ytWX),
        StochTreeMultivariateStat(nl, left.XtWX, left.ytWX),
        StochTreeMultivariateStat(n - nl, right.XtWX, right.ytWX),
    )
end

# The running left statistics of the grow-from-root scan, one observation at a
# time (`AccumulateCutpointBinSuffStat`).
_stochtree_empty_stat(::Union{StochTreeConstantLeaf, StochTreeUnivariateLeaf}) =
    StochTreeSuffStat(0, 0.0, 0.0)
_stochtree_empty_stat(model::StochTreeMultivariateLeaf) =
    StochTreeMultivariateStat(leaf_dimension(model))
@inline function _stochtree_accumulate(
        model::Union{StochTreeConstantLeaf, StochTreeUnivariateLeaf},
        stat::StochTreeSuffStat, residual::AbstractVector{Float64}, i::Integer
    )
    return StochTreeSuffStat(
        _stochtree_add(
            model, stat.n, stat.sum_w, stat.sum_yw,
            residual[i], i
        )...
    )
end
# In place: the arrays of `stat` are updated and returned with the new count.
@inline function _stochtree_accumulate(
        model::StochTreeMultivariateLeaf,
        stat::StochTreeMultivariateStat, residual::AbstractVector{Float64}, i::Integer
    )
    _stochtree_add!(stat.XtWX, stat.ytWX, model.basis, residual[i], i)
    return StochTreeMultivariateStat(stat.n + 1, stat.XtWX, stat.ytWX)
end

# `SubtractSuffStat`: element by element.
_stochtree_subtract(a::StochTreeSuffStat, b::StochTreeSuffStat) =
    StochTreeSuffStat(a.n - b.n, a.sum_w - b.sum_w, a.sum_yw - b.sum_yw)
_stochtree_subtract(a::StochTreeMultivariateStat, b::StochTreeMultivariateStat) =
    StochTreeMultivariateStat(a.n - b.n, a.XtWX .- b.XtWX, a.ytWX .- b.ytWX)

# ─── Eigen's arithmetic on 2 x 2 matrices ────────────────────────────────

# Eigen's packet multiply-add `pmadd(a, b, c)`.
@inline _eigen_madd(fused::Bool, a::Float64, b::Float64, c::Float64) =
    fused ? fma(a, b, c) : a * b + c

# A coefficient-based product of two small dynamic matrices whose result has
# two rows: each column of the result is one packet, started at zero and
# accumulated over the inner dimension with a multiply-add.
function _eigen_lazy_product(
        fused::Bool, A::AbstractMatrix{Float64},
        B::AbstractMatrix{Float64}
    )
    size(A, 1) == 2 || throw(ArgumentError("the packet product path needs two rows"))
    P = Matrix{Float64}(undef, 2, size(B, 2))
    for j in axes(B, 2), i in 1:2
        c = 0.0
        for l in axes(A, 2)
            c = _eigen_madd(fused, A[i, l], B[l, j], c)
        end
        P[i, j] = c
    end
    return P
end

# A coefficient-based product whose result has one row: each coefficient is a
# sequential sum of products, without packets.
function _eigen_row_product(a::AbstractVector{Float64}, B::AbstractMatrix{Float64})
    out = Vector{Float64}(undef, size(B, 2))
    for j in axes(B, 2)
        s = a[1] * B[1, j]
        for l in 2:length(a)
            s = s + a[l] * B[l, j]
        end
        out[j] = s
    end
    return out
end

# Partially pivoted LU in place, unblocked: the pivot is the first entry of
# largest magnitude in the column, the column below it is divided by it, and
# the trailing block loses the outer product. Returns (lu, transpositions,
# number of swaps).
function _eigen_partial_lu(M::AbstractMatrix{Float64})
    lu = copy(M)
    k = size(lu, 1)
    transpositions = zeros(Int, k)
    swaps = 0
    for c in 1:k
        pivot = c
        biggest = abs(lu[c, c])
        for r in (c + 1):k
            if abs(lu[r, c]) > biggest
                biggest = abs(lu[r, c])
                pivot = r
            end
        end
        transpositions[c] = pivot
        if biggest != 0.0
            if pivot != c
                for j in 1:k
                    lu[c, j], lu[pivot, j] = lu[pivot, j], lu[c, j]
                end
                swaps += 1
            end
            for r in (c + 1):k
                lu[r, c] = lu[r, c] / lu[c, c]
            end
        end
        for j in (c + 1):k, r in (c + 1):k
            lu[r, j] = lu[r, j] - lu[c, j] * lu[r, c]
        end
    end
    return (lu, transpositions, swaps)
end

# `determinant()` of a dynamic matrix: the sign of the permutation times the
# product of the diagonal of its LU, taken left to right.
function _eigen_determinant(M::AbstractMatrix{Float64})
    lu, _, swaps = _eigen_partial_lu(M)
    d = lu[1, 1]
    for i in 2:size(lu, 1)
        d = d * lu[i, i]
    end
    return (isodd(swaps) ? -1.0 : 1.0) * d
end

# `inverse()` of a dynamic matrix: the LU solve of the identity. The row
# permutation is applied to the identity, then forward substitution with the
# unit lower factor and back substitution with the upper factor, column by
# column, where a row is multiplied by the reciprocal of its pivot.
function _eigen_inverse(M::AbstractMatrix{Float64})
    lu, transpositions, _ = _eigen_partial_lu(M)
    k = size(lu, 1)
    perm = collect(1:k)
    for c in 1:k
        perm[c], perm[transpositions[c]] = perm[transpositions[c]], perm[c]
    end
    X = zeros(k, k)
    for i in 1:k
        X[i, perm[i]] = 1.0
    end
    for c in 1:k, j in 1:k
        b = X[c, j] * 1.0
        X[c, j] = b
        for r in (c + 1):k
            X[r, j] = X[r, j] - b * lu[r, c]
        end
    end
    for step in 1:k
        i = k - step + 1
        a = 1.0 / lu[i, i]
        for j in 1:k
            X[i, j] = X[i, j] * a
            b = X[i, j]
            for r in 1:(i - 1)
                X[r, j] = X[r, j] - b * lu[r, i]
            end
        end
    end
    return X
end

# Unblocked Cholesky factor of the lower triangle; the upper triangle of the
# result is zero. The engine does not check the factorization; where it would
# fail the profile stops (divergence `multivariate_unchecked_cholesky`).
function _eigen_llt_lower(M::AbstractMatrix{Float64})
    k = size(M, 1)
    k <= 2 || throw(ArgumentError("the profile's Cholesky factor covers 2 x 2 matrices"))
    L = zeros(k, k)
    x = M[1, 1]
    x > 0 || _throw_llt(M)
    L[1, 1] = sqrt(x)
    if k == 2
        L[2, 1] = M[2, 1] / L[1, 1]
        x = M[2, 2] - L[2, 1] * L[2, 1]
        x > 0 || _throw_llt(M)
        L[2, 2] = sqrt(x)
    end
    return L
end

@noinline _throw_llt(M) = throw(
    StochTreeInvalidState(
        "the posterior covariance of a leaf is not positive definite in the engine's arithmetic " *
            "($(repr(M))); the engine's Cholesky factor would be undefined there"
    )
)

# ─── Multivariate kernels (src/leaf_model.cpp) ───────────────────────────

# Sigma0^-1 + XtWX / sigma2, then its inverse.
function _stochtree_mv_precision_inverse(
        model::StochTreeMultivariateLeaf,
        stat::StochTreeMultivariateStat, sigma2::Float64
    )
    inner = _eigen_inverse(model.sigma0) .+ stat.XtWX ./ sigma2
    return _eigen_inverse(inner)
end

"""
    stochtree_log_marginal(profile, model::StochTreeMultivariateLeaf, tau, stat, sigma2)

The engine's log marginal likelihood of a node for multivariate leaf
regression, up to the terms that cancel in a ratio:
`-log(det(I + Sigma0 * XtWX / sigma2)) / 2 + a * (Sigma0^-1 + XtWX / sigma2)^-1 * a' / 2`
with `a = ytWX / sigma2`, in Eigen's order of operations. One `log` call.
`tau` is not used.
"""
function stochtree_log_marginal(
        profile::StochTree, model::StochTreeMultivariateLeaf,
        ::Float64, stat::StochTreeMultivariateStat, sigma2::Float64
    )
    k = leaf_dimension(model)
    product = _eigen_lazy_product(model.fused, model.sigma0, stat.XtWX)
    M = Matrix{Float64}(undef, k, k)
    for j in 1:k, i in 1:k
        M[i, j] = (i == j ? 1.0 : 0.0) + product[i, j] / sigma2
    end
    determinant = _eigen_determinant(M)
    a = stat.ytWX ./ sigma2
    V = _stochtree_mv_precision_inverse(model, stat, sigma2)
    row = _eigen_row_product(a, V)
    quadratic = row[1] * a[1]
    for j in 2:k
        quadratic = quadratic + row[j] * a[j]
    end
    return -0.5 * strict_log(profile.math, determinant) + 0.5 * quadratic
end

stochtree_log_marginal(
    profile::StochTree, ::Union{StochTreeConstantLeaf, StochTreeUnivariateLeaf},
    tau::Float64, stat::StochTreeSuffStat, sigma2::Float64
) =
    stochtree_log_marginal(profile, tau, stat, sigma2)

"""
    stochtree_mv_leaf_posterior(model, stat, sigma2)

Mean and covariance of the conditional distribution of a leaf vector:
`V * a'` and `V`, with `V = (Sigma0^-1 + XtWX / sigma2)^-1` and
`a = ytWX / sigma2`, in Eigen's order of operations.
"""
function stochtree_mv_leaf_posterior(
        model::StochTreeMultivariateLeaf,
        stat::StochTreeMultivariateStat, sigma2::Float64
    )
    V = _stochtree_mv_precision_inverse(model, stat, sigma2)
    a = reshape(stat.ytWX ./ sigma2, :, 1)
    mean = vec(_eigen_lazy_product(model.fused, V, a))
    return (mean, _stochtree_mv_precision_inverse(model, stat, sigma2))
end

"""
    stochtree_mv_normal(model, mean, covariance, z)

The engine's multivariate normal draw from standard normals `z` (drawn in
order): the Cholesky factor `L` of the lower triangle of `covariance`, then
`mean + L * z` with Eigen's matrix-vector product, one packet of two rows
accumulated column by column with a multiply-add.
"""
function stochtree_mv_normal(
        model::StochTreeMultivariateLeaf, mean::AbstractVector{Float64},
        covariance::AbstractMatrix{Float64}, z::AbstractVector{Float64}
    )
    L = _eigen_llt_lower(covariance)
    out = Vector{Float64}(undef, length(mean))
    for i in eachindex(mean)
        c = 0.0
        for j in eachindex(z)
            c = _eigen_madd(model.fused, L[i, j], z[j], c)
        end
        out[i] = _eigen_madd(model.fused, c, 1.0, mean[i])
    end
    return out
end

# ─── Leaf draws and predictions ──────────────────────────────────────────

# Draw the parameter of every leaf of `t`, in the order of the leaf list.
function _stochtree_draw_leaves!(
        t::StochTreeTree,
        model::Union{StochTreeConstantLeaf, StochTreeUnivariateLeaf},
        residual::Vector{Float64}, tau::Float64, sigma2::Float64, source::VariateSource
    )
    for leaf in t.leaves
        stat = stochtree_node_stats(model, residual, t.indices, _node_range(t, leaf))
        mean, variance = stochtree_leaf_posterior(tau, stat, sigma2)
        t.tree.value[leaf] = stochtree_leaf_draw(mean, variance, draw_standard_normal(source))
    end
    return t
end

function _stochtree_draw_leaves!(
        t::StochTreeTree, model::StochTreeMultivariateLeaf,
        residual::Vector{Float64}, ::Float64, sigma2::Float64, source::VariateSource
    )
    k = leaf_dimension(model)
    for leaf in t.leaves
        stat = stochtree_node_stats(model, residual, t.indices, _node_range(t, leaf))
        mean, covariance = stochtree_mv_leaf_posterior(model, stat, sigma2)
        z = Float64[draw_standard_normal(source) for _ in 1:k]
        t.vectors[:, leaf] = stochtree_mv_normal(model, mean, covariance, z)
    end
    return t
end

# `Tree::PredictFromNode`: the leaf value, or with a basis a sum started at
# zero over the basis columns.
@inline _stochtree_leaf_prediction(t::StochTreeTree, ::StochTreeConstantLeaf, leaf, i) =
    t.tree.value[leaf]
@inline _stochtree_leaf_prediction(
    t::StochTreeTree, model::StochTreeUnivariateLeaf, leaf,
    i
) = 0.0 + t.tree.value[leaf] * model.basis[i]
@inline function _stochtree_leaf_prediction(
        t::StochTreeTree,
        model::StochTreeMultivariateLeaf, leaf, i
    )
    prediction = 0.0
    for c in axes(model.basis, 2)
        prediction += t.vectors[c, leaf] * model.basis[i, c]
    end
    return prediction
end

# The end of a tree update: store each observation's new prediction, add its
# change to the running forest prediction and subtract it from the residual.
function _stochtree_update_predictions!(
        t::StochTreeTree, model::StochTreeLeafModel,
        residual::Vector{Float64}, tree_prediction::AbstractVector{Float64},
        forest_prediction::Vector{Float64}
    )
    for leaf in t.leaves
        for position in _node_range(t, leaf)
            i = t.indices[position]
            value = _stochtree_leaf_prediction(t, model, leaf, i)
            delta = value - tree_prediction[i]
            tree_prediction[i] = value
            forest_prediction[i] = forest_prediction[i] + delta
            residual[i] = residual[i] - value
        end
    end
    return nothing
end

# Set the root of a root-only tree to the starting value of the model.
function _stochtree_set_root!(t::StochTreeTree, ::StochTreeLeafModel, value::Float64)
    t.tree.value[ROOT_NODE] = value
    return t
end
function _stochtree_set_root!(
        t::StochTreeTree, model::StochTreeMultivariateLeaf,
        value::Float64
    )
    t.vectors[:, ROOT_NODE] .= value
    return t
end
