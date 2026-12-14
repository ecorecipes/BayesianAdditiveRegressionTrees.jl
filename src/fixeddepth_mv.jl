# Multivariate and mixed outcomes on the fixed-depth (heap-layout) model
# (milestone M9, "Multivariate and mixed outcomes").
#
# Ported from bartz 0.14.0 (https://github.com/bartz-org/bartz, PyPI sdist
# bartz-0.14.0.tar.gz, SHA-256
# 6739c7db0e73407ab978bea747025a2929d6c04cd872ffbbe80241a16741bae4),
# Copyright (c) 2024-2026 The Bartz Contributors, MIT License (notice in
# THIRD_PARTY_NOTICES.md). Ported: the vector-leaf likelihood ratio and leaf
# conditional (bartz/mcmcstep/_step.py: _precompute_leaf_terms_mv,
# _precompute_likelihood_terms_mv, _compute_likelihood_ratio_mv, the
# multivariate branch of accept_move_and_sample_leaves, _logdet_from_chol),
# the stabilized Cholesky factor (_state.py: chol_with_gersh, pow2_near_sqrt),
# the conjugate Wishart and diagonal-gamma updates of the error and leaf
# precisions (_step.py: _sample_wishart_bartlett, sample_wishart_posterior,
# _step_error_cov_inv_mv, _step_error_cov_inv_diag, leaf_scatter,
# step_leaf_prior_cov_inv), the probit data augmentation of binary components
# (step_z), the outcome kinds and their error-precision structure
# (_state.py: OutcomeType, Wishart, DiagWishart,
# init_shape_shifting_parameters) and the default priors of the user
# interface (bartz/_interface.py: _process_offset_settings,
# _process_leaf_variance_settings, _process_error_variance_settings,
# _guarded_response_variance, make_error_cov_prior). Also ported: masked
# (missing) response entries - a mask of whole rows or of single entries,
# with zero error precision at a masked entry, in the leaf sums and counts
# (_step.py: accept_move_and_sample_leaves, sum_resid, compute_prec_trees,
# _precompute_leaf_terms_mv_het, _compute_likelihood_ratio_mv_het), the
# updates of the error precision (_step_error_cov_inv_mv,
# _step_error_cov_inv_diag, sample_wishart_posterior with per-component
# counts), the latent step (step_z), the defaults from the observed entries
# (_interface.py: _process_offset_settings, _process_leaf_variance_settings,
# _guarded_response_variance with `missing`), the diagonal error precision
# under a per-entry mask (make_error_cov_prior; mcmcstep/_state.py: init,
# sanitize_y, compute_scale_related_attrs). The tree proposal and the heap
# layout are those of src/fixeddepth.jl. Error scales of one per row are the
# package's observation weights (backlog gap 7, own derivation from
# design note specs/observation-weights-models). Decision 0021 item 5a ports
# the per-component error scales (_state.py: compute_scale_related_attrs;
# _step.py: _precompute_leaf_terms_mv_het, compute_B, solve_leaf,
# _precompute_likelihood_terms_mv_het, _compute_likelihood_ratio_mv_het, the
# scaled residuals of _step_error_cov_inv_mv and _step_error_cov_inv_diag)
# and the scaled probit latent (step_z with error_scale); the device engine
# is in the KernelAbstractions extension. Not ported: sparsity, the
# decision-node minimum, storage units and quantization, sharding, bartz's
# weighted default error scale. The random streams and their order of use
# are this package's own. Provenance: design note
# provenance/fixed-depth-multivariate and design note
# provenance/fixed-depth-multivariate-device.
#
# The model, for `K` outcome components and row `i`:
#
#     target_i = offset + sum_t mu_t(x_i) + e_i,   e_i ~ N_K(0, P^-1),
#     mu_t(leaf) ~ N_K(0, Lambda^-1) independently,
#
# where `target` is the response for a continuous component and a latent
# variable with `y = 1{latent > 0}` for a binary one (probit). The error
# precision `P` is a dense Wishart when every component is continuous, a
# diagonal matrix with independent gamma entries for the continuous
# components and ones for the binary components when the kinds are mixed, and
# the identity when every component is binary. `Lambda` is fixed, or
# Wishart. The tree prior is that of `FixedDepthSampler`.

using LinearAlgebra: Diagonal, Symmetric, cholesky

# ─── Small dense kernels (bartz _step.py, _state.py) ────────────────────────

# A power of two near the square root of a finite `x > 0`, and its
# reciprocal: with `x = m 2^e`, `1 <= m < 2`, it is `2^ceil(e / 2)`. bartz
# `pow2_near_sqrt`.
@inline function _mv_pow2_near_sqrt(x::T) where {T <: AbstractFloat}
    n = (exponent(x) + 1) >> 1
    return ldexp(one(T), n), ldexp(one(T), -n)
end

# The lower Cholesky factor of the `K x K` matrix `A` into `L`, by columns,
# each subdiagonal entry multiplied by the reciprocal of the pivot. A
# non-positive pivot leaves NaN in `L`.
function _mv_cholesky!(L::AbstractMatrix{T}, A::AbstractMatrix{T}) where {T}
    K = size(A, 1)
    fill!(L, zero(T))
    for j in 1:K
        d = A[j, j]
        for c in 1:(j - 1)
            d -= L[j, c] * L[j, c]
        end
        ljj = d > 0 ? sqrt(d) : T(NaN)
        L[j, j] = ljj
        r = inv(ljj)
        for i in (j + 1):K
            s = A[i, j]
            for c in 1:(j - 1)
                s -= L[i, c] * L[j, c]
            end
            L[i, j] = s * r
        end
    end
    return L
end

#     _mv_chol_gersh!(L, M, work; absolute_eps = false) -> L
#
# The lower Cholesky factor of a symmetric positive matrix `M`, computed on
# the matrix scaled to about unit diagonal by powers of two; when that factor
# has a pivot below `u = K rho eps` (`rho` the largest absolute row sum of the
# scaled matrix; plus `eps` with `absolute_eps`) or fails, the factor of the
# scaled matrix plus `u I` is used instead. bartz `chol_with_gersh`. `work`
# is a vector of `3K + 2K^2` scratch entries.
function _mv_chol_gersh!(
        L::AbstractMatrix{T}, M::AbstractMatrix{T}, work::Vector{T};
        absolute_eps::Bool = false
    ) where {T}
    K = size(M, 1)
    scale = view(work, 1:K)
    inv_scale = view(work, (K + 1):(2K))
    scaled = reshape(view(work, (3K + 1):(3K + K * K)), K, K)
    shifted = reshape(view(work, (3K + K * K + 1):(3K + 2K * K)), K, K)
    ref = zero(T)
    for i in 1:K
        d = M[i, i]
        (isfinite(d) && d > 0) && (ref = max(ref, d))
    end
    for i in 1:K
        d = M[i, i]
        s = (isfinite(d) && d > 0) ? d : (ref > 0 ? ref : one(T))
        scale[i], inv_scale[i] = _mv_pow2_near_sqrt(s)
    end
    rho = zero(T)
    for i in 1:K
        row = zero(T)
        for j in 1:K
            scaled[i, j] = M[i, j] * inv_scale[i] * inv_scale[j]
            row = j == 1 ? abs(scaled[i, j]) : row + abs(scaled[i, j])
        end
        rho = i == 1 ? row : max(rho, row)
    end
    u = T(K) * rho * eps(T)
    absolute_eps && (u += eps(T))
    _mv_cholesky!(L, scaled)
    well = true
    for i in 1:K
        well &= L[i, i] * L[i, i] >= u
    end
    if !well
        copyto!(shifted, scaled)
        for i in 1:K
            shifted[i, i] += u
        end
        _mv_cholesky!(L, shifted)
    end
    for j in 1:K, i in 1:K
        L[i, j] *= scale[i]
    end
    return L
end

# `2 sum(log(diag(L)))`, the log-determinant of `L L'`. bartz `_logdet_from_chol`.
function _mv_logdet_from_chol(L::AbstractMatrix{T}) where {T}
    s = zero(T)
    for i in axes(L, 1)
        s = i == 1 ? log(L[i, i]) : s + log(L[i, i])
    end
    return T(2) * s
end

# `B = L^-1 B` in place (forward substitution, column by column).
function _mv_forward!(B::AbstractVecOrMat{T}, L::AbstractMatrix{T}) where {T}
    K = size(L, 1)
    for col in axes(B, 2), i in 1:K
        s = B[i, col]
        for c in 1:(i - 1)
            s -= L[i, c] * B[c, col]
        end
        B[i, col] = s / L[i, i]
    end
    return B
end

# `B = L^-T B` in place (back substitution with the transpose).
function _mv_backward_t!(B::AbstractVecOrMat{T}, L::AbstractMatrix{T}) where {T}
    K = size(L, 1)
    for col in axes(B, 2), i in K:-1:1
        s = B[i, col]
        for c in (i + 1):K
            s -= L[c, i] * B[c, col]
        end
        B[i, col] = s / L[i, i]
    end
    return B
end

# Scratch for the leaf kernels of `K` components.
struct _MVScratch{T}
    A::Matrix{T}
    L::Matrix{T}
    W::Matrix{T}
    v::Vector{T}
    work::Vector{T}
end
_MVScratch{T}(K::Int) where {T} = _MVScratch{T}(
    zeros(T, K, K), zeros(T, K, K),
    zeros(T, K, K), zeros(T, K), zeros(T, 3K + 2K * K)
)

#     _mv_leaf_terms!(mf, L, count, P, Lambda, scratch) -> logdet
#
# The terms of a leaf holding `count` rows: the posterior precision
# `A = Lambda + count P`, its stabilized Cholesky factor `L`, the mean factor
# `mf = P A^-1` (stored like bartz's `mean_factor`, so that the conditional
# mean of the leaf is `mf' s` for a sum of residuals `s`), and the
# log-determinant of `A`. bartz `_precompute_leaf_terms_mv` (`per_leaf`).
function _mv_leaf_terms!(
        mf::AbstractMatrix{T}, L::AbstractMatrix{T}, count::Real,
        P::AbstractMatrix{T}, Lambda::AbstractMatrix{T}, scratch::_MVScratch{T}
    ) where {T}
    A = scratch.A
    n = T(count)
    for j in axes(A, 2), i in axes(A, 1)
        A[i, j] = Lambda[i, j] + n * P[i, j]
    end
    _mv_chol_gersh!(L, A, scratch.work)
    W = scratch.W
    copyto!(W, P)
    _mv_forward!(W, L)
    _mv_backward_t!(W, L)
    for j in axes(W, 2), i in axes(W, 1)
        mf[j, i] = W[i, j]
    end
    return _mv_logdet_from_chol(L)
end

#     _mv_leaf_terms!(mf, L, counts::AbstractVector, P, Lambda, scratch) -> logdet
#
# The same with a per-entry missingness mask: `counts[j]` rows of the leaf
# observe component `j`. The posterior precision is `Lambda + P ∘ C` with
# `C[a, b]` the rows observing both components (bartz
# `_precompute_leaf_terms_mv_het` with `prec_scale = outer(m_i, m_i)`); `P`
# is diagonal under a per-entry mask, so `P ∘ C = diag(P[j, j] counts[j])`.
# The mean factor is again `P A^-1`, which applied to the sums of the observed
# residuals gives bartz's `A^-1 B` with `B[a] = sum_b P[a, b] R[a, b]`.
function _mv_leaf_terms!(
        mf::AbstractMatrix{T}, L::AbstractMatrix{T},
        counts::AbstractVector{<:Real}, P::AbstractMatrix{T}, Lambda::AbstractMatrix{T},
        scratch::_MVScratch{T}
    ) where {T}
    A = scratch.A
    for j in axes(A, 2), i in axes(A, 1)
        A[i, j] = i == j ? Lambda[i, i] + T(counts[i]) * P[i, i] : Lambda[i, j]
    end
    _mv_chol_gersh!(L, A, scratch.work)
    W = scratch.W
    copyto!(W, P)
    _mv_forward!(W, L)
    _mv_backward_t!(W, L)
    for j in axes(W, 2), i in axes(W, 1)
        mf[j, i] = W[i, j]
    end
    return _mv_logdet_from_chol(L)
end

# `leaf = mf' s + L^-T z`: the conditional draw of a leaf from the sum of its
# residuals `s` and a standard normal vector `z` (bartz: `mean_post +
# centered_leaves`). `z` is overwritten.
function _mv_leaf_value!(
        leaf::AbstractVector{T}, mf::AbstractMatrix{T},
        L::AbstractMatrix{T}, s::AbstractVector{T}, z::AbstractVector{T}
    ) where {T}
    _mv_backward_t!(z, L)
    K = length(leaf)
    for i in 1:K
        m = zero(T)
        for k in 1:K
            m = k == 1 ? mf[k, i] * s[k] : m + mf[k, i] * s[k]
        end
        leaf[i] = m + z[i]
    end
    return leaf
end

# `r' (mf P) r`, the quadratic form of the likelihood ratio of one node
# (bartz: `lrt = mean_factor @ error_cov_inv`, then `r' lrt r`).
function _mv_quadratic(
        mf::AbstractMatrix{T}, P::AbstractMatrix{T},
        r::AbstractVector{T}
    ) where {T}
    K = length(r)
    q = zero(T)
    for i in 1:K
        row = zero(T)
        for j in 1:K
            lrt = zero(T)
            for c in 1:K
                lrt = c == 1 ? mf[i, c] * P[c, j] : lrt + mf[i, c] * P[c, j]
            end
            row = j == 1 ? lrt * r[j] : row + lrt * r[j]
        end
        q = i == 1 ? r[i] * row : q + r[i] * row
    end
    return q
end

#     _mv_log_likelihood_ratio(sums, logdets, mfs, P, logdet_prior) -> T
#
# The log integrated-likelihood ratio of splitting a node into two children:
# `sums`, `logdets` and `mfs` are those of the left child, the right child
# and the node. bartz `_precompute_likelihood_terms_mv` and
# `_compute_likelihood_ratio_mv`.
function _mv_log_likelihood_ratio(
        sums::NTuple{3, <:AbstractVector{T}},
        logdets::NTuple{3, T}, mfs::NTuple{3, <:AbstractMatrix{T}}, P::AbstractMatrix{T},
        logdet_prior::T
    ) where {T}
    log_sqrt_term = (logdet_prior + ((-logdets[1] - logdets[2]) + logdets[3])) / 2
    qf = ntuple(j -> _mv_quadratic(mfs[j], P, sums[j]), Val(3))
    return log_sqrt_term + T(0.5) * ((qf[1] + qf[2]) - qf[3])
end

# ─── Per-component error scales with a dense error precision ───────────────
# bartz 0.14.0 `_precompute_leaf_terms_mv_het`, `compute_B`, `solve_leaf`,
# `_precompute_likelihood_terms_mv_het`, `_compute_likelihood_ratio_mv_het`
# (mcmcstep/_step.py). Row `i` has error precision `D_i P D_i`, `D_i =
# diag(d_i)` with `d_ij` the reciprocal of the error scale of entry `(i, j)`.
# A leaf with rows `S` has precision totals `C[a, b] = sum_S d_ia d_ib` and
# residual totals `R[a, b] = sum_S d_ia d_ib r_ib`; its posterior precision is
# `A = Lambda + P ∘ C`, its score `b[a] = sum_b P[a, b] R[a, b]` (so that
# `b = sum_S D_i P D_i r_i`) and its conditional mean `A^-1 b`.

#     _mv_het_leaf_terms!(L, C, P, Lambda, scratch) -> logdet
#
# The stabilized Cholesky factor `L` of `A = Lambda + P ∘ C` and the
# log-determinant of `A` (bartz `_precompute_leaf_terms_mv_het`, `per_leaf`).
function _mv_het_leaf_terms!(
        L::AbstractMatrix{T}, C::AbstractMatrix{T},
        P::AbstractMatrix{T}, Lambda::AbstractMatrix{T}, scratch::_MVScratch{T}
    ) where {T}
    A = scratch.A
    for j in axes(A, 2), i in axes(A, 1)
        A[i, j] = Lambda[i, j] + P[i, j] * C[i, j]
    end
    _mv_chol_gersh!(L, A, scratch.work)
    return _mv_logdet_from_chol(L)
end

# `b[a] = sum_b P[a, b] R[a, b]`, the score of a leaf (bartz `compute_B`).
function _mv_het_score!(
        b::AbstractVector{T}, P::AbstractMatrix{T},
        R::AbstractMatrix{T}
    ) where {T}
    K = length(b)
    for a in 1:K
        s = zero(T)
        for c in 1:K
            s = c == 1 ? P[a, c] * R[a, c] : s + P[a, c] * R[a, c]
        end
        b[a] = s
    end
    return b
end

# `|L^-1 b|^2 = b' A^-1 b`, the quadratic form of one node of the likelihood
# ratio (bartz `_compute_likelihood_ratio_mv_het`). `y` is overwritten.
function _mv_het_quadratic(
        L::AbstractMatrix{T}, b::AbstractVector{T},
        y::AbstractVector{T}
    ) where {T}
    copyto!(y, b)
    _mv_forward!(y, L)
    q = zero(T)
    for i in eachindex(y)
        q = i == 1 ? y[i] * y[i] : q + y[i] * y[i]
    end
    return q
end

# `leaf = L^-T L^-1 b + L^-T z`: the conditional draw of a leaf from its score
# and a standard normal vector `z` (bartz `solve_leaf` plus the centred draw).
# `b` and `z` are overwritten.
function _mv_het_leaf_value!(
        leaf::AbstractVector{T}, L::AbstractMatrix{T},
        b::AbstractVector{T}, z::AbstractVector{T}
    ) where {T}
    _mv_forward!(b, L)
    _mv_backward_t!(b, L)
    _mv_backward_t!(z, L)
    for i in eachindex(leaf)
        leaf[i] = b[i] + z[i]
    end
    return leaf
end

#     _mv_het_log_likelihood_ratio(Rs, Cs, P, Lambda, logdet_prior, Ls, bs, y,
#                                  scratch) -> T
#
# The log integrated-likelihood ratio of splitting a node with per-component
# error scales: `Rs` and `Cs` are the residual and precision totals of the
# left child, the right child and the node; `Ls` and `bs` receive their
# factors and scores (bartz `_precompute_likelihood_terms_mv_het` and
# `_compute_likelihood_ratio_mv_het`).
function _mv_het_log_likelihood_ratio(
        Rs::NTuple{3}, Cs::NTuple{3}, P::AbstractMatrix{T},
        Lambda::AbstractMatrix{T}, logdet_prior::T, Ls::NTuple{3}, bs::NTuple{3},
        y::AbstractVector{T}, scratch::_MVScratch{T}
    ) where {T}
    lds = ntuple(q -> _mv_het_leaf_terms!(Ls[q], Cs[q], P, Lambda, scratch), Val(3))
    qf = ntuple(Val(3)) do q
        _mv_het_score!(bs[q], P, Rs[q])
        _mv_het_quadratic(Ls[q], bs[q], y)
    end
    log_sqrt_term = (logdet_prior + ((-lds[1] - lds[2]) + lds[3])) / 2
    return log_sqrt_term + T(0.5) * ((qf[1] + qf[2]) - qf[3])
end

# ─── Conjugate precision draws (bartz sample_wishart_posterior) ─────────────

#     _mv_wishart_from_bartlett!(W, A, scale_inv, work) -> W
#
# A Wishart draw with `df` degrees of freedom and scale `scale_inv^-1` from
# its Bartlett factor `A` (lower triangular, `A[i, i]^2 ~ chi^2(df - i + 1)`,
# standard normal below the diagonal): `T = L^-T A` with `L L' = scale_inv`
# (stabilized with an absolute shift), and `W = T T'`. bartz
# `_sample_wishart_bartlett` after its random draws. `A` is overwritten.
function _mv_wishart_from_bartlett!(
        W::AbstractMatrix{T}, A::AbstractMatrix{T},
        scale_inv::AbstractMatrix{T}, L::AbstractMatrix{T}, work::Vector{T}
    ) where {T}
    _mv_chol_gersh!(L, scale_inv, work; absolute_eps = true)
    _mv_backward_t!(A, L)
    K = size(A, 1)
    for j in 1:K, i in 1:K
        s = zero(T)
        for c in 1:K
            s = c == 1 ? A[i, c] * A[j, c] : s + A[i, c] * A[j, c]
        end
        W[i, j] = s
    end
    return W
end

# A draw from Wishart(df, scale_inv^-1), in Float64.
function _mv_rand_wishart(rng::AbstractRNG, df::Float64, scale_inv::Matrix{Float64})
    K = size(scale_inv, 1)
    A = zeros(K, K)
    for i in 1:K
        A[i, i] = sqrt(2 * _rand_gamma(rng, (df - (i - 1)) / 2))
    end
    for j in 1:K, i in (j + 1):K
        A[i, j] = randn(rng)
    end
    W = zeros(K, K)
    _mv_wishart_from_bartlett!(W, A, scale_inv, zeros(K, K), zeros(3K + 2K * K))
    all(isfinite, W) || throw(
        NumericalStateError(
            "Wishart draw is not finite: df = $df, scale_inv = $scale_inv"
        )
    )
    return W
end

# ─── Outcome kinds and default priors (bartz _interface.py) ─────────────────

const _MV_KINDS = (:continuous, :binary)

function _mv_outcome_kinds(outcome_types, K::Int)
    kinds = if outcome_types isa Symbol
        fill(outcome_types, K)
    elseif outcome_types isa AbstractVector
        length(outcome_types) == K || throw(
            ArgumentError(
                "outcome_types must have one entry per column of Y ($K), got " *
                    "$(length(outcome_types))"
            )
        )
        collect(outcome_types)
    else
        throw(
            ArgumentError(
                "outcome_types must be :continuous, :binary or a vector of " *
                    "them (one per column of Y), got $(repr(outcome_types))"
            )
        )
    end
    for kind in kinds
        kind in _MV_KINDS || throw(
            ArgumentError(
                "outcome_types entries must be :continuous or :binary, got $(repr(kind))"
            )
        )
    end
    return Symbol[kind for kind in kinds]
end

#     _mv_mask(missing, n, K) -> nothing or (mode, observed)
#
# The missingness mask of the response (bartz `Bart(..., missing)`): `nothing`,
# a vector of `n` Booleans (whole rows masked, mode `:rows`) or an `n x K`
# Boolean matrix (single entries masked, mode `:entries`); `true` marks a
# masked entry. Returns `observed`, the `K x n` complement, with the mode, or
# `nothing` when no entry is masked (then the model is the one without a
# mask, bit for bit).
function _mv_mask(missing, n::Int, K::Int)
    missing === nothing && return nothing
    if missing isa AbstractVector
        length(missing) == n || throw(
            ArgumentError(
                "missing must have one entry per row of Y ($n) or the size of Y ($n x $K), " *
                    "got length $(length(missing))"
            )
        )
        eltype(missing) === Bool || all(v -> v isa Bool, missing) || throw(
            ArgumentError(
                "missing must hold true (masked) or false, got element type $(eltype(missing))"
            )
        )
        any(missing) || return nothing
        observed = Matrix{Bool}(undef, K, n)
        for i in 1:n, j in 1:K
            observed[j, i] = !missing[i]
        end
        return (:rows, observed)
    elseif missing isa AbstractMatrix
        size(missing) == (n, K) || throw(
            ArgumentError(
                "missing must have one entry per row of Y ($n) or the size of Y ($n x $K), " *
                    "got size $(size(missing))"
            )
        )
        eltype(missing) === Bool || all(v -> v isa Bool, missing) || throw(
            ArgumentError(
                "missing must hold true (masked) or false, got element type $(eltype(missing))"
            )
        )
        any(missing) || return nothing
        observed = Matrix{Bool}(undef, K, n)
        for i in 1:n, j in 1:K
            observed[j, i] = !missing[i, j]
        end
        return (:entries, observed)
    end
    throw(
        ArgumentError(
            "missing must be nothing, a Bool vector (one per row) or a Bool " *
                "matrix the size of Y, got $(repr(missing))"
        )
    )
end

# The response as a `K x n` Float64 matrix, binary components as 0/1. A masked
# entry (`observed[j, i] == false`) may hold anything and is stored as zero;
# the sampler replaces it by the offset (bartz `sanitize_y`).
function _mv_response(Y, kinds::Vector{Symbol}, n::Int, observed = nothing)
    Y isa AbstractMatrix || throw(
        ArgumentError(
            "Y must be a matrix with one row per observation and one column per outcome " *
                "component, got $(typeof(Y))"
        )
    )
    size(Y, 1) == n || throw(
        ArgumentError(
            "Y must have one row per row of X ($n), got size $(size(Y))"
        )
    )
    K = size(Y, 2)
    out = Matrix{Float64}(undef, K, n)
    for j in 1:K, i in 1:n
        if observed !== nothing && !observed[j, i]
            out[j, i] = 0.0
            continue
        end
        value = Y[i, j]
        (value isa Real && !ismissing(value)) || throw(
            ArgumentError(
                "Y must hold real numbers, got $(repr(value)) at ($i, $j)"
            )
        )
        if kinds[j] === :binary
            (value == 0 || value == 1) || throw(
                ArgumentError(
                    "binary component $j of Y must hold exactly 0 or 1, got $(repr(value)) " *
                        "at row $i"
                )
            )
            out[j, i] = value == 1 ? 1.0 : 0.0
        else
            isfinite(value) || throw(
                ArgumentError(
                    "Y must be finite, got $(repr(value)) at ($i, $j)"
                )
            )
            out[j, i] = Float64(value)
        end
    end
    return out
end

function _mv_component_vector(name::AbstractString, value, K::Int)
    if value isa Real
        return fill(Float64(value), K)
    elseif value isa AbstractVector{<:Real}
        length(value) == K || throw(
            ArgumentError(
                "$name must be a number or a vector of $K numbers (one per component), got " *
                    "length $(length(value))"
            )
        )
        return Float64.(collect(value))
    end
    throw(
        ArgumentError(
            "$name must be a number or a vector of $K numbers, got " *
                "$(repr(value))"
        )
    )
end

function _mv_check_matrix(name::AbstractString, value, K::Int)
    value isa AbstractMatrix{<:Real} && size(value) == (K, K) || throw(
        ArgumentError(
            "$name must be a $K x $K real matrix, got $(repr(value))"
        )
    )
    M = Float64.(value)
    M == M' || throw(ArgumentError("$name must be symmetric, got $M"))
    _mv_isposdef(M) || throw(ArgumentError("$name must be positive definite, got $M"))
    return M
end

_mv_isposdef(M::Matrix{Float64}) = cholesky(Symmetric(M); check = false).info == 0

# The population variance of each component (divided by n), set to one where
# it is not positive. bartz `_guarded_response_variance` without scales.
function _mv_response_variance(Yt::Matrix{Float64})
    K, n = size(Yt)
    out = zeros(K)
    for j in 1:K
        m = sum(view(Yt, j, :)) / n
        v = sum(abs2(Yt[j, i] - m) for i in 1:n) / n
        out[j] = v > 0 ? v : 1.0
    end
    return out
end

# With a mask: the population variance of the observed entries of each
# component, set to one with fewer than two of them or where it is not
# positive. bartz `_guarded_response_variance` with `missing` (unit scales).
function _mv_response_variance(Yt::Matrix{Float64}, observed::Matrix{Bool})
    K, n = size(Yt)
    out = zeros(K)
    for j in 1:K
        count = 0
        total = 0.0
        for i in 1:n
            observed[j, i] || continue
            count += 1
            total += Yt[j, i]
        end
        m = total / count
        ss = 0.0
        for i in 1:n
            observed[j, i] && (ss += abs2(Yt[j, i] - m))
        end
        v = ss / count
        out[j] = (count > 1 && v > 0) ? v : 1.0
    end
    return out
end

_mv_observed_count(observed::Matrix{Bool}, j::Int) = count(view(observed, j, :))

#     _mv_priors(Yt, kinds; ntrees, k, tau_num, sigma_mu_df, offset, sigma_df,
#                sigma_scale, sigma_init, leaf_precision, error_precision)
#
# The offset, the leaf precision and its prior, and the error precision with
# its prior and structure, by bartz's interface rules:
#
# - offset: the mean of a continuous component, `Phi^-1` of the proportion of
#   ones of a binary component clamped to `[1 / (n + 1), n / (n + 1)]`;
# - leaf precision: `diag(1 / sigma_mu^2)` with `sigma_mu = tau_num / (k
#   sqrt(ntrees))`, `tau_num` half the range of a continuous component and 3
#   for a binary one; with `sigma_mu_df` it is Wishart with `sigma_mu_df + K -
#   1` degrees of freedom and rate `diag(sigma_mu_df sigma_mu^2)`, so that each
#   marginal variance has harmonic mean `sigma_mu^2`;
# - error precision: Wishart (all continuous), diagonal with gamma entries
#   (mixed), or fixed at the identity (all binary); degrees of freedom
#   `sigma_df + K - 1` (the marginal degrees `sigma_df`), rate
#   `diag(sigma_df s^2)` with `s^2` the population variance of each
#   continuous component or `sigma_scale^2`, initial value `diag(1 / s0^2)`
#   with `s0^2` the variance or `sigma_init^2`; binary entries are one.
#
# With a mask (`mask = (mode, observed)` from `_mv_mask`) every default is
# computed from the observed entries only (bartz `_process_offset_settings`,
# `_process_leaf_variance_settings` and `_guarded_response_variance` with
# `missing`): a component with no observed entry has offset 0, one with fewer
# than two has `tau_num` 1 and variance 1. A per-entry mask makes the error
# precision diagonal even when every component is continuous (bartz
# `make_error_cov_prior`: `DiagWishart` for a 2-D mask).
function _mv_priors(
        Yt::Matrix{Float64}, kinds::Vector{Symbol}; ntrees::Int, k, tau_num,
        sigma_mu_df, offset, sigma_df, sigma_scale, sigma_init, leaf_precision,
        error_precision, mask = nothing
    )
    K, n = size(Yt)
    binary = kinds .=== :binary
    observed = mask === nothing ? nothing : mask[2]
    # Offset.
    offset_vector = if offset === nothing && observed !== nothing
        map(1:K) do j
            nvalid = _mv_observed_count(observed, j)
            total = 0.0
            for i in 1:n
                observed[j, i] && (total += binary[j] ? Float64(Yt[j, i] != 0) : Yt[j, i])
            end
            nvalid == 0 && return 0.0
            if binary[j]
                bound = 1 / (1 + nvalid)
                _normal_quantile(clamp(total / nvalid, bound, 1 - bound))
            else
                total / nvalid
            end
        end
    elseif offset === nothing
        map(1:K) do j
            if binary[j]
                prop = sum(view(Yt, j, :)) / n
                bound = 1 / (1 + n)
                _normal_quantile(clamp(prop, bound, 1 - bound))
            else
                sum(view(Yt, j, :)) / n
            end
        end
    else
        _mv_component_vector("offset", offset, K)
    end
    all(isfinite, offset_vector) || throw(
        ArgumentError(
            "offset must be finite, got $offset_vector"
        )
    )
    # Leaf precision.
    kk = _check_positive("k", k)
    tau = if tau_num === nothing && observed !== nothing
        map(1:K) do j
            binary[j] && return 3.0
            n < 2 && return 1.0
            _mv_observed_count(observed, j) >= 2 || return 1.0
            hi = maximum(Yt[j, i] for i in 1:n if observed[j, i])
            lo = minimum(Yt[j, i] for i in 1:n if observed[j, i])
            (hi - lo) / 2
        end
    elseif tau_num === nothing
        [
            binary[j] ? 3.0 :
                (n < 2 ? 1.0 : (maximum(view(Yt, j, :)) - minimum(view(Yt, j, :))) / 2)
                for j in 1:K
        ]
    else
        values = _mv_component_vector("tau_num", tau_num, K)
        all(>(0), values) || throw(ArgumentError("tau_num must be positive, got $values"))
        values
    end
    sigma2_mu = [(tau[j] / (kk * sqrt(ntrees)))^2 for j in 1:K]
    all(v -> isfinite(v) && v > 0, sigma2_mu) || throw(
        ArgumentError(
            "the leaf prior variance must be positive and finite, got $sigma2_mu (a constant " *
                "continuous component has range zero: pass tau_num)"
        )
    )
    Lambda = leaf_precision === nothing ? Matrix{Float64}(Diagonal(inv.(sigma2_mu))) :
        _mv_check_matrix("leaf_precision", leaf_precision, K)
    leaf_df, leaf_rate = if sigma_mu_df === nothing
        nothing, nothing
    else
        leaf_precision === nothing || throw(
            ArgumentError(
                "leaf_precision (a fixed leaf precision) and sigma_mu_df (a Wishart prior on it) " *
                    "cannot both be set, got sigma_mu_df = $(repr(sigma_mu_df))"
            )
        )
        df = _check_positive("sigma_mu_df", sigma_mu_df)
        df + (K - 1), Matrix{Float64}(Diagonal(df .* sigma2_mu))
    end
    # Error precision.
    entries = mask !== nothing && mask[1] === :entries
    mode = all(binary) ? :fixed : (any(binary) || entries) ? :diagonal : :dense
    if mode === :fixed
        (sigma_scale === nothing && sigma_init === nothing && error_precision === nothing) ||
            throw(
            ArgumentError(
                "every component is binary, so the error precision is " *
                    "fixed at the identity: sigma_scale, sigma_init and " *
                    "error_precision must be nothing"
            )
        )
        return (;
            offset = offset_vector, leaf_precision = Lambda, leaf_df, leaf_rate,
            error_mode = mode, error_df = nothing, error_marginal_df = nothing,
            error_rate = nothing, error_precision = Matrix{Float64}(Diagonal(ones(K))), tau_num = tau,
            sigma2_mu,
        )
    end
    sdf = _check_positive("sigma_df", sigma_df)
    vary = (sigma_scale === nothing || sigma_init === nothing) ?
        (
            observed === nothing ? _mv_response_variance(Yt) :
            _mv_response_variance(Yt, observed)
        ) : nothing
    scale2 = sigma_scale === nothing ? vary :
        _mv_component_vector("sigma_scale", sigma_scale, K) .^ 2
    init2 = sigma_init === nothing ? vary :
        _mv_component_vector("sigma_init", sigma_init, K) .^ 2
    all(v -> isfinite(v) && v > 0, scale2) || throw(
        ArgumentError(
            "sigma_scale must be positive, got $(sqrt.(scale2))"
        )
    )
    all(v -> isfinite(v) && v > 0, init2) || throw(
        ArgumentError(
            "sigma_init must be positive, got $(sqrt.(init2))"
        )
    )
    rate = Matrix{Float64}(Diagonal([binary[j] ? 0.0 : sdf * scale2[j] for j in 1:K]))
    P0 = if error_precision === nothing
        Matrix{Float64}(Diagonal([binary[j] ? 1.0 : 1 / init2[j] for j in 1:K]))
    else
        sigma_init === nothing || throw(
            ArgumentError(
                "error_precision and sigma_init both set the initial error precision; pass one"
            )
        )
        M = _mv_check_matrix("error_precision", error_precision, K)
        if mode === :diagonal
            M == Diagonal(M) || throw(
                ArgumentError(
                    (entries ? "with a per-entry missing mask" : "with mixed outcome kinds") *
                        " the error precision is diagonal, got error_precision = $M"
                )
            )
            all(M[j, j] == 1 for j in 1:K if binary[j]) || throw(
                ArgumentError(
                    "the error precision of a binary component is fixed at 1, got $M"
                )
            )
        end
        M
    end
    return (;
        offset = offset_vector, leaf_precision = Lambda, leaf_df, leaf_rate,
        error_mode = mode, error_df = sdf + (K - 1), error_marginal_df = sdf,
        error_rate = rate, error_precision = P0, tau_num = tau, sigma2_mu,
    )
end

# ─── The sampler ────────────────────────────────────────────────────────────

"""
    MultivariateSampler(X, Y; outcome_types = :continuous, max_depth = 5,
                                  kwargs...)

One chain of the **fixed-depth model with vector leaves** for a response `Y`
with `K` columns (outcome components), each continuous or binary, ported from
bartz 0.14.0 (MIT). Every tree is a heap of maximum depth `max_depth` as in
[`FixedDepthSampler`](@ref) (same tree prior and proposal), and each leaf
holds a vector of `K` values. For row `i`,

    target_i = offset + Σ_t μ_t(x_i) + e_i,   e_i ~ N_K(0, P⁻¹),   μ_t(leaf) ~ N_K(0, Λ⁻¹),

where the target is the response for a continuous component and, for a
binary component, a latent variable with `y = 1{latent > 0}` (probit, by
data augmentation). The error precision `P` has a Wishart prior when every
component is continuous; with mixed kinds it is diagonal, with independent
gamma priors on the continuous entries and ones for the binary entries; with
only binary components it is the identity. The leaf precision `Λ` is fixed
or has a Wishart prior (`sigma_mu_df`). The model works on the response in
its own units with an offset, as bartz does; nothing is rescaled.

A sweep draws the latent variables of the binary components, proposes a grow
or prune move for every tree and then accepts or rejects each in turn,
drawing its leaves from their Gaussian conditional, then draws `Λ` (if it
has a prior) and `P` (if it has one) from their conjugate conditionals.

# Arguments

- `outcome_types = :continuous`: `:continuous`, `:binary`, or a vector with
  one of them per column of `Y`. Binary columns hold exactly 0 or 1.
- `max_depth = 5`, `ntrees = 200`, `alpha = 0.95`, `beta = 2.0`,
  `min_leaf_n = 1`: the tree prior, as for [`FixedDepthSampler`](@ref)
  (bartz's `base` and `power`).
- `k = 2.0`, `tau_num = nothing`: the leaf prior standard deviation of
  component `j` is `tau_num[j] / (k sqrt(ntrees))`; `tau_num` defaults to half
  the range of a continuous component and 3 for a binary one.
- `sigma_mu_df = nothing`: with a number, `Λ` has a Wishart prior with
  `sigma_mu_df + K - 1` degrees of freedom whose marginal variances have
  harmonic mean the leaf prior variance above (which is also the initial
  value); otherwise `Λ` is fixed.
- `leaf_precision = nothing`: a fixed `K × K` leaf precision instead of the
  diagonal default (not with `sigma_mu_df`).
- `offset = nothing`: a number or one per component; by default the mean of a
  continuous component and `Φ⁻¹` of the proportion of ones (clamped to
  `[1/(n+1), n/(n+1)]`) of a binary one.
- `sigma_df = 3.0`, `sigma_scale = nothing`, `sigma_init = nothing`: the error
  precision prior has `sigma_df + K - 1` degrees of freedom (each marginal
  variance keeps `sigma_df`) and rate `diag(sigma_df s²)`, where `s²` is
  `sigma_scale²` or the variance of the component; its initial value is
  `diag(1 / s0²)` with `s0²` either `sigma_init²` or that variance.
- `error_precision = nothing`: a `K × K` initial error precision instead of
  `sigma_init`; `sample_error_precision = true`: with `false` it stays at its
  initial value.
- `missing = nothing`: entries of `Y` the chain ignores (bartz's `missing`),
  as a vector of `n` Booleans (`true` masks the whole row) or an `n × K`
  Boolean matrix (`true` masks one entry). A masked entry has zero error
  precision: it enters neither the leaf conditionals, nor the update of `P`
  (which counts the observed entries of each component), nor the default
  offset, `tau_num` and error scale (computed from the observed entries; a
  component with no observed entry has offset 0, one with fewer than two has
  `tau_num` 1 and variance 1). Its value in `Y` may be anything, `NaN`
  included. With a matrix mask `P` is diagonal even when every component is
  continuous (independent gamma priors as in the mixed case), since masking
  one entry of a correlated error is not the marginal model; a dense
  `error_precision` is then refused. A mask without a `true` entry is the
  same as `nothing`, bit for bit. The regression function is still
  predicted at a masked entry.
- `float_type = Float64` (or `Float32`), `refresh_every = 100`, `seed`,
  `rng`, `chain`, `cutpoints`: as for [`FixedDepthSampler`](@ref).
- `device = nothing`: `nothing` runs the row loops on the host. A
  KernelAbstractions backend runs them as kernels (package extension, loaded
  with `using KernelAbstractions`): `KernelAbstractions.CPU()`, or
  `Metal.MetalBackend()` on an Apple GPU with `float_type = Float32`. As for
  [`FixedDepthSampler`](@ref), every backend runs the same kernels with the
  same fixed order of the sums over rows, and the decisions, the latent
  variables of the binary components and the precision updates stay on the
  host, so a seed gives the same chain on every KernelAbstractions backend.
  The host loops sum the rows in another order, so for the same seed their
  chain differs from the device chain by rounding (in `Float64`, the same
  trees and leaves within about `1e-10` over a short run). A list of devices
  is not supported for this model.

- `weights = nothing`, `weight_convention = :precision`: known observation
  weights (backlog gap 7; the conventions of [`bart`](@ref); bartz's
  `error_scale` is `weight_convention = :sd_multiplier`). A vector gives one
  weight per row: row `i` has error precision `ω_i P`, with `ω_i = w_i` for
  `:precision` and `1 / w_i²` for `:sd_multiplier` (bartz's `error_scale` of
  shape `(n,)`). An `n × K` matrix gives one weight per entry (bartz's
  `error_scale` of shape `(k, n)`, transposed): row `i` has error precision
  `D_i P D_i` with `D_i = diag(√ω_i1, …, √ω_iK)`, so that the error of entry
  `(i, j)` has standard deviation `1 / √ω_ij` times that of `P⁻¹`. The leaf
  conditionals use the precision totals and the weighted residual sums (with
  a dense `P` and entry weights, `K × K` totals `Σ d_ia d_ib` and `Σ d_ia
  d_ib r_ib`, `d = √ω`); the update of `P` uses the weighted scatter
  `Σ (d_i ∘ r_i)(d_i ∘ r_i)'` (or `Σ ω_ij r_ij²` per diagonal entry) with
  the number of rows (or observed entries) as its count: precision weights,
  not frequency weights. On a binary component the weight scales the latent
  error, so that `P(y_ij = 1) = Φ(f_ij √ω_ij)` (bartz's probit with error
  scales); `predict` and `posterior_predictive` report the model at unit
  weight, `Φ(f)`. The default priors ignore the weights (bartz weights its
  default error scale). Unit weights give the unweighted chain bit for bit.

Not available: the decision-node minimum, sparsity, and a list of devices.

Advance the chain with [`sample!`](@ref); [`bart_multivariate`](@ref) runs
chains and keeps draws.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.0:0.05:1.95), 40, 1);

julia> Y = hcat(sin.(3 .* vec(X)), Float64.(vec(X) .> 1));

julia> s = MultivariateSampler(X, Y; outcome_types = [:continuous, :binary],
           max_depth = 3, ntrees = 10, seed = 1)
MultivariateSampler(40 observations, 1 predictors, 2 components [continuous, binary], 10 trees of maximum depth 3, 0 sweeps, Float64)

julia> size(sample!(s, 20).leaf)
(2, 15, 10)
```
"""
mutable struct MultivariateSampler{
        T <: AbstractFloat, B <: Unsigned, R <: AbstractRNG,
        I <: Unsigned,
    } <: _FDHeapSampler{T}
    const data::BARTData{T, B}        # bins and cutpoints (its response is unused)
    const kinds::Vector{Symbol}
    const priors::NamedTuple
    const max_depth::Int
    const min_leaf_n::Int
    const alpha::Float64
    const beta::Float64
    const ncuts::Vector{Int32}
    const p_split::Vector{T}
    const var::Matrix{Int32}
    const cut::Matrix{Int32}
    const growable::Matrix{Bool}
    const leaf::Array{T, 3}           # K x nnodes x ntrees
    const count::Matrix{Int32}
    const index::Matrix{I}           # n x ntrees
    const y::Matrix{T}               # K x n: response (binary as 0/1)
    const target::Matrix{T}          # K x n: response or latent
    const residual::Matrix{T}        # K x n: target - offset - forest
    const offset::Vector{T}
    const binary::Vector{Int}        # indices of the binary components
    # The missingness mask: `:none`, `:rows` or `:entries`, and the `K x n`
    # observed entries (`0 x 0` with `:none`).
    const mask_mode::Symbol
    const observed::Matrix{Bool}
    const rng::R
    const seed::UInt64
    const sample_error_precision::Bool
    const refresh_every::Int
    error_precision::Matrix{T}       # P
    leaf_precision::Matrix{T}        # Lambda
    logdet_prior::T                  # log det Lambda (from its stabilized factor)
    # Per-sweep and per-tree scratch.
    const moves::Vector{_FDMove{T}}
    const slot::Vector{Int32}
    const slot_nodes::Vector{Int32}
    const sums::Matrix{Float64}      # K x maxslots
    const slot_count::Vector{Int}
    const slot_valid::Matrix{Float64} # K x maxslots: precision totals (mask, weights)
    const slot_old::Matrix{T}        # K x maxslots
    const delta::Matrix{T}           # K x nnodes
    const newidx::Vector{Int32}
    const stack::Vector{Int32}
    const acc::Matrix{Float64}       # K x maxslots
    const mf::Array{T, 3}             # K x K x 3
    const chol::Array{T, 3}           # K x K x 3
    const scratch::_MVScratch{T}
    nsweeps::Int
    grow_proposed::Int
    grow_accepted::Int
    prune_proposed::Int
    prune_accepted::Int
    # Backlog gap 7: known observation weights, one per row (bartz's
    # `error_scale` of shape `(n,)` is `weight_convention = :sd_multiplier`):
    # as supplied (or `nothing`), their convention, and the precisions
    # `omega` (empty without weights or when every precision is one).
    # Decision 0021 item 5a: or one per entry (an `n x K` matrix).
    const weights::Union{Nothing, Vector{T}, Matrix{T}}
    const weight_convention::Symbol
    const precision::Vector{T}
    # Decision 0021 item 5a. How the weights enter: `:none`, `:rows` (one
    # precision per row, `precision`), `:entries` (one per entry with a
    # diagonal `P`, `entry_precision`, `K x n`) or `:het` (one per entry with
    # a dense `P`, `entry_invsd` = `d`, `K x n`, zero at masked entries, and
    # the `K x K` slot totals `het_sums` and `het_valid`).
    const weight_mode::Symbol
    const entry_precision::Matrix{T}
    const entry_invsd::Matrix{T}
    const het_sums::Array{Float64, 3}     # K x K x maxslots: sum d_a d_b r_b
    const het_valid::Array{Float64, 3}    # K x K x maxslots: sum d_a d_b
    const hetbuf::Array{T, 3}             # K x K x 9: C, R and L of left, right, node
    const hetvec::Matrix{T}              # K x 4: the scores and a solve
    # The standard deviation of the latent error of every entry of a binary
    # component under weights (`K x n`, `0 x 0` without weights).
    const latent_sd::Matrix{Float64}
    # The row loops: `nothing` (host) or a device engine of the
    # KernelAbstractions extension.
    const engine::Any
end

ncomponents(s::MultivariateSampler) = length(s.kinds)
_mv_weighted(s::MultivariateSampler) = !isempty(s.precision)

function Base.show(io::IO, s::MultivariateSampler{T}) where {T}
    n, p = size(s.data.bins)
    print(
        io, "MultivariateSampler(", n, " observations, ", p, " predictors, ",
        ncomponents(s), " components [", join(s.kinds, ", "), "], ", size(s.cut, 2),
        " trees of maximum depth ", s.max_depth, ", ", s.nsweeps, " sweeps, ", T
    )
    s.engine === nothing || print(io, ", ", _mv_engine_name(s.engine))
    print(io, ")")
    return nothing
end

# ─── Device engines (decision 0021 item 5a) ─────────────────────────────────
# The KernelAbstractions extension adds a method of `_mv_engine` for its
# backends and the methods of the engine functions below for its engine.

abstract type _MVEngine end

_mv_engine_name(::Nothing) = "host"
function _mv_engine_name end
function _mv_dev_pass! end
function _mv_dev_finish! end
function _mv_dev_refresh! end
function _mv_dev_upload! end
function _mv_dev_index end
function _mv_dev_forest_draws end

function _mv_engine(device, s)
    device === nothing && return nothing
    device isa _FDDeviceList && throw(
        NotImplementedError(
            "device", repr(device),
            "nothing or a single KernelAbstractions backend (the rows of the multivariate " *
                "model are not split across a list of devices)"
        )
    )
    throw(
        ArgumentError(
            "device = $(repr(device)) is not supported: pass nothing for the " *
                "host loops, or a KernelAbstractions backend with KernelAbstractions loaded " *
                "(for example `using KernelAbstractions` and `device = KernelAbstractions.CPU()`, " *
                "or `using Metal` and `device = Metal.MetalBackend()` with float_type = Float32)"
        )
    )
end

function MultivariateSampler(
        X::AbstractMatrix, Y; outcome_types = :continuous,
        max_depth = 5, ntrees = 200, k = 2.0, alpha = 0.95, beta = 2.0, min_leaf_n = 1,
        tau_num = nothing, sigma_mu_df = nothing, leaf_precision = nothing, offset = nothing,
        sigma_df = 3.0, sigma_scale = nothing, sigma_init = nothing, error_precision = nothing,
        sample_error_precision = true, float_type = Float64, refresh_every = 100,
        seed = nothing, rng = nothing, cutpoints = nothing, chain::Integer = 1,
        missing = nothing, weights = nothing, weight_convention = :precision, device = nothing
    )
    data, Yt, kinds, mask = _mv_data(X, Y, outcome_types, float_type, cutpoints, missing)
    realized_seed = _resolve_seed(seed, rng)
    m = _check_integer("ntrees", ntrees; min = 1)
    priors = _mv_priors(
        Yt, kinds; ntrees = m, k = k, tau_num = tau_num,
        sigma_mu_df = sigma_mu_df, offset = offset, sigma_df = sigma_df,
        sigma_scale = sigma_scale, sigma_init = sigma_init, leaf_precision = leaf_precision,
        error_precision = error_precision, mask = mask
    )
    return _mv_sampler(
        data, Yt, kinds, priors; mask = mask, max_depth = max_depth, ntrees = m,
        alpha = alpha, beta = beta, min_leaf_n = min_leaf_n,
        sample_error_precision = sample_error_precision, refresh_every = refresh_every,
        seed = realized_seed, chain = chain, weights = weights,
        weight_convention = weight_convention, device = device
    )
end

function _mv_data(X, Y, outcome_types, float_type, cutpoints, missing = nothing)
    X isa AbstractMatrix || throw(
        ArgumentError(
            "X must be a matrix (rows are observations), got $(typeof(X))"
        )
    )
    n = size(X, 1)
    Y isa AbstractMatrix || throw(
        ArgumentError(
            "Y must be a matrix with one column per outcome component, got $(typeof(Y))"
        )
    )
    K = size(Y, 2)
    K >= 1 || throw(ArgumentError("Y must have at least one column, got size $(size(Y))"))
    kinds = _mv_outcome_kinds(outcome_types, K)
    mask = _mv_mask(missing, n, K)
    Yt = _mv_response(Y, kinds, n, mask === nothing ? nothing : mask[2])
    # The package's binning; the response slot of BARTData is a placeholder.
    data = BARTData(
        X, zeros(n); float_type = float_type, cutpoints = cutpoints,
        response_transform = ResponseTransform(0.0, 1.0)
    )
    return data, Yt, kinds, mask
end

function _mv_sampler(
        data::BARTData{T, B}, Yt::Matrix{Float64}, kinds::Vector{Symbol},
        priors::NamedTuple; max_depth, ntrees::Int, alpha, beta, min_leaf_n,
        sample_error_precision, refresh_every, seed::UInt64, chain::Integer,
        mask = nothing, weights = nothing, weight_convention = :precision,
        device = nothing
    ) where {T, B}
    D = _fd_check_depth(max_depth)
    a = _check_open_unit("alpha", alpha)
    b = _check_nonnegative("beta", beta)
    nmin = _check_integer("min_leaf_n", min_leaf_n; min = 1)
    sample_error_precision isa Bool || throw(
        ArgumentError(
            "sample_error_precision must be true or false, got $(repr(sample_error_precision))"
        )
    )
    refresh = _check_integer("refresh_every", refresh_every; min = 1)
    K, n = size(Yt)
    convention = _check_weight_convention(weight_convention)
    raw = weights === nothing ? nothing : _mv_check_weights(T, weights, n, K)
    weighting = _mv_weighting(T, raw, convention, kinds, priors.error_mode, mask, K, n)
    precision = weighting.precision
    m = ntrees
    ninternal = _fd_ninternal(D)
    nnodes = _fd_nnodes(D)
    maxslots = 1 << D
    ncuts = Int32[length(c) for c in data.cutpoints]
    p_split = T[d < D ? T(a) / T(1 + d)^T(b) : zero(T) for d in 0:D]
    I = _fd_index_type(D)
    count = zeros(Int32, nnodes, m)
    count[1, :] .= n
    growable = zeros(Bool, ninternal, m)
    root_growable = D > 0 && any(>(0), ncuts)
    ninternal > 0 && (growable[1, :] .= root_growable)
    binary = findall(kinds .=== :binary)
    y = T.(Yt)
    offset = T.(priors.offset)
    mask_mode, observed = mask === nothing ? (:none, Matrix{Bool}(undef, 0, 0)) : mask
    if mask_mode !== :none
        # bartz `sanitize_y`: a masked entry holds the offset (and a masked
        # binary entry a label that is never used).
        for i in 1:n, j in 1:K
            observed[j, i] || (y[j, i] = j in binary ? zero(T) : offset[j])
        end
    end
    target = copy(y)
    for j in binary, i in 1:n
        target[j, i] = offset[j]    # bartz: the latent starts at the offset
    end
    residual = target .- offset
    zero_move = _FDMove{T}(
        false, false, 0, 0, 0, 0, false, false, false, false, zero(T),
        zero(T)
    )
    scratch = _MVScratch{T}(K)
    Lambda = T.(priors.leaf_precision)
    s = MultivariateSampler{T, B, Xoshiro, I}(
        data, kinds, priors, D, nmin,
        Float64(a), Float64(b), ncuts, p_split, zeros(Int32, ninternal, m),
        zeros(Int32, ninternal, m), growable, zeros(T, K, nnodes, m), count,
        fill(one(I), n, m), y, target, residual, offset, binary, mask_mode, observed,
        _chain_rng(seed, chain),
        seed, sample_error_precision && priors.error_mode !== :fixed, refresh,
        T.(priors.error_precision), Lambda, zero(T), fill(zero_move, m), zeros(Int32, nnodes),
        zeros(Int32, maxslots), zeros(Float64, K, maxslots), zeros(Int, maxslots),
        zeros(Float64, K, maxslots), zeros(T, K, maxslots), zeros(T, K, nnodes), Int32.(1:nnodes), Int32[],
        zeros(Float64, K, maxslots), zeros(T, K, K, 3), zeros(T, K, K, 3), scratch, 0, 0, 0,
        0, 0, raw, weights === nothing ? :none : convention, precision, weighting.mode,
        weighting.entry_precision, weighting.entry_invsd,
        weighting.mode === :het ? zeros(Float64, K, K, maxslots) : zeros(Float64, 0, 0, 0),
        weighting.mode === :het ? zeros(Float64, K, K, maxslots) : zeros(Float64, 0, 0, 0),
        zeros(T, K, K, 9), zeros(T, K, 4), weighting.latent_sd, nothing
    )
    _mv_update_logdet_prior!(s)
    device === nothing && return s
    return _mv_with_engine(s, _mv_engine(device, s))
end

# A copy of the sampler `s` (in its initial state) with the device engine `e`.
function _mv_with_engine(s::MultivariateSampler{T, B, R, I}, e) where {T, B, R, I}
    fields = [getfield(s, name) for name in fieldnames(MultivariateSampler)]
    fields[end] = e
    return MultivariateSampler{T, B, R, I}(fields...)
end

#     _mv_check_weights(T, weights, n, K) -> Vector{T} or Matrix{T}
#
# Known observation weights: a vector of `n` (one per row) or an `n x K`
# matrix (one per entry), every one positive and finite.
function _mv_check_weights(::Type{T}, weights, n::Int, K::Int) where {T}
    weights isa AbstractMatrix || return _check_precision_weights(T, weights, n)
    eltype(weights) <: Real || all(v -> v isa Real, weights) || throw(
        ArgumentError(
            "weights must hold positive numbers, got element type $(eltype(weights))"
        )
    )
    size(weights) == (n, K) || throw(
        ArgumentError(
            "weights must be a vector with one element per row of Y ($n) or a matrix the size " *
                "of Y ($n x $K), got size $(size(weights))"
        )
    )
    w = Matrix{T}(undef, n, K)
    for j in 1:K, i in 1:n
        value = T(weights[i, j])
        (value > 0 && isfinite(value)) || throw(
            ArgumentError(
                "weights must be positive and finite, got $(repr(weights[i, j])) at ($i, $j)"
            )
        )
        w[i, j] = value
    end
    return w
end

#     _mv_weighting(T, raw, convention, kinds, error_mode, mask, K, n)
#
# How the weights enter the sampler (see the fields of `MultivariateSampler`):
# the mode, the row precisions (`:rows`), the entry precisions (`:entries`,
# diagonal `P`), the reciprocal error scales `d` (`:het`, dense `P`, zero at
# masked entries) and the latent standard deviations of the binary entries.
# Precisions that are all one are the model without weights, bit for bit.
function _mv_weighting(
        ::Type{T}, raw, convention::Symbol, kinds::Vector{Symbol},
        error_mode::Symbol, mask, K::Int, n::Int
    ) where {T}
    precision = T[]
    none = (;
        mode = :none, precision, entry_precision = Matrix{T}(undef, 0, 0),
        entry_invsd = Matrix{T}(undef, 0, 0), latent_sd = Matrix{Float64}(undef, 0, 0),
    )
    raw === nothing && return none
    sd = convention === :sd_multiplier
    if raw isa Vector
        _precision_weights!(precision, raw, convention)
        all(isone, precision) && (empty!(precision); return none)
        mode = :rows
        entry_precision = Matrix{T}(undef, 0, 0)
        entry_invsd = Matrix{T}(undef, 0, 0)
    else
        omega = Matrix{T}(undef, K, n)
        for i in 1:n, j in 1:K
            w = raw[i, j]
            omega[j, i] = sd ? inv(w * w) : w
            (omega[j, i] > 0 && isfinite(omega[j, i])) || throw(
                ArgumentError(
                    "the weights must give positive finite precisions, got $w at ($i, $j) with " *
                        "weight_convention = $(repr(convention))"
                )
            )
        end
        all(isone, omega) && return none
        observed = mask === nothing ? nothing : mask[2]
        if error_mode === :dense
            mode = :het
            entry_precision = Matrix{T}(undef, 0, 0)
            # bartz `compute_scale_related_attrs`: `inv_sdev_scale = 1 /
            # error_scale`, zeroed at masked entries.
            entry_invsd = Matrix{T}(undef, K, n)
            for i in 1:n, j in 1:K
                w = raw[i, j]
                d = sd ? inv(w) : sqrt(w)
                entry_invsd[j, i] = (observed === nothing || observed[j, i]) ? d : zero(T)
            end
        else
            mode = :entries
            entry_precision = omega
            entry_invsd = Matrix{T}(undef, 0, 0)
        end
    end
    latent_sd = Matrix{Float64}(undef, 0, 0)
    if any(k -> k === :binary, kinds)
        latent_sd = ones(K, n)
        for i in 1:n, j in 1:K
            kinds[j] === :binary || continue
            w = Float64(raw isa Vector ? raw[i] : raw[i, j])
            latent_sd[j, i] = sd ? w : inv(sqrt(w))
        end
    end
    return (; mode, precision, entry_precision, entry_invsd, latent_sd)
end

function _mv_update_logdet_prior!(s::MultivariateSampler{T}) where {T}
    K = ncomponents(s)
    L = zeros(T, K, K)
    _mv_chol_gersh!(L, s.leaf_precision, s.scratch.work)
    s.logdet_prior = _mv_logdet_from_chol(L)
    return s
end

# ─── Rows ───────────────────────────────────────────────────────────────────

# Apply the decision on tree `prev` (if `prev > 0`) to the residuals and its
# leaf indices, route the rows of tree `cur` through its proposed grow, and
# sum the residual vectors by slot. Returns the row count of `count_node`.
function _mv_pass!(
        s::MultivariateSampler{T}, prev::Int, cur::Int,
        move::_FDMove, nslots::Int, count_node::Int
    ) where {T}
    bins = s.data.bins
    residual = s.residual
    index = s.index
    delta = s.delta
    newidx = s.newidx
    slot = s.slot
    acc = s.acc
    K = size(residual, 1)
    fill!(view(acc, :, 1:nslots), 0.0)
    grow = move.grow
    u = move.node
    v = Int(move.var)
    c = move.cut
    left = 2u
    count = 0
    s.weight_mode === :het && return _mv_pass_het!(s, prev, cur, move, nslots, count_node)
    if s.mask_mode !== :none || s.weight_mode !== :none
        return _mv_pass_masked!(s, prev, cur, move, nslots, count_node)
    end
    @inbounds for i in axes(residual, 2)
        if prev > 0
            b = Int(index[i, prev])
            for j in 1:K
                residual[j, i] += delta[j, b]
            end
            index[i, prev] = newidx[b]
        end
        b = Int(index[i, cur])
        if grow && b == u
            b = left + (bins[i, v] >= c)
            index[i, cur] = b
        end
        k = slot[b]
        for j in 1:K
            acc[j, k] += residual[j, i]
        end
        count += b == count_node
    end
    copyto!(view(s.sums, :, 1:nslots), view(acc, :, 1:nslots))
    return count
end

# `_mv_pass!` with a missingness mask or observation weights: the sums and
# the precision totals by slot are over the observed entries only, each
# entry weighted by its row's precision `omega_i` (one without weights)
# (bartz `sum_resid` of `resid * prec_scale` with the precision scale zero at
# masked entries, and `compute_prec_trees`).
function _mv_pass_masked!(
        s::MultivariateSampler{T}, prev::Int, cur::Int,
        move::_FDMove, nslots::Int, count_node::Int
    ) where {T}
    bins = s.data.bins
    residual = s.residual
    observed = s.observed
    index = s.index
    delta = s.delta
    newidx = s.newidx
    slot = s.slot
    acc = s.acc
    valid = s.slot_valid
    masked = s.mask_mode !== :none
    weighted = _mv_weighted(s)
    omega = s.precision
    entryw = s.weight_mode === :entries
    omega_entry = s.entry_precision
    K = size(residual, 1)
    fill!(view(acc, :, 1:nslots), 0.0)
    fill!(view(valid, :, 1:nslots), 0.0)
    grow = move.grow
    u = move.node
    v = Int(move.var)
    c = move.cut
    left = 2u
    count = 0
    @inbounds for i in axes(residual, 2)
        if prev > 0
            b = Int(index[i, prev])
            for j in 1:K
                residual[j, i] += delta[j, b]
            end
            index[i, prev] = newidx[b]
        end
        b = Int(index[i, cur])
        if grow && b == u
            b = left + (bins[i, v] >= c)
            index[i, cur] = b
        end
        k = slot[b]
        if entryw
            # One precision per entry (decision 0021 item 5a), `P` diagonal.
            for j in 1:K
                if !masked || observed[j, i]
                    w = omega_entry[j, i]
                    acc[j, k] += Float64(w * residual[j, i])
                    valid[j, k] += Float64(w)
                end
            end
        elseif weighted
            w = omega[i]
            for j in 1:K
                if !masked || observed[j, i]
                    acc[j, k] += Float64(w * residual[j, i])
                    valid[j, k] += Float64(w)
                end
            end
        else
            for j in 1:K
                if observed[j, i]
                    acc[j, k] += residual[j, i]
                    valid[j, k] += 1
                end
            end
        end
        count += b == count_node
    end
    copyto!(view(s.sums, :, 1:nslots), view(acc, :, 1:nslots))
    return count
end

# `_mv_pass!` with one weight per entry and a dense error precision
# (decision 0021 item 5a): the `K x K` totals `sum d_ia d_ib r_ib` and
# `sum d_ia d_ib` by slot (bartz `sum_resid` of `resid * prec_scale` with
# `prec_scale = outer(inv_sdev_scale, inv_sdev_scale)`, and
# `compute_prec_trees`); `d` is zero at masked entries.
function _mv_pass_het!(
        s::MultivariateSampler{T}, prev::Int, cur::Int,
        move::_FDMove, nslots::Int, count_node::Int
    ) where {T}
    bins = s.data.bins
    residual = s.residual
    index = s.index
    delta = s.delta
    newidx = s.newidx
    slot = s.slot
    d = s.entry_invsd
    R = s.het_sums
    C = s.het_valid
    K = size(residual, 1)
    fill!(view(R, :, :, 1:nslots), 0.0)
    fill!(view(C, :, :, 1:nslots), 0.0)
    grow = move.grow
    u = move.node
    v = Int(move.var)
    c = move.cut
    left = 2u
    count = 0
    @inbounds for i in axes(residual, 2)
        if prev > 0
            b = Int(index[i, prev])
            for j in 1:K
                residual[j, i] += delta[j, b]
            end
            index[i, prev] = newidx[b]
        end
        b = Int(index[i, cur])
        if grow && b == u
            b = left + (bins[i, v] >= c)
            index[i, cur] = b
        end
        k = slot[b]
        for bb in 1:K, a in 1:K
            w = d[a, i] * d[bb, i]
            R[a, bb, k] += Float64(w * residual[bb, i])
            C[a, bb, k] += Float64(w)
        end
        count += b == count_node
    end
    return count
end

function _mv_finish!(s::MultivariateSampler, prev::Int)
    residual = s.residual
    K = size(residual, 1)
    @inbounds for i in axes(residual, 2)
        b = Int(s.index[i, prev])
        for j in 1:K
            residual[j, i] += s.delta[j, b]
        end
        s.index[i, prev] = s.newidx[b]
    end
    return nothing
end

# Recompute the residuals from the targets and the trees.
function _mv_refresh!(s::MultivariateSampler{T}) where {T}
    K = ncomponents(s)
    f = zeros(T, K)
    @inbounds for i in axes(s.residual, 2)
        fill!(f, zero(T))
        for t in axes(s.index, 2)
            b = Int(s.index[i, t])
            for j in 1:K
                f[j] += s.leaf[j, b, t]
            end
        end
        for j in 1:K
            s.residual[j, i] = s.target[j, i] - s.offset[j] - f[j]
        end
    end
    return nothing
end

# ─── Decision and leaves ────────────────────────────────────────────────────

function _mv_decide!(
        s::MultivariateSampler{T}, t::Int, move::_FDMove{T},
        nslots::Int, count_left::Int
    ) where {T}
    rng = s.rng
    P = s.error_precision
    Lambda = s.leaf_precision
    K = ncomponents(s)
    u = move.node
    leaf = view(s.leaf, :, :, t)
    count = view(s.count, :, t)
    sums = s.sums
    slot_count = s.slot_count
    slot_old = s.slot_old
    masked = s.mask_mode !== :none || s.weight_mode !== :none
    entries = s.mask_mode === :entries || s.weight_mode === :entries
    het = s.weight_mode === :het
    valid = s.slot_valid
    # Counts, old values and partial-residual sums of the leaves of the grown
    # tree (bartz `resid_tree += prec_tree * prev_leaf_tree`; with a mask the
    # precision counts are the observed entries).
    for kslot in 1:nslots
        node = Int(s.slot_nodes[kslot])
        nb, oldnode = _mv_node_count_old(s, t, move, node, count_left)
        slot_count[kslot] = nb
        for j in 1:K
            old = leaf[j, oldnode]
            slot_old[j, kslot] = old
            het && continue
            nbj = masked ? valid[j, kslot] : nb
            sums[j, kslot] = Float64(T(sums[j, kslot]) + T(nbj) * old)
        end
        if het
            # `R[a, b] += C[a, b] old[b]` (bartz `prec_tree * prev_leaf_tree`
            # with the `K x K` precision totals).
            for b in 1:K, a in 1:K
                s.het_sums[a, b, kslot] = Float64(
                    T(s.het_sums[a, b, kslot]) +
                        T(s.het_valid[a, b, kslot]) * slot_old[b, kslot]
                )
            end
        end
    end
    mf = s.mf
    chol = s.chol
    scratch = s.scratch
    acc = false
    if move.allowed && het
        kl = Int(s.slot[2u])
        kr = Int(s.slot[2u + 1])
        nl, nr = slot_count[kl], slot_count[kr]
        if nl >= s.min_leaf_n && nr >= s.min_leaf_n
            hb = s.hetbuf
            for b in 1:K, a in 1:K
                hb[a, b, 1] = T(s.het_valid[a, b, kl])
                hb[a, b, 2] = T(s.het_valid[a, b, kr])
                hb[a, b, 3] = hb[a, b, 1] + hb[a, b, 2]
                hb[a, b, 4] = T(s.het_sums[a, b, kl])
                hb[a, b, 5] = T(s.het_sums[a, b, kr])
                hb[a, b, 6] = hb[a, b, 4] + hb[a, b, 5]
            end
            hv = s.hetvec
            llk = _mv_het_log_likelihood_ratio(
                (view(hb, :, :, 4), view(hb, :, :, 5), view(hb, :, :, 6)),
                (view(hb, :, :, 1), view(hb, :, :, 2), view(hb, :, :, 3)), P, Lambda,
                s.logdet_prior, (view(hb, :, :, 7), view(hb, :, :, 8), view(hb, :, :, 9)),
                (view(hv, :, 1), view(hv, :, 2), view(hv, :, 3)), view(hv, :, 4), scratch
            )
            log_ratio = move.log_trans_prior + llk
            log_ratio = move.grow ? log_ratio : -log_ratio
            acc = move.logu <= log_ratio
        end
        if move.grow
            s.grow_proposed += 1
            s.grow_accepted += acc
        else
            s.prune_proposed += 1
            s.prune_accepted += acc
        end
    elseif move.allowed
        kl = Int(s.slot[2u])
        kr = Int(s.slot[2u + 1])
        nl, nr = slot_count[kl], slot_count[kr]
        if nl >= s.min_leaf_n && nr >= s.min_leaf_n
            sl = T[T(sums[j, kl]) for j in 1:K]
            sr = T[T(sums[j, kr]) for j in 1:K]
            st = sl .+ sr
            lds = if entries
                cl = valid[:, kl]
                cr = valid[:, kr]
                counts3 = (cl, cr, cl .+ cr)
                ntuple(Val(3)) do q
                    _mv_leaf_terms!(
                        view(mf, :, :, q), view(chol, :, :, q), counts3[q], P,
                        Lambda, scratch
                    )
                end
            else
                vl, vr = masked ? (valid[1, kl], valid[1, kr]) : (nl, nr)
                ntuple(Val(3)) do q
                    _mv_leaf_terms!(
                        view(mf, :, :, q), view(chol, :, :, q),
                        (vl, vr, vl + vr)[q], P, Lambda, scratch
                    )
                end
            end
            llk = _mv_log_likelihood_ratio(
                (sl, sr, st), lds,
                (view(mf, :, :, 1), view(mf, :, :, 2), view(mf, :, :, 3)), P, s.logdet_prior
            )
            log_ratio = move.log_trans_prior + llk
            log_ratio = move.grow ? log_ratio : -log_ratio
            acc = move.logu <= log_ratio
        end
        if move.grow
            s.grow_proposed += 1
            s.grow_accepted += acc
        else
            s.prune_proposed += 1
            s.prune_accepted += acc
        end
    end
    to_prune = u > 0 && (acc ⊻ move.grow)
    # New leaves of the final tree, in slot order; a pruned pair draws once.
    svec = scratch.v
    z = zeros(T, K)
    mf1 = view(mf, :, :, 1)
    L1 = view(chol, :, :, 1)
    for kslot in 1:nslots
        node = Int(s.slot_nodes[kslot])
        if het
            # One weight per entry, dense `P` (decision 0021 item 5a).
            if to_prune && (node >> 1) == u
                if node == 2u
                    kr = Int(s.slot[2u + 1])
                    _mv_draw_leaf_het!(view(leaf, :, u), s, kslot, kr, z)
                    count[u] = slot_count[kslot] + slot_count[kr]
                end
                s.newidx[node] = u
            else
                _mv_draw_leaf_het!(view(leaf, :, node), s, kslot, 0, z)
                count[node] = slot_count[kslot]
                s.newidx[node] = node
            end
        elseif to_prune && (node >> 1) == u
            if node == 2u
                kr = Int(s.slot[2u + 1])
                ntot = slot_count[kslot] + slot_count[kr]
                for j in 1:K
                    svec[j] = T(sums[j, kslot]) + T(sums[j, kr])
                end
                nprec = !masked ? ntot : entries ? valid[:, kslot] .+ valid[:, kr] :
                    valid[1, kslot] + valid[1, kr]
                _mv_draw_leaf!(
                    view(leaf, :, u), rng, svec, nprec, P, Lambda, mf1, L1, z,
                    scratch
                )
                count[u] = ntot
            end
            s.newidx[node] = u
        else
            for j in 1:K
                svec[j] = T(sums[j, kslot])
            end
            nprec = !masked ? slot_count[kslot] : entries ? valid[:, kslot] :
                valid[1, kslot]
            _mv_draw_leaf!(
                view(leaf, :, node), rng, svec, nprec, P, Lambda, mf1, L1, z,
                scratch
            )
            count[node] = slot_count[kslot]
            s.newidx[node] = node
        end
    end
    for kslot in 1:nslots
        node = Int(s.slot_nodes[kslot])
        final = Int(s.newidx[node])
        for j in 1:K
            s.delta[j, node] = slot_old[j, kslot] - leaf[j, final]
        end
    end
    ninternal = _fd_ninternal(s.max_depth)
    if u > 0 && acc
        if move.grow
            s.var[u, t] = move.var
            s.cut[u, t] = move.cut
            s.growable[u, t] = false
            if 2u <= ninternal
                s.growable[2u, t] = move.affluent_left
                s.growable[2u + 1, t] = move.affluent_right
            end
        else
            s.cut[u, t] = 0
            s.growable[u, t] = true
            if 2u <= ninternal
                s.growable[2u, t] = false
                s.growable[2u + 1, t] = false
            end
        end
    end
    return nothing
end

# The row count of `node` in the grown version of tree `t` and the node whose
# current leaf value it carries (the split leaf for the children of a grow).
@inline function _mv_node_count_old(
        s::MultivariateSampler, t::Int,
        move::_FDMove, node::Int, count_left::Int
    )
    u = move.node
    if move.grow && (node >> 1) == u && u > 0
        total = Int(s.count[u, t])
        return (node == 2u ? count_left : total - count_left), u
    end
    return Int(s.count[node, t]), node
end

# The draw of a leaf from the `K x K` totals of slot `k1` (plus those of `k2`
# for a pruned pair, `k2 > 0`), with one weight per entry and a dense `P`.
function _mv_draw_leaf_het!(
        out::AbstractVector{T}, s::MultivariateSampler{T}, k1::Int,
        k2::Int, z::Vector{T}
    ) where {T}
    hb = s.hetbuf
    K = length(out)
    C = view(hb, :, :, 1)
    R = view(hb, :, :, 4)
    for b in 1:K, a in 1:K
        C[a, b] = T(s.het_valid[a, b, k1])
        R[a, b] = T(s.het_sums[a, b, k1])
        if k2 > 0
            C[a, b] += T(s.het_valid[a, b, k2])
            R[a, b] += T(s.het_sums[a, b, k2])
        end
    end
    L = view(hb, :, :, 7)
    _mv_het_leaf_terms!(L, C, s.error_precision, s.leaf_precision, s.scratch)
    bvec = view(s.hetvec, :, 1)
    _mv_het_score!(bvec, s.error_precision, R)
    for j in eachindex(z)
        z[j] = randn(s.rng, T)
    end
    _mv_het_leaf_value!(out, L, bvec, z)
    return out
end

function _mv_draw_leaf!(
        out::AbstractVector{T}, rng::AbstractRNG, svec::AbstractVector{T},
        count::Union{Real, AbstractVector{<:Real}}, P, Lambda, mf, L, z::Vector{T},
        scratch
    ) where {T}
    _mv_leaf_terms!(mf, L, count, P, Lambda, scratch)
    for j in eachindex(z)
        z[j] = randn(rng, T)
    end
    _mv_leaf_value!(out, mf, L, svec, z)
    return out
end

# ─── The other conditionals ─────────────────────────────────────────────────

# The latent variables of the binary components: N(f, 1) truncated to the
# side of zero given by the label, with f the offset plus the forest (bartz
# `step_z`; the error precision of a binary component is one).
function _mv_step_latent!(s::MultivariateSampler{T}) where {T}
    isempty(s.binary) && return nothing
    masked = s.mask_mode !== :none
    scaled = !isempty(s.latent_sd)
    for i in axes(s.target, 2), j in s.binary
        # A masked entry is dropped from the likelihood, so its latent is
        # never used; it keeps its value (bartz draws one and ignores it).
        masked && !s.observed[j, i] && continue
        f = Float64(s.target[j, i]) - Float64(s.residual[j, i])
        if scaled && s.latent_sd[j, i] != 1
            # With weights the latent error has standard deviation `sd`
            # (decision 0021 item 5a; bartz `step_z` with `error_scale`):
            # the standardized latent `N(f / sd, 1)` truncated by the label,
            # rescaled.
            sd = s.latent_sd[j, i]
            z = sd * _draw_probit_latent(s.rng, s.y[j, i] != 0, f / sd)
        else
            z = _draw_probit_latent(s.rng, s.y[j, i] != 0, f)
        end
        s.target[j, i] = T(z)
        s.residual[j, i] = T(z - f)
    end
    return nothing
end

# The leaves of the forest: their number and the sum of their outer
# products (bartz `leaf_scatter`), in Float64.
function _mv_leaf_scatter(s::MultivariateSampler)
    K = ncomponents(s)
    ninternal = _fd_ninternal(s.max_depth)
    S = zeros(K, K)
    total = 0
    for t in axes(s.cut, 2), node in 1:_fd_nnodes(s.max_depth)
        (node == 1 || s.cut[node >> 1, t] != 0) || continue
        (node <= ninternal && s.cut[node, t] != 0) && continue
        total += 1
        for b in 1:K, a in 1:K
            S[a, b] += Float64(s.leaf[a, node, t]) * Float64(s.leaf[b, node, t])
        end
    end
    return total, S
end

# Lambda | leaves ~ Wishart(df + leaves, (rate + scatter)^-1) (bartz
# `step_leaf_prior_cov_inv`).
function _mv_step_leaf_precision!(s::MultivariateSampler{T}) where {T}
    s.priors.leaf_df === nothing && return nothing
    total, S = _mv_leaf_scatter(s)
    W = _mv_rand_wishart(s.rng, s.priors.leaf_df + total, s.priors.leaf_rate + S)
    s.leaf_precision .= T.(W)
    _mv_update_logdet_prior!(s)
    return nothing
end

# P | residuals: Wishart(df + n, (rate + R R')^-1) with every component
# continuous; independent gammas `Gamma(marginal_df / 2 + n / 2, rate_jj / 2 +
# ss_j / 2)` for the continuous entries with mixed kinds, ones for the binary
# ones (bartz `step_error_cov_inv`).
function _mv_step_error_precision!(s::MultivariateSampler{T}) where {T}
    s.sample_error_precision || return nothing
    K = ncomponents(s)
    n = size(s.residual, 2)
    priors = s.priors
    masked = s.mask_mode !== :none
    if priors.error_mode === :dense
        # With a mask the error precision is dense only for whole-row masking:
        # the observed rows and their number (bartz `_step_error_cov_inv_mv`).
        S = zeros(K, K)
        nobs = 0
        weighted = _mv_weighted(s)
        het = s.weight_mode === :het
        @inbounds for i in 1:n
            masked && !s.observed[1, i] && continue
            nobs += 1
            if het
                # One weight per entry (decision 0021 item 5a): the scatter of
                # `d_i ∘ r_i` (bartz `_step_error_cov_inv_mv` with
                # `inv_sdev_scale`).
                for b in 1:K
                    rb = Float64(s.entry_invsd[b, i]) * Float64(s.residual[b, i])
                    for a in 1:K
                        S[a, b] += Float64(s.entry_invsd[a, i]) * Float64(s.residual[a, i]) * rb
                    end
                end
                continue
            end
            # With weights the scatter is `sum omega_i r_i r_i'` and the
            # degrees of freedom still count rows (precision weights).
            w = weighted ? Float64(s.precision[i]) : 1.0
            for b in 1:K
                rb = weighted ? w * Float64(s.residual[b, i]) : Float64(s.residual[b, i])
                for a in 1:K
                    S[a, b] += Float64(s.residual[a, i]) * rb
                end
            end
        end
        W = _mv_rand_wishart(s.rng, priors.error_df + nobs, priors.error_rate + S)
        s.error_precision .= T.(W)
    else
        for j in 1:K
            j in s.binary && continue
            ss = 0.0
            nobs = 0
            for i in 1:n
                masked && !s.observed[j, i] && continue
                nobs += 1
                ss += s.weight_mode === :entries ?
                    Float64(s.entry_precision[j, i]) * abs2(Float64(s.residual[j, i])) :
                    _mv_weighted(s) ? Float64(s.precision[i]) * abs2(Float64(s.residual[j, i])) :
                    abs2(Float64(s.residual[j, i]))
            end
            # bartz `_step_error_cov_inv_diag`: the count of observed entries.
            shape = priors.error_marginal_df / 2 + nobs / 2
            rate = priors.error_rate[j, j] / 2 + ss / 2
            prec = _rand_gamma(s.rng, shape) / rate
            (isfinite(prec) && prec > 0) || throw(
                NumericalStateError(
                    "error precision draw is not a positive finite number: $prec"
                )
            )
            s.error_precision[j, j] = T(prec)
        end
    end
    return nothing
end

# ─── Sweeps ─────────────────────────────────────────────────────────────────

function _mv_sweep!(s::MultivariateSampler{T}) where {T}
    _mv_step_latent!(s)
    e = s.engine
    # With a device, the residuals and targets live on it during the sweep;
    # the host copies are current between sweeps (the latent draws, or a
    # caller's change followed by `_mv_refresh!`) and are sent to it.
    e === nothing || _mv_dev_upload!(e, s)
    m = size(s.cut, 2)
    for t in 1:m
        s.moves[t] = _fd_propose(s.rng, s, t)
    end
    prev = 0
    for t in 1:m
        move = s.moves[t]
        nslots = _fd_slots!(s, t, move)
        count_node = move.grow ? 2 * move.node : 0
        count_left = e === nothing ? _mv_pass!(s, prev, t, move, nslots, count_node) :
            _mv_dev_pass!(e, s, prev, t, move, nslots, count_node)
        _mv_decide!(s, t, move, nslots, count_left)
        prev = t
    end
    e === nothing ? _mv_finish!(s, prev) : _mv_dev_finish!(e, s, prev)
    s.nsweeps += 1
    if s.nsweeps % s.refresh_every == 0
        e === nothing ? _mv_refresh!(s) : _mv_dev_refresh!(e, s)
    end
    _mv_step_leaf_precision!(s)
    _mv_step_error_precision!(s)
    return nothing
end

function sample!(s::MultivariateSampler, nsweeps)
    count = _check_integer("nsweeps", nsweeps; min = 0)
    for _ in 1:count
        _mv_sweep!(s)
    end
    return s
end

# The offset plus the forest at the training rows, `K x n`, on the latent
# scale of the binary components.
function _mv_forest_train(s::MultivariateSampler)
    return s.target .- s.residual
end

function tree_depths(s::MultivariateSampler)
    ninternal = _fd_ninternal(s.max_depth)
    return [
        maximum(
            (_fd_depth(node) + 1 for node in 1:ninternal if s.cut[node, t] != 0);
            init = 0
        ) for t in axes(s.cut, 2)
    ]
end

# The leaf index of every row and tree, `n x ntrees` (from the device, if any).
_mv_leaf_index(s::MultivariateSampler) = s.engine === nothing ? s.index :
    _mv_dev_index(s.engine)

# Recompute leaf indices, counts and the forest from the trees and compare
# them with the cached ones (tests); returns the largest residual error.
function _mv_check(s::MultivariateSampler{T}) where {T}
    bins = s.data.bins
    index = _mv_leaf_index(s)
    n = size(s.residual, 2)
    ninternal = _fd_ninternal(s.max_depth)
    K = ncomponents(s)
    for t in axes(s.cut, 2)
        counts = zeros(Int, _fd_nnodes(s.max_depth))
        for i in 1:n
            node = 1
            while node <= ninternal && s.cut[node, t] != 0
                node = 2node + (bins[i, s.var[node, t]] >= s.cut[node, t])
            end
            Int(index[i, t]) == node || error(
                "tree $t row $i: cached leaf " *
                    "$(Int(index[i, t])), routed $node"
            )
            counts[node] += 1
        end
        for node in eachindex(counts)
            leafnode = (node == 1 || s.cut[node >> 1, t] != 0) &&
                !(node <= ninternal && s.cut[node, t] != 0)
            leafnode || continue
            counts[node] == s.count[node, t] ||
                error(
                "tree $t node $node: cached count $(s.count[node, t]), routed " *
                    "$(counts[node])"
            )
        end
    end
    worst = 0.0
    for i in 1:n, j in 1:K
        f = Float64(s.offset[j])
        for t in axes(s.cut, 2)
            f += Float64(s.leaf[j, index[i, t], t])
        end
        worst = max(worst, abs(Float64(s.target[j, i]) - f - Float64(s.residual[j, i])))
    end
    return worst
end

# ─── Fits ───────────────────────────────────────────────────────────────────

"""
    MultivariateFit

What [`bart_multivariate`](@ref) returns: the retained draws of the
fixed-depth model with vector leaves ([`MultivariateSampler`](@ref)).

- `data`: the binned training predictors ([`BARTData`](@ref); its response
  slot is unused), `outcome_types`, `max_depth`, `priors` (the realized
  offset, leaf and error precision priors).
- `var`, `cut`: the trees of every draw in heap layout, `(2^max_depth - 1,
  ntrees, ndraws)`; `leaf`: `(K, 2^(max_depth + 1) - 1, ntrees, ndraws)`, in
  the units of the response (latent scale for a binary component, without the
  offset). Draw `d` is draw `(d - 1) % nsave + 1` of chain
  `(d - 1) ÷ nsave + 1`.
- `error_precision`, `leaf_precision`: the draws of `P` and `Λ`,
  `(K, K, nsave, nchains)`.
- `seed`, `nsave`, `nburn`, `nthin`, `nchains`, and the move counts
  `grow_accepted`, `grow_proposed`, `prune_accepted`, `prune_proposed`
  summed over chains.
- `missing`: the mask of the response (`true` masked) as given to
  [`bart_multivariate`](@ref), a vector of `n` or an `n × K` matrix, or
  `nothing` when no entry was masked.
- `weights`, `weight_convention`: the observation weights as supplied (a
  vector of `n` or an `n × K` matrix) and their convention, or `nothing`
  and `:none`.
- `device`: `"host"`, or the name of the KernelAbstractions backend that
  ran the row loops.

Use `predict(fit, X)`, `fitted(fit)`, [`error_covariance`](@ref) and
[`leaf_covariance`](@ref).

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.0:0.05:1.95), 40, 1);

julia> Y = hcat(vec(X), vec(X) .^ 2);

julia> fit = bart_multivariate(X, Y; max_depth = 2, ntrees = 5, nburn = 5, nsave = 10,
           seed = 3)
MultivariateFit(10 draws x 1 chains, 2 components [continuous, continuous], 5 trees of maximum depth 2, Float64)

julia> size(fit.error_precision)
(2, 2, 10, 1)
```
"""
struct MultivariateFit{T <: AbstractFloat, B <: Unsigned}
    data::BARTData{T, B}
    outcome_types::Vector{Symbol}
    max_depth::Int
    priors::NamedTuple
    var::Array{Int32, 3}
    cut::Array{Int32, 3}
    leaf::Array{T, 4}
    error_precision::Array{T, 4}
    leaf_precision::Array{T, 4}
    seed::UInt64
    nsave::Int
    nburn::Int
    nthin::Int
    nchains::Int
    grow_accepted::Int
    grow_proposed::Int
    prune_accepted::Int
    prune_proposed::Int
    missing::Union{Nothing, Vector{Bool}, Matrix{Bool}}
    # Backlog gap 7 (fit format 5): the observation weights as supplied and
    # their convention, or `nothing` and `:none`; one per entry (an `n x K`
    # matrix) from fit format 11 (decision 0021 item 5a).
    weights::Union{Nothing, Vector{T}, Matrix{T}}
    weight_convention::Symbol
    # Fit format 11 (decision 0021 item 5a): the engine of the row loops.
    device::String
end

# The mask as the caller gives it (`true` masked): a vector of `n` for whole
# rows, an `n x K` matrix for entries, `nothing` without a masked entry.
function _mv_mask_record(mask)
    mask === nothing && return nothing
    mode, observed = mask
    mode === :rows && return Bool[!observed[1, i] for i in axes(observed, 2)]
    return Bool[!observed[j, i] for i in axes(observed, 2), j in axes(observed, 1)]
end

function Base.show(io::IO, fit::MultivariateFit{T}) where {T}
    print(
        io, "MultivariateFit(", fit.nsave, " draws x ", fit.nchains, " chains, ",
        length(fit.outcome_types), " components [", join(fit.outcome_types, ", "), "], ",
        size(fit.cut, 2), " trees of maximum depth ", fit.max_depth, ", ", T, ")"
    )
    return nothing
end

const _MV_SAMPLER_KEYWORDS = (
    :outcome_types, :max_depth, :ntrees, :k, :alpha, :beta,
    :min_leaf_n, :tau_num, :sigma_mu_df, :leaf_precision, :offset, :sigma_df, :sigma_scale,
    :sigma_init, :error_precision, :sample_error_precision, :refresh_every, :missing,
    :weights, :weight_convention, :device,
)

"""
    bart_multivariate(X, Y; nburn = 1000, nsave = 1000, nthin = 1, nchains = 1,
                       kwargs...) -> MultivariateFit

Fit the fixed-depth model with vector leaves of
[`MultivariateSampler`](@ref), whose keywords are accepted
(`outcome_types`, `max_depth = 5`, the priors, `float_type`, `cutpoints`,
`seed`, `rng`, `device`, `weights`). Each chain runs `nburn` sweeps that
are discarded and then keeps `nsave` draws, one every `nthin` sweeps. Chain
`c` uses the random stream of `(seed, c)`; with more than one thread and
`device = nothing` the chains run in parallel, with the same draws (with a
device they run one after another). Without `seed` or `rng` the run is
unseeded and the seed it drew is recorded in the fit.

The defaults of the priors are those of bartz's `Bart` (offset, leaf scale
from the range, error prior from the variance of each component); the
decision-node minimum of bartz's interface (10 rows) is not part of this
model, and the cutpoints are the package's grid. `missing` masks entries of
`Y` (see [`MultivariateSampler`](@ref)); the fit predicts the regression
function at the masked entries like at any other.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.0:0.025:1.975), 80, 1);

julia> Y = hcat(ifelse.(vec(X) .< 1, -1.0, 1.0), Float64.(vec(X) .> 1));

julia> fit = bart_multivariate(X, Y; outcome_types = [:continuous, :binary],
           max_depth = 2, ntrees = 20, nburn = 200, nsave = 200, seed = 11);

julia> f = predict(fit, [0.5; 1.5;;]);   # 2 x 2: rows of Xnew, components

julia> f[1, 1] < -0.8 && f[2, 1] > 0.8 && f[1, 2] < 0.2 && f[2, 2] > 0.8
true

julia> Ymiss = copy(Y); Ymiss[1:10, 1] .= NaN;   # unobserved entries

julia> masked = bart_multivariate(X, Ymiss; outcome_types = [:continuous, :binary],
           missing = isnan.(Ymiss), max_depth = 2, ntrees = 20, nburn = 200, nsave = 200,
           seed = 11);

julia> masked.priors.error_mode, fitted(masked)[1, 1] < -0.5
(:diagonal, true)
```
"""
function bart_multivariate(
        X::AbstractMatrix, Y; nburn = 1000, nsave = 1000, nthin = 1,
        nchains = 1, seed = nothing, rng = nothing, float_type = Float64, cutpoints = nothing,
        kwargs...
    )
    for key in keys(kwargs)
        key in _MV_SAMPLER_KEYWORDS || throw(
            ArgumentError(
                "unsupported keyword $key = $(repr(kwargs[key])) for bart_multivariate; " *
                    "supported: nburn, nsave, nthin, nchains, seed, rng, float_type, cutpoints, " *
                    join(_MV_SAMPLER_KEYWORDS, ", ")
            )
        )
    end
    draws = _check_integer("nsave", nsave; min = 1)
    warmup = _check_integer("nburn", nburn; min = 0)
    step = _check_integer("nthin", nthin; min = 1)
    chains = _check_integer("nchains", nchains; min = 1)
    options = (;
        outcome_types = :continuous, max_depth = 5, ntrees = 200, k = 2.0,
        alpha = 0.95, beta = 2.0, min_leaf_n = 1, tau_num = nothing, sigma_mu_df = nothing,
        leaf_precision = nothing, offset = nothing, sigma_df = 3.0, sigma_scale = nothing,
        sigma_init = nothing, error_precision = nothing, sample_error_precision = true,
        refresh_every = 100, missing = nothing, weights = nothing,
        weight_convention = :precision, device = nothing, kwargs...,
    )
    data, Yt, kinds, mask = _mv_data(
        X, Y, options.outcome_types, float_type, cutpoints,
        options.missing
    )
    realized_seed = _resolve_seed(seed, rng)
    m = _check_integer("ntrees", options.ntrees; min = 1)
    priors = _mv_priors(
        Yt, kinds; ntrees = m, k = options.k, tau_num = options.tau_num,
        sigma_mu_df = options.sigma_mu_df, offset = options.offset,
        sigma_df = options.sigma_df, sigma_scale = options.sigma_scale,
        sigma_init = options.sigma_init, leaf_precision = options.leaf_precision,
        error_precision = options.error_precision, mask = mask
    )
    samplers = [
        _mv_sampler(
            data, Yt, kinds, priors; mask = mask, max_depth = options.max_depth,
            ntrees = m, alpha = options.alpha, beta = options.beta,
            min_leaf_n = options.min_leaf_n,
            sample_error_precision = options.sample_error_precision,
            refresh_every = options.refresh_every, seed = realized_seed, chain = c,
            weights = options.weights, weight_convention = options.weight_convention,
            device = options.device
        )
            for c in 1:chains
    ]
    first = samplers[1]
    T = eltype(data.y)
    D = first.max_depth
    K = length(kinds)
    var = zeros(Int32, _fd_ninternal(D), m, draws * chains)
    cut = zeros(Int32, _fd_ninternal(D), m, draws * chains)
    leaf = zeros(T, K, _fd_nnodes(D), m, draws * chains)
    error_precision = zeros(T, K, K, draws, chains)
    leaf_precision = zeros(T, K, K, draws, chains)
    run_chain = function (c)
        s = samplers[c]
        sample!(s, warmup)
        for d in 1:draws
            sample!(s, step)
            slot = (c - 1) * draws + d
            var[:, :, slot] .= s.var
            cut[:, :, slot] .= s.cut
            leaf[:, :, :, slot] .= s.leaf
            error_precision[:, :, d, c] .= s.error_precision
            leaf_precision[:, :, d, c] .= s.leaf_precision
        end
        return nothing
    end
    if options.device === nothing && chains > 1 && Threads.nthreads() > 1
        tasks = [Threads.@spawn run_chain(c) for c in 1:chains]
        for task in tasks
            try
                fetch(task)
            catch err
                err isa TaskFailedException ? throw(err.task.exception) : rethrow()
            end
        end
    else
        foreach(run_chain, 1:chains)
    end
    return MultivariateFit{T, eltype(data.bins)}(
        data, kinds, D, priors, var, cut,
        leaf, error_precision, leaf_precision, realized_seed, draws, warmup, step, chains,
        sum(s.grow_accepted for s in samplers), sum(s.grow_proposed for s in samplers),
        sum(s.prune_accepted for s in samplers), sum(s.prune_proposed for s in samplers),
        _mv_mask_record(mask), first.weights, first.weight_convention,
        _mv_engine_name(first.engine)
    )
end

# The offset plus the forest of every draw at the rows of `bins`,
# `K x nrows x ndraws`, summed over trees in tree order in `T`; with a device,
# by a kernel that makes the same sums in the same order.
function _mv_forest_draws(device, fit::MultivariateFit, bins::AbstractMatrix)
    device === nothing && return _mv_forest_draws(fit, bins)
    device isa _FDDeviceList && throw(
        NotImplementedError(
            "device", repr(device),
            "nothing or a single KernelAbstractions backend"
        )
    )
    _fd_is_backend(device) || _mv_engine(device, nothing)
    return _mv_dev_forest_draws(device, fit, bins)
end

function _mv_forest_draws(fit::MultivariateFit{T}, bins::AbstractMatrix) where {T}
    K = length(fit.outcome_types)
    nrows = size(bins, 1)
    ndraws = size(fit.leaf, 4)
    ninternal = _fd_ninternal(fit.max_depth)
    offset = T.(fit.priors.offset)
    out = Array{T, 3}(undef, K, nrows, ndraws)
    for d in 1:ndraws, i in 1:nrows
        for j in 1:K
            out[j, i, d] = zero(T)
        end
        for t in axes(fit.cut, 2)
            node = 1
            while node <= ninternal && fit.cut[node, t, d] != 0
                node = 2node + (bins[i, fit.var[node, t, d]] >= fit.cut[node, t, d])
            end
            for j in 1:K
                out[j, i, d] += fit.leaf[j, node, t, d]
            end
        end
        for j in 1:K
            out[j, i, d] += offset[j]
        end
    end
    return out
end

"""
    predict(fit::MultivariateFit, Xnew; draws = false, scale = :response,
            device = nothing)

The regression function of a multivariate fixed-depth fit at the rows of
`Xnew`: an `nrows × K` matrix of posterior means, or with `draws = true` an
array `(nsave, nchains, nrows, K)` of draws. With `scale = :response` a
binary component gives the probability `Φ(f)` of a one (at unit weight, if
the fit had weights) and a continuous component its mean; with
`scale = :latent` every component gives the offset plus the forest, `f`.
With `device` a KernelAbstractions backend (package extension) the sums over
trees run as a kernel on it, in the order of the host, so every draw equals
the host's bit for bit.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.0:0.05:1.95), 40, 1);

julia> fit = bart_multivariate(X, hcat(vec(X), -vec(X)); max_depth = 2, ntrees = 5,
           nburn = 5, nsave = 10, seed = 3);

julia> size(predict(fit, X)), size(predict(fit, X; draws = true))
((40, 2), (10, 1, 40, 2))
```
"""
function predict(
        fit::MultivariateFit, Xnew; draws::Bool = false,
        scale::Symbol = :response, device = nothing
    )
    T = eltype(fit.leaf)
    Xnew isa AbstractMatrix || throw(
        ArgumentError(
            "Xnew must be a matrix with the $(size(fit.data.bins, 2)) columns of X, got " *
                "$(typeof(Xnew))"
        )
    )
    scale in (:response, :latent) || throw(
        ArgumentError(
            "scale must be :response or :latent, got $(repr(scale))"
        )
    )
    values = _mv_forest_draws(device, fit, bin_predictors(fit.data, Xnew))
    K, nrows, ndraws = size(values)
    response(j, x) = scale === :response && fit.outcome_types[j] === :binary ?
        T(_normal_cdf(Float64(x))) : x
    if draws
        out = Array{T, 4}(undef, fit.nsave, fit.nchains, nrows, K)
        for j in 1:K, i in 1:nrows, c in 1:fit.nchains, d in 1:fit.nsave
            out[d, c, i, j] = response(j, values[j, i, (c - 1) * fit.nsave + d])
        end
        return out
    end
    return [
        T(sum(Float64(response(j, values[j, i, d])) for d in 1:ndraws) / ndraws)
            for i in 1:nrows, j in 1:K
    ]
end

"""
    fitted(fit::MultivariateFit; scale = :response, device = nothing) -> Matrix

The posterior mean of the regression function at the training rows of a
[`MultivariateFit`](@ref), `n × K`: `predict` on the training design (with
`device`, its sums over trees on that KernelAbstractions backend).

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.0:0.05:1.95), 40, 1);

julia> fit = bart_multivariate(X, hcat(vec(X), -vec(X)); max_depth = 2, ntrees = 5,
           nburn = 5, nsave = 5, seed = 3);

julia> size(fitted(fit))
(40, 2)
```
"""
function fitted(fit::MultivariateFit; scale::Symbol = :response, device = nothing)
    X = fit.data.bins
    # Route the training bins directly.
    scale in (:response, :latent) || throw(
        ArgumentError(
            "scale must be :response or :latent, got $(repr(scale))"
        )
    )
    values = _mv_forest_draws(device, fit, X)
    T = eltype(values)
    K, n, ndraws = size(values)
    response(j, x) = scale === :response && fit.outcome_types[j] === :binary ?
        _normal_cdf(Float64(x)) : Float64(x)
    return [
        T(sum(response(j, values[j, i, d]) for d in 1:ndraws) / ndraws)
            for i in 1:n, j in 1:K
    ]
end

"""
    error_covariance(fit::MultivariateFit) -> Array

The draws of the error covariance `P⁻¹` of a [`MultivariateFit`](@ref),
`(K, K, nsave, nchains)`. A binary component has latent error variance one
and, with mixed kinds, no covariance with the others (bartz's model).

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.0:0.05:1.95), 40, 1);

julia> fit = bart_multivariate(X, hcat(vec(X), -vec(X)); max_depth = 2, ntrees = 5,
           nburn = 5, nsave = 4, seed = 3);

julia> size(error_covariance(fit))
(2, 2, 4, 1)
```
"""
error_covariance(fit::MultivariateFit) = _mv_invert_draws(fit.error_precision)

"""
    leaf_covariance(fit::MultivariateFit) -> Array

The draws of the leaf prior covariance `Λ⁻¹` of a
[`MultivariateFit`](@ref), `(K, K, nsave, nchains)`; constant
unless the fit had `sigma_mu_df`.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.0:0.05:1.95), 40, 1);

julia> fit = bart_multivariate(X, hcat(vec(X), -vec(X)); max_depth = 2, ntrees = 5,
           nburn = 5, nsave = 4, sigma_mu_df = 4.0, seed = 3);

julia> size(leaf_covariance(fit))
(2, 2, 4, 1)
```
"""
leaf_covariance(fit::MultivariateFit) = _mv_invert_draws(fit.leaf_precision)

function _mv_invert_draws(A::Array{T, 4}) where {T}
    out = similar(A)
    for c in axes(A, 4), d in axes(A, 3)
        out[:, :, d, c] .= T.(inv(Symmetric(Float64.(A[:, :, d, c]))))
    end
    return out
end

"""
    posterior_predictive(fit::MultivariateFit, Xnew; rng = Random.default_rng())

Draws of new outcome vectors at the rows of `Xnew`, of size
`(nsave, nchains, nrows, K)` like `predict(fit, Xnew; draws = true)`. For
each retained draw of the offset plus the forest `f` and of the error
precision `P`, one target `t = f(x) + e` with `e ~ N_K(0, P⁻¹)` is drawn per
row; a continuous component reports `t` and a binary component `1{t > 0}`,
its latent variable thresholded, so the components of a row are drawn
jointly from the model. The `K` standard normal variates `z` of a row are
taken from `rng` row by row, then draw by draw, then chain by chain, and
`e = U⁻¹ z` with `U'U = P` the Cholesky factor (an error at unit weight, if
the fit had weights). The call is unseeded unless `rng` is given.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees, Random

julia> X = reshape(collect(0.0:0.05:1.95), 40, 1);

julia> fit = bart_multivariate(X, hcat(vec(X), Float64.(vec(X) .> 1));
           outcome_types = [:continuous, :binary], max_depth = 2, ntrees = 5, nburn = 5,
           nsave = 10, seed = 3);

julia> draws = posterior_predictive(fit, X[1:3, :]; rng = Xoshiro(1));

julia> size(draws), all(in((0.0, 1.0)), draws[:, :, :, 2])
((10, 1, 3, 2), true)
```
"""
function posterior_predictive(fit::MultivariateFit, Xnew; rng::AbstractRNG = default_rng())
    T = eltype(fit.leaf)
    Xnew isa AbstractMatrix || throw(
        ArgumentError(
            "Xnew must be a matrix with the $(size(fit.data.bins, 2)) columns of X, got " *
                "$(typeof(Xnew))"
        )
    )
    values = _mv_forest_draws(fit, bin_predictors(fit.data, Xnew))
    K, nrows, _ = size(values)
    binary = fit.outcome_types .=== :binary
    out = Array{T, 4}(undef, fit.nsave, fit.nchains, nrows, K)
    z = zeros(K)
    for c in 1:fit.nchains, d in 1:fit.nsave
        U = cholesky(Symmetric(Float64.(fit.error_precision[:, :, d, c]))).U
        slot = (c - 1) * fit.nsave + d
        for i in 1:nrows
            for j in 1:K
                z[j] = randn(rng)
            end
            e = U \ z
            for j in 1:K
                t = Float64(values[j, i, slot]) + e[j]
                out[d, c, i, j] = binary[j] ? T(t > 0) : T(t)
            end
        end
    end
    return out
end
