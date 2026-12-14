# StochTree 0.4.5's additive random effects in the StochTree profile.
#
# PORTED FILE. Translated from
#
#   StochTree, https://github.com/StochasticTree/stochtree
#   tag v0.4.5, commit 1c289728d3410b6c97f2991a9c8e3a4b6ae3325b
#   files src/random_effects.cpp (MultivariateRegressionRandomEffectsModel,
#   RandomEffectsTracker::ResetFromSample and RootReset,
#   RandomEffectsContainer::AddSample and Predict),
#   include/stochtree/random_effects.h (AddCurrentPredictionToResidual,
#   SubtractNewPredictionFromResidual, PredictInplace),
#   include/stochtree/category_tracker.h (the order of the groups and of the
#   observations in each), include/stochtree/normal_sampler.h
#   (MultivariateNormalSampler::SampleEigen), include/stochtree/ig_sampler.h,
#   and R/bart.R (the defaults and the place of the update in a sweep)
#   Copyright (c) 2023-2025 stochtree authors, MIT License
#
# The engine evaluates the model's dense algebra with Eigen 3.4.1 (MPL-2.0),
# whose headers were read for what they compute and not translated; the
# order of operations below was confirmed bit for bit against
# test/reference/stochtree/m7/rfx-kernels.cpp, which compiles the engine's
# own expressions against those headers. The upstream notice is reproduced
# in THIRD_PARTY_NOTICES.md and the provenance record is
# design note provenance/stochtree-random-effects-port.

"""
    StochTreeRandomEffects(groups, basis; working_mean = nothing, group_mean = nothing,
                           working_cov = 1.0, group_cov = 1.0, shape = 1.0, scale = 1.0,
                           fused = Sys.ARCH === :aarch64)

The additive random-effects term of StochTree 0.4.5 (`bart(rfx_group_ids_train
= groups, rfx_basis_train = basis)`) and its state: the redundantly
parameterized model `r_i = x_i' diag(alpha) xi_g(i) + e_i` with working
parameter `alpha ~ N(alpha0, Sigma_alpha)`, group parameters
`xi_g ~ N(xi0_g, Sigma_xi)` and independent inverse-gamma priors on the
diagonal of `Sigma_xi`; the random effect of group `g` is `alpha .* xi_g`.

`groups` holds one label per observation (any sortable values); the groups
are numbered in the order of their sorted labels, as R's `factor` and the
engine's category tracker do. `basis` has one row per observation and one or
two columns (a vector is one column; `bart()`'s `"intercept_only"` model is a
basis of ones). The defaults are `bart()`'s: `alpha0 = 0`, `xi0_g = alpha0`,
`Sigma_alpha = Sigma_xi = I`, shape and scale 1; `working_cov` and
`group_cov` are the diagonal values. `fused` says whether the engine's Eigen
fuses its packet multiply-add (64-bit ARM), which matters with two columns.

Fields read by the sampler: `alpha`, `xi`, `sigma_xi` (diagonal), the
tracker's current predictions `prediction`, and the starting values.

The profile has no level translation and no scale move:
[`bart_random_effects`](@ref BayesianAdditiveRegressionTrees.bart_random_effects)
and [`bart_composite`](@ref BayesianAdditiveRegressionTrees.bart_composite)
move the forest's level and the random effects together along their shared
ridge, and rescale the working parameter, the group parameters and the
variance components along the direction that leaves every group effect
unchanged, at every sweep, but this term reproduces the engine's draws,
which those moves would change.
"""
mutable struct StochTreeRandomEffects
    const basis::Matrix{Float64}
    const group::Vector{Int}
    const members::Vector{Vector{Int}}
    const labels::Vector{Any}
    const alpha::Vector{Float64}
    const xi::Matrix{Float64}
    const working_cov::Matrix{Float64}
    const group_cov::Matrix{Float64}
    const alpha_init::Vector{Float64}
    const xi_init::Matrix{Float64}
    const working_cov_init::Matrix{Float64}
    const group_cov_init::Matrix{Float64}
    const shape::Float64
    const scale::Float64
    const prediction::Vector{Float64}
    const fused::Bool
    # The model's own normal sampler: Marsaglia's polar method with a cached
    # second variate that lives as long as the model (the whole run).
    has_cached::Bool
    cached::Float64
end

function StochTreeRandomEffects(
        groups::AbstractVector, basis;
        working_mean = nothing, group_mean = nothing, working_cov::Real = 1.0,
        group_cov::Real = 1.0, shape::Real = 1.0, scale::Real = 1.0,
        fused::Bool = Sys.ARCH === :aarch64
    )
    B = basis isa AbstractVector ? reshape(collect(Float64, basis), :, 1) :
        collect(Float64, basis)
    n, k = size(B)
    length(groups) == n || throw(
        ArgumentError(
            "groups has $(length(groups)) labels for a basis of $n rows"
        )
    )
    1 <= k <= 2 || throw(
        ArgumentError(
            "the profile's random effects cover one or two basis columns, got $k"
        )
    )
    all(isfinite, B) || throw(ArgumentError("the random-effects basis must be finite"))
    any(ismissing, groups) && throw(ArgumentError("the group labels must not be missing"))
    labels = sort!(unique(collect(groups)))
    G = length(labels)
    G >= 2 || throw(
        ArgumentError(
            "the engine requires at least two random-effect groups, got $G"
        )
    )
    number = Dict{Any, Int}(label => g for (g, label) in enumerate(labels))
    group = Int[number[label] for label in groups]
    members = [Int[] for _ in 1:G]
    for i in 1:n
        push!(members[group[i]], i)
    end
    alpha0 = working_mean === nothing ? zeros(k) :
        (
            working_mean isa Real ? fill(Float64(working_mean), k) :
            collect(Float64, working_mean)
        )
    length(alpha0) == k || throw(ArgumentError("working_mean must have $k entries"))
    xi0 = group_mean === nothing ? repeat(alpha0, 1, G) :
        (
            group_mean isa Real ? fill(Float64(group_mean), k, G) :
            collect(Float64, group_mean)
        )
    size(xi0) == (k, G) || throw(ArgumentError("group_mean must be $k x $G"))
    (working_cov > 0 && group_cov > 0 && shape > 0 && scale > 0) || throw(
        ArgumentError(
            "the prior covariances, shape and scale must be positive"
        )
    )
    eye(v) = [i == j ? Float64(v) : 0.0 for i in 1:k, j in 1:k]
    return StochTreeRandomEffects(
        B, group, members, labels, copy(alpha0), copy(xi0),
        eye(working_cov), eye(group_cov), alpha0, xi0, eye(working_cov), eye(group_cov),
        Float64(shape), Float64(scale), zeros(n), fused, false, 0.0
    )
end

num_groups(rfx::StochTreeRandomEffects) = size(rfx.xi, 2)
num_components(rfx::StochTreeRandomEffects) = size(rfx.xi, 1)

# ─── Eigen's arithmetic on the model's small dynamic matrices ───────────

"""
    stochtree_eigen_sum(f, n)

The sum of `f(1), ..., f(n)` in the order of Eigen's vectorized reduction of
a dynamic expression (`redux` over `cwiseProduct` or `dot`) with packets of
two doubles: two packet accumulators over blocks of four, combined, one more
packet if two elements remain, then the two lanes added, then the odd last
element. With `n == 1` it is `f(1)`.
"""
@inline function stochtree_eigen_sum(f::F, n::Integer) where {F}
    n >= 1 || return 0.0
    n == 1 && return f(1)
    aligned = (n ÷ 2) * 2
    aligned2 = (n ÷ 4) * 4
    a0, a1 = f(1), f(2)
    if aligned > 2
        b0, b1 = f(3), f(4)
        index = 4
        while index < aligned2
            a0 += f(index + 1)
            a1 += f(index + 2)
            b0 += f(index + 3)
            b1 += f(index + 4)
            index += 4
        end
        a0 += b0
        a1 += b1
        if aligned > aligned2
            a0 += f(aligned2 + 1)
            a1 += f(aligned2 + 2)
        end
    end
    total = a0 + a1
    for index in (aligned + 1):n
        total += f(index)
    end
    return total
end

# `(diag(d) * Xg' * Xg * diag(d)) / sigma2` for the rows `rows` of the basis.
# Eigen evaluates the inner product `(diag(d) * Xg') * Xg` coefficient by
# coefficient while `rows + 2k < 20` (EIGEN_GEMM_TO_COEFFBASED_THRESHOLD), each
# entry a `stochtree_eigen_sum` over the rows of the group; with one column
# its matrix product falls back to the same reduction at any size. With two
# columns and larger groups it runs its blocked kernel, which for a result of
# two rows accumulates each column in one packet with a multiply-add, row by
# row of the group; the profile reproduces that while the group has fewer
# than 48 rows, below which Eigen does not split the inner dimension into
# blocks.
function _rfx_gram(
        B::Matrix{Float64}, rows::Vector{Int}, d::AbstractVector{Float64},
        sigma2::Float64, fused::Bool
    )
    k = length(d)
    m = length(rows)
    out = Matrix{Float64}(undef, k, k)
    blocked = k > 1 && m + 2k >= 20
    blocked && m >= 48 && throw(
        ArgumentError(
            "a group of $m observations with a two-column random-effects basis: the engine's " *
                "Eigen then splits its matrix product into blocks whose sizes depend on the cache, " *
                "which the profile does not reproduce (groups of at most 47 observations are covered)"
        )
    )
    for j in 1:k, i in 1:k
        di = d[i]
        s = if blocked
            c = 0.0
            for l in 1:m
                c = _eigen_madd(fused, di * B[rows[l], i], B[rows[l], j], c)
            end
            c
        else
            stochtree_eigen_sum(l -> (di * B[rows[l], i]) * B[rows[l], j], m)
        end
        out[i, j] = (s * d[j]) / sigma2
    end
    return out
end

# `diag(d) * Xg' * yg / sigma2`.
function _rfx_cross(
        B::Matrix{Float64}, rows::Vector{Int}, d::AbstractVector{Float64},
        y::Vector{Float64}, sigma2::Float64
    )
    k = length(d)
    out = Vector{Float64}(undef, k)
    for i in 1:k
        di = d[i]
        out[i] = stochtree_eigen_sum(l -> (di * B[rows[l], i]) * y[rows[l]], length(rows)) /
            sigma2
    end
    return out
end

# A dense matrix times a vector, `V * b`: one packet of two rows accumulated
# column by column with a multiply-add for two rows, a product for one.
function _rfx_matvec(fused::Bool, V::Matrix{Float64}, b::Vector{Float64})
    k = length(b)
    k == 1 && return [0.0 + V[1, 1] * b[1]]
    out = Vector{Float64}(undef, k)
    for i in 1:k
        c = 0.0
        for j in 1:k
            c = _eigen_madd(fused, V[i, j], b[j], c)
        end
        out[i] = c
    end
    return out
end

# `SampleEigen`: the Cholesky factor of the lower triangle, standard normals in
# order from the model's own sampler, then `mean + L * z`.
function _rfx_normal_draw!(
        rfx::StochTreeRandomEffects, source::VariateSource,
        mean::Vector{Float64}, covariance::Matrix{Float64}
    )
    L = _eigen_llt_lower(covariance)
    k = length(mean)
    z = Float64[_rfx_standard_normal!(rfx, source) for _ in 1:k]
    out = Vector{Float64}(undef, k)
    for i in 1:k
        c = 0.0
        for j in 1:k
            c = _eigen_madd(rfx.fused, L[i, j], z[j], c)
        end
        out[i] = c + mean[i]
    end
    return out
end

# The model's normal sampler keeps its own cached variate; it shares the
# engine's generator with everything else.
function _rfx_standard_normal!(rfx::StochTreeRandomEffects, source::StochTreeGenerator)
    source.count += 1
    if rfx.has_cached
        rfx.has_cached = false
        return rfx.cached
    end
    first, second = stochtree_polar_pair(source.math, () -> _raw_uniform(source))
    rfx.has_cached = true
    rfx.cached = second
    return first
end
_rfx_standard_normal!(::StochTreeRandomEffects, source::VariateSource) =
    draw_standard_normal(source)

# ─── The model's conditionals (src/random_effects.cpp) ───────────────────

"""
    stochtree_rfx_group_posterior(rfx, residual, sigma2, g)

Mean and covariance of the conditional distribution of the group parameter
`xi_g`: `V * (diag(alpha) Xg' rg / sigma2)` and
`V = (Sigma_xi^-1 + diag(alpha) Xg' Xg diag(alpha) / sigma2)^-1`, in Eigen's
order of operations. `residual` is the partial residual with the random
effects added back.
"""
function stochtree_rfx_group_posterior(
        rfx::StochTreeRandomEffects,
        residual::Vector{Float64}, sigma2::Float64, g::Integer
    )
    rows = rfx.members[g]
    precision = _eigen_inverse(rfx.group_cov) .+ _rfx_gram(rfx.basis, rows, rfx.alpha, sigma2, rfx.fused)
    numerator = zeros(num_components(rfx)) .+
        _rfx_cross(rfx.basis, rows, rfx.alpha, residual, sigma2)
    V = _eigen_inverse(precision)
    return (_rfx_matvec(rfx.fused, V, numerator), V)
end

"""
    stochtree_rfx_working_posterior(rfx, residual, sigma2)

Mean and covariance of the conditional distribution of the working
parameter `alpha` given the group parameters: the precision
`Sigma_alpha^-1 + sum_g diag(xi_g) Xg' Xg diag(xi_g) / sigma2` and the
numerator `sum_g diag(xi_g) Xg' rg / sigma2`, accumulated over the groups in
order.
"""
function stochtree_rfx_working_posterior(
        rfx::StochTreeRandomEffects,
        residual::Vector{Float64}, sigma2::Float64
    )
    precision = _eigen_inverse(rfx.working_cov)
    numerator = zeros(num_components(rfx))
    for g in 1:num_groups(rfx)
        rows = rfx.members[g]
        d = view(rfx.xi, :, g)
        precision = precision .+ _rfx_gram(rfx.basis, rows, d, sigma2, rfx.fused)
        numerator = numerator .+ _rfx_cross(rfx.basis, rows, d, residual, sigma2)
    end
    V = _eigen_inverse(precision)
    return (_rfx_matvec(rfx.fused, V, numerator), V)
end

"""
    stochtree_rfx_variance_parameters(rfx, c)

Shape and scale of the inverse-gamma conditional of the `c`-th diagonal
entry of `Sigma_xi`: `shape + G` and `scale + sum_g xi[c, g]^2`, the sum
taken over the groups in order.
"""
function stochtree_rfx_variance_parameters(rfx::StochTreeRandomEffects, c::Integer)
    out = rfx.scale
    for g in 1:num_groups(rfx)
        out += rfx.xi[c, g] * rfx.xi[c, g]
    end
    return (rfx.shape + num_groups(rfx), out)
end

# The tracker's prediction of observation i: `x_i' * diag(alpha) * xi_g`. The
# row times the diagonal matrix is a matrix-vector product written into a
# zeroed result (`0 + x * alpha`, which turns a negative zero positive), then
# an inner product with the group's column.
@inline function _rfx_prediction(rfx::StochTreeRandomEffects, i::Integer)
    g = rfx.group[i]
    k = num_components(rfx)
    return stochtree_eigen_sum(c -> (0.0 + rfx.basis[i, c] * rfx.alpha[c]) * rfx.xi[c, g], k)
end

"""
    stochtree_rfx_sample!(rfx, residual, sigma2, source)

One update of the random effects as `SampleRandomEffects` makes it: the
current predictions are added back to the residual, then every group
parameter is drawn in group order, then the working parameter, then the
diagonal of `Sigma_xi`, and the new predictions are subtracted from the
residual and kept by the tracker. `sigma2` is the error variance the engine
passes (`bart()`'s current value, after the variance updates of the sweep).
"""
function stochtree_rfx_sample!(
        rfx::StochTreeRandomEffects, residual::Vector{Float64},
        sigma2::Float64, source::VariateSource
    )
    for i in eachindex(residual)
        residual[i] = residual[i] + rfx.prediction[i]
    end
    for g in 1:num_groups(rfx)
        mean, covariance = stochtree_rfx_group_posterior(rfx, residual, sigma2, g)
        rfx.xi[:, g] = _rfx_normal_draw!(rfx, source, mean, covariance)
    end
    mean, covariance = stochtree_rfx_working_posterior(rfx, residual, sigma2)
    rfx.alpha .= _rfx_normal_draw!(rfx, source, mean, covariance)
    for c in 1:num_components(rfx)
        shape, scale = stochtree_rfx_variance_parameters(rfx, c)
        rfx.group_cov[c, c] = stochtree_inverse_gamma(source, shape, scale)
    end
    for i in eachindex(residual)
        p = _rfx_prediction(rfx, i)
        residual[i] = residual[i] - p
        rfx.prediction[i] = p
    end
    return rfx
end

"""
    stochtree_rfx_root_reset!(rfx, residual)

`rootResetRandomEffectsModel` and `rootResetRandomEffectsTracker`, which
`bart()` applies before a chain without grow-from-root sweeps: the parameters
return to their starting values and each residual `r` becomes
`(r - 0) + p` with `p` the tracker's prediction, which is then zero.
"""
function stochtree_rfx_root_reset!(rfx::StochTreeRandomEffects, residual::Vector{Float64})
    rfx.alpha .= rfx.alpha_init
    rfx.xi .= rfx.xi_init
    rfx.working_cov .= rfx.working_cov_init
    rfx.group_cov .= rfx.group_cov_init
    for i in eachindex(residual)
        residual[i] = (residual[i] - 0.0) + rfx.prediction[i]
        rfx.prediction[i] = 0.0
    end
    return rfx
end

"""
    stochtree_rfx_warm_reset!(rfx, residual)

`resetRandomEffectsModel` and `resetRandomEffectsTracker` from the last
grow-from-root sample, which is the current state: the working covariance
returns to its starting value, and each residual `r` becomes `(r - p) + q`
with `p` the prediction recomputed from the state and `q` the tracker's.
"""
function stochtree_rfx_warm_reset!(rfx::StochTreeRandomEffects, residual::Vector{Float64})
    rfx.working_cov .= rfx.working_cov_init
    for i in eachindex(residual)
        p = _rfx_prediction(rfx, i)
        residual[i] = (residual[i] - p) + rfx.prediction[i]
        rfx.prediction[i] = p
    end
    return rfx
end

"""
    stochtree_rfx_stored_prediction(rfx)

The prediction of the current state as the engine's sample container makes
it for the returned fitted values: `beta = xi .* alpha` is stored, and the
prediction of observation `i` is `0 + x_i1 beta_1g + x_i2 beta_2g`, summed in
order.
"""
function stochtree_rfx_stored_prediction(rfx::StochTreeRandomEffects)
    n = length(rfx.prediction)
    out = Vector{Float64}(undef, n)
    for i in 1:n
        g = rfx.group[i]
        pred = 0.0
        for c in 1:num_components(rfx)
            pred += rfx.basis[i, c] * (rfx.xi[c, g] * rfx.alpha[c])
        end
        out[i] = pred
    end
    return out
end

"""
    stochtree_rfx_coefficients(rfx)

The random effects `beta = xi .* alpha` as the engine stores them, one
column per group.
"""
stochtree_rfx_coefficients(rfx::StochTreeRandomEffects) =
    [rfx.xi[c, g] * rfx.alpha[c] for c in 1:num_components(rfx), g in 1:num_groups(rfx)]
