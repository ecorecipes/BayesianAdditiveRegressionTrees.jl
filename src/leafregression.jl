# Leaf regression on a basis (milestone M7): BART whose leaves hold a vector
# of coefficients on a basis supplied by the caller, as in StochTree's
# `leaf_basis_train`.
#
# Written from the model, not from StochTree's code. The model is
#
#     y_i = sum_t w_i' beta_{t, l_t(x_i)} + e_i,  e_i ~ N(0, v),
#     beta_{t, l} ~ N(0, Sigma0) independently,
#
# with the package's tree prior, its grid of cutpoints and its calibrated
# scaled inverse chi-squared prior on v. Conditional on the other trees, tree
# t sees the partial residual r. Integrating the coefficients of a leaf with
# rows S out of N(r_S | W_S beta, v I) N(beta | 0, Sigma0) gives
#
#     log m(S) = -n_S/2 log(2 pi v) - r_S'r_S / (2 v)
#                - 1/2 log det(Sigma0) - 1/2 log det(P) + 1/2 b' P^-1 b,
#     P = Sigma0^-1 + W_S'W_S / v,  b = W_S'r_S / v,
#
# by the matrix determinant lemma and the Woodbury identity applied to the
# marginal N(r_S | 0, v I + W_S Sigma0 W_S'). The first two terms do not
# depend on the tree and cancel in every ratio the sampler forms; the rest is
# `_basis_log_marginal`. The conditional of the coefficients of a leaf is
# N(P^-1 b, P^-1). The structure update is the package's grow/prune
# Metropolis-Hastings step (proposals.jl): its proposal and prior ratios are
# used as they are and the likelihood ratio is formed from the expression
# above. Provenance: design note provenance/native-leaf-regression.

using LinearAlgebra: cholesky, Symmetric, logdet, I, ldiv!

"""
    BasisSampler(X, y, basis; kwargs...)

One chain of BART with leaf regression on a basis: each leaf of each tree
holds a vector of `d = size(basis, 2)` coefficients, and the forest predicts
`basis[i, :]' * sum_t beta_t(X[i, :])` for observation `i`. With a basis of
ones this is ordinary BART with constant leaves. The model is StochTree's leaf
regression (`leaf_basis_train`), with this package's tree prior, grid of
cutpoints and noise prior. A vector `basis` is one column.

The response is transformed as by [`bart`](@ref) (to the interval
`[-0.5, 0.5]`); the offset of that transform is a constant term outside the
basis, so the fitted mean is `offset + scale * basis[i, :]' * beta(x)` on the
transformed coefficients, and every coefficient reported in original units
is `scale` times the transformed one.

# Arguments

- `ntrees = 200`, `k = 2.0`, `nu = 3.0`, `calibration_q = 0.9`, `alpha = 0.95`,
  `beta = 2.0`, `min_leaf_n = 1`, `max_depth = nothing`, `sigest = nothing`:
  as for [`bart`](@ref). The default `sigest` is the residual standard
  deviation of the least-squares fit of `y` on `[X basis]` (see
  [`noise_scale_estimate`](@ref)).
- `leaf_covariance = nothing`: the prior covariance `Sigma0` of the
  coefficients of one leaf, a `d x d` positive definite matrix in the units of
  the response per unit of the basis. The default is `tau2 * I` with the
  package's leaf variance `tau2 = 0.25 / (k^2 * ntrees)` on the transformed
  scale, which suits basis columns of order one.
- `sample_sigma2 = true`: with `false` the noise variance stays at its
  initial value.
- `sample_leaf_scale = false`: with one basis column, `true` or an
  [`InverseGammaLeafScale`](@ref) gives the coefficient variance `τ²` an
  inverse-gamma prior and draws it at every sweep, after the noise variance,
  from its conditional given every leaf coefficient. Its default scale makes
  the prior's harmonic mean the initial `leaf_covariance`; a given `scale`
  is in squared units of the response per squared unit of the basis. With
  more than one basis column it raises `NotImplementedError` (an
  inverse-Wishart prior would be needed).
- `initial_sigma2 = nothing`: the initial noise variance on the transformed
  scale; the default is the square of the calibrated noise scale.
- `grow_weight = 0.5`, `prune_weight = 0.5`: the move weights of the grow and
  prune proposal; change and swap moves are not offered for this model.
- `seed = nothing`, `rng = nothing`, `chain = 1`: as for [`BARTSampler`](@ref).
- `cutpoints = nothing`: passed to [`BARTData`](@ref).
- `weights = nothing`, `weight_convention = :precision`: known observation
  weights, as for [`bart`](@ref): observation `i` has noise variance
  `v / w_i` (`:precision`) or standard deviation `sqrt(v) w_i`
  (`:sd_multiplier`). Every sum over the rows of a leaf and the noise
  variance's sum of squares are weighted by the precisions; unit
  weights reproduce the unweighted chain bit for bit. The default `sigest`
  ignores the weights. These are precision weights, not frequency weights:
  the conditional of `v` has shape `(ν + n)/2` with `n` the number of rows,
  so integer weights do not reproduce a fit to rows repeated that many
  times (only the conditionals given `v` agree with it).

Advance the chain with [`sample!`](@ref); [`fitted`](@ref
fitted(::BasisSampler)) and `predict(sampler, X, basis)` give the
current fit in original units. [`bart_basis`](@ref) runs a chain and keeps
draws.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.0:0.05:0.95), 20, 1); w = collect(1.0:20.0) ./ 10;

julia> y = ifelse.(vec(X) .< 0.5, 1.0, -1.0) .* w;

julia> sampler = BasisSampler(X, y, w; ntrees = 5, seed = 1)
BasisSampler(20 observations, 1 predictors, 1 basis columns, 5 trees, 0 sweeps)

julia> sample!(sampler, 20);

julia> sampler.nsweeps, length(fitted(sampler))
(20, 20)
```
"""
mutable struct BasisSampler{B <: Unsigned, R <: AbstractRNG}
    const data::BARTData{Float64, B}
    const basis::Matrix{Float64}
    const model::GaussianModelConfig
    const prior::TreePrior
    const proposal::GrowPruneProposal
    # With a sampled leaf scale the two 1 x 1 matrices are overwritten in
    # place and the log-determinant replaced at every sweep.
    const leaf_covariance::Matrix{Float64}
    const leaf_precision::Matrix{Float64}
    logdet_covariance::Float64
    const sigest::Float64
    const sample_sigma2::Bool
    const trees::Vector{TreeState{Float64}}
    const coefficients::Vector{Matrix{Float64}}
    const residual::Vector{Float64}
    const zero_residual::Vector{Float64}
    const workspace::ProposalWorkspace{Float64}
    const rng::R
    const seed::Union{Nothing, UInt64}
    # Observation precisions (empty: none), the weights as supplied and their
    # convention (`:none` without weights).
    const precision::Vector{Float64}
    const raw_weights::Vector{Float64}
    const weight_convention::Symbol
    sigma2::Float64
    nsweeps::Int
end

function _basis_matrix(basis, n::Int)
    B = basis isa AbstractVector ? reshape(basis, :, 1) : basis
    B isa AbstractMatrix || throw(
        ArgumentError(
            "basis must be a vector or a matrix with one row per observation, got $(typeof(basis))"
        )
    )
    size(B, 1) == n || throw(
        ArgumentError(
            "basis must have one row per observation ($n), got $(size(B, 1))"
        )
    )
    size(B, 2) >= 1 || throw(ArgumentError("basis must have at least one column"))
    W = Matrix{Float64}(undef, size(B))
    for j in axes(B, 2), i in axes(B, 1)
        x = B[i, j]
        (x isa Real && !(x isa Bool) && isfinite(x)) || throw(
            ArgumentError(
                "basis values must be finite real numbers, got $(repr(x)) at ($i, $j)"
            )
        )
        W[i, j] = Float64(x)
    end
    return W
end

# The keywords of `BasisSampler`, which `bart_basis` forwards;
# `test/test_validation.jl` checks the list against the method.
const _BASIS_SAMPLER_KEYWORDS = (
    :ntrees, :k, :nu, :calibration_q, :alpha, :beta,
    :min_leaf_n, :max_depth, :leaf_covariance, :sigest, :sample_sigma2, :initial_sigma2,
    :grow_weight, :prune_weight, :seed, :rng, :chain, :cutpoints, :weights,
    :weight_convention, :sample_leaf_scale,
)

function BasisSampler(
        X::AbstractMatrix, y::AbstractVector, basis; ntrees = 200,
        k = 2.0, nu = 3.0, calibration_q = 0.9, alpha = 0.95, beta = 2.0, min_leaf_n = 1,
        max_depth = nothing, leaf_covariance = nothing, sigest = nothing, sample_sigma2 = true,
        initial_sigma2 = nothing, grow_weight = 0.5, prune_weight = 0.5, seed = nothing,
        rng = nothing, chain = 1, cutpoints = nothing, weights = nothing,
        weight_convention = :precision, sample_leaf_scale = false
    )
    data = BARTData(X, y; cutpoints = cutpoints)
    n = length(data.y)
    W = _basis_matrix(basis, n)
    convention = _check_weight_convention(weight_convention)
    raw = weights === nothing ? Float64[] : _check_precision_weights(Float64, weights, n)
    precision = weights === nothing ? Float64[] : _precision_weights!(Float64[], raw, convention)
    # Unit precisions are the unweighted model: the chain then takes the
    # unweighted code path and reproduces it bit for bit.
    all(==(1.0), precision) && empty!(precision)
    d = size(W, 2)
    sigest_value, _ = _resolve_sigest(hcat(Matrix{Float64}(X), W), y, sigest)
    model = gaussian_model_config(
        data; sigest = sigest_value, ntrees = ntrees, k = k,
        nu = nu, calibration_q = calibration_q, alpha = alpha, beta = beta,
        min_leaf_n = min_leaf_n, max_depth = max_depth
    )
    scale = Float64(data.transform.scale)
    covariance = if leaf_covariance === nothing
        Matrix{Float64}(_leaf_variance(model) * I, d, d)
    else
        (leaf_covariance isa AbstractMatrix && size(leaf_covariance) == (d, d)) ||
            throw(
            ArgumentError(
                "leaf_covariance must be a $d x $d matrix, got " *
                    "$(repr(leaf_covariance))"
            )
        )
        S = Matrix{Float64}(leaf_covariance) ./ (scale * scale)
        (all(isfinite, S) && S == S') ||
            throw(ArgumentError("leaf_covariance must be finite and symmetric"))
        S
    end
    factor = cholesky(Symmetric(covariance); check = false)
    factor.info == 0 ||
        throw(ArgumentError("leaf_covariance must be positive definite, got $(repr(covariance))"))
    leaf_prior = _leaf_scale_option("sample_leaf_scale", sample_leaf_scale)
    if leaf_prior !== nothing
        d == 1 || throw(
            NotImplementedError(
                "sample_leaf_scale",
                "$(repr(sample_leaf_scale)) with $d basis columns",
                "sample_leaf_scale = false, or one basis column"
            )
        )
        shape, leaf_scale_b = _realize_leaf_scale(leaf_prior, covariance[1, 1], scale)
        model = _with_model_fields(
            model; leaf_variance_prior = :inverse_gamma,
            leaf_variance_shape = shape, leaf_variance_scale = leaf_scale_b
        )
    end
    sample_sigma2 isa Bool ||
        throw(ArgumentError("sample_sigma2 must be true or false, got $(repr(sample_sigma2))"))
    sigma2 = initial_sigma2 === nothing ? model.sigest_transformed^2 :
        _check_positive("initial_sigma2", initial_sigma2)
    proposal = GrowPruneProposal(; grow_weight = grow_weight, prune_weight = prune_weight)
    stream, realized_seed = _resolve_stream(seed, rng, _check_integer("chain", chain; min = 1))
    prior = TreePrior(model)
    trees = [TreeState(data, prior) for _ in 1:model.ntrees]
    zero_residual = zeros(n)
    foreach(t -> refresh_leaf_stats!(t, zero_residual), trees)
    coefficients = [zeros(d, length(t.tree.value)) for t in trees]
    return BasisSampler(
        data, W, model, prior, proposal, covariance, inv(factor),
        logdet(factor), sigest_value, sample_sigma2, trees, coefficients, copy(data.y),
        zero_residual, ProposalWorkspace(data), stream, realized_seed, precision, raw,
        weights === nothing ? :none : convention, Float64(sigma2), 0
    )
end

# The sampler `s` (not yet run) with the tree prior `prior` in place of its
# own: every tree a root again, its legality decided by the new prior. Used
# by `bcf` to give the treatment forest the arm-count rule (`min_arm_n`).
function _basis_with_prior(s::BasisSampler, prior::TreePrior)
    s.nsweeps == 0 || throw(ArgumentError("the prior of a sampler that has run is fixed"))
    trees = [TreeState(s.data, prior) for _ in eachindex(s.trees)]
    foreach(t -> refresh_leaf_stats!(t, s.zero_residual), trees)
    return BasisSampler(
        s.data, s.basis, s.model, prior, s.proposal, s.leaf_covariance,
        s.leaf_precision, s.logdet_covariance, s.sigest, s.sample_sigma2, trees,
        s.coefficients, s.residual, s.zero_residual, s.workspace, s.rng, s.seed,
        s.precision, s.raw_weights, s.weight_convention, s.sigma2, s.nsweeps
    )
end

function Base.show(io::IO, s::BasisSampler)
    n, p = size(s.data.bins)
    print(
        io, "BasisSampler(", n, " observations, ", p, " predictors, ", size(s.basis, 2),
        " basis columns, ", length(s.trees), " trees, ", s.nsweeps, " sweeps)"
    )
    return nothing
end

# W_S'W_S and W_S'r_S over the rows `rows`; with precisions `omega`,
# W_S' Omega W_S and W_S' Omega r_S.
function _basis_stats(
        W::Matrix{Float64}, r::AbstractVector{Float64}, rows,
        omega::Vector{Float64}
    )
    isempty(omega) && return _basis_stats(W, r, rows)
    d = size(W, 2)
    G = zeros(d, d)
    b = zeros(d)
    for i in rows
        ri = r[i]
        wi = omega[i]
        for a in 1:d
            wa = wi * W[i, a]
            b[a] += wa * ri
            for c in 1:d
                G[a, c] += wa * W[i, c]
            end
        end
    end
    return (G, b)
end

function _basis_stats(W::Matrix{Float64}, r::AbstractVector{Float64}, rows)
    d = size(W, 2)
    G = zeros(d, d)
    b = zeros(d)
    for i in rows
        ri = r[i]
        for a in 1:d
            wa = W[i, a]
            b[a] += wa * ri
            for c in 1:d
                G[a, c] += wa * W[i, c]
            end
        end
    end
    return (G, b)
end

# The leaf terms of the integrated log likelihood (file header), and the
# Cholesky factor of the posterior precision with b / v.
function _basis_leaf_terms(s::BasisSampler, rows)
    G, b = _basis_stats(s.basis, s.residual, rows, s.precision)
    v = s.sigma2
    P = s.leaf_precision .+ G ./ v
    factor = cholesky(Symmetric(P))
    bv = b ./ v
    z = factor.L \ bv
    return (-0.5 * (s.logdet_covariance + logdet(factor)) + 0.5 * sum(abs2, z), factor, bv)
end

_basis_log_marginal(s::BasisSampler, rows) = first(_basis_leaf_terms(s, rows))

function _basis_ensure!(s::BasisSampler, t::Int)
    capacity = length(s.trees[t].tree.value)
    current = s.coefficients[t]
    if size(current, 2) < capacity
        grown = zeros(size(current, 1), capacity)
        grown[:, 1:size(current, 2)] .= current
        s.coefficients[t] = grown
    end
    return s.coefficients[t]
end

# Add (sign = +1) or subtract (sign = -1) tree t's fit to the residual.
function _basis_apply_fit!(s::BasisSampler, t::Int, sign::Float64)
    state = s.trees[t]
    beta = s.coefficients[t]
    W = s.basis
    for leaf in leaves(state.tree)
        for i in _node_rows(state, leaf)
            f = 0.0
            for a in axes(W, 2)
                f += W[i, a] * beta[a, leaf]
            end
            s.residual[i] += sign * f
        end
    end
    return nothing
end

# One grow/prune step of tree t against the current partial residual.
function _basis_structure_step!(s::BasisSampler, t::Int)
    state = s.trees[t]
    ws = s.workspace
    trace = propose!(s.rng, state, ws, s.data, s.prior, s.proposal, s.zero_residual, 1.0, 1.0)
    trace.move === :none && return (trace, false)
    node = trace.node
    if trace.move === :grow
        count = Int(state.count[node])
        nleft = ws.nleft
        from = _basis_log_marginal(s, _node_rows(state, node))
        to = _basis_log_marginal(s, view(ws.scratch, 1:nleft)) +
            _basis_log_marginal(s, view(ws.scratch, (nleft + 1):count))
    else
        tree = state.tree
        from = _basis_log_marginal(s, _node_rows(state, tree.left[node])) +
            _basis_log_marginal(s, _node_rows(state, tree.right[node]))
        to = _basis_log_marginal(s, _node_rows(state, node))
    end
    log_accept = (to - from) + trace.log_prior_ratio + trace.log_q_reverse - trace.log_q_forward
    isnan(log_accept) && throw(
        NumericalStateError(
            "the log acceptance ratio of a $(trace.move) at node $node is NaN"
        )
    )
    accepted = log(rand(s.rng)) < min(0.0, log_accept)
    accepted ? commit!(state, ws) : rollback!(state, ws)
    return (trace, accepted)
end

# Draw the coefficients of every leaf of tree t from their conditional.
function _basis_draw_leaves!(s::BasisSampler, t::Int)
    beta = _basis_ensure!(s, t)
    state = s.trees[t]
    d = size(s.basis, 2)
    z = Vector{Float64}(undef, d)
    for leaf in leaves(state.tree)
        _, factor, bv = _basis_leaf_terms(s, _node_rows(state, leaf))
        mean = factor \ bv
        for a in 1:d
            z[a] = randn(s.rng)
        end
        ldiv!(factor.U, z)
        for a in 1:d
            beta[a, leaf] = mean[a] + z[a]
        end
    end
    return nothing
end

# Sum of omega_i r_i^2 (of r_i^2 without precisions).
function _weighted_sum_squares(r::AbstractVector{Float64}, omega::Vector{Float64})
    isempty(omega) && return sum(abs2, r)
    total = 0.0
    for i in eachindex(r)
        total += (omega[i] * r[i]) * r[i]
    end
    return total
end

function _basis_sweep!(s::BasisSampler)
    for t in eachindex(s.trees)
        _basis_apply_fit!(s, t, 1.0)
        _basis_structure_step!(s, t)
        _basis_draw_leaves!(s, t)
        _basis_apply_fit!(s, t, -1.0)
    end
    if s.sample_sigma2
        s.sigma2 = draw_noise_variance(
            s.rng, s.model.nu, s.model.lambda, length(s.residual),
            _weighted_sum_squares(s.residual, s.precision)
        )
    end
    _samples_leaf_variance(s.model) && _basis_draw_leaf_variance!(s)
    s.nsweeps += 1
    return s
end

# A sampled leaf scale (one basis column): the coefficient variance from its
# inverse-gamma conditional given every leaf coefficient (src/leafscale.jl).
function _basis_draw_leaf_variance!(s::BasisSampler)
    count = 0
    sumsq = 0.0
    for (state, beta) in zip(s.trees, s.coefficients)
        for leaf in leaves(state.tree)
            b = beta[1, leaf]
            count += 1
            sumsq += b * b
        end
    end
    tau2 = draw_leaf_variance(
        s.rng, s.model.leaf_variance_shape, s.model.leaf_variance_scale,
        count, sumsq
    )
    s.leaf_covariance[1, 1] = tau2
    s.leaf_precision[1, 1] = inv(tau2)
    s.logdet_covariance = log(tau2)
    return tau2
end

"""
    sample!(sampler::BasisSampler, nsweeps) -> sampler

Advance a [`BasisSampler`](@ref) by `nsweeps` sweeps. A sweep updates
every tree in turn: its fit is added back to the residual, its structure is
updated by one grow or prune Metropolis-Hastings step with the coefficients
integrated out, the coefficients of each leaf are drawn from their normal
conditional, and the new fit is subtracted; then the noise variance is drawn
from its inverse-gamma conditional unless `sample_sigma2 = false`, and, with
`sample_leaf_scale`, the coefficient variance from its own.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.0:0.1:1.9), 20, 1); W = hcat(ones(20), vec(X));

julia> sampler = BasisSampler(X, 1 .+ 2 .* vec(X), W; ntrees = 3, seed = 2);

julia> sample!(sampler, 5).nsweeps
5
```
"""
function sample!(s::BasisSampler, nsweeps)
    count = _check_integer("nsweeps", nsweeps; min = 0)
    for _ in 1:count
        _basis_sweep!(s)
    end
    return s
end

# Grow-from-root sweeps of the basis model (backlog gap 11; derivation in
# design note provenance/grow-from-root-models): every tree in turn is
# regrown from the root against its partial residual, the split weights
# using the integrated likelihood of `_basis_log_marginal` (kernel
# `_GFRBasisKernel` of gfr.jl), then its coefficients drawn from their
# conditional; then the noise variance as in a sweep of `sample!`. The
# documented entry point is `grow_from_root!` (see its docstring).
function grow_from_root!(
        s::BasisSampler, nsweeps::Integer = 1;
        num_features_subsample = nothing, nosplit_penalty = 1.0
    )
    nsweeps >= 0 || throw(ArgumentError("nsweeps must be nonnegative, got $nsweeps"))
    subsample = _check_features_subsample(
        "num_features_subsample", num_features_subsample,
        size(s.data.bins, 2)
    )
    penalty = _check_nosplit_penalty("nosplit_penalty", nosplit_penalty)
    _check_gfr_basis(s)
    workspace = _GFRKernelWorkspace(
        s.data, _gfr_nstats(_basis_gfr_kernel(s));
        nosplit_penalty = penalty
    )
    for _ in 1:nsweeps
        _basis_gfr_sweep!(s, workspace, subsample)
    end
    return s
end

function _check_gfr_basis(s::BasisSampler)
    # As for `bart`: the warm start is derived for a fixed leaf variance.
    _samples_leaf_variance(s.model) && throw(
        NotImplementedError(
            "sample_leaf_scale with grow-from-root sweeps", "an InverseGammaLeafScale leaf prior",
            "a fixed leaf scale (sample_leaf_scale = false)"
        )
    )
    return nothing
end

_basis_gfr_kernel(s::BasisSampler) = _GFRBasisKernel(
    s.basis, s.residual, s.precision,
    s.sigma2, s.leaf_precision, s.logdet_covariance
)

function _basis_gfr_sweep!(
        s::BasisSampler, workspace::_GFRKernelWorkspace,
        subsample::Union{Nothing, Int}
    )
    for t in eachindex(s.trees)
        _basis_apply_fit!(s, t, 1.0)
        s.trees[t] = _gfr_model_tree(
            s.rng, s.data, s.prior, _basis_gfr_kernel(s), workspace,
            subsample, s.zero_residual
        )
        _basis_draw_leaves!(s, t)
        _basis_apply_fit!(s, t, -1.0)
    end
    if s.sample_sigma2
        s.sigma2 = draw_noise_variance(
            s.rng, s.model.nu, s.model.lambda, length(s.residual),
            _weighted_sum_squares(s.residual, s.precision)
        )
    end
    s.nsweeps += 1
    return s
end

# The transformed fit of the forest at rows of `bins` with basis rows `W`.
function _basis_forest_fit(trees, coefficients, bins::AbstractMatrix, W::Matrix{Float64})
    n, d = size(W)
    f = zeros(n)
    for (tree, beta) in zip(trees, coefficients), i in 1:n
        leaf = leaf_node(tree, bins, i)
        for a in 1:d
            f[i] += W[i, a] * beta[a, leaf]
        end
    end
    return f
end

"""
    fitted(sampler::BasisSampler)

The current fit of the forest at the training rows, in original units:
`offset + scale * basis[i, :]' * beta(X[i, :])`.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.0:0.1:1.9), 20, 1);

julia> sampler = BasisSampler(X, 2 .* vec(X), ones(20); ntrees = 2, seed = 3);

julia> fitted(sampler) ≈ fill(sampler.data.transform.offset, 20)   # every leaf is zero
true
```
"""
function fitted(s::BasisSampler)
    f = _basis_forest_fit((t.tree for t in s.trees), s.coefficients, s.data.bins, s.basis)
    return [mean_to_original(s.data.transform, x) for x in f]
end

"""
    predict(sampler::BasisSampler, X, basis)

The current fit of the forest at new rows `X` with basis rows `basis`, in
original units.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.0:0.1:1.9), 20, 1);

julia> sampler = BasisSampler(X, 2 .* vec(X), ones(20); ntrees = 2, seed = 3);

julia> sample!(sampler, 3); length(predict(sampler, [0.5; 1.5;;], [1.0, 1.0]))
2
```
"""
function predict(s::BasisSampler, X::AbstractMatrix, basis)
    bins = bin_predictors(s.data, X)
    W = _basis_matrix(basis, size(bins, 1))
    size(W, 2) == size(s.basis, 2) || throw(
        ArgumentError(
            "basis must have the $(size(s.basis, 2)) columns of the training basis, got $(size(W, 2))"
        )
    )
    f = _basis_forest_fit((t.tree for t in s.trees), s.coefficients, bins, W)
    return [mean_to_original(s.data.transform, x) for x in f]
end

# ─── Retained draws ──────────────────────────────────────────────────────

"""
    BasisFit

What [`bart_basis`](@ref) returns: the retained draws of one or more chains
of [`BasisSampler`](@ref).

- `data`: the training [`BARTData`](@ref) (grid and response transform).
- `trees`, `coefficients`: per draw, the tree structures and the matrices of
  leaf coefficients (`d x nodes`, transformed scale) of every tree; the
  draws of chain `c` are elements `(c - 1) * nsave + 1` to `c * nsave`.
- `sigma`: the noise standard deviation in original units, `nsave × nchains`.
- `leaf_covariance`: the prior covariance of a leaf's coefficients in
  original units (with `sample_leaf_scale`, its initial value).
- `leaf_variance`: with `sample_leaf_scale`, the `nsave × nchains` draws of
  the coefficient variance on the transformed scale; `nothing` otherwise.
  [`leaf_scale`](@ref leaf_scale(::BasisFit)) returns their square roots.
- `basis`: the training basis.
- `weights`, `weight_convention`: the observation weights as supplied (empty
  and `:none` without weights).
- `seed`, `nsave`, `nburn`, `nthin`, `nchains`.
- `ngfr`, `num_features_subsample`: the grow-from-root warm-start sweeps per
  chain and their feature subsample (`0` and `nothing` without them).
- `nosplit_penalty`: XBART's multiplier of the "no split" weight in those
  sweeps (`1.0` without it).

Use `predict(fit, X, basis)`, [`basis_coefficients`](@ref),
[`fitted`](@ref fitted(::BasisFit)), [`sigma`](@ref),
[`credible_interval`](@ref credible_interval(::BasisFit, ::AbstractMatrix, ::Any)),
[`posterior_predictive`](@ref posterior_predictive(::BasisFit, ::AbstractMatrix, ::Any))
and [`predictive_interval`](@ref predictive_interval(::BasisFit, ::AbstractMatrix, ::Any)).

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.0:0.05:0.95), 20, 1); w = collect(1.0:20.0);

julia> fit = bart_basis(X, 3 .* w, w; ntrees = 4, nsave = 10, nburn = 10, seed = 9);

julia> fit.nsave, length(fit.trees[1]), size(fit.basis)
(10, 4, (20, 1))
```
"""
struct BasisFit
    data::BARTData{Float64}
    trees::Vector{Vector{Tree{Float64}}}
    coefficients::Vector{Vector{Matrix{Float64}}}
    sigma::Matrix{Float64}
    leaf_covariance::Matrix{Float64}
    basis::Matrix{Float64}
    weights::Vector{Float64}
    weight_convention::Symbol
    seed::Union{Nothing, UInt64}
    nsave::Int
    nburn::Int
    nthin::Int
    nchains::Int
    leaf_variance::Union{Nothing, Matrix{Float64}}
    # Grow-from-root warm-start sweeps per chain and their feature subsample
    # (fit format 5).
    ngfr::Int
    num_features_subsample::Union{Nothing, Int}
    # XBART's no-split multiplier of those sweeps (fit format 11).
    nosplit_penalty::Float64
end

# "200 draws" for one chain, "200 draws x 2 chains" for several.
_draws_label(nsave::Int, nchains::Int) =
    nchains == 1 ? string(nsave, " draws") : string(nsave, " draws x ", nchains, " chains")

function Base.show(io::IO, fit::BasisFit)
    print(
        io, "BasisFit(", _draws_label(fit.nsave, fit.nchains), ", ",
        length(first(fit.trees)), " trees, ", size(fit.basis, 2), " basis columns)"
    )
    return nothing
end

"""
    bart_basis(X, y, basis; nsave = 1000, nburn = 1000, nthin = 1, nchains = 1,
               ngfr = 0, num_features_subsample = nothing, nosplit_penalty = 1.0,
               seed = nothing, rng = nothing, kwargs...) -> BasisFit

Fit BART with leaf regression on `basis` ([`BasisSampler`](@ref), whose
keywords are accepted, observation weights included): `nchains` chains,
each with `nburn` sweeps discarded and then `nsave` draws kept, one every
`nthin` sweeps, as in [`bart`](@ref). With `ngfr > 0` each chain first runs
`ngfr` grow-from-root sweeps ([`grow_from_root!`](@ref)), an approximate
warm start whose split weights integrate each leaf's coefficients out; they
are never kept, `num_features_subsample` subsamples the predictors of
each regrown tree, and `nosplit_penalty` multiplies the weight of "no split"
in those sweeps (XBART's no-split penalty; see [`grow_from_root!`](@ref)),
changing the warm start, not the posterior; given other than one without
`ngfr > 0` it raises `ArgumentError`. None can be combined with
`sample_leaf_scale`. Chain `c` draws from a stream that
depends on the seed and `c` only, and the chains run in parallel when Julia
has several threads, so a seed alone reproduces the run. Without `seed` or
`rng` the run is unseeded and the seed it drew is recorded in the fit.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.0:0.025:0.975), 40, 1); w = repeat([-1.0, 1.0], 20);

julia> y = ifelse.(vec(X) .< 0.5, 2.0, -2.0) .* w;     # the slope on w changes sign at 0.5

julia> fit = bart_basis(X, y, w; ntrees = 10, nsave = 200, nburn = 200, seed = 4)
BasisFit(200 draws, 10 trees, 1 basis columns)

julia> slope = dropdims(sum(basis_coefficients(fit, [0.2; 0.8;;]); dims = 3); dims = 3) ./ 200;

julia> slope[1, 1] > 1.5 && slope[1, 2] < -1.5
true

julia> bart_basis(X, y, w; ntrees = 10, nsave = 20, nburn = 20, nchains = 2, seed = 4)
BasisFit(20 draws x 2 chains, 10 trees, 1 basis columns)
```
"""
function bart_basis(
        X::AbstractMatrix, y::AbstractVector, basis; nsave = 1000,
        nburn = 1000, nthin = 1, nchains = 1, ngfr = 0, num_features_subsample = nothing,
        nosplit_penalty = 1.0, seed = nothing, rng = nothing, kwargs...
    )
    haskey(kwargs, :chain) && throw(
        ArgumentError(
            "chain is not an option of bart_basis; use nchains, got chain = $(repr(kwargs[:chain]))"
        )
    )
    _check_forwarded_keywords(kwargs, _BASIS_SAMPLER_KEYWORDS, "bart_basis")
    draws = _check_integer("nsave", nsave; min = 1)
    warmup = _check_integer("nburn", nburn; min = 0)
    step = _check_integer("nthin", nthin; min = 1)
    chains = _check_integer("nchains", nchains; min = 1)
    warm = _check_integer("ngfr", ngfr; min = 0)
    _check_subsample_needs_gfr("num_features_subsample", num_features_subsample, warm)
    penalty = _check_nosplit_penalty("nosplit_penalty", nosplit_penalty)
    _check_penalty_needs_gfr("nosplit_penalty", penalty, warm)
    streams, realized = _chain_streams(seed, rng, chains)
    # The first chain's sampler checks the arguments before any task starts.
    first_sampler = BasisSampler(X, y, basis; rng = streams[1], kwargs...)
    subsample = _check_features_subsample(
        "num_features_subsample", num_features_subsample,
        size(first_sampler.data.bins, 2)
    )
    warm > 0 && _check_gfr_basis(first_sampler)
    # A sampled leaf scale overwrites the sampler's covariance; the fit
    # records the initial one.
    covariance0 = copy(first_sampler.leaf_covariance)
    sampled = _samples_leaf_variance(first_sampler.model)
    function run_chain(c)
        s = c == 1 ? first_sampler : BasisSampler(X, y, basis; rng = streams[c], kwargs...)
        warm > 0 && grow_from_root!(
            s, warm; num_features_subsample = subsample,
            nosplit_penalty = penalty
        )
        sample!(s, warmup)
        scale = Float64(s.data.transform.scale)
        trees = Vector{Vector{Tree{Float64}}}(undef, draws)
        coefficients = Vector{Vector{Matrix{Float64}}}(undef, draws)
        sigmas = Vector{Float64}(undef, draws)
        leaf_variance = Vector{Float64}(undef, sampled ? draws : 0)
        for k in 1:draws
            sample!(s, step)
            trees[k] = [deepcopy(t.tree) for t in s.trees]
            coefficients[k] = [copy(beta) for beta in s.coefficients]
            sigmas[k] = sqrt(s.sigma2) * scale
            sampled && (leaf_variance[k] = s.leaf_covariance[1, 1])
        end
        return (
            trees = trees, coefficients = coefficients, sigma = sigmas,
            leaf_variance = leaf_variance,
        )
    end
    parts = _run_chains(run_chain, chains)
    s1 = first_sampler
    scale1 = Float64(s1.data.transform.scale)
    return BasisFit(
        s1.data, _pool_chains([p.trees for p in parts]),
        _pool_chains([p.coefficients for p in parts]), _chain_matrix([p.sigma for p in parts]),
        covariance0 .* scale1^2, copy(s1.basis), copy(s1.raw_weights),
        s1.weight_convention, realized, draws, warmup, step, chains,
        sampled ? _chain_matrix([p.leaf_variance for p in parts]) : nothing, warm, subsample,
        penalty
    )
end

"""
    leaf_scale(fit::BasisFit) -> Matrix{Float64}

The `nsave × nchains` draws of the standard deviation `τ` of a leaf
coefficient of a [`bart_basis`](@ref) fit made with `sample_leaf_scale`, on
the transformed scale (multiply by `fit.data.transform.scale` for response
units per unit of the basis). A fit with a fixed leaf covariance raises an
`ArgumentError`.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.0:0.05:0.95), 20, 1); w = collect(1.0:20.0) ./ 10;

julia> fit = bart_basis(X, 3 .* w, w; ntrees = 4, nsave = 10, nburn = 10, seed = 9,
           sample_leaf_scale = true);

julia> size(leaf_scale(fit))
(10, 1)
```
"""
function leaf_scale(fit::BasisFit)
    fit.leaf_variance === nothing && throw(
        ArgumentError(
            "this fit has a fixed leaf covariance (it was made without sample_leaf_scale); it is " *
                "fit.leaf_covariance"
        )
    )
    return sqrt.(fit.leaf_variance)
end

"""
    basis_coefficients(fit::BasisFit, X) -> Array{Float64,3}

The draws of the coefficient function `beta(x) = sum_t beta_t(x)` at the rows
of `X`, in original units (response units per unit of the basis), as an
array of size `(d, nrows, nsave * nchains)` (the draws of chain `c` are
`(c - 1) * nsave + 1` to `c * nsave`). The fitted mean at `x` with basis row
`w` is the response offset plus `w' * beta(x)`.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.0:0.05:0.95), 20, 1); w = collect(1.0:20.0);

julia> fit = bart_basis(X, 3 .* w, w; ntrees = 4, nsave = 5, nburn = 5, seed = 5);

julia> size(basis_coefficients(fit, X))
(1, 20, 5)
```
"""
basis_coefficients(fit::BasisFit, X::AbstractMatrix) =
    _basis_coefficient_draws(fit, bin_predictors(fit.data, X))

function _basis_coefficient_draws(fit::BasisFit, bins::AbstractMatrix)
    n = size(bins, 1)
    d = size(fit.basis, 2)
    scale = Float64(fit.data.transform.scale)
    out = zeros(d, n, length(fit.trees))
    for k in eachindex(fit.trees), (tree, beta) in zip(fit.trees[k], fit.coefficients[k]),
            i in 1:n

        leaf = leaf_node(tree, bins, i)
        for a in 1:d
            out[a, i, k] += scale * beta[a, leaf]
        end
    end
    return out
end

function _basis_check_rows(fit::BasisFit, bins::AbstractMatrix, basis)
    W = _basis_matrix(basis, size(bins, 1))
    size(W, 2) == size(fit.basis, 2) || throw(
        ArgumentError(
            "basis must have the $(size(fit.basis, 2)) columns of the training basis, got $(size(W, 2))"
        )
    )
    return W
end

"""
    predict(fit::BasisFit, X, basis; draws = false)

The posterior mean of the fitted mean at the rows of `X` with basis rows
`basis`, in original units: the average over the draws of
`offset + basis[i, :]' * beta(X[i, :])`. With `draws = true`, the draws
themselves, an array of size `(nsave, nchains, nrows)` as for
[`BARTFit`](@ref).

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.0:0.05:0.95), 20, 1); w = collect(1.0:20.0);

julia> fit = bart_basis(X, 3 .* w, w; ntrees = 4, nsave = 50, nburn = 50, seed = 6);

julia> length(predict(fit, X, w)), size(predict(fit, X, w; draws = true))
(20, (50, 1, 20))
```
"""
function predict(fit::BasisFit, X::AbstractMatrix, basis; draws::Bool = false)
    bins = bin_predictors(fit.data, X)
    draws && return _basis_mean_draws(fit, bins, basis)
    return _basis_posterior_mean(fit, bins, basis)
end

function _basis_posterior_mean(fit::BasisFit, bins::AbstractMatrix, basis)
    beta = _basis_coefficient_draws(fit, bins)
    W = _basis_check_rows(fit, bins, basis)
    total = length(fit.trees)
    out = fill(Float64(fit.data.transform.offset), size(W, 1))
    for k in 1:total, i in axes(W, 1)
        f = 0.0
        for a in axes(W, 2)
            f += W[i, a] * beta[a, i, k]
        end
        out[i] += f / total
    end
    return out
end

function _basis_mean_draws(fit::BasisFit, bins::AbstractMatrix, basis)
    beta = _basis_coefficient_draws(fit, bins)
    W = _basis_check_rows(fit, bins, basis)
    offset = Float64(fit.data.transform.offset)
    out = Array{Float64, 3}(undef, fit.nsave, fit.nchains, size(W, 1))
    for i in axes(W, 1), c in 1:fit.nchains, d in 1:fit.nsave
        k = (c - 1) * fit.nsave + d
        f = 0.0
        for a in axes(W, 2)
            f += W[i, a] * beta[a, i, k]
        end
        out[d, c, i] = offset + f
    end
    return out
end

"""
    fitted(fit::BasisFit)

The posterior mean of the fitted mean at the training rows and the training
basis, in original units: `predict(fit, X, basis)` with the data the fit was
made from.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.0:0.05:0.95), 20, 1); w = collect(1.0:20.0);

julia> fit = bart_basis(X, 3 .* w, w; ntrees = 4, nsave = 20, nburn = 20, seed = 7);

julia> length(fitted(fit))
20
```
"""
fitted(fit::BasisFit) = _basis_posterior_mean(fit, fit.data.bins, fit.basis)

"""
    sigma(fit::BasisFit) -> Matrix{Float64}

The draws of the noise standard deviation, in original units, as an
`nsave × nchains` matrix (a copy).

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.0:0.05:0.95), 20, 1); w = collect(1.0:20.0);

julia> fit = bart_basis(X, 3 .* w, w; ntrees = 4, nsave = 10, nburn = 10, seed = 8);

julia> size(sigma(fit)), all(>(0), sigma(fit))
((10, 1), true)
```
"""
sigma(fit::BasisFit) = copy(fit.sigma)

"""
    credible_interval(fit::BasisFit, X, basis; level = 0.95) -> (; lower, upper)

The equal-tailed `level` credible interval of the fitted mean at the rows of
`X` with basis rows `basis`, from the draws pooled over chains, in original
units (quantiles as for [`credible_interval`](@ref) of a
[`BARTFit`](@ref)).

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.0:0.05:0.95), 20, 1); w = collect(1.0:20.0);

julia> fit = bart_basis(X, 3 .* w, w; ntrees = 4, nsave = 50, nburn = 50, seed = 6);

julia> interval = credible_interval(fit, X[1:3, :], w[1:3]; level = 0.9);

julia> all(interval.lower .<= predict(fit, X[1:3, :], w[1:3]) .<= interval.upper)
true
```
"""
credible_interval(fit::BasisFit, X::AbstractMatrix, basis; level = 0.95) =
    _draws_interval(_basis_mean_draws(fit, bin_predictors(fit.data, X), basis), level)

"""
    posterior_predictive(fit::BasisFit, X, basis; rng = Random.default_rng())

Draws of new outcomes at the rows of `X` with basis rows `basis`, of size
`(nsave, nchains, nrows)`: each draw of the fitted mean plus a normal error
with that draw's noise standard deviation, which for a fit with observation
weights is the standard deviation of an observation of weight one. The
normal variates come from `rng` in the storage order of the result.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees, Random

julia> X = reshape(collect(0.0:0.05:0.95), 20, 1); w = collect(1.0:20.0);

julia> fit = bart_basis(X, 3 .* w, w; ntrees = 4, nsave = 20, nburn = 20, seed = 6);

julia> size(posterior_predictive(fit, X[1:3, :], w[1:3]; rng = Xoshiro(1)))
(20, 1, 3)
```
"""
posterior_predictive(
    fit::BasisFit, X::AbstractMatrix, basis;
    rng::AbstractRNG = default_rng()
) =
    _add_gaussian_noise!(
    _basis_mean_draws(fit, bin_predictors(fit.data, X), basis),
    fit.sigma, rng
)

"""
    predictive_interval(fit::BasisFit, X, basis; level = 0.95,
                        rng = Random.default_rng()) -> (; lower, upper)

The equal-tailed `level` interval of the [`posterior_predictive`](@ref
posterior_predictive(::BasisFit, ::AbstractMatrix, ::Any)) draws at each
row, for a new observation of weight one.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees, Random

julia> X = reshape(collect(0.0:0.05:0.95), 20, 1); w = collect(1.0:20.0);

julia> fit = bart_basis(X, 3 .* w, w; ntrees = 4, nsave = 50, nburn = 50, seed = 6);

julia> noisy = predictive_interval(fit, X[1:3, :], w[1:3]; rng = Xoshiro(1));

julia> smooth = credible_interval(fit, X[1:3, :], w[1:3]);

julia> all(noisy.upper .- noisy.lower .> smooth.upper .- smooth.lower)
true
```
"""
predictive_interval(
    fit::BasisFit, X::AbstractMatrix, basis; level = 0.95,
    rng::AbstractRNG = default_rng()
) =
    _draws_interval(posterior_predictive(fit, X, basis; rng = rng), level)
