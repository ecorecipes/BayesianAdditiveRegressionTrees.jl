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
# above. Provenance: lab/wiki/provenance/native-leaf-regression.md.

using LinearAlgebra: cholesky, Symmetric, logdet, I, ldiv!

"""
    BasisBARTSampler(X, y, basis; kwargs...)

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
- `initial_sigma2 = nothing`: the initial noise variance on the transformed
  scale; the default is the square of the calibrated noise scale.
- `grow_weight = 0.5`, `prune_weight = 0.5`: the move weights of the grow and
  prune proposal; change and swap moves are not offered for this model.
- `seed = nothing`, `rng = nothing`: as for [`BARTSampler`](@ref).
- `cutpoints = nothing`: passed to [`BARTData`](@ref).

Advance the chain with [`sample!`](@ref); [`fitted`](@ref
fitted(::BasisBARTSampler)) and `predict(sampler, X, basis)` give the
current fit in original units. [`basis_bart`](@ref) runs a chain and keeps
draws.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.0:0.05:0.95), 20, 1); w = collect(1.0:20.0) ./ 10;

julia> y = ifelse.(vec(X) .< 0.5, 1.0, -1.0) .* w;

julia> sampler = BasisBARTSampler(X, y, w; ntrees = 5, seed = 1)
BasisBARTSampler(20 observations, 1 predictors, 1 basis columns, 5 trees, 0 sweeps)

julia> sample!(sampler, 20);

julia> sampler.nsweeps, length(fitted(sampler))
(20, 20)
```
"""
mutable struct BasisBARTSampler{B<:Unsigned,R<:AbstractRNG}
    const data::BARTData{Float64,B}
    const basis::Matrix{Float64}
    const model::GaussianModelConfig
    const prior::TreePrior
    const proposal::GrowPruneProposal
    const leaf_covariance::Matrix{Float64}
    const leaf_precision::Matrix{Float64}
    const logdet_covariance::Float64
    const sigest::Float64
    const sample_sigma2::Bool
    const trees::Vector{TreeState{Float64}}
    const coefficients::Vector{Matrix{Float64}}
    const residual::Vector{Float64}
    const zero_residual::Vector{Float64}
    const workspace::ProposalWorkspace{Float64}
    const rng::R
    const seed::Union{Nothing,UInt64}
    sigma2::Float64
    nsweeps::Int
end

function _basis_matrix(basis, n::Int)
    B = basis isa AbstractVector ? reshape(basis, :, 1) : basis
    B isa AbstractMatrix || throw(ArgumentError(
        "basis must be a vector or a matrix with one row per observation, got $(typeof(basis))"))
    size(B, 1) == n || throw(ArgumentError(
        "basis must have one row per observation ($n), got $(size(B, 1))"))
    size(B, 2) >= 1 || throw(ArgumentError("basis must have at least one column"))
    W = Matrix{Float64}(undef, size(B))
    for j in axes(B, 2), i in axes(B, 1)
        x = B[i, j]
        (x isa Real && !(x isa Bool) && isfinite(x)) || throw(ArgumentError(
            "basis values must be finite real numbers, got $(repr(x)) at ($i, $j)"))
        W[i, j] = Float64(x)
    end
    return W
end

function BasisBARTSampler(X::AbstractMatrix, y::AbstractVector, basis; ntrees = 200,
    k = 2.0, nu = 3.0, calibration_q = 0.9, alpha = 0.95, beta = 2.0, min_leaf_n = 1,
    max_depth = nothing, leaf_covariance = nothing, sigest = nothing, sample_sigma2 = true,
    initial_sigma2 = nothing, grow_weight = 0.5, prune_weight = 0.5, seed = nothing,
    rng = nothing, cutpoints = nothing)
    data = BARTData(X, y; cutpoints = cutpoints)
    n = length(data.y)
    W = _basis_matrix(basis, n)
    d = size(W, 2)
    sigest_value, _ = _resolve_sigest(hcat(Matrix{Float64}(X), W), y, sigest)
    model = gaussian_model_config(data; sigest = sigest_value, ntrees = ntrees, k = k,
        nu = nu, calibration_q = calibration_q, alpha = alpha, beta = beta,
        min_leaf_n = min_leaf_n, max_depth = max_depth)
    scale = Float64(data.transform.scale)
    covariance = if leaf_covariance === nothing
        Matrix{Float64}(_leaf_variance(model) * I, d, d)
    else
        (leaf_covariance isa AbstractMatrix && size(leaf_covariance) == (d, d)) ||
            throw(ArgumentError("leaf_covariance must be a $d x $d matrix, got " *
                                "$(repr(leaf_covariance))"))
        S = Matrix{Float64}(leaf_covariance) ./ (scale * scale)
        (all(isfinite, S) && S == S') ||
            throw(ArgumentError("leaf_covariance must be finite and symmetric"))
        S
    end
    factor = cholesky(Symmetric(covariance); check = false)
    factor.info == 0 ||
        throw(ArgumentError("leaf_covariance must be positive definite, got $(repr(covariance))"))
    sample_sigma2 isa Bool ||
        throw(ArgumentError("sample_sigma2 must be true or false, got $(repr(sample_sigma2))"))
    sigma2 = initial_sigma2 === nothing ? model.sigest_transformed^2 :
             _check_positive("initial_sigma2", initial_sigma2)
    proposal = GrowPruneProposal(; grow_weight = grow_weight, prune_weight = prune_weight)
    stream, realized_seed = _resolve_stream(seed, rng, 1)
    prior = TreePrior(model)
    trees = [TreeState(data, prior) for _ in 1:model.ntrees]
    zero_residual = zeros(n)
    foreach(t -> refresh_leaf_stats!(t, zero_residual), trees)
    coefficients = [zeros(d, length(t.tree.value)) for t in trees]
    return BasisBARTSampler(data, W, model, prior, proposal, covariance, inv(factor),
        logdet(factor), sigest_value, sample_sigma2, trees, coefficients, copy(data.y),
        zero_residual, ProposalWorkspace(data), stream, realized_seed, Float64(sigma2), 0)
end

function Base.show(io::IO, s::BasisBARTSampler)
    n, p = size(s.data.bins)
    print(io, "BasisBARTSampler(", n, " observations, ", p, " predictors, ", size(s.basis, 2),
        " basis columns, ", length(s.trees), " trees, ", s.nsweeps, " sweeps)")
    return nothing
end

# W_S'W_S and W_S'r_S over the rows `rows`.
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
function _basis_leaf_terms(s::BasisBARTSampler, rows)
    G, b = _basis_stats(s.basis, s.residual, rows)
    v = s.sigma2
    P = s.leaf_precision .+ G ./ v
    factor = cholesky(Symmetric(P))
    bv = b ./ v
    z = factor.L \ bv
    return (-0.5 * (s.logdet_covariance + logdet(factor)) + 0.5 * sum(abs2, z), factor, bv)
end

_basis_log_marginal(s::BasisBARTSampler, rows) = first(_basis_leaf_terms(s, rows))

function _basis_ensure!(s::BasisBARTSampler, t::Int)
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
function _basis_apply_fit!(s::BasisBARTSampler, t::Int, sign::Float64)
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
function _basis_structure_step!(s::BasisBARTSampler, t::Int)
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
             _basis_log_marginal(s, view(ws.scratch, nleft+1:count))
    else
        tree = state.tree
        from = _basis_log_marginal(s, _node_rows(state, tree.left[node])) +
               _basis_log_marginal(s, _node_rows(state, tree.right[node]))
        to = _basis_log_marginal(s, _node_rows(state, node))
    end
    log_accept = (to - from) + trace.log_prior_ratio + trace.log_q_reverse - trace.log_q_forward
    isnan(log_accept) && throw(NumericalStateError(
        "the log acceptance ratio of a $(trace.move) at node $node is NaN"))
    accepted = log(rand(s.rng)) < min(0.0, log_accept)
    accepted ? commit!(state, ws) : rollback!(state, ws)
    return (trace, accepted)
end

# Draw the coefficients of every leaf of tree t from their conditional.
function _basis_draw_leaves!(s::BasisBARTSampler, t::Int)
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

function _basis_sweep!(s::BasisBARTSampler)
    for t in eachindex(s.trees)
        _basis_apply_fit!(s, t, 1.0)
        _basis_structure_step!(s, t)
        _basis_draw_leaves!(s, t)
        _basis_apply_fit!(s, t, -1.0)
    end
    if s.sample_sigma2
        s.sigma2 = draw_noise_variance(s.rng, s.model.nu, s.model.lambda, length(s.residual),
            sum(abs2, s.residual))
    end
    s.nsweeps += 1
    return s
end

"""
    sample!(sampler::BasisBARTSampler, nsweeps) -> sampler

Advance a [`BasisBARTSampler`](@ref) by `nsweeps` sweeps. A sweep updates
every tree in turn: its fit is added back to the residual, its structure is
updated by one grow or prune Metropolis-Hastings step with the coefficients
integrated out, the coefficients of each leaf are drawn from their normal
conditional, and the new fit is subtracted; then the noise variance is drawn
from its inverse-gamma conditional unless `sample_sigma2 = false`.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.0:0.1:1.9), 20, 1); W = hcat(ones(20), vec(X));

julia> sampler = BasisBARTSampler(X, 1 .+ 2 .* vec(X), W; ntrees = 3, seed = 2);

julia> sample!(sampler, 5).nsweeps
5
```
"""
function sample!(s::BasisBARTSampler, nsweeps)
    count = _check_integer("nsweeps", nsweeps; min = 0)
    for _ in 1:count
        _basis_sweep!(s)
    end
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
    fitted(sampler::BasisBARTSampler)

The current fit of the forest at the training rows, in original units:
`offset + scale * basis[i, :]' * beta(X[i, :])`.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.0:0.1:1.9), 20, 1);

julia> sampler = BasisBARTSampler(X, 2 .* vec(X), ones(20); ntrees = 2, seed = 3);

julia> fitted(sampler) ≈ fill(sampler.data.transform.offset, 20)   # every leaf is zero
true
```
"""
function fitted(s::BasisBARTSampler)
    f = _basis_forest_fit((t.tree for t in s.trees), s.coefficients, s.data.bins, s.basis)
    return [mean_to_original(s.data.transform, x) for x in f]
end

"""
    predict(sampler::BasisBARTSampler, X, basis)

The current fit of the forest at new rows `X` with basis rows `basis`, in
original units.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.0:0.1:1.9), 20, 1);

julia> sampler = BasisBARTSampler(X, 2 .* vec(X), ones(20); ntrees = 2, seed = 3);

julia> sample!(sampler, 3); length(predict(sampler, [0.5; 1.5;;], [1.0, 1.0]))
2
```
"""
function predict(s::BasisBARTSampler, X::AbstractMatrix, basis)
    bins = bin_predictors(s.data, X)
    W = _basis_matrix(basis, size(bins, 1))
    size(W, 2) == size(s.basis, 2) || throw(ArgumentError(
        "basis must have the $(size(s.basis, 2)) columns of the training basis, got $(size(W, 2))"))
    f = _basis_forest_fit((t.tree for t in s.trees), s.coefficients, bins, W)
    return [mean_to_original(s.data.transform, x) for x in f]
end

# ─── Retained draws ──────────────────────────────────────────────────────

"""
    BasisBARTFit

What [`basis_bart`](@ref) returns: the retained draws of one chain of
[`BasisBARTSampler`](@ref).

- `data`: the training [`BARTData`](@ref) (grid and response transform).
- `trees`, `coefficients`: per draw, the tree structures and the matrices of
  leaf coefficients (`d x nodes`, transformed scale) of every tree.
- `sigma`: per draw, the noise standard deviation in original units.
- `leaf_covariance`: the prior covariance of a leaf's coefficients in
  original units.
- `basis`: the training basis.
- `seed`, `nsave`, `nburn`, `nthin`.

Use `predict(fit, X, basis)`, [`basis_coefficients`](@ref),
[`fitted`](@ref fitted(::BasisBARTFit)) and [`sigma`](@ref).

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.0:0.05:0.95), 20, 1); w = collect(1.0:20.0);

julia> fit = basis_bart(X, 3 .* w, w; ntrees = 4, nsave = 10, nburn = 10, seed = 9);

julia> fit.nsave, length(fit.trees[1]), size(fit.basis)
(10, 4, (20, 1))
```
"""
struct BasisBARTFit
    data::BARTData{Float64}
    trees::Vector{Vector{Tree{Float64}}}
    coefficients::Vector{Vector{Matrix{Float64}}}
    sigma::Vector{Float64}
    leaf_covariance::Matrix{Float64}
    basis::Matrix{Float64}
    seed::Union{Nothing,UInt64}
    nsave::Int
    nburn::Int
    nthin::Int
end

function Base.show(io::IO, fit::BasisBARTFit)
    print(io, "BasisBARTFit(", fit.nsave, " draws, ", length(first(fit.trees)), " trees, ",
        size(fit.basis, 2), " basis columns)")
    return nothing
end

"""
    basis_bart(X, y, basis; nsave = 1000, nburn = 1000, nthin = 1, kwargs...) -> BasisBARTFit

Fit BART with leaf regression on `basis` ([`BasisBARTSampler`](@ref), whose
keywords are accepted): one chain, `nburn` sweeps discarded, then `nsave`
draws kept, one every `nthin` sweeps, as in [`bart`](@ref). Without `seed`
or `rng` the run is unseeded and the seed it drew is recorded in the fit.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.0:0.025:0.975), 40, 1); w = repeat([-1.0, 1.0], 20);

julia> y = ifelse.(vec(X) .< 0.5, 2.0, -2.0) .* w;     # the slope on w changes sign at 0.5

julia> fit = basis_bart(X, y, w; ntrees = 10, nsave = 200, nburn = 200, seed = 4)
BasisBARTFit(200 draws, 10 trees, 1 basis columns)

julia> slope = dropdims(sum(basis_coefficients(fit, [0.2; 0.8;;]); dims = 3); dims = 3) ./ 200;

julia> slope[1, 1] > 1.5 && slope[1, 2] < -1.5
true
```
"""
function basis_bart(X::AbstractMatrix, y::AbstractVector, basis; nsave = 1000,
    nburn = 1000, nthin = 1, kwargs...)
    draws = _check_integer("nsave", nsave; min = 1)
    warmup = _check_integer("nburn", nburn; min = 0)
    step = _check_integer("nthin", nthin; min = 1)
    s = BasisBARTSampler(X, y, basis; kwargs...)
    sample!(s, warmup)
    scale = Float64(s.data.transform.scale)
    trees = Vector{Vector{Tree{Float64}}}(undef, draws)
    coefficients = Vector{Vector{Matrix{Float64}}}(undef, draws)
    sigmas = Vector{Float64}(undef, draws)
    for k in 1:draws
        sample!(s, step)
        trees[k] = [deepcopy(t.tree) for t in s.trees]
        coefficients[k] = [copy(beta) for beta in s.coefficients]
        sigmas[k] = sqrt(s.sigma2) * scale
    end
    return BasisBARTFit(s.data, trees, coefficients, sigmas, s.leaf_covariance .* scale^2,
        copy(s.basis), s.seed, draws, warmup, step)
end

"""
    basis_coefficients(fit::BasisBARTFit, X) -> Array{Float64,3}

The draws of the coefficient function `beta(x) = sum_t beta_t(x)` at the rows
of `X`, in original units (response units per unit of the basis), as an
array of size `(d, nrows, nsave)`. The fitted mean at `x` with basis row
`w` is the response offset plus `w' * beta(x)`.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.0:0.05:0.95), 20, 1); w = collect(1.0:20.0);

julia> fit = basis_bart(X, 3 .* w, w; ntrees = 4, nsave = 5, nburn = 5, seed = 5);

julia> size(basis_coefficients(fit, X))
(1, 20, 5)
```
"""
basis_coefficients(fit::BasisBARTFit, X::AbstractMatrix) =
    _basis_coefficient_draws(fit, bin_predictors(fit.data, X))

function _basis_coefficient_draws(fit::BasisBARTFit, bins::AbstractMatrix)
    n = size(bins, 1)
    d = size(fit.basis, 2)
    scale = Float64(fit.data.transform.scale)
    out = zeros(d, n, fit.nsave)
    for k in 1:fit.nsave, (tree, beta) in zip(fit.trees[k], fit.coefficients[k]), i in 1:n
        leaf = leaf_node(tree, bins, i)
        for a in 1:d
            out[a, i, k] += scale * beta[a, leaf]
        end
    end
    return out
end

"""
    predict(fit::BasisBARTFit, X, basis)

The posterior mean of the fitted mean at the rows of `X` with basis rows
`basis`, in original units: the average over the draws of
`offset + basis[i, :]' * beta(X[i, :])`.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.0:0.05:0.95), 20, 1); w = collect(1.0:20.0);

julia> fit = basis_bart(X, 3 .* w, w; ntrees = 4, nsave = 50, nburn = 50, seed = 6);

julia> length(predict(fit, X, w))
20
```
"""
predict(fit::BasisBARTFit, X::AbstractMatrix, basis) =
    _basis_posterior_mean(fit, bin_predictors(fit.data, X), basis)

function _basis_posterior_mean(fit::BasisBARTFit, bins::AbstractMatrix, basis)
    beta = _basis_coefficient_draws(fit, bins)
    W = _basis_matrix(basis, size(beta, 2))
    size(W, 2) == size(fit.basis, 2) || throw(ArgumentError(
        "basis must have the $(size(fit.basis, 2)) columns of the training basis, got $(size(W, 2))"))
    out = fill(Float64(fit.data.transform.offset), size(W, 1))
    for k in 1:fit.nsave, i in axes(W, 1)
        f = 0.0
        for a in axes(W, 2)
            f += W[i, a] * beta[a, i, k]
        end
        out[i] += f / fit.nsave
    end
    return out
end

"""
    fitted(fit::BasisBARTFit)

The posterior mean of the fitted mean at the training rows and the training
basis, in original units: `predict(fit, X, basis)` with the data the fit was
made from.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.0:0.05:0.95), 20, 1); w = collect(1.0:20.0);

julia> fit = basis_bart(X, 3 .* w, w; ntrees = 4, nsave = 20, nburn = 20, seed = 7);

julia> length(fitted(fit))
20
```
"""
fitted(fit::BasisBARTFit) = _basis_posterior_mean(fit, fit.data.bins, fit.basis)

"""
    sigma(fit::BasisBARTFit)

The draws of the noise standard deviation, in original units.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.0:0.05:0.95), 20, 1); w = collect(1.0:20.0);

julia> fit = basis_bart(X, 3 .* w, w; ntrees = 4, nsave = 10, nburn = 10, seed = 8);

julia> length(sigma(fit)), all(>(0), sigma(fit))
(10, true)
```
"""
sigma(fit::BasisBARTFit) = copy(fit.sigma)
