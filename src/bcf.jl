# Bayesian causal forests (milestone M7, part 4): the native model.
#
# Written for this package from Hahn, Murray and Carvalho (2020), "Bayesian
# regression tree models for causal inference: regularization, confounding,
# and heterogeneous effects", Bayesian Analysis 15(3), 965-1056, sections 3
# and 5: the response is the sum of a prognostic function and a treatment
# effect times the treatment,
#
#     y_i = mu(x_i, pi_i) + tau(x_i) z_i + e_i,   e_i ~ N(0, sigma2),
#
# with independent BART priors on `mu` (whose predictors include an estimate
# `pi` of the propensity) and on `tau` (with a stronger depth penalty and its
# own leaf scale). StochTree 0.4.5's `bcf()` fits the same model; here it is a
# Gibbs scheme of two blocks on the transformed scale of `bart`:
#
#   1. the trees of `mu` and `sigma2` given `tau`: one sweep of a `BARTSampler`
#      on predictors `[X pi]` whose offset is `tau(x_i) z_i` (`set_offset!`),
#      which draws `sigma2` from its conditional at the end of the sweep;
#   2. the trees of `tau` given `mu` and `sigma2`: one sweep of a
#      `BasisBARTSampler` on `X` with basis `z` and the partial residual
#      `y* - mu(x)`, with `sigma2` fixed at the value of block 1.
#
# Each block is an exact conditional update of the package's (its grow/prune
# Metropolis-Hastings step and conjugate leaf draws), so the chain leaves the
# joint posterior invariant. The provenance record is
# lab/wiki/provenance/native-bcf.md.

"""
    BCFFit

The result of [`bcf`](@ref): posterior draws of the prognostic forest, of the
treatment-effect forest and of the noise standard deviation.

- `mu_data`, `tau_data`: the [`BARTData`](@ref) of the two forests (the
  prognostic forest's predictors are `[X propensity]` when a propensity was
  given, else `X`).
- `with_propensity`: whether the propensity is a predictor of the prognostic
  forest.
- `mu_trees`: one vector of trees per kept draw (leaf values on the
  transformed scale); `tau_trees` and `tau_coefficients`: the treatment
  forest's trees and, per tree, the coefficient of every node (transformed
  scale per unit of treatment).
- `treatment`: the training treatment.
- `sigma`: the noise standard deviation per draw, in the units of the
  response.
- `seed`, `nsave`, `nburn`, `nthin`.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.01:0.02:0.99), 50, 1); z = repeat([0.0, 1.0], 25);

julia> fit = bcf(X, z, vec(X) .+ 2 .* z; propensity = nothing, ntrees_mu = 5, ntrees_tau = 3,
           nsave = 10, nburn = 10, seed = 1);

julia> fit isa BCFFit, length(fit.sigma), length(fit.tau_trees[1])
(true, 10, 3)
```
"""
struct BCFFit
    mu_data::BARTData{Float64}
    tau_data::BARTData{Float64}
    with_propensity::Bool
    mu_trees::Vector{Vector{Tree{Float64}}}
    tau_trees::Vector{Vector{Tree{Float64}}}
    tau_coefficients::Vector{Vector{Vector{Float64}}}
    treatment::Vector{Float64}
    sigma::Vector{Float64}
    seed::Union{Nothing,UInt64}
    nsave::Int
    nburn::Int
    nthin::Int
end

function Base.show(io::IO, fit::BCFFit)
    print(io, "BCFFit(", fit.nsave, " draws, ", length(first(fit.mu_trees)),
        " prognostic trees, ", length(first(fit.tau_trees)), " treatment trees)")
    return nothing
end

function _bcf_vector(name::AbstractString, values, n::Int)
    values isa AbstractVector || throw(ArgumentError(
        "$name must be a vector with one element per row, got $(typeof(values))"))
    length(values) == n || throw(ArgumentError(
        "$name must have one element per row ($n), got $(length(values))"))
    out = Vector{Float64}(undef, n)
    for (i, v) in enumerate(values)
        (v isa Real && !(v isa Bool) && isfinite(v)) || throw(ArgumentError(
            "$name must hold finite real numbers, got $(repr(v)) at $i"))
        out[i] = Float64(v)
    end
    return out
end

"""
    bcf(X, Z, y; propensity, ntrees_mu = 200, ntrees_tau = 50, nsave = 1000,
        nburn = 1000, nthin = 1, k_mu = 2.0, alpha_mu = 0.95, beta_mu = 2.0,
        k_tau = 2.0, alpha_tau = 0.25, beta_tau = 3.0, min_leaf_n = 1,
        max_depth_mu = nothing, max_depth_tau = nothing, nu = 3.0,
        calibration_q = 0.9, sigest = nothing, seed = nothing, rng = nothing)
        -> BCFFit

Fit a Bayesian causal forest (Hahn, Murray and Carvalho 2020):

    y_i = mu(x_i, pi_i) + tau(x_i) z_i + e_i,   e_i ~ N(0, sigma²),

with a prognostic forest `mu` of `ntrees_mu` trees and a treatment-effect
forest `tau` of `ntrees_tau` trees, each with the package's tree prior
(`alpha_*`, `beta_*`, `min_leaf_n`, `max_depth_*`) and leaf prior
`N(0, 0.25 / (k_* ^2 ntrees_*))` on the transformed scale of [`bart`](@ref),
and the noise prior of `bart` (`nu`, `calibration_q`, `sigest`). The defaults
of the treatment forest (fewer trees, `alpha = 0.25`, `beta = 3`) shrink it
towards a homogeneous effect, as in the paper and in StochTree's `bcf()`.

`Z` is one treatment column, binary (0/1) or continuous; `tau(x)` is then the
effect of one unit of treatment. `propensity` is a required keyword: a
vector of estimated propensities (or, for a continuous treatment, of
`E[Z | X]`) that becomes a predictor of the prognostic forest, or `nothing`,
which states that none is used. The package fits no propensity model.

A sweep updates the prognostic trees and `sigma²` given the treatment term,
then the treatment trees given the prognostic fit and `sigma²`. `nburn`
sweeps are discarded and `nsave` kept, one every `nthin`. Without `seed` or
`rng` the run is unseeded and the drawn seed recorded.

Read the fit with [`cate`](@ref) (conditional average treatment effects),
[`ate`](@ref), `predict(fit, X, Z; propensity)` and `fitted(fit)`.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.005:0.01:0.995), 100, 1); z = repeat([0.0, 1.0], 50);

julia> y = sin.(3 .* vec(X)) .+ (1 .+ vec(X)) .* z .+ 0.1 .* cos.(97 .* (1:100));

julia> fit = bcf(X, z, y; propensity = fill(0.5, 100), ntrees_mu = 20, ntrees_tau = 10,
           nsave = 200, nburn = 200, seed = 1)
BCFFit(200 draws, 20 prognostic trees, 10 treatment trees)

julia> effect = vec(sum(cate(fit, [0.1; 0.9;;]); dims = 2)) ./ 200;

julia> effect[2] > effect[1]
true
```
"""
function bcf(X::AbstractMatrix, Z::AbstractVector, y::AbstractVector; propensity,
    ntrees_mu = 200, ntrees_tau = 50, nsave = 1000, nburn = 1000, nthin = 1, k_mu = 2.0,
    alpha_mu = 0.95, beta_mu = 2.0, k_tau = 2.0, alpha_tau = 0.25, beta_tau = 3.0,
    min_leaf_n = 1, max_depth_mu = nothing, max_depth_tau = nothing, nu = 3.0,
    calibration_q = 0.9, sigest = nothing, seed = nothing, rng = nothing)
    draws = _check_integer("nsave", nsave; min = 1)
    warmup = _check_integer("nburn", nburn; min = 0)
    step = _check_integer("nthin", nthin; min = 1)
    n = size(X, 1)
    z = _bcf_vector("Z", Z, n)
    Xmu = if propensity === nothing
        X
    else
        hcat(Matrix{Float64}(X), _bcf_vector("propensity", propensity, n))
    end
    stream, realized_seed = _resolve_stream(seed, rng, 1)
    mu = BARTSampler(Xmu, y; ntrees = ntrees_mu, k = k_mu, alpha = alpha_mu, beta = beta_mu,
        min_leaf_n = min_leaf_n, max_depth = max_depth_mu, nu = nu,
        calibration_q = calibration_q, sigest = sigest, rng = stream)
    tau = BasisBARTSampler(X, y, z; ntrees = ntrees_tau, k = k_tau, alpha = alpha_tau,
        beta = beta_tau, min_leaf_n = min_leaf_n, max_depth = max_depth_tau, nu = nu,
        calibration_q = calibration_q, sigest = mu.sigest, sample_sigma2 = false,
        initial_sigma2 = Float64(mu.sigma2), rng = stream)
    transform = mu.data.transform
    (transform.offset == tau.data.transform.offset && transform.scale == tau.data.transform.scale) ||
        throw(ArgumentError("the two forests transform the response differently"))
    scale = Float64(transform.scale)
    ystar = tau.data.y
    mu_fit = zeros(n)
    tau_fit = zeros(n)
    offset = zeros(n)
    function sweep!()
        for i in 1:n
            offset[i] = scale * tau_fit[i]
        end
        set_offset!(mu, offset)
        sample!(mu, 1)
        for i in 1:n
            mu_fit[i] = Float64(mu.target[i] - mu.residual[i])
            tau.residual[i] = ystar[i] - mu_fit[i] - tau_fit[i]
        end
        tau.sigma2 = Float64(mu.sigma2)
        sample!(tau, 1)
        for i in 1:n
            tau_fit[i] = ystar[i] - mu_fit[i] - tau.residual[i]
        end
        return nothing
    end
    for _ in 1:warmup
        sweep!()
    end
    mu_trees = Vector{Vector{Tree{Float64}}}(undef, draws)
    tau_trees = Vector{Vector{Tree{Float64}}}(undef, draws)
    tau_coefficients = Vector{Vector{Vector{Float64}}}(undef, draws)
    sigma = Vector{Float64}(undef, draws)
    for d in 1:draws
        for _ in 1:step
            sweep!()
        end
        mu_trees[d] = [deepcopy(t.tree) for t in mu.trees]
        tau_trees[d] = [deepcopy(t.tree) for t in tau.trees]
        tau_coefficients[d] = [tau.coefficients[t][1, :] for t in eachindex(tau.trees)]
        sigma[d] = sqrt(Float64(mu.sigma2)) * scale
    end
    return BCFFit(mu.data, tau.data, propensity !== nothing, mu_trees, tau_trees,
        tau_coefficients, z, sigma, realized_seed, draws, warmup, step)
end

# The treatment effect (transformed scale per unit of treatment) of draw d at
# row i of `bins`.
function _bcf_tau(fit::BCFFit, d::Int, bins::AbstractMatrix, i::Int)
    total = 0.0
    for (tree, beta) in zip(fit.tau_trees[d], fit.tau_coefficients[d])
        total += beta[leaf_node(tree, bins, i)]
    end
    return total
end

function _bcf_mu(fit::BCFFit, d::Int, bins::AbstractMatrix, i::Int)
    total = 0.0
    for tree in fit.mu_trees[d]
        total += tree.value[leaf_node(tree, bins, i)]
    end
    return total
end

function _bcf_tau_draws(fit::BCFFit, bins::AbstractMatrix)
    scale = Float64(fit.tau_data.transform.scale)
    out = Matrix{Float64}(undef, size(bins, 1), fit.nsave)
    for d in 1:fit.nsave, i in axes(bins, 1)
        out[i, d] = scale * _bcf_tau(fit, d, bins, i)
    end
    return out
end

"""
    cate(fit::BCFFit, X) -> Matrix{Float64}
    cate(fit::BCFFit) -> Matrix{Float64}

Draws of the conditional average treatment effect `tau(x)` at the rows of `X`
(the training rows when `X` is omitted), in units of the response per unit of
treatment, one column per draw. The treatment forest does not use the
propensity, so none is needed.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.01:0.02:0.99), 50, 1); z = repeat([0.0, 1.0], 25);

julia> fit = bcf(X, z, vec(X) .+ 2 .* z; propensity = nothing, ntrees_mu = 5, ntrees_tau = 3,
           nsave = 10, nburn = 10, seed = 2);

julia> size(cate(fit, X[1:4, :])), size(cate(fit))
((4, 10), (50, 10))
```
"""
cate(fit::BCFFit, X::AbstractMatrix) = _bcf_tau_draws(fit, bin_predictors(fit.tau_data, X))
cate(fit::BCFFit) = _bcf_tau_draws(fit, fit.tau_data.bins)

"""
    ate(fit::BCFFit; rows = :) -> Vector{Float64}

Draws of the average treatment effect over the training rows `rows` (all by
default): for every kept draw, the mean of [`cate`](@ref) over those rows (the
sample average treatment effect). Pass, for example, the indices of the
treated rows for the effect on the treated.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.01:0.02:0.99), 50, 1); z = repeat([0.0, 1.0], 25);

julia> fit = bcf(X, z, vec(X) .+ 2 .* z; propensity = nothing, ntrees_mu = 5, ntrees_tau = 3,
           nsave = 10, nburn = 10, seed = 3);

julia> length(ate(fit)), length(ate(fit; rows = findall(==(1), z)))
(10, 10)
```
"""
function ate(fit::BCFFit; rows = Colon())
    draws = cate(fit)[rows, :]
    size(draws, 1) >= 1 || throw(ArgumentError("rows selects no training row"))
    return vec(sum(draws; dims = 1)) ./ size(draws, 1)
end

"""
    predict(fit::BCFFit, X, Z; propensity) -> Vector{Float64}

The posterior mean of `mu(x, pi) + tau(x) z` at the rows of `X` with
treatment `Z`, in the units of the response. `propensity` must be given if
and only if the fit used one.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.01:0.02:0.99), 50, 1); z = repeat([0.0, 1.0], 25);

julia> fit = bcf(X, z, vec(X) .+ 2 .* z; propensity = fill(0.5, 50), ntrees_mu = 5,
           ntrees_tau = 3, nsave = 10, nburn = 10, seed = 4);

julia> length(predict(fit, X[1:3, :], [0.0, 1.0, 1.0]; propensity = fill(0.5, 3)))
3
```
"""
function predict(fit::BCFFit, X::AbstractMatrix, Z::AbstractVector; propensity)
    n = size(X, 1)
    z = _bcf_vector("Z", Z, n)
    fit.with_propensity == (propensity !== nothing) || throw(ArgumentError(
        fit.with_propensity ? "this fit used a propensity: supply propensity" :
        "this fit used no propensity: pass propensity = nothing"))
    Xmu = propensity === nothing ? X :
          hcat(Matrix{Float64}(X), _bcf_vector("propensity", propensity, n))
    return _bcf_mean(fit, bin_predictors(fit.mu_data, Xmu), bin_predictors(fit.tau_data, X), z)
end

function _bcf_mean(fit::BCFFit, mu_bins, tau_bins, z)
    transform = fit.mu_data.transform
    out = zeros(length(z))
    for d in 1:fit.nsave, i in eachindex(z)
        f = _bcf_mu(fit, d, mu_bins, i) + _bcf_tau(fit, d, tau_bins, i) * z[i]
        out[i] += mean_to_original(transform, f) / fit.nsave
    end
    return out
end

"""
    fitted(fit::BCFFit) -> Vector{Float64}

The posterior mean of `mu(x, pi) + tau(x) z` at the training rows, in the
units of the response.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.01:0.02:0.99), 50, 1); z = repeat([0.0, 1.0], 25);

julia> fit = bcf(X, z, vec(X) .+ 2 .* z; propensity = nothing, ntrees_mu = 5, ntrees_tau = 3,
           nsave = 10, nburn = 10, seed = 5);

julia> length(fitted(fit))
50
```
"""
fitted(fit::BCFFit) = _bcf_mean(fit, fit.mu_data.bins, fit.tau_data.bins, fit.treatment)

"""
    sigma(fit::BCFFit) -> Vector{Float64}

The draws of the noise standard deviation, in the units of the response.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.01:0.02:0.99), 50, 1); z = repeat([0.0, 1.0], 25);

julia> fit = bcf(X, z, vec(X) .+ 2 .* z; propensity = nothing, ntrees_mu = 5, ntrees_tau = 3,
           nsave = 10, nburn = 10, seed = 6);

julia> length(sigma(fit))
10
```
"""
sigma(fit::BCFFit) = copy(fit.sigma)
