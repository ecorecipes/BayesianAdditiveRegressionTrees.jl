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
#      `BasisSampler` on `X` with basis `z` and the partial residual
#      `y* - mu(x)`, with `sigma2` fixed at the value of block 1.
#
# Each block is an exact conditional update of the package's (its grow/prune
# Metropolis-Hastings step and conjugate leaf draws), so the chain leaves the
# joint posterior invariant. With `sample_leaf_scale_mu` (`_tau`) each block
# ends with a draw of its forest's leaf variance from its inverse-gamma
# conditional given that forest's leaves (src/leafscale.jl), which is again
# an exact conditional update. The provenance record is
# lab/wiki/provenance/native-bcf.md.
#
# Adaptive coding (backlog gap 22; Hahn, Murray and Carvalho 2020, section
# 5.3, and Krantsevich, He and Hahn 2023, section 3.1, the XBCF model): with
# `adaptive_coding = true` the treatment is binary and the model is
#
#     y_i = mu(x_i, pi_i) + b_{z_i} tau~(x_i) + e_i,   b_0, b_1 ~ N(0, 1/2),
#
# with the effect tau(x) = (b_1 - b_0) tau~(x). The treatment forest is the
# same `BasisSampler` with basis b_{z_i} (its leaves are tau~), and a third
# block draws b_0 and b_1 from their independent normal conditionals given
# both forests and sigma2 (`_bcf_draw_coding!`), again an exact conditional
# update. Derivation: lab/wiki/provenance/xbart-gfr-options.md.
#
# Variances by arm (backlog gap 22; Krantsevich, He and Hahn 2023, section
# 3.1, the XBCF model, and the last update of section 3.2.1): with
# `arm_variances = true` the noise of row i has variance sigma_{z_i}^2 / w_i,
# one variance per arm, each with the noise prior of the common variance.
# The two forest blocks are unchanged given the variances (they run with
# sigma2 = sigma_0^2 and precisions w_i sigma_0^2 / sigma_{z_i}^2), and the
# variances are drawn after the prognostic block from their independent
# inverse-gamma conditionals (`_bcf_draw_arm_variances!`) in place of the
# common variance that block draws, an exact conditional update.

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
  The draws of chain `c` are `(c - 1) * nsave + 1` to `c * nsave`.
- `sigma`: the noise standard deviation in the units of the response,
  `nsave × nchains`.
- `weights`, `weight_convention`: the observation weights as supplied (empty
  and `:none` without weights).
- `seed`, `nsave`, `nburn`, `nthin`, `nchains`.
- `mu_leaf_prior`, `tau_leaf_prior`: with `sample_leaf_scale_mu`
  (`sample_leaf_scale_tau`), the realized `(shape, scale)` of the
  inverse-gamma prior of that forest's leaf variance on the transformed
  scale, and `mu_leaf_variance`, `tau_leaf_variance` its `nsave × nchains`
  draws; `nothing` for a fixed leaf scale. Read them with
  [`leaf_scale`](@ref leaf_scale(::BCFFit, ::Symbol)).
- `ngfr`, `num_features_subsample_mu`, `num_features_subsample_tau`: the
  grow-from-root warm-start sweeps per chain and the feature subsamples of
  the two forests (`0` and `nothing` without them).
- `nosplit_penalty_mu`, `nosplit_penalty_tau`: XBART's multipliers of the
  "no split" weight in the grow-from-root sweeps of either forest (`1.0`
  without them).
- `arm_variances`: whether the noise variance differs between the arms;
  `sigma` is then the control arm's noise standard deviation and `sigma1`
  the treated arm's (`nothing` otherwise).
- `adaptive_coding`: whether the treatment coding was learned; `b0` and `b1`
  are then the `nsave × nchains` draws of the coding of the control and of
  the treated arm (`nothing` otherwise), the treatment forest's coefficients
  are those of `tau~`, and the effect is `(b1 - b0) tau~(x)`.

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
    sigma::Matrix{Float64}
    weights::Vector{Float64}
    weight_convention::Symbol
    seed::Union{Nothing,UInt64}
    nsave::Int
    nburn::Int
    nthin::Int
    nchains::Int
    mu_leaf_prior::Union{Nothing,Tuple{Float64,Float64}}
    tau_leaf_prior::Union{Nothing,Tuple{Float64,Float64}}
    mu_leaf_variance::Union{Nothing,Matrix{Float64}}
    tau_leaf_variance::Union{Nothing,Matrix{Float64}}
    # Grow-from-root warm-start sweeps per chain and the feature subsamples
    # of the two forests (fit format 5).
    ngfr::Int
    num_features_subsample_mu::Union{Nothing,Int}
    num_features_subsample_tau::Union{Nothing,Int}
    # Backlog gap 22 (fit format 6): XBART's no-split multipliers of the two
    # forests' grow-from-root sweeps, and the adaptive treatment coding with
    # its draws of b0 and b1.
    nosplit_penalty_mu::Float64
    nosplit_penalty_tau::Float64
    adaptive_coding::Bool
    b0::Union{Nothing,Matrix{Float64}}
    b1::Union{Nothing,Matrix{Float64}}
    # Gap 22 (fit format 6): one noise variance per arm; `sigma` then holds
    # the control arm's draws and `sigma1` the treated arm's.
    arm_variances::Bool
    sigma1::Union{Nothing,Matrix{Float64}}
end

function Base.show(io::IO, fit::BCFFit)
    print(io, "BCFFit(", _draws_label(fit.nsave, fit.nchains), ", ",
        length(first(fit.mu_trees)),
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
        nburn = 1000, nthin = 1, nchains = 1, k_mu = 2.0, alpha_mu = 0.95,
        beta_mu = 2.0, k_tau = 2.0, alpha_tau = 0.25, beta_tau = 3.0, min_leaf_n = 1,
        max_depth_mu = nothing, max_depth_tau = nothing, nu = 3.0,
        calibration_q = 0.9, sigest = nothing, weights = nothing,
        weight_convention = :precision, sample_leaf_scale_mu = false,
        sample_leaf_scale_tau = false, ngfr = 0, num_features_subsample_mu = nothing,
        num_features_subsample_tau = nothing, nosplit_penalty_mu = 1.0,
        nosplit_penalty_tau = 1.0, adaptive_coding = false, arm_variances = false,
        seed = nothing, rng = nothing) -> BCFFit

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

Known observation weights (`weights`, `weight_convention`, as for
[`bart`](@ref)) scale the noise variance of each observation; both forests'
conditionals and that of `sigma²` are weighted. They are precision weights,
not frequency weights: the conditional of `sigma²` has shape `(nu + n)/2`
with `n` the number of rows, so integer weights do not reproduce a fit to
rows repeated that many times.

`sample_leaf_scale_mu` and `sample_leaf_scale_tau` (`false`, `true` or an
[`InverseGammaLeafScale`](@ref)) give the leaf variance of the prognostic
or the treatment forest an inverse-gamma prior, drawn at every sweep from
its conditional given that forest's leaves; the default prior has shape 1.5
and harmonic mean the fixed leaf variance above, and a given `scale` is in
squared response units (per squared unit of treatment for `tau`). This is
StochTree's `sample_sigma2_leaf` of `bcf()` (on for the prognostic forest
and off for the treatment forest by default there) with the package's
calibration. The half-Cauchy and half-normal scale priors of Hahn, Murray
and Carvalho (2020) are not implemented.

A sweep updates the prognostic trees and `sigma²` given the treatment term,
then the treatment trees given the prognostic fit and `sigma²`. With
`ngfr > 0` each chain first runs `ngfr` grow-from-root sweeps
([`grow_from_root!`](@ref)), the same two blocks with every tree regrown from
the root (the treatment trees' split weights integrate each leaf's effect
out); they are an approximate warm start and are never kept.
`num_features_subsample_mu` and `num_features_subsample_tau` subsample the
predictors of each regrown tree of either forest (the prognostic forest's
predictors include the propensity). `nosplit_penalty_mu` and
`nosplit_penalty_tau` multiply the weight of "no split" in those sweeps
(XBART's no-split penalty; see [`grow_from_root!`](@ref)); they change the
warm start, not the posterior. Grow-from-root sweeps cannot be combined
with a sampled leaf scale.

`adaptive_coding = true` (binary treatment only) replaces `tau(x) z` by
`b_z tau~(x)` with `b_0, b_1 ~ N(0, 1/2)` independently (the adaptive coding
of Hahn, Murray and Carvalho 2020, section 5.3, which XBCF uses, Krantsevich,
He and Hahn 2023): the effect is `(b_1 - b_0) tau~(x)`, whose prior no longer
depends on which arm is labelled treated. `tau~` has the treatment forest's
prior and `b_0`, `b_1` are drawn at every sweep from their normal
conditionals, an exact Gibbs step; each chain starts from `b_0 = -1/2`,
`b_1 = 1/2`. The draws are kept in `fit.b0` and `fit.b1`; [`cate`](@ref),
`predict` and the other verbs include them.

`arm_variances = true` (binary treatment only) gives each arm its own noise
variance, `e_i ~ N(0, sigma_{z_i}^2)`, as XBCF does (Krantsevich, He and Hahn
2023, section 3.1); both variances have the noise prior of the common one
(`nu`, `calibration_q`, `sigest`) and are drawn at every sweep from their
inverse-gamma conditionals. `fit.sigma` then holds the control arm's draws
and `fit.sigma1` the treated arm's, and the predictive verbs add the noise
of each row's arm. `nchains`
chains are run, in parallel when Julia has several threads, each with
`nburn` sweeps discarded and `nsave` kept, one every `nthin`; a seed alone
reproduces the run. Without `seed` or `rng` the run is unseeded and the
drawn seed recorded.

Read the fit with [`cate`](@ref) (conditional average treatment effects),
[`ate`](@ref), `predict(fit, X, Z; propensity)`, `fitted(fit)`, `sigma`,
`credible_interval`, `posterior_predictive` and `predictive_interval`.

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
    ntrees_mu = 200, ntrees_tau = 50, nsave = 1000, nburn = 1000, nthin = 1, nchains = 1,
    k_mu = 2.0, alpha_mu = 0.95, beta_mu = 2.0, k_tau = 2.0, alpha_tau = 0.25,
    beta_tau = 3.0, min_leaf_n = 1, max_depth_mu = nothing, max_depth_tau = nothing,
    nu = 3.0, calibration_q = 0.9, sigest = nothing, weights = nothing,
    weight_convention = :precision, sample_leaf_scale_mu = false,
    sample_leaf_scale_tau = false, ngfr = 0, num_features_subsample_mu = nothing,
    num_features_subsample_tau = nothing, nosplit_penalty_mu = 1.0, nosplit_penalty_tau = 1.0,
    adaptive_coding = false, arm_variances = false, seed = nothing, rng = nothing)
    draws = _check_integer("nsave", nsave; min = 1)
    warmup = _check_integer("nburn", nburn; min = 0)
    step = _check_integer("nthin", nthin; min = 1)
    chains = _check_integer("nchains", nchains; min = 1)
    n = size(X, 1)
    z = _bcf_vector("Z", Z, n)
    adaptive_coding isa Bool || throw(ArgumentError(
        "adaptive_coding must be true or false, got $(repr(adaptive_coding))"))
    arm_variances isa Bool || throw(ArgumentError(
        "arm_variances must be true or false, got $(repr(arm_variances))"))
    for (flag, name) in ((adaptive_coding, "adaptive_coding"), (arm_variances, "arm_variances"))
        flag || continue
        bad = findfirst(t -> !(t == 0.0 || t == 1.0), z)
        bad === nothing || throw(ArgumentError("$name needs a binary (0/1) " *
            "treatment, got Z[$bad] = $(z[bad])"))
    end
    # The basis of the treatment forest: z, or b_{z_i} from b0 = -1/2,
    # b1 = 1/2 with adaptive coding.
    basis0 = adaptive_coding ? [t == 1.0 ? 0.5 : -0.5 for t in z] : z
    Xmu = if propensity === nothing
        X
    else
        hcat(Matrix{Float64}(X), _bcf_vector("propensity", propensity, n))
    end
    streams, realized_seed = _chain_streams(seed, rng, chains)
    weight_kw = (weights = weights, weight_convention = weight_convention)
    function make_samplers(stream)
        mu = BARTSampler(Xmu, y; ntrees = ntrees_mu, k = k_mu, alpha = alpha_mu,
            beta = beta_mu, min_leaf_n = min_leaf_n, max_depth = max_depth_mu, nu = nu,
            calibration_q = calibration_q, sigest = sigest, rng = stream,
            sample_leaf_scale = sample_leaf_scale_mu, weight_kw...)
        tau = BasisSampler(X, y, basis0; ntrees = ntrees_tau, k = k_tau, alpha = alpha_tau,
            beta = beta_tau, min_leaf_n = min_leaf_n, max_depth = max_depth_tau, nu = nu,
            calibration_q = calibration_q, sigest = mu.sigest, sample_sigma2 = false,
            initial_sigma2 = Float64(mu.sigma2), rng = stream,
            sample_leaf_scale = sample_leaf_scale_tau, weight_kw...)
        transform = mu.data.transform
        (transform.offset == tau.data.transform.offset &&
         transform.scale == tau.data.transform.scale) ||
            throw(ArgumentError("the two forests transform the response differently"))
        return (mu, tau)
    end
    first_pair = make_samplers(streams[1])
    warm = _check_integer("ngfr", ngfr; min = 0)
    _check_subsample_needs_gfr("num_features_subsample_mu", num_features_subsample_mu, warm)
    _check_subsample_needs_gfr("num_features_subsample_tau", num_features_subsample_tau, warm)
    subsample_mu = _check_features_subsample("num_features_subsample_mu",
        num_features_subsample_mu, size(first_pair[1].data.bins, 2))
    subsample_tau = _check_features_subsample("num_features_subsample_tau",
        num_features_subsample_tau, size(first_pair[2].data.bins, 2))
    penalty_mu = _check_nosplit_penalty("nosplit_penalty_mu", nosplit_penalty_mu)
    penalty_tau = _check_nosplit_penalty("nosplit_penalty_tau", nosplit_penalty_tau)
    _check_penalty_needs_gfr("nosplit_penalty_mu", penalty_mu, warm)
    _check_penalty_needs_gfr("nosplit_penalty_tau", penalty_tau, warm)
    if warm > 0
        _check_gfr_sampler(first_pair[1])
        _check_gfr_basis(first_pair[2])
    end
    function run_chain(c)
        mu, tau = c == 1 ? first_pair : make_samplers(streams[c])
        scale = Float64(mu.data.transform.scale)
        ystar = tau.data.y
        mu_fit = zeros(n)
        tau_fit = zeros(n)
        offset = zeros(n)
        # One sweep of the two blocks: exact (`gfr = false`) or grow-from-root.
        mu_ws = warm > 0 ? _GFRWorkspace(mu.data; nosplit_penalty = penalty_mu) : nothing
        tau_ws = warm > 0 ?
                 _GFRKernelWorkspace(tau.data, _gfr_nstats(_basis_gfr_kernel(tau));
            nosplit_penalty = penalty_tau) : nothing
        # Adaptive coding: the current (b0, b1) and the unit-basis fit tau~.
        coding = [-0.5, 0.5]
        unit_fit = adaptive_coding ? zeros(n) : Float64[]
        # Variances by arm: the current (sigma_0^2, sigma_1^2), both starting
        # at the common initial variance, and the supplied precisions; both
        # samplers then carry per-row precisions.
        arm_sigma2 = fill(Float64(mu.sigma2), 2)
        base = Float64[]
        if arm_variances
            base = isempty(mu.workspace.weights) ? ones(n) :
                   Float64.(mu.workspace.weights)
            isempty(mu.workspace.weights) && append!(mu.workspace.weights, ones(n))
            isempty(tau.precision) && append!(tau.precision, ones(n))
        end
        function sweep!(gfr::Bool = false)
            for i in 1:n
                offset[i] = scale * tau_fit[i]
            end
            set_offset!(mu, offset)
            gfr ? _gfr_sweep!(mu, mu_ws, subsample_mu) : sample!(mu, 1)
            for i in 1:n
                mu_fit[i] = Float64(mu.target[i] - mu.residual[i])
                tau.residual[i] = ystar[i] - mu_fit[i] - tau_fit[i]
            end
            arm_variances && _bcf_draw_arm_variances!(arm_sigma2, mu, tau, base, z)
            tau.sigma2 = Float64(mu.sigma2)
            gfr ? _basis_gfr_sweep!(tau, tau_ws, subsample_tau) : sample!(tau, 1)
            if adaptive_coding
                _bcf_draw_coding!(coding, tau, unit_fit, z, ystar, mu_fit, tau_fit)
            else
                for i in 1:n
                    tau_fit[i] = ystar[i] - mu_fit[i] - tau.residual[i]
                end
            end
            return nothing
        end
        for _ in 1:warm
            sweep!(true)
        end
        for _ in 1:warmup
            sweep!()
        end
        mu_trees = Vector{Vector{Tree{Float64}}}(undef, draws)
        tau_trees = Vector{Vector{Tree{Float64}}}(undef, draws)
        tau_coefficients = Vector{Vector{Vector{Float64}}}(undef, draws)
        sigma = Vector{Float64}(undef, draws)
        sigma1 = Vector{Float64}(undef, arm_variances ? draws : 0)
        mu_leaf = Vector{Float64}(undef, mu_sampled ? draws : 0)
        tau_leaf = Vector{Float64}(undef, tau_sampled ? draws : 0)
        b0 = Vector{Float64}(undef, adaptive_coding ? draws : 0)
        b1 = Vector{Float64}(undef, adaptive_coding ? draws : 0)
        for d in 1:draws
            for _ in 1:step
                sweep!()
            end
            mu_trees[d] = [deepcopy(t.tree) for t in mu.trees]
            tau_trees[d] = [deepcopy(t.tree) for t in tau.trees]
            tau_coefficients[d] = [tau.coefficients[t][1, :] for t in eachindex(tau.trees)]
            sigma[d] = sqrt(Float64(mu.sigma2)) * scale
            arm_variances && (sigma1[d] = sqrt(arm_sigma2[2]) * scale)
            mu_sampled && (mu_leaf[d] = Float64(mu.tau2))
            tau_sampled && (tau_leaf[d] = tau.leaf_covariance[1, 1])
            if adaptive_coding
                b0[d] = coding[1]
                b1[d] = coding[2]
            end
        end
        return (mu_trees = mu_trees, tau_trees = tau_trees,
            tau_coefficients = tau_coefficients, sigma = sigma, mu_leaf = mu_leaf,
            tau_leaf = tau_leaf, b0 = b0, b1 = b1, sigma1 = sigma1)
    end
    mu0, tau0 = first_pair
    mu_sampled = _samples_leaf_variance(mu0.model)
    tau_sampled = _samples_leaf_variance(tau0.model)
    parts = _run_chains(run_chain, chains)
    mu1, tau1 = first_pair
    leaf_prior(model) = _samples_leaf_variance(model) ?
                        (model.leaf_variance_shape, model.leaf_variance_scale) : nothing
    return BCFFit(mu1.data, tau1.data, propensity !== nothing,
        _pool_chains([p.mu_trees for p in parts]), _pool_chains([p.tau_trees for p in parts]),
        _pool_chains([p.tau_coefficients for p in parts]), z,
        _chain_matrix([p.sigma for p in parts]), Vector{Float64}(mu1.raw_weights),
        mu1.weight_convention, realized_seed, draws, warmup, step, chains,
        leaf_prior(mu1.model), leaf_prior(tau1.model),
        mu_sampled ? _chain_matrix([p.mu_leaf for p in parts]) : nothing,
        tau_sampled ? _chain_matrix([p.tau_leaf for p in parts]) : nothing, warm, subsample_mu,
        subsample_tau, penalty_mu, penalty_tau, adaptive_coding,
        adaptive_coding ? _chain_matrix([p.b0 for p in parts]) : nothing,
        adaptive_coding ? _chain_matrix([p.b1 for p in parts]) : nothing, arm_variances,
        arm_variances ? _chain_matrix([p.sigma1 for p in parts]) : nothing)
end

# The variance block of `arm_variances` (file header), after the prognostic
# block: from the residual r_i of the full model (the prognostic sampler's,
# whose offset is the treatment term) and the supplied precisions w_i, draw
#
#     sigma_j^2 | . ~ InverseGamma((nu + n_j) / 2, (nu lambda + sum_{z_i = j} w_i r_i^2) / 2)
#
# for j = 0 then 1 (the conjugate update with the common variance's prior),
# replacing the common variance the block drew; then run both samplers with
# sigma2 = sigma_0^2 and precisions w_i sigma_0^2 / sigma_{z_i}^2.
function _bcf_draw_arm_variances!(arm_sigma2::Vector{Float64}, mu::BARTSampler,
    tau::BasisSampler, base::Vector{Float64}, z::Vector{Float64})
    r = mu.residual
    model = mu.model
    for (j, arm) in ((1, 0.0), (2, 1.0))
        count = 0
        rss = 0.0
        for i in eachindex(z)
            z[i] == arm || continue
            count += 1
            rss += base[i] * Float64(r[i])^2
        end
        arm_sigma2[j] = draw_noise_variance(mu.rng, model.nu, model.lambda, count, rss)
    end
    v0 = arm_sigma2[1]
    weights = mu.workspace.weights
    for i in eachindex(z)
        w = base[i] * (z[i] == 1.0 ? v0 / arm_sigma2[2] : 1.0)
        weights[i] = w
        tau.precision[i] = w
    end
    mu.sigma2 = v0
    return arm_sigma2
end

# The third block of an adaptive-coding sweep (file header). Given the
# treatment forest just drawn with basis b_{z_i}, compute its unit-basis fit
# tau~(x_i) (the sum of the leaf coefficients of row i), then draw
#
#     b_j | . ~ N(m_j, 1 / P_j),  P_j = 2 + sum_{z_i = j} w_i tau~_i^2 / v,
#                                 m_j = (sum_{z_i = j} w_i tau~_i r_i / v) / P_j,
#
# for j = 0 then 1, with r_i = y*_i - mu(x_i), precisions w_i and noise
# variance v (the prior N(0, 1/2) has precision 2); then set the basis to the
# new b_{z_i}, the treatment fit to b_{z_i} tau~_i and the sampler's residual
# to match.
function _bcf_draw_coding!(coding::Vector{Float64}, tau::BasisSampler,
    unit_fit::Vector{Float64}, z::Vector{Float64}, ystar::AbstractVector,
    mu_fit::Vector{Float64}, tau_fit::Vector{Float64})
    fill!(unit_fit, 0.0)
    for (t, state) in enumerate(tau.trees)
        beta = tau.coefficients[t]
        for leaf in leaves(state.tree)
            value = beta[1, leaf]
            for i in _node_rows(state, leaf)
                unit_fit[i] += value
            end
        end
    end
    v = tau.sigma2
    omega = tau.precision
    for (j, arm) in ((1, 0.0), (2, 1.0))
        P = 2.0
        S = 0.0
        for i in eachindex(z)
            z[i] == arm || continue
            w = isempty(omega) ? 1.0 : omega[i]
            u = unit_fit[i]
            P += w * u * u / v
            S += w * u * (Float64(ystar[i]) - mu_fit[i]) / v
        end
        coding[j] = S / P + randn(tau.rng) / sqrt(P)
    end
    W = tau.basis
    for i in eachindex(z)
        b = z[i] == 1.0 ? coding[2] : coding[1]
        W[i, 1] = b
        tau_fit[i] = b * unit_fit[i]
        tau.residual[i] = Float64(ystar[i]) - mu_fit[i] - tau_fit[i]
    end
    return coding
end

"""
    leaf_scale(fit::BCFFit, forest::Symbol) -> Matrix{Float64}

The `nsave × nchains` draws of the leaf standard deviation of the
prognostic (`forest = :mu`) or treatment (`forest = :tau`) forest of a
[`bcf`](@ref) fit made with `sample_leaf_scale_mu` (`sample_leaf_scale_tau`),
on the transformed scale (multiply by `fit.mu_data.transform.scale` for
response units, per unit of treatment for `:tau`). A forest with a fixed
leaf scale raises an `ArgumentError`.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.01:0.02:0.99), 50, 1); z = repeat([0.0, 1.0], 25);

julia> fit = bcf(X, z, vec(X) .+ 2 .* z; propensity = nothing, ntrees_mu = 5, ntrees_tau = 3,
           nsave = 10, nburn = 10, seed = 1, sample_leaf_scale_mu = true);

julia> size(leaf_scale(fit, :mu))
(10, 1)

julia> leaf_scale(fit, :tau)
ERROR: ArgumentError: the tau forest of this fit has a fixed leaf scale (it was made without sample_leaf_scale_tau)
[...]
```
"""
function leaf_scale(fit::BCFFit, forest::Symbol)
    forest in (:mu, :tau) || throw(ArgumentError(
        "forest must be :mu (prognostic) or :tau (treatment), got $(repr(forest))"))
    draws = forest === :mu ? fit.mu_leaf_variance : fit.tau_leaf_variance
    draws === nothing && throw(ArgumentError("the $forest forest of this fit has a fixed " *
        "leaf scale (it was made without sample_leaf_scale_$forest)"))
    return sqrt.(draws)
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

# The coding (b0, b1) of draw d; (0, 1) without adaptive coding.
function _bcf_coding(fit::BCFFit, d::Int)
    fit.adaptive_coding || return (0.0, 1.0)
    return (fit.b0[d], fit.b1[d])
end

function _bcf_tau_draws(fit::BCFFit, bins::AbstractMatrix)
    scale = Float64(fit.tau_data.transform.scale)
    out = Matrix{Float64}(undef, size(bins, 1), length(fit.mu_trees))
    for d in eachindex(fit.mu_trees)
        if fit.adaptive_coding
            b0, b1 = _bcf_coding(fit, d)
            for i in axes(bins, 1)
                out[i, d] = scale * ((b1 - b0) * _bcf_tau(fit, d, bins, i))
            end
        else
            for i in axes(bins, 1)
                out[i, d] = scale * _bcf_tau(fit, d, bins, i)
            end
        end
    end
    return out
end

# The treatment term of draw d at row i with treatment t: tau(x) t, or
# b_t tau~(x) with adaptive coding (t is then 0 or 1).
function _bcf_treatment_term(fit::BCFFit, d::Int, bins::AbstractMatrix, i::Int, t::Float64)
    tau = _bcf_tau(fit, d, bins, i)
    fit.adaptive_coding || return tau * t
    b0, b1 = _bcf_coding(fit, d)
    return (t == 1.0 ? b1 : b0) * tau
end

"""
    cate(fit::BCFFit, X) -> Matrix{Float64}
    cate(fit::BCFFit) -> Matrix{Float64}

Draws of the conditional average treatment effect `tau(x)` at the rows of `X`
(the training rows when `X` is omitted), in units of the response per unit of
treatment, one column per draw (`nsave * nchains` columns, chain by chain).
The treatment forest does not use the propensity, so none is needed.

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
    predict(fit::BCFFit, X, Z; propensity, draws = false)

The posterior mean of `mu(x, pi) + tau(x) z` at the rows of `X` with
treatment `Z`, in the units of the response, or with `draws = true` its
draws, of size `(nsave, nchains, nrows)`. `propensity` must be given if and
only if the fit used one.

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
function predict(fit::BCFFit, X::AbstractMatrix, Z::AbstractVector; propensity,
    draws::Bool = false)
    rows = _bcf_rows(fit, X, Z, propensity)
    draws && return _bcf_mean_draws(fit, rows...)
    return _bcf_mean(fit, rows...)
end

function _bcf_rows(fit::BCFFit, X::AbstractMatrix, Z::AbstractVector, propensity)
    n = size(X, 1)
    z = _bcf_vector("Z", Z, n)
    if fit.adaptive_coding || fit.arm_variances
        bad = findfirst(t -> !(t == 0.0 || t == 1.0), z)
        bad === nothing || throw(ArgumentError("this fit has a binary treatment " *
            "(adaptive coding or variances by arm): Z must be 0 or 1, got Z[$bad] = $(z[bad])"))
    end
    fit.with_propensity == (propensity !== nothing) || throw(ArgumentError(
        fit.with_propensity ? "this fit used a propensity: supply propensity" :
        "this fit used no propensity: pass propensity = nothing"))
    Xmu = propensity === nothing ? X :
          hcat(Matrix{Float64}(X), _bcf_vector("propensity", propensity, n))
    return (bin_predictors(fit.mu_data, Xmu), bin_predictors(fit.tau_data, X), z)
end

function _bcf_mean(fit::BCFFit, mu_bins, tau_bins, z)
    transform = fit.mu_data.transform
    total = length(fit.mu_trees)
    out = zeros(length(z))
    for d in 1:total, i in eachindex(z)
        f = _bcf_mu(fit, d, mu_bins, i) + _bcf_treatment_term(fit, d, tau_bins, i, z[i])
        out[i] += mean_to_original(transform, f) / total
    end
    return out
end

function _bcf_mean_draws(fit::BCFFit, mu_bins, tau_bins, z)
    transform = fit.mu_data.transform
    out = Array{Float64,3}(undef, fit.nsave, fit.nchains, length(z))
    for i in eachindex(z), c in 1:fit.nchains, d in 1:fit.nsave
        k = (c - 1) * fit.nsave + d
        f = _bcf_mu(fit, k, mu_bins, i) + _bcf_treatment_term(fit, k, tau_bins, i, z[i])
        out[d, c, i] = mean_to_original(transform, f)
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
    sigma(fit::BCFFit) -> Matrix{Float64}

The draws of the noise standard deviation, in the units of the response, as
an `nsave × nchains` matrix. For a fit with `arm_variances = true` these are
the control arm's; the treated arm's are `fit.sigma1`.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.01:0.02:0.99), 50, 1); z = repeat([0.0, 1.0], 25);

julia> fit = bcf(X, z, vec(X) .+ 2 .* z; propensity = nothing, ntrees_mu = 5, ntrees_tau = 3,
           nsave = 10, nburn = 10, seed = 6);

julia> size(sigma(fit))
(10, 1)
```
"""
sigma(fit::BCFFit) = copy(fit.sigma)

"""
    credible_interval(fit::BCFFit, X, Z; propensity, level = 0.95) -> (; lower, upper)

The equal-tailed `level` credible interval of `mu(x, pi) + tau(x) z` at the
rows of `X` with treatment `Z`, from the draws pooled over chains. For an
interval of the treatment effect itself, take quantiles of [`cate`](@ref).

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.01:0.02:0.99), 50, 1); z = repeat([0.0, 1.0], 25);

julia> fit = bcf(X, z, vec(X) .+ 2 .* z; propensity = nothing, ntrees_mu = 5, ntrees_tau = 3,
           nsave = 20, nburn = 10, seed = 6);

julia> ci = credible_interval(fit, X[1:2, :], [0.0, 1.0]; propensity = nothing);

julia> all(ci.lower .<= ci.upper)
true
```
"""
credible_interval(fit::BCFFit, X::AbstractMatrix, Z::AbstractVector; propensity,
    level = 0.95) =
    _draws_interval(_bcf_mean_draws(fit, _bcf_rows(fit, X, Z, propensity)...), level)

"""
    posterior_predictive(fit::BCFFit, X, Z; propensity, rng = Random.default_rng())

Draws of new outcomes at the rows of `X` with treatment `Z`, of size
`(nsave, nchains, nrows)`: each draw of `mu(x, pi) + tau(x) z` plus a normal
error with that draw's noise standard deviation (an observation of weight
one), the variates from `rng` in the storage order of the result.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees, Random

julia> X = reshape(collect(0.01:0.02:0.99), 50, 1); z = repeat([0.0, 1.0], 25);

julia> fit = bcf(X, z, vec(X) .+ 2 .* z; propensity = nothing, ntrees_mu = 5, ntrees_tau = 3,
           nsave = 20, nburn = 10, seed = 6);

julia> size(posterior_predictive(fit, X[1:2, :], [0.0, 1.0]; propensity = nothing,
           rng = Xoshiro(1)))
(20, 1, 2)
```
"""
function posterior_predictive(fit::BCFFit, X::AbstractMatrix, Z::AbstractVector; propensity,
    rng::AbstractRNG = default_rng())
    rows = _bcf_rows(fit, X, Z, propensity)
    draws = _bcf_mean_draws(fit, rows...)
    fit.arm_variances || return _add_gaussian_noise!(draws, fit.sigma, rng)
    # One noise scale per arm (backlog gap 22): each row's arm.
    z = rows[3]
    sd = Array{Float64,3}(undef, size(draws))
    for i in eachindex(z), c in 1:fit.nchains, d in 1:fit.nsave
        sd[d, c, i] = z[i] == 1.0 ? fit.sigma1[d, c] : fit.sigma[d, c]
    end
    return _add_gaussian_noise!(draws, sd, rng)
end

"""
    predictive_interval(fit::BCFFit, X, Z; propensity, level = 0.95,
                        rng = Random.default_rng()) -> (; lower, upper)

The equal-tailed `level` interval of the posterior predictive draws at each
row.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees, Random

julia> X = reshape(collect(0.01:0.02:0.99), 50, 1); z = repeat([0.0, 1.0], 25);

julia> fit = bcf(X, z, vec(X) .+ 2 .* z; propensity = nothing, ntrees_mu = 5, ntrees_tau = 3,
           nsave = 20, nburn = 10, seed = 6);

julia> band = predictive_interval(fit, X[1:2, :], [0.0, 1.0]; propensity = nothing,
           rng = Xoshiro(1));

julia> all(band.lower .< band.upper)
true
```
"""
predictive_interval(fit::BCFFit, X::AbstractMatrix, Z::AbstractVector; propensity,
    level = 0.95, rng::AbstractRNG = default_rng()) =
    _draws_interval(posterior_predictive(fit, X, Z; propensity = propensity, rng = rng),
        level)
