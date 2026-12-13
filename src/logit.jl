# The binary logit outcome (milestone M8).
#
# Model: y_i in {0, 1}, P(y_i = 1 | f) = L(o + f(x_i)) with L(u) = 1/(1 + e^-u)
# the standard logistic distribution function, a fixed offset o and the
# binary BART prior on f, as stated for the logit samplers of R BART 2.9.10
# (design note specs/bart-r-pbart-lbart, "Likelihood and link", "Offset",
# "Leaf prior on the latent scale"). The defaults follow binary `gbart`
# there: ntrees = 50, leaf standard deviation tau_numerator / (k sqrt(m))
# with tau_numerator = 6 and k = 2, offset L^-1(mean(y)). `lbart`'s scale is
# reached with tau_numerator = L^-1(1 - a/2).
#
# Sampler. The specification records that R BART's latent-variance update
# for logit is not an exact conditional (it ignores the latent and the
# offset), so its stationary law is not the stated posterior. The package
# does not copy it. It samples the stated posterior exactly by the
# Polya-Gamma data augmentation of Polson, Scott and Windle (2013,
# "Bayesian inference for logistic models using Polya-Gamma latent
# variables", JASA 108, 1339-1349), written from the paper:
#
#   for psi_i = o + f(x_i) and kappa_i = y_i - 1/2,
#   L(psi)^y (1 - L(psi))^(1-y) = 2^-1 e^(kappa psi) E[exp(-omega psi^2 / 2)],
#   omega ~ PG(1, 0); hence given omega_i the likelihood of f is Gaussian,
#   exp(-omega_i (kappa_i / omega_i - psi_i)^2 / 2), and given f,
#   omega_i | f ~ PG(1, psi_i) exactly (their Theorem 1).
#
# One sweep therefore draws every omega_i from PG(1, psi_i), sets the working
# response z_i - o = kappa_i / omega_i - o with precision weight omega_i and
# unit noise variance, and then runs the ordinary weighted tree updates. Both
# blocks are exact conditionals (the tree block is the package's
# Metropolis-within-Gibbs kernel), so the chain leaves p(T, M, omega | y)
# invariant. The derivation and its tests are recorded in
# design note specs/logit-outcome.

# log erfc for the tail masses of the Polya-Gamma proposal.
using SpecialFunctions: logerfc

"""
    LogitOutcome(; offset = nothing, tau_numerator = 6.0)

Binary response `y ∈ {0, 1}` with `P(y = 1 | x) = L(offset + f(x))`, where
`L(u) = 1 / (1 + exp(-u))` is the logistic distribution function. Labels
must be exactly 0 or 1 (integers, booleans or floats).

`offset = nothing` sets the offset to `L⁻¹(mean(y)) = log(ȳ / (1 - ȳ))` on
the training labels (recorded as `offset_source = :logistic_quantile_of_mean`),
which requires both labels to occur; a number is used as given. Each leaf
value has the prior `N(0, τ²)` with `τ = tau_numerator / (k sqrt(ntrees))`;
with the defaults (`ntrees = 50`, `k = 2`) the prior standard deviation of
`f(x)` is `tau_numerator / k = 3`. The model record is a
[`LogitModelConfig`](@ref).

The posterior is sampled exactly by Pólya-Gamma data augmentation (Polson,
Scott and Windle 2013): each sweep draws `ω_i ~ PG(1, offset + f(x_i))` and
updates the trees on the working response `(y_i - 1/2) / ω_i - offset` with
precision weights `ω_i` and unit noise variance.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> outcome = LogitOutcome(; offset = 0.0);

julia> outcome.offset, outcome.tau_numerator
(0.0, 6.0)
```
"""
struct LogitOutcome <: AbstractOutcome
    offset::Union{Nothing, Float64}
    tau_numerator::Float64

    LogitOutcome(; offset = nothing, tau_numerator = 6.0) =
        new(
        offset === nothing ? nothing : _check_finite("offset", offset),
        _check_positive("tau_numerator", tau_numerator)
    )
end

# ─── The logistic distribution ──────────────────────────────────────────────

# L(x) = 1 / (1 + e^-x), written so that neither tail overflows.
_logistic_cdf(x::Float64) = x >= 0 ? inv(1 + exp(-x)) : (e = exp(x); e / (1 + e))
# L^-1(p) = log(p / (1 - p)).
_logistic_quantile(p::Float64) = log(p) - log1p(-p)

# ─── The realized logit model ───────────────────────────────────────────────

"""
    LogitModelConfig(; offset, cutpoints_sha256, features_sha256, kwargs...)

Immutable, validated description of one realized logit BART posterior
target: an outcome `y ∈ {0, 1}` with

```math
P(y_i = 1 \\mid f) = L(o + f(x_i)), \\qquad L(u) = \\frac{1}{1 + e^{-u}},
\\qquad f = \\sum_{j=1}^m g(x; T_j, M_j),
```

and a fixed offset `o`. Each leaf value has the prior `N(0, τ²)` with
`τ = tau_numerator / (k sqrt(ntrees))`; nothing is rescaled by the range of
the response and there is no noise variance.

# Arguments

- `offset`: the fixed offset `o`, finite. `offset_source` is `:supplied` or
  `:logistic_quantile_of_mean`, `L⁻¹(mean(y))` on the training labels
  ([`LogitOutcome`](@ref)).
- `tau_numerator = 6.0`: the numerator of the leaf scale, positive; the
  leaf scale rule is recorded as `leaf_scale = :numerator_over_k_sqrt_ntrees`.
- `cutpoints_sha256`, `features_sha256`, `ntrees = 50`, `k = 2.0`,
  `alpha = 0.95`, `beta = 2.0`, `min_leaf_n = 1`, `max_depth = nothing`,
  `cutpoints`, the tree-prior policies, `model_id`, `missing_predictors`,
  `categorical_predictors`, `split_prior` and `sparsity`: as in
  [`ProbitModelConfig`](@ref).

`leaf_variance_prior`, `leaf_variance_shape` and `leaf_variance_scale`
declare a sampled leaf variance as in [`ProbitModelConfig`](@ref). The
canonical serialization has the format `bart-logit-model/1`, or
`bart-logit-model/2` with a sampled leaf variance.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> config = LogitModelConfig(; offset = 0.0, cutpoints_sha256 = "0"^64,
           features_sha256 = "f"^64, ntrees = 4);

julia> config.likelihood, BayesianAdditiveRegressionTrees._leaf_variance(config)
(:logit_bernoulli, 2.25)

julia> LogitModelConfig(; offset = 0.0, cutpoints_sha256 = "0"^64, features_sha256 = "f"^64,
           tau_numerator = -1)
ERROR: ArgumentError: tau_numerator must be positive, got -1
[...]
```
"""
struct LogitModelConfig <: AbstractModelConfig
    model_id::String
    likelihood::Symbol
    routing::Symbol
    ntrees::Int
    alpha::Float64
    beta::Float64
    k::Float64
    leaf_scale::Symbol
    tau_numerator::Float64
    offset::Float64
    offset_source::Symbol
    cutpoints::Symbol
    cutpoints_sha256::String
    features_sha256::String
    variable_mass::Symbol
    cutpoint_mass::Symbol
    labelled_rule_multiplicity::Symbol
    min_leaf_n::Int
    max_depth::Union{Nothing, Int}
    forced_terminal_policy::Symbol
    constraint_policy::Symbol
    small_node_n::Int
    small_node_split_factor::Float64
    missing_predictors::Symbol
    categorical_predictors::Symbol
    sparsity::Symbol
    leaf_model::Symbol
    split_prior::AbstractSplitPrior
    leaf_variance_prior::Symbol
    leaf_variance_shape::Union{Nothing, Float64}
    leaf_variance_scale::Union{Nothing, Float64}

    function LogitModelConfig(;
            offset, cutpoints_sha256, features_sha256,
            model_id = "julia_logit_local_legal_finite_grid", likelihood = :logit_bernoulli,
            routing = :hard_le_left_gt_right, ntrees = 50, alpha = 0.95, beta = 2.0, k = 2.0,
            leaf_scale = :numerator_over_k_sqrt_ntrees, tau_numerator = 6.0,
            offset_source = :supplied, cutpoints = :training_midpoints,
            variable_mass = :uniform_eligible_variables, cutpoint_mass = :uniform_eligible_cuts,
            labelled_rule_multiplicity = :retain_labelled_rules, min_leaf_n = 1,
            max_depth = nothing, forced_terminal_policy = :no_legal_rule_or_max_depth,
            constraint_policy = :local_legal_rule_prior, small_node_n = 0,
            small_node_split_factor = 1.0, missing_predictors = :reject,
            categorical_predictors = :reject, sparsity = nothing, leaf_model = :constant,
            split_prior = UniformSplitPrior(), leaf_variance_prior = :fixed,
            leaf_variance_shape = nothing, leaf_variance_scale = nothing
        )
        _model_option(:likelihood, likelihood) === :logit_bernoulli || throw(
            ArgumentError(
                "a LogitModelConfig has likelihood = :logit_bernoulli, got $(repr(likelihood))"
            )
        )
        ntrees_checked = _check_integer("ntrees", ntrees; min = 1)
        k_checked = _check_positive("k", k)
        numerator = _check_positive("tau_numerator", tau_numerator)
        leaf_sd = numerator / (k_checked * sqrt(ntrees_checked))
        (isfinite(leaf_sd) && leaf_sd * leaf_sd > 0) || throw(
            ArgumentError(
                "tau_numerator, k and ntrees must give a positive finite leaf variance, got " *
                    "tau_numerator = $(repr(tau_numerator)), k = $(repr(k)), ntrees = $(repr(ntrees))"
            )
        )
        leaf_scale === :numerator_over_k_sqrt_ntrees || throw(
            ArgumentError(
                "leaf_scale must be :numerator_over_k_sqrt_ntrees, got $(repr(leaf_scale))"
            )
        )
        offset_source in (:supplied, :logistic_quantile_of_mean) || throw(
            ArgumentError(
                "offset_source must be :supplied or :logistic_quantile_of_mean, got " *
                    "$(repr(offset_source))"
            )
        )
        min_leaf_checked = _check_integer("min_leaf_n", min_leaf_n; min = 0)
        min_leaf_checked >= 1 ||
            throw(NotImplementedError("min_leaf_n", repr(min_leaf_n), "integers >= 1"))
        max_depth_checked =
            max_depth === nothing ? nothing : _check_integer("max_depth", max_depth; min = 0)
        variable_mass_checked = _model_option(:variable_mass, variable_mass)
        forced_checked = _model_option(:forced_terminal_policy, forced_terminal_policy)
        constraint_checked = _model_option(:constraint_policy, constraint_policy)
        small_n_checked, small_factor_checked = _check_tree_policies(
            constraint_checked,
            forced_checked, variable_mass_checked, small_node_n, small_node_split_factor
        )
        split_checked, sparsity_checked, _, _ = _check_split_and_weights(
            split_prior,
            sparsity, :none, nothing, constraint_checked
        )
        return new(
            _check_label("model_id", model_id), :logit_bernoulli,
            _model_option(:routing, routing), ntrees_checked, _check_open_unit("alpha", alpha),
            _check_nonnegative("beta", beta), k_checked, leaf_scale, numerator,
            _check_finite("offset", offset), offset_source, _model_option(:cutpoints, cutpoints),
            _check_sha256_hex("cutpoints_sha256", cutpoints_sha256),
            _check_sha256_hex("features_sha256", features_sha256), variable_mass_checked,
            _model_option(:cutpoint_mass, cutpoint_mass),
            _model_option(:labelled_rule_multiplicity, labelled_rule_multiplicity),
            min_leaf_checked, max_depth_checked, forced_checked, constraint_checked,
            small_n_checked, small_factor_checked,
            _model_option(:missing_predictors, missing_predictors),
            _model_option(:categorical_predictors, categorical_predictors), sparsity_checked,
            _model_option(:leaf_model, leaf_model), split_checked,
            _check_leaf_variance_prior(
                leaf_variance_prior, leaf_variance_shape,
                leaf_variance_scale
            )...
        )
    end
end

# The leaf variance on the latent scale, (tau_numerator / (k sqrt(m)))^2.
_leaf_variance(c::LogitModelConfig) = (c.tau_numerator / (c.k * sqrt(c.ntrees)))^2

const _LOGIT_FORMAT = "bart-logit-model/1"
# Backlog gap 1: the keys of format 1 followed by those of a sampled leaf
# variance (src/fingerprints.jl).
const _LOGIT_FORMAT_V2 = "bart-logit-model/2"

function _canonical_string(c::LogitModelConfig)
    sampled = _samples_leaf_variance(c)
    return _canonical_json(
        (
            "format" => sampled ? _LOGIT_FORMAT_V2 : _LOGIT_FORMAT,
            "model_id" => c.model_id,
            "likelihood" => c.likelihood,
            "routing" => c.routing,
            "m" => c.ntrees,
            "alpha" => c.alpha,
            "beta" => c.beta,
            "k" => c.k,
            "leaf_scale" => c.leaf_scale,
            "tau_numerator" => c.tau_numerator,
            "leaf_variance" => _leaf_variance(c),
            "offset" => c.offset,
            "offset_source" => c.offset_source,
            "cutpoints" => c.cutpoints,
            "cutpoints_sha256" => c.cutpoints_sha256,
            "features_sha256" => c.features_sha256,
            "variable_mass" => c.variable_mass,
            "cutpoint_mass" => c.cutpoint_mass,
            "labelled_rule_multiplicity" => c.labelled_rule_multiplicity,
            "min_leaf_n" => c.min_leaf_n,
            "max_depth" => c.max_depth,
            "forced_terminal_policy" => c.forced_terminal_policy,
            "constraint_policy" => c.constraint_policy,
            "small_node_n" => c.small_node_n,
            "small_node_split_factor" => c.small_node_split_factor,
            "missing_predictors" => c.missing_predictors,
            "categorical_predictors" => c.categorical_predictors,
            "sparsity" => c.sparsity,
            "leaf_model" => c.leaf_model,
            _split_prior_entries(c.split_prior)...,
            (sampled ? _leaf_variance_entries(c) : ())...,
        )
    )
end

# The offset of the logit model and how it was obtained.
function _logit_offset(outcome::LogitOutcome, labels::Vector{Bool})
    outcome.offset === nothing || return (outcome.offset, :supplied)
    n = length(labels)
    ones_count = count(labels)
    (0 < ones_count < n) || throw(
        ArgumentError(
            "the default logit offset L^-1(mean(y)) needs both labels in the training " *
                "response, got $ones_count ones out of $n; supply LogitOutcome(; offset)"
        )
    )
    return (_logistic_quantile(ones_count / n), :logistic_quantile_of_mean)
end

"""
    logit_model_config(data::BARTData, labels; offset = nothing, tau_numerator = 6.0,
                       ntrees = 50, k = 2.0, split_prior = UniformSplitPrior(),
                       kwargs...) -> LogitModelConfig

Build the realized [`LogitModelConfig`](@ref) of a logit model on `data` with
the 0/1 training `labels`, as [`probit_model_config`](@ref) does for probit:
the offset is `offset` or, by default, `L⁻¹(mean(labels))`.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> data = BARTData(reshape([0.0, 1.0, 2.0, 3.0], 4, 1), [0.0, 1.0, 1.0, 1.0]);

julia> config = logit_model_config(data, [0, 1, 1, 1]);

julia> config.offset ≈ log(3), config.offset_source
(true, :logistic_quantile_of_mean)
```
"""
function logit_model_config(
        data::BARTData, labels; offset = nothing, tau_numerator = 6.0,
        ntrees = 50, k = 2.0, split_prior = UniformSplitPrior(), kwargs...
    )
    _refuse_dart_omega(kwargs, "logit_model_config")
    bits = _check_binary_labels(labels)
    length(bits) == size(data.bins, 1) || throw(
        ArgumentError(
            "labels must have one element per row of the data ($(size(data.bins, 1))), got " *
                "$(length(bits))"
        )
    )
    value, source = _logit_offset(
        LogitOutcome(;
            offset = offset,
            tau_numerator = tau_numerator
        ), bits
    )
    return LogitModelConfig(;
        offset = value, offset_source = source,
        tau_numerator = tau_numerator, cutpoints = data.cutpoint_source,
        cutpoints_sha256 = data.cutpoints_sha256, features_sha256 = data.features_sha256,
        ntrees = ntrees, k = k,
        split_prior = _realize_split_prior(split_prior, size(data.bins, 2)), kwargs...
    )
end

_outcome_of(c::LogitModelConfig) = LogitOutcome(;
    offset = c.offset,
    tau_numerator = c.tau_numerator
)

# ─── Binary outcomes as one family ──────────────────────────────────────────
# Probit and logit share the binary layer of the sampler, the fit and
# prediction: labels, offsets, no noise variance, values reported as
# probabilities F(o + f).

const _BinaryOutcome = Union{ProbitOutcome, LogitOutcome}
const _BinaryConfig = Union{ProbitModelConfig, LogitModelConfig}

# The link distribution function F of a binary model.
_binary_cdf(::ProbitModelConfig, x::Float64) = _normal_cdf(x)
_binary_cdf(::LogitModelConfig, x::Float64) = _logistic_cdf(x)
# Its quantile function.
_binary_quantile(::ProbitModelConfig, p::Float64) = _normal_quantile(p)
_binary_quantile(::LogitModelConfig, p::Float64) = _logistic_quantile(p)

# The name of a binary outcome or model in messages.
_link_name(::Union{ProbitOutcome, ProbitModelConfig}) = "probit"
_link_name(::Union{LogitOutcome, LogitModelConfig}) = "logit"

# ─── The Polya-Gamma distribution PG(1, c) ──────────────────────────────────
# Written from Polson, Scott and Windle (2013), section 4 and the appendix
# "The sampling algorithm", and from Devroye (1986, "Non-uniform random
# variate generation", the alternating series method and the normal tail
# algorithm). PG(1, c) = J*(1, |c|/2) / 4, where J*(1, z) has the density
# cosh(z) exp(-z^2 x / 2) f(x) with f(x) = sum_n (-1)^n a_n(x), and
#
#   a_n(x) = pi (n + 1/2) exp(-(n + 1/2)^2 pi^2 x / 2)              (x > t),
#   a_n(x) = pi (n + 1/2) (2 / (pi x))^(3/2) exp(-2 (n + 1/2)^2 / x) (x <= t).
#
# Both are representations of the same density on the whole half-line; with
# the truncation point t = 0.64 the coefficients decrease monotonically in n
# for every x on the side where each is used, which is what the alternating
# series method needs. The proposal is a_0 tilted by exp(-z^2 x / 2): an
# exponential of rate K = pi^2/8 + z^2/2 on (t, inf) with mass
# p = pi / (2 K) e^(-K t), and an inverse Gaussian IG(1/z, 1) truncated to
# (0, t) with mass q = 2 e^-z F_IG(t; 1/z, 1).

const _PG_TRUNCATION = 0.64

@inline function _pg_coefficient(n::Int, x::Float64)
    a = n + 0.5
    x > _PG_TRUNCATION && return pi * a * exp(-a * a * pi * pi * x / 2)
    return pi * a * (2 / (pi * x))^1.5 * exp(-2 * a * a / x)
end

# log Phi(x), accurate far into the lower tail.
_log_normal_cdf(x::Float64) = logerfc(-x / sqrt(2.0)) - log(2.0)

# 2 e^-z F_IG(t; mu = 1/z, lambda = 1), with
# F_IG(t) = Phi((t z - 1) / sqrt t) + e^(2 z) Phi(-(t z + 1) / sqrt t);
# for z = 0 (the Levy distribution) both terms are Phi(-1 / sqrt t).
function _pg_left_mass(z::Float64, t::Float64)
    s = sqrt(t)
    first = exp(-z + _log_normal_cdf((t * z - 1) / s))
    second = exp(z + _log_normal_cdf(-(t * z + 1) / s))
    return 2 * (first + second)
end

# IG(1/z, 1) truncated to (0, t).
function _rand_truncated_inverse_gaussian(rng::AbstractRNG, z::Float64, t::Float64)
    mu = z > 0 ? 1 / z : Inf
    if mu > t
        # The Levy distribution truncated to (0, t) is 1 / Z^2 with Z a
        # standard normal truncated to Z > 1 / sqrt t (Devroye's tail
        # algorithm: Z = a + E / a accepted when E^2 <= 2 a^2 E'), then the
        # tilt exp(-z^2 x / 2) by rejection.
        while true
            x = 0.0
            while true
                e1 = randexp(rng)
                e2 = randexp(rng)
                if e1 * e1 <= 2 * e2 / t
                    x = t / (1 + t * e1)^2
                    break
                end
            end
            rand(rng) <= exp(-z * z * x / 2) && return x
        end
    end
    # mu <= t: the inverse Gaussian of Michael, Schucany and Haas (1976),
    # redrawn until it falls below t.
    while true
        y = randn(rng)
        y *= y
        x = mu + mu * mu * y / 2 - mu / 2 * sqrt(4 * mu * y + (mu * y)^2)
        rand(rng) > mu / (mu + x) && (x = mu * mu / x)
        x <= t && return x
    end
    return
end

# J*(1, z), z >= 0, by the alternating series method.
function _rand_jstar(rng::AbstractRNG, z::Float64)
    t = _PG_TRUNCATION
    K = pi * pi / 8 + z * z / 2
    p = pi / (2 * K) * exp(-K * t)
    q = _pg_left_mass(z, t)
    right = p / (p + q)
    while true
        x = rand(rng) < right ? t + randexp(rng) / K :
            _rand_truncated_inverse_gaussian(rng, z, t)
        s = _pg_coefficient(0, x)
        u = rand(rng) * s
        n = 0
        while true
            n += 1
            if isodd(n)
                s -= _pg_coefficient(n, x)
                u <= s && return x
            else
                s += _pg_coefficient(n, x)
                u > s && break
            end
        end
    end
    return
end

# One draw of PG(1, c).
_rand_polya_gamma(rng::AbstractRNG, c::Float64) = _rand_jstar(rng, abs(c) / 2) / 4

# ─── The latent update of one sweep ─────────────────────────────────────────

# Logit, step 0 of a sweep (sampler.jl): given the current fit f = y* - r,
# draw omega_i ~ PG(1, o + offset_i + f_i), set the precision weight of row i
# to omega_i and the working response to kappa_i / omega_i - o - offset_i,
# and move the residual with it so that the fit is kept.
function _draw_logit_latents!(sampler)
    r = sampler.residual
    target = sampler.target
    labels = sampler.labels
    offsets = sampler.offsets
    weights = sampler.workspace.weights
    o = sampler.model.offset
    rng = sampler.rng
    T = eltype(r)
    for i in eachindex(r)
        f = target[i] - r[i]
        shift = isempty(offsets) ? o : o + Float64(offsets[i])
        omega = _rand_polya_gamma(rng, shift + Float64(f))
        kappa = labels[i] ? 0.5 : -0.5
        weights[i] = T(omega)
        target[i] = T(kappa / omega - shift)
        r[i] = target[i] - f
    end
    return nothing
end
