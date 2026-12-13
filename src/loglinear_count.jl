# Log-linear count regression BART: Poisson, negative binomial and their
# zero-inflated variants (decision 0021, "Add Murray's count models").
#
# Written for this package from Murray, J. S. (2021), "Log-linear Bayesian
# additive regression trees for multinomial logistic and count regression
# models", J. Amer. Statist. Assoc. 116(534), 756-769 (sections 2.2, 3.2 and
# 4.4) and its supplement (sections S.1.2 and S.1.3). No implementation of the
# model was read. The provenance record is design note provenance/loglinear-count.
# The leaf prior, its calibration, the integrated likelihood of a leaf, the
# leaf conditional and the tree moves are those of the multinomial model
# (src/loglinear_multinomial.jl), used unchanged.
#
# Model (section 2.2). Row i has a count y_i, an exposure mu0_i > 0 and
#
#     E(y_i | x_i) = mu0_i f(x_i),   log f(x) = sum_h g(x; T_h, M_h).
#
# Poisson: p_P(y | m) = exp(-m) m^y / y!, m = mu0_i f(x_i). Negative binomial
# with dispersion kappa:
#
#     p_NB(y | m, kappa) = Gamma(kappa + y) / (Gamma(kappa) y!)
#                          (kappa / (kappa + m))^kappa (m / (kappa + m))^y,
#
# with Var(y) = m (1 + m / kappa). Zero inflation adds a point mass at zero:
# P(y = 0) = (1 - omega) + omega p(0), P(y) = omega p(y) for y > 0, with
#
#     omega(x) = f1(x) / (f0(x) + f1(x)),   logit(1 - omega) = log f0 - log f1,
#
# f0 and f1 with independent log-linear BART priors (the multinomial model's
# two-category case).
#
# Augmentation (section 3.2, equations (10) to (14); Proposition 3.1, proved
# in supplement S.1.2). With phi_i, xi_i > 0 and Z_i in {0, 1},
#
#     f0^(1 - Z) exp(-phi f0) f1^Z exp(-phi f1) f^(Z y) exp(-Z xi mu0 f)
#     {kappa^kappa mu0^y xi^(kappa + y - 1) exp(-xi kappa) / (Gamma(kappa) y!)}^Z
#     1(Z = 1 when y > 0)
#
# integrates over phi, xi and Z to the ZINB likelihood. The negative binomial
# fixes Z = 1 and drops (10), (11) and (14); the zero-inflated Poisson fixes
# xi = 1 and drops the terms in kappa; both restrictions give the Poisson
# likelihood, which needs no augmentation. (xi_i enters only when Z_i = 1.)
#
# Sampler (supplement S.1.3). A sweep:
#
# 1. (kappa, Z, xi, phi | f, f0, f1) by composition:
#    (a) kappa from p(kappa) prod_i p(y_i | f, f0, f1, kappa) (Z, xi and phi
#        integrated out) by a Gaussian random-walk Metropolis-Hastings step on
#        log(kappa), whose target carries the Jacobian kappa;
#    (b) Z_i = 1 when y_i > 0, else Z_i ~ Bernoulli(omega p(0) / (1 - omega +
#        omega p(0))), p(0) = (kappa / (kappa + m))^kappa (exp(-m) for ZIP);
#    (c) xi_i ~ Gamma(kappa + y_i, rate kappa + mu0_i f(x_i)) where Z_i = 1,
#        and phi_i ~ Exp(rate f0(x_i) + f1(x_i)) for every row.
# 2. Each tree of f0 and f1 by Algorithm 1 with r = sum 1(Z_i = j) and
#    s = sum phi_i f^(j)_(h)(x_i): the multinomial update with counts
#    (1 - Z_i, Z_i) and n_i = 1, whose latent Gamma(1, f0 + f1) is phi_i.
# 3. Each tree of f by Algorithm 1 with r = sum Z_i y_i and s = sum Z_i xi_i
#    mu0_i f_(h)(x_i) (Poisson: r = sum y_i, s = sum mu0_i f_(h)(x_i)).
#
# Every block is an exact conditional or an exact Metropolis-Hastings step.
#
# The kappa prior is the beta prime p(kappa) ∝ kappa^(a - 1) (1 + kappa)^(-(a + b))
# (section 4.4; the printed exponent "-a + b" has lost its parentheses: the
# paper's equivalence with Beta(a, b) on kappa / (1 + kappa) and its stated
# moments for a = 5, b = 3, mode 1, mean 2.5 and variance 8.75, hold only
# for -(a + b)).
#
# This package's choices, which the paper does not state: the random walk's
# scale (the paper tunes it to an acceptance rate of about 0.23; here it starts
# at 0.3 and is adapted during burn-in only, by a Robbins-Monro step on its
# logarithm towards 0.23, then frozen, so the kept draws come from one fixed
# kernel; a given `kappa_step` turns adaptation off); the starting point
# kappa = 1; the default mu0 (the pooled rate sum y / sum t, so that the prior
# of mu0_i f(x_i) is centred at the rate that ignores x); and the tree move
# weights (as in the multinomial model). The defaults ntrees = 200, a0 = 2 and
# the beta prime (5, 3) prior on kappa are those of the paper's patent
# example (section 5.2); ntrees_zero = 100 per function and a0_zero =
# 3.5 / sqrt(2) are the paper's suggested defaults for the zero-inflation
# model (section 4.4).

const _LLC_FAMILIES = (:poisson, :negbin, :zip, :zinb)
const _LLC_QUANTITIES = (:mean, :count_mean, :excess_zero)

_llc_has_kappa(family::Symbol) = family === :negbin || family === :zinb
_llc_zero_inflated(family::Symbol) = family === :zip || family === :zinb

const _LLCAcceptance = NamedTuple{
    (
        :grow_proposed, :grow_accepted, :prune_proposed,
        :prune_accepted, :change_proposed, :change_accepted, :swap_proposed,
        :swap_accepted,
    ), NTuple{8, Int},
}

"""
    LogLinearCountFit

The result of [`bart_loglinear_count`](@ref): posterior draws of Murray's
(2021) log-linear count regression BART model.

- `data`: the [`BARTData`](@ref) of the predictors.
- `family`: `:poisson`, `:negbin`, `:zip` or `:zinb`.
- `trees`: one entry per kept draw, the `ntrees` trees of `log f`, whose leaf
  values are `mu = log(lambda)`. The draws of chain `c` are
  `(c - 1) * nsave + 1` to `c * nsave`.
- `zero_trees`: for a zero-inflated family, one entry per kept draw holding
  the `ntrees_zero` trees of `log f0` and of `log f1` (`zero_trees[d][1]`
  and `zero_trees[d][2]`); empty otherwise.
- `kappa`: the draws of the dispersion, `nsave × nchains`, for `:negbin` and
  `:zinb`; `nothing` otherwise.
- `exposure`: the training rows' exposures `t_i`; `mu0`: the base rate, so
  that the mean of the count component at row `i` is `mu0 * t_i * f(x_i)`.
- `ntrees`, `a0`, `leaf_shape`, `leaf_rate`: the trees of `f`, the prior
  scale of `log f` and the leaf prior's `c` and `d`; `ntrees_zero`,
  `a0_zero`, `zero_leaf_shape`, `zero_leaf_rate` the same for `f0` and `f1`
  (`0` and `nothing` without zero inflation).
- `kappa_prior`: the beta prime prior's `(a, b)`; `kappa_step`: the proposal
  scale of each chain after burn-in; `kappa_acceptance`: proposed and
  accepted dispersion moves after burn-in, pooled over chains (`nothing`
  without a dispersion).
- `alpha`, `beta`: the tree prior's split probability parameters;
  `move_weights`: the weights of the grow, prune, change and swap moves.
- `acceptance`: proposed and accepted moves of the trees of `f`, and
  `zero_acceptance` of the trees of `f0` and `f1` (`nothing` without zero
  inflation), pooled over chains and all sweeps (burn-in included).
- `seed`, `nsave`, `nburn`, `nthin`, `nchains`.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.01:0.02:0.99), 50, 1); y = [x < 0.5 ? 1 : 6 for x in vec(X)];

julia> fit = bart_loglinear_count(X, y; family = :negbin, ntrees = 5, nsave = 10, nburn = 10,
           seed = 1);

julia> fit isa LogLinearCountFit, fit.family, size(fit.kappa)
(true, :negbin, (10, 1))
```
"""
struct LogLinearCountFit
    data::BARTData{Float64}
    family::Symbol
    trees::Vector{Vector{Tree{Float64}}}
    zero_trees::Vector{Vector{Vector{Tree{Float64}}}}
    kappa::Union{Nothing, Matrix{Float64}}
    exposure::Vector{Float64}
    mu0::Float64
    ntrees::Int
    a0::Float64
    leaf_shape::Float64
    leaf_rate::Float64
    ntrees_zero::Int
    a0_zero::Union{Nothing, Float64}
    zero_leaf_shape::Union{Nothing, Float64}
    zero_leaf_rate::Union{Nothing, Float64}
    kappa_prior::Union{Nothing, NTuple{2, Float64}}
    kappa_step::Union{Nothing, Vector{Float64}}
    kappa_acceptance::Union{Nothing, NamedTuple{(:proposed, :accepted), NTuple{2, Int}}}
    alpha::Float64
    beta::Float64
    move_weights::NTuple{4, Float64}
    acceptance::_LLCAcceptance
    zero_acceptance::Union{Nothing, _LLCAcceptance}
    seed::Union{Nothing, UInt64}
    nsave::Int
    nburn::Int
    nthin::Int
    nchains::Int
end

function Base.show(io::IO, fit::LogLinearCountFit)
    print(
        io, "LogLinearCountFit(:", fit.family, ", ", _draws_label(fit.nsave, fit.nchains),
        ", ", fit.ntrees, " trees"
    )
    _llc_zero_inflated(fit.family) &&
        print(io, ", ", fit.ntrees_zero, " + ", fit.ntrees_zero, " zero-inflation trees")
    print(io, ")")
    return nothing
end

# ─── Likelihoods ────────────────────────────────────────────────────────────

# log p_NB(y | m, kappa) (section 2.2), for m > 0. The coefficient
# log Gamma(kappa + y) - log Gamma(kappa) - log Gamma(y + 1) is -log(y) -
# log B(y, kappa), which does not cancel for a large kappa as the difference of
# log-gamma functions does, and log(m / (kappa + m)) is -log1p(kappa / m).
@inline function _llc_log_nb(y::Float64, m::Float64, kappa::Float64)
    y == 0 && return -kappa * log1p(m / kappa)
    return -log(y) - logbeta(y, kappa) - kappa * log1p(m / kappa) - y * log1p(kappa / m)
end

# log p_P(y | m), for m > 0.
@inline _llc_log_poisson(y::Float64, m::Float64) =
    -m + (y == 0 ? 0.0 : y * log(m)) - loggamma(y + 1)

# log p(0) of the count component.
@inline _llc_log_p0(family::Symbol, m::Float64, kappa::Float64) =
    _llc_has_kappa(family) ? -kappa * log1p(m / kappa) : -m

# log omega and log(1 - omega) from log f0 = e0 and log f1 = e1.
@inline function _llc_log_omega(e0::Float64, e1::Float64)
    total = _llm_logaddexp(e0, e1)
    return (e1 - total, e0 - total)
end

# The log probability of a count under a family (the likelihood of a row,
# with Z, xi and phi integrated out; supplement S.1.2).
function _llc_log_lik(
        family::Symbol, y::Float64, m::Float64, kappa::Float64,
        e0::Float64, e1::Float64
    )
    count = _llc_has_kappa(family) ? _llc_log_nb(y, m, kappa) : _llc_log_poisson(y, m)
    _llc_zero_inflated(family) || return count
    log_omega, log_excess = _llc_log_omega(e0, e1)
    y > 0 && return log_omega + count
    return _llm_logaddexp(log_excess, log_omega + count)
end

# The beta prime log density without its normaliser (section 4.4).
@inline _llc_log_kappa_prior(kappa::Float64, a::Float64, b::Float64) =
    (a - 1) * log(kappa) - (a + b) * log1p(kappa)

# ─── Inputs ─────────────────────────────────────────────────────────────────

function _llc_counts(y)
    y isa AbstractVector || throw(
        ArgumentError(
            "y must be a vector of counts, got $(typeof(y))"
        )
    )
    isempty(y) && throw(ArgumentError("y must not be empty"))
    out = Vector{Float64}(undef, length(y))
    for (i, v) in enumerate(y)
        (v isa Real && !(v isa Bool) && isfinite(v) && isinteger(v) && v >= 0) ||
            throw(ArgumentError("the counts must be nonnegative integers, got $(repr(v)) at $i"))
        Float64(v) <= 2.0^53 || throw(
            ArgumentError(
                "the counts must be at most 2^53, got $(repr(v)) at $i"
            )
        )
        out[i] = Float64(v)
    end
    return out
end

# The exposures t_i of `n` rows from `exposure` (t) or `offset` (log t), each
# a number or a vector of length n; 1 when neither is given.
function _llc_exposure(exposure, offset, n::Int)
    exposure === nothing || offset === nothing || throw(
        ArgumentError(
            "give exposure or offset (its logarithm), not both; got exposure = " *
                "$(summary(exposure)) and offset = $(summary(offset))"
        )
    )
    exposure === nothing && offset === nothing && return ones(n)
    name, values, transform = exposure === nothing ? ("offset", offset, exp) :
        ("exposure", exposure, identity)
    vector = values isa AbstractVector ? values : values isa Real ? fill(values, n) :
        throw(ArgumentError("$name must be a number or a vector, got $(typeof(values))"))
    length(vector) == n || throw(
        DimensionMismatch(
            "$name has $(length(vector)) entries and there are $n rows"
        )
    )
    out = Vector{Float64}(undef, n)
    for (i, v) in enumerate(vector)
        (v isa Real && !(v isa Bool) && isfinite(v)) || throw(
            ArgumentError(
                "$name must hold finite real numbers, got $(repr(v)) at $i"
            )
        )
        t = transform(Float64(v))
        (isfinite(t) && t > 0) || throw(
            ArgumentError(
                "the exposure must be positive and finite, got $t from $name = $(repr(v)) at $i"
            )
        )
        out[i] = t
    end
    return out
end

# A keyword that only some families take.
function _llc_refuse_for(name::AbstractString, value, family::Symbol, families, what)
    value === nothing && return nothing
    family in families && return nothing
    throw(
        ArgumentError(
            "$name is a parameter of $what ($(join(repr.(families), ", "))), " *
                "got $name = $(repr(value)) with family = $(repr(family))"
        )
    )
end

# ─── The sampler ────────────────────────────────────────────────────────────

# The state of one chain. `mean` is the forest of log f as a one-category
# log-linear state whose counts are Z_i y_i and whose per-row multipliers
# (`mean.phi`) are Z_i xi_i mu0_i; `zero` is the forest pair (f0, f1) as a
# two-category log-linear multinomial state with counts (1 - Z_i, Z_i) and
# n_i = 1, whose latent is phi_i.
mutable struct _LLCState{R <: AbstractRNG}
    const family::Symbol
    const y::Vector{Float64}
    const mu0::Vector{Float64}
    const mean::_LLMState{R}
    const zero::Union{Nothing, _LLMState{R}}
    const z::Vector{Bool}
    const kappa_prior::NTuple{2, Float64}
    kappa::Float64
    step::Float64
    kappa_proposed::Int
    kappa_accepted::Int
    const rng::R
end

function _LLCState(
        family::Symbol, data::BARTData{Float64}, prior::TreePrior,
        proposal::MoveProposal, y::Vector{Float64}, mu0::Vector{Float64}, m::Int, c::Float64,
        d::Float64, mz::Int, cz::Float64, dz::Float64, kappa_prior::NTuple{2, Float64},
        kappa::Float64, step::Float64, rng::AbstractRNG
    )
    n = length(y)
    mean = _LLMState(data, prior, proposal, reshape(copy(y), n, 1), m, c, d, rng)
    mean.phi .= mu0
    zero = _llc_zero_inflated(family) ?
        _LLMState(data, prior, proposal, [zeros(n) ones(n)], mz, cz, dz, rng) : nothing
    return _LLCState(
        family, y, mu0, mean, zero, fill(true, n), kappa_prior, kappa, step, 0, 0,
        rng
    )
end

# The mean of the count component at row i, mu0_i f(x_i).
@inline _llc_m(st::_LLCState, i::Int) = st.mu0[i] * exp(st.mean.eta[i, 1])

function _llc_log_lik_kappa(st::_LLCState, kappa::Float64)
    total = 0.0
    zero = st.zero
    for i in eachindex(st.y)
        e0, e1 = zero === nothing ? (0.0, 0.0) : (zero.eta[i, 1], zero.eta[i, 2])
        total += _llc_log_lik(st.family, st.y[i], _llc_m(st, i), kappa, e0, e1)
    end
    return total
end

# Step 1(a): kappa by a random walk on log(kappa); returns whether it moved.
function _llc_kappa_step!(st::_LLCState)
    a, b = st.kappa_prior
    current = log(st.kappa)
    proposed = current + st.step * randn(st.rng)
    kappa = exp(proposed)
    st.kappa_proposed += 1
    (isfinite(kappa) && kappa > 0) || return false
    log_ratio = (_llc_log_kappa_prior(kappa, a, b) + proposed + _llc_log_lik_kappa(st, kappa)) -
        (
        _llc_log_kappa_prior(st.kappa, a, b) + current +
            _llc_log_lik_kappa(st, st.kappa)
    )
    isnan(log_ratio) && throw(
        NumericalStateError(
            "the log acceptance ratio of the dispersion step is NaN (kappa = $(st.kappa), " *
                "proposed $kappa)"
        )
    )
    accepted = -randexp(st.rng) < min(0.0, log_ratio)
    if accepted
        st.kappa = kappa
        st.kappa_accepted += 1
    end
    return accepted
end

# Step 1(b): Z_i given kappa, f, f0 and f1.
function _llc_draw_z!(st::_LLCState)
    zero = st.zero
    for i in eachindex(st.y)
        z = if st.y[i] > 0
            true
        else
            log_omega, log_excess = _llc_log_omega(zero.eta[i, 1], zero.eta[i, 2])
            log_count = log_omega + _llc_log_p0(st.family, _llc_m(st, i), st.kappa)
            -randexp(st.rng) < log_count - _llm_logaddexp(log_excess, log_count)
        end
        st.z[i] = z
        zero.counts[i, 1] = z ? 0.0 : 1.0
        zero.counts[i, 2] = z ? 1.0 : 0.0
        st.mean.counts[i, 1] = z ? st.y[i] : 0.0
    end
    return st
end

# Step 1(c), the xi_i (negative binomial families) or xi_i = 1 (zero-inflated
# Poisson): the multipliers Z_i xi_i mu0_i of the trees of f.
function _llc_draw_xi!(st::_LLCState)
    nb = _llc_has_kappa(st.family)
    for i in eachindex(st.y)
        if !st.z[i]
            st.mean.phi[i] = 0.0
        elseif nb
            rate = st.kappa + _llc_m(st, i)
            (isfinite(rate) && rate > 0) || throw(
                NumericalStateError(
                    "the rate of the latent xi of row $i is $rate"
                )
            )
            st.mean.phi[i] = _rand_gamma(st.rng, st.kappa + st.y[i]) / rate * st.mu0[i]
        else
            st.mean.phi[i] = st.mu0[i]
        end
    end
    return st
end

# One sweep (supplement S.1.3); returns whether the dispersion step moved
# (false without a dispersion).
function _llc_sweep!(st::_LLCState)
    moved = _llc_has_kappa(st.family) ? _llc_kappa_step!(st) : false
    _llc_zero_inflated(st.family) && _llc_draw_z!(st)
    st.family === :poisson || _llc_draw_xi!(st)
    zero = st.zero
    if zero !== nothing
        _llm_latents!(zero)            # phi_i ~ Gamma(1, rate f0 + f1)
        for j in 1:2, h in eachindex(zero.trees[j])
            _llm_update_tree!(zero, j, h)
        end
    end
    for h in eachindex(st.mean.trees[1])
        _llm_update_tree!(st.mean, 1, h)
    end
    return moved
end

const _LLC_TARGET_ACCEPTANCE = 0.23
const _LLC_INITIAL_STEP = 0.3

"""
    bart_loglinear_count(X, y; family = :poisson, exposure = nothing,
                         offset = nothing, mu0 = nothing, ntrees = 200, a0 = 2.0,
                         ntrees_zero = 100, a0_zero = 3.5 / sqrt(2),
                         kappa_prior = (5.0, 3.0), kappa_step = nothing,
                         nsave = 1000, nburn = 1000, nthin = 1, nchains = 1,
                         alpha = 0.95, beta = 2.0, min_leaf_n = 1,
                         max_depth = nothing, grow_weight = 0.25,
                         prune_weight = 0.25, change_weight = 0.4,
                         swap_weight = 0.1, cutpoints = nothing, seed = nothing,
                         rng = nothing) -> LogLinearCountFit

Fit Murray's (2021) log-linear BART model to counts `y` (nonnegative
integers): the mean of the count distribution at row `i` is
`mu0 * t_i * f(x_i)`, with `log f` a sum of `ntrees` trees, `t_i` the row's
exposure and `mu0` a base rate.

`family` chooses the likelihood:

- `:poisson`, Poisson counts;
- `:negbin`, negative binomial counts with dispersion `kappa`,
  `Var(y) = m (1 + m / kappa)` for mean `m`;
- `:zip` and `:zinb`, the same with zero inflation: a zero is an excess
  zero with probability `1 - omega(x)`, `omega(x) = f1(x) / (f0(x) + f1(x))`,
  `log f0` and `log f1` each a sum of `ntrees_zero` trees, so that the log
  odds of an excess zero is a log-linear BART logistic regression.

`exposure` (`t_i`, positive) or `offset` (`log t_i`), each a number or a
vector, gives each row's exposure, 1 by default; `mu0` defaults to the
pooled rate `sum(y) / sum(t)`, which centres the prior of the mean at the
rate that ignores `x` (this default is this package's; the paper leaves
`mu0` to the user).

Each leaf of every tree has the symmetric conjugate prior of
[`bart_loglinear_multinomial`](@ref), calibrated so that `log f(x)` is
approximately `N(0, a0^2)`: `mu0 * t * f(x)` then lies within a factor
`exp(2 a0)` of `mu0 * t` with probability about 0.95. The paper suggests
`a0 = (log(y_star) - log(mu0)) / 2` for a near-maximum count `y_star`; the
defaults `ntrees = 200`, `a0 = 2` are those of its patent example, and
`ntrees_zero = 100`, `a0_zero = 3.5 / sqrt(2)` (log odds of an excess zero
approximately `N(0, 2 a0_zero^2)`) its suggested defaults for the zero
inflation. `kappa` has the beta prime prior
`p(kappa) ∝ kappa^(a - 1) (1 + kappa)^(-(a + b))` with `(a, b) = kappa_prior`,
a `Beta(a, b)` prior on `kappa / (1 + kappa)`; the default `(5, 3)` (mode 1,
mean 2.5) is the patent example's. The tree prior is Chipman, George and
McCulloch's (`alpha`, `beta`, `min_leaf_n`, `max_depth`, as for
[`TreePrior`](@ref)).

The sampler is the paper's data augmentation (its supplement, section
S.1.3): each sweep draws `kappa` by a random-walk Metropolis-Hastings step
on `log(kappa)` with the latent variables integrated out, then the
zero-inflation indicators, the negative binomial's gamma latent variables
and the zero-inflation model's exponential latent variables from their
conditionals, then every tree of `f0`, `f1` and `f` by a grow, prune, change
or swap move with its leaves integrated out, and its leaves from their
conditionals. The random walk's scale is `kappa_step`; with the default
`nothing` it starts at 0.3 and is adapted during burn-in towards an
acceptance rate of 0.23 (the paper's target; the scheme is this package's),
then held fixed, and a number fixes it throughout. Every kept draw is from
an exact MCMC kernel. `nburn` sweeps are discarded and `nsave` kept, one
every `nthin`, in each of `nchains` chains (run in parallel when Julia has
several threads; a seed alone reproduces the run). Without `seed` or `rng`
the run is unseeded and the drawn seed recorded.

`kappa_prior` and `kappa_step` are refused for the Poisson families, and
`ntrees_zero` and `a0_zero` without zero inflation. Not offered:
observation weights (`weights` or `weight_convention` other than `nothing`
raises an `ArgumentError`; use `exposure` for rows observed over different
periods), hurdle models and grow-from-root sweeps.

Read the fit with `predict(fit, X)` (the posterior mean of `E(y | x)` at
exposure 1, or at the `exposure` given), `fitted(fit)`,
[`credible_interval`](@ref credible_interval(::LogLinearCountFit, ::Any)),
[`posterior_predictive`](@ref posterior_predictive(::LogLinearCountFit, ::Any))
(draws of new counts) and
[`predictive_interval`](@ref predictive_interval(::LogLinearCountFit, ::Any)).

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.005:0.01:0.995), 100, 1);

julia> y = [x < 0.5 ? (1, 2, 3)[i % 3 + 1] : (10, 14, 11, 13, 12)[i % 5 + 1]
            for (i, x) in enumerate(vec(X))];

julia> fit = bart_loglinear_count(X, y; family = :negbin, ntrees = 20, nsave = 200,
           nburn = 200, seed = 1)
LogLinearCountFit(:negbin, 200 draws, 20 trees)

julia> m = predict(fit, [0.25; 0.75;;]);

julia> 1 < m[1] < 3.5, 9 < m[2] < 15
(true, true)
```
"""
function bart_loglinear_count(
        X::AbstractMatrix, y; family::Symbol = :poisson,
        exposure = nothing, offset = nothing, mu0 = nothing, ntrees = 200, a0::Real = 2.0,
        ntrees_zero = nothing, a0_zero = nothing, kappa_prior = nothing, kappa_step = nothing,
        nsave = 1000, nburn = 1000, nthin = 1, nchains = 1, alpha = 0.95, beta = 2.0,
        min_leaf_n = 1, max_depth = nothing, grow_weight = 0.25, prune_weight = 0.25,
        change_weight = 0.4, swap_weight = 0.1, cutpoints = nothing, seed = nothing,
        rng = nothing, weights = nothing, weight_convention = nothing
    )
    _refuse_observation_weights(
        "bart_loglinear_count", weights, weight_convention;
        planned = false, reason = "a count is its own replication; give rows observed " *
            "over different periods an exposure"
    )
    _check_choice("family", family, _LLC_FAMILIES)
    _llc_refuse_for(
        "kappa_prior", kappa_prior, family, (:negbin, :zinb),
        "the negative binomial families"
    )
    _llc_refuse_for(
        "kappa_step", kappa_step, family, (:negbin, :zinb),
        "the negative binomial families"
    )
    _llc_refuse_for(
        "ntrees_zero", ntrees_zero, family, (:zip, :zinb),
        "the zero-inflated families"
    )
    _llc_refuse_for("a0_zero", a0_zero, family, (:zip, :zinb), "the zero-inflated families")
    draws = _check_integer("nsave", nsave; min = 1)
    warmup = _check_integer("nburn", nburn; min = 0)
    step = _check_integer("nthin", nthin; min = 1)
    chains = _check_integer("nchains", nchains; min = 1)
    m = _check_integer("ntrees", ntrees; min = 1)
    scale = _check_positive("a0", a0)
    counts = _llc_counts(y)
    n = length(counts)
    size(X, 1) == n || throw(DimensionMismatch("X has $(size(X, 1)) rows and y has $n"))
    t = _llc_exposure(exposure, offset, n)
    base = if mu0 === nothing
        sum(counts) > 0 || throw(
            ArgumentError(
                "every count is zero, so the default mu0 = sum(y) / sum(exposure) is 0; give mu0"
            )
        )
        sum(counts) / sum(t)
    else
        _check_positive("mu0", mu0)
    end
    c, d = _llm_calibrate(scale, m)
    zi = _llc_zero_inflated(family)
    mz = zi ? _check_integer("ntrees_zero", something(ntrees_zero, 100); min = 1) : 0
    scale_zero = zi ? _check_positive("a0_zero", something(a0_zero, _LLM_DEFAULT_A0)) : nothing
    cz, dz = zi ? _llm_calibrate(scale_zero, mz) : (NaN, NaN)
    nb = _llc_has_kappa(family)
    prior_kappa = if nb
        pair = something(kappa_prior, (5.0, 3.0))
        (pair isa Tuple && length(pair) == 2) || throw(
            ArgumentError(
                "kappa_prior must be a tuple (a, b), got $(repr(pair))"
            )
        )
        (_check_positive("kappa_prior[1]", pair[1]), _check_positive("kappa_prior[2]", pair[2]))
    else
        nothing
    end
    adapt = nb && kappa_step === nothing
    initial_step = nb ? (
            kappa_step === nothing ? _LLC_INITIAL_STEP :
            _check_positive("kappa_step", kappa_step)
        ) : NaN
    proposal = MoveProposal(;
        grow_weight = grow_weight, prune_weight = prune_weight,
        change_weight = change_weight, swap_weight = swap_weight
    )
    data = BARTData(X, counts; cutpoints = cutpoints)
    prior = TreePrior(;
        alpha = alpha, beta = beta, min_leaf_n = min_leaf_n,
        max_depth = max_depth
    )
    mu0_rows = base .* t
    streams, realized_seed = _chain_streams(seed, rng, chains)
    function run_chain(chain)
        st = _LLCState(
            family, data, prior, proposal, counts, mu0_rows, m, c, d, mz, cz, dz,
            something(prior_kappa, (1.0, 1.0)), 1.0, initial_step, streams[chain]
        )
        for sweep in 1:warmup
            moved = _llc_sweep!(st)
            if adapt
                st.step = clamp(
                    st.step * exp((moved - _LLC_TARGET_ACCEPTANCE) / sqrt(sweep)),
                    1.0e-4, 1.0e2
                )
            end
        end
        st.kappa_proposed = 0
        st.kappa_accepted = 0
        kept = Vector{Vector{Tree{Float64}}}(undef, draws)
        kept_zero = Vector{Vector{Vector{Tree{Float64}}}}(undef, zi ? draws : 0)
        kappas = zeros(nb ? draws : 0)
        for k in 1:draws
            for _ in 1:step
                _llc_sweep!(st)
            end
            kept[k] = [deepcopy(s.tree) for s in st.mean.trees[1]]
            zi && (kept_zero[k] = [[deepcopy(s.tree) for s in forest] for forest in st.zero.trees])
            nb && (kappas[k] = st.kappa)
        end
        zero_moves = zi ? copy(st.zero.moves) : zeros(Int, 8)
        return (
            trees = kept, zero_trees = kept_zero, kappa = kappas,
            moves = copy(st.mean.moves), zero_moves = zero_moves, step = st.step,
            kappa_moves = (st.kappa_proposed, st.kappa_accepted),
        )
    end
    parts = _run_chains(run_chain, chains)
    acceptance(v) = _LLCAcceptance(Tuple(v))
    return LogLinearCountFit(
        data, family, _pool_chains([p.trees for p in parts]),
        zi ? _pool_chains([p.zero_trees for p in parts]) : Vector{Vector{Tree{Float64}}}[],
        nb ? _chain_matrix([p.kappa for p in parts]) : nothing, t, base, m, scale, c, d, mz,
        scale_zero, zi ? cz : nothing, zi ? dz : nothing, prior_kappa,
        nb ? [p.step for p in parts] : nothing,
        nb ? (
                proposed = sum(p.kappa_moves[1] for p in parts),
                accepted = sum(p.kappa_moves[2] for p in parts),
            ) : nothing,
        prior.alpha, prior.beta,
        (
            proposal.grow_weight, proposal.prune_weight, proposal.change_weight,
            proposal.swap_weight,
        ), acceptance(reduce(+, [p.moves for p in parts])),
        zi ? acceptance(reduce(+, [p.zero_moves for p in parts])) : nothing, realized_seed,
        draws, warmup, step, chains
    )
end

# ─── Reading the fit ────────────────────────────────────────────────────────

@inline function _llc_sum(trees, bins::AbstractMatrix, i::Int)
    total = 0.0
    for tree in trees
        total += tree.value[leaf_node(tree, bins, i)]
    end
    return total
end

# Draws of `quantity` at the rows of `bins` with exposures `t`, `nrows ×
# ndraws` (chain by chain).
function _llc_values(
        fit::LogLinearCountFit, bins::AbstractMatrix, t::Vector{Float64},
        quantity::Symbol
    )
    _check_choice("quantity", quantity, _LLC_QUANTITIES)
    zi = _llc_zero_inflated(fit.family)
    quantity === :excess_zero && !zi && throw(
        ArgumentError(
            "quantity = :excess_zero needs a zero-inflated family (:zip or :zinb), " *
                "got family = $(repr(fit.family))"
        )
    )
    nrows = size(bins, 1)
    out = Matrix{Float64}(undef, nrows, length(fit.trees))
    for d in eachindex(fit.trees), i in 1:nrows
        if quantity === :excess_zero
            forests = fit.zero_trees[d]
            out[i, d] = exp(
                last(
                    _llc_log_omega(
                        _llc_sum(forests[1], bins, i),
                        _llc_sum(forests[2], bins, i)
                    )
                )
            )
            continue
        end
        value = fit.mu0 * t[i] * exp(_llc_sum(fit.trees[d], bins, i))
        if quantity === :mean && zi
            forests = fit.zero_trees[d]
            value *= exp(
                first(
                    _llc_log_omega(
                        _llc_sum(forests[1], bins, i),
                        _llc_sum(forests[2], bins, i)
                    )
                )
            )
        end
        out[i, d] = value
    end
    return out
end

# `nrows × ndraws` as `(nsave, nchains, nrows)`.
_llc_draws3(fit::LogLinearCountFit, values::Matrix{Float64}) =
    permutedims(reshape(values, size(values, 1), fit.nsave, fit.nchains), (2, 3, 1))

"""
    predict(fit::LogLinearCountFit, Xnew; exposure = nothing, offset = nothing,
            quantity = :mean, draws = false)

The posterior mean at each row of `Xnew` of

- `quantity = :mean`: the expected count `E(y | x) = omega(x) mu0 t f(x)`
  (`omega = 1` without zero inflation);
- `:count_mean`: the mean of the count component, `mu0 t f(x)`;
- `:excess_zero`: the probability of an excess zero, `1 - omega(x)`
  (zero-inflated families only),

where `t` is the row's exposure, from `exposure` or `offset = log(t)` (a
number or a vector with one entry per row), 1 by default. With
`draws = true`, the draws, an array of size `(nsave, nchains, nrows)`.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.01:0.02:0.99), 50, 1); y = [x < 0.5 ? 0 : 5 for x in vec(X)];

julia> fit = bart_loglinear_count(X, y; family = :zip, ntrees = 5, ntrees_zero = 5,
           nsave = 20, nburn = 20, seed = 3);

julia> predict(fit, [0.8;;]; exposure = 2) ≈ 2 .* predict(fit, [0.8;;])
true

julia> size(predict(fit, [0.2; 0.8;;]; quantity = :excess_zero, draws = true))
(20, 1, 2)
```
"""
function predict(
        fit::LogLinearCountFit, Xnew::AbstractMatrix; exposure = nothing,
        offset = nothing, quantity::Symbol = :mean, draws::Bool = false
    )
    bins = bin_predictors(fit.data, Xnew)
    values = _llc_values(fit, bins, _llc_exposure(exposure, offset, size(bins, 1)), quantity)
    draws && return _llc_draws3(fit, values)
    return vec(sum(values; dims = 2)) ./ size(values, 2)
end

"""
    fitted(fit::LogLinearCountFit; quantity = :mean) -> Vector{Float64}

The posterior mean of `quantity` (as for [`predict`](@ref
predict(::LogLinearCountFit, ::AbstractMatrix))) at the training rows, with
their exposures.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.01:0.02:0.99), 50, 1); y = [x < 0.5 ? 1 : 4 for x in vec(X)];

julia> fit = bart_loglinear_count(X, y; exposure = 2.0, ntrees = 5, nsave = 20, nburn = 20,
           seed = 4);

julia> fitted(fit) ≈ predict(fit, X; exposure = 2.0)
true
```
"""
function fitted(fit::LogLinearCountFit; quantity::Symbol = :mean)
    values = _llc_values(fit, fit.data.bins, fit.exposure, quantity)
    return vec(sum(values; dims = 2)) ./ size(values, 2)
end

"""
    credible_interval(fit::LogLinearCountFit, X; level = 0.95, exposure = nothing,
                      offset = nothing, quantity = :mean) -> (; lower, upper)

The equal-tailed `level` credible interval at each row of `X` of the
quantity of [`predict`](@ref predict(::LogLinearCountFit, ::AbstractMatrix))
(the expected count by default), from its draws pooled over chains.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.01:0.02:0.99), 50, 1); y = [x < 0.5 ? 1 : 4 for x in vec(X)];

julia> fit = bart_loglinear_count(X, y; ntrees = 5, nsave = 30, nburn = 20, seed = 5);

julia> ci = credible_interval(fit, [0.2; 0.8;;]);

julia> all(ci.lower .<= predict(fit, [0.2; 0.8;;]) .<= ci.upper)
true
```
"""
credible_interval(fit::LogLinearCountFit, X; level = 0.95, kwargs...) =
    _draws_interval(predict(fit, X; draws = true, kwargs...), level)

"""
    posterior_predictive(fit::LogLinearCountFit, X; exposure = nothing,
                         offset = nothing, rng = Random.default_rng())
        -> Array{Int,3}

Draws of new counts at the rows of `X` (with exposures as for
[`predict`](@ref predict(::LogLinearCountFit, ::AbstractMatrix))), of size
`(nsave, nchains, nrows)`: for each retained draw, a count from that draw's
distribution. With zero inflation, a uniform variate first decides an
excess zero (probability `1 - omega(x)`); a negative binomial count is a
Poisson count whose mean is multiplied by a `Gamma(kappa, rate kappa)`
variate. Poisson variates are exact (Knuth's method by gamma and beta
variates). The variates come from `rng` element by element in the storage
order of the result, so the call is reproducible given `rng`.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees, Random

julia> X = reshape(collect(0.01:0.02:0.99), 50, 1); y = [x < 0.5 ? 1 : 4 for x in vec(X)];

julia> fit = bart_loglinear_count(X, y; family = :negbin, ntrees = 5, nsave = 30, nburn = 20,
           seed = 6);

julia> counts = posterior_predictive(fit, [0.2; 0.8;;]; rng = Xoshiro(1));

julia> size(counts), eltype(counts), all(>=(0), counts)
((30, 1, 2), Int64, true)
```
"""
function posterior_predictive(
        fit::LogLinearCountFit, X; exposure = nothing,
        offset = nothing, rng::AbstractRNG = default_rng()
    )
    bins = bin_predictors(fit.data, X)
    nrows = size(bins, 1)
    t = _llc_exposure(exposure, offset, nrows)
    means = _llc_draws3(fit, _llc_values(fit, bins, t, :count_mean))
    zi = _llc_zero_inflated(fit.family)
    excess = zi ? _llc_draws3(fit, _llc_values(fit, bins, t, :excess_zero)) : nothing
    nb = _llc_has_kappa(fit.family)
    out = Array{Int, 3}(undef, fit.nsave, fit.nchains, nrows)
    for i in 1:nrows, c in 1:fit.nchains, d in 1:fit.nsave
        if zi && rand(rng) < excess[d, c, i]
            out[d, c, i] = 0
            continue
        end
        rate = means[d, c, i]
        if nb
            kappa = fit.kappa[d, c]
            rate *= _rand_gamma(rng, kappa) / kappa
        end
        draw = _fd_poisson(rng, rate)
        draw <= 2.0^53 || throw(
            NumericalStateError(
                "a predictive count above 2^53 (mean $rate) cannot be drawn exactly"
            )
        )
        out[d, c, i] = Int(draw)
    end
    return out
end

"""
    predictive_interval(fit::LogLinearCountFit, X; level = 0.95,
                        rng = Random.default_rng(), exposure = nothing,
                        offset = nothing) -> (; lower, upper)

The equal-tailed `level` interval of the [`posterior_predictive`](@ref
posterior_predictive(::LogLinearCountFit, ::Any)) counts at each row of `X`,
pooled over chains (type 7 quantiles of the integer draws, so an endpoint
may fall between two counts).

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees, Random

julia> X = reshape(collect(0.01:0.02:0.99), 50, 1); y = [x < 0.5 ? 1 : 4 for x in vec(X)];

julia> fit = bart_loglinear_count(X, y; ntrees = 5, nsave = 50, nburn = 20, seed = 7);

julia> p = predictive_interval(fit, [0.2; 0.8;;]; rng = Xoshiro(2));

julia> ci = credible_interval(fit, [0.2; 0.8;;]);

julia> all(p.upper .- p.lower .> ci.upper .- ci.lower)
true
```
"""
predictive_interval(
    fit::LogLinearCountFit, X; level = 0.95,
    rng::AbstractRNG = default_rng(), kwargs...
) =
    _draws_interval(Float64.(posterior_predictive(fit, X; rng = rng, kwargs...)), level)

# Split counts per draw, `nsave × nchains × p`, summed over the trees of f and,
# with zero inflation, of f0 and f1.
function _llc_varcounts(fit::LogLinearCountFit)
    counts = zeros(Int, fit.nsave, fit.nchains, size(fit.data.bins, 2))
    for k in eachindex(fit.trees)
        c, d = divrem(k - 1, fit.nsave)
        for tree in fit.trees[k], node in internal_nodes(tree)
            counts[d + 1, c + 1, tree.variable[node]] += 1
        end
        isempty(fit.zero_trees) && continue
        for forest in fit.zero_trees[k], tree in forest, node in internal_nodes(tree)
            counts[d + 1, c + 1, tree.variable[node]] += 1
        end
    end
    return counts
end

# The tree moves of every forest pooled, and the dispersion step's rate after
# burn-in (NaN without a dispersion).
function _llc_acceptance_rates(fit::LogLinearCountFit)
    moves = fit.zero_acceptance === nothing ? fit.acceptance :
        _LLCAcceptance(Tuple(collect(fit.acceptance) .+ collect(fit.zero_acceptance)))
    kappa = fit.kappa_acceptance === nothing ? NaN :
        _rate(fit.kappa_acceptance.accepted, fit.kappa_acceptance.proposed)
    return merge(_acceptance(moves), (kappa = kappa,))
end
