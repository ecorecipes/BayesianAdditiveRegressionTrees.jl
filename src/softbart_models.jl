# Soft decision-tree ensembles, backlog gap 8: the embeddable soft forest,
# the varying-coefficient model and the partial-linear model.
#
# Written for this package (clean room, implementer role) from the
# maintainer-approved specification design note specs/softbart-addendum-1
# (with design note specs/softbart) and the derivation of the weighted and
# tempered conditionals in design note specs/observation-weights-soft. No
# engine source was read. The provenance record is
# design note provenance/native-softbart-addendum.
#
# Varying-coefficient model: y = alpha(x) + z beta(x) + e, e ~ N(0, sigma^2 /
# omega), alpha and beta two soft-tree ensembles. One iteration updates the
# alpha ensemble on y - z beta(x) (which also draws sigma), then the beta
# ensemble on the pseudo-response (y - alpha(x)) / z with precisions z^2
# omega at that sigma: as a function of beta, N((y - alpha) / z | beta,
# sigma^2 / (z^2 omega)) is proportional to N(y | alpha + z beta, sigma^2 /
# omega), so the step is the exact conditional. A row with z = 0 carries no
# information about beta and enters that step with precision 0 (SoftBart
# 1.0.3 makes every draw non-finite there; specification addendum 1).
#
# Partial-linear model: y = r(x) + Z b + e with a flat prior on b. One
# iteration draws b | r, sigma ~ N((Z'PZ)^-1 Z'P (y - r), sigma^2 (Z'PZ)^-1),
# P the temperature times the observation precisions, then updates the
# forest on y - Z b (which draws sigma). SoftBart 1.0.3 does not temper the
# draw of b; here it is tempered, so the chain targets the tempered posterior
# at every temperature.

# ─── Embeddable soft forest ─────────────────────────────────────────────────

"""
    SoftSampler(X, y; ntrees = 20, k = 2.0, alpha = 0.95, beta = 2.0,
                width = 0.1, bandwidth_rate = 10.0, update_bandwidth = true,
                sparse = true, sparse_start = 1, groups = nothing,
                concentration = 1.0, concentration_scale = nothing,
                concentration_shape = (0.5, 1.0), sigma_hat = nothing,
                sigma_mu = nothing, update_sigma = true, update_sigma_mu = true,
                update_alpha = false, update_beta = false,
                update_bandwidth_rate = false, update_ntrees = false,
                ntrees_probability = nothing, temperature = 1.0,
                weights = nothing, weight_convention = :precision,
                proposal_max_leaves = 256, predictors = :ecdf,
                standardize = true, seed = nothing, rng = nothing, chain = 1)

An embeddable soft-tree forest with a Gaussian likelihood: the transition of
[`bart_soft`](@ref) as a sampler that a larger Gibbs scheme drives one
sweep at a time ([`sample!`](@ref)), changing the response it sees between
sweeps ([`set_response!`](@ref)) or its weights ([`set_weights!`](@ref)).
The predictor maps, the response standardisation (`standardize`) and the
default `sigma_hat` are fixed from the `X` and `y` it is created with; later
responses are in the same original units. The split proportions and their
concentration move from sweep `sparse_start` (with `sparse`). The keywords
are those of [`bart_soft`](@ref); `seed` with `chain = c` gives the stream
of chain `c` of `bart_soft(...; seed)`, so `bart_soft(X, y; nburn, seed)`
and `SoftSampler(X, y; seed, sparse_start = nburn ÷ 2 + 1)` run the same
chain.

[`fitted`](@ref), [`predict`](@ref) and [`sigma`](@ref) report the current
state in the original units. The sampler offers no rollback: the state is
the current draw, which a caller copies if it needs to return to it.

The prior-redraw and tree-count-birth proposals are bounded by
`proposal_max_leaves` as in [`bart_soft`](@ref) (the posterior is
unchanged); [`proposal_cap_events`](@ref) gives the sampler's running counts
of the bound's events, and [`sample!`](@ref) warns once per sampler, on the
first call in which they rise.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.01:0.02:0.99), 50, 1);

julia> s = SoftSampler(X, sin.(4 .* vec(X)); ntrees = 5, seed = 1)
SoftSampler(50 observations, 1 predictors, 5 trees, 0 sweeps)

julia> sample!(s, 20);

julia> set_response!(s, cos.(4 .* vec(X)));

julia> sample!(s, 20); length(fitted(s)), s.nsweeps
(50, 40)
```
"""
mutable struct SoftSampler
    const state::_SoftSampler
    const maps::Vector{_SoftColumnMap}
    const response_offset::Float64
    const response_scale::Float64
    const seed::UInt64
    const raw_weights::Vector{Float64}
    weight_convention::Symbol
    nsweeps::Int
    cap_warned::Bool    # whether the bound on the proposals has been reported
end

function SoftSampler(
        X, y; ntrees = 20, k = 2.0, alpha::Real = 0.95, beta::Real = 2.0,
        width::Real = 0.1, bandwidth_rate::Real = 10.0, update_bandwidth::Bool = true,
        sparse::Bool = true, sparse_start = 1, groups = nothing, concentration::Real = 1.0,
        concentration_scale = nothing, concentration_shape = (0.5, 1.0), sigma_hat = nothing,
        sigma_mu = nothing, update_sigma::Bool = true, update_sigma_mu::Bool = true,
        update_alpha = false, update_beta = false, update_bandwidth_rate = false,
        update_ntrees = false, ntrees_probability = nothing, temperature::Real = 1.0,
        weights = nothing, weight_convention = :precision, proposal_max_leaves = 256,
        predictors::Symbol = :ecdf, standardize::Bool = true, seed = nothing, rng = nothing,
        chain = 1
    )
    T = _check_integer("ntrees", ntrees; min = 1)
    start = _check_integer("sparse_start", sparse_start; min = 1)
    c = _check_integer("chain", chain; min = 1)
    bound = _soft_proposal_bound(proposal_max_leaves)
    shape = _soft_check_base(;
        alpha, beta, width, bandwidth_rate, concentration,
        concentration_shape, update_alpha
    )
    q, kappa = _soft_extension_options(
        T; alpha, update_alpha, update_beta, update_bandwidth,
        update_bandwidth_rate, update_ntrees, ntrees_probability, temperature
    )
    pre = _soft_predictors(X, groups, predictors, concentration_scale)
    n = size(pre.Xraw, 1)
    ys, center, scale = _soft_gaussian_response(y, n, standardize)
    raw, convention, omega = _soft_weights(weights, weight_convention, n)
    kk = _check_positive("k", k)
    sh = sigma_hat === nothing ? noise_scale_estimate(pre.Xraw, ys).sigest :
        _check_positive("sigma_hat", sigma_hat)
    smu0 = sigma_mu === nothing ? 3 / (kk * sqrt(T)) : _check_positive("sigma_mu", sigma_mu)
    settings = _soft_settings(
        T, start, Float64(sh), Float64(smu0), update_sigma, q, kappa;
        alpha, beta, width, bandwidth_rate, update_bandwidth, update_sigma_mu, sparse,
        A = pre.A, concentration_shape = shape, update_alpha, update_beta,
        update_bandwidth_rate, update_ntrees, proposal_max_leaves = bound
    )
    realized_seed = _resolve_seed(seed, rng)
    state = _SoftSampler(
        pre.Xs, ys, nothing, 0.0, pre.group, settings,
        _chain_rng(realized_seed, c); concentration = concentration,
        precision = _soft_row_precision(omega, kappa, n)
    )
    return SoftSampler(
        state, pre.maps, center, scale, realized_seed,
        raw === nothing ? Float64[] : raw, convention, 0, false
    )
end

function Base.show(io::IO, s::SoftSampler)
    n, p = size(s.state.X)
    print(
        io, "SoftSampler(", n, " observations, ", p, " predictors, ", length(s.state.trees),
        " trees, ", s.nsweeps, " sweeps",
        _soft_cap_suffix(sum(values(s.state.cap_events); init = 0)), ")"
    )
    return nothing
end

proposal_cap_events(s::SoftSampler) = copy(s.state.cap_events)

"""
    sample!(sampler::SoftSampler, nsweeps) -> sampler

Run `nsweeps` iterations of the soft-tree transition: every tree's moves and
leaves, then `sigma`, `sigma_mu`, the learned tree-prior parameters and
bandwidth rate, the split proportions and, with `update_ntrees`, the
tree-count move.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.01:0.02:0.99), 50, 1);

julia> s = sample!(SoftSampler(X, vec(X); ntrees = 3, seed = 2), 10);

julia> s.nsweeps
10
```
"""
function sample!(s::SoftSampler, nsweeps)
    m = _check_integer("nsweeps", nsweeps; min = 0)
    before = sum(values(s.state.cap_events); init = 0)
    for _ in 1:m
        _soft_iterate!(s.state)
    end
    s.nsweeps += m
    # One warning per sampler, on the first call in which the bound acts: a
    # sampler driven one sweep at a time would otherwise warn at every sweep.
    if !s.cap_warned && sum(values(s.state.cap_events); init = 0) > before
        s.cap_warned = true
        st = s.state.settings
        _soft_cap_warning(
            ("" => Dict(k => [v] for (k, v) in s.state.cap_events),),
            st.proposal_max_leaves, st
        )
    end
    return s
end

"""
    set_response!(sampler::SoftSampler, y) -> sampler

Replace the response of a [`SoftSampler`](@ref) between sweeps, in the
original units (mapped by the standardisation fixed at construction). The
trees, leaves and scales are kept.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.01:0.02:0.99), 50, 1);

julia> s = sample!(SoftSampler(X, vec(X); ntrees = 3, seed = 2), 5);

julia> set_response!(s, 2 .* vec(X)) === s
true
```
"""
function set_response!(s::SoftSampler, y::AbstractVector)
    n = length(s.state.y)
    length(y) == n || throw(
        ArgumentError(
            "y must have one element per training row ($n), got length $(length(y))"
        )
    )
    for (i, v) in enumerate(y)
        (v isa Real && !ismissing(v) && isfinite(v)) || throw(
            ArgumentError(
                "y must hold finite real numbers, got $(repr(v)) at $i"
            )
        )
        s.state.y[i] = (Float64(v) - s.response_offset) / s.response_scale
    end
    return s
end

"""
    set_weights!(sampler::SoftSampler, weights; weight_convention = nothing) -> sampler

Replace the known observation weights of a [`SoftSampler`](@ref) between
sweeps (`nothing` for none), with `weight_convention = :precision` or
`:sd_multiplier` (by default the sampler's current one, or `:precision`).
The temperature is kept.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.01:0.02:0.99), 50, 1);

julia> s = SoftSampler(X, vec(X); ntrees = 3, seed = 2);

julia> set_weights!(s, fill(2.0, 50); weight_convention = :sd_multiplier);

julia> s.weight_convention, s.state.precision[1]
(:sd_multiplier, 0.25)
```
"""
function set_weights!(s::SoftSampler, weights; weight_convention = nothing)
    n = length(s.state.y)
    kappa = s.state.settings.temperature
    if weights === nothing
        empty!(s.raw_weights)
        s.weight_convention = :none
        _soft_set_precision!(s.state, _soft_row_precision(Float64[], kappa, n))
        return s
    end
    convention = weight_convention !== nothing ? weight_convention :
        s.weight_convention === :none ? :precision : s.weight_convention
    raw, convention, omega = _soft_weights(weights, convention, n)
    resize!(s.raw_weights, n)
    copyto!(s.raw_weights, raw)
    s.weight_convention = convention
    _soft_set_precision!(s.state, _soft_row_precision(omega, kappa, n))
    return s
end

"""
    fitted(sampler::SoftSampler) -> Vector{Float64}

The current fit of the forest at the training rows, in the original units
of the response: the state of the last sweep, not a posterior mean.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.01:0.02:0.99), 50, 1);

julia> s = sample!(SoftSampler(X, vec(X); ntrees = 3, seed = 2), 5);

julia> fitted(s) ≈ predict(s, X)
true
```
"""
fitted(s::SoftSampler) = s.state.total .* s.response_scale .+ s.response_offset

"""
    predict(sampler::SoftSampler, X) -> Vector{Float64}

The current forest at the rows of `X` (mapped by the training maps), in the
original units of the response.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.01:0.02:0.99), 50, 1);

julia> s = sample!(SoftSampler(X, vec(X); ntrees = 3, seed = 2), 5);

julia> length(predict(s, [0.5;;]))
1
```
"""
function predict(s::SoftSampler, X)
    Z = _soft_transform(s.maps, X)
    acc = zeros(size(Z, 1))
    for t in s.state.trees
        acc .+= _soft_tree_values(t, Z)
    end
    return acc .* s.response_scale .+ s.response_offset
end

"""
    sigma(sampler::SoftSampler) -> Float64

The current noise standard deviation of a [`SoftSampler`](@ref), in the
original units of the response.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.01:0.02:0.99), 50, 1);

julia> sigma(sample!(SoftSampler(X, vec(X); ntrees = 3, seed = 2), 5)) > 0
true
```
"""
sigma(s::SoftSampler) = s.state.sigma * s.response_scale

# ─── Shared by the two models ───────────────────────────────────────────────

# A covariate vector or matrix of finite reals with one row per observation.
function _soft_covariates(name::AbstractString, Z, n::Int)
    M = Z isa AbstractVector ? reshape(Z, :, 1) : Z
    M isa AbstractMatrix || throw(
        ArgumentError(
            "$name must be a vector or a matrix with one row per observation, got $(typeof(Z))"
        )
    )
    size(M, 1) == n || throw(
        ArgumentError(
            "$name must have one row per observation ($n), got $(size(M, 1))"
        )
    )
    size(M, 2) >= 1 || throw(ArgumentError("$name must have at least one column"))
    out = Matrix{Float64}(undef, size(M))
    for j in axes(M, 2), i in axes(M, 1)
        v = M[i, j]
        (v isa Real && !(v isa Bool) && !ismissing(v) && isfinite(v)) || throw(
            ArgumentError(
                "$name must hold finite real numbers, got $(repr(v)) at ($i, $j)"
            )
        )
        out[i, j] = Float64(v)
    end
    return out
end

# ─── Varying-coefficient model ──────────────────────────────────────────────

"""
    SoftVaryingFit

The result of [`bart_soft_varying`](@ref): draws of the intercept function
`alpha(x)` and the slope function `beta(x)` of `y = alpha(x) + z beta(x) +
e`, each a soft-tree ensemble.

- `intercept`, `slope`: the draws of the two ensembles on the normalised
  scale, each with fields `forests`, `sigma_mu`, `bandwidths`,
  `split_proportions`, `concentration`, `varcounts`, `nleaves`,
  `tree_alpha`, `tree_beta`, `bandwidth_rate`, `ntrees`, `acceptance` and
  `proposal_cap_events` as described under [`SoftFit`](@ref) (see
  [`proposal_cap_events`](@ref)).
- `sigma`: `(nsave, nchains)` noise standard deviation in original units.
- `maps`, `groups`, `response_offset`, `response_scale`, `X` (the mapped
  training predictors), `z`, `y`, `seed`, `nburn`, `nsave`, `nthin`,
  `nchains`, `temperature`, `ntrees_probability`, `weights`,
  `weight_convention`, `proposal_max_leaves` (the bound on the proposals of
  both ensembles, `nothing` for none).

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.01:0.02:0.99), 50, 1); z = cos.(1:50);

julia> fit = bart_soft_varying(X, z, 2 .* vec(X) .* z; ntrees = 5, nburn = 20, nsave = 10,
           seed = 1);

julia> fit isa SoftVaryingFit, size(fit.sigma)
(true, (10, 1))
```
"""
struct SoftVaryingFit
    maps::Vector{_SoftColumnMap}
    intercept::_SoftEnsembleDraws
    slope::_SoftEnsembleDraws
    sigma::Matrix{Float64}
    groups::Vector{Int}
    response_offset::Float64
    response_scale::Float64
    X::Matrix{Float64}
    z::Vector{Float64}
    y::Vector{Float64}
    seed::UInt64
    nburn::Int
    nsave::Int
    nthin::Int
    nchains::Int
    temperature::Float64
    ntrees_probability::Union{Nothing, Float64}
    weights::Union{Nothing, Vector{Float64}}
    weight_convention::Symbol
    # Fit format 13 (design note specs/soft-bounded-redraw).
    proposal_max_leaves::Union{Nothing, Int}
end

function Base.show(io::IO, fit::SoftVaryingFit)
    print(
        io, "SoftVaryingFit(", fit.nsave, " draws x ", fit.nchains, " chain",
        fit.nchains == 1 ? "" : "s",
        _soft_cap_suffix(
            _soft_cap_total(fit.intercept.proposal_cap_events) +
                _soft_cap_total(fit.slope.proposal_cap_events)
        ), ")"
    )
    return nothing
end

proposal_cap_events(fit::SoftVaryingFit) = (
    intercept = proposal_cap_events(fit.intercept),
    slope = proposal_cap_events(fit.slope),
)

"""
    bart_soft_varying(X, z, y; ntrees = 20, k = 2.0, sigma_mu = nothing,
                      sigma_mu_slope = nothing, nburn = 1000, nsave = 1000,
                      nthin = 1, nchains = 1, kwargs...) -> SoftVaryingFit

Fit the varying-coefficient model of SoftBart, `y_i = alpha(x_i) +
z_i beta(x_i) + e_i` with `e_i ~ N(0, sigma^2)` (or `sigma^2 / w_i` with
precision weights), where `alpha` and `beta` are independent soft-tree
ensembles of `ntrees` trees and `z` is one numeric modifier, used as given.
The response is standardised (`standardize = true`); the leaf scales start
at `3 / (k sqrt(ntrees))` for `alpha` (`sigma_mu`) and `1 / (k sqrt(ntrees))`
for `beta` (`sigma_mu_slope`), each with its own half-Cauchy update, split
proportions and bandwidths; `sigma` has a half-Cauchy prior of scale
`sigma_hat` (by default [`noise_scale_estimate`](@ref) on `X` without `z`).

Each iteration updates the `alpha` ensemble on `y - z beta(x)`, drawing
`sigma`, then the `beta` ensemble on `(y - alpha(x)) / z` with precisions
`z^2` (times the weights and the temperature) at that `sigma`, which is the
exact conditional of `beta`. A row with `z = 0` carries no information
about `beta` and is given precision zero in that step.

The other keywords are those of [`bart_soft`](@ref) (Gaussian only) and
apply to both ensembles: tree prior, bandwidths, sparsity, `update_alpha`,
`update_beta`, `update_bandwidth_rate`, `update_ntrees` (each ensemble's
count moves on its own), `temperature`, `weights`, `weight_convention`,
`proposal_max_leaves` (default 256; each ensemble's events are recorded
apart, see [`proposal_cap_events`](@ref)), `predictors`, `seed`, `rng`. See [`varying_coefficients`](@ref) and
[`predict`](@ref).

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.005:0.01:0.995), 100, 1); z = cos.(3 .* (1:100));

julia> y = sin.(2pi .* vec(X)) .+ 2 .* vec(X) .* z .+ 0.05 .* sin.(17 .* (1:100));

julia> fit = bart_soft_varying(X, z, y; nburn = 200, nsave = 200, seed = 1);

julia> slope = vec(sum(varying_coefficients(fit, X)[:, :, 2]; dims = 1)) ./ 200;

julia> maximum(abs, slope .- 2 .* vec(X)) < 0.3
true
```
"""
function bart_soft_varying(
        X, z, y; ntrees = 20, k = 2.0, nburn = 1000, nsave = 1000,
        nthin = 1, nchains = 1, alpha::Real = 0.95, beta::Real = 2.0, width::Real = 0.1,
        bandwidth_rate::Real = 10.0, update_bandwidth::Bool = true, sparse::Bool = true,
        groups = nothing, concentration::Real = 1.0, concentration_scale = nothing,
        concentration_shape = (0.5, 1.0), sigma_hat = nothing, sigma_mu = nothing,
        sigma_mu_slope = nothing, update_sigma::Bool = true, update_sigma_mu::Bool = true,
        update_alpha = false, update_beta = false, update_bandwidth_rate = false,
        update_ntrees = false, ntrees_probability = nothing, temperature::Real = 1.0,
        weights = nothing, weight_convention = :precision, predictors::Symbol = :ecdf,
        standardize::Bool = true, seed = nothing, rng = nothing, proposal_max_leaves = 256
    )
    T = _check_integer("ntrees", ntrees; min = 1)
    warmup = _check_integer("nburn", nburn; min = 0)
    draws = _check_integer("nsave", nsave; min = 1)
    step = _check_integer("nthin", nthin; min = 1)
    C = _check_integer("nchains", nchains; min = 1)
    bound = _soft_proposal_bound(proposal_max_leaves)
    shape = _soft_check_base(;
        alpha, beta, width, bandwidth_rate, concentration,
        concentration_shape, update_alpha
    )
    q, kappa = _soft_extension_options(
        T; alpha, update_alpha, update_beta, update_bandwidth,
        update_bandwidth_rate, update_ntrees, ntrees_probability, temperature
    )
    pre = _soft_predictors(X, groups, predictors, concentration_scale)
    n, P = size(pre.Xraw)
    zz = _soft_covariates("z", z, n)
    size(zz, 2) == 1 || throw(
        ArgumentError(
            "z must be one modifier (a vector), got $(size(zz, 2)) columns"
        )
    )
    zv = vec(zz)
    any(!iszero, zv) || throw(ArgumentError("z is zero at every row; beta(x) has no data"))
    ys, center, scale = _soft_gaussian_response(y, n, standardize)
    raw, convention, omega = _soft_weights(weights, weight_convention, n)
    kk = _check_positive("k", k)
    sh = sigma_hat === nothing ? noise_scale_estimate(pre.Xraw, ys).sigest :
        _check_positive("sigma_hat", sigma_hat)
    smu_a = sigma_mu === nothing ? 3 / (kk * sqrt(T)) : _check_positive("sigma_mu", sigma_mu)
    smu_b = sigma_mu_slope === nothing ? 1 / (kk * sqrt(T)) :
        _check_positive("sigma_mu_slope", sigma_mu_slope)
    common = (;
        alpha, beta, width, bandwidth_rate, update_bandwidth, update_sigma_mu,
        sparse, A = pre.A, concentration_shape = shape, update_alpha, update_beta,
        update_bandwidth_rate, update_ntrees, proposal_max_leaves = bound,
    )
    sa = _soft_settings(
        T, warmup ÷ 2 + 1, Float64(sh), Float64(smu_a), update_sigma, q,
        kappa; common...
    )
    sb = _soft_settings(
        T, warmup ÷ 2 + 1, Float64(sh), Float64(smu_b), false, q, kappa;
        common...
    )
    pa = _soft_row_precision(omega, kappa, n)
    pb = (isempty(omega) ? fill(kappa, n) : kappa .* omega) .* zv .^ 2
    realized_seed = _resolve_seed(seed, rng)
    G = maximum(pre.group)
    ta = _SoftTrace(draws, C, G, P)
    tb = _SoftTrace(draws, C, G, P)
    sig = Matrix{Float64}(undef, draws, C)
    samplers_a = Vector{_SoftSampler}(undef, C)
    samplers_b = Vector{_SoftSampler}(undef, C)
    function run_chain(c)
        rng_c = _chain_rng(realized_seed, c)
        a = _SoftSampler(
            pre.Xs, copy(ys), nothing, 0.0, pre.group, sa, rng_c;
            concentration = concentration, precision = pa
        )
        b = _SoftSampler(
            pre.Xs, zeros(n), nothing, 0.0, pre.group, sb, rng_c;
            concentration = concentration, precision = pb
        )
        for it in 1:(warmup + draws * step)
            _soft_varying_iterate!(a, b, ys, zv)
            if it > warmup && (it - warmup) % step == 0
                d = (it - warmup) ÷ step
                _soft_record!(ta, a, d, c)
                _soft_record!(tb, b, d, c)
                sig[d, c] = a.sigma * scale
            end
        end
        samplers_a[c] = a
        samplers_b[c] = b
        return nothing
    end
    _soft_run_chains(run_chain, C)
    ea = _soft_finish(ta, samplers_a, sa)
    eb = _soft_finish(tb, samplers_b, sb)
    _soft_cap_warning(
        (
            "intercept" => ea.proposal_cap_events,
            "slope" => eb.proposal_cap_events,
        ), bound, sa
    )
    return SoftVaryingFit(
        pre.maps, ea, eb, sig, pre.group, center, scale, pre.Xs, zv,
        ys .* scale .+ center, realized_seed, warmup, draws, step, C, kappa,
        update_ntrees ? q : nothing, raw, convention, _soft_recorded_bound(bound)
    )
end

function _soft_varying_iterate!(
        a::_SoftSampler, b::_SoftSampler, ys::Vector{Float64},
        z::Vector{Float64}
    )
    for i in eachindex(ys)
        a.y[i] = ys[i] - z[i] * b.total[i]
    end
    _soft_iterate!(a)
    b.sigma = a.sigma
    for i in eachindex(ys)
        b.y[i] = z[i] == 0 ? 0.0 : (ys[i] - a.total[i]) / z[i]
    end
    _soft_iterate!(b)
    return nothing
end

# The draws (nsave, nchains, nrows) of alpha and beta (normalised scale).
function _soft_varying_draws(fit::SoftVaryingFit, X)
    Z = _soft_transform(fit.maps, X)
    return _soft_forest_draws(fit.intercept.forests, Z), _soft_forest_draws(fit.slope.forests, Z)
end

"""
    varying_coefficients(fit::SoftVaryingFit, X) -> Array{Float64,3}

Posterior draws of the coefficient functions of a [`bart_soft_varying`](@ref)
fit at the rows of `X`, in the original units: an `ndraws × n × 2` array
whose `[:, :, 1]` is the intercept `alpha(x)` and `[:, :, 2]` the slope
`beta(x)`, so that `alpha(x) + z beta(x)` is the regression function. Draws
are ordered by chain (`nsave` draws of chain 1 first), as for a
[`FlexFit`](@ref).

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.01:0.02:0.99), 50, 1); z = cos.(1:50);

julia> fit = bart_soft_varying(X, z, vec(X) .* z; ntrees = 5, nburn = 20, nsave = 10, seed = 1);

julia> size(varying_coefficients(fit, X))
(10, 50, 2)
```
"""
function varying_coefficients(fit::SoftVaryingFit, X)
    A, B = _soft_varying_draws(fit, X)
    nsave, nchains, n = size(A)
    out = Array{Float64, 3}(undef, nsave * nchains, n, 2)
    for c in 1:nchains, d in 1:nsave, i in 1:n
        row = (c - 1) * nsave + d
        out[row, i, 1] = fit.response_offset + fit.response_scale * A[d, c, i]
        out[row, i, 2] = fit.response_scale * B[d, c, i]
    end
    return out
end

"""
    predict(fit::SoftVaryingFit, X, z; draws = false)

The regression function `alpha(x) + z beta(x)` of a
[`bart_soft_varying`](@ref) fit at the rows of `X` with modifier values `z`,
in the units of the response: the posterior mean, or with `draws = true` the
draws, of size `(nsave, nchains, nrows)`.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.01:0.02:0.99), 50, 1); z = cos.(1:50);

julia> fit = bart_soft_varying(X, z, vec(X) .* z; ntrees = 5, nburn = 20, nsave = 10, seed = 1);

julia> size(predict(fit, X, z; draws = true)), length(predict(fit, X, z))
((10, 1, 50), 50)
```
"""
function predict(fit::SoftVaryingFit, X, z; draws::Bool = false)
    A, B = _soft_varying_draws(fit, X)
    zv = vec(_soft_covariates("z", z, size(A, 3)))
    out = similar(A)
    for i in axes(A, 3), c in axes(A, 2), d in axes(A, 1)
        out[d, c, i] = fit.response_offset + fit.response_scale * (A[d, c, i] + zv[i] * B[d, c, i])
    end
    draws && return out
    return vec(sum(out; dims = (1, 2))) ./ (fit.nsave * fit.nchains)
end

"""
    fitted(fit::SoftVaryingFit)

The posterior mean of `alpha(x) + z beta(x)` at the training rows, in the
units of the response.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.01:0.02:0.99), 50, 1); z = cos.(1:50);

julia> fit = bart_soft_varying(X, z, vec(X) .* z; ntrees = 5, nburn = 20, nsave = 10, seed = 1);

julia> length(fitted(fit))
50
```
"""
function fitted(fit::SoftVaryingFit)
    A = _soft_forest_draws(fit.intercept.forests, fit.X)
    B = _soft_forest_draws(fit.slope.forests, fit.X)
    out = similar(A)
    for i in axes(A, 3), c in axes(A, 2), d in axes(A, 1)
        out[d, c, i] = fit.response_offset +
            fit.response_scale * (A[d, c, i] + fit.z[i] * B[d, c, i])
    end
    return vec(sum(out; dims = (1, 2))) ./ (fit.nsave * fit.nchains)
end


# ─── Partial-linear model ───────────────────────────────────────────────────

"""
    SoftPartialLinearFit

The result of [`bart_soft_partial_linear`](@ref): draws of the forest `r(x)`
and the coefficients `b` of `y = r(x) + Z b + e`.

- `forest`: the draws of the soft-tree ensemble on the normalised scale, with
  the fields listed under [`SoftVaryingFit`](@ref).
- `coefficients`: `(nsave, nchains, ncol(Z))` draws of `b`, in the units of
  the response per unit of each column of `Z`.
- `sigma`: `(nsave, nchains)` noise standard deviation in original units.
- `maps`, `groups`, `response_offset`, `response_scale`, `X` (mapped
  training predictors), `Z`, `y`, `seed`, `nburn`, `nsave`, `nthin`,
  `nchains`, `temperature`, `ntrees_probability`, `weights`,
  `weight_convention`, `proposal_max_leaves` (the bound on the forest's
  proposals, `nothing` for none).

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.01:0.02:0.99), 50, 1); Z = cos.(1:50);

julia> fit = bart_soft_partial_linear(X, Z, vec(X) .+ 2 .* Z; ntrees = 5, nburn = 20,
           nsave = 10, seed = 1);

julia> size(fit.coefficients)
(10, 1, 1)
```
"""
struct SoftPartialLinearFit
    maps::Vector{_SoftColumnMap}
    forest::_SoftEnsembleDraws
    coefficients::Array{Float64, 3}
    sigma::Matrix{Float64}
    groups::Vector{Int}
    response_offset::Float64
    response_scale::Float64
    X::Matrix{Float64}
    Z::Matrix{Float64}
    y::Vector{Float64}
    seed::UInt64
    nburn::Int
    nsave::Int
    nthin::Int
    nchains::Int
    temperature::Float64
    ntrees_probability::Union{Nothing, Float64}
    weights::Union{Nothing, Vector{Float64}}
    weight_convention::Symbol
    # Fit format 13 (design note specs/soft-bounded-redraw).
    proposal_max_leaves::Union{Nothing, Int}
end

function Base.show(io::IO, fit::SoftPartialLinearFit)
    print(
        io, "SoftPartialLinearFit(", size(fit.Z, 2), " linear terms, ", fit.nsave,
        " draws x ", fit.nchains, " chain", fit.nchains == 1 ? "" : "s",
        _soft_cap_suffix(_soft_cap_total(fit.forest.proposal_cap_events)), ")"
    )
    return nothing
end

proposal_cap_events(fit::SoftPartialLinearFit) = proposal_cap_events(fit.forest)

"""
    bart_soft_partial_linear(X, Z, y; ntrees = 20, k = 2.0, nburn = 1000,
                             nsave = 1000, nthin = 1, nchains = 1, kwargs...)
        -> SoftPartialLinearFit

Fit the partial-linear model of SoftBart, `y_i = r(x_i) + Z_i' b + e_i`,
with `r` a soft-tree ensemble, `Z` a vector or matrix of linear covariates
of full column rank (used as given; include a column of ones only if an
intercept confounded with the forest's level is wanted) and a flat prior on
`b`, and the forest's proposals bounded by `proposal_max_leaves` (default
256) as in [`bart_soft`](@ref). Each iteration draws `b` from its Gaussian conditional
`N((Z'PZ)^-1 Z'P (y - r), sigma^2 (Z'PZ)^-1)`, with `P` the temperature
times the observation precisions, then updates the forest on `y - Z b`,
which draws `sigma`. Unlike SoftBart 1.0.3, the draw of `b` is tempered too,
so with `temperature != 1` the whole chain targets the tempered posterior.

The response is standardised (`standardize = true`); the leaf scale starts
at `3 / (k sqrt(ntrees))`; `sigma_hat` defaults to
[`noise_scale_estimate`](@ref) on `X` and `Z` together. The other keywords
are those of [`bart_soft`](@ref) (Gaussian only). The coefficient draws are
`fit.coefficients`; see [`predict`](@ref).

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.005:0.01:0.995), 100, 1); Z = cos.(3 .* (1:100));

julia> y = sin.(2pi .* vec(X)) .+ 1.5 .* Z .+ 0.05 .* sin.(17 .* (1:100));

julia> fit = bart_soft_partial_linear(X, Z, y; nburn = 200, nsave = 200, seed = 1);

julia> abs(sum(fit.coefficients) / 200 - 1.5) < 0.05
true
```
"""
function bart_soft_partial_linear(
        X, Z, y; ntrees = 20, k = 2.0, nburn = 1000, nsave = 1000,
        nthin = 1, nchains = 1, alpha::Real = 0.95, beta::Real = 2.0, width::Real = 0.1,
        bandwidth_rate::Real = 10.0, update_bandwidth::Bool = true, sparse::Bool = true,
        groups = nothing, concentration::Real = 1.0, concentration_scale = nothing,
        concentration_shape = (0.5, 1.0), sigma_hat = nothing, sigma_mu = nothing,
        update_sigma::Bool = true, update_sigma_mu::Bool = true, update_alpha = false,
        update_beta = false, update_bandwidth_rate = false, update_ntrees = false,
        ntrees_probability = nothing, temperature::Real = 1.0, weights = nothing,
        weight_convention = :precision, predictors::Symbol = :ecdf, standardize::Bool = true,
        seed = nothing, rng = nothing, proposal_max_leaves = 256
    )
    T = _check_integer("ntrees", ntrees; min = 1)
    warmup = _check_integer("nburn", nburn; min = 0)
    draws = _check_integer("nsave", nsave; min = 1)
    step = _check_integer("nthin", nthin; min = 1)
    C = _check_integer("nchains", nchains; min = 1)
    bound = _soft_proposal_bound(proposal_max_leaves)
    shape = _soft_check_base(;
        alpha, beta, width, bandwidth_rate, concentration,
        concentration_shape, update_alpha
    )
    q, kappa = _soft_extension_options(
        T; alpha, update_alpha, update_beta, update_bandwidth,
        update_bandwidth_rate, update_ntrees, ntrees_probability, temperature
    )
    pre = _soft_predictors(X, groups, predictors, concentration_scale)
    n, P = size(pre.Xraw)
    ZZ = _soft_covariates("Z", Z, n)
    p = size(ZZ, 2)
    ys, center, scale = _soft_gaussian_response(y, n, standardize)
    raw, convention, omega = _soft_weights(weights, weight_convention, n)
    rowp = isempty(omega) ? fill(kappa, n) : kappa .* omega
    gram = ZZ' * (ZZ .* rowp)
    factor = cholesky(Symmetric(gram); check = false)
    factor.info == 0 || throw(
        ArgumentError(
            "Z must have full column rank ($p), so that the conditional of b is proper"
        )
    )
    kk = _check_positive("k", k)
    sh = sigma_hat === nothing ? noise_scale_estimate(hcat(pre.Xraw, ZZ), ys).sigest :
        _check_positive("sigma_hat", sigma_hat)
    smu0 = sigma_mu === nothing ? 3 / (kk * sqrt(T)) : _check_positive("sigma_mu", sigma_mu)
    settings = _soft_settings(
        T, warmup ÷ 2 + 1, Float64(sh), Float64(smu0), update_sigma, q,
        kappa; alpha, beta, width, bandwidth_rate, update_bandwidth, update_sigma_mu, sparse,
        A = pre.A, concentration_shape = shape, update_alpha, update_beta,
        update_bandwidth_rate, update_ntrees, proposal_max_leaves = bound
    )
    precision = _soft_row_precision(omega, kappa, n)
    realized_seed = _resolve_seed(seed, rng)
    trace = _SoftTrace(draws, C, maximum(pre.group), P)
    coef = Array{Float64, 3}(undef, draws, C, p)
    sig = Matrix{Float64}(undef, draws, C)
    samplers = Vector{_SoftSampler}(undef, C)
    U = factor.U
    function run_chain(c)
        s = _SoftSampler(
            pre.Xs, copy(ys), nothing, 0.0, pre.group, settings,
            _chain_rng(realized_seed, c); concentration = concentration, precision = precision
        )
        b = zeros(p)
        for it in 1:(warmup + draws * step)
            _soft_partial_linear_iterate!(s, b, ys, ZZ, rowp, factor, U)
            if it > warmup && (it - warmup) % step == 0
                d = (it - warmup) ÷ step
                _soft_record!(trace, s, d, c)
                coef[d, c, :] = b .* scale
                sig[d, c] = s.sigma * scale
            end
        end
        samplers[c] = s
        return nothing
    end
    _soft_run_chains(run_chain, C)
    e = _soft_finish(trace, samplers, settings)
    _soft_cap_warning(("" => e.proposal_cap_events,), bound, settings)
    return SoftPartialLinearFit(
        pre.maps, e, coef, sig, pre.group, center, scale, pre.Xs, ZZ,
        ys .* scale .+ center, realized_seed, warmup, draws, step, C, kappa,
        update_ntrees ? q : nothing, raw, convention, _soft_recorded_bound(bound)
    )
end

# b | r, sigma ~ N(G^-1 h, sigma^2 G^-1), G = Z'PZ = U'U, h = Z'P(y - r); then
# one forest iteration on y - Z b.
function _soft_partial_linear_iterate!(
        s::_SoftSampler, b::Vector{Float64},
        ys::Vector{Float64}, Z::Matrix{Float64}, rowp::Vector{Float64}, factor, U
    )
    h = Z' * (rowp .* (ys .- s.total))
    b .= (factor \ h) .+ s.sigma .* (U \ randn(s.rng, length(b)))
    Zb = Z * b
    for i in eachindex(ys)
        s.y[i] = ys[i] - Zb[i]
    end
    _soft_iterate!(s)
    return nothing
end

"""
    predict(fit::SoftPartialLinearFit, X, Z; draws = false)

The regression function `r(x) + Z' b` of a
[`bart_soft_partial_linear`](@ref) fit at the rows of `X` and `Z`, in the
units of the response: the posterior mean, or with `draws = true` the draws,
of size `(nsave, nchains, nrows)`.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.01:0.02:0.99), 50, 1); Z = cos.(1:50);

julia> fit = bart_soft_partial_linear(X, Z, vec(X) .+ 2 .* Z; ntrees = 5, nburn = 20,
           nsave = 10, seed = 1);

julia> size(predict(fit, X, Z; draws = true))
(10, 1, 50)
```
"""
function predict(fit::SoftPartialLinearFit, X, Z; draws::Bool = false)
    R = _soft_forest_draws(fit.forest.forests, _soft_transform(fit.maps, X))
    out = _soft_partial_linear_output(fit, R, _soft_covariates("Z", Z, size(R, 3)))
    draws && return out
    return vec(sum(out; dims = (1, 2))) ./ (fit.nsave * fit.nchains)
end

function _soft_partial_linear_output(
        fit::SoftPartialLinearFit, R::Array{Float64, 3},
        ZZ::Matrix{Float64}
    )
    size(ZZ, 2) == size(fit.Z, 2) || throw(
        ArgumentError(
            "Z must have $(size(fit.Z, 2)) columns, as the training Z, got $(size(ZZ, 2))"
        )
    )
    out = similar(R)
    for c in axes(R, 2), d in axes(R, 1)
        lin = ZZ * fit.coefficients[d, c, :]
        for i in axes(R, 3)
            out[d, c, i] = fit.response_offset + fit.response_scale * R[d, c, i] + lin[i]
        end
    end
    return out
end

"""
    fitted(fit::SoftPartialLinearFit)

The posterior mean of `r(x) + Z' b` at the training rows, in the units of the
response.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.01:0.02:0.99), 50, 1); Z = cos.(1:50);

julia> fit = bart_soft_partial_linear(X, Z, vec(X) .+ 2 .* Z; ntrees = 5, nburn = 20,
           nsave = 10, seed = 1);

julia> length(fitted(fit))
50
```
"""
function fitted(fit::SoftPartialLinearFit)
    out = _soft_partial_linear_output(fit, _soft_forest_draws(fit.forest.forests, fit.X), fit.Z)
    return vec(sum(out; dims = (1, 2))) ./ (fit.nsave * fit.nchains)
end

"""
    sigma(fit::Union{SoftVaryingFit, SoftPartialLinearFit}) -> Matrix{Float64}

The `(nsave, nchains)` draws of the noise standard deviation, in the units
of the response.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.01:0.02:0.99), 50, 1); z = cos.(1:50);

julia> size(sigma(bart_soft_varying(X, z, vec(X) .* z; ntrees = 5, nburn = 20, nsave = 10,
           seed = 1)))
(10, 1)
```
"""
sigma(fit::Union{SoftVaryingFit, SoftPartialLinearFit}) = copy(fit.sigma)
