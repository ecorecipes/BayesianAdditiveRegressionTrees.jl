# Additive random effects with BART (milestone M7, part 3): the native model.
#
# Written for this package from the parameter-expanded ("redundant")
# parameterization of a normal random-effects model, Gelman, van Dyk, Huang
# and Boscardin (2008), "Using redundant parameterizations to fit hierarchical
# models", J. Comput. Graph. Statist. 17(1), 95-122, and Gelman (2006),
# "Prior distributions for variance parameters in hierarchical models",
# Bayesian Analysis 1(3), 515-534; the model is the one StochTree 0.4.5
# documents for `bart(rfx_group_ids_train, rfx_basis_train)`, with the
# conditional of the variance components derived from the stated prior (see
# the divergence `rfx_variance_component_update` of the StochTree profile).
# The provenance record is design note provenance/native-random-effects.
#
# The model on the sampler's transformed scale is
#
#     y*_i = f(x_i) + w_i' b_g(i) + e_i,   e_i ~ N(0, sigma2),
#     b_g = alpha .* xi_g,  alpha ~ N(0, diag(v_alpha)),
#     xi_g | s ~ N(0, diag(s)),  s_c ~ InvGamma(shape, scale),
#
# with `f` the tree ensemble of an ordinary `BARTSampler`. The random effects
# enter that sampler as known offsets (`set_offset!`), and one Gibbs sweep is
# a sweep of the sampler (trees and sigma2 given the offsets) followed by the
# three conditionals below given the partial residual `y* - f`.

# The random-effects block and its state on the transformed scale.
mutable struct _RandomEffectsState
    const basis::Matrix{Float64}
    const group::Vector{Int}
    const members::Vector{Vector{Int}}
    const alpha::Vector{Float64}
    const xi::Matrix{Float64}
    const s::Vector{Float64}
    const working_variance::Float64
    const shape::Float64
    const scale::Float64
    # Observation precisions (empty: none). With precisions omega the noise of
    # observation i has variance sigma2 / omega_i, and every W'W and W'r below
    # is W' Omega W and W' Omega r (design note specs/observation-weights-models).
    const precision::Vector{Float64}
end

function _RandomEffectsState(
        group::Vector{Int}, basis::Matrix{Float64}, G::Int;
        working_variance::Float64, shape::Float64, scale::Float64,
        precision::Vector{Float64} = Float64[]
    )
    k = size(basis, 2)
    members = [Int[] for _ in 1:G]
    for i in eachindex(group)
        push!(members[group[i]], i)
    end
    return _RandomEffectsState(
        basis, group, members, ones(k), zeros(k, G),
        fill(scale / (shape + 1), k), working_variance, shape, scale, precision
    )
end

# W_g' W_g and W_g' r_g of group g (W_g' Omega_g W_g and W_g' Omega_g r_g with
# precisions).
function _rfx_group_stats(st::_RandomEffectsState, r::AbstractVector{Float64}, g::Int)
    k = size(st.basis, 2)
    WtW = zeros(k, k)
    Wtr = zeros(k)
    weighted = !isempty(st.precision)
    for i in st.members[g], a in 1:k
        wa = weighted ? st.precision[i] * st.basis[i, a] : st.basis[i, a]
        Wtr[a] += wa * r[i]
        for b in 1:k
            WtW[a, b] += wa * st.basis[i, b]
        end
    end
    return WtW, Wtr
end

#     _rfx_group_conditional(st, r, sigma2, g) -> (mean, covariance)
#
# The conditional normal of `xi_g` given `alpha`, `s`, `sigma2` and the partial
# residual `r`: precision `diag(1 ./ s) + D W'W D / sigma2` and mean
# `P^-1 D W'r / sigma2`, `D = diag(alpha)`. With `sigma2 = Inf` the data drop
# out and it is the prior.
function _rfx_group_conditional(
        st::_RandomEffectsState, r::AbstractVector{Float64},
        sigma2::Float64, g::Int
    )
    WtW, Wtr = _rfx_group_stats(st, r, g)
    k = length(st.alpha)
    P = [st.alpha[a] * WtW[a, b] * st.alpha[b] / sigma2 for a in 1:k, b in 1:k]
    for a in 1:k
        P[a, a] += 1 / st.s[a]
    end
    h = [st.alpha[a] * Wtr[a] / sigma2 for a in 1:k]
    return _rfx_normal_parameters(P, h)
end

#     _rfx_working_conditional(st, r, sigma2) -> (mean, covariance)
#
# The conditional normal of `alpha` given the group parameters: precision
# `I / v_alpha + sum_g diag(xi_g) W_g'W_g diag(xi_g) / sigma2`, mean
# `P^-1 sum_g diag(xi_g) W_g'r_g / sigma2`.
function _rfx_working_conditional(
        st::_RandomEffectsState, r::AbstractVector{Float64},
        sigma2::Float64
    )
    k = length(st.alpha)
    P = zeros(k, k)
    h = zeros(k)
    for g in axes(st.xi, 2)
        WtW, Wtr = _rfx_group_stats(st, r, g)
        for a in 1:k
            h[a] += st.xi[a, g] * Wtr[a] / sigma2
            for b in 1:k
                P[a, b] += st.xi[a, g] * WtW[a, b] * st.xi[b, g] / sigma2
            end
        end
    end
    for a in 1:k
        P[a, a] += 1 / st.working_variance
    end
    return _rfx_normal_parameters(P, h)
end

function _rfx_normal_parameters(P::Matrix{Float64}, h::Vector{Float64})
    F = cholesky(Symmetric(P))
    V = inv(F)
    return (F \ h, Matrix(Symmetric(V)))
end

#     _rfx_variance_parameters(st, c) -> (shape, scale)
#
# The inverse-gamma conditional of the `c`-th variance component given the
# group parameters: shape `a + G/2`, scale `b + sum_g xi[c, g]^2 / 2`.
function _rfx_variance_parameters(st::_RandomEffectsState, c::Int)
    G = size(st.xi, 2)
    return (st.shape + G / 2, st.scale + sum(abs2, view(st.xi, c, :)) / 2)
end

function _rfx_draw_normal!(
        rng::AbstractRNG, out::AbstractVector{Float64},
        mean::Vector{Float64}, covariance::Matrix{Float64}
    )
    L = cholesky(Symmetric(covariance)).L
    z = randn(rng, length(mean))
    out .= mean .+ L * z
    return out
end

# One update of the block: every xi_g in turn, then alpha, then s.
function _rfx_update!(
        rng::AbstractRNG, st::_RandomEffectsState, r::AbstractVector{Float64},
        sigma2::Float64
    )
    for g in axes(st.xi, 2)
        mean, V = _rfx_group_conditional(st, r, sigma2, g)
        _rfx_draw_normal!(rng, view(st.xi, :, g), mean, V)
    end
    mean, V = _rfx_working_conditional(st, r, sigma2)
    _rfx_draw_normal!(rng, st.alpha, mean, V)
    for c in eachindex(st.s)
        shape, scale = _rfx_variance_parameters(st, c)
        st.s[c] = scale / _rand_gamma(rng, shape)
    end
    return st
end

# The random effect of every observation on the transformed scale.
function _rfx_effects!(out::Vector{Float64}, st::_RandomEffectsState)
    k = length(st.alpha)
    for i in eachindex(out)
        g = st.group[i]
        e = 0.0
        for a in 1:k
            e += st.basis[i, a] * st.alpha[a] * st.xi[a, g]
        end
        out[i] = e
    end
    return out
end

function _rfx_basis_matrix(basis, n::Int)
    basis === nothing && return ones(n, 1)
    B = basis isa AbstractVector ? reshape(collect(Float64, basis), :, 1) :
        collect(Float64, basis)
    size(B, 1) == n || throw(
        ArgumentError(
            "basis must have one row per observation ($n), got $(size(B, 1))"
        )
    )
    size(B, 2) >= 1 || throw(ArgumentError("basis must have at least one column"))
    all(isfinite, B) || throw(ArgumentError("basis must be finite"))
    return B
end

function _rfx_group_numbers(groups::AbstractVector, labels::AbstractVector)
    number = Dict{Any, Int}(label => g for (g, label) in enumerate(labels))
    out = Vector{Int}(undef, length(groups))
    for (i, label) in enumerate(groups)
        g = get(number, label, 0)
        g == 0 && throw(
            ArgumentError(
                "group label $(repr(label)) at row $i is not one of the training groups"
            )
        )
        out[i] = g
    end
    return out
end

"""
    RandomEffectsFit

The result of [`bart_random_effects`](@ref): posterior draws of the tree
ensemble, of the group random effects and of the noise standard deviation.

- `data`: the [`BARTData`](@ref) the trees were fitted on.
- `trees`: one vector of trees per kept draw; the draws of chain `c` are
  `(c - 1) * nsave + 1` to `c * nsave` here and in the last dimension of
  `effects` and `group_variance`.
- `effects`: the random effects `b_g = alpha .* xi_g` in original units
  (response units per unit of the basis), of size `(k, G, nsave * nchains)`;
  read them with [`random_effects`](@ref).
- `group_variance`: the variance of each component of the random effects
  under its conditional prior, `alpha_c^2 s_c`, in squared original units, of
  size `(k, nsave * nchains)`.
- `sigma`: the noise standard deviation in original units, `nsave × nchains`.
- `labels`: the group labels in the order of the second dimension of
  `effects` (sorted); `basis`, `groups`: the training basis and group
  numbers.
- `weights`, `weight_convention`: the observation weights as supplied (empty
  and `:none` without weights).
- `seed`, `nsave`, `nburn`, `nthin`, `nchains`.
- `ngfr`, `num_features_subsample`: the grow-from-root warm-start sweeps per
  chain and their feature subsample (`0` and `nothing` without them).
- `nosplit_penalty`: XBART's multiplier of the "no split" weight in those
  sweeps (`1.0` without it).

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.0:0.05:1.95), 40, 1); g = repeat([1, 2], 20);

julia> fit = bart_random_effects(X, vec(X) .+ g, g; ntrees = 5, nsave = 10, nburn = 10, seed = 6);

julia> fit isa RandomEffectsFit, size(fit.effects), size(fit.group_variance)
(true, (1, 2, 10), (1, 10))
```
"""
struct RandomEffectsFit
    data::BARTData{Float64}
    trees::Vector{Vector{Tree{Float64}}}
    effects::Array{Float64, 3}
    group_variance::Matrix{Float64}
    sigma::Matrix{Float64}
    labels::Vector{Any}
    basis::Matrix{Float64}
    groups::Vector{Int}
    weights::Vector{Float64}
    weight_convention::Symbol
    seed::Union{Nothing, UInt64}
    nsave::Int
    nburn::Int
    nthin::Int
    nchains::Int
    # Grow-from-root warm-start sweeps per chain and their feature subsample
    # (fit format 5).
    ngfr::Int
    num_features_subsample::Union{Nothing, Int}
    # XBART's no-split multiplier of those sweeps (fit format 11).
    nosplit_penalty::Float64
end

function Base.show(io::IO, fit::RandomEffectsFit)
    k, G, _ = size(fit.effects)
    print(
        io, "RandomEffectsFit(", _draws_label(fit.nsave, fit.nchains), ", ",
        length(first(fit.trees)), " trees, ",
        G, " groups, ", k, k == 1 ? " basis column)" : " basis columns)"
    )
    return nothing
end

const _RFX_REFUSED = (:prior_only, :chain, :sample_leaf_scale)

"""
    bart_random_effects(X, y, groups; basis = nothing, nsave = 1000, nburn = 1000,
                        nthin = 1, nchains = 1, ngfr = 0,
                        num_features_subsample = nothing, nosplit_penalty = 1.0,
                        seed = nothing, rng = nothing,
                        rfx_shape = 1.0, rfx_scale = 1.0, working_variance = 1.0,
                        kwargs...) -> RandomEffectsFit

Fit BART with additive random effects for a Gaussian response:

    y_i = c + s (f(x_i) + w_i' b_g(i)) + e_i

where `f` is the tree ensemble of [`bart`](@ref) on the transformed scale
(`c`, `s` the response transform), `g(i)` is the group of observation `i`
(`groups`, any labels; the groups are ordered by their sorted labels),
`w_i` is row `i` of `basis` (`nothing` gives random intercepts, a column of
ones; a vector is one column) and `b_g` are the random effects of group `g`.
The random effects use the parameter-expanded prior of StochTree's model:
`b_g = alpha .* xi_g`, `alpha ~ N(0, working_variance I)`,
`xi_g ~ N(0, diag(s))` and `s_c ~ InvGamma(rfx_shape, rfx_scale)`, all on the
transformed scale.

One sweep is a sweep of a [`BARTSampler`](@ref) with the current random
effects as offsets (trees and noise variance), then the group parameters,
the working parameter and the variance components from their conditionals.
With `ngfr > 0` each chain first runs `ngfr` grow-from-root sweeps: the
trees are regrown from the root ([`grow_from_root!`](@ref)) against the
response with the current random effects removed, then the random effects
are drawn as in a sweep. They are an approximate warm start and are never
kept; `num_features_subsample` subsamples the predictors of each regrown
tree, and `nosplit_penalty` multiplies the weight of "no split" in those
sweeps (XBART's no-split penalty; see [`grow_from_root!`](@ref)), changing
the warm start, not the posterior; given other than one without `ngfr > 0`
it raises `ArgumentError`.
The other keywords go to [`BARTSampler`](@ref); the model is Gaussian and
`prior_only` is not supported. Known observation weights (`weights`,
`weight_convention`, as for [`bart`](@ref)) scale the noise variance of each
observation, and the conditionals of the random effects are weighted
accordingly. They are precision weights, not frequency weights: the
conditional of `σ²` has shape `(ν + n)/2` with `n` the number of rows, so
integer weights do not reproduce a fit to rows repeated that many times.
`nchains` chains are run, in parallel when Julia has several
threads, each with `nburn` sweeps discarded and `nsave` kept, one every
`nthin`; chain `c` draws from a stream that depends on the seed and `c`
only, so a seed alone reproduces the run. Without `seed` or `rng` the run is
unseeded and the drawn seed is recorded.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.0:0.0125:0.9875), 80, 1); g = repeat(1:4, 20);

julia> y = vec(X) .+ [-1.5, -0.5, 0.5, 1.5][g];

julia> fit = bart_random_effects(X, y, g; ntrees = 10, nsave = 200, nburn = 200, seed = 1)
RandomEffectsFit(200 draws, 10 trees, 4 groups, 1 basis column)

julia> b = dropdims(sum(random_effects(fit); dims = 3); dims = 3) ./ 200;

julia> issorted(vec(b)) && b[4] - b[1] > 2
true
```
"""
function bart_random_effects(
        X::AbstractMatrix, y::AbstractVector, groups::AbstractVector;
        basis = nothing, nsave = 1000, nburn = 1000, nthin = 1, nchains = 1, ngfr = 0,
        num_features_subsample = nothing, nosplit_penalty = 1.0, seed = nothing,
        rng = nothing, rfx_shape::Real = 1.0, rfx_scale::Real = 1.0,
        working_variance::Real = 1.0, kwargs...
    )
    draws = _check_integer("nsave", nsave; min = 1)
    warmup = _check_integer("nburn", nburn; min = 0)
    step = _check_integer("nthin", nthin; min = 1)
    chains = _check_integer("nchains", nchains; min = 1)
    for key in _RFX_REFUSED
        haskey(kwargs, key) && throw(
            NotImplementedError(
                String(key),
                repr(kwargs[key]), "no $(key) with random effects"
            )
        )
    end
    if haskey(kwargs, :float_type) && kwargs[:float_type] !== Float64
        throw(
            NotImplementedError(
                "float_type", repr(kwargs[:float_type]),
                "Float64 with random effects"
            )
        )
    end
    if haskey(kwargs, :outcome) && !(kwargs[:outcome] isa GaussianOutcome)
        throw(
            NotImplementedError(
                "outcome", repr(kwargs[:outcome]),
                "GaussianOutcome() with random effects"
            )
        )
    end
    (isfinite(rfx_shape) && rfx_shape > 0 && isfinite(rfx_scale) && rfx_scale > 0) ||
        throw(
        ArgumentError(
            "rfx_shape and rfx_scale must be positive and finite, got " *
                "$rfx_shape and $rfx_scale"
        )
    )
    (isfinite(working_variance) && working_variance > 0) || throw(
        ArgumentError(
            "working_variance must be positive and finite, got $working_variance"
        )
    )
    n = length(y)
    length(groups) == n || throw(
        ArgumentError(
            "groups must have one label per observation ($n), got $(length(groups))"
        )
    )
    any(ismissing, groups) && throw(ArgumentError("groups must not contain missing values"))
    labels = sort!(unique(collect(groups)))
    length(labels) >= 2 || throw(
        ArgumentError(
            "random effects need at least two groups, got $(length(labels))"
        )
    )
    B = _rfx_basis_matrix(basis, n)
    group = _rfx_group_numbers(groups, labels)
    streams, realized = _chain_streams(seed, rng, chains)
    first_sampler = BARTSampler(X, y; rng = streams[1], kwargs...)
    warm = _check_integer("ngfr", ngfr; min = 0)
    _check_subsample_needs_gfr("num_features_subsample", num_features_subsample, warm)
    penalty = _check_nosplit_penalty("nosplit_penalty", nosplit_penalty)
    _check_penalty_needs_gfr("nosplit_penalty", penalty, warm)
    subsample = _check_features_subsample(
        "num_features_subsample", num_features_subsample,
        size(first_sampler.data.bins, 2)
    )
    warm > 0 && _check_gfr_sampler(first_sampler)
    function run_chain(c)
        sampler = c == 1 ? first_sampler : BARTSampler(X, y; rng = streams[c], kwargs...)
        precision = copy(sampler.workspace.weights)
        st = _RandomEffectsState(
            group, B, length(labels);
            working_variance = Float64(working_variance), shape = Float64(rfx_shape),
            scale = Float64(rfx_scale), precision = precision
        )
        scale = Float64(sampler.data.transform.scale)
        effects_t = zeros(n)
        partial = zeros(n)
        gfr_workspace = warm > 0 ? _GFRWorkspace(sampler.data; nosplit_penalty = penalty) :
            nothing
        # One sweep: the trees and sigma2 given the random effects (exact, or
        # grow-from-root with `gfr = true`), then the random-effects block.
        function sweep!(gfr::Bool = false)
            gfr ? _gfr_sweep!(sampler, gfr_workspace, subsample) : sample!(sampler, 1)
            # y* - f = (target + u) - f = residual + u
            for i in 1:n
                partial[i] = sampler.residual[i] + effects_t[i]
            end
            _rfx_update!(sampler.rng, st, partial, Float64(sampler.sigma2))
            _rfx_effects!(effects_t, st)
            set_offset!(sampler, effects_t .* scale)
            return nothing
        end
        for _ in 1:warm
            sweep!(true)
        end
        for _ in 1:warmup
            sweep!()
        end
        k, G = size(st.xi)
        trees = Vector{Vector{Tree{Float64}}}(undef, draws)
        effects = zeros(k, G, draws)
        group_variance = zeros(k, draws)
        sigmas = Vector{Float64}(undef, draws)
        for d in 1:draws
            for _ in 1:step
                sweep!()
            end
            trees[d] = [deepcopy(t.tree) for t in sampler.trees]
            for g in 1:G, a in 1:k
                effects[a, g, d] = scale * st.alpha[a] * st.xi[a, g]
            end
            for a in 1:k
                group_variance[a, d] = scale^2 * st.alpha[a]^2 * st.s[a]
            end
            sigmas[d] = sqrt(Float64(sampler.sigma2)) * scale
        end
        return (
            trees = trees, effects = effects, group_variance = group_variance,
            sigma = sigmas,
        )
    end
    parts = _run_chains(run_chain, chains)
    s1 = first_sampler
    return RandomEffectsFit(
        s1.data, _pool_chains([p.trees for p in parts]),
        _pool_chains_last([p.effects for p in parts]),
        _pool_chains_last([p.group_variance for p in parts]),
        _chain_matrix([p.sigma for p in parts]), Vector{Any}(labels), B, group,
        Vector{Float64}(s1.raw_weights), s1.weight_convention, realized, draws, warmup, step,
        chains, warm, subsample, penalty
    )
end

"""
    random_effects(fit::RandomEffectsFit) -> Array{Float64,3}

The draws of the random effects `b_g` in original units, of size
`(k, G, nsave * nchains)`: component, group (in the order of `fit.labels`),
draw (chain `c` holds draws `(c - 1) * nsave + 1` to `c * nsave`).

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.0:0.05:1.95), 40, 1); g = repeat(["a", "b"], 20);

julia> fit = bart_random_effects(X, vec(X), g; ntrees = 5, nsave = 10, nburn = 10, seed = 2);

julia> size(random_effects(fit)), fit.labels
((1, 2, 10), Any["a", "b"])
```
"""
random_effects(fit::RandomEffectsFit) = copy(fit.effects)

"""
    predict(fit::RandomEffectsFit, X, groups; basis = nothing, draws = false)

The posterior mean of `c + s f(x) + w' b_g` at the rows of `X` with group
labels `groups` and random-effects basis rows `basis` (`nothing`: random
intercepts), in original units. Every label must be one of the training
groups. With `draws = true`, the draws themselves, an array of size
`(nsave, nchains, nrows)`.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.0:0.05:1.95), 40, 1); g = repeat([1, 2], 20);

julia> fit = bart_random_effects(X, vec(X) .+ g, g; ntrees = 5, nsave = 20, nburn = 20, seed = 3);

julia> length(predict(fit, X[1:3, :], [1, 2, 1])), size(predict(fit, X[1:3, :], [1, 2, 1]; draws = true))
(3, (20, 1, 3))
```
"""
function predict(
        fit::RandomEffectsFit, X::AbstractMatrix, groups::AbstractVector;
        basis = nothing, draws::Bool = false
    )
    bins, group, W = _rfx_rows(fit, X, groups, basis)
    draws && return _rfx_mean_draws(fit, bins, group, W)
    return _rfx_posterior_mean(fit, bins, group, W)
end

function _rfx_rows(fit::RandomEffectsFit, X::AbstractMatrix, groups::AbstractVector, basis)
    bins = bin_predictors(fit.data, X)
    n = size(bins, 1)
    length(groups) == n || throw(
        ArgumentError(
            "groups must have one label per row of X ($n), got $(length(groups))"
        )
    )
    return (bins, _rfx_group_numbers(groups, fit.labels), _rfx_basis_matrix(basis, n))
end

# The mean of draw k at row i, in original units.
function _rfx_draw_value(
        fit::RandomEffectsFit, k::Int, bins::AbstractMatrix,
        group::Vector{Int}, W::Matrix{Float64}, i::Int
    )
    f = 0.0
    for tree in fit.trees[k]
        f += tree.value[leaf_node(tree, bins, i)]
    end
    u = 0.0
    for a in axes(W, 2)
        u += W[i, a] * fit.effects[a, group[i], k]
    end
    return mean_to_original(fit.data.transform, f) + u
end

function _rfx_check_basis(fit::RandomEffectsFit, W::Matrix{Float64})
    k = size(fit.effects, 1)
    size(W, 2) == k || throw(
        ArgumentError(
            "basis must have the $k columns of the training basis, got $(size(W, 2))"
        )
    )
    return nothing
end

function _rfx_posterior_mean(
        fit::RandomEffectsFit, bins::AbstractMatrix, group::Vector{Int},
        W::Matrix{Float64}
    )
    _rfx_check_basis(fit, W)
    total = length(fit.trees)
    out = zeros(size(bins, 1))
    for d in 1:total, i in axes(bins, 1)
        out[i] += _rfx_draw_value(fit, d, bins, group, W, i) / total
    end
    return out
end

function _rfx_mean_draws(
        fit::RandomEffectsFit, bins::AbstractMatrix, group::Vector{Int},
        W::Matrix{Float64}
    )
    _rfx_check_basis(fit, W)
    out = Array{Float64, 3}(undef, fit.nsave, fit.nchains, size(bins, 1))
    for i in axes(bins, 1), c in 1:fit.nchains, d in 1:fit.nsave
        out[d, c, i] = _rfx_draw_value(fit, (c - 1) * fit.nsave + d, bins, group, W, i)
    end
    return out
end

"""
    fitted(fit::RandomEffectsFit)

The posterior mean of `c + s f(x_i) + w_i' b_g(i)` at the training rows, in
original units.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.0:0.05:1.95), 40, 1); g = repeat([1, 2], 20);

julia> fit = bart_random_effects(X, vec(X) .+ g, g; ntrees = 5, nsave = 20, nburn = 20, seed = 4);

julia> length(fitted(fit))
40
```
"""
fitted(fit::RandomEffectsFit) = _rfx_posterior_mean(fit, fit.data.bins, fit.groups, fit.basis)

"""
    sigma(fit::RandomEffectsFit) -> Matrix{Float64}

The draws of the noise standard deviation, in original units, `nsave × nchains`.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.0:0.05:1.95), 40, 1); g = repeat([1, 2], 20);

julia> fit = bart_random_effects(X, vec(X) .+ g, g; ntrees = 5, nsave = 10, nburn = 10, seed = 5);

julia> size(sigma(fit)), all(>(0), sigma(fit))
((10, 1), true)
```
"""
sigma(fit::RandomEffectsFit) = copy(fit.sigma)

"""
    credible_interval(fit::RandomEffectsFit, X, groups; basis = nothing, level = 0.95)
        -> (; lower, upper)

The equal-tailed `level` credible interval of the mean `c + s f(x) + w' b_g`
at the rows of `X`, from the draws pooled over chains.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.0:0.05:1.95), 40, 1); g = repeat([1, 2], 20);

julia> fit = bart_random_effects(X, vec(X) .+ g, g; ntrees = 5, nsave = 50, nburn = 20, seed = 3);

julia> ci = credible_interval(fit, X[1:3, :], [1, 2, 1]); all(ci.lower .<= ci.upper)
true
```
"""
credible_interval(
    fit::RandomEffectsFit, X::AbstractMatrix, groups::AbstractVector;
    basis = nothing, level = 0.95
) =
    _draws_interval(_rfx_mean_draws(fit, _rfx_rows(fit, X, groups, basis)...), level)

"""
    posterior_predictive(fit::RandomEffectsFit, X, groups; basis = nothing,
                         rng = Random.default_rng())

Draws of new outcomes at the rows of `X` in the given groups, of size
`(nsave, nchains, nrows)`: each draw of the mean plus a normal error with that
draw's noise standard deviation (an observation of weight one). The normal
variates come from `rng` in the storage order of the result.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees, Random

julia> X = reshape(collect(0.0:0.05:1.95), 40, 1); g = repeat([1, 2], 20);

julia> fit = bart_random_effects(X, vec(X) .+ g, g; ntrees = 5, nsave = 20, nburn = 20, seed = 3);

julia> size(posterior_predictive(fit, X[1:3, :], [1, 2, 1]; rng = Xoshiro(1)))
(20, 1, 3)
```
"""
posterior_predictive(
    fit::RandomEffectsFit, X::AbstractMatrix, groups::AbstractVector;
    basis = nothing, rng::AbstractRNG = default_rng()
) =
    _add_gaussian_noise!(
    _rfx_mean_draws(fit, _rfx_rows(fit, X, groups, basis)...),
    fit.sigma, rng
)

"""
    predictive_interval(fit::RandomEffectsFit, X, groups; basis = nothing,
                        level = 0.95, rng = Random.default_rng()) -> (; lower, upper)

The equal-tailed `level` interval of the posterior predictive draws at each
row, for a new observation of weight one in a training group.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees, Random

julia> X = reshape(collect(0.0:0.05:1.95), 40, 1); g = repeat([1, 2], 20);

julia> fit = bart_random_effects(X, vec(X) .+ g, g; ntrees = 5, nsave = 50, nburn = 20, seed = 3);

julia> band = predictive_interval(fit, X[1:3, :], [1, 2, 1]; rng = Xoshiro(1));

julia> all(band.lower .< band.upper)
true
```
"""
predictive_interval(
    fit::RandomEffectsFit, X::AbstractMatrix, groups::AbstractVector;
    basis = nothing, level = 0.95, rng::AbstractRNG = default_rng()
) =
    _draws_interval(posterior_predictive(fit, X, groups; basis = basis, rng = rng), level)
