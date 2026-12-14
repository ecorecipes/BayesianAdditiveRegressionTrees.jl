# One model composing a mean forest (constant leaves or leaf regression on a
# basis), additive random effects and a log-linear variance forest, with a
# Gaussian or a probit outcome (backlog gap 4 of the feature-superset audit,
# StochTree's composed `bart()`).
#
# Own composition of the package's blocks; no restricted source was opened.
# The design is design note plan/composite-model, the conditionals of every
# block given the others are derived in
# design note specs/composite-model-conditionals, and the provenance record is
# design note provenance/composite-model. The order of the blocks was checked
# against StochTree 0.4.5's `bart()` (MIT, R/bart.R, the MCMC loop).
#
# On the sampler's transformed scale (the latent scale for probit), with `f`
# the mean forest, `u_i = w_i' b_g(i)` the random effect and `g` the variance
# forest,
#
#     Gaussian:  y*_i = f(x_i) + u_i + e_i,  e_i ~ N(0, sigma2 exp(g(x_i)) / omega_i)
#     probit:    z_i  = o + f(x_i) + u_i + e_i,  e_i ~ N(0, 1),  y_i = 1{z_i > 0}
#
# Every block sees the others through two per-row quantities: an offset (the
# random effect, for the mean forest) and a precision `lambda_i = omega_i
# exp(-g(x_i))` (for the mean forest and the random effects). One sweep:
#
#   1. the mean forest's sweep with offsets u and precisions lambda (probit:
#      latents first, given f + u), then sigma2 and a sampled leaf scale;
#   2. the variance forest given the residual y* - f - u and sigma2;
#   3. the random effects given the partial residual y* - f (probit: z - o - f)
#      and the precisions lambda of the new g, then the level translation of
#      the forest against the random effects when the basis gives it a
#      direction (src/randomeffects.jl; design note
#      specs/rfx-level-ridge-and-detection, sections 4 and 5). The block
#      ends with the scale move of the working parameter (src/randomeffects.jl;
#      design note specs/rfx-scale-move).
#
# With a component switched off its block is skipped and the sweep is that of
# the corresponding single-component entry point (`bart`, `bart_basis`,
# `bart_random_effects`, `bart_heteroskedastic`) call for call, so a run
# reproduces their draws bit for bit (tested).

# What every chain of a run shares: the inputs, the realized options and the
# keywords of the mean forest's sampler.
struct _CompositeSpec
    X::AbstractMatrix
    y::AbstractVector
    basis::Any                      # nothing: constant leaves
    sampler_kwargs::Any             # NamedTuple of the mean sampler's keywords
    probit::Bool
    # Random effects (G == 0: none).
    group::Vector{Int}
    G::Int
    rfx_basis::Union{Nothing, Matrix{Float64}}
    rfx_shape::Float64
    rfx_scale::Float64
    working_variance::Float64
    # Variance forest (m == 0: none) and the observation precisions it owns.
    m::Int
    vprior::Union{Nothing, TreePrior}
    vshape::Float64
    vscale::Float64
    omega::Vector{Float64}
    # Grow-from-root warm start.
    ngfr::Int
    subsample::Union{Nothing, Int}
    vsubsample::Union{Nothing, Int}
    # The directions of the level translation (nothing: none) and the value
    # the fit records (`rfx_translation`).
    ridge::Union{Nothing, _RfxRidge}
    rfx_translation::Symbol
    # The scale move of the working parameter (`_rfx_scale_move`; the value
    # the fit records, `:none` without random effects).
    rfx_scale_move::Symbol
end

_composite_mean_sampler(spec::_CompositeSpec, stream::AbstractRNG) =
    spec.basis === nothing ? BARTSampler(spec.X, spec.y; rng = stream, spec.sampler_kwargs...) :
    BasisSampler(spec.X, spec.y, spec.basis; rng = stream, spec.sampler_kwargs...)

# One chain's state.
mutable struct _CompositeChain{S}
    const mean::S
    const rfx::Union{Nothing, _RandomEffectsState}
    const ve::Union{Nothing, _VarianceEnsemble}
    const omega::Vector{Float64}
    # Precisions exp(-g) (times omega) of the mean forest; empty without a
    # variance forest.
    const precision::Vector{Float64}
    # The random effect of every row on the transformed scale, and scratch.
    const effects::Vector{Float64}
    const partial::Vector{Float64}
    const scale::Float64
    const mean_gfr::Any
    const var_gfr::Any
    const ones_::Vector{Float64}
    const subsample::Union{Nothing, Int}
    const vsubsample::Union{Nothing, Int}
    const ridge::Union{Nothing, _RfxRidge}
end

function _CompositeChain(spec::_CompositeSpec, mean)
    n = length(mean.residual)
    variance = spec.m > 0
    rfx = if spec.G == 0
        nothing
    else
        # Without a variance forest the precisions are the mean sampler's
        # (the observation weights, or none), as in `bart_random_effects`;
        # with one they are refreshed from g before every update.
        precision = variance ? ones(n) : copy(_composite_mean_precision(mean))
        _RandomEffectsState(
            spec.group, spec.rfx_basis, spec.G;
            working_variance = spec.working_variance, shape = spec.rfx_shape,
            scale = spec.rfx_scale, precision = precision, scale_move = spec.rfx_scale_move
        )
    end
    ve = variance ? _VarianceEnsemble(
            mean.data, spec.vprior, spec.m, spec.vshape,
            spec.vscale
        ) : nothing
    warm = spec.ngfr > 0
    mean_gfr = warm ? _composite_gfr_workspace(mean) : nothing
    var_gfr = warm && variance ? _GFRKernelWorkspace(mean.data, 2) : nothing
    return _CompositeChain(
        mean, rfx, ve, spec.omega, variance ? ones(n) : Float64[],
        zeros(n), zeros(n), Float64(mean.data.transform.scale), mean_gfr, var_gfr,
        warm && variance ? ones(n) : Float64[], spec.subsample, spec.vsubsample,
        spec.G == 0 ? nothing : spec.ridge
    )
end

# ─── The mean forest's interface: offsets, precisions, sweeps ────────────────

_composite_mean_precision(s::BARTSampler) = s.workspace.weights
_composite_mean_precision(s::BasisSampler) = s.precision

_composite_gfr_workspace(s::BARTSampler) = _GFRWorkspace(s.data)
_composite_gfr_workspace(s::BasisSampler) =
    _GFRKernelWorkspace(s.data, _gfr_nstats(_basis_gfr_kernel(s)))

_composite_check_gfr(s::BARTSampler) = _check_gfr_sampler(s)
_composite_check_gfr(s::BasisSampler) = _check_gfr_basis(s)

function _composite_mean_sweep!(ch::_CompositeChain{<:BARTSampler}, gfr::Bool)
    gfr ? _gfr_sweep!(ch.mean, ch.mean_gfr, ch.subsample) : sample!(ch.mean, 1)
    return nothing
end

function _composite_mean_sweep!(ch::_CompositeChain{<:BasisSampler}, gfr::Bool)
    gfr ? _basis_gfr_sweep!(ch.mean, ch.mean_gfr, ch.subsample) : sample!(ch.mean, 1)
    return nothing
end

# Precision weights lambda of the mean forest. A `BARTSampler` takes them as
# `bart_heteroskedastic` gives them; a `BasisSampler` holds them in its
# precision vector, which an empty vector (the unweighted path) leaves.
_composite_set_precision!(s::BARTSampler, precision::Vector{Float64}) =
    set_weights!(s, precision; weight_convention = :precision)

function _composite_set_precision!(s::BasisSampler, precision::Vector{Float64})
    resize!(s.precision, length(precision))
    copyto!(s.precision, precision)
    return s
end

# The random effects as offsets of the mean forest: `set_offset!` in original
# units for a `BARTSampler`, as `bart_random_effects` sets them (on the latent
# scale for probit, whose transform is the identity); for a `BasisSampler`,
# whose residual is `y* - u - f`, the residual moves by the change of `u`.
# `partial` holds `y* - f` (the residual with the old effects added back).
function _composite_set_offsets!(ch::_CompositeChain{<:BARTSampler})
    set_offset!(ch.mean, ch.effects .* ch.scale)
    return nothing
end

function _composite_set_offsets!(ch::_CompositeChain{<:BasisSampler})
    r = ch.mean.residual
    for i in eachindex(r)
        r[i] = ch.partial[i] - ch.effects[i]
    end
    return nothing
end

# ─── One sweep ───────────────────────────────────────────────────────────────

# The precisions lambda_i = omega_i exp(-g_i) of the current variance forest.
function _composite_precisions!(out::Vector{Float64}, ch::_CompositeChain)
    g = ch.ve.g
    if isempty(ch.omega)
        for i in eachindex(out)
            out[i] = exp(-g[i])
        end
    else
        for i in eachindex(out)
            out[i] = ch.omega[i] * exp(-g[i])
        end
    end
    return out
end

# The inputs of the random-effects block: the partial residual `y* - f`
# (probit: `z - o - f`) in `ch.partial` and, with a variance forest, the
# precisions of the current g in the block's own vector.
function _composite_rfx_inputs!(ch::_CompositeChain)
    r = ch.mean.residual
    for i in eachindex(ch.partial)
        ch.partial[i] = r[i] + ch.effects[i]
    end
    ch.ve === nothing || _composite_precisions!(ch.rfx.precision, ch)
    return nothing
end

#     _composite_sweep!(ch, gfr = false)
#
# One sweep of the composite model (file header). With `gfr = true` the mean
# and variance forests are regrown from the root (the warm start of `ngfr`),
# every other block as in an exact sweep.
function _composite_sweep!(ch::_CompositeChain, gfr::Bool = false)
    mean = ch.mean
    if ch.ve !== nothing
        _composite_precisions!(ch.precision, ch)
        _composite_set_precision!(mean, ch.precision)
    end
    _composite_mean_sweep!(ch, gfr)
    if ch.ve !== nothing
        sigma2 = Float64(mean.sigma2)
        if gfr
            _variance_gfr_sweep!(
                mean.rng, ch.ve, mean.residual, sigma2, ch.omega, ch.var_gfr,
                ch.vsubsample, ch.ones_
            )
        else
            _variance_sweep!(mean.rng, ch.ve, mean.residual, sigma2, ch.omega)
        end
    end
    if ch.rfx !== nothing
        _composite_rfx_inputs!(ch)
        _rfx_update!(mean.rng, ch.rfx, ch.partial, Float64(mean.sigma2))
        _rfx_effects!(ch.effects, ch.rfx)
        ch.ridge === nothing ||
            _rfx_level_translate!(mean, ch.rfx, ch.effects, ch.partial, ch.ridge)
        _composite_set_offsets!(ch)
    end
    return ch
end

# A sampled leaf variance on the transformed scale, or nothing.
_composite_leaf_variance(s::BARTSampler) =
    _samples_leaf_variance(s.model) ? Float64(s.tau2) : nothing
_composite_leaf_variance(s::BasisSampler) =
    _samples_leaf_variance(s.model) ? s.leaf_covariance[1, 1] : nothing

# ─── The fit ─────────────────────────────────────────────────────────────────

"""
    CompositeFit

The result of [`bart_composite`](@ref): posterior draws of a mean forest
(constant leaves, or leaf regression on a basis), of additive random effects
and of a variance forest, each present only when the model has it.

- `data`: the [`BARTData`](@ref) the forests were fitted on.
- `outcome`: `:gaussian` or `:probit`; `latent_offset`: the probit offset
  `o` of `P(y = 1) = Φ(o + f(x) + u)` (`0.0` for a Gaussian outcome).
- `trees`: one vector of mean-forest trees per kept draw. The draws of chain
  `c` are `(c - 1) * nsave + 1` to `c * nsave` here and in every other
  per-draw field.
- `basis`, `coefficients`, `leaf_covariance`: with a leaf basis, the
  training basis, the leaf coefficients per draw and tree (`d × nodes`,
  transformed scale) and the prior covariance of one leaf in original
  units; `nothing` with constant leaves.
- `leaf_variance`: with `sample_leaf_scale`, the `nsave × nchains` draws of
  the leaf variance on the transformed scale; `nothing` otherwise.
- `labels`, `groups`, `rfx_basis`, `effects`, `group_variance`: with random
  effects, the group labels (sorted), the training group numbers, the
  random-effects basis, the effects `b_g` in original units
  (`k × G × draws`) and `alpha_c^2 s_c` in squared original units
  (`k × draws`); empty vectors and `nothing` without.
- `variance_trees`, `variance_shape`, `variance_scale`: with a variance
  forest, its trees per draw (log-scale leaves) and the inverse-gamma prior
  of `exp(mu)`; `nothing` without.
- `sigma`: for a Gaussian outcome, the `nsave × nchains` draws of `s σ` in
  original units (with a variance forest, the global factor of the standard
  deviation `s σ exp(g(x)/2)`); `nothing` for probit.
- `weights`, `weight_convention`: the observation weights as supplied (empty
  and `:none` without weights).
- `seed`, `nsave`, `nburn`, `nthin`, `nchains`, `ngfr`,
  `num_features_subsample`, `variance_num_features_subsample`.
- `rfx_translation`: the rule that found the directions of the level
  translation (see [`bart_composite`](@ref)): `:translation`, columns of
  `rfx_basis` equal to the constant (constant leaves) or to columns of the
  leaf basis; `:span`, combinations of its columns; `:none`, no direction
  or no random effects.
- `rfx_scale_move`: the scale move of the working parameter that every sweep
  ran (see [`bart_composite`](@ref)): `:composed` with random effects;
  `:none` without them, and in a fit saved before the move. `:held`,
  `:with_variance` and `:none` with random effects also come from an
  internal switch of the tests, not from `bart_composite`.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.0:0.025:0.975), 40, 1); g = repeat([1, 2], 20);

julia> fit = bart_composite(X, vec(X) .+ g; groups = g, ntrees_variance = 3, ntrees = 5,
           nsave = 10, nburn = 10, seed = 6);

julia> fit isa CompositeFit, size(fit.effects), length(fit.variance_trees[1])
(true, (1, 2, 10), 3)
```
"""
struct CompositeFit
    data::BARTData{Float64}
    outcome::Symbol
    latent_offset::Float64
    trees::Vector{Vector{Tree{Float64}}}
    basis::Union{Nothing, Matrix{Float64}}
    coefficients::Union{Nothing, Vector{Vector{Matrix{Float64}}}}
    leaf_covariance::Union{Nothing, Matrix{Float64}}
    leaf_variance::Union{Nothing, Matrix{Float64}}
    labels::Vector{Any}
    groups::Vector{Int}
    rfx_basis::Union{Nothing, Matrix{Float64}}
    effects::Union{Nothing, Array{Float64, 3}}
    group_variance::Union{Nothing, Matrix{Float64}}
    variance_trees::Union{Nothing, Vector{Vector{Tree{Float64}}}}
    variance_shape::Union{Nothing, Float64}
    variance_scale::Union{Nothing, Float64}
    sigma::Union{Nothing, Matrix{Float64}}
    weights::Vector{Float64}
    weight_convention::Symbol
    seed::Union{Nothing, UInt64}
    nsave::Int
    nburn::Int
    nthin::Int
    nchains::Int
    ngfr::Int
    num_features_subsample::Union{Nothing, Int}
    variance_num_features_subsample::Union{Nothing, Int}
    # The rule that found the level translation's directions (fit format 16).
    rfx_translation::Symbol
    # The scale move of the working parameter (fit format 16, design note
    # specs/rfx-scale-move): `:composed`, `:held`, `:with_variance` or `:none`.
    rfx_scale_move::Symbol
end

# The components of a fit, in the order of the model.
function _composite_components(fit::CompositeFit)
    parts = String[
        fit.basis === nothing ? "constant leaves" :
            "basis of $(size(fit.basis, 2))",
    ]
    fit.effects === nothing || push!(parts, "$(size(fit.effects, 2)) groups")
    fit.variance_trees === nothing ||
        push!(parts, "$(length(first(fit.variance_trees))) variance trees")
    return parts
end

function Base.show(io::IO, fit::CompositeFit)
    print(
        io, "CompositeFit(", fit.outcome, ", ", _draws_label(fit.nsave, fit.nchains), ", ",
        length(first(fit.trees)), " trees, ", join(_composite_components(fit), ", "), ")"
    )
    return nothing
end

# Keywords `bart_composite` handles itself or refuses; the rest go to the mean
# forest's sampler.
const _COMPOSITE_REFUSED = (:prior_only, :chain, :labels)

const _COMPOSITE_CONSTANT_KEYWORDS = Tuple(
    k for k in (
            :sigest, _DATA_KEYWORDS...,
            _SAMPLER_KEYWORDS...,
        ) if !(
            k in (
                :outcome, :weights, :weight_convention, :seed, :rng,
                :chain, :labels, :prior_only,
            )
        )
)
const _COMPOSITE_BASIS_KEYWORDS = Tuple(
    k for k in _BASIS_SAMPLER_KEYWORDS
        if !(k in (:weights, :weight_convention, :seed, :rng, :chain))
)

"""
    bart_composite(X, y; basis = nothing, groups = nothing, rfx_basis = nothing,
                   ntrees_variance = 0, outcome = GaussianOutcome(), nsave = 1000,
                   nburn = 1000, nthin = 1, nchains = 1, ngfr = 0,
                   num_features_subsample = nothing,
                   variance_num_features_subsample = nothing, seed = nothing,
                   rng = nothing, weights = nothing, weight_convention = :precision,
                   rfx_shape = 1.0, rfx_scale = 1.0, working_variance = 1.0,
                   variance_calibration = 1.5, variance_shape = nothing,
                   variance_scale = nothing, variance_alpha = 0.95, variance_beta = 2.0,
                   variance_min_leaf_n = 5, variance_max_depth = nothing,
                   kwargs...) -> CompositeFit

Fit one model that composes a mean forest, a leaf basis, additive random
effects and a variance forest, as StochTree's `bart()` composes them. Each
component is switched on by its input:

- **Mean forest** (always): constant leaves, as [`bart`](@ref), or with
  `basis` (a vector or a matrix with one row per observation) leaf
  regression on that basis, as [`bart_basis`](@ref): the forest predicts
  `basis[i, :]' β(x_i)`.
- **Random effects** with `groups` (one label per observation): `u_i = w_i'
  b_g(i)` with `w_i` the row of `rfx_basis` (`nothing`: random intercepts)
  and the parameter-expanded prior of [`bart_random_effects`](@ref)
  (`rfx_shape`, `rfx_scale`, `working_variance`).
- **Variance forest** with `ntrees_variance > 0`: the noise variance of row
  `i` is `s² σ² exp(g(x_i))`, `g` a forest with the leaf prior and tree
  prior of [`bart_heteroskedastic`](@ref) (`variance_*` keywords).

The model on the response transform `c + s(·)` of `bart` is

    Gaussian:  y_i = c + s (f(x_i) + u_i) + e_i,  e_i ~ N(0, s² σ² exp(g(x_i)) / w_i)
    probit:    P(y_i = 1) = Φ(o + f(x_i) + u_i)

with `w_i` the precision weights (`weights`, as for `bart`; one without).
`outcome` is `GaussianOutcome()` or `ProbitOutcome()`; the probit model has
latent variance one, so it takes neither a variance forest nor weights, and
leaf regression on a basis is not offered for it (each is refused with an
error). Within-chain threading (`row_block`) and XBART's no-split
multiplier (`nosplit_penalty`) of [`bart`](@ref) are not offered either and
raise `NotImplementedError`. The remaining keywords go to the mean forest's
sampler:
[`BARTSampler`](@ref) with constant leaves (`ntrees`, `k`, the tree prior,
`split_prior`, `sample_leaf_scale`, ...) and [`BasisSampler`](@ref) with a
basis (`leaf_covariance`, `sample_sigma2`, ...).

One sweep: the mean forest given the random effects as offsets and the
variance forest as precision weights (a probit model first draws its
latents given both), then the noise variance and a sampled leaf scale; then
every variance tree given the mean residual; then the random effects given
the partial residual and the new precisions. When the forest and the random
effects share a direction on the training rows (constant leaves and
`rfx_basis` reaching the constant, as the default random intercepts do; with
a leaf basis, a combination `basis * a` equal to `rfx_basis * u` on every
training row), only their sum is identified along it, and every sweep then
moves the two together by an exact translation whose conditional involves
only the priors (`fit.rfx_translation` records `:translation` when columns
of `rfx_basis` equal the constant or columns of `basis`, `:span` for
combinations). The group effects share their overall level with the
forest, a level set by the priors; compare centred effects. With a leaf
basis, `predict` and `posterior_predictive` keep this invariance on new
rows where `basis * a` equals `rfx_basis * u` for each direction. The
directions are detected exactly, in real arithmetic on the stored values,
so a complement computed in floating point (`1 .- x` for `x` given in
decimals) may not qualify even though `x + (1 - x) == 1.0` evaluates true;
to have the move, include an all-ones column or code indicators as
integers. Every sweep with groups also rescales the working parameter, the
group parameters and the variance components along the direction that
leaves every group effect unchanged, by an exact draw whose conditional
involves only the priors (`fit.rfx_scale_move` records `:composed`); it
changes how fast the group variance mixes, not the posterior. With a
component switched off
its block is skipped, and the sweep is that of `bart`, `bart_basis`,
`bart_random_effects` or `bart_heteroskedastic`: with the same seed and
keywords the draws are theirs, bit for bit. With `ngfr > 0` each chain first
runs `ngfr` grow-from-root sweeps (the mean and variance forests regrown
from the root, the other blocks as in a sweep), an approximate warm start
that is never kept. `nchains` chains run in parallel when Julia has several
threads; chain `c` draws from a stream that depends on the seed and `c`
only, so a seed alone reproduces the run. Without `seed` or `rng` the run is
unseeded and the drawn seed recorded.

Read the fit with `predict(fit, X; basis, groups, rfx_basis)` (the posterior
mean of `c + s(f + u)`, or of `Φ(o + f + u)` for probit; `draws = true` for
the draws), `fitted`, [`random_effects`](@ref), [`conditional_variance`](@ref),
[`basis_coefficients`](@ref), [`sigma`](@ref), [`leaf_scale`](@ref),
`credible_interval`, `posterior_predictive`, `predictive_interval`, and the
shared verbs.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.005:0.01:0.995), 100, 1); g = repeat(1:4, 25);

julia> y = sin.(6 .* vec(X)) .+ [-1.0, -0.3, 0.3, 1.0][g] .+
           (0.05 .+ 0.3 .* vec(X)) .* cos.(97 .* (1:100));

julia> fit = bart_composite(X, y; groups = g, ntrees_variance = 10, ntrees = 20,
           nsave = 200, nburn = 200, seed = 1)
CompositeFit(gaussian, 200 draws, 20 trees, constant leaves, 4 groups, 10 variance trees)

julia> b = dropdims(sum(random_effects(fit); dims = 3); dims = 3) ./ 200;

julia> issorted(vec(b))
true

julia> latent = repeat([0, 1], 50) .| (g .>= 3);

julia> probit = bart_composite(X, latent; groups = g, outcome = ProbitOutcome(), ntrees = 10,
           nsave = 50, nburn = 50, seed = 2)
CompositeFit(probit, 50 draws, 10 trees, constant leaves, 4 groups)
```
"""
function bart_composite(
        X::AbstractMatrix, y::AbstractVector; nsave = 1000, nburn = 1000,
        nthin = 1, nchains = 1, kwargs...
    )
    draws = _check_integer("nsave", nsave; min = 1)
    warmup = _check_integer("nburn", nburn; min = 0)
    step = _check_integer("nthin", nthin; min = 1)
    chains = _check_integer("nchains", nchains; min = 1)
    # The rule of the level translation's detection is an internal switch of
    # the tests (`_composite_prepare`).
    haskey(kwargs, :_rfx_level_rule) && throw(
        ArgumentError(
            "_rfx_level_rule is an internal switch of the tests, not a keyword of " *
                "bart_composite, got _rfx_level_rule = $(repr(kwargs[:_rfx_level_rule])); the level " *
                "translation always runs when the forest and the random effects share a direction"
        )
    )
    haskey(kwargs, :_rfx_scale_move) && throw(
        ArgumentError(
            "_rfx_scale_move is an internal switch of the tests, not a keyword of " *
                "bart_composite, got _rfx_scale_move = $(repr(kwargs[:_rfx_scale_move])); the scale " *
                "move of the working parameter always runs with groups"
        )
    )
    prep = _composite_prepare(X, y, chains; kwargs...)
    return _composite_run(prep, draws, warmup, step, chains)
end

#     _composite_prepare(X, y, nchains; kwargs...) -> NamedTuple
#
# Check the arguments of `bart_composite` (other than the run length) and
# realize the model: the shared `_CompositeSpec`, the chains' streams and the
# first chain's mean sampler, which checks the sampler's keywords before any
# chain starts. The tests build chains from it. `_rfx_level_rule` is an
# internal switch of the tests (design note specs/rfx-level-ridge-and-detection,
# section 8): `:span` (the default: the exact-column rule, then M-2 for the
# rest), `:columns` (the exact-column rule only) or `:none` (no move).
# `_rfx_scale_move` is another (design note specs/rfx-scale-move, section 8):
# the scale move of the working parameter, `:composed` (the default),
# `:held`, `:with_variance` or `:none`; the fit records `:none` without
# random effects.
function _composite_prepare(
        X::AbstractMatrix, y::AbstractVector, chains::Int;
        basis = nothing, groups = nothing, rfx_basis = nothing, ntrees_variance = 0,
        outcome::AbstractOutcome = GaussianOutcome(), ngfr = 0, num_features_subsample = nothing,
        variance_num_features_subsample = nothing, seed = nothing, rng = nothing,
        weights = nothing, weight_convention = :precision, rfx_shape::Real = 1.0,
        rfx_scale::Real = 1.0, working_variance::Real = 1.0, variance_calibration::Real = 1.5,
        variance_shape = nothing, variance_scale = nothing, variance_alpha::Real = 0.95,
        variance_beta::Real = 2.0, variance_min_leaf_n = 5, variance_max_depth = nothing,
        _rfx_level_rule = :span, _rfx_scale_move = :composed, kwargs...
    )
    m = _check_integer("ntrees_variance", ntrees_variance; min = 0)
    rule = _check_choice("_rfx_level_rule", _rfx_level_rule, (:span, :columns, :none))
    scale_rule = _check_choice("_rfx_scale_move", _rfx_scale_move, _RFX_SCALE_MOVES)
    warm = _check_integer("ngfr", ngfr; min = 0)
    for key in _COMPOSITE_REFUSED
        haskey(kwargs, key) && throw(
            NotImplementedError(
                String(key), repr(kwargs[key]),
                key === :labels ? "the labels are y (a probit response of 0/1 values)" :
                    "no $(key) in bart_composite (nchains for several chains)"
            )
        )
    end
    # Options of `bart` that the composite sweep does not implement (the
    # merge of gaps 4, 9 and 22): named, never dropped or passed on.
    haskey(kwargs, :row_block) && throw(
        NotImplementedError(
            "row_block",
            repr(kwargs[:row_block]), "no within-chain threading in bart_composite " *
                "(row_block is an option of bart and BARTSampler)"
        )
    )
    haskey(kwargs, :nosplit_penalty) && throw(
        NotImplementedError(
            "nosplit_penalty",
            repr(kwargs[:nosplit_penalty]), "no no-split multiplier in bart_composite " *
                "(nosplit_penalty is an option of bart, bcf, bart_basis, bart_random_effects, " *
                "bart_heteroskedastic, bart_cloglog and grow_from_root!)"
        )
    )
    if haskey(kwargs, :float_type) && kwargs[:float_type] !== Float64
        throw(
            NotImplementedError(
                "float_type", repr(kwargs[:float_type]),
                "Float64 in bart_composite"
            )
        )
    end
    haskey(kwargs, :ntrees) && kwargs[:ntrees] == 0 && throw(
        NotImplementedError(
            "ntrees",
            "0 (no mean forest)", "a mean forest of at least one tree"
        )
    )
    probit = outcome isa ProbitOutcome
    (outcome isa GaussianOutcome || probit) || throw(
        NotImplementedError(
            "outcome",
            repr(outcome), "GaussianOutcome() or ProbitOutcome() in bart_composite"
        )
    )
    if probit
        m > 0 && throw(
            NotImplementedError(
                "ntrees_variance", "$m with ProbitOutcome()",
                "ntrees_variance = 0 with a probit outcome (its latent variance is one)"
            )
        )
        basis === nothing || throw(
            NotImplementedError(
                "basis",
                "a leaf basis with ProbitOutcome()",
                "basis = nothing with a probit outcome (leaf regression is Gaussian only)"
            )
        )
        weights === nothing || throw(
            NotImplementedError(
                "weights",
                "observation weights with ProbitOutcome()",
                "weights = nothing with a probit outcome (its latent variance is one)"
            )
        )
    end
    _check_forwarded_keywords(
        kwargs, basis === nothing ? _COMPOSITE_CONSTANT_KEYWORDS :
            _COMPOSITE_BASIS_KEYWORDS, "bart_composite"
    )
    n = length(y)
    # Random effects.
    if groups === nothing
        rfx_basis === nothing || throw(
            ArgumentError(
                "rfx_basis needs groups; got rfx_basis without groups"
            )
        )
        group, labels, B = Int[], Any[], nothing
        for (name, value) in (
                ("rfx_shape", rfx_shape), ("rfx_scale", rfx_scale),
                ("working_variance", working_variance),
            )
            value == 1.0 || throw(
                ArgumentError(
                    "$name needs groups; got $name = $value " *
                        "without groups"
                )
            )
        end
    else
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
        B = _rfx_basis_matrix(rfx_basis, n)
        group = _rfx_group_numbers(groups, labels)
    end
    # Variance forest: it owns the observation weights, which the mean
    # sampler then receives as part of its precisions (`bart_heteroskedastic`).
    if m == 0
        for (name, value) in (
                (
                    "variance_num_features_subsample",
                    variance_num_features_subsample,
                ), ("variance_shape", variance_shape),
                ("variance_scale", variance_scale), ("variance_max_depth", variance_max_depth),
            )
            value === nothing || throw(
                ArgumentError(
                    "$name needs a variance forest (ntrees_variance > 0); got $name = " *
                        "$(repr(value))"
                )
            )
        end
        for (name, value, default) in (
                ("variance_calibration", variance_calibration, 1.5),
                ("variance_alpha", variance_alpha, 0.95), ("variance_beta", variance_beta, 2.0),
                ("variance_min_leaf_n", variance_min_leaf_n, 5),
            )
            value == default || throw(
                ArgumentError(
                    "$name needs a variance forest (ntrees_variance > 0); got $name = " *
                        "$(repr(value))"
                )
            )
        end
    end
    a = b = NaN
    vprior = nothing
    omega = Float64[]
    convention = _check_weight_convention(weight_convention)
    sampler_kwargs = if m > 0
        (isfinite(variance_calibration) && variance_calibration > 0) || throw(
            ArgumentError(
                "variance_calibration must be positive and finite, got $variance_calibration"
            )
        )
        a = variance_shape === nothing ? m / variance_calibration^2 + 0.5 :
            _check_positive("variance_shape", variance_shape)
        b = variance_scale === nothing ? m / variance_calibration^2 :
            _check_positive("variance_scale", variance_scale)
        vprior = TreePrior(;
            alpha = variance_alpha, beta = variance_beta,
            min_leaf_n = variance_min_leaf_n, max_depth = variance_max_depth
        )
        if weights !== nothing
            omega = _precision_weights!(
                Float64[],
                _check_precision_weights(Float64, weights, n), convention
            )
            # Unit precisions are the unweighted model and take its code path.
            all(==(1.0), omega) && empty!(omega)
        end
        (; kwargs...)
    else
        (; weights = weights, weight_convention = weight_convention, kwargs...)
    end
    probit && (sampler_kwargs = (; sampler_kwargs..., outcome = outcome))
    _check_subsample_needs_gfr("num_features_subsample", num_features_subsample, warm)
    _check_subsample_needs_gfr(
        "variance_num_features_subsample",
        variance_num_features_subsample, warm
    )
    streams, realized = _chain_streams(seed, rng, chains)
    provisional = _CompositeSpec(
        X, y, basis, sampler_kwargs, probit, group, length(labels), B,
        Float64(rfx_shape), Float64(rfx_scale), Float64(working_variance), m, vprior,
        Float64(a), Float64(b), omega, warm, nothing, nothing, nothing, :none,
        B === nothing ? :none : scale_rule
    )
    # The first chain's sampler checks the arguments before any task starts.
    first_sampler = _composite_mean_sampler(provisional, streams[1])
    p = size(first_sampler.data.bins, 2)
    subsample = _check_features_subsample("num_features_subsample", num_features_subsample, p)
    vsubsample = _check_features_subsample(
        "variance_num_features_subsample",
        variance_num_features_subsample, p
    )
    warm > 0 && _composite_check_gfr(first_sampler)
    # The level translation's directions, from the training rows.
    ridge, rfx_translation = B === nothing ? (nothing, :none) :
        _rfx_ridge(basis === nothing ? nothing : first_sampler.basis, B, rule)
    spec = _CompositeSpec(
        X, y, basis, sampler_kwargs, probit, group, length(labels), B,
        Float64(rfx_shape), Float64(rfx_scale), Float64(working_variance), m, vprior,
        Float64(a), Float64(b), omega, warm, subsample, vsubsample, ridge, rfx_translation,
        B === nothing ? :none : scale_rule
    )
    raw, recorded_convention = if m > 0
        (
            weights === nothing ? Float64[] : _check_precision_weights(Float64, weights, n),
            weights === nothing ? :none : convention,
        )
    else
        (Vector{Float64}(first_sampler.raw_weights), first_sampler.weight_convention)
    end
    return (
        spec = spec, streams = streams, realized = realized, first = first_sampler,
        labels = labels, weights = raw, weight_convention = recorded_convention,
    )
end

# Run the chains of a prepared model and assemble the fit.
function _composite_run(prep, draws::Int, warmup::Int, step::Int, chains::Int)
    spec = prep.spec
    first_sampler = prep.first
    streams = prep.streams
    probit, m, warm, has_basis = spec.probit, spec.m, spec.ngfr, spec.basis !== nothing
    covariance0 = has_basis ? copy(first_sampler.leaf_covariance) : nothing
    sampled = _samples_leaf_variance(first_sampler.model)
    function run_chain(c)
        mean = c == 1 ? first_sampler : _composite_mean_sampler(spec, streams[c])
        ch = _CompositeChain(spec, mean)
        for _ in 1:warm
            _composite_sweep!(ch, true)
        end
        for _ in 1:warmup
            _composite_sweep!(ch)
        end
        scale = ch.scale
        k = spec.G == 0 ? 0 : size(spec.rfx_basis, 2)
        trees = Vector{Vector{Tree{Float64}}}(undef, draws)
        coefficients = Vector{Vector{Matrix{Float64}}}(undef, has_basis ? draws : 0)
        vtrees = Vector{Vector{Tree{Float64}}}(undef, m > 0 ? draws : 0)
        effects = zeros(k, spec.G, draws)
        group_variance = zeros(k, draws)
        sigmas = Vector{Float64}(undef, probit ? 0 : draws)
        leaf_variance = Vector{Float64}(undef, sampled ? draws : 0)
        for d in 1:draws
            for _ in 1:step
                _composite_sweep!(ch)
            end
            trees[d] = [deepcopy(t.tree) for t in mean.trees]
            has_basis && (coefficients[d] = [copy(beta) for beta in mean.coefficients])
            m > 0 && (vtrees[d] = [deepcopy(t.tree) for t in ch.ve.trees])
            if ch.rfx !== nothing
                st = ch.rfx
                for g in 1:spec.G, j in 1:k
                    effects[j, g, d] = scale * st.alpha[j] * st.xi[j, g]
                end
                for j in 1:k
                    group_variance[j, d] = scale^2 * st.alpha[j]^2 * st.s[j]
                end
            end
            probit || (sigmas[d] = sqrt(Float64(mean.sigma2)) * scale)
            sampled && (leaf_variance[d] = _composite_leaf_variance(mean))
        end
        return (
            trees = trees, coefficients = coefficients, vtrees = vtrees, effects = effects,
            group_variance = group_variance, sigma = sigmas, leaf_variance = leaf_variance,
        )
    end
    parts = _run_chains(run_chain, chains)
    s1 = first_sampler
    scale1 = Float64(s1.data.transform.scale)
    rfx = spec.G > 0
    return CompositeFit(
        s1.data, probit ? :probit : :gaussian,
        probit ? Float64(s1.model.offset) : 0.0, _pool_chains([p.trees for p in parts]),
        has_basis ? copy(s1.basis) : nothing,
        has_basis ? _pool_chains([p.coefficients for p in parts]) : nothing,
        has_basis ? covariance0 .* scale1^2 : nothing,
        sampled ? _chain_matrix([p.leaf_variance for p in parts]) : nothing,
        Vector{Any}(prep.labels), spec.group, rfx ? spec.rfx_basis : nothing,
        rfx ? _pool_chains_last([p.effects for p in parts]) : nothing,
        rfx ? _pool_chains_last([p.group_variance for p in parts]) : nothing,
        m > 0 ? _pool_chains([p.vtrees for p in parts]) : nothing,
        m > 0 ? spec.vshape : nothing, m > 0 ? spec.vscale : nothing,
        probit ? nothing : _chain_matrix([p.sigma for p in parts]), prep.weights,
        prep.weight_convention, prep.realized, draws, warmup, step, chains, warm,
        spec.subsample, spec.vsubsample, spec.rfx_translation, spec.rfx_scale_move
    )
end

# ─── Prediction ──────────────────────────────────────────────────────────────

# The binned rows and the per-row inputs of the components the fit has.
function _composite_rows(fit::CompositeFit, X::AbstractMatrix, basis, groups, rfx_basis)
    bins = bin_predictors(fit.data, X)
    n = size(bins, 1)
    W = if fit.basis === nothing
        basis === nothing || throw(
            ArgumentError(
                "this fit has constant leaves; basis must be nothing, got a $(typeof(basis))"
            )
        )
        nothing
    else
        basis === nothing && throw(
            ArgumentError(
                "this fit has a leaf basis; pass basis, one row per row of X"
            )
        )
        Wb = _basis_matrix(basis, n)
        size(Wb, 2) == size(fit.basis, 2) || throw(
            ArgumentError(
                "basis must have the $(size(fit.basis, 2)) columns of the training basis, got " *
                    "$(size(Wb, 2))"
            )
        )
        Wb
    end
    group, R = if fit.effects === nothing
        (groups === nothing && rfx_basis === nothing) || throw(
            ArgumentError(
                "this fit has no random effects; groups and rfx_basis must be nothing"
            )
        )
        (nothing, nothing)
    else
        groups === nothing && throw(
            ArgumentError(
                "this fit has random effects; pass groups, one training label per row of X"
            )
        )
        length(groups) == n || throw(
            ArgumentError(
                "groups must have one label per row of X ($n), got $(length(groups))"
            )
        )
        Rb = _rfx_basis_matrix(rfx_basis, n)
        k = size(fit.effects, 1)
        size(Rb, 2) == k || throw(
            ArgumentError(
                "rfx_basis must have the $k columns of the training rfx_basis, got $(size(Rb, 2))"
            )
        )
        (_rfx_group_numbers(groups, fit.labels), Rb)
    end
    return (bins, W, group, R)
end

# The mean forest at row i of draw k on the transformed (latent) scale.
function _composite_forest(fit::CompositeFit, k::Int, bins::AbstractMatrix, W, i::Int)
    f = 0.0
    if W === nothing
        for tree in fit.trees[k]
            f += tree.value[leaf_node(tree, bins, i)]
        end
    else
        for (tree, beta) in zip(fit.trees[k], fit.coefficients[k])
            leaf = leaf_node(tree, bins, i)
            for a in axes(W, 2)
                f += W[i, a] * beta[a, leaf]
            end
        end
    end
    return f
end

# The random effect at row i of draw k: original units (latent for probit).
function _composite_effect(fit::CompositeFit, k::Int, group, R, i::Int)
    group === nothing && return 0.0
    u = 0.0
    for a in axes(R, 2)
        u += R[i, a] * fit.effects[a, group[i], k]
    end
    return u
end

# The mean of draw k at row i: `c + s f + u`, or `Φ(o + f + u)` for probit.
function _composite_draw_value(fit::CompositeFit, k::Int, rows, i::Int)
    bins, W, group, R = rows
    f = _composite_forest(fit, k, bins, W, i)
    u = _composite_effect(fit, k, group, R, i)
    fit.outcome === :probit && return _normal_cdf(fit.latent_offset + f + u)
    return mean_to_original(fit.data.transform, f) + u
end

function _composite_mean_draws(fit::CompositeFit, rows)
    n = size(rows[1], 1)
    out = Array{Float64, 3}(undef, fit.nsave, fit.nchains, n)
    for i in 1:n, c in 1:fit.nchains, d in 1:fit.nsave
        out[d, c, i] = _composite_draw_value(fit, (c - 1) * fit.nsave + d, rows, i)
    end
    return out
end

# The variance forest's sum `g` at row i of draw k (zero without one).
function _composite_log_variance(fit::CompositeFit, k::Int, bins::AbstractMatrix, i::Int)
    fit.variance_trees === nothing && return 0.0
    return _hetero_sum(fit.variance_trees[k], bins, i)
end

"""
    predict(fit::CompositeFit, X; basis = nothing, groups = nothing,
            rfx_basis = nothing, draws = false)

The posterior mean at the rows of `X` of `c + s f(x) + w' b_g` (Gaussian, in
original units) or of `Φ(o + f(x) + w' b_g)` (probit, a probability). A fit
with a leaf basis needs `basis` (one row per row of `X`, its columns); a fit
with random effects needs `groups` (training labels) and, when it was fitted
with one, `rfx_basis` (`nothing`: random intercepts). With `draws = true`,
the draws themselves, of size `(nsave, nchains, nrows)`.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.0:0.025:0.975), 40, 1); g = repeat([1, 2], 20);

julia> fit = bart_composite(X, vec(X) .+ g; groups = g, ntrees = 5, nsave = 20, nburn = 20,
           seed = 3);

julia> length(predict(fit, X[1:3, :]; groups = [1, 2, 1])),
       size(predict(fit, X[1:3, :]; groups = [1, 2, 1], draws = true))
(3, (20, 1, 3))
```
"""
function predict(
        fit::CompositeFit, X::AbstractMatrix; basis = nothing, groups = nothing,
        rfx_basis = nothing, draws::Bool = false
    )
    D = _composite_mean_draws(fit, _composite_rows(fit, X, basis, groups, rfx_basis))
    return draws ? D : _draws_mean(D)
end

# The training rows with their own basis rows, groups and rfx basis.
function _composite_training_rows(fit::CompositeFit, rows = nothing)
    sel = rows === nothing ? (1:size(fit.data.bins, 1)) : rows
    bins = fit.data.bins[sel, :]
    W = fit.basis === nothing ? nothing : fit.basis[sel, :]
    group, R = fit.effects === nothing ? (nothing, nothing) :
        (fit.groups[sel], fit.rfx_basis[sel, :])
    return (bins, W, group, R)
end

"""
    fitted(fit::CompositeFit)

The posterior mean of the fitted mean at the training rows (with their own
basis rows and groups): `c + s f + u` in original units, or the probability
`Φ(o + f + u)` for probit.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.0:0.025:0.975), 40, 1);

julia> fit = bart_composite(X, 2 .* vec(X); ntrees_variance = 3, ntrees = 5, nsave = 10,
           nburn = 10, seed = 4);

julia> length(fitted(fit))
40
```
"""
fitted(fit::CompositeFit) = _draws_mean(_composite_mean_draws(fit, _composite_training_rows(fit)))

"""
    random_effects(fit::CompositeFit) -> Array{Float64,3}

The draws of the random effects `b_g` of a [`bart_composite`](@ref) fit
made with `groups`, of size `(k, G, nsave * nchains)`, in original units
(latent units for probit). A fit without random effects raises an
`ArgumentError`.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.0:0.025:0.975), 40, 1); g = repeat(["a", "b"], 20);

julia> fit = bart_composite(X, vec(X); groups = g, ntrees = 5, nsave = 10, nburn = 10,
           seed = 2);

julia> size(random_effects(fit)), fit.labels
((1, 2, 10), Any["a", "b"])
```
"""
function random_effects(fit::CompositeFit)
    fit.effects === nothing && throw(
        ArgumentError(
            "this fit has no random effects (it was made without groups)"
        )
    )
    return copy(fit.effects)
end

"""
    sigma(fit::CompositeFit) -> Matrix{Float64}

The `nsave × nchains` draws of `s σ` in original units for a Gaussian
[`bart_composite`](@ref) fit: the noise standard deviation, or with a
variance forest its global factor (the standard deviation at `x` is
`s σ exp(g(x)/2)`, see [`conditional_variance`](@ref)). A probit fit, whose
latent variance is one, raises an `ArgumentError`.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.0:0.025:0.975), 40, 1);

julia> fit = bart_composite(X, vec(X); ntrees = 5, nsave = 10, nburn = 10, seed = 5);

julia> size(sigma(fit))
(10, 1)
```
"""
function sigma(fit::CompositeFit)
    fit.sigma === nothing && throw(
        ArgumentError(
            "a probit fit has no noise standard deviation (its latent variance is one)"
        )
    )
    return copy(fit.sigma)
end

"""
    conditional_variance(fit::CompositeFit, X) -> Matrix{Float64}

The draws of the noise variance `s² σ² exp(g(x))` of a Gaussian
[`bart_composite`](@ref) fit at the rows of `X`, in squared original units,
one column per draw (`nsave * nchains` columns, chain by chain); without a
variance forest `g = 0`. For a fit with observation weights it is the
variance of an observation of weight one. A probit fit raises an
`ArgumentError`.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.0:0.025:0.975), 40, 1);

julia> fit = bart_composite(X, vec(X); ntrees_variance = 3, ntrees = 5, nsave = 10,
           nburn = 10, seed = 2);

julia> size(conditional_variance(fit, X)), all(>(0), conditional_variance(fit, X))
((40, 10), true)
```
"""
function conditional_variance(fit::CompositeFit, X::AbstractMatrix)
    s = sigma(fit)
    bins = bin_predictors(fit.data, X)
    out = Matrix{Float64}(undef, size(bins, 1), length(fit.trees))
    for d in eachindex(fit.trees), i in axes(bins, 1)
        out[i, d] = s[d]^2 * exp(_composite_log_variance(fit, d, bins, i))
    end
    return out
end

"""
    basis_coefficients(fit::CompositeFit, X) -> Array{Float64,3}

The draws of the coefficient function `β(x)` of a [`bart_composite`](@ref)
fit with a leaf basis, at the rows of `X`, in original units, of size
`(d, nrows, nsave * nchains)`, as for a [`BasisFit`](@ref). A fit with
constant leaves raises an `ArgumentError`.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.0:0.025:0.975), 40, 1); w = collect(1.0:40.0) ./ 10;

julia> fit = bart_composite(X, 3 .* w; basis = w, ntrees = 4, nsave = 5, nburn = 5, seed = 5);

julia> size(basis_coefficients(fit, X))
(1, 40, 5)
```
"""
function basis_coefficients(fit::CompositeFit, X::AbstractMatrix)
    fit.basis === nothing && throw(
        ArgumentError(
            "this fit has constant leaves (it was made without basis)"
        )
    )
    bins = bin_predictors(fit.data, X)
    d = size(fit.basis, 2)
    scale = Float64(fit.data.transform.scale)
    out = zeros(d, size(bins, 1), length(fit.trees))
    for k in eachindex(fit.trees), (tree, beta) in zip(fit.trees[k], fit.coefficients[k]),
            i in axes(bins, 1)

        leaf = leaf_node(tree, bins, i)
        for a in 1:d
            out[a, i, k] += scale * beta[a, leaf]
        end
    end
    return out
end

"""
    leaf_scale(fit::CompositeFit) -> Matrix{Float64}

The `nsave × nchains` draws of the leaf standard deviation of a
[`bart_composite`](@ref) fit made with `sample_leaf_scale`, on the
transformed scale (multiply by `fit.data.transform.scale` for response
units). A fit with a fixed leaf scale raises an `ArgumentError`.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.0:0.025:0.975), 40, 1); g = repeat([1, 2], 20);

julia> fit = bart_composite(X, vec(X) .+ g; groups = g, ntrees = 5, nsave = 10, nburn = 10,
           seed = 3, sample_leaf_scale = true);

julia> size(leaf_scale(fit))
(10, 1)
```
"""
function leaf_scale(fit::CompositeFit)
    fit.leaf_variance === nothing && throw(
        ArgumentError(
            "this fit has a fixed leaf scale (it was made without sample_leaf_scale)"
        )
    )
    return sqrt.(fit.leaf_variance)
end

"""
    credible_interval(fit::CompositeFit, X; basis = nothing, groups = nothing,
                      rfx_basis = nothing, level = 0.95) -> (; lower, upper)

The equal-tailed `level` credible interval of the mean that
[`predict`](@ref predict(::CompositeFit, ::AbstractMatrix)) reports, at the
rows of `X`, from the draws pooled over chains.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.0:0.025:0.975), 40, 1);

julia> fit = bart_composite(X, vec(X); ntrees_variance = 3, ntrees = 5, nsave = 20,
           nburn = 10, seed = 5);

julia> ci = credible_interval(fit, X[1:3, :]); all(ci.lower .<= ci.upper)
true
```
"""
credible_interval(
    fit::CompositeFit, X::AbstractMatrix; basis = nothing, groups = nothing,
    rfx_basis = nothing, level = 0.95
) =
    _draws_interval(
    _composite_mean_draws(
        fit,
        _composite_rows(fit, X, basis, groups, rfx_basis)
    ), level
)

"""
    posterior_predictive(fit::CompositeFit, X; basis = nothing, groups = nothing,
                         rfx_basis = nothing, rng = Random.default_rng())

Draws of new outcomes at the rows of `X`, of size `(nsave, nchains, nrows)`:
for a Gaussian fit each draw of the mean plus a normal error with that
draw's standard deviation at the row, `s σ exp(g(x)/2)` (an observation of
weight one); for a probit fit a 0/1 draw with that draw's probability. The
variates come from `rng` in the storage order of the result.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees, Random

julia> X = reshape(collect(0.0:0.025:0.975), 40, 1);

julia> fit = bart_composite(X, vec(X); ntrees_variance = 3, ntrees = 5, nsave = 20,
           nburn = 20, seed = 3);

julia> size(posterior_predictive(fit, X[1:3, :]; rng = Xoshiro(1)))
(20, 1, 3)
```
"""
function posterior_predictive(
        fit::CompositeFit, X::AbstractMatrix; basis = nothing,
        groups = nothing, rfx_basis = nothing, rng::AbstractRNG = default_rng()
    )
    rows = _composite_rows(fit, X, basis, groups, rfx_basis)
    D = _composite_mean_draws(fit, rows)
    fit.outcome === :probit && return _bernoulli_draws!(D, rng)
    bins = rows[1]
    sd = Array{Float64, 3}(undef, size(D))
    for i in axes(D, 3), c in 1:fit.nchains, d in 1:fit.nsave
        k = (c - 1) * fit.nsave + d
        sd[d, c, i] = fit.sigma[d, c] * exp(_composite_log_variance(fit, k, bins, i) / 2)
    end
    return _add_gaussian_noise!(D, sd, rng)
end

"""
    predictive_interval(fit::CompositeFit, X; basis = nothing, groups = nothing,
                        rfx_basis = nothing, level = 0.95,
                        rng = Random.default_rng()) -> (; lower, upper)

The equal-tailed `level` interval of the
[`posterior_predictive`](@ref posterior_predictive(::CompositeFit, ::AbstractMatrix))
draws at each row.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees, Random

julia> X = reshape(collect(0.0:0.025:0.975), 40, 1);

julia> fit = bart_composite(X, vec(X); ntrees = 5, nsave = 50, nburn = 20, seed = 3);

julia> band = predictive_interval(fit, X[1:3, :]; rng = Xoshiro(1));

julia> all(band.lower .< band.upper)
true
```
"""
predictive_interval(
    fit::CompositeFit, X::AbstractMatrix; basis = nothing, groups = nothing,
    rfx_basis = nothing, level = 0.95, rng::AbstractRNG = default_rng()
) =
    _draws_interval(
    posterior_predictive(
        fit, X; basis = basis, groups = groups,
        rfx_basis = rfx_basis, rng = rng
    ), level
)
