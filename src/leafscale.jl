# A sampled leaf variance (backlog gap 1 of the feature-superset audit).
#
# Written for this package from its own derivation, recorded in
# design note provenance/sampled-leaf-variance. Every leaf value of every
# tree of a forest is a priori `mu ~ N(0, tau2)` independently given `tau2`,
# and `tau2 ~ InverseGamma(a, b)` (density proportional to
# `tau2^(-a - 1) exp(-b / tau2)`). Nothing else in the model involves `tau2`:
# the tree prior does not, and the likelihood sees the leaf values, not their
# prior variance. Its full conditional is therefore
#
#     tau2 | everything ~ InverseGamma(a + L / 2, b + S / 2),
#
# with `L` the number of leaves of the forest and `S` the sum of their
# squared values. StochTree 0.4.5 (MIT; `LeafNodeHomoskedasticVarianceModel`
# in include/stochtree/variance_model.h) draws the same conditional, with its
# hyperparameters halved: it uses `InverseGamma(a' / 2 + L / 2, b' / 2 + S / 2)`
# for the documented `IG(sigma2_leaf_shape = a', sigma2_leaf_scale = b')`. The
# comparison is on the provenance page; no code was taken from it.

"""
    InverseGammaLeafScale(; shape = 1.5, scale = nothing)

An inverse-gamma prior on the leaf variance `τ²` of a forest, sampled at
every sweep: each leaf value is `N(0, τ²)` given `τ²`, and

```math
\\tau^2 \\sim \\mathrm{InverseGamma}(a, b), \\qquad
p(\\tau^2) \\propto (\\tau^2)^{-a-1} e^{-b/\\tau^2},
```

with `a = shape` and `b = scale`. Pass it, or `true` for the defaults, as
`sample_leaf_scale` to [`bart`](@ref), [`BARTSampler`](@ref),
[`bart_basis`](@ref) (one basis column) and [`bcf`](@ref)
(`sample_leaf_scale_mu`, `sample_leaf_scale_tau`). The conditional is
conjugate: after the trees, `τ²` is drawn from
`InverseGamma(a + L/2, b + S/2)`, `L` the number of leaves of the forest and
`S` the sum of their squared values.

- `shape`: positive. The default `1.5` is the shape StochTree uses (its
  documented `sigma2_leaf_shape = 3`, which its update halves) and bartz's
  `sigma_mu_df = 3` (a scaled inverse chi-squared with three degrees of
  freedom).
- `scale`: positive, in squared units of the response (of the latent scale
  for a binary outcome; for the treatment forest of `bcf`, squared response
  units per squared unit of treatment), or `nothing`. With `nothing` it is
  `shape * τ₀²`, where `τ₀²` is the fixed leaf variance the model would
  otherwise use (from `k` and `ntrees`), so that the prior's harmonic mean
  `1 / E[1/τ²]` is `τ₀²`: the calibration of bartz's `sigma_mu_df`.

The realized hyperparameters (on the transformed scale) enter the model
configuration and its fingerprint; the chain starts at `τ₀²`. The
fixed-depth model takes it too ([`FixedDepthSampler`](@ref),
`sample_leaf_scale`), where `InverseGammaLeafScale(; shape = d / 2)` is
bartz's `sigma_mu_df = d`. Grow-from-root sweeps (`ngfr`), random effects and
the heteroskedastic model do not take a sampled leaf scale and refuse it (the
multivariate model has its own Wishart leaf prior, `sigma_mu_df`).

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> InverseGammaLeafScale()
InverseGammaLeafScale(shape = 1.5, scale = nothing)

julia> InverseGammaLeafScale(; shape = 2.0, scale = 0.01).scale
0.01

julia> InverseGammaLeafScale(; shape = 0)
ERROR: ArgumentError: shape must be positive, got 0
[...]
```
"""
struct InverseGammaLeafScale
    shape::Float64
    scale::Union{Nothing, Float64}
    function InverseGammaLeafScale(; shape = 1.5, scale = nothing)
        a = _check_positive("shape", shape)
        b = scale === nothing ? nothing : _check_positive("scale", scale)
        return new(a, b)
    end
end

function Base.show(io::IO, prior::InverseGammaLeafScale)
    print(
        io, "InverseGammaLeafScale(shape = ", prior.shape, ", scale = ",
        prior.scale === nothing ? "nothing" : prior.scale, ")"
    )
    return nothing
end

Base.:(==)(a::InverseGammaLeafScale, b::InverseGammaLeafScale) =
    a.shape == b.shape && isequal(a.scale, b.scale)
Base.hash(p::InverseGammaLeafScale, h::UInt) = hash(p.scale, hash(p.shape, h))

# The value of a `sample_leaf_scale` keyword: `false` (fixed leaf scale) gives
# `nothing`, `true` the default prior, a prior itself.
function _leaf_scale_option(name::AbstractString, value)
    value === false && return nothing
    value === true && return InverseGammaLeafScale()
    value isa InverseGammaLeafScale && return value
    throw(
        ArgumentError(
            "$name must be true, false or an InverseGammaLeafScale, got " *
                "$(repr(value)) of type $(typeof(value))"
        )
    )
end

# The realized hyperparameters (shape, scale) on the transformed scale:
# `response_scale` is the factor `s` of the response transform (one on a
# latent scale), `tau2_fixed` the leaf variance of the fixed-scale model.
function _realize_leaf_scale(
        prior::InverseGammaLeafScale, tau2_fixed::Float64,
        response_scale::Float64
    )
    b = prior.scale === nothing ? prior.shape * tau2_fixed :
        prior.scale / (response_scale * response_scale)
    (isfinite(b) && b > 0) || throw(
        ArgumentError(
            "the leaf-scale prior must have a positive finite scale on the transformed scale, " *
                "got $b from $(repr(prior)) with response scale $response_scale"
        )
    )
    return (prior.shape, b)
end

"""
    leaf_variance_conditional(shape, scale, nleaves, sumsq) -> (; shape, scale)

The parameters of the full conditional of the leaf variance `τ²` under the
prior `InverseGamma(shape, scale)` ([`InverseGammaLeafScale`](@ref)), given
the `nleaves` leaf values of a forest with sum of squares `sumsq`:

```math
\\tau^2 \\mid \\cdot \\sim \\mathrm{InverseGamma}\\!\\left(a + \\frac{L}{2},\\;
b + \\frac{S}{2}\\right).
```

`shape` and `scale` must be positive and finite, `nleaves` a nonnegative
integer and `sumsq` nonnegative and finite.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> leaf_variance_conditional(1.5, 0.01, 4, 0.02)
(shape = 3.5, scale = 0.02)
```
"""
function leaf_variance_conditional(shape::Real, scale::Real, nleaves::Integer, sumsq::Real)
    a = _check_positive("shape", shape)
    b = _check_positive("scale", scale)
    nleaves >= 0 || throw(ArgumentError("nleaves must be nonnegative, got $(repr(nleaves))"))
    s = Float64(sumsq)
    (s >= 0 && isfinite(s)) ||
        throw(ArgumentError("sumsq must be nonnegative and finite, got $(repr(sumsq))"))
    post_shape = a + nleaves / 2
    post_scale = b + s / 2
    (isfinite(post_shape) && isfinite(post_scale)) || throw(
        ArgumentError(
            "shape, scale, nleaves and sumsq must give a finite conditional, got shape = " *
                "$(repr(shape)), scale = $(repr(scale)), nleaves = $nleaves, sumsq = $(repr(sumsq))"
        )
    )
    return (shape = post_shape, scale = post_scale)
end

"""
    draw_leaf_variance(rng, shape, scale, nleaves, sumsq) -> Float64

Draw the leaf variance from its conditional
([`leaf_variance_conditional`](@ref)) as `scale' / g` with
`g ~ Gamma(shape', 1)`, by the gamma generator of
[`draw_noise_variance`](@ref). A draw that is not a positive finite number
raises the internal `NumericalStateError`.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees, Random

julia> draw = draw_leaf_variance(Xoshiro(1), 1.5, 0.01, 4, 0.02);

julia> draw > 0 && isfinite(draw)
true
```
"""
function draw_leaf_variance(
        rng::AbstractRNG, shape::Real, scale::Real, nleaves::Integer,
        sumsq::Real
    )
    conditional = leaf_variance_conditional(shape, scale, nleaves, sumsq)
    g = _rand_gamma(rng, conditional.shape)
    draw = conditional.scale / g
    (isfinite(draw) && draw > 0) || throw(
        NumericalStateError(
            "leaf variance draw is not a positive finite number: $draw from shape = " *
                "$(conditional.shape), scale = $(conditional.scale), gamma variate = $g"
        )
    )
    return draw
end

# The number of leaves of a forest and the sum of their squared values, in
# tree order and increasing node id.
function _forest_leaf_sumsq(trees)
    count = 0
    total = 0.0
    for state in trees
        tree = state.tree
        for node in _node_ids(tree)
            (tree.used[node] && _is_leaf(tree, node)) || continue
            value = Float64(tree.value[node])
            count += 1
            total += value * value
        end
    end
    return (count, total)
end
