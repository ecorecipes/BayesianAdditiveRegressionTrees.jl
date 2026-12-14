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
# three conditionals below given the partial residual `y* - f`, and then the
# level translation.
#
# The level translation (design note specs/rfx-level-ridge-and-detection,
# sections 2 and 4; provenance record
# design note provenance/rfx-level-ridge-and-detection). When the forest and
# the random effects share a direction on the training rows, Phi a = W u
# (Phi = [1] for constant leaves, the leaf basis Z in `bart_composite`; found
# exactly by src/ridgedetection.jl), the likelihood sees the forest's level
# and the effects only through their sum. With the structures, alpha, s and
# the leaf variance held, the weights w_t = (1/L_t)/H (L_t the leaves of tree
# t, H = sum_t 1/L_t, h = 1/H; normative, design note specs/bcf-tau0-joint-update)
# and directions A (forest side, a x d) and U (k x d),
#
#     theta_{t,l} -> theta_{t,l} + w_t A c,   xi_{jg} -> xi_{jg} - (U c)_j / alpha_j,
#
# leaves every training row unchanged, and c ~ N(P^{-1} r, P^{-1}) with
#
#     P = h A' Sigma^{-1} A + U' diag(G / (alpha_j^2 s_j)) U,
#     r = -A' Sigma^{-1} sum_t w_t S_t + U' (sum_g xi_{jg} / (alpha_j s_j))_j
#
# (the priors alone; Sigma the current leaf variance, S_t the sum of tree t's
# leaves) is a Gibbs step along the ridge (`_rfx_level_translate!`). It runs
# at every sweep, the grow-from-root sweeps included, after the random
# effects and before their offsets are set, and draws d normals from the
# sampler's stream. The fit records the rule that found the directions
# (`level_translation`).
#
# The scale move of the working parameter (design note specs/rfx-scale-move;
# provenance record design note provenance/rfx-scale-move). The likelihood
# sees alpha and xi only through b_g = alpha .* xi_g, so with many rows per
# group the pair moves only slowly along (kappa alpha_j, xi_j. / kappa), and
# s inherits alpha's walk through its prior. Two generalized Gibbs steps
# over the group (R_{>0}, x) with the left-Haar measure dkappa/kappa act on
# one column j at a time and leave every b_g, and hence the likelihood,
# unchanged, so their conditionals involve only the priors (S_j = sum_g
# xi_jg^2, v the working variance, a_s and b_s the shape and scale of s):
#
#     R-1 (s held):  alpha_j -> kappa alpha_j, xi_jg -> xi_jg / kappa,
#                    x = kappa^2 ~ GIG((1 - G)/2, S_j / s_j, alpha_j^2 / v);
#     R-2 (with s):  as R-1, and s_j -> s_j / kappa^2,
#                    x = kappa^2 ~ Gamma(a_s + 1/2, rate alpha_j^2 / (2v) + b_s / s_j).
#
# Every sweep runs R-1 then R-2 on each column at the end of the block
# (`_rfx_scale_move!`), in two phases: every column's draws into a buffer,
# each checked, then applied, so a refusal leaves the whole state unchanged.
# The state's `scale_move` selects `:composed` (R-1 then R-2, the default),
# `:held` (R-1), `:with_variance` (R-2) or `:none`; the fits record it
# (`rfx_scale_move`).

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
    # The scale move at the end of every update (file header): `:composed`,
    # `:held`, `:with_variance` or `:none`.
    const scale_move::Symbol
end

const _RFX_SCALE_MOVES = (:composed, :held, :with_variance, :none)

# `scale_move` is required, with no default: whoever builds a state says
# which kernel its updates run (design note specs/rfx-scale-move, section 3).
function _RandomEffectsState(
        group::Vector{Int}, basis::Matrix{Float64}, G::Int;
        working_variance::Float64, shape::Float64, scale::Float64,
        precision::Vector{Float64} = Float64[], scale_move::Symbol
    )
    _check_choice("scale_move", scale_move, _RFX_SCALE_MOVES)
    k = size(basis, 2)
    members = [Int[] for _ in 1:G]
    for i in eachindex(group)
        push!(members[group[i]], i)
    end
    return _RandomEffectsState(
        basis, group, members, ones(k), zeros(k, G),
        fill(scale / (shape + 1), k), working_variance, shape, scale, precision, scale_move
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

# One update of the block: every xi_g in turn, then alpha, then s, then the
# scale move of the working parameter (file header) unless the state's
# `scale_move` is `:none`, which draws no variate.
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
    st.scale_move === :none && return st
    _rfx_scale_move!(rng, st)
    return st
end

# ─── The scale move of the working parameter (file header) ──────────────────

#     _rfx_scale_held_parameters(alpha_j, S_j, s_j, v, G) -> (eta, a, b)
#
# R-1's conditional of u = log(kappa^2) in the form of `_rand_log_gig`:
# x = kappa^2 ~ GIG((1 - G)/2, S_j / s_j, alpha_j^2 / v), so eta = (1 - G)/2,
# a = S_j / (2 s_j) and b = alpha_j^2 / (2v) (design note specs/rfx-scale-move,
# section 2.2).
_rfx_scale_held_parameters(alpha::Float64, S::Float64, s::Float64, v::Float64, G::Int) =
    ((1 - G) / 2, S / (2 * s), alpha * alpha / (2 * v))

#     _rfx_scale_variance_parameters(alpha_j, s_j, v, a_s, b_s) -> (shape, rate)
#
# R-2's conditional of x = kappa^2: Gamma(a_s + 1/2, rate alpha_j^2/(2v) +
# b_s/s_j) (design note specs/rfx-scale-move, section 2.3).
_rfx_scale_variance_parameters(
    alpha::Float64, s::Float64, v::Float64, a_s::Float64,
    b_s::Float64
) = (a_s + 0.5, alpha * alpha / (2 * v) + b_s / s)

#     _rfx_scale_move!(rng, st, variant = st.scale_move;
#                      held = _rfx_scale_held_parameters,
#                      with_variance = _rfx_scale_variance_parameters) -> st
#
# The scale move (file header) of every column j = 1..k, R-1 then R-2 for
# `:composed`, in two phases. Phase 1, column by column: R-1 needs
# alpha_j != 0 and S_j != 0 (`NumericalStateError` naming `alpha[j]` or
# `xi[j, :]`), and draws x1 (1 without R-1); R-2 draws x2 (1 without it)
# from its rate at the moved alpha_j^2 = x1 alpha_j^2 (R-1 does not change
# s_j); kappa = sqrt(x1 x2) must be finite and positive, and the moved
# kappa alpha_j, xi_jg / kappa and s_j / x2 finite with s_j / x2 > 0.
# Every refusal, `_rand_log_gig`'s included, is raised in this phase.
# Phase 2 applies alpha_j *= kappa, xi_jg /= kappa and s_j /= x2 to every
# column. The parameter functions are arguments so that the tests can feed
# the same update a perturbed conditional (controls); the sweeps never pass
# them.
function _rfx_scale_move!(
        rng::AbstractRNG, st::_RandomEffectsState,
        variant::Symbol = st.scale_move; held = _rfx_scale_held_parameters,
        with_variance = _rfx_scale_variance_parameters
    )
    _check_choice("scale_move", variant, _RFX_SCALE_MOVES)
    variant === :none && return st
    run_held = variant === :composed || variant === :held
    run_variance = variant === :composed || variant === :with_variance
    k, G = size(st.xi)
    v = st.working_variance
    kappas = Vector{Float64}(undef, k)
    factors = Vector{Float64}(undef, k)
    for j in 1:k
        a, s = st.alpha[j], st.s[j]
        x1 = 1.0
        if run_held
            a == 0 && throw(
                NumericalStateError(
                    "the scale move of the random effects needs the working parameter alpha[$j] " *
                        "to be nonzero, got $a; the state is unchanged"
                )
            )
            S = sum(abs2, view(st.xi, j, :))
            S == 0 && throw(
                NumericalStateError(
                    "the scale move of the random effects needs the group parameters xi[$j, :] " *
                        "not all zero, got all zero; the state is unchanged"
                )
            )
            eta, ga, gb = held(a, S, s, v, G)
            x1 = exp(_rand_log_gig(rng, Float64(eta), Float64(ga), Float64(gb)))
        end
        x2 = 1.0
        if run_variance
            shape, rate = with_variance(sqrt(x1) * a, s, v, st.shape, st.scale)
            x2 = _rand_gamma(rng, Float64(shape)) / rate
        end
        kappa = sqrt(x1 * x2)
        moved_s = s / x2
        ok = isfinite(kappa) && kappa > 0 && isfinite(kappa * a) && isfinite(moved_s) &&
            moved_s > 0
        if ok
            for g in 1:G
                isfinite(st.xi[j, g] / kappa) || (ok = false; break)
            end
        end
        ok || throw(
            NumericalStateError(
                "the scale move of the random effects drew kappa = $kappa (x1 = $x1, x2 = $x2) " *
                    "for column $j with alpha[$j] = $a and s[$j] = $s, which gives a value that is " *
                    "not finite or not positive; the state is unchanged"
            )
        )
        kappas[j] = kappa
        factors[j] = x2
    end
    for j in 1:k
        kappa = kappas[j]
        st.alpha[j] *= kappa
        for g in 1:G
            st.xi[j, g] /= kappa
        end
        st.s[j] /= factors[j]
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

# ─── The level translation (file header) ────────────────────────────────────

# The directions of the level translation: the forest side A (a x d; a = 1
# for constant leaves, the leaf basis's p otherwise) and the random effects'
# side U (k x d), with Phi A = W U on every training row.
struct _RfxRidge
    A::Matrix{Float64}
    U::Matrix{Float64}
end

#     _rfx_ridge(Z, W, rule) -> (ridge or nothing, record)
#
# The move's directions (`_rfx_ridge_directions`, src/ridgedetection.jl) for
# constant leaves (`Z === nothing`) or the leaf basis `Z`, and the value the
# fit records: `:translation` (every direction from the exact-column rule),
# `:span` (one from M-2's general solution) or `:none`.
function _rfx_ridge(Z, W::AbstractMatrix{Float64}, rule::Symbol)
    found = _rfx_ridge_directions(Z, W, rule)
    ridge = size(found.A, 2) == 0 ? nothing : _RfxRidge(found.A, found.U)
    return (ridge, found.record)
end

#     _rfx_ridge_conditional(A, U, Sinv, h, level, st) -> (P, r)
#
# The conditional of the step c of the level translation (file header), a
# pure function of the moved coordinates: the directions A and U, the leaf
# precision Sigma^{-1} (a x a), h = 1/H, the forest's level sum_t w_t S_t
# (an a-vector) and the random effects' alpha, s and xi. A random-effects
# column the directions move needs alpha_j != 0: otherwise
# `NumericalStateError` naming it, before anything is changed.
function _rfx_ridge_conditional(
        A::AbstractMatrix{Float64}, U::AbstractMatrix{Float64},
        Sinv::AbstractMatrix{Float64}, h::Float64, level::AbstractVector{Float64},
        st::_RandomEffectsState
    )
    k, G = size(st.xi)
    P = h .* (A' * Sinv * A)
    r = -(A' * (Sinv * level))
    for j in 1:k
        any(!iszero, view(U, j, :)) || continue
        a, s = st.alpha[j], st.s[j]
        a == 0 && throw(
            NumericalStateError(
                "the level translation of the random effects divides by the working parameter " *
                    "alpha[$j], which is zero"
            )
        )
        Uj = view(U, j, :)
        P .+= (G / (a * a * s)) .* (Uj * Uj')
        r .+= (sum(view(st.xi, j, :)) / (a * s)) .* Uj
    end
    return (P, r)
end

#     _rfx_forest_level(sampler) -> (w, h, level, Sinv)
#
# The weights w_t = (1/L_t)/H and h = 1/H of the forest (`leaves(tree)`
# counted by the tree's leaf count; `_bcf_translation_weights`), its level
# sum_t w_t S_t over the leaves (not the node slots) and the current leaf
# precision: 1/tau2 from the sampler's current tau2 for constant leaves, the
# `BasisSampler`'s current leaf precision for a leaf basis.
function _rfx_forest_level(s::BARTSampler)
    w, h = _bcf_translation_weights(Iterators.map(state -> state.tree, s.trees))
    level = 0.0
    for (t, state) in enumerate(s.trees)
        tree = state.tree
        for leaf in leaves(tree)
            level += w[t] * Float64(tree.value[leaf])
        end
    end
    return (w, h, [level], fill(1 / Float64(s.tau2), 1, 1))
end

function _rfx_forest_level(s::BasisSampler)
    p = size(s.basis, 2)
    w, h = _bcf_translation_weights(Iterators.map(state -> state.tree, s.trees))
    level = zeros(p)
    for (t, state) in enumerate(s.trees)
        beta = s.coefficients[t]
        for leaf in leaves(state.tree), b in 1:p
            level[b] += w[t] * beta[b, leaf]
        end
    end
    return (w, h, level, s.leaf_precision)
end

# The forest side of the move (file header). Constant leaves: every leaf of
# tree t by + w_t a c and the sampler's residual by - a c (a c the change of
# the forest at every row; its target is left until the sweep's
# `set_offset!`, whose `_refresh_target!` adds the change of the offsets
# back, and for probit the next latent draw reads target + offset, which the
# move leaves alone), with the magnitude of its residual check raised to
# cover the new residual. Leaf basis: every leaf's coefficients by
# + w_t A c, and `partial` (y* - f, from which the composite sets the
# residual y* - u - f) by - W_i' U c, equal to Z_i' A c.
function _rfx_shift_forest!(
        s::BARTSampler{T}, w::Vector{Float64}, ridge::_RfxRidge,
        c::Vector{Float64}, partial::Vector{Float64}, st::_RandomEffectsState
    ) where {T}
    dm = (ridge.A * c)[1]
    for (t, state) in enumerate(s.trees)
        tree = state.tree
        step = w[t] * dm
        for leaf in leaves(tree)
            tree.value[leaf] = T(Float64(tree.value[leaf]) + step)
        end
    end
    largest = s.magnitude
    for i in eachindex(s.residual)
        s.residual[i] = T(Float64(s.residual[i]) - dm)
        largest = max(largest, abs(s.residual[i]))
    end
    s.magnitude = largest
    return nothing
end

function _rfx_shift_forest!(
        s::BasisSampler, w::Vector{Float64}, ridge::_RfxRidge,
        c::Vector{Float64}, partial::Vector{Float64}, st::_RandomEffectsState
    )
    dA = ridge.A * c
    p = length(dA)
    for (t, state) in enumerate(s.trees)
        beta = s.coefficients[t]
        step = w[t]
        for leaf in leaves(state.tree), b in 1:p
            beta[b, leaf] += step * dA[b]
        end
    end
    du = ridge.U * c
    W = st.basis
    for i in eachindex(partial)
        change = 0.0
        for j in eachindex(du)
            change += W[i, j] * du[j]
        end
        partial[i] -= change
    end
    return nothing
end

#     _rfx_level_translate!(mean, st, effects, partial, ridge) -> c
#
# The level translation (file header) after the random-effects block: c
# from its conditional (d normals from the mean sampler's stream), the forest
# moved (`_rfx_shift_forest!`), xi_{jg} -> xi_{jg} - (U c)_j / alpha_j for
# every group, and `effects` recomputed. The caller then sets the offsets.
function _rfx_level_translate!(
        mean, st::_RandomEffectsState, effects::Vector{Float64},
        partial::Vector{Float64}, ridge::_RfxRidge
    )
    w, h, level, Sinv = _rfx_forest_level(mean)
    P, r = _rfx_ridge_conditional(ridge.A, ridge.U, Sinv, h, level, st)
    F = cholesky(Symmetric(P))
    c = (F \ r) .+ (F.U \ randn(mean.rng, length(r)))
    all(isfinite, c) || throw(
        NumericalStateError(
            "the level translation of the forest and the random effects, $c, is not finite"
        )
    )
    return _rfx_apply_translation!(mean, st, effects, partial, ridge, w, c)
end

# The state change of the level translation for the step c, with the
# forest's weights w (`_rfx_forest_level`).
function _rfx_apply_translation!(
        mean, st::_RandomEffectsState, effects::Vector{Float64},
        partial::Vector{Float64}, ridge::_RfxRidge, w::Vector{Float64}, c::Vector{Float64}
    )
    _rfx_shift_forest!(mean, w, ridge, c, partial, st)
    du = ridge.U * c
    for j in axes(ridge.U, 1)
        any(!iszero, view(ridge.U, j, :)) || continue
        for g in axes(st.xi, 2)
            st.xi[j, g] -= du[j] / st.alpha[j]
        end
    end
    _rfx_effects!(effects, st)
    return c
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
- `level_translation`: the rule that found the direction of the level
  translation (see [`bart_random_effects`](@ref)): `:translation`, an
  all-ones column of the basis; `:span`, a combination of its columns;
  `:none`, no direction (the move did not run).
- `rfx_scale_move`: the scale move of the working parameter that every sweep
  ran (see [`bart_random_effects`](@ref)): `:composed`; `:none` in a fit
  saved before the move. `:held`, `:with_variance` and `:none` also come
  from an internal switch of the tests, not from `bart_random_effects`.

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
    # The rule that found the level translation's direction (fit format 16).
    level_translation::Symbol
    # The scale move of the working parameter (fit format 16, design note
    # specs/rfx-scale-move): `:composed`, `:held`, `:with_variance` or `:none`.
    rfx_scale_move::Symbol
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
When the basis reaches the constant on the training rows (a column of ones,
as in the default basis, or a combination such as `[1 .- z  z]` for a binary
`z`), only the sum of the forest's level and the effects' level is
identified: every sweep then moves the two together by an exact
translation whose conditional involves only the priors
(`fit.level_translation` records `:translation` for an all-ones column,
`:span` for a combination). The group effects `random_effects(fit)` returns
share their overall level with the forest, a level set by the priors;
compare centred effects. The constant is detected exactly, in real
arithmetic on the stored values, so a complement computed in floating point
(`1 .- x` for `x` given in decimals) may not qualify even though
`x + (1 - x) == 1.0` evaluates true; to have the move, include an all-ones
column or code indicators as integers.
Every sweep also rescales the working parameter, the group parameters and
the variance components along the direction that leaves every group effect
unchanged, by an exact draw whose conditional involves only the priors
(`fit.rfx_scale_move` records `:composed`); it changes how fast the group
variance mixes, not the posterior.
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
        kwargs...
    )
    # The rule of the level translation's detection is an internal switch of
    # the tests (`_rfx_prepare`), refused here before any keyword reaches
    # `BARTSampler`.
    haskey(kwargs, :_rfx_level_rule) && throw(
        ArgumentError(
            "_rfx_level_rule is an internal switch of the tests, not a keyword of " *
                "bart_random_effects, got _rfx_level_rule = $(repr(kwargs[:_rfx_level_rule])); the " *
                "level translation always runs when the basis reaches the constant"
        )
    )
    haskey(kwargs, :_rfx_scale_move) && throw(
        ArgumentError(
            "_rfx_scale_move is an internal switch of the tests, not a keyword of " *
                "bart_random_effects, got _rfx_scale_move = $(repr(kwargs[:_rfx_scale_move])); the " *
                "scale move of the working parameter always runs"
        )
    )
    prep = _rfx_prepare(X, y, groups; kwargs...)
    parts = _run_chains(c -> _rfx_run_chain(prep, c), prep.nchains)
    return _rfx_assemble(prep, parts)
end

# The fit from a prepared model and its chains' draws.
function _rfx_assemble(prep, parts)
    s1 = prep.first
    return RandomEffectsFit(
        s1.data, _pool_chains([p.trees for p in parts]),
        _pool_chains_last([p.effects for p in parts]),
        _pool_chains_last([p.group_variance for p in parts]),
        _chain_matrix([p.sigma for p in parts]), Vector{Any}(prep.labels), prep.basis,
        prep.group, Vector{Float64}(s1.raw_weights), s1.weight_convention, prep.realized,
        prep.draws, prep.warmup, prep.step, prep.nchains, prep.warm, prep.subsample,
        prep.penalty, prep.level_translation, prep.scale_move
    )
end

#     _rfx_prepare(X, y, groups; ..., _rfx_level_rule = :span, kwargs...) -> NamedTuple
#
# Check the arguments of `bart_random_effects` and realize the model: the
# run length, the chains' streams, the first chain's sampler (which checks
# the sampler's keywords before any chain starts), the grow-from-root
# options and the directions of the level translation (file header) with the
# value the fit records. `_rfx_level_rule` is an internal switch of the tests
# (design note specs/rfx-level-ridge-and-detection, section 8): `:span` (the
# default: M-1, the smallest all-ones column, else M-2), `:columns` (M-1
# only) or `:none` (no move). `_rfx_scale_move` is another (design note
# specs/rfx-scale-move, section 8): the scale move of the working parameter,
# `:composed` (the default), `:held`, `:with_variance` or `:none`. The tests
# build chains from it.
function _rfx_prepare(
        X::AbstractMatrix, y::AbstractVector, groups::AbstractVector;
        basis = nothing, nsave = 1000, nburn = 1000, nthin = 1, nchains = 1, ngfr = 0,
        num_features_subsample = nothing, nosplit_penalty = 1.0, seed = nothing,
        rng = nothing, rfx_shape::Real = 1.0, rfx_scale::Real = 1.0,
        working_variance::Real = 1.0, _rfx_level_rule = :span, _rfx_scale_move = :composed,
        kwargs...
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
    rule = _check_choice("_rfx_level_rule", _rfx_level_rule, (:span, :columns, :none))
    scale_move = _check_choice("_rfx_scale_move", _rfx_scale_move, _RFX_SCALE_MOVES)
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
    ridge, level_translation = _rfx_ridge(nothing, B, rule)
    return (;
        X, y, n, draws, warmup, step, nchains = chains, labels, basis = B, group,
        streams, realized, first = first_sampler, sampler_kwargs = kwargs, warm, subsample,
        penalty, rfx_shape = Float64(rfx_shape), rfx_scale = Float64(rfx_scale),
        working_variance = Float64(working_variance), ridge, level_translation, scale_move,
    )
end

# One chain's state of `bart_random_effects`.
struct _RfxChain{S <: BARTSampler}
    sampler::S
    st::_RandomEffectsState
    scale::Float64
    # The random effect of every row on the transformed scale, and scratch.
    effects::Vector{Float64}
    partial::Vector{Float64}
    gfr_workspace::Any
    subsample::Union{Nothing, Int}
    ridge::Union{Nothing, _RfxRidge}
end

function _rfx_new_chain(prep, c::Int)
    sampler = c == 1 ? prep.first :
        BARTSampler(prep.X, prep.y; rng = prep.streams[c], prep.sampler_kwargs...)
    precision = copy(sampler.workspace.weights)
    st = _RandomEffectsState(
        prep.group, prep.basis, length(prep.labels);
        working_variance = prep.working_variance, shape = prep.rfx_shape,
        scale = prep.rfx_scale, precision = precision, scale_move = prep.scale_move
    )
    gfr_workspace = prep.warm > 0 ?
        _GFRWorkspace(sampler.data; nosplit_penalty = prep.penalty) : nothing
    return _RfxChain(
        sampler, st, Float64(sampler.data.transform.scale), zeros(prep.n),
        zeros(prep.n), gfr_workspace, prep.subsample, prep.ridge
    )
end

#     _rfx_sweep!(ch, gfr = false)
#
# One sweep: the trees and sigma2 given the random effects (exact, or
# grow-from-root with `gfr = true`), then the random-effects block (its scale
# move included), then the level translation when it has a direction, then
# the offsets.
function _rfx_sweep!(ch::_RfxChain, gfr::Bool = false)
    sampler = ch.sampler
    gfr ? _gfr_sweep!(sampler, ch.gfr_workspace, ch.subsample) : sample!(sampler, 1)
    # y* - f = (target + u) - f = residual + u
    for i in eachindex(ch.partial)
        ch.partial[i] = sampler.residual[i] + ch.effects[i]
    end
    _rfx_update!(sampler.rng, ch.st, ch.partial, Float64(sampler.sigma2))
    _rfx_effects!(ch.effects, ch.st)
    ch.ridge === nothing ||
        _rfx_level_translate!(sampler, ch.st, ch.effects, ch.partial, ch.ridge)
    set_offset!(sampler, ch.effects .* ch.scale)
    return ch
end

# One chain of `bart_random_effects`: `warm` grow-from-root sweeps, `warmup`
# sweeps, then `draws` kept sweeps, one every `step`.
function _rfx_run_chain(prep, c::Int)
    ch = _rfx_new_chain(prep, c)
    sampler, st, scale = ch.sampler, ch.st, ch.scale
    for _ in 1:prep.warm
        _rfx_sweep!(ch, true)
    end
    for _ in 1:prep.warmup
        _rfx_sweep!(ch)
    end
    draws = prep.draws
    k, G = size(st.xi)
    trees = Vector{Vector{Tree{Float64}}}(undef, draws)
    effects = zeros(k, G, draws)
    group_variance = zeros(k, draws)
    sigmas = Vector{Float64}(undef, draws)
    for d in 1:draws
        for _ in 1:prep.step
            _rfx_sweep!(ch)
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
