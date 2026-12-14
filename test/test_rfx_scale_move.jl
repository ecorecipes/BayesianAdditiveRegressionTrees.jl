# The scale move of the random effects' working parameter in
# `bart_random_effects`, `bart_composite` and `bcf` (design note
# specs/rfx-scale-move; src/randomeffects.jl), and its record in fit format 16.
#
# In the order of the note's test plan (section 9):
#
# 1. closed forms: along each move's orbit, the target's log density with the
#    Jacobian and the left-Haar factor, minus the log density of the drawn
#    x = kappa^2 in kappa, is constant (the pure parameter functions), with
#    the Haar factor omitted as a control;
# 2. iid prior invariance through `_rfx_scale_move!` on states holding iid
#    prior draws, per variant, the default priors included, with controls fed
#    to the same update;
# 3. (the GIG draw in R-1's regime is in test/test_gig.jl);
# 4. Geweke joint-distribution tests at working variance 0.3 through the
#    chains of `_rfx_prepare`, `_composite_prepare` and `bcf`, with
#    statistics recorded after the sweep and before the data are redrawn
#    (the data-coupled standardized squared residuals among them), and
#    controls;
# 5. pivots on the diagnostic's generator: the probability integral
#    transform F(1) of each conditional at the state the move starts from is
#    uniform under the posterior, with the Haar-omitted conditionals as
#    controls;
# 6. bookkeeping and the refusals of the two-phase draw (the whole state
#    unchanged), and the stream of a one-pass copy;
# 7. bit for bit: `:none` against a copy of main's three conditionals
#    written here, and the written-out composed sweep against the package's;
# 8. fit format 16;
# 9. (the exact posterior with data under each variant is in
#    test/test_random_effects.jl);
# 11. a seeded multi-chain run does not depend on the number of threads.
#
# Seeds are fixed and were not selected. Thresholds: 5 standard errors with a
# bound of 0.05 max(1, |exact|) on each Monte Carlo standard error; a control
# exceeds 3 x 5. Every control of the working variance runs away from v = 1,
# where taking v as 1 is the identity. Uses helpers of test_leaf_scale.jl
# (ls_*), test_bcf_level_scale_moves.jl (lm_*) and
# test_rfx_level_translation.jl (rl_*, RL_*), which run before it.

using LinearAlgebra: Symmetric, cholesky, dot
using Statistics: mean, std
using StableRNGs: StableRNG
using Random: Xoshiro, randexp
using MCMCDiagnosticTools: ess

const SM_Z = 5.0
const SM_V = 0.3    # the Geweke battery's working variance

function sm_report(label, z)
    REFERENCE_MODE.progress && println(
        stderr, "  rfx scale move, ", label, ": ",
        z isa Real ? round(z; sigdigits = 3) : z
    )
    return nothing
end

# ─── The moves, with the perturbations of the controls ──────────────────────

# The package's parameter functions, perturbed for a control: `:no_haar`
# (the left-Haar factor 1/kappa omitted: eta + 1/2, shape + 1/2), `:wrong_G`
# (R-1 without the working parameter's own factor kappa: eta - 1/2),
# `:xi_norm` (R-2 without the normalizers of xi's prior: shape - G/2) and
# `:v_as_one` (the working variance taken as 1).
function sm_held(perturb)
    return function (a, S, s, v, G)
        eta, ga, gb = BART._rfx_scale_held_parameters(a, S, s, v, G)
        perturb === :no_haar && (eta += 0.5)
        perturb === :wrong_G && (eta -= 0.5)
        perturb === :v_as_one && (gb = a * a / 2)
        return (eta, ga, gb)
    end
end
function sm_with_variance(perturb, G)
    return function (a, s, v, a_s, b_s)
        shape, rate = BART._rfx_scale_variance_parameters(a, s, v, a_s, b_s)
        perturb === :no_haar && (shape += 0.5)
        perturb === :xi_norm && (shape -= G / 2)
        perturb === :v_as_one && (rate = a * a / 2 + b_s / s)
        return (shape, rate)
    end
end

# The move: the package's own (`perturb = :none`), or the same update fed a
# perturbed conditional (a control).
function sm_move!(rng, st, variant; perturb = :none)
    perturb === :none && return BART._rfx_scale_move!(rng, st, variant)
    return BART._rfx_scale_move!(
        rng, st, variant; held = sm_held(perturb),
        with_variance = sm_with_variance(perturb, size(st.xi, 2))
    )
end

sm_state(group, basis, G; v, shape, scale, scale_move = :none) =
    BART._RandomEffectsState(
    group, basis, G; working_variance = v, shape, scale,
    scale_move
)

sm_snapshot(st) = (copy(st.alpha), copy(st.xi), copy(st.s))

# E[log alpha^2] for alpha ~ N(0, v) and E[log s] for s ~ InvGamma(a_s, b_s).
sm_mean_log_alpha2(v) = log(v) + BART.digamma(0.5) + log(2.0)
sm_mean_log_s(a_s, b_s) = log(b_s) - BART.digamma(a_s)

# ─── Item 2 helpers: iid prior invariance ───────────────────────────────────

# iid prior draws written here: alpha ~ N(0, v), s = b_s / Gamma(a_s, 1)
# (a_s an integer: a sum of a_s standard exponentials), xi_g | s ~ N(0, s).
function sm_prior_draw!(rng, st)
    v, a_s, b_s = st.working_variance, st.shape, st.scale
    for j in eachindex(st.alpha)
        st.alpha[j] = sqrt(v) * randn(rng)
        st.s[j] = b_s / sum(randexp(rng) for _ in 1:Int(a_s))
        for g in axes(st.xi, 2)
            st.xi[j, g] = sqrt(st.s[j]) * randn(rng)
        end
    end
    return st
end

# The statistics of review note 3, per column, and their prior values; the
# alpha^2 s statistic only where s has a finite variance (a_s > 2).
function sm_iid_stats(st)
    v, a_s, b_s = st.working_variance, st.shape, st.scale
    G = size(st.xi, 2)
    out = Float64[]
    for j in eachindex(st.alpha)
        a2, s = st.alpha[j]^2, st.s[j]
        S = sum(abs2, view(st.xi, j, :))
        la, ls = log(a2), log(s)
        append!(
            out, [
                a2 / v, la, la^2, b_s / (a_s * s), ls, ls^2, S / (G * s),
                (S / (G * s))^2, la + ls, a2 * b_s / (v * a_s * s),
            ]
        )
        a_s > 2 && push!(out, a2 * s * (a_s - 1) / (v * b_s))
        append!(out, [a2 * S / (G * v * s), log(abs(st.alpha[j])) * ls])
    end
    return out
end
function sm_iid_exact(st)
    v, a_s, b_s = st.working_variance, st.shape, st.scale
    G = size(st.xi, 2)
    m_a, m_s = sm_mean_log_alpha2(v), sm_mean_log_s(a_s, b_s)
    out = Float64[]
    for _ in eachindex(st.alpha)
        append!(
            out, [
                1.0, m_a, BART.trigamma(0.5) + m_a^2, 1.0, m_s,
                BART.trigamma(a_s) + m_s^2, 1.0, 1 + 2 / G, m_a + m_s, 1.0,
            ]
        )
        a_s > 2 && push!(out, 1.0)
        append!(out, [1.0, m_a * m_s / 2])
    end
    return out
end

# N iid prior draws, one move each: the worst |z| (iid standard errors) and
# whether every standard error is within its bound.
function sm_iid(
        G, k, variant; v = 0.7, a_s = 3.0, b_s = 1.3, perturb = :none, seed,
        N = 1_000_000
    )
    st = sm_state(repeat(1:G, 2), ones(2G, k), G; v, shape = a_s, scale = b_s)
    rng = StableRNG(seed)
    exact = sm_iid_exact(st)
    total = zeros(length(exact))
    squares = zeros(length(exact))
    for _ in 1:N
        sm_prior_draw!(rng, st)
        sm_move!(rng, st, variant; perturb)
        x = sm_iid_stats(st)
        total .+= x
        squares .+= x .^ 2
    end
    m = total ./ N
    se = sqrt.(max.(squares ./ N .- m .^ 2, 0.0) ./ N)
    z = abs.(m .- exact) ./ se
    return maximum(z), all(se .<= 0.05 .* max.(1.0, abs.(exact)))
end

# ─── Item 4 helpers: Geweke ─────────────────────────────────────────────────

# The statistics of a random-effects chain with a constant-leaf
# `BARTSampler` (or a `BasisSampler`), recorded after the sweep: the noise
# precision's moments, per tree the mean prior energy of its leaves, the
# level pivot; per random-effects column alpha^2/v, 1/s, the mean of
# xi^2/s, the pivot of xi's mean and its cross with the level (constant
# leaves), log alpha^2, log s, their product and alpha^2/(v s); the leaf
# variance's precision moments when sampled; then the standardized squared
# residuals of the response the sweep saw (data-coupled).
function sm_stats(s, st, effects, ystar, lambda; probit = false, sampled = false)
    out = Float64[]
    sig2 = probit ? 1.0 : Float64(s.sigma2)
    probit || append!(out, [1 / sig2, 1 / sig2^2])
    w, h, level, Sinv = BART._rfx_forest_level(s)
    p = length(level)
    for (t, state) in enumerate(s.trees)
        ls = collect(BART.leaves(state.tree))
        push!(
            out, sum(dot(rl_leaf(s, t, l), Sinv * rl_leaf(s, t, l)) for l in ls) /
                (p * length(ls))
        )
    end
    push!(out, dot(level, Sinv * level) / (h * p))
    G = size(st.xi, 2)
    v = st.working_variance
    for j in axes(st.xi, 1)
        a2, sj = st.alpha[j]^2, st.s[j]
        xb = mean(view(st.xi, j, :))
        append!(out, [a2 / v, 1 / sj, mean(abs2, view(st.xi, j, :)) / sj, xb^2 / (sj / G)])
        p == 1 && push!(out, level[1] * xb * sqrt(Sinv[1, 1] / (h * sj / G)))
        la, ls = log(a2), log(sj)
        append!(out, [la, ls, la * ls, a2 / (v * sj)])
    end
    sampled && append!(out, [Sinv[1, 1], Sinv[1, 1]^2])
    f = rl_forest(s, [rl_leaf(s, t, l) for (t, l) in rl_blocks(s)])
    append!(out, lambda .* (ystar .- f .- effects) .^ 2 ./ sig2)
    return out
end

function sm_exact(s, st; probit = false, sampled = false)
    out = Float64[]
    a_s, b_s, v = st.shape, st.scale, st.working_variance
    probit || append!(out, ls_precision_moments(s.model.nu / 2, s.model.nu * s.model.lambda / 2))
    p = size(rl_basis(s), 2)
    append!(out, ones(length(s.trees) + 1))
    m_a, m_s = sm_mean_log_alpha2(v), sm_mean_log_s(a_s, b_s)
    for _ in axes(st.xi, 1)
        append!(out, [1.0, a_s / b_s, 1.0, 1.0])
        p == 1 && push!(out, 0.0)
        append!(out, [m_a, m_s, m_a * m_s, a_s / b_s])
    end
    sampled && append!(
        out, ls_precision_moments(
            s.model.leaf_variance_shape,
            s.model.leaf_variance_scale
        )
    )
    append!(out, ones(length(st.group)))
    return out
end

# A `bart_random_effects` configuration on the six-row problem of
# test_rfx_level_translation.jl at working variance 0.3. Correct runs use
# the package's sweep with the switch at `variant`; a control (`perturb`)
# builds the chain with the switch at `:none` and writes the sweep out with
# the perturbed move at the move's site (the end of the block).
function sm_rfx_make(W; seed, variant, perturb = :none, weights = nothing)
    return function ()
        prep = BART._rfx_prepare(
            RL_X, RL_Y, RL_G; basis = W, ntrees = 2, max_depth = 2,
            weights, rfx_shape = 2.0, working_variance = SM_V, seed,
            _rfx_scale_move = perturb === :none ? variant : :none
        )
        ch = BART._rfx_new_chain(prep, 1)
        s, st = ch.sampler, ch.st
        @test ch.ridge !== nothing
        omega = weights === nothing ? ones(6) : Float64.(weights)
        transform = s.data.transform
        ystar = zeros(6)
        rng = StableRNG(seed + 1)
        function sweep!()
            if perturb === :none
                BART._rfx_sweep!(ch)
                return nothing
            end
            BART.sample!(s, 1)
            for i in 1:6
                ch.partial[i] = s.residual[i] + ch.effects[i]
            end
            BART._rfx_update!(s.rng, st, ch.partial, Float64(s.sigma2))
            sm_move!(s.rng, st, variant; perturb)
            BART._rfx_effects!(ch.effects, st)
            BART._rfx_level_translate!(s, st, ch.effects, ch.partial, ch.ridge)
            BART.set_offset!(s, ch.effects .* ch.scale)
            return nothing
        end
        function regenerate!()
            f = rl_forest(s, [rl_leaf(s, t, l) for (t, l) in rl_blocks(s)])
            v = Float64(s.sigma2)
            for i in 1:6
                ystar[i] = f[i] + ch.effects[i] + sqrt(v / omega[i]) * randn(rng)
            end
            BART.set_response!(s, Float64(transform.offset) .+ Float64(transform.scale) .* ystar)
            return nothing
        end
        stats() = sm_stats(s, st, ch.effects, ystar, omega)
        return (; sweep!, stats, regenerate!, exact = sm_exact(s, st))
    end
end

# A composite configuration on the six-row problem (probit, or a leaf basis)
# at working variance 0.3, the package's sweep with the move.
function sm_composite_make(; seed, probit = false, kw...)
    return function ()
        opts = merge(
            (
                groups = RL_G, ntrees = 2, max_depth = 2, rfx_shape = 2.0,
                working_variance = SM_V, seed = seed,
                cutpoints = [[0.5, 1.5, 2.5, 3.5, 4.5]],
            ), (; kw...)
        )
        y = probit ? Int.(RL_Y .> 0) : RL_Y
        probit && (opts = merge(opts, (outcome = ProbitOutcome(; offset = 0.1),)))
        prep = BART._composite_prepare(RL_X, y, 1; opts...)
        @test prep.spec.ridge !== nothing && prep.spec.rfx_scale_move === :composed
        ch = BART._CompositeChain(prep.spec, prep.first)
        s, st = ch.mean, ch.rfx
        ystar = zeros(6)
        rng = StableRNG(seed + 1)
        offsets = zeros(6)
        function sweep!()
            offsets .= ch.effects
            BART._composite_sweep!(ch)
            probit && (ystar .= Float64.(s.target) .+ offsets)
            return nothing
        end
        function regenerate!()
            f = rl_forest(s, [rl_leaf(s, t, l) for (t, l) in rl_blocks(s)])
            if probit
                BART.set_response!(
                    s, [
                        Int(0.1 + f[i] + ch.effects[i] + randn(rng) > 0)
                            for i in 1:6
                    ]
                )
            elseif s isa BasisSampler
                v = s.sigma2
                for i in 1:6
                    s.residual[i] = sqrt(v) * randn(rng)
                    ystar[i] = s.residual[i] + ch.effects[i] + f[i]
                end
            else
                v = Float64(s.sigma2)
                for i in 1:6
                    ystar[i] = f[i] + ch.effects[i] + sqrt(v) * randn(rng)
                end
                tr = s.data.transform
                BART.set_response!(s, Float64(tr.offset) .+ Float64(tr.scale) .* ystar)
            end
            return nothing
        end
        stats() = sm_stats(s, st, ch.effects, ystar, ones(6); probit)
        return (; sweep!, stats, regenerate!, exact = sm_exact(s, st; probit))
    end
end

# A bcf configuration with groups (the lm_geweke_make chain of
# test_bcf_level_scale_moves.jl) at working variance 0.3: its statistics with
# alpha^2's prior value moved to v, then per random-effects column log
# alpha^2, log s, their product and alpha^2/(v s), and the standardized
# squared residuals, recorded before the redraw.
function sm_bcf_make(; seed, kw...)
    inner = lm_geweke_make(; seed, working_variance = SM_V, kw...)
    return function ()
        cfg = inner()
        ch = cfg.ch
        st = ch.rfx
        @test st !== nothing && st.scale_move === :composed
        k = size(st.xi, 1)
        # The random-effects block of lm_geweke_make's statistics: per column
        # (alpha^2, 1/s, mean xi^2/s) with prior values (1, 2, 1) at v = 1;
        # it starts after the indicators, the noise moments, the intercept's
        # pair, the three treatment trees, the prognostic trees and the level.
        icpt = !isempty(ch.tau0)
        start = cfg.nprob + 2 + (icpt ? 2 : 0) + 3 + length(ch.mu.trees) + 1
        exact = copy(cfg.exact)
        for j in 1:k
            i = start + 3 * (j - 1) + 1
            @test exact[i:(i + 2)] == [1.0, 2.0, 1.0]
            exact[i] = SM_V
        end
        m_a, m_s = sm_mean_log_alpha2(SM_V), sm_mean_log_s(st.shape, st.scale)
        for _ in 1:k
            append!(exact, [m_a, m_s, m_a * m_s, st.shape / st.scale])
        end
        append!(exact, ones(6))
        sweep!() = (BART._bcf_sweep!(ch); nothing)
        function stats()
            out = cfg.stats()
            for j in 1:k
                a2, sj = st.alpha[j]^2, st.s[j]
                append!(
                    out, [
                        log(a2), log(sj), log(a2) * log(sj),
                        a2 / (st.working_variance * sj),
                    ]
                )
            end
            v = Float64(ch.mu.sigma2)
            resid = ch.ystar .- lm_mu_trees(ch) .- lm_term(ch, ch.tau0) .- lm_effects(ch)
            return vcat(out, lm_lambda(ch) .* resid .^ 2 ./ v)
        end
        return (; sweep!, stats, cfg.regenerate!, exact, nprob = cfg.nprob)
    end
end

# A Geweke run: statistics recorded after the sweep and before the redraw.
function sm_geweke(make; len = 5_000, burn = 2_000)
    cfg = make()
    cfg.regenerate!()
    step!() = (cfg.sweep!(); s = cfg.stats(); cfg.regenerate!(); s)
    for _ in 1:burn
        step!()
    end
    estimate, mcse = ls_batch_means(step!, length(cfg.exact); len = len)
    return ls_worst(
        estimate, mcse, cfg.exact, 0.05 .* max.(1.0, abs.(cfg.exact));
        nprob = hasproperty(cfg, :nprob) ? cfg.nprob : 0
    )
end

function sm_assert_correct(label, run)
    z, bounded = run()
    sm_report("Geweke $label", z)
    @test z < SM_Z
    @test bounded
    return z
end
function sm_assert_control(label, run)
    z = try
        first(run())
    catch err
        err isa BART.NumericalStateError || rethrow()
        Inf
    end
    sm_report("Geweke $label (control)", z)
    @test z > 3 * SM_Z
    return z
end

# ─── Item 5 helpers: pivots ─────────────────────────────────────────────────

# P(log x <= 0) under the log-GIG density exp(eta u - a e^(-u) - b e^u), by
# the trapezoidal rule on a grid of u around the mode.
function sm_gig_cdf_at_one(eta, a, b)
    h(u) = eta * u - a * exp(-u) - b * exp(u)
    root = sqrt(eta^2 + 4a * b)
    m = eta >= 0 ? log((eta + root) / (2b)) : log(2a / (root - eta))
    sd = 1 / sqrt(a * exp(-m) + b * exp(m))
    lo, hi = m - 40sd, m + 40sd
    0.0 <= lo && return 0.0
    0.0 >= hi && return 1.0
    grid = range(lo, hi; length = 20_001)
    hm = h(m)
    f = exp.(h.(grid) .- hm)
    du = step(grid)
    total = du * (sum(f) - (f[1] + f[end]) / 2)
    k = searchsortedlast(grid, 0.0)
    below = du * (sum(view(f, 1:k)) - (f[1] + f[k]) / 2) +
        (0.0 - grid[k]) * (f[k] + exp(h(0.0) - hm)) / 2
    return below / total
end

# The PITs F(1) of R-1's and R-2's conditionals of x at the current state's
# column 1, under the package's parameters and under the Haar-omitted ones.
function sm_pits(st)
    a, s, v = st.alpha[1], st.s[1], st.working_variance
    G = size(st.xi, 2)
    S = sum(abs2, view(st.xi, 1, :))
    out = Float64[]
    for perturb in (:none, :no_haar)
        eta, ga, gb = sm_held(perturb)(a, S, s, v, G)
        shape, rate = sm_with_variance(perturb, G)(a, s, v, st.shape, st.scale)
        append!(out, [sm_gig_cdf_at_one(eta, ga, gb), BART.gamma_inc(shape, rate)[1]])
    end
    return out
end

# Chains of `bart_random_effects` on the diagnostic's generator (lm_simulate:
# n rows, five covariates and the treatment as predictors, intercepts
# N(0, 0.5^2), noise sd 1), each sweep written out with the composed move
# and the PITs taken after the variance draw and before the move.
function sm_pivot_run(G; nchains = 4, nburn = 500, nsave, seed = 77, ntrees = 50)
    data = lm_simulate(400, G)
    prep = BART._rfx_prepare(
        hcat(data.X, data.z), data.y, data.g; ntrees, nchains, seed,
        _rfx_scale_move = :none
    )
    parts = BART._run_chains(nchains) do c
        ch = BART._rfx_new_chain(prep, c)
        s, st = ch.sampler, ch.st
        out = zeros(nsave, 4)
        for it in 1:(nburn + nsave)
            BART.sample!(s, 1)
            for i in eachindex(ch.partial)
                ch.partial[i] = s.residual[i] + ch.effects[i]
            end
            BART._rfx_update!(s.rng, st, ch.partial, Float64(s.sigma2))
            it > nburn && (out[it - nburn, :] .= sm_pits(st))
            BART._rfx_scale_move!(s.rng, st, :composed)
            BART._rfx_effects!(ch.effects, st)
            ch.ridge === nothing ||
                BART._rfx_level_translate!(s, st, ch.effects, ch.partial, ch.ridge)
            BART.set_offset!(s, ch.effects .* ch.scale)
        end
        out
    end
    return parts
end

# Mean and second moment of a PIT column over the chains: z against 1/2 and
# 1/3 with the SE from the bulk ESS, and the SEs.
function sm_pit_z(parts, col)
    y = reduce(hcat, [p[:, col] for p in parts])
    z = Float64[]
    se = Float64[]
    for (f, exact) in ((identity, 0.5), (x -> x^2, 1 / 3))
        x = f.(y)
        e = ess(reshape(x, size(x, 1), size(x, 2), 1); kind = :bulk)[1]
        push!(se, std(x) / sqrt(e))
        push!(z, abs(mean(x) - exact) / se[end])
    end
    return z, se
end

# ─── Item 6 helpers ─────────────────────────────────────────────────────────

# The composed move in one pass (each column applied right after its draws),
# written from the note's section 2.5 for the stream comparison.
function sm_one_pass!(rng, st)
    k, G = size(st.xi)
    v = st.working_variance
    for j in 1:k
        a, s = st.alpha[j], st.s[j]
        S = sum(abs2, view(st.xi, j, :))
        u = BART._rand_log_gig(rng, (1 - G) / 2, S / (2s), a^2 / (2v))
        x1 = exp(u)
        st.alpha[j] *= sqrt(x1)
        view(st.xi, j, :) ./= sqrt(x1)
        a = st.alpha[j]
        x2 = BART._rand_gamma(rng, st.shape + 0.5) / (a^2 / (2v) + st.scale / s)
        st.alpha[j] *= sqrt(x2)
        view(st.xi, j, :) ./= sqrt(x2)
        st.s[j] /= x2
    end
    return st
end

# ─── Item 7 helpers ─────────────────────────────────────────────────────────

# Main's three conditionals of the block, written out: every xi_g, then
# alpha jointly, then each s_c, drawing as `_rfx_draw_normal!` and the
# inverse-gamma draw do.
function sm_main_update!(rng, st, r, sigma2)
    k = length(st.alpha)
    for g in axes(st.xi, 2)
        m, V = BART._rfx_group_conditional(st, r, sigma2, g)
        L = cholesky(Symmetric(V)).L
        z = randn(rng, k)
        st.xi[:, g] .= m .+ L * z
    end
    m, V = BART._rfx_working_conditional(st, r, sigma2)
    L = cholesky(Symmetric(V)).L
    z = randn(rng, k)
    st.alpha .= m .+ L * z
    for c in eachindex(st.s)
        shape, scale = BART._rfx_variance_parameters(st, c)
        st.s[c] = scale / BART._rand_gamma(rng, shape)
    end
    return st
end

# ─── The tests ───────────────────────────────────────────────────────────────

@testset "the scale move of the random effects' working parameter (fit format 16)" begin
    @testset "1. closed forms along each orbit" begin
        lognorm(x, var) = -0.5 * log(2pi * var) - x^2 / (2var)
        loginvgamma(x, a, b) = a * log(b) - BART.loggamma(a) - (a + 1) * log(x) - b / x
        kappas = (0.3, 0.7, 1.0, 1.9, 4.2)
        v, a_s, b_s = 0.7, 2.0, 1.3
        rng = StableRNG(101)
        worst = 0.0
        control = Inf
        for G in (3, 5, 50), alpha in (0.7, -1.3)
            xi = 0.8 .* randn(rng, G)
            s = 0.4 + rand(rng)
            S = sum(abs2, xi)
            eta, a, b = BART._rfx_scale_held_parameters(alpha, S, s, v, G)
            shape, rate = BART._rfx_scale_variance_parameters(alpha, s, v, a_s, b_s)
            @test eta == (1 - G) / 2 && a ≈ S / (2s) && b ≈ alpha^2 / (2v)
            @test shape == a_s + 0.5 && rate ≈ alpha^2 / (2v) + b_s / s
            orbit1, orbit2, prop1, prop2 = Float64[], Float64[], Float64[], Float64[]
            for kappa in kappas
                x = kappa^2
                # R-1: s held; the Jacobian kappa^(1-G) and the Haar 1/kappa.
                push!(
                    orbit1, lognorm(kappa * alpha, v) + sum(lognorm(t / kappa, s) for t in xi) +
                        loginvgamma(s, a_s, b_s) + (1 - G) * log(kappa) - log(kappa)
                )
                # x ~ GIG(eta, 2a, 2b): density x^(eta-1) exp(-a/x - b x); x = kappa^2.
                push!(prop1, (eta - 1) * log(x) - a / x - b * x + log(2kappa))
                # R-2: s scaled too; the Jacobian kappa^(-1-G).
                push!(
                    orbit2, lognorm(kappa * alpha, v) +
                        sum(lognorm(t / kappa, s / kappa^2) for t in xi) +
                        loginvgamma(s / kappa^2, a_s, b_s) + (-1 - G) * log(kappa) -
                        log(kappa)
                )
                push!(prop2, (shape - 1) * log(x) - rate * x + log(2kappa))
            end
            for (orbit, prop) in ((orbit1, prop1), (orbit2, prop2))
                d = orbit .- prop
                spread = (maximum(d) - minimum(d)) / max(1.0, maximum(abs, orbit))
                worst = max(worst, spread)
                @test spread <= 1.0e-11
                # Control: the Haar factor omitted (log kappa added back).
                dc = d .+ log.(collect(kappas))
                control = min(control, maximum(dc) - minimum(dc))
            end
        end
        sm_report("closed forms, worst relative spread", worst)
        sm_report("closed forms, Haar omitted (control), smallest spread", control)
        @test control > 1
    end

    @testset "2. iid prior invariance through _rfx_scale_move!" begin
        seed = Ref(200)
        next() = (seed[] += 1)
        for G in (3, 20), variant in (:held, :with_variance, :composed)
            z, bounded = sm_iid(G, 1, variant; seed = next())
            sm_report("iid G = $G, k = 1, $variant", z)
            @test z < SM_Z
            @test bounded
        end
        z, bounded = sm_iid(5, 2, :composed; seed = next())
        sm_report("iid G = 5, k = 2, composed", z)
        @test z < SM_Z && bounded
        for variant in (:held, :with_variance, :composed)
            z, bounded = sm_iid(5, 1, variant; v = 1.0, a_s = 1.0, b_s = 1.0, seed = next())
            sm_report("iid default priors, G = 5, $variant", z)
            @test z < SM_Z
            @test bounded
        end
        # Controls: the same update fed perturbed conditionals, at v = 0.7.
        controls = [
            (:held, :no_haar), (:held, :wrong_G), (:held, :v_as_one),
            (:with_variance, :no_haar), (:with_variance, :v_as_one),
            (:composed, :no_haar), (:composed, :v_as_one),
        ]
        for G in (3, 20), (variant, perturb) in controls
            z, _ = sm_iid(G, 1, variant; perturb, seed = next())
            sm_report("iid G = $G, $variant, $perturb (control)", z)
            @test z > 3 * SM_Z
        end
        # R-2 without xi's normalizers (shape - G/2) is a proper gamma at G = 3.
        z, _ = sm_iid(3, 1, :with_variance; perturb = :xi_norm, seed = next())
        sm_report("iid G = 3, with_variance, xi_norm (control)", z)
        @test z > 3 * SM_Z
    end

    @testset "4. Geweke at working variance 0.3 (statistics before the redraw)" begin
        W1 = ones(6, 1)
        sm_assert_correct(
            "(a0) [1], :none",
            () -> sm_geweke(sm_rfx_make(W1; seed = 311, variant = :none))
        )
        sm_assert_correct(
            "(a1) [1], :held",
            () -> sm_geweke(sm_rfx_make(W1; seed = 313, variant = :held))
        )
        sm_assert_correct(
            "(a2) [1], :with_variance",
            () -> sm_geweke(sm_rfx_make(W1; seed = 317, variant = :with_variance))
        )
        sm_assert_correct(
            "(a3) [1], :composed",
            () -> sm_geweke(sm_rfx_make(W1; seed = 319, variant = :composed))
        )
        sm_assert_correct(
            "(b3) [1-z z], :composed",
            () -> sm_geweke(sm_rfx_make(RL_OMZ_Z; seed = 323, variant = :composed))
        )
        sm_assert_correct(
            "(c3) [1], weights, :composed",
            () -> sm_geweke(sm_rfx_make(W1; seed = 329, variant = :composed, weights = RL_W))
        )
        sm_assert_correct(
            "composite, leaf basis [1 v], [1-z z], :composed",
            () -> sm_geweke(
                sm_composite_make(;
                    seed = 331, basis = hcat(ones(6), RL_V),
                    rfx_basis = RL_OMZ_Z
                )
            )
        )
        sm_assert_correct(
            "composite, probit, [1], :composed",
            () -> sm_geweke(sm_composite_make(; seed = 337, probit = true))
        )
        sm_assert_correct(
            "bcf, groups [1], adaptive coding, :composed",
            () -> sm_geweke(sm_bcf_make(; seed = 347, ntrees_mu = 1, adaptive_coding = true))
        )
        # Controls on the runs above.
        for perturb in (:no_haar, :v_as_one)
            sm_assert_control(
                "(a3) [1], :composed, $perturb",
                () -> sm_geweke(sm_rfx_make(W1; seed = 319, variant = :composed, perturb))
            )
        end
        for perturb in (:no_haar, :wrong_G, :v_as_one)
            sm_assert_control(
                "(a1) [1], :held, $perturb",
                () -> sm_geweke(sm_rfx_make(W1; seed = 313, variant = :held, perturb))
            )
        end
        for perturb in (:no_haar, :xi_norm, :v_as_one)
            sm_assert_control(
                "(a2) [1], :with_variance, $perturb",
                () -> sm_geweke(sm_rfx_make(W1; seed = 317, variant = :with_variance, perturb))
            )
        end
    end

    @testset "5. pivots on the diagnostic's generator" begin
        for (G, nsave) in ((5, 2_000), (50, 10_000))
            parts = sm_pivot_run(G; nsave)
            for (col, name) in ((1, "R-1"), (2, "R-2"))
                z, se = sm_pit_z(parts, col)
                sm_report("pivot G = $G, $name, |z| (mean, second moment)", maximum(z))
                @test maximum(z) < SM_Z
                @test all(se .<= 0.01)
            end
            for (col, name) in ((3, "R-1"), (4, "R-2"))
                z, _ = sm_pit_z(parts, col)
                sm_report(
                    "pivot G = $G, $name Haar omitted (control), |z| (mean, second)",
                    join(round.(z; sigdigits = 3), ", ")
                )
                @test maximum(z) > 3 * SM_Z
            end
        end
    end

    @testset "6. bookkeeping and the two-phase refusals" begin
        rng = StableRNG(601)
        G, n = 4, 12
        group = repeat(1:G, 3)
        B = hcat(ones(n), randn(rng, n))
        for variant in (:held, :with_variance, :composed)
            st = sm_state(group, B, G; v = 0.7, shape = 2.0, scale = 1.3)
            st.alpha .= [0.8, -1.4]
            st.xi .= randn(rng, 2, G)
            st.s .= [0.6, 1.7]
            before = BART._rfx_effects!(zeros(n), st)
            for _ in 1:50
                sm_move!(rng, st, variant)
                after = BART._rfx_effects!(zeros(n), st)
                @test maximum(abs, after .- before) <= 1.0e-14 * maximum(abs, before)
            end
        end
        # The sampler's residual check over 300 sweeps of each variant.
        for variant in (:none, :held, :with_variance, :composed)
            prep = BART._rfx_prepare(
                RL_X, RL_Y, RL_G; basis = RL_OMZ_Z, ntrees = 3,
                rfx_shape = 2.0, seed = 607, _rfx_scale_move = variant
            )
            ch = BART._rfx_new_chain(prep, 1)
            @test ch.st.scale_move === variant
            for _ in 1:300
                BART._rfx_sweep!(ch)
            end
            @test ch.effects ≈ BART._rfx_effects!(zeros(6), ch.st) rtol = 1.0e-12
        end
        # Refusals with k = 2: each raises NumericalStateError and leaves the
        # whole state unchanged, both columns included.
        function fresh()
            st = sm_state(group, B, G; v = 0.7, shape = 2.0, scale = 1.3)
            st.alpha .= [0.8, -1.4]
            st.xi .= [0.3 -0.7 1.1 0.2; -0.5 0.9 0.4 -1.2]
            st.s .= [0.6, 1.7]
            return st
        end
        for (inject!, variants) in (
                (st -> st.alpha[2] = 0.0, (:held, :composed)),
                (st -> st.xi[2, :] .= 0.0, (:held, :composed)),
                (st -> st.s[2] = 1.0e-320, (:with_variance, :composed)),
            )
            for variant in variants
                st = fresh()
                inject!(st)
                saved = sm_snapshot(st)
                @test_throws BART.NumericalStateError sm_move!(StableRNG(611), st, variant)
                @test sm_snapshot(st) == saved
            end
        end
        msg = try
            sm_move!(StableRNG(1), (st = fresh(); st.alpha[2] = 0.0; st), :composed)
            ""
        catch err
            sprint(showerror, err)
        end
        @test occursin("alpha[2]", msg)
        msg = try
            sm_move!(StableRNG(1), (st = fresh(); st.xi[2, :] .= 0.0; st), :held)
            ""
        catch err
            sprint(showerror, err)
        end
        @test occursin("xi[2, :]", msg)
        # R-2 alone at alpha_j = 0 is defined: alpha stays 0.
        st = fresh()
        st.alpha[2] = 0.0
        sm_move!(StableRNG(613), st, :with_variance)
        @test st.alpha[2] == 0.0 && all(isfinite, st.xi) && all(>(0), st.s)
        @test st.s != fresh().s
        # The two-phase move consumes the variates of a one-pass copy.
        a, b = fresh(), fresh()
        ra, rb = StableRNG(617), StableRNG(617)
        for _ in 1:1_000
            BART._rfx_scale_move!(ra, a, :composed)
            sm_one_pass!(rb, b)
        end
        @test rand(ra) == rand(rb)
        @test a.alpha ≈ b.alpha rtol = 1.0e-12
        @test a.xi ≈ b.xi rtol = 1.0e-12
        @test a.s ≈ b.s rtol = 1.0e-12
        # The state's kernel is required and checked.
        @test_throws UndefKeywordError BART._RandomEffectsState(
            group, B, G;
            working_variance = 1.0, shape = 1.0, scale = 1.0
        )
        @test_throws ArgumentError sm_state(
            group, B, G; v = 1.0, shape = 1.0, scale = 1.0,
            scale_move = :both
        )
        @test_throws ArgumentError BART._rfx_scale_move!(rng, fresh(), :both)
    end

    @testset "7. bit for bit" begin
        # :none is main's block, draw for draw, against the copy written here.
        for k in (1, 2)
            rng = StableRNG(700 + k)
            G, n = 3, 15
            group = repeat(1:G, 5)
            B = k == 1 ? ones(n, 1) : hcat(ones(n), randn(rng, n))
            st = sm_state(group, B, G; v = 0.7, shape = 2.0, scale = 1.3)
            copy_st = sm_state(group, B, G; v = 0.7, shape = 2.0, scale = 1.3)
            ra, rb = StableRNG(710 + k), StableRNG(710 + k)
            for sweep in 1:20
                r = randn(rng, n)
                sigma2 = 0.3 + rand(rng)
                BART._rfx_update!(ra, st, r, sigma2)
                sm_main_update!(rb, copy_st, r, sigma2)
            end
            @test sm_snapshot(st) == sm_snapshot(copy_st)
            @test rand(ra) == rand(rb)
        end
        # The composed sweep written out (as the controls of item 4 and the
        # pivots of item 5 do) is the package's sweep, draw for draw.
        prep = BART._rfx_prepare(
            RL_X, RL_Y, RL_G; basis = RL_OMZ_Z, ntrees = 3,
            rfx_shape = 2.0, working_variance = SM_V, seed = 721
        )
        @test prep.scale_move === :composed
        ch = BART._rfx_new_chain(prep, 1)
        off = BART._rfx_prepare(
            RL_X, RL_Y, RL_G; basis = RL_OMZ_Z, ntrees = 3,
            rfx_shape = 2.0, working_variance = SM_V, seed = 721, _rfx_scale_move = :none
        )
        by_hand = BART._rfx_new_chain(off, 1)
        for _ in 1:50
            BART._rfx_sweep!(ch)
            s, st = by_hand.sampler, by_hand.st
            BART.sample!(s, 1)
            for i in 1:6
                by_hand.partial[i] = s.residual[i] + by_hand.effects[i]
            end
            BART._rfx_update!(s.rng, st, by_hand.partial, Float64(s.sigma2))
            sm_move!(s.rng, st, :composed)
            BART._rfx_effects!(by_hand.effects, st)
            BART._rfx_level_translate!(s, st, by_hand.effects, by_hand.partial, by_hand.ridge)
            BART.set_offset!(s, by_hand.effects .* by_hand.scale)
        end
        @test sm_snapshot(ch.st) == sm_snapshot(by_hand.st)
        @test ch.sampler.sigma2 == by_hand.sampler.sigma2
        # The switch changes the draws of a fit.
        X = reshape(collect(0.0:0.05:1.95), 40, 1)
        g = repeat([1, 2, 3, 4], 10)
        y = vec(X) .+ [-1.0, -0.2, 0.3, 1.1][g]
        p1 = BART._rfx_prepare(
            X, y, g; ntrees = 3, nsave = 5, nburn = 5, seed = 731,
            _rfx_scale_move = :none, _rfx_level_rule = :none
        )
        f1 = BART._rfx_assemble(p1, [BART._rfx_run_chain(p1, 1)])
        p2 = BART._rfx_prepare(
            X, y, g; ntrees = 3, nsave = 5, nburn = 5, seed = 731,
            _rfx_level_rule = :none
        )
        f2 = BART._rfx_assemble(p2, [BART._rfx_run_chain(p2, 1)])
        @test f1.rfx_scale_move === :none && f2.rfx_scale_move === :composed
        @test f1.sigma != f2.sigma
    end

    @testset "8. fit format 16" begin
        Xs = reshape(collect(0.0:0.05:1.95), 40, 1)
        gs = repeat([1, 2, 3, 4], 10)
        zs = Float64.(repeat([0, 1], 20))
        ys = vec(Xs) .+ [-1.0, -0.2, 0.3, 1.1][gs] .+ 0.3 .* zs
        small = (ntrees = 3, nsave = 4, nburn = 3, seed = 819)
        roundtrip(fit) = load_fit(seekstart((io = IOBuffer(); save_fit(io, fit); io)))
        doc(fit) = BART._fit_document(fit)
        same(a, b) = isequal(doc(a)["fit"], doc(b)["fit"])
        bk = (
            propensity = nothing, ntrees_mu = 3, ntrees_tau = 2, nsave = 4, nburn = 3,
            seed = 829,
        )
        rfx = bart_random_effects(Xs, ys, gs; small...)
        cmp = bart_composite(Xs, ys; groups = gs, small...)
        cmp0 = bart_composite(Xs, ys; small...)
        bcf1 = bcf(Xs, zs, ys; bk..., groups = gs)
        bcf0 = bcf(Xs, zs, ys; bk...)
        @test rfx.rfx_scale_move === cmp.rfx_scale_move === bcf1.rfx_scale_move === :composed
        @test cmp0.rfx_scale_move === bcf0.rfx_scale_move === :none
        for fit in (rfx, cmp, cmp0, bcf1, bcf0)
            @test same(roundtrip(fit), fit)
            @test doc(fit)["version"] == 16 == BART._FIT_FORMAT_VERSION
        end
        # Fits from the internal switch, with each value.
        for value in (:held, :with_variance, :none)
            prep = BART._rfx_prepare(Xs, ys, gs; small..., _rfx_scale_move = value)
            fit = BART._rfx_assemble(prep, [BART._rfx_run_chain(prep, 1)])
            @test fit.rfx_scale_move === value && same(roundtrip(fit), fit)
            prep = BART._composite_prepare(
                Xs, ys, 1; groups = gs, ntrees = 3, seed = 819,
                _rfx_scale_move = value
            )
            fit = BART._composite_run(prep, 4, 3, 1, 1)
            @test fit.rfx_scale_move === value && same(roundtrip(fit), fit)
            fit = lm_fit(Xs, zs, ys; bk..., groups = gs, _rfx_scale_move = value)
            @test fit.rfx_scale_move === value && same(roundtrip(fit), fit)
        end
        # Without groups the switch's value is not recorded.
        prep = BART._composite_prepare(
            Xs, ys, 1; ntrees = 3, seed = 819,
            _rfx_scale_move = :held
        )
        @test prep.spec.rfx_scale_move === :none
        @test lm_fit(Xs, zs, ys; bk..., _rfx_scale_move = :held).rfx_scale_move === :none
        # A format-15 record loads with :none.
        for fit in (rfx, cmp, bcf1)
            old = deepcopy(doc(fit))
            old["version"] = 15
            BART._strip_added_fields!(old["fit"], 15)
            @test BART._fit_from_document(old).rfx_scale_move === :none
            bad = deepcopy(doc(fit))
            bad["version"] = 15
            @test_throws ArgumentError BART._fit_from_document(bad)
        end
        # The refusals of the loader.
        function refuses(fit, value)
            bad = deepcopy(doc(fit))
            bad["fit"]["fields"]["rfx_scale_move"] = BART._node("symbol", "v" => value)
            return try
                BART._fit_from_document(bad)
                false
            catch err
                err isa ArgumentError && occursin("corrupt fit record", sprint(showerror, err))
            end
        end
        for value in ("composed", "held", "with_variance")
            @test refuses(cmp0, value)    # no random effects
            @test refuses(bcf0, value)
        end
        for fit in (rfx, cmp, bcf1)
            @test refuses(fit, "both")
            @test !refuses(fit, "none") && !refuses(fit, "held")
        end
        @test refuses(cmp0, "sometimes") && refuses(bcf0, "sometimes")
        # The exported functions refuse the switch.
        @test_throws ArgumentError bart_random_effects(
            Xs, ys, gs; small...,
            _rfx_scale_move = :none
        )
        @test_throws ArgumentError bart_composite(
            Xs, ys; groups = gs, small...,
            _rfx_scale_move = :none
        )
        @test_throws ArgumentError bcf(Xs, zs, ys; bk..., groups = gs, _rfx_scale_move = :none)
        @test_throws ArgumentError BART._rfx_prepare(
            Xs, ys, gs; small...,
            _rfx_scale_move = :both
        )
    end

    @testset "11. threads" begin
        code = """
        using BayesianAdditiveRegressionTrees, SHA
        X = reshape(collect(0.005:0.01:0.995), 100, 1); g = repeat(1:4, 25)
        z = Float64.(repeat([0, 1, 1, 0], 25))
        y = sin.(6 .* vec(X)) .+ [-1.0, -0.3, 0.3, 1.0][g] .+ 0.5 .* z
        a = bart_random_effects(X, y, g; ntrees = 5, nsave = 10, nburn = 5, nchains = 2,
            seed = 9)
        b = bart_composite(X, y; groups = g, ntrees = 5, nsave = 10, nburn = 5, nchains = 2,
            seed = 9)
        c = bcf(X, z, y; propensity = nothing, groups = g, ntrees_mu = 4, ntrees_tau = 2,
            nsave = 10, nburn = 5, nchains = 2, seed = 9)
        print(bytes2hex(sha256(reinterpret(UInt8, vcat(vec(a.effects), vec(a.group_variance),
            vec(a.sigma), vec(b.effects), vec(b.group_variance), vec(b.sigma),
            vec(c.rfx_effects), vec(c.rfx_group_variance), vec(c.sigma))))))
        """
        project = Base.active_project()
        digests = map((1, 2)) do threads
            cmd = addenv(
                `$(Base.julia_cmd()) --project=$project -e $code`,
                "JULIA_NUM_THREADS" => string(threads)
            )
            read(cmd, String)
        end
        @test digests[1] == digests[2] && length(digests[1]) == 64
    end
end
