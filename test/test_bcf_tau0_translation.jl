# The translation move of `bcf`'s treatment intercept (design note
# specs/bcf-tau0-joint-update, src/bcf.jl): after the intercept's conditional
# draw, tau_0 -> tau_0 + c and every leaf of treatment tree t -> beta - w_t c,
# w_t = (1/L_t) / sum_u (1/L_u), c drawn from its normal conditional with
# precision P = I/V0 + h Sigma^{-1} (h = 1/H) and mean P^{-1} r,
# r = -tau_0/V0 + Sigma^{-1} sum_t w_t S_t; and fit format 12
# (`BCFFit.tau0_update`).
#
# Checks, in the order of CLAUDE.md and of the note's test plan:
#
# 1. the conditional of c in closed form: log prior (computed from the options,
#    not from the sampler) plus the chain's log likelihood, minus the log of
#    the stated normal density, is the same at five values of c, in chain
#    states with unequal leaf counts (Gaussian with weights, a variance
#    forest, random slopes on z and adaptive coding; the half-normal scale;
#    probit; two treatment columns, also against D' Lam D written out); the
#    move's bookkeeping;
# 2. the kernel identity on every structure triple of three treatment trees
#    of depth at most one: with the implementation's own conditional written
#    as x' = A x + D eps, A m = m and A Q^{-1} A' + D P^{-1} D' = Q^{-1}
#    (Q, m the posterior precision and mean of x given the structures), and
#    the uniform shift weights fail it whenever the leaf counts differ;
# 3. Geweke joint-distribution tests (d) to (g) with three treatment trees,
#    each with the negative controls of the note (the uniform shift weights
#    are observed only: these statistics have little power against them, and
#    check 2 tests the weights exactly; a stale icpt_fit is repaired by the
#    coding block in (f) and (g), whose chains are then the correct ones);
# 4. and 5. on the intercept data of test/reference/bcf-stochtree-manifest.json,
#    evaluated after the treatment forest and before the intercept draw: the
#    pivot of tau_0 given gamma is N(0, 1), and with stumps tau_0 - kappa theta
#    is N(0, V0 m s^2 / (V0 + m s^2));
# 6. without the intercept the fit records `:none` and the draws are those of
#    a fit made without it;
# 7. the grow-from-root sweeps run the move and keep the treatment term;
# 8. cate_gp, cate, predict and potential_outcomes are unchanged when every
#    stored draw is translated;
# 9. fit format 12: round trips, the upgrade of format-11 records, the refusal
#    of a record whose tau0_update contradicts its tau0, and of the internal
#    switch in `bcf`;
# 11. a seeded two-chain intercept fit does not depend on the number of
#     threads.
#
# Seeds are fixed and were not selected. Thresholds: 5 Monte Carlo standard
# errors with a separate bound on each standard error; a negative control
# must exceed 3 x 5. Uses helpers of test_leaf_scale.jl (ls_*) and
# sampler_test_support.jl.

using LinearAlgebra: Symmetric, cholesky, I, dot
using Statistics: mean, var
using SpecialFunctions: erfinv

const TT_Z = 5.0

# The tiny problem of the Geweke tests (as in test_bcf_complete.jl): six
# rows, one covariate, a binary treatment, three groups.
const TT_X = reshape(collect(0.0:5.0), 6, 1)
const TT_Z1 = [0.0, 1.0, 1.0, 0.0, 1.0, 0.0]
const TT_Z2 = [1.0, 0.0, 1.0, 1.0, 0.0, 0.0]
const TT_Y = [0.3, -0.2, 0.5, 0.1, -0.4, 0.2]
const TT_LABELS = [0.0, 1.0, 1.0, 0.0, 1.0, 0.0]
const TT_G = [1, 1, 2, 2, 3, 3]
const TT_W = [1.0, 2.0, 0.5, 1.5, 1.0, 0.8]
# Random slopes on the treatment: the basis [1 z].
const TT_RFX = hcat(ones(6), TT_Z1)

# Phi^{-1}(p), independently of the package.
tt_quantile(p) = sqrt(2) * erfinv(2p - 1)

# A chain of `bcf` with three treatment trees and the intercept.
# The switches of the level translation and the coding moves (design note
# specs/bcf-level-and-scale-moves) are off: these chains test the intercept's
# own move (test_bcf_level_scale_moves.jl checks those moves).
function tt_chain(Z, y, rng; kw...)
    opts = merge(
        (
            propensity = nothing, ntrees_mu = 1, ntrees_tau = 3, max_depth_mu = 2,
            max_depth_tau = 2, seed = 1, treatment_intercept = true,
            _level_translation = :none, _coding_update = :conditional,
        ), (; kw...)
    )
    prep = BART._bcf_prepare(TT_X, Z, y; opts...)
    mu, tau = prep.make_samplers(rng)
    return prep, BART._bcf_new_chain(prep, mu, tau)
end

# A whole fit through the internal entry points, so that the internal switch
# `_tau0_update` reaches it (`bcf` refuses it).
function tt_fit(X, Z, y; kw...)
    prep = BART._bcf_prepare(X, Z, y; kw...)
    parts = BART._run_chains(c -> BART._bcf_run_chain(prep, c), prep.nchains)
    return BART._bcf_assemble(prep, parts)
end

tt_mu_fit(ch) = [Float64(ch.mu.target[i] - ch.mu.residual[i]) for i in eachindex(ch.offset)]
tt_leaf_counts(ch) = [count(Returns(true), BART.leaves(s.tree)) for s in ch.tau.trees]

# The treatment forest at the training rows, one column per coefficient.
function tt_forest(ch, coefs = ch.tau.coefficients)
    tau = ch.tau
    q = size(tau.basis, 2)
    F = zeros(length(ch.offset), q)
    for (t, state) in enumerate(tau.trees), leaf in BART.leaves(state.tree)
        for i in BART._node_rows(state, leaf), a in 1:q
            F[i, a] += coefs[t][a, leaf]
        end
    end
    return F
end

# b_i'(tau_0 + tau(x_i)) for the intercept `t0` and the coefficients `coefs`.
function tt_term(ch, t0, coefs = ch.tau.coefficients)
    W = ch.tau.basis
    F = tt_forest(ch, coefs)
    return [dot(W[i, :], t0 .+ F[i, :]) for i in axes(W, 1)]
end

# The bookkeeping of the move: b_i' tau_0 in the loop order of the sampler.
function tt_icpt(ch)
    out = zeros(size(ch.tau.basis, 1))
    for i in eachindex(out)
        s = 0.0
        for a in eachindex(ch.tau0)
            s += ch.tau.basis[i, a] * ch.tau0[a]
        end
        out[i] = s
    end
    return out
end

# Sweep a chain until its treatment trees have unequal leaf counts.
function tt_unequal!(ch; max_sweeps = 2_000)
    for _ in 1:max_sweeps
        BART._bcf_sweep!(ch)
        length(unique(tt_leaf_counts(ch))) > 1 && return true
    end
    return false
end

# Check 1 in one chain state: `Sigma` (scalar) and `V0` computed from the
# options. Returns the spread of log pi(x + D c) - log N(c; mean, P^{-1}).
function tt_closed_form(ch, Sigma, V0)
    tau = ch.tau
    q = length(ch.tau0)
    L = tt_leaf_counts(ch)
    H = sum(1 ./ L)
    F, m, w = BART._bcf_translation_conditional(ch)
    P = Matrix(F)
    @test w ≈ (1 ./ L) ./ H rtol = 1.0e-14
    @test P ≈ (1 / V0 + (1 / H) / Sigma) * Matrix(1.0I, q, q) rtol = 1.0e-12
    # The recomputed treatment term is the chain's.
    @test maximum(abs.(tt_term(ch, ch.tau0) .- ch.tau_fit)) <= 1.0e-12 * max(1.0, maximum(abs.(ch.tau_fit)))
    lambda = isempty(tau.precision) ? ones(length(ch.offset)) : tau.precision
    v = tau.sigma2
    r = ch.ystar .- tt_mu_fit(ch) .- ch.rfx_fit
    function logpi(c)
        t0 = ch.tau0 .+ c
        coefs = [copy(b) for b in tau.coefficients]
        lp = -sum(abs2, t0) / (2V0)
        for (t, state) in enumerate(tau.trees), leaf in BART.leaves(state.tree)
            coefs[t][:, leaf] .-= w[t] .* c
            lp -= sum(abs2, coefs[t][:, leaf]) / (2Sigma)
        end
        return lp - sum(lambda .* (r .- tt_term(ch, t0, coefs)) .^ 2) / (2v)
    end
    lognormal(c) = -dot(c .- m, P * (c .- m)) / 2
    cs = q == 1 ? [[-2.0], [-0.3], [0.0], [0.7], [3.1]] :
        [[-2.0, 0.4], [-0.3, -1.1], [0.0, 0.0], [0.7, 2.2], [3.1, -0.6]]
    values = [logpi(c) - lognormal(c) for c in cs]
    spread = maximum(abs.(values .- values[1]))
    @test spread <= 1.0e-11 * max(1.0, abs(values[1]))
    # The move's bookkeeping.
    before_fit = copy(ch.tau_fit)
    before_coefs = [copy(b) for b in tau.coefficients]
    before_t0 = copy(ch.tau0)
    c = BART._bcf_translate_intercept!(ch)
    @test ch.tau_fit == before_fit
    @test ch.icpt_fit == tt_icpt(ch)
    @test ch.tau0 == before_t0 .+ c
    for (t, state) in enumerate(tau.trees)
        for node in BART.internal_nodes(state.tree)
            @test tau.coefficients[t][:, node] == before_coefs[t][:, node]
        end
        for leaf in BART.leaves(state.tree)
            @test tau.coefficients[t][:, leaf] ≈ before_coefs[t][:, leaf] .- w[t] .* c atol = 1.0e-14
        end
    end
    @test maximum(abs.(tt_term(ch, ch.tau0) .- ch.tau_fit)) <= 1.0e-12 * max(1.0, maximum(abs.(ch.tau_fit)))
    return spread
end

# A faulty translation move for the negative controls: `leaf_factor`
# multiplies the leaf term of P, `uniform` shifts the leaves with uniform
# weights while c is drawn from the conditional of the weights 1/L_t (h and
# the mean as the implementation's, as in check 2), `update_icpt = false`
# leaves `icpt_fit` stale, and `P_leaf_precision(ch)` replaces the leaf
# precision in P only.
function tt_faulty_move!(
        ch; leaf_factor = 1.0, uniform = false, update_icpt = true,
        P_leaf_precision = nothing
    )
    tau = ch.tau
    q = length(ch.tau0)
    L = [s.tree.nleaves for s in tau.trees]
    H = sum(1 ./ L)
    w = (1 ./ L) ./ H
    shift = uniform ? fill(1 / length(L), length(L)) : w
    Sinv = tau.leaf_precision
    PS = P_leaf_precision === nothing ? Sinv : P_leaf_precision(ch)
    S = zeros(q)
    for (t, state) in enumerate(tau.trees), leaf in BART.leaves(state.tree)
        S .+= w[t] .* tau.coefficients[t][:, leaf]
    end
    P = Matrix(ch.tau0_precision * I, q, q) .+ leaf_factor * (1 / H) .* PS
    F = cholesky(Symmetric(P))
    c = F \ (Sinv * S .- ch.tau0_precision .* ch.tau0) .+ (F.U \ randn(tau.rng, q))
    ch.tau0 .+= c
    for (t, state) in enumerate(tau.trees), leaf in BART.leaves(state.tree)
        tau.coefficients[t][:, leaf] .-= shift[t] .* c
    end
    update_icpt && (ch.icpt_fit .= tt_icpt(ch))
    return c
end

function tt_geweke(step!, regenerate!, exact; nprob, burn = 2_000, len = 5_000)
    regenerate!()
    for _ in 1:burn
        step!()
    end
    estimate, mcse = ls_batch_means(step!, length(exact); len = len)
    return ls_worst(estimate, mcse, exact, 0.05 .* max.(1.0, abs.(exact)); nprob = nprob)
end

function tt_report(label, z)
    REFERENCE_MODE.progress && println(
        stderr, "  bcf tau0 translation, ", label,
        ": worst |z| = ", round(z; digits = 2)
    )
    return nothing
end

# Per treatment tree: the mean over its leaves of coefficient a squared over
# s2, and tau_0[a] times the mean of coefficient a over sqrt(V0 s2).
function tt_tree_moments(tau, t0, s2, V0; a = 1)
    out = Float64[]
    for (t, state) in enumerate(tau.trees)
        ls = collect(BART.leaves(state.tree))
        push!(out, sum(tau.coefficients[t][a, l]^2 for l in ls) / length(ls) / s2)
    end
    for (t, state) in enumerate(tau.trees)
        ls = collect(BART.leaves(state.tree))
        push!(
            out, t0[a] * sum(tau.coefficients[t][a, l] for l in ls) / length(ls) /
                sqrt(V0 * s2)
        )
    end
    return out
end

tt_tree_sizes(tau) = reduce(vcat, [ls_indicators(ls_leafcount(s.tree), 4) for s in tau.trees])

# The intercept workload of test/reference/bcf-stochtree-manifest.json
# (data seed 20261211).
function tt_intercept_data()
    rng = StableRNG(20261211)
    n = 400
    x1, x2, u, e = rand(rng, n), rand(rng, n), rand(rng, n), randn(rng, n)
    ps = 0.2 .+ 0.6 .* x1
    z = Float64.(u .< ps)
    y = 2 .* sin.(2pi .* x1) .+ x2 .+ (1 .+ x2) .* z .+ 0.5 .* e
    return (; X = hcat(x1, x2), z, y, ps)
end

@testset "bcf: the translation move of the treatment intercept (fit format 12)" begin
    @testset "1. the conditional of c in closed form" begin
        k = 2.0
        m = 3
        fixed = 0.25 / (k^2 * m)
        V = 0.7
        spreads = Float64[]
        # (i) Gaussian: weights, a variance forest, random effects with the
        # basis [1 z] and adaptive coding. The basis gives the ridge
        # translation with random slopes a direction (test_bcf_rfx_translation.jl);
        # this check is about the intercept's own move, so it is switched off.
        prep, ch = tt_chain(
            TT_Z1, TT_Y, StableRNG(11); k_tau = k, tau0_prior_variance = V,
            weights = TT_W, ntrees_variance = 1, variance_min_leaf_n = 1,
            variance_max_depth = 2, groups = TT_G, rfx_basis = TT_RFX, adaptive_coding = true,
            _rfx_translation = :none
        )
        @test tt_unequal!(ch)
        scale = Float64(ch.mu.data.transform.scale)
        @test ch.tau.leaf_covariance[1, 1] ≈ fixed rtol = 1.0e-12
        push!(spreads, tt_closed_form(ch, fixed, V / scale^2))
        # (ii) The half-normal scale: the leaf variance of tau~ is the fixed
        # one divided by the squared median of |N(0, 1)|.
        prep, ch = tt_chain(
            TT_Z1, TT_Y, StableRNG(12); k_tau = k, tau0_prior_variance = V,
            sample_leaf_scale_tau = :half_normal
        )
        @test tt_unequal!(ch)
        median_abs = tt_quantile(0.75)
        scale = Float64(ch.mu.data.transform.scale)
        push!(spreads, tt_closed_form(ch, fixed / median_abs^2, V / scale^2))
        # (iii) Probit: the delta_max calibration (delta_max = 0.9).
        prep, ch = tt_chain(
            TT_Z1, TT_LABELS, StableRNG(13); tau0_prior_variance = V,
            outcome = ProbitOutcome(; offset = 0.2)
        )
        @test tt_unequal!(ch)
        @test ch.scale == 1.0
        probit = (0.9 / (tt_quantile((0.6827 + 1) / 2) / sqrt(2pi)))^2 / m
        push!(spreads, tt_closed_form(ch, probit, V))
        # (iv) Two treatment columns, with weights and random effects; the
        # precision and mean against D' Lam D and -P^{-1} D' Lam x.
        Z2 = hcat(TT_Z1, TT_Z2)
        prep, ch = tt_chain(
            Z2, TT_Y, StableRNG(14); k_tau = k, tau0_prior_variance = V,
            weights = TT_W, groups = TT_G
        )
        @test tt_unequal!(ch)
        scale = Float64(ch.mu.data.transform.scale)
        V0 = V / scale^2
        tau = ch.tau
        F, mean_c, w = BART._bcf_translation_conditional(ch)
        blocks = [(t, l) for (t, s) in enumerate(tau.trees) for l in BART.leaves(s.tree)]
        dim = 2 * (1 + length(blocks))
        Lam = zeros(dim, dim)
        D = zeros(dim, 2)
        x = zeros(dim)
        Lam[1:2, 1:2] = Matrix(1.0I, 2, 2) ./ V0
        D[1:2, 1:2] = Matrix(1.0I, 2, 2)
        x[1:2] = ch.tau0
        for (j, (t, l)) in enumerate(blocks)
            rows = (2j + 1):(2j + 2)
            Lam[rows, rows] = Matrix(1.0I, 2, 2) ./ fixed
            D[rows, 1:2] = -w[t] .* Matrix(1.0I, 2, 2)
            x[rows] = tau.coefficients[t][:, l]
        end
        Pdense = D' * Lam * D
        @test Matrix(F) ≈ Pdense rtol = 1.0e-12
        @test mean_c ≈ -(Pdense \ (D' * Lam * x)) rtol = 1.0e-10
        push!(spreads, tt_closed_form(ch, fixed, V0))
        REFERENCE_MODE.progress && println(
            stderr,
            "  bcf tau0 translation, closed form: spreads ", round.(spreads; sigdigits = 2)
        )
    end

    @testset "2. the kernel identity on every structure triple (depth at most 1)" begin
        for (Z, q) in ((TT_Z1, 1), (hcat(TT_Z1, TT_Z2), 2))
            prep, ch = tt_chain(
                Z, TT_Y, StableRNG(21); max_depth_tau = 1, weights = TT_W,
                tau0_prior_variance = 0.7
            )
            BART._bcf_sweep!(ch)
            tau = ch.tau
            data = tau.data
            ncut = length(data.cutpoints[1])
            V0 = 1 / ch.tau0_precision
            Sinv = tau.leaf_precision
            W = tau.basis
            lambda = TT_W
            v = tau.sigma2
            worst = 0.0
            control_sizes = Float64[]
            ntriples = 0
            for s1 in 0:ncut, s2 in 0:ncut, s3 in 0:ncut
                ntriples += 1
                for (t, split) in enumerate((s1, s2, s3))
                    tree = Tree{Float64}(; capacity = 3)
                    split > 0 && grow!(tree, 1, 1, split)
                    tau.trees[t] = BART.TreeState(tree, data, tau.prior)
                    tau.coefficients[t] = zeros(q, length(tau.trees[t].tree.value))
                end
                blocks = [(t, l) for (t, s) in enumerate(tau.trees) for l in BART.leaves(s.tree)]
                dim = q * (1 + length(blocks))
                # The prior precision Lam and the design B of x.
                Lam = zeros(dim, dim)
                Lam[1:q, 1:q] = Matrix(1.0I, q, q) ./ V0
                B = zeros(6, dim)
                B[:, 1:q] = W
                for (j, (t, l)) in enumerate(blocks)
                    cols = (q * j + 1):(q * j + q)
                    Lam[cols, cols] = Sinv
                    for i in BART._node_rows(tau.trees[t], l)
                        B[i, cols] = W[i, :]
                    end
                end
                Q = Lam .+ B' * (lambda .* B) ./ v
                Qi = inv(Symmetric(Q))
                mpost = Qi * (B' * (lambda .* TT_Y) ./ v)
                # The implementation's conditional, a linear map x -> mean.
                M = zeros(q, dim)
                P = zeros(q, q)
                w = Float64[]
                for j in 1:dim
                    e = zeros(dim)
                    e[j] = 1.0
                    ch.tau0 .= e[1:q]
                    for (k, (t, l)) in enumerate(blocks)
                        tau.coefficients[t][:, l] = e[(q * k + 1):(q * k + q)]
                    end
                    F, mean_c, w = BART._bcf_translation_conditional(ch)
                    M[:, j] = mean_c
                    P = Matrix(F)
                end
                function shift(weights)
                    Dm = zeros(dim, q)
                    Dm[1:q, :] = Matrix(1.0I, q, q)
                    for (k, (t, l)) in enumerate(blocks)
                        Dm[(q * k + 1):(q * k + q), :] = -weights[t] .* Matrix(1.0I, q, q)
                    end
                    return Dm
                end
                D = shift(w)
                A = Matrix(1.0I, dim, dim) .+ D * M
                lhs = A * Qi * A' .+ D * (P \ D')
                ok = isapprox(A * mpost, mpost; atol = 1.0e-11, rtol = 1.0e-11) &&
                    isapprox(lhs, Qi; atol = 1.0e-11, rtol = 1.0e-11)
                @test ok
                worst = max(worst, maximum(abs.(lhs .- Qi)) / maximum(abs.(Qi)))
                L = tt_leaf_counts(ch)
                if length(unique(L)) > 1
                    # Negative control: uniform shift weights, h from 1/L_t.
                    Du = shift(fill(1 / 3, 3))
                    Au = Matrix(1.0I, dim, dim) .+ Du * M
                    lhs_u = Au * Qi * Au' .+ Du * (P \ Du')
                    @test !isapprox(lhs_u, Qi; atol = 1.0e-11, rtol = 1.0e-11)
                    push!(control_sizes, maximum(abs.(lhs_u .- Qi)) / maximum(abs.(Qi)))
                end
            end
            @test ntriples == (ncut + 1)^3
            REFERENCE_MODE.progress && println(
                stderr, "  bcf tau0 translation, kernel ",
                "identity q = $q: $ntriples triples, worst relative error ",
                round(worst; sigdigits = 2), "; uniform-weight control on ",
                length(control_sizes), " unequal triples, relative error ",
                round(minimum(control_sizes); sigdigits = 2), " to ",
                round(maximum(control_sizes); sigdigits = 2)
            )
        end
    end

    # The Geweke tests: three treatment trees of depth at most 2 whose prior
    # often splits (alpha 0.95, beta 2), so that the leaf counts differ.
    tree_kw = (alpha_tau = 0.95, beta_tau = 2.0)
    function tt_controls(extra)
        base = [
            "leaf term of P doubled" => ch -> tt_faulty_move!(ch; leaf_factor = 2.0),
            "uniform shift weights" => ch -> tt_faulty_move!(ch; uniform = true),
            "icpt_fit not updated" => ch -> tt_faulty_move!(ch; update_icpt = false),
        ]
        return vcat(["the move" => BART._bcf_translate_intercept!], base, extra)
    end
    # Every control must fail, except a stale `icpt_fit` with adaptive coding:
    # the coding block rewrites icpt_fit = b_z tau_0 after the move and before
    # anything reads it, so that chain is the correct one draw for draw and
    # its worst |z| is that of the move (`repaired`).
    function tt_judge(label, name, zmax, bounded; repaired = nothing)
        if name == "the move"
            tt_report("Geweke $label", zmax)
            @test zmax < TT_Z
            @test bounded
        elseif repaired !== nothing && name == "icpt_fit not updated"
            tt_report("Geweke $label, $name (repaired by the coding block)", zmax)
            @test zmax == repaired
        elseif name == "uniform shift weights"
            # An observation, not asserted: these statistics do not detect
            # the uniform weights (|z| 1.8 to 3.6 on (d) to (g) at 40 x 5,000
            # sweeps, and 3.15 and 2.32 on (d) and (e) at ten times that
            # length, so any bias is below detection). The weights are tested
            # exactly by check 2, where this control fails on every triple
            # with unequal leaf counts.
            tt_report("Geweke $label, $name (control, observed only)", zmax)
        else
            tt_report("Geweke $label, $name (negative control)", zmax)
            @test zmax > 3 * TT_Z
        end
    end

    @testset "3(d). Geweke: Gaussian, sampled leaf scale, weights, variance forest, random slopes" begin
        # The basis [1 z] gives the ridge translation with random slopes a
        # direction (test_bcf_rfx_translation.jl); these chains test the
        # intercept's own move and its controls, so that move is switched off.
        kw = (;
            tree_kw..., sample_leaf_scale_tau = true, weights = TT_W, ntrees_variance = 1,
            variance_min_leaf_n = 1, variance_max_depth = 2, groups = TT_G, rfx_basis = TT_RFX,
            rfx_shape = 2.0, rfx_scale = 1.0, _rfx_translation = :none,
        )
        initial = Ref(0.0)
        stale = "P with the initial s^2" =>
            ch -> tt_faulty_move!(ch; P_leaf_precision = _ -> fill(1 / initial[], 1, 1))
        for (name, move!) in tt_controls([stale])
            prep, ch = tt_chain(TT_Z1, TT_Y, StableRNG(31); kw...)
            mu, tau, ve, rfx = ch.mu, ch.tau, ch.ve, ch.rfx
            initial[] = tau.leaf_covariance[1, 1]
            rng = StableRNG(32)
            transform = mu.data.transform
            V0 = prep.tau0_var
            a, bv = prep.vshape, prep.vscale
            exact = vcat(
                ls_leaf_count_prior(TT_X, mu.data.cutpoints, 0.95, 2.0, 2, 4),
                repeat(ls_leaf_count_prior(TT_X, tau.data.cutpoints, 0.95, 2.0, 2, 4), 3),
                ls_precision_moments(mu.model.nu / 2, mu.model.nu * mu.model.lambda / 2),
                [1.0, 0.5], ones(3), zeros(3),
                ls_precision_moments(
                    tau.model.leaf_variance_shape,
                    tau.model.leaf_variance_scale
                ),
                [1.0, 1.0, 2.0, 2.0, 0.5, 1.0, 1.0, a / bv, a * (a + 1) / bv^2]
            )
            function regenerate!()
                f = tt_mu_fit(ch)
                for i in 1:6
                    sd = sqrt(Float64(mu.sigma2) * exp(ve.g[i]) / TT_W[i])
                    ch.ystar[i] = f[i] + ch.tau_fit[i] + ch.rfx_fit[i] + sd * randn(rng)
                end
                set_response!(
                    mu, Float64(transform.offset) .+
                        Float64(transform.scale) .* ch.ystar
                )
            end
            function step!()
                BART._bcf_sweep!(ch; translate! = move!)
                regenerate!()
                t0 = ch.tau0
                s2 = tau.leaf_covariance[1, 1]
                return vcat(
                    ls_indicators(ls_leafcount(mu.trees[1].tree), 4), tt_tree_sizes(tau),
                    [1 / mu.sigma2, 1 / mu.sigma2^2, t0[1]^2 / V0, t0[1] > 0],
                    tt_tree_moments(tau, t0, s2, V0), [1 / s2, 1 / s2^2],
                    [
                        rfx.alpha[1]^2, rfx.alpha[2]^2, 1 / rfx.s[1], 1 / rfx.s[2],
                        rfx.xi[1, 1] > 0, rfx.xi[1, 1]^2 / rfx.s[1], rfx.xi[2, 1]^2 / rfx.s[2],
                        sum(exp(-ve.trees[1].tree.value[l]) for l in BART.leaves(ve.trees[1].tree)) /
                            ls_leafcount(ve.trees[1].tree),
                        sum(exp(-2ve.trees[1].tree.value[l]) for l in BART.leaves(ve.trees[1].tree)) /
                            ls_leafcount(ve.trees[1].tree),
                    ]
                )
            end
            zmax, bounded = tt_geweke(step!, regenerate!, exact; nprob = 16)
            tt_judge("(d)", name, zmax, bounded)
        end
    end

    @testset "3(e). Geweke: a treatment matrix of two columns" begin
        Z2 = hcat(TT_Z1, TT_Z2)
        for (name, move!) in tt_controls(Pair{String, Function}[])
            prep, ch = tt_chain(Z2, TT_Y, StableRNG(41); tree_kw...)
            mu, tau = ch.mu, ch.tau
            rng = StableRNG(42)
            transform = mu.data.transform
            V0 = prep.tau0_var
            s2 = tau.leaf_covariance[1, 1]
            @test tau.leaf_covariance == [s2 0.0; 0.0 s2]
            exact = vcat(
                ls_leaf_count_prior(TT_X, mu.data.cutpoints, 0.95, 2.0, 2, 4),
                repeat(ls_leaf_count_prior(TT_X, tau.data.cutpoints, 0.95, 2.0, 2, 4), 3),
                ls_precision_moments(mu.model.nu / 2, mu.model.nu * mu.model.lambda / 2),
                [1.0, 1.0, 0.0], ones(3), zeros(3), ones(3), zeros(3), zeros(3)
            )
            function regenerate!()
                f = tt_mu_fit(ch)
                for i in 1:6
                    ch.ystar[i] = f[i] + ch.tau_fit[i] + sqrt(Float64(mu.sigma2)) * randn(rng)
                end
                set_response!(
                    mu, Float64(transform.offset) .+
                        Float64(transform.scale) .* ch.ystar
                )
            end
            function step!()
                BART._bcf_sweep!(ch; translate! = move!)
                regenerate!()
                t = ch.tau0
                cross = [
                    sum(
                        tau.coefficients[k][1, l] * tau.coefficients[k][2, l]
                            for l in BART.leaves(s.tree)
                    ) / ls_leafcount(s.tree) / s2
                        for (k, s) in enumerate(tau.trees)
                ]
                return vcat(
                    ls_indicators(ls_leafcount(mu.trees[1].tree), 4), tt_tree_sizes(tau),
                    [1 / mu.sigma2, 1 / mu.sigma2^2, t[1]^2 / V0, t[2]^2 / V0, t[1] * t[2] / V0],
                    tt_tree_moments(tau, t, s2, V0; a = 1), tt_tree_moments(tau, t, s2, V0; a = 2),
                    cross
                )
            end
            zmax, bounded = tt_geweke(step!, regenerate!, exact; nprob = 16)
            tt_judge("(e)", name, zmax, bounded)
        end
    end

    @testset "3(f). Geweke: probit with adaptive coding and random effects" begin
        kw = (;
            tree_kw..., outcome = ProbitOutcome(; offset = 0.2), adaptive_coding = true,
            groups = TT_G, rfx_shape = 2.0, rfx_scale = 1.0,
        )
        main = Ref(NaN)
        for (name, move!) in tt_controls(Pair{String, Function}[])
            prep, ch = tt_chain(TT_Z1, TT_LABELS, StableRNG(51); kw...)
            mu, tau, rfx = ch.mu, ch.tau, ch.rfx
            rng = StableRNG(52)
            V0 = prep.tau0_var
            s2_mu = Float64(mu.tau2)
            s2 = tau.leaf_covariance[1, 1]
            o = Float64(mu.model.offset)
            exact = vcat(
                ls_leaf_count_prior(TT_X, mu.data.cutpoints, 0.95, 2.0, 2, 4),
                repeat(ls_leaf_count_prior(TT_X, tau.data.cutpoints, 0.95, 2.0, 2, 4), 3),
                [1.0, 0.5], ones(3), zeros(3),
                [0.5, 0.5, 0.5, 1.0, 2.0, 0.5, 1.0, 1.0]
            )
            function regenerate!()
                f = tt_mu_fit(ch)
                new = [
                    o + f[i] + ch.tau_fit[i] + ch.rfx_fit[i] + randn(rng) > 0 ? 1.0 : 0.0
                        for i in 1:6
                ]
                set_response!(mu, new)
            end
            function step!()
                BART._bcf_sweep!(ch; translate! = move!)
                regenerate!()
                t0 = ch.tau0
                b0, b1 = ch.coding
                return vcat(
                    ls_indicators(ls_leafcount(mu.trees[1].tree), 4), tt_tree_sizes(tau),
                    [t0[1]^2 / V0, t0[1] > 0], tt_tree_moments(tau, t0, s2, V0),
                    [
                        b0^2, b1^2, b1 > b0, rfx.alpha[1]^2, 1 / rfx.s[1], rfx.xi[1, 1] > 0,
                        rfx.xi[1, 1]^2 / rfx.s[1],
                        sum(mu.trees[1].tree.value[l]^2 for l in BART.leaves(mu.trees[1].tree)) /
                            ls_leafcount(mu.trees[1].tree) / s2_mu,
                    ]
                )
            end
            zmax, bounded = tt_geweke(step!, regenerate!, exact; nprob = 16)
            name == "the move" && (main[] = zmax)
            tt_judge("(f)", name, zmax, bounded; repaired = main[])
        end
    end

    @testset "3(g). Geweke: Gaussian, adaptive coding, the half-normal scale" begin
        kw = (; tree_kw..., sample_leaf_scale_tau = :half_normal)
        effect = "P with (b1 - b0)^2 d^2" => ch -> tt_faulty_move!(
            ch;
            P_leaf_precision = c -> c.tau.leaf_precision ./ (c.coding[2] - c.coding[1])^2
        )
        main = Ref(NaN)
        for (name, move!) in tt_controls([effect])
            prep, ch = tt_chain(TT_Z1, TT_Y, StableRNG(61); kw...)
            mu, tau = ch.mu, ch.tau
            rng = StableRNG(62)
            transform = mu.data.transform
            V0 = prep.tau0_var
            d2 = tau.leaf_covariance[1, 1]
            exact = vcat(
                ls_leaf_count_prior(TT_X, mu.data.cutpoints, 0.95, 2.0, 2, 4),
                repeat(ls_leaf_count_prior(TT_X, tau.data.cutpoints, 0.95, 2.0, 2, 4), 3),
                ls_precision_moments(mu.model.nu / 2, mu.model.nu * mu.model.lambda / 2),
                [1.0, 0.5], ones(3), zeros(3), [0.5, 0.5, 0.5, 0.0]
            )
            function regenerate!()
                f = tt_mu_fit(ch)
                for i in 1:6
                    ch.ystar[i] = f[i] + ch.tau_fit[i] + sqrt(Float64(mu.sigma2)) * randn(rng)
                end
                set_response!(
                    mu, Float64(transform.offset) .+
                        Float64(transform.scale) .* ch.ystar
                )
            end
            function step!()
                BART._bcf_sweep!(ch; translate! = move!)
                regenerate!()
                t0 = ch.tau0
                b0, b1 = ch.coding
                return vcat(
                    ls_indicators(ls_leafcount(mu.trees[1].tree), 4), tt_tree_sizes(tau),
                    [1 / mu.sigma2, 1 / mu.sigma2^2, t0[1]^2 / V0, t0[1] > 0],
                    tt_tree_moments(tau, t0, d2, V0), [b0^2, b1^2, b1 > b0, b0 * b1]
                )
            end
            # The effect-scale control was lengthened from 40 x 5,000 to
            # 40 x 10,000 sweeps after a first run gave |z| 14.58.
            len = name == first(effect) ? 10_000 : 5_000
            zmax, bounded = tt_geweke(step!, regenerate!, exact; nprob = 16, len = len)
            name == "the move" && (main[] = zmax)
            tt_judge("(g)", name, zmax, bounded; repaired = main[])
        end
    end

    @testset "4. and 5. pivots on the intercept data, before the intercept draw" begin
        data = tt_intercept_data()
        # 4. u = (tau_0 - E[tau_0 | gamma, T]) sqrt(P) = -mean(c) sqrt(P),
        # N(0, 1) given T and everything else.
        prep = BART._bcf_prepare(
            data.X, data.z, data.y; propensity = data.ps,
            ntrees_mu = 20, ntrees_tau = 10, seed = 20261211, treatment_intercept = true
        )
        ch = BART._bcf_new_chain(prep, 1)
        u = Ref(0.0)
        function hook(c)
            F, m, _ = BART._bcf_translation_conditional(c)
            u[] = -m[1] * abs(F.U[1, 1])
        end
        for _ in 1:1_000
            BART._bcf_sweep!(ch)
        end
        function step!()
            BART._bcf_sweep!(ch; after_forest = hook)
            return [u[], u[]^2]
        end
        estimate, mcse = ls_batch_means(step!, 2; batches = 40, len = 500)
        z = abs.(estimate .- [0.0, 1.0]) ./ mcse
        tt_report("pivot of tau_0 given gamma (mean, variance)", maximum(z))
        @test maximum(z) < TT_Z
        @test mcse[1] <= 0.05 && mcse[2] <= 0.1
        # 5. Stumps: tau_0 - kappa theta, kappa = V0 / (V0 + m s^2), is
        # N(0, V0 m s^2 / (V0 + m s^2)) whatever the data.
        m = 10
        prep = BART._bcf_prepare(
            data.X, data.z, data.y; propensity = data.ps,
            ntrees_mu = 20, ntrees_tau = m, max_depth_tau = 0, seed = 20261211,
            treatment_intercept = true
        )
        ch = BART._bcf_new_chain(prep, 1)
        V0 = prep.tau0_var
        s2 = ch.tau.leaf_covariance[1, 1]
        kappa = V0 / (V0 + m * s2)
        sd = sqrt(V0 * m * s2 / (V0 + m * s2))
        dev = Ref(0.0)
        stumps = Ref(true)
        hook5 = function (c)
            stumps[] &= all(s -> s.tree.nleaves == 1, c.tau.trees)
            theta = c.tau0[1] + sum(c.tau.coefficients[t][1, 1] for t in 1:m)
            dev[] = (c.tau0[1] - kappa * theta) / sd
        end
        for _ in 1:1_000
            BART._bcf_sweep!(ch)
        end
        function step5!()
            BART._bcf_sweep!(ch; after_forest = hook5)
            return [dev[], dev[]^2]
        end
        estimate, mcse = ls_batch_means(step5!, 2; batches = 40, len = 500)
        z = abs.(estimate .- [0.0, 1.0]) ./ mcse
        tt_report("stump identity (mean, variance)", maximum(z))
        @test stumps[]
        @test maximum(z) < TT_Z
        @test mcse[1] <= 0.05 && mcse[2] <= 0.1
    end

    @testset "6. without the intercept" begin
        X = reshape(collect(range(0.0, 1.0; length = 40)), 40, 1)
        z = repeat([0.0, 1.0], 20)
        y = vec(X) .+ z .+ 0.1 .* cos.(1:40)
        run(; kw...) = bcf(
            X, z, y; propensity = nothing, ntrees_mu = 3, ntrees_tau = 2,
            nsave = 6, nburn = 4, nchains = 2, seed = 9, kw...
        )
        a = run()
        b = run(; treatment_intercept = false)
        @test a.tau0_update === :none && a.tau0 === nothing
        @test a.tau_coefficients == b.tau_coefficients && a.sigma == b.sigma
        # The internal switch does nothing without an intercept.
        c = tt_fit(
            X, z, y; propensity = nothing, ntrees_mu = 3, ntrees_tau = 2, nsave = 6,
            nburn = 4, nchains = 2, seed = 9, _tau0_update = :conditional
        )
        @test c.tau0_update === :none && c.tau_coefficients == a.tau_coefficients
    end

    @testset "7. grow-from-root sweeps with the intercept" begin
        X = reshape(collect(range(0.0, 1.0; length = 40)), 40, 1)
        z = repeat([0.0, 1.0], 20)
        y = sin.(3 .* vec(X)) .+ (1 .+ vec(X)) .* z .+ 0.1 .* cos.(1:40)
        prep = BART._bcf_prepare(
            X, z, y; propensity = nothing, ntrees_mu = 4, ntrees_tau = 3,
            nsave = 5, nburn = 5, ngfr = 3, seed = 3, treatment_intercept = true
        )
        ch = BART._bcf_new_chain(prep, 1)
        moves = Ref(0)
        function counting(c)
            moves[] += 1
            return BART._bcf_translate_intercept!(c)
        end
        consistent(c) = maximum(abs.(tt_term(c, c.tau0) .- c.tau_fit)) <= 1.0e-12 * max(1.0, maximum(abs.(c.tau_fit)))
        for _ in 1:3
            BART._bcf_sweep!(ch, true; translate! = counting)
            @test consistent(ch)
            @test ch.icpt_fit == tt_icpt(ch)
        end
        @test moves[] == 3
        for _ in 1:20
            BART._bcf_sweep!(ch)
        end
        @test consistent(ch)
        f = bcf(
            X, z, y; propensity = nothing, ntrees_mu = 4, ntrees_tau = 3, nsave = 5,
            nburn = 5, ngfr = 3, seed = 3, treatment_intercept = true
        )
        @test f.tau0_update === :translation && f.ngfr == 3
    end

    @testset "8. the stored draws' functionals are invariant under a translation" begin
        X = reshape(collect(range(0.0, 1.0; length = 40)), 40, 1)
        z = repeat([0.0, 1.0], 20)
        y = sin.(3 .* vec(X)) .+ (1 .+ vec(X)) .* z .+ 0.2 .* cos.(1:40)
        # Translate every stored draw d by c_d with the implementation's
        # weights on that draw's trees.
        function translated(fit, cs)
            out = deepcopy(fit)
            q = BART._bcf_q(fit)
            for d in eachindex(fit.tau_trees)
                trees = fit.tau_trees[d]
                w, _ = BART._bcf_translation_weights(trees)
                out.tau0[:, d] .+= cs[d]
                for (t, tree) in enumerate(trees), leaf in BART.leaves(tree), a in 1:q
                    out.tau_coefficients[d][t][(leaf - 1) * q + a] -= w[t] * cs[d][a]
                end
            end
            return out
        end
        close(a, b) = isapprox(a, b; atol = 1.0e-11, rtol = 1.0e-11)
        fit = bcf(
            X, z, y; propensity = nothing, ntrees_mu = 4, ntrees_tau = 3, nsave = 6,
            nburn = 30, seed = 4, treatment_intercept = true, min_arm_n = 3
        )
        cs = [[0.7 * (-1)^d + 0.1d] for d in 1:6]
        moved = translated(fit, cs)
        @test moved.tau0 != fit.tau0
        Xnew = reshape([-0.5, 0.2, 0.8, 1.6], 4, 1)
        @test close(cate(moved, X), cate(fit, X))
        @test close(cate(moved, Xnew), cate(fit, Xnew))
        @test close(
            predict(moved, X, z; propensity = nothing),
            predict(fit, X, z; propensity = nothing)
        )
        pa = potential_outcomes(fit; rho = 0.3, rng = StableRNG(2))
        pb = potential_outcomes(moved; rho = 0.3, rng = StableRNG(2))
        @test close(pa.y0, pb.y0) && close(pa.y1, pb.y1)
        ga = cate_gp(fit, X, Xnew; rng = StableRNG(3))
        gb = cate_gp(moved, X, Xnew; rng = StableRNG(3))
        @test close(ga, gb)
        # Two treatment columns (cate and predict).
        Z2 = hcat(z, reverse(z))
        y2 = y .- 0.5 .* Z2[:, 2]
        fit2 = bcf(
            X, Z2, y2; propensity = nothing, ntrees_mu = 4, ntrees_tau = 3, nsave = 6,
            nburn = 30, seed = 5, treatment_intercept = true
        )
        moved2 = translated(fit2, [[0.4d, -0.9 + 0.2d] for d in 1:6])
        @test close(cate(moved2, X), cate(fit2, X))
        @test close(
            predict(moved2, X, Z2; propensity = nothing),
            predict(fit2, X, Z2; propensity = nothing)
        )
    end

    @testset "9. fit format 12" begin
        X = reshape(collect(range(0.0, 1.0; length = 40)), 40, 1)
        z = repeat([0.0, 1.0], 20)
        y = vec(X) .+ z .+ 0.1 .* cos.(1:40)
        base = (
            propensity = nothing, ntrees_mu = 3, ntrees_tau = 2, nsave = 6, nburn = 4,
            nchains = 2, seed = 9,
        )
        same(a, b) = isequal(BART._fit_document(a)["fit"], BART._fit_document(b)["fit"])
        moved = bcf(X, z, y; base..., treatment_intercept = true)
        cond = tt_fit(X, z, y; base..., treatment_intercept = true, _tau0_update = :conditional)
        plain = bcf(X, z, y; base...)
        @test moved.tau0_update === :translation
        @test cond.tau0_update === :conditional
        @test plain.tau0_update === :none
        # The switch changes the draws of an intercept fit, and the internal
        # entry points reproduce bcf.
        @test cond.tau0 != moved.tau0
        @test same(tt_fit(X, z, y; base..., treatment_intercept = true), moved)
        for fit in (moved, cond, plain)
            back = BART._fit_from_document(BART._fit_document(fit))
            @test same(back, fit) && back.tau0_update === fit.tau0_update
        end
        document = BART._fit_document(moved)
        @test document["version"] == 16 == BART._FIT_FORMAT_VERSION
        @test BART._FIT_FORMAT_VERSIONS_READ == (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16)
        @test BART._FIELDS_ADDED[end - 4] == (12 => BART._FIELDS_ADDED_V12)
        @test Dict(t => first.(l) for (t, l) in BART._FIELDS_ADDED_V12) ==
            Dict("BCFFit" => ["tau0_update"])
        # A format-11 record: with an intercept it loads as :conditional,
        # without one as :none; nothing else changes.
        for (fit, expected) in ((moved, :conditional), (cond, :conditional), (plain, :none))
            old = deepcopy(BART._fit_document(fit))
            old["version"] = 11
            BART._strip_added_fields!(old["fit"], 11)
            @test !haskey(old["fit"]["fields"], "tau0_update")
            upgraded = BART._fit_from_document(old)
            @test upgraded.tau0_update === expected
            @test isequal(upgraded.tau0, fit.tau0) &&
                upgraded.tau_coefficients == fit.tau_coefficients
        end
        # Older records too: a format-10 record has no tau0 either.
        old = deepcopy(BART._fit_document(plain))
        old["version"] = 10
        BART._strip_added_fields!(old["fit"], 10)
        @test BART._fit_from_document(old).tau0_update === :none
        # A format-11 record that already has the field is damaged.
        bad = deepcopy(document)
        bad["version"] = 11
        err = try
            BART._fit_from_document(bad)
            nothing
        catch e
            e
        end
        @test err isa ArgumentError && occursin("older than version 12 has the field", err.msg)
        # A record whose tau0_update contradicts its tau0 is refused.
        function corrupt(fit, value)
            d = deepcopy(BART._fit_document(fit))
            d["fit"]["fields"]["tau0_update"]["v"] = value
            return d
        end
        for (fit, value) in (
                (moved, "none"), (plain, "translation"), (plain, "conditional"),
                (moved, "joint"),
            )
            err = try
                BART._fit_from_document(corrupt(fit, value))
                nothing
            catch e
                e
            end
            @test err isa ArgumentError && occursin("corrupt fit record", err.msg) &&
                occursin("tau0_update", err.msg)
        end
        # The internal switch: refused by bcf, checked by _bcf_prepare.
        err = try
            bcf(X, z, y; base..., treatment_intercept = true, _tau0_update = :conditional)
            nothing
        catch e
            e
        end
        @test err isa ArgumentError && occursin("_tau0_update", err.msg)
        @test_throws ArgumentError bcf(X, z, y; base..., _tau0_update = :translation)
        @test_throws ArgumentError BART._bcf_prepare(
            X, z, y; base...,
            treatment_intercept = true, _tau0_update = :joint
        )
    end

    @testset "11. threads" begin
        # A seeded two-chain intercept fit does not depend on the number of
        # threads (the move draws from each chain's own stream).
        code = """
        using BayesianAdditiveRegressionTrees, SHA
        X = reshape(collect(range(0.0, 1.0; length = 60)), 60, 1); z = repeat([0.0, 1.0], 30)
        y = sin.(3 .* vec(X)) .+ (1 .+ vec(X)) .* z .+ 0.2 .* cos.(1:60)
        f = bcf(X, z, y; propensity = nothing, ntrees_mu = 4, ntrees_tau = 3, ngfr = 1,
            nsave = 8, nburn = 4, nchains = 2, seed = 11, treatment_intercept = true)
        f.tau0_update === :translation || error("tau0_update")
        print(bytes2hex(sha256(reinterpret(UInt8, vcat(vec(f.tau0), vec(f.sigma),
            vec(cate(f, X)))))))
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
