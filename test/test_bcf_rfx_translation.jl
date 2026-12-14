# The ridge translation of `bcf` with random slopes on the treatment (design
# note specs/bcf-rfx-slope-translation, src/bcf.jl): when a column of the
# random-effects basis W equals a treatment column (or, with adaptive coding,
# W holds two of the columns 1, z and 1 - z), after the intercept's draw
#
#     tau_0 -> tau_0 + A_0 c,  beta_{t,l} -> beta_{t,l} - w_t A_b c,
#     xi_{jg} -> xi_{jg} - (U c)_j / alpha_j,
#
# c ~ N(P^{-1} r, P^{-1}) from the priors alone; and fit format 14
# (`BCFFit.rfx_translation`).
#
# Checks, in the order of CLAUDE.md and of the note's test plan:
#
# 1. the conditional of c in closed form in chain states with unequal leaf
#    counts and every alpha_j away from +-1: log prior (from the options,
#    alpha, s and G from the state) plus the chain's log likelihood, minus the
#    log of the stated normal density, is the same at five values of c; P and
#    the mean against D' Lam D written out; the move's bookkeeping;
# 2. the kernel identity on every structure triple of three treatment trees
#    of depth at most one with alpha = (0.7, -1.3): A m = m and
#    A Q^{-1} A' + D P^{-1} D' = Q^{-1}, with five negative controls;
# 3. Geweke joint-distribution tests (h) to (m) with their negative controls,
#    and the controls that the next random-effects block repairs asserted
#    equal to the correct chain draw for draw;
# 4. the pivot of the ridge coordinates on the n = 400 workload of the note,
#    evaluated after the treatment forest, intercept on and off;
# 5. the detection of the directions, deterministic;
# 6. fits without a direction are unchanged by the switch; the all-ones
#    treatment column with the default basis has a direction;
# 7. grow-from-root sweeps run the move, and the treatment term and random
#    effects stay consistent over 10,000 sweeps;
# 8. the functionals of the stored draws under a translation along the ridge;
# 9. fit format 14;
# 11. a seeded two-chain fit with random slopes does not depend on the number
#     of threads.
#
# Seeds are fixed and were not selected. Thresholds: 5 Monte Carlo standard
# errors with a bound of 0.05 max(1, |exact|) on each standard error; a
# negative control that must fail exceeds 3 x 5. Uses helpers of
# test_leaf_scale.jl (ls_*) and sampler_test_support.jl.

using LinearAlgebra: Symmetric, Cholesky, PosDefException, cholesky, I, dot
using Statistics: mean

const RT_Z = 5.0

# The six-row problem of the Geweke tests: one covariate, a binary treatment,
# three groups.
const RT_X = reshape(collect(0.0:5.0), 6, 1)
const RT_Z1 = [0.0, 1.0, 1.0, 0.0, 1.0, 0.0]
const RT_Z2 = [1.0, 0.0, 1.0, 1.0, 0.0, 0.0]
const RT_Y = [0.3, -0.2, 0.5, 0.1, -0.4, 0.2]
const RT_LABELS = [0.0, 1.0, 1.0, 0.0, 1.0, 0.0]
const RT_G = [1, 1, 2, 2, 3, 3]
const RT_W = [1.0, 2.0, 0.5, 1.5, 1.0, 0.8]
const RT_ONE_Z = hcat(ones(6), RT_Z1)
# The median of |N(0, 1)|, Phi^{-1}(3/4), as a literal.
const RT_HALF_NORMAL_MEDIAN = 0.6744897501960817

# The switches of the moves of design note specs/bcf-level-and-scale-moves
# (the level translation and the coding moves), off: the checks here are of
# the ridge translation (test_bcf_level_scale_moves.jl checks those moves).
const RT_PARENT = (_level_translation = :none, _coding_update = :conditional)

# A chain of `bcf` with three treatment trees.
function rt_chain(Z, y, rng; kw...)
    opts = merge(
        (
            propensity = nothing, ntrees_mu = 1, ntrees_tau = 3, max_depth_mu = 2,
            max_depth_tau = 2, seed = 1, groups = RT_G, rfx_basis = RT_ONE_Z,
        ), RT_PARENT,
        (; kw...)
    )
    prep = BART._bcf_prepare(RT_X, Z, y; opts...)
    mu, tau = prep.make_samplers(rng)
    return prep, BART._bcf_new_chain(prep, mu, tau)
end

# A whole fit through the internal entry points, so that the internal
# switches reach it (`bcf` refuses them); the switches of the level
# translation and the coding moves off unless given.
function rt_fit(X, Z, y; kw...)
    prep = BART._bcf_prepare(X, Z, y; merge(RT_PARENT, (; kw...))...)
    parts = BART._run_chains(c -> BART._bcf_run_chain(prep, c), prep.nchains)
    return BART._bcf_assemble(prep, parts)
end

rt_mu_fit(ch) = [Float64(ch.mu.target[i] - ch.mu.residual[i]) for i in eachindex(ch.offset)]
rt_leaf_counts(ch) = [count(Returns(true), BART.leaves(s.tree)) for s in ch.tau.trees]

# The treatment forest at the training rows, one column per coefficient.
function rt_forest(ch, coefs = ch.tau.coefficients)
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

# b_i'(tau_0 + tau(x_i)) and W_i'(alpha .* xi_g(i)), recomputed from a state.
function rt_term(ch, t0, coefs = ch.tau.coefficients)
    B = ch.tau.basis
    F = rt_forest(ch, coefs)
    return [dot(B[i, :], (isempty(t0) ? zeros(size(B, 2)) : t0) .+ F[i, :]) for i in axes(B, 1)]
end
function rt_effects(ch, xi = ch.rfx.xi, alpha = ch.rfx.alpha)
    st = ch.rfx
    return [
        sum(st.basis[i, j] * alpha[j] * xi[j, st.group[i]] for j in axes(xi, 1))
            for i in eachindex(st.group)
    ]
end

# b_i' tau_0 in the loop order of the sampler.
function rt_icpt(ch)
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
function rt_unequal!(ch; max_sweeps = 2_000)
    for _ in 1:max_sweeps
        BART._bcf_sweep!(ch)
        length(unique(rt_leaf_counts(ch))) > 1 && return true
    end
    return false
end

# The directions of the note for p directions E (q x p) and F (k x p):
# with c_1, A0 = [I E], Ab = [I 0], U = [0 F]; with the intercept drawn by its
# conditional alone, A0 = E, Ab = 0, U = F; without an intercept A0 is empty,
# Ab = -E, U = F.
function rt_directions(E, F, intercept, with_c1)
    q, p = size(E)
    k = size(F, 1)
    with_c1 && return (
        hcat(Matrix(1.0I, q, q), E), hcat(Matrix(1.0I, q, q), zeros(q, p)),
        hcat(zeros(k, q), F),
    )
    intercept && return (E, zeros(q, p), F)
    return (zeros(0, p), -E, F)
end

# E and F of one direction per pair (a, j); and of adaptive coding's pattern
# with the coefficients u on the columns cols.
function rt_pairs(q, k, pairs)
    E, F = zeros(q, length(pairs)), zeros(k, length(pairs))
    for (m, (a, j)) in enumerate(pairs)
        E[a, m] = 1.0
        F[j, m] = 1.0
    end
    return E, F
end
function rt_coding_u(pattern, b0, b1)
    pattern === :one_z && return [b0, b1 - b0]
    pattern === :omz_z && return [b0, b1]
    return [b1, b0 - b1]
end

# The dense ridge coordinates of a chain state: (tau_0, the leaves of every
# tree, xi[j, g] for every j and g), their prior precision Lam and the matrix
# D of the move's directions (rows: A0; -w_t Ab per leaf; -U[j, :] / alpha_j
# per xi[j, g], or -U[j, :] with `xi_alpha = false`); `w` the shift weights.
function rt_dense(
        ch, A0, Ab, U, w; V0 = 1 / ch.tau0_precision, Sinv = ch.tau.leaf_precision,
        s = ch.rfx.s, alpha = ch.rfx.alpha, xi_alpha = true
    )
    tau, st = ch.tau, ch.rfx
    q = size(tau.basis, 2)
    k, G = size(st.xi)
    intercept = !isempty(ch.tau0)
    blocks = [(t, l) for (t, state) in enumerate(tau.trees) for l in BART.leaves(state.tree)]
    n0 = intercept ? q : 0
    dim = n0 + q * length(blocks) + k * G
    d = size(Ab, 2)
    Lam = zeros(dim, dim)
    D = zeros(dim, d)
    x = zeros(dim)
    if intercept
        Lam[1:q, 1:q] = Matrix(1.0I, q, q) ./ V0
        D[1:q, :] = A0
        x[1:q] = ch.tau0
    end
    for (b, (t, l)) in enumerate(blocks)
        rows = (n0 + q * (b - 1) + 1):(n0 + q * b)
        Lam[rows, rows] = Sinv
        D[rows, :] = -w[t] .* Ab
        x[rows] = tau.coefficients[t][:, l]
    end
    for j in 1:k, g in 1:G
        row = n0 + q * length(blocks) + (j - 1) * G + g
        Lam[row, row] = 1 / s[j]
        D[row, :] = -U[j, :] ./ (xi_alpha ? alpha[j] : 1.0)
        x[row] = st.xi[j, g]
    end
    return (; Lam, D, x, blocks, n0, dim)
end

# Check 1 in one chain state, with the leaf covariance `Sigma` (a matrix) and
# `V0` computed from the options and the directions E, F of the case.
# Returns the spread of log pi(x + D c) - log N(c; mean, P^{-1}).
function rt_closed_form(ch, Sigma, V0, E, F)
    tau, st = ch.tau, ch.rfx
    q = size(tau.basis, 2)
    k, G = size(st.xi)
    intercept = !isempty(ch.tau0)
    with_c1 = intercept && ch.opts.tau0_update === :translation
    @test all(a -> a != 1.0 && a != -1.0, st.alpha)
    A0e, Abe, Ue = rt_directions(E, F, intercept, with_c1)
    Fc, m, w, A0, Ab, U = BART._bcf_ridge_conditional(ch)
    @test A0 == A0e && Ab == Abe && U == Ue
    L = rt_leaf_counts(ch)
    H = sum(1 ./ L)
    @test w ≈ (1 ./ L) ./ H rtol = 1.0e-14
    P = Matrix(Fc)
    d = size(P, 1)
    @test d == size(Ue, 2)
    @test isapprox(tau.leaf_precision, inv(Sigma); rtol = 1.0e-12)
    Sinv = inv(Sigma)
    # P and the mean against D' Lam D and -P^{-1} D' Lam x written out.
    dense = rt_dense(ch, A0e, Abe, Ue, (1 ./ L) ./ H; V0 = V0, Sinv = Sinv)
    Pdense = dense.D' * dense.Lam * dense.D
    @test P ≈ Pdense rtol = 1.0e-12
    @test m ≈ -(Pdense \ (dense.D' * dense.Lam * dense.x)) rtol = 1.0e-10
    # The recomputed treatment term is the chain's.
    scale_fit = max(1.0, maximum(abs.(ch.tau_fit)))
    @test maximum(abs.(rt_term(ch, ch.tau0) .- ch.tau_fit)) <= 1.0e-12 * scale_fit
    lambda = isempty(tau.precision) ? ones(length(ch.offset)) : tau.precision
    v = tau.sigma2
    r = ch.ystar .- rt_mu_fit(ch)
    function logpi(c)
        t0 = intercept ? ch.tau0 .+ A0e * c : Float64[]
        db = Abe * c
        du = Ue * c
        coefs = [copy(b) for b in tau.coefficients]
        lp = intercept ? -sum(abs2, t0) / (2V0) : 0.0
        for (t, state) in enumerate(tau.trees), leaf in BART.leaves(state.tree)
            coefs[t][:, leaf] .-= w[t] .* db
            lp -= dot(coefs[t][:, leaf], Sinv * coefs[t][:, leaf]) / 2
        end
        xi = [st.xi[j, g] - du[j] / st.alpha[j] for j in 1:k, g in 1:G]
        for j in 1:k
            lp -= sum(abs2, view(xi, j, :)) / (2 * st.s[j])
        end
        resid = r .- rt_term(ch, t0, coefs) .- rt_effects(ch, xi)
        return lp - sum(lambda .* resid .^ 2) / (2v)
    end
    lognormal(c) = -dot(c .- m, P * (c .- m)) / 2
    crng = StableRNG(1000 + d)
    cs = vcat([zeros(d)], [2.0 .* randn(crng, d) for _ in 1:4])
    values = [logpi(c) - lognormal(c) for c in cs]
    spread = maximum(abs.(values .- values[1]))
    @test spread <= 1.0e-11 * max(1.0, abs(values[1]))
    # The move's bookkeeping.
    before_sum = ch.tau_fit .+ ch.rfx_fit
    before_coefs = [copy(b) for b in tau.coefficients]
    before_t0 = copy(ch.tau0)
    before_xi = copy(st.xi)
    c = BART._bcf_translate_ridge!(ch)
    @test length(c) == d
    @test maximum(abs.(ch.tau_fit .+ ch.rfx_fit .- before_sum)) <=
        1.0e-12 * max(1.0, maximum(abs.(before_sum)))
    @test ch.rfx_fit == BART._rfx_effects!(zeros(length(ch.rfx_fit)), st)
    intercept && @test ch.icpt_fit == rt_icpt(ch)
    intercept && @test ch.tau0 == before_t0 .+ A0e * c
    du = Ue * c
    for j in 1:k, g in 1:G
        if any(!iszero, view(Ue, j, :))
            @test st.xi[j, g] == before_xi[j, g] - du[j] / st.alpha[j]
        else
            @test st.xi[j, g] == before_xi[j, g]
        end
    end
    db = Abe * c
    for (t, state) in enumerate(tau.trees)
        for node in BART.internal_nodes(state.tree)
            @test tau.coefficients[t][:, node] == before_coefs[t][:, node]
        end
        for leaf in BART.leaves(state.tree)
            @test tau.coefficients[t][:, leaf] ≈ before_coefs[t][:, leaf] .- w[t] .* db atol = 1.0e-14
        end
    end
    @test maximum(abs.(rt_term(ch, ch.tau0) .- ch.tau_fit)) <= 1.0e-12 * scale_fit
    return spread
end

# A move for the negative controls, on the implementation's conditional with
# the bookkeeping of `_bcf_translate_ridge!` in the same order of operations.
# `variant`: :correct; :xi_units (alpha replaced by 1 in P, r and the shift);
# :shift_only (xi shifted by (U c)_j without 1 / alpha_j); :stale_rfx
# (rfx_fit not recomputed); :no_coupling (the 1/V0 block between c_1 and the
# other directions dropped from P); :initial_s (P and r with the initial
# s); :initial_leaf (P with the initial leaf variance); :stale_coding (the
# directions of the coding (0, 1)).
function rt_move!(ch, variant::Symbol; initial = nothing)
    tau, st = ch.tau, ch.rfx
    W = tau.basis
    q = size(W, 2)
    cond() = BART._bcf_ridge_conditional(ch)
    function with_saved(f, field, value)
        saved = copy(field)
        field .= value
        out = f()
        field .= saved
        return out
    end
    if variant === :xi_units
        F, mean, w, A0, Ab, U = with_saved(cond, st.alpha, 1.0)
    elseif variant === :initial_s
        F, mean, w, A0, Ab, U = with_saved(cond, st.s, initial.s)
    elseif variant === :stale_coding
        F, mean, w, A0, Ab, U = with_saved(cond, ch.coding, [0.0, 1.0])
    elseif variant === :initial_leaf
        F1, m1, w, A0, Ab, U = cond()
        F0 = first(with_saved(cond, tau.leaf_precision, initial.leaf_precision))
        F = cholesky(Symmetric(Matrix(F0)))
        mean = F \ (Matrix(F1) * m1)
    elseif variant === :no_coupling
        F1, m1, w, A0, Ab, U = cond()
        P = Matrix(F1)
        r = P * m1
        P[1:q, (q + 1):end] .= 0.0
        P[(q + 1):end, 1:q] .= 0.0
        F = cholesky(Symmetric(P))
        mean = F \ r
    else
        F, mean, w, A0, Ab, U = cond()
    end
    c = mean .+ (F.U \ randn(tau.rng, length(mean)))
    intercept = !isempty(ch.tau0)
    intercept && (ch.tau0 .+= A0 * c)
    db = Ab * c
    for (t, state) in enumerate(tau.trees)
        beta = tau.coefficients[t]
        for leaf in BART.leaves(state.tree), a in 1:q
            beta[a, leaf] -= w[t] * db[a]
        end
    end
    du = U * c
    for j in axes(U, 1)
        any(!iszero, view(U, j, :)) || continue
        for g in axes(st.xi, 2)
            st.xi[j, g] -= variant in (:shift_only, :xi_units) ? du[j] : du[j] / st.alpha[j]
        end
    end
    dterm = intercept ? A0 * c .- db : -db
    for i in eachindex(ch.tau_fit)
        change = 0.0
        for a in 1:q
            change += W[i, a] * dterm[a]
        end
        ch.tau_fit[i] += change
        if intercept
            icpt = 0.0
            for a in 1:q
                icpt += W[i, a] * ch.tau0[a]
            end
            ch.icpt_fit[i] = icpt
        end
    end
    variant === :stale_rfx || BART._rfx_effects!(ch.rfx_fit, st)
    return c
end

function rt_report(label, z)
    REFERENCE_MODE.progress && println(
        stderr, "  bcf rfx translation, ", label,
        ": worst |z| = ", round(z; digits = 2)
    )
    return nothing
end

# Per treatment tree: the mean over its leaves of coefficient a squared over
# s2, and tau_0[a] times the mean of coefficient a over sqrt(V0 s2).
function rt_tree_moments(tau, t0, s2, V0; a = 1)
    out = Float64[]
    for (t, state) in enumerate(tau.trees)
        ls = collect(BART.leaves(state.tree))
        push!(out, sum(tau.coefficients[t][a, l]^2 for l in ls) / length(ls) / s2)
    end
    isempty(t0) && return out
    for (t, state) in enumerate(tau.trees)
        ls = collect(BART.leaves(state.tree))
        push!(
            out, t0[a] * sum(tau.coefficients[t][a, l] for l in ls) / length(ls) /
                sqrt(V0 * s2)
        )
    end
    return out
end

rt_tree_sizes(tau) = reduce(vcat, [ls_indicators(ls_leafcount(s.tree), 4) for s in tau.trees])

# The statistics of the random effects and of the ridge coordinates, with
# their prior values: alpha_j^2 [v_alpha], 1/s_j [a/b], mean_g xi_jg^2 / s_j
# [1] for every column j; for every matched pair (a, j): 1{xi_j1 > 0} [1/2],
# the slopes'-mean pivot [1], the level pivot (sum_t w_t S_t)^2 / (h Sigma)
# [1], the level x slopes'-mean cross moment [0] and, with the intercept,
# tau_0 x slopes' mean [0], each normalized to variance one.
function rt_ridge_stats(ch, V0, pairs)
    tau, st = ch.tau, ch.rfx
    k, G = size(st.xi)
    L = rt_leaf_counts(ch)
    H = sum(1 ./ L)
    w, h = (1 ./ L) ./ H, 1 / H
    out = Float64[]
    for j in 1:k
        append!(out, [st.alpha[j]^2, 1 / st.s[j], mean(abs2, view(st.xi, j, :)) / st.s[j]])
    end
    for (a, j) in pairs
        Sig = tau.leaf_covariance[a, a]
        slope = st.alpha[j] * mean(view(st.xi, j, :))
        vslope = st.alpha[j]^2 * st.s[j] / G
        level = sum(
            w[t] * sum(tau.coefficients[t][a, l] for l in BART.leaves(s.tree))
                for (t, s) in enumerate(tau.trees)
        )
        append!(
            out, [
                st.xi[j, 1] > 0, slope^2 / vslope, level^2 / (h * Sig),
                level * slope / sqrt(h * Sig * vslope),
            ]
        )
        isempty(ch.tau0) || push!(out, ch.tau0[a] * slope / sqrt(V0 * vslope))
    end
    return out
end
function rt_ridge_exact(k, pairs, intercept; v_alpha = 1.0, a = 2.0, b = 1.0)
    out = repeat([v_alpha, a / b, 1.0], k)
    for _ in pairs
        append!(out, [0.5, 1.0, 1.0, 0.0])
        intercept && push!(out, 0.0)
    end
    return out
end

# The statistics after a sweep and the regeneration of the data, recorded
# for `n` sweeps (for the draw-for-draw comparisons).
function rt_sequence(step!, regenerate!, n)
    regenerate!()
    return [step!() for _ in 1:n]
end

function rt_geweke(step!, regenerate!, exact; nprob, burn = 2_000, len = 5_000)
    regenerate!()
    for _ in 1:burn
        step!()
    end
    estimate, mcse = ls_batch_means(step!, length(exact); len = len)
    return ls_worst(estimate, mcse, exact, 0.05 .* max.(1.0, abs.(exact)); nprob = nprob)
end

# The n = 400 workload of the note (section 1), from its seed (StableRNG).
function rt_workload(seed; n = 400, G = 8)
    rng = StableRNG(seed)
    X = rand(rng, n, 3)
    p = 0.2 .+ 0.6 .* X[:, 1]
    z = Float64.(rand(rng, n) .< p)
    g = rand(rng, 1:G, n)
    a = 0.5 .* randn(rng, G)
    b = 0.5 .* randn(rng, G)
    y = 2 .* X[:, 1] .+ z .* (1 .+ 0.5 .* X[:, 2] .+ b[g]) .+ a[g] .+ randn(rng, n)
    return (; X, z, y, g, p)
end

@testset "bcf: the ridge translation with random slopes on the treatment (fit format 14)" begin
    @testset "1. the conditional of c in closed form" begin
        k = 2.0
        m = 3
        fixed = 0.25 / (k^2 * m)
        V = 0.7
        spreads = Float64[]
        one_pair = rt_pairs(1, 2, [(1, 2)])
        # (i) Gaussian, intercept, [1 z], weights, a variance forest, the
        # inverse-gamma leaf scale (whose current draw is state); (ii) as (i)
        # without the intercept.
        for icpt in (true, false)
            kw = icpt ? (; tau0_prior_variance = V) : (;)
            prep, ch = rt_chain(
                RT_Z1, RT_Y, StableRNG(icpt ? 11 : 12); treatment_intercept = icpt,
                k_tau = k, weights = RT_W, ntrees_variance = 1, variance_min_leaf_n = 1,
                variance_max_depth = 2, sample_leaf_scale_tau = true, kw...
            )
            @test prep.rfx_translation === :translation
            @test rt_unequal!(ch)
            scale = Float64(ch.mu.data.transform.scale)
            Sigma = copy(ch.tau.leaf_covariance)
            push!(spreads, rt_closed_form(ch, Sigma, V / scale^2, one_pair...))
        end
        # (iii) Adaptive coding with the half-normal scale, intercept on and
        # off, for each of the three column pairs.
        for (Wb, pattern) in (
                    (RT_ONE_Z, :one_z), (hcat(1 .- RT_Z1, RT_Z1), :omz_z),
                    (hcat(ones(6), 1 .- RT_Z1), :one_omz),
                ), icpt in (true, false)
            kw = icpt ? (; tau0_prior_variance = V) : (;)
            prep, ch = rt_chain(
                RT_Z1, RT_Y, StableRNG(13); treatment_intercept = icpt,
                k_tau = k, sample_leaf_scale_tau = :half_normal, rfx_basis = Wb, kw...
            )
            @test prep.rfx_ridge.coding && prep.rfx_ridge.pattern === pattern
            @test rt_unequal!(ch)
            scale = Float64(ch.mu.data.transform.scale)
            b0, b1 = ch.coding
            F = reshape(rt_coding_u(pattern, b0, b1), 2, 1)
            push!(
                spreads, rt_closed_form(
                    ch, fill(fixed / RT_HALF_NORMAL_MEDIAN^2, 1, 1),
                    V / scale^2, ones(1, 1), F
                )
            )
        end
        # (iv) Probit with [1 z] and the intercept (the leaf scale by k_tau).
        prep, ch = rt_chain(
            RT_Z1, RT_LABELS, StableRNG(14); treatment_intercept = true,
            tau0_prior_variance = V, k_tau = k, outcome = ProbitOutcome(; offset = 0.2)
        )
        @test rt_unequal!(ch)
        @test ch.scale == 1.0
        push!(spreads, rt_closed_form(ch, fill((3 / (k * sqrt(m)))^2, 1, 1), V, one_pair...))
        # (v) Two treatment columns: [1 z1 z2] (d = 4) and [1 z2] (one pair).
        Z2 = hcat(RT_Z1, RT_Z2)
        for (Wb, pairs) in (
                (hcat(ones(6), RT_Z1, RT_Z2), [(1, 2), (2, 3)]),
                (hcat(ones(6), RT_Z2), [(2, 2)]),
            )
            prep, ch = rt_chain(
                Z2, RT_Y, StableRNG(15); treatment_intercept = true,
                tau0_prior_variance = V, k_tau = k, weights = RT_W, rfx_basis = Wb
            )
            @test prep.rfx_ridge.treatment == first.(pairs) && prep.rfx_ridge.rfx == last.(pairs)
            @test rt_unequal!(ch)
            scale = Float64(ch.mu.data.transform.scale)
            push!(
                spreads, rt_closed_form(
                    ch, Matrix(fixed * I, 2, 2), V / scale^2,
                    rt_pairs(2, size(Wb, 2), pairs)...
                )
            )
        end
        # (vi) The half-Cauchy prognostic scale, no intercept, [1 z].
        prep, ch = rt_chain(
            RT_Z1, RT_Y, StableRNG(16); k_tau = k,
            sample_leaf_scale_mu = :half_cauchy
        )
        @test rt_unequal!(ch)
        push!(spreads, rt_closed_form(ch, fill(fixed, 1, 1), 1.0, one_pair...))
        # (vii) The intercept drawn by its conditional alone: c_2 only.
        prep, ch = rt_chain(
            RT_Z1, RT_Y, StableRNG(17); treatment_intercept = true,
            tau0_prior_variance = V, k_tau = k, _tau0_update = :conditional
        )
        @test prep.tau0_update === :conditional && prep.rfx_translation === :translation
        @test rt_unequal!(ch)
        scale = Float64(ch.mu.data.transform.scale)
        push!(spreads, rt_closed_form(ch, fill(fixed, 1, 1), V / scale^2, one_pair...))
        REFERENCE_MODE.progress && println(
            stderr,
            "  bcf rfx translation, closed form: spreads ", round.(spreads; sigdigits = 2)
        )
    end

    @testset "2. the kernel identity on every structure triple (depth at most 1)" begin
        # (label, Z, basis, intercept, tau0 rule, coding, alpha, s)
        a2, s2v = [0.7, -1.3], [0.5, 0.8]
        a3, s3v = [0.7, -1.3, 1.6], [0.5, 0.8, 0.6]
        Z2 = hcat(RT_Z1, RT_Z2)
        configs = Any[]
        for icpt in (true, false)
            push!(
                configs, (
                    "[1 z], intercept $icpt", RT_Z1, RT_ONE_Z, icpt, :translation,
                    nothing, a2, s2v,
                )
            )
            push!(
                configs, (
                    "[1 z1 z2], intercept $icpt", Z2, hcat(ones(6), RT_Z1, RT_Z2), icpt,
                    :translation, nothing, a3, s3v,
                )
            )
        end
        push!(
            configs, (
                "[1 z], conditional intercept", RT_Z1, RT_ONE_Z, true, :conditional,
                nothing, a2, s2v,
            )
        )
        for Wb in (RT_ONE_Z, hcat(1 .- RT_Z1, RT_Z1), hcat(ones(6), 1 .- RT_Z1)),
                coding in ([-0.4, 0.9], [0.6, -1.1]), icpt in (true, false)
            push!(
                configs, (
                    "coding $(coding), basis $(Int.(Wb[1:2, :])), intercept $icpt",
                    RT_Z1, Wb, icpt, :translation, coding, a2, s2v,
                )
            )
        end
        close(a, b) = isapprox(a, b; atol = 1.0e-11, rtol = 1.0e-11)
        for (label, Z, Wb, icpt, rule, coding, alpha, s) in configs
            kw = icpt ? (; tau0_prior_variance = 0.7, _tau0_update = rule) : (;)
            prep, ch = rt_chain(
                Z, RT_Y, StableRNG(21); max_depth_tau = 1, weights = RT_W,
                treatment_intercept = icpt, rfx_basis = Wb,
                adaptive_coding = coding !== nothing, kw...
            )
            BART._bcf_sweep!(ch)
            tau, st = ch.tau, ch.rfx
            st.alpha .= alpha
            st.s .= s
            q = size(tau.basis, 2)
            k, G = size(st.xi)
            if coding !== nothing
                ch.coding .= coding
                for i in 1:6
                    tau.basis[i, 1] = RT_Z1[i] == 1.0 ? coding[2] : coding[1]
                end
            end
            B = copy(tau.basis)
            data = tau.data
            ncut = length(data.cutpoints[1])
            lambda = RT_W
            v = tau.sigma2
            with_c1 = icpt && rule === :translation
            worst = 0.0
            failures = Dict{String, Vector{Float64}}()
            ntriples = 0
            for s1 in 0:ncut, s2 in 0:ncut, s3 in 0:ncut
                ntriples += 1
                for (t, split) in enumerate((s1, s2, s3))
                    tree = Tree{Float64}(; capacity = 3)
                    split > 0 && grow!(tree, 1, 1, split)
                    tau.trees[t] = BART.TreeState(tree, data, tau.prior)
                    tau.coefficients[t] = zeros(q, length(tau.trees[t].tree.value))
                end
                F0, _, w, A0, Ab, U = BART._bcf_ridge_conditional(ch)
                P = Matrix(F0)
                dense = rt_dense(ch, A0, Ab, U, w)
                dim, n0, blocks = dense.dim, dense.n0, dense.blocks
                Lam, D = dense.Lam, dense.D
                # The data design of the ridge coordinates.
                Xz = zeros(6, dim)
                for i in 1:6
                    icpt && (Xz[i, 1:q] = B[i, :])
                    for j in 1:k
                        Xz[i, n0 + q * length(blocks) + (j - 1) * G + RT_G[i]] = alpha[j] * Wb[i, j]
                    end
                end
                for (b, (t, l)) in enumerate(blocks), i in BART._node_rows(tau.trees[t], l)
                    Xz[i, (n0 + q * (b - 1) + 1):(n0 + q * b)] = B[i, :]
                end
                @test maximum(abs.(Xz * D)) <= 1.0e-13
                Q = Lam .+ Xz' * (lambda .* Xz) ./ v
                Qi = inv(Symmetric(Q))
                mpost = Qi * (Xz' * (lambda .* RT_Y) ./ v)
                # The implementation's conditional mean, a linear map x -> M x.
                M = zeros(size(P, 1), dim)
                for col in 1:dim
                    e = zeros(dim)
                    e[col] = 1.0
                    icpt && (ch.tau0 .= e[1:q])
                    for (b, (t, l)) in enumerate(blocks)
                        tau.coefficients[t][:, l] = e[(n0 + q * (b - 1) + 1):(n0 + q * b)]
                    end
                    for j in 1:k, g in 1:G
                        st.xi[j, g] = e[n0 + q * length(blocks) + (j - 1) * G + g]
                    end
                    M[:, col] = BART._bcf_ridge_conditional(ch)[2]
                end
                kernel(Dk, Mk, Pk) = (
                    Ak = Matrix(1.0I, dim, dim) .+ Dk * Mk;
                    (Ak * mpost, Ak * Qi * Ak' .+ Dk * (Pk \ Dk'))
                )
                am, lhs = kernel(D, M, P)
                @test close(am, mpost) && close(lhs, Qi)
                worst = max(worst, maximum(abs.(lhs .- Qi)) / maximum(abs.(Qi)))
                # Negative controls, each required to break the identity.
                function control(name, Dk, Mk, Pk)
                    _, lk = kernel(Dk, Mk, Pk)
                    @test !close(lk, Qi)
                    push!(
                        get!(failures, name, Float64[]),
                        maximum(abs.(lk .- Qi)) / maximum(abs.(Qi))
                    )
                end
                gibbs(Dk) = (Pk = Dk' * Lam * Dk; (-(Pk \ (Dk' * Lam)), Pk))
                if with_c1
                    Pc = copy(P)
                    Pc[1:q, (q + 1):end] .= 0.0
                    Pc[(q + 1):end, 1:q] .= 0.0
                    control("coupling 1/V0 dropped", D, Pc \ (P * M), Pc)
                end
                if coding !== nothing
                    pattern = prep.rfx_ridge.pattern
                    Ustale = zeros(k, size(U, 2))
                    Ustale[prep.rfx_ridge.rfx, end] .= [0.0, 1.0]
                    if with_c1
                        Ustale[:, 1:q] .= U[:, 1:q]
                    end
                    Ds = rt_dense(ch, A0, Ab, Ustale, w).D
                    Ms, Ps = gibbs(Ds)
                    control("stale coding direction", Ds, Ms, Ps)
                end
                Dshift = rt_dense(ch, A0, Ab, U, w; xi_alpha = false).D
                control("xi shift without 1/alpha", Dshift, M, P)
                Mx, Px = gibbs(Dshift)
                control("direction in xi units", Dshift, Mx, Px)
                # The weights apply where the move shifts the leaves (not to
                # c_2 alone, which moves tau_0 against the slopes).
                if any(!iszero, Ab) && length(unique(rt_leaf_counts(ch))) > 1
                    Du = rt_dense(ch, A0, Ab, U, fill(1 / 3, 3)).D
                    control("uniform shift weights", Du, M, P)
                end
            end
            @test ntriples == (ncut + 1)^3
            REFERENCE_MODE.progress && println(
                stderr, "  bcf rfx translation, kernel ",
                "identity, $label: $ntriples triples, worst relative error ",
                round(worst; sigdigits = 2), "; controls ",
                join(
                    [
                        "$name on $(length(v)) triples, $(round(minimum(v); sigdigits = 2)) " *
                            "to $(round(maximum(v); sigdigits = 2))" for (name, v) in failures
                    ], "; "
                )
            )
        end
    end

    # The Geweke tests: three treatment trees of depth at most 2 whose prior
    # often splits (alpha 0.95, beta 2), so that the leaf counts differ;
    # rfx_basis = [1 z] (q = 2: [1 z1 z2]), rfx_shape 2, rfx_scale 1.
    tree_kw = (alpha_tau = 0.95, beta_tau = 2.0, rfx_shape = 2.0, rfx_scale = 1.0)
    # One configuration: `make()` returns a fresh chain with its regeneration,
    # its statistics and their exact values; `controls` the variants that
    # must fail, `repaired` those the next random-effects block overwrites
    # (asserted equal to the correct chain), `observed` those only reported
    # (asserted to differ from the correct chain).
    function rt_run_config(
            label, make; nprob, controls = Symbol[], repaired = Symbol[],
            observed = Symbol[]
        )
        function run(variant; sequence = 0)
            cfg = make()
            ch = cfg.ch
            mv! = variant === :move ? nothing : (c -> rt_move!(c, variant; initial = cfg.initial))
            step!() = (BART._bcf_sweep!(ch; translate! = mv!); cfg.regenerate!(); cfg.stats())
            sequence > 0 && return rt_sequence(step!, cfg.regenerate!, sequence)
            return rt_geweke(step!, cfg.regenerate!, cfg.exact; nprob = nprob)
        end
        zmax, bounded = run(:move)
        rt_report("Geweke $label", zmax)
        @test zmax < RT_Z
        @test bounded
        # The test's own move with the implementation's conditional is the
        # implementation's move, draw for draw.
        reference = run(:move; sequence = 1_000)
        @test run(:correct; sequence = 1_000) == reference
        for variant in controls
            # A control whose chain diverges until a later block's factorization
            # fails (or the move's draw is not finite) has failed; its |z| is
            # then reported as Inf.
            zc = try
                first(run(variant))
            catch err
                err isa PosDefException || err isa BART.NumericalStateError || rethrow()
                rt_report(
                    "Geweke $label, $variant (negative control, diverged: " *
                        "$(nameof(typeof(err))))", Inf
                )
                Inf
            end
            isfinite(zc) && rt_report("Geweke $label, $variant (negative control)", zc)
            @test zc > 3 * RT_Z
        end
        for variant in repaired
            # The next random-effects block redraws every xi_g from its full
            # conditional and recomputes rfx_fit before anything reads them.
            @test run(variant; sequence = 1_000) == reference
        end
        for variant in observed
            zc, _ = run(variant)
            rt_report("Geweke $label, $variant (observed, not asserted)", zc)
            @test run(variant; sequence = 1_000) != reference
        end
    end

    # (h) and (i): Gaussian, the inverse-gamma leaf scale, weights, a variance
    # forest, [1 z]; with and without the intercept.
    function rt_make_h(icpt)
        kw = (;
            tree_kw..., treatment_intercept = icpt, sample_leaf_scale_tau = true,
            weights = RT_W, ntrees_variance = 1, variance_min_leaf_n = 1, variance_max_depth = 2,
        )
        return function ()
            prep, ch = rt_chain(RT_Z1, RT_Y, StableRNG(31); kw...)
            mu, tau, ve, st = ch.mu, ch.tau, ch.ve, ch.rfx
            initial = (s = copy(st.s), leaf_precision = copy(tau.leaf_precision))
            rng = StableRNG(32)
            transform = mu.data.transform
            V0 = icpt ? prep.tau0_var : 1.0
            a, bv = prep.vshape, prep.vscale
            exact = vcat(
                ls_leaf_count_prior(RT_X, mu.data.cutpoints, 0.95, 2.0, 2, 4),
                repeat(ls_leaf_count_prior(RT_X, tau.data.cutpoints, 0.95, 2.0, 2, 4), 3),
                ls_precision_moments(mu.model.nu / 2, mu.model.nu * mu.model.lambda / 2),
                icpt ? [1.0, 0.5] : Float64[], ones(3), icpt ? zeros(3) : Float64[],
                ls_precision_moments(
                    tau.model.leaf_variance_shape,
                    tau.model.leaf_variance_scale
                ),
                [a / bv, a * (a + 1) / bv^2], rt_ridge_exact(2, [(1, 2)], icpt)
            )
            function regenerate!()
                f = rt_mu_fit(ch)
                for i in 1:6
                    sd = sqrt(Float64(mu.sigma2) * exp(ve.g[i]) / RT_W[i])
                    ch.ystar[i] = f[i] + ch.tau_fit[i] + ch.rfx_fit[i] + sd * randn(rng)
                end
                set_response!(mu, Float64(transform.offset) .+ Float64(transform.scale) .* ch.ystar)
            end
            function stats()
                t0 = ch.tau0
                s2 = tau.leaf_covariance[1, 1]
                vt = ve.trees[1].tree
                return vcat(
                    ls_indicators(ls_leafcount(mu.trees[1].tree), 4), rt_tree_sizes(tau),
                    [1 / mu.sigma2, 1 / mu.sigma2^2],
                    icpt ? [t0[1]^2 / V0, t0[1] > 0] : Float64[],
                    rt_tree_moments(tau, t0, s2, V0), [1 / s2, 1 / s2^2],
                    [
                        sum(exp(-vt.value[l]) for l in BART.leaves(vt)) / ls_leafcount(vt),
                        sum(exp(-2vt.value[l]) for l in BART.leaves(vt)) / ls_leafcount(vt),
                    ],
                    rt_ridge_stats(ch, V0, [(1, 2)])
                )
            end
            return (; ch, regenerate!, stats, exact, initial)
        end
    end

    @testset "3(h). Geweke: Gaussian, intercept, leaf scale, weights, variance forest" begin
        rt_run_config(
            "(h)", rt_make_h(true); nprob = 16,
            controls = [:xi_units, :no_coupling, :initial_leaf],
            repaired = [:shift_only, :stale_rfx]
        )
    end

    @testset "3(i). Geweke: as (h) without the intercept" begin
        rt_run_config(
            "(i)", rt_make_h(false); nprob = 16,
            controls = [:xi_units, :initial_s], repaired = [:shift_only, :stale_rfx]
        )
    end

    @testset "3(j). Geweke: adaptive coding with the half-normal scale, intercept" begin
        make = function ()
            prep, ch = rt_chain(
                RT_Z1, RT_Y, StableRNG(61); tree_kw...,
                treatment_intercept = true, sample_leaf_scale_tau = :half_normal
            )
            mu, tau = ch.mu, ch.tau
            rng = StableRNG(62)
            transform = mu.data.transform
            V0 = prep.tau0_var
            d2 = tau.leaf_covariance[1, 1]
            exact = vcat(
                ls_leaf_count_prior(RT_X, mu.data.cutpoints, 0.95, 2.0, 2, 4),
                repeat(ls_leaf_count_prior(RT_X, tau.data.cutpoints, 0.95, 2.0, 2, 4), 3),
                ls_precision_moments(mu.model.nu / 2, mu.model.nu * mu.model.lambda / 2),
                [1.0, 0.5], ones(3), zeros(3), [0.5, 0.5, 0.5, 0.0],
                rt_ridge_exact(2, [(1, 2)], true)
            )
            function regenerate!()
                f = rt_mu_fit(ch)
                for i in 1:6
                    ch.ystar[i] = f[i] + ch.tau_fit[i] + ch.rfx_fit[i] +
                        sqrt(Float64(mu.sigma2)) * randn(rng)
                end
                set_response!(mu, Float64(transform.offset) .+ Float64(transform.scale) .* ch.ystar)
            end
            function stats()
                t0 = ch.tau0
                b0, b1 = ch.coding
                return vcat(
                    ls_indicators(ls_leafcount(mu.trees[1].tree), 4), rt_tree_sizes(tau),
                    [1 / mu.sigma2, 1 / mu.sigma2^2, t0[1]^2 / V0, t0[1] > 0],
                    rt_tree_moments(tau, t0, d2, V0), [b0^2, b1^2, b1 > b0, b0 * b1],
                    rt_ridge_stats(ch, V0, [(1, 2)])
                )
            end
            return (; ch, regenerate!, stats, exact, initial = nothing)
        end
        rt_run_config("(j)", make; nprob = 16, controls = [:stale_coding, :shift_only, :stale_rfx])
    end

    @testset "3(k). Geweke: two treatment columns, [1 z1 z2], intercept" begin
        Z2 = hcat(RT_Z1, RT_Z2)
        pairs = [(1, 2), (2, 3)]
        make = function ()
            prep, ch = rt_chain(
                Z2, RT_Y, StableRNG(41); tree_kw..., treatment_intercept = true,
                rfx_basis = hcat(ones(6), RT_Z1, RT_Z2)
            )
            mu, tau = ch.mu, ch.tau
            rng = StableRNG(42)
            transform = mu.data.transform
            V0 = prep.tau0_var
            s2 = tau.leaf_covariance[1, 1]
            exact = vcat(
                ls_leaf_count_prior(RT_X, mu.data.cutpoints, 0.95, 2.0, 2, 4),
                repeat(ls_leaf_count_prior(RT_X, tau.data.cutpoints, 0.95, 2.0, 2, 4), 3),
                ls_precision_moments(mu.model.nu / 2, mu.model.nu * mu.model.lambda / 2),
                [1.0, 1.0, 0.0], ones(3), zeros(3), ones(3), zeros(3),
                rt_ridge_exact(3, pairs, true)
            )
            function regenerate!()
                f = rt_mu_fit(ch)
                for i in 1:6
                    ch.ystar[i] = f[i] + ch.tau_fit[i] + ch.rfx_fit[i] +
                        sqrt(Float64(mu.sigma2)) * randn(rng)
                end
                set_response!(mu, Float64(transform.offset) .+ Float64(transform.scale) .* ch.ystar)
            end
            function stats()
                t = ch.tau0
                return vcat(
                    ls_indicators(ls_leafcount(mu.trees[1].tree), 4), rt_tree_sizes(tau),
                    [1 / mu.sigma2, 1 / mu.sigma2^2, t[1]^2 / V0, t[2]^2 / V0, t[1] * t[2] / V0],
                    rt_tree_moments(tau, t, s2, V0; a = 1), rt_tree_moments(tau, t, s2, V0; a = 2),
                    rt_ridge_stats(ch, V0, pairs)
                )
            end
            return (; ch, regenerate!, stats, exact, initial = nothing)
        end
        rt_run_config("(k)", make; nprob = 16, repaired = [:shift_only, :stale_rfx])
    end

    @testset "3(l). Geweke: probit, no intercept" begin
        make = function ()
            prep, ch = rt_chain(
                RT_Z1, RT_LABELS, StableRNG(51); tree_kw...,
                outcome = ProbitOutcome(; offset = 0.2)
            )
            mu, tau = ch.mu, ch.tau
            rng = StableRNG(52)
            o = Float64(mu.model.offset)
            s2 = tau.leaf_covariance[1, 1]
            exact = vcat(
                ls_leaf_count_prior(RT_X, mu.data.cutpoints, 0.95, 2.0, 2, 4),
                repeat(ls_leaf_count_prior(RT_X, tau.data.cutpoints, 0.95, 2.0, 2, 4), 3),
                ones(3), rt_ridge_exact(2, [(1, 2)], false)
            )
            function regenerate!()
                f = rt_mu_fit(ch)
                set_response!(
                    mu, [
                        o + f[i] + ch.tau_fit[i] + ch.rfx_fit[i] + randn(rng) > 0 ?
                            1.0 : 0.0 for i in 1:6
                    ]
                )
            end
            stats() = vcat(
                ls_indicators(ls_leafcount(mu.trees[1].tree), 4), rt_tree_sizes(tau),
                rt_tree_moments(tau, Float64[], s2, 1.0), rt_ridge_stats(ch, 1.0, [(1, 2)])
            )
            return (; ch, regenerate!, stats, exact, initial = nothing)
        end
        rt_run_config("(l)", make; nprob = 16, repaired = [:shift_only, :stale_rfx])
    end

    @testset "3(m). Geweke: Gaussian, no intercept, the half-Cauchy prognostic scale" begin
        make = function ()
            prep, ch = rt_chain(
                RT_Z1, RT_Y, StableRNG(71); tree_kw...,
                sample_leaf_scale_mu = :half_cauchy
            )
            mu, tau = ch.mu, ch.tau
            rng = StableRNG(72)
            transform = mu.data.transform
            s2 = tau.leaf_covariance[1, 1]
            exact = vcat(
                ls_leaf_count_prior(RT_X, mu.data.cutpoints, 0.95, 2.0, 2, 4),
                repeat(ls_leaf_count_prior(RT_X, tau.data.cutpoints, 0.95, 2.0, 2, 4), 3),
                ls_precision_moments(mu.model.nu / 2, mu.model.nu * mu.model.lambda / 2),
                ones(3), rt_ridge_exact(2, [(1, 2)], false)
            )
            function regenerate!()
                f = rt_mu_fit(ch)
                for i in 1:6
                    ch.ystar[i] = f[i] + ch.tau_fit[i] + ch.rfx_fit[i] +
                        sqrt(Float64(mu.sigma2)) * randn(rng)
                end
                set_response!(mu, Float64(transform.offset) .+ Float64(transform.scale) .* ch.ystar)
            end
            stats() = vcat(
                ls_indicators(ls_leafcount(mu.trees[1].tree), 4), rt_tree_sizes(tau),
                [1 / mu.sigma2, 1 / mu.sigma2^2], rt_tree_moments(tau, Float64[], s2, 1.0),
                rt_ridge_stats(ch, 1.0, [(1, 2)])
            )
            return (; ch, regenerate!, stats, exact, initial = nothing)
        end
        # The half-Cauchy expansion reads tau_fit and rfx_fit between the move
        # and the random effects: the shift-only and stale rfx_fit controls
        # change the chain (reported; > 15 is not required at this length).
        rt_run_config("(m)", make; nprob = 16, observed = [:shift_only, :stale_rfx])
    end

    @testset "4. pivot of the ridge coordinates on the workload, after the forest" begin
        data = rt_workload(20261204)
        n = length(data.z)
        for icpt in (true, false)
            prep = BART._bcf_prepare(
                data.X, data.z, data.y; propensity = data.p,
                ntrees_mu = 50, ntrees_tau = 20, treatment_intercept = icpt, groups = data.g,
                rfx_basis = hcat(ones(n), data.z), seed = 20261204, RT_PARENT...
            )
            @test prep.rfx_translation === :translation
            ch = BART._bcf_new_chain(prep, 1)
            d = icpt ? 2 : 1
            u = zeros(d)
            function hook(c)
                F, m = BART._bcf_ridge_conditional(c)
                u .= -(F.U * m)
            end
            for _ in 1:500
                BART._bcf_sweep!(ch)
            end
            pairs = [(a, b) for a in 1:d for b in (a + 1):d]
            function step!()
                BART._bcf_sweep!(ch; after_forest = hook)
                return vcat(u, u .^ 2, [u[a] * u[b] for (a, b) in pairs])
            end
            exact = vcat(zeros(d), ones(d), zeros(length(pairs)))
            estimate, mcse = ls_batch_means(step!, length(exact); batches = 40, len = 2_000)
            z = abs.(estimate .- exact) ./ mcse
            rt_report("pivot u ~ N(0, I), intercept $icpt", maximum(z))
            @test maximum(z) < RT_Z
            @test all(mcse .<= 0.05)
        end
    end

    @testset "5. detection of the directions" begin
        n = 6
        z = RT_Z1
        x = collect(0.0:5.0)
        ridge(W, B; coding = false) = BART._bcf_rfx_ridge(
            Matrix{Float64}(W),
            Matrix{Float64}(reshape(B, n, :)), coding
        )
        pairs(r) = r === nothing ? nothing : collect(zip(r.treatment, r.rfx))
        one = ones(n)
        @test pairs(ridge(hcat(one, z), z)) == [(1, 2)]
        @test pairs(ridge(reshape(z, n, 1), z)) == [(1, 1)]
        @test ridge(hcat(one, 2 .* z), z) === nothing
        @test pairs(ridge(hcat(one, z, z), z)) == [(1, 2), (1, 3)]
        @test ridge(hcat(one, 1 .- z), z) === nothing
        Z2 = hcat(RT_Z1, RT_Z2)
        @test pairs(ridge(hcat(one, RT_Z1, RT_Z2), Z2)) == [(1, 2), (2, 3)]
        @test pairs(ridge(hcat(one, RT_Z2), Z2)) == [(2, 2)]
        @test pairs(ridge(hcat(RT_Z2, one, RT_Z1), Z2)) == [(1, 3), (2, 1)]
        # An all-ones treatment column with the default basis.
        @test pairs(ridge(reshape(one, n, 1), hcat(one, x))) == [(1, 1)]
        # The values compared after the same conversion to Float64.
        base = (propensity = nothing, ntrees_mu = 1, ntrees_tau = 1, groups = RT_G, seed = 1)
        prep = BART._bcf_prepare(RT_X, z, RT_Y; base..., rfx_basis = Float32.(hcat(one, z)))
        @test prep.rfx_translation === :translation && pairs(prep.rfx_ridge) == [(1, 2)]
        prep = BART._bcf_prepare(RT_X, z .== 1.0, RT_Y; base..., rfx_basis = hcat(one, z))
        @test prep.rfx_translation === :translation && pairs(prep.rfx_ridge) == [(1, 2)]
        # bcf refuses a treatment column that never varies, so the all-ones
        # column found by the detection above is not reached through a fit.
        @test_throws ArgumentError BART._bcf_prepare(RT_X, hcat(one, x), RT_Y; base...)
        prep = BART._bcf_prepare(RT_X, z, RT_Y; base...)
        @test prep.rfx_translation === :none && prep.rfx_ridge === nothing
        prep = BART._bcf_prepare(
            RT_X, z, RT_Y; base..., rfx_basis = hcat(one, z),
            _rfx_translation = :none
        )
        @test prep.rfx_translation === :none && prep.rfx_ridge === nothing
        prep = BART._bcf_prepare(
            RT_X, z, RT_Y; propensity = nothing, ntrees_mu = 1,
            ntrees_tau = 1, seed = 1
        )
        @test prep.rfx_translation === :none
        # Adaptive coding: the three column pairs, at their smallest indices.
        for (W, pattern, cols) in (
                (hcat(one, z), :one_z, [1, 2]),
                (hcat(1 .- z, z), :omz_z, [1, 2]), (hcat(one, 1 .- z), :one_omz, [1, 2]),
                (hcat(z, x, one), :one_z, [3, 1]), (hcat(1 .- z, x, one, one), :one_omz, [3, 1]),
                (hcat(one, z, 1 .- z), :one_z, [1, 2]), (hcat(1 .- z, z, one), :one_z, [3, 2]),
            )
            r = ridge(W, z; coding = true)
            @test r.coding && r.pattern === pattern && r.rfx == cols && r.treatment == [1]
        end
        @test ridge(reshape(z, n, 1), z; coding = true) === nothing
        @test ridge(hcat(one, x), z; coding = true) === nothing
        # 1, z and 1 - z under a fixed z: the single pair on z.
        @test pairs(ridge(hcat(one, z, 1 .- z), z)) == [(1, 2)]
        # The coefficients of the coding pattern at a fixed coding.
        b0, b1 = -0.4, 0.9
        for (pattern, u) in ((:one_z, [b0, b1 - b0]), (:omz_z, [b0, b1]), (:one_omz, [b1, b0 - b1]))
            r = (coding = true, treatment = [1], rfx = [3, 1], pattern = pattern)
            A0, Ab, U = BART._bcf_ridge_directions(r, 1, 3, [b0, b1], false, false)
            @test size(A0) == (0, 1) && Ab == fill(-1.0, 1, 1)
            @test U[:, 1] == [u[2], 0.0, u[1]]
            A0, Ab, U = BART._bcf_ridge_directions(r, 1, 3, [b0, b1], true, true)
            @test A0 == [1.0 1.0] && Ab == [1.0 0.0] && U[:, 1] == zeros(3) &&
                U[:, 2] == [u[2], 0.0, u[1]]
            A0, Ab, U = BART._bcf_ridge_directions(r, 1, 3, [b0, b1], true, false)
            @test A0 == fill(1.0, 1, 1) && Ab == zeros(1, 1) && U[:, 1] == [u[2], 0.0, u[1]]
        end
        # A zero working parameter on a moved column is refused.
        prep, ch = rt_chain(RT_Z1, RT_Y, StableRNG(5); treatment_intercept = true)
        BART._bcf_sweep!(ch)
        ch.rfx.alpha[2] = 0.0
        @test_throws BART.NumericalStateError BART._bcf_ridge_conditional(ch)
        ch.rfx.alpha[2] = 0.5
        ch.rfx.alpha[1] = 0.0
        @test BART._bcf_ridge_conditional(ch)[1] isa Cholesky
    end

    @testset "6. fits without a direction" begin
        X = reshape(collect(range(0.0, 1.0; length = 40)), 40, 1)
        z = repeat([0.0, 1.0], 20)
        y = vec(X) .+ z .+ 0.1 .* cos.(1:40)
        g = repeat([1, 2, 3, 4], 10)
        base = (
            propensity = nothing, ntrees_mu = 3, ntrees_tau = 2, nsave = 6, nburn = 4,
            nchains = 2, seed = 9, groups = g,
        )
        same(a, b) = isequal(BART._fit_document(a)["fit"], BART._fit_document(b)["fit"])
        # Without a direction of the exact-column rules (`_ridge_detection =
        # :columns`; the last two bases have one in their column span, design
        # note specs/rfx-level-ridge-and-detection, which records `:span`).
        for (kw, Z, span) in (
                ((;), z, false), ((; treatment_intercept = true), z, false),
                ((; rfx_basis = hcat(ones(40), vec(X))), z, false),
                ((; rfx_basis = hcat(ones(40), 1 .- z), treatment_intercept = true), z, true),
                ((; adaptive_coding = true, rfx_basis = reshape(z, 40, 1)), z, true),
            )
            on = rt_fit(X, Z, y; base..., kw..., _ridge_detection = :columns)
            off = rt_fit(
                X, Z, y; base..., kw..., _ridge_detection = :columns,
                _rfx_translation = :none
            )
            @test on.rfx_translation === :none && off.rfx_translation === :none
            @test same(on, off)
            @test rt_fit(X, Z, y; base..., kw...).rfx_translation === (span ? :span : :none)
            # The switch suppresses the span's directions with a treatment
            # part too.
            span && @test same(rt_fit(X, Z, y; base..., kw..., _rfx_translation = :none), off)
        end
        # A matched basis changes the draws; the record says so.
        for kw in ((;), (; treatment_intercept = true), (; adaptive_coding = true))
            on = rt_fit(X, z, y; base..., kw..., rfx_basis = hcat(ones(40), z))
            off = rt_fit(
                X, z, y; base..., kw..., rfx_basis = hcat(ones(40), z),
                _rfx_translation = :none
            )
            @test on.rfx_translation === :translation && off.rfx_translation === :none
            @test on.rfx_effects != off.rfx_effects
        end
        # An all-ones treatment column is refused (the treatment never varies).
        @test_throws ArgumentError bcf(X, hcat(ones(40), vec(X)), y; base...)
        @test bcf(X, z, y; base...).rfx_translation === :none
        @test bcf(X, z, y; base..., groups = nothing).rfx_translation === :none
    end

    @testset "7. grow-from-root sweeps and drift" begin
        X = reshape(collect(range(0.0, 1.0; length = 40)), 40, 1)
        z = repeat([0.0, 1.0], 20)
        g = repeat([1, 2, 3, 4], 10)
        y = sin.(3 .* vec(X)) .+ (1 .+ vec(X)) .* z .+ 0.3 .* g .* z .+ 0.1 .* cos.(1:40)
        for icpt in (true, false)
            opts = (
                propensity = nothing, ntrees_mu = 4, ntrees_tau = 3, nsave = 5, nburn = 5,
                ngfr = 3, seed = 3, treatment_intercept = icpt, groups = g,
                rfx_basis = hcat(ones(40), z),
            )
            prep = BART._bcf_prepare(X, z, y; opts..., RT_PARENT...)
            ch = BART._bcf_new_chain(prep, 1)
            moves = Ref(0)
            counting(c) = (moves[] += 1; BART._bcf_translate_ridge!(c))
            drift(c) = maximum(abs.(rt_term(c, c.tau0) .+ rt_effects(c) .- c.tau_fit .- c.rfx_fit))
            for _ in 1:3
                BART._bcf_sweep!(ch, true; translate! = counting)
                @test drift(ch) <= 1.0e-12
                @test maximum(abs.(rt_term(ch, ch.tau0) .- ch.tau_fit)) <= 1.0e-12
                icpt && @test ch.icpt_fit == rt_icpt(ch)
            end
            @test moves[] == 3
            worst = 0.0
            for _ in 1:10_000
                BART._bcf_sweep!(ch)
                worst = max(worst, drift(ch))
            end
            REFERENCE_MODE.progress && println(
                stderr, "  bcf rfx translation, drift over ",
                "10,000 sweeps (intercept $icpt): ", worst
            )
            @test worst <= 1.0e-12
            f = bcf(X, z, y; opts...)
            @test f.rfx_translation === :translation && f.ngfr == 3
            @test f.tau0_update === (icpt ? :translation : :none)
        end
    end

    @testset "8. the stored draws' functionals under a translation along the ridge" begin
        X = reshape(collect(range(0.0, 1.0; length = 40)), 40, 1)
        z = repeat([0.0, 1.0], 20)
        g = repeat([1, 2, 3, 4], 10)
        y = sin.(3 .* vec(X)) .+ (1 .+ vec(X)) .* z .+ 0.3 .* g .* z .+ 0.2 .* cos.(1:40)
        Wobs = hcat(ones(40), z)
        fit = bcf(
            X, z, y; propensity = nothing, ntrees_mu = 4, ntrees_tau = 3, nsave = 6,
            nburn = 30, seed = 4, treatment_intercept = true, groups = g, rfx_basis = Wobs
        )
        @test fit.rfx_translation === :translation
        scale = Float64(fit.mu_data.transform.scale)
        # Translate every stored draw d along the ridge by c_d = (c_1, c_2):
        # tau_0 + A0 c, leaves - w_t Ab c (the implementation's weights on that
        # draw's trees), effects - scale U c (A0 = [1 1], Ab = [1 0],
        # U = [0 0; 0 1]).
        cs = [[0.7 * (-1)^d + 0.1d, -0.4 + 0.3d] for d in 1:6]
        A0, Ab, U = [1.0 1.0], [1.0 0.0], [0.0 0.0; 0.0 1.0]
        moved = deepcopy(fit)
        for d in eachindex(fit.tau_trees)
            trees = fit.tau_trees[d]
            w, _ = BART._bcf_translation_weights(trees)
            moved.tau0[:, d] .+= A0 * cs[d]
            for (t, tree) in enumerate(trees), leaf in BART.leaves(tree)
                moved.tau_coefficients[d][t][leaf] -= w[t] * (Ab * cs[d])[1]
            end
            for gg in axes(fit.rfx_effects, 2)
                moved.rfx_effects[:, gg, d] .-= scale .* (U * cs[d])
            end
        end
        close(a, b) = isapprox(a, b; atol = 1.0e-11, rtol = 1.0e-11)
        @test moved.tau0 != fit.tau0
        P(f, Z, W) = predict(f, X, Z; propensity = nothing, groups = g, rfx_basis = W, draws = true)
        @test close(P(moved, z, Wobs), P(fit, z, Wobs))
        @test close(fitted(moved), fitted(fit))
        # A counterfactual treatment with the basis evaluated at it.
        Znew = 1 .- z
        @test close(P(moved, Znew, hcat(ones(40), Znew)), P(fit, Znew, hcat(ones(40), Znew)))
        Zall = ones(40)
        @test close(P(moved, Zall, hcat(ones(40), Zall)), P(fit, Zall, hcat(ones(40), Zall)))
        # An inconsistent basis: the prediction shifts by scale (b'(A0 - Ab) c - W'U c),
        # here scale c_2 (1 - z_obs) (the draws are draws x 1 x rows).
        shift = [scale * cs[d][2] * (1 - z[i]) for d in 1:6, i in 1:40]
        @test size(P(fit, Zall, Wobs)) == (6, 1, 40)
        @test close(P(moved, Zall, Wobs), P(fit, Zall, Wobs) .+ reshape(shift, 6, 1, 40))
        @test close(
            predict(moved, X, Zall; propensity = nothing, groups = g, rfx_basis = Wobs),
            predict(fit, X, Zall; propensity = nothing, groups = g, rfx_basis = Wobs) .+
                vec(mean(shift; dims = 1))
        )
        @test moved.rfx_group_variance == fit.rfx_group_variance
        @test close(ate(moved), ate(fit) .+ [scale * (A0 * c .- Ab * c)[1] for c in cs])
        @test close(
            random_effects(moved),
            random_effects(fit) .- reshape(reduce(hcat, [scale .* (U * c) for c in cs]), 2, 1, 6)
        )
        # The refusals of cate_gp and potential_outcomes still hold.
        @test_throws BART.NotImplementedError cate_gp(fit, X, X; rng = StableRNG(3))
        @test_throws BART.NotImplementedError potential_outcomes(fit; rho = 0.0)
    end

    @testset "9. fit format 14" begin
        X = reshape(collect(range(0.0, 1.0; length = 40)), 40, 1)
        z = repeat([0.0, 1.0], 20)
        y = vec(X) .+ z .+ 0.1 .* cos.(1:40)
        g = repeat([1, 2, 3, 4], 10)
        base = (
            propensity = nothing, ntrees_mu = 3, ntrees_tau = 2, nsave = 6, nburn = 4,
            nchains = 2, seed = 9, groups = g,
        )
        same(a, b) = isequal(BART._fit_document(a)["fit"], BART._fit_document(b)["fit"])
        moved = bcf(X, z, y; base..., rfx_basis = hcat(ones(40), z))
        coded = bcf(
            X, z, y; base..., rfx_basis = hcat(1 .- z, z), adaptive_coding = true,
            treatment_intercept = true
        )
        plain = bcf(X, z, y; base...)
        bare = bcf(X, z, y; base..., groups = nothing)
        @test moved.rfx_translation === :translation && coded.rfx_translation === :translation
        @test plain.rfx_translation === :none && bare.rfx_translation === :none
        @test same(
            rt_fit(
                X, z, y; base..., rfx_basis = hcat(ones(40), z),
                _level_translation = :translation, _coding_update = :scale_shift
            ), moved
        )
        for fit in (moved, coded, plain, bare)
            back = BART._fit_from_document(BART._fit_document(fit))
            @test same(back, fit) && back.rfx_translation === fit.rfx_translation
        end
        document = BART._fit_document(moved)
        @test document["version"] == 16 == BART._FIT_FORMAT_VERSION
        @test BART._FIT_FORMAT_VERSIONS_READ == (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16)
        @test BART._FIELDS_ADDED[end - 2] == (14 => BART._FIELDS_ADDED_V14)
        @test Dict(t => first.(l) for (t, l) in BART._FIELDS_ADDED_V14) ==
            Dict("BCFFit" => ["rfx_translation"])
        # A format-13 record (also with [1 z]) loads with :none; nothing else
        # changes.
        for fit in (moved, coded, plain, bare)
            old = deepcopy(BART._fit_document(fit))
            old["version"] = 13
            BART._strip_added_fields!(old["fit"], 13)
            @test !haskey(old["fit"]["fields"], "rfx_translation")
            upgraded = BART._fit_from_document(old)
            @test upgraded.rfx_translation === :none
            @test isequal(upgraded.rfx_effects, fit.rfx_effects) &&
                upgraded.tau_coefficients == fit.tau_coefficients
        end
        # A format-13 record that already has the field is damaged.
        bad = deepcopy(document)
        bad["version"] = 13
        message(f) = try
            f()
            ""
        catch e
            e isa ArgumentError ? e.msg : sprint(showerror, e)
        end
        @test occursin(
            "older than version 14 has the field",
            message(() -> BART._fit_from_document(bad))
        )
        # A record claiming the move without random effects, with a basis that
        # matches nothing, or with an unknown value is refused.
        function corrupt(fit, value; basis = nothing)
            d = deepcopy(BART._fit_document(fit))
            d["fit"]["fields"]["rfx_translation"]["v"] = value
            if basis !== nothing
                d["fit"]["fields"]["rfx_basis"] = BART._encode_node(basis)
            end
            return d
        end
        for d in (
                corrupt(bare, "translation"), corrupt(plain, "translation"),
                corrupt(moved, "translation"; basis = hcat(ones(40), 2 .* z)),
                corrupt(moved, "joint"),
            )
            msg = message(() -> BART._fit_from_document(d))
            @test occursin("corrupt fit record", msg) && occursin("rfx_translation", msg)
        end
        # The check passes the genuine record with the basis written back.
        @test BART._fit_from_document(corrupt(moved, "translation"; basis = hcat(ones(40), z))).rfx_translation === :translation
        # The internal switch: refused by bcf, checked by _bcf_prepare.
        msg = message(
            () -> bcf(
                X, z, y; base..., rfx_basis = hcat(ones(40), z),
                _rfx_translation = :none
            )
        )
        @test occursin("_rfx_translation", msg) && occursin(":none", msg)
        @test_throws ArgumentError bcf(X, z, y; base..., _rfx_translation = :translation)
        @test_throws ArgumentError BART._bcf_prepare(X, z, y; base..., _rfx_translation = :joint)
    end

    @testset "11. threads" begin
        # A seeded two-chain fit with random slopes on z does not depend on the
        # number of threads (the move draws from each chain's own stream).
        code = """
        using BayesianAdditiveRegressionTrees
        X = reshape(collect(range(0.0, 1.0; length = 60)), 60, 1); z = repeat([0.0, 1.0], 30)
        g = repeat([1, 2, 3, 4, 5], 12)
        y = sin.(3 .* vec(X)) .+ (1 .+ vec(X)) .* z .+ 0.2 .* g .* z .+ 0.2 .* cos.(1:60)
        f = bcf(X, z, y; propensity = nothing, ntrees_mu = 4, ntrees_tau = 3, ngfr = 1,
            nsave = 8, nburn = 4, nchains = 2, seed = 11, treatment_intercept = true,
            groups = g, rfx_basis = hcat(ones(60), z))
        f.rfx_translation === :translation || error("rfx_translation")
        print(Threads.nthreads(), " ", join(string.(vcat(vec(f.tau0), vec(f.sigma),
            vec(f.rfx_effects), ate(f))), ","))
        """
        project = Base.active_project()
        outputs = map((1, 2)) do threads
            cmd = addenv(
                `$(Base.julia_cmd()) --project=$project -e $code`,
                "JULIA_NUM_THREADS" => string(threads)
            )
            read(cmd, String)
        end
        @test startswith(outputs[1], "1 ") && startswith(outputs[2], "2 ")
        @test outputs[1][3:end] == outputs[2][3:end] && length(outputs[1]) > 100
    end
end
