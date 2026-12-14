# The level translation and the coding scale and shift moves of `bcf`
# (design note specs/bcf-level-and-scale-moves, src/bcf.jl), and fit format
# 15 (`BCFFit.level_translation`, `BCFFit.coding_update`):
#
# A.  with an all-ones column j0 of the random-effects basis, one more
#     column c_L of the joint prior-only translation: prognostic leaves
#     + w^mu_t c_L, xi_{j0 g} - c_L / alpha_j0;
# B1. under adaptive coding, the scale move (b0, b1) -> c (b0, b1) with the
#     part of (tau_0, beta) that the likelihood sees scaled by 1/c (V-F; V-S1
#     scales every leaf and a sampled leaf variance), c^2 from its exact GIG
#     (or gamma) conditional;
# B2. the shift move (b0, b1) += e with the prognostic level (m) and the
#     random intercepts (n), a Gaussian step with the data.
#
# Checks, in the order of the note's test plan (section 6):
#
# 1. closed forms along each move in chain states (A against log pi, P and
#    the mean against D' Lam D; B1 called alone through `recode!`, per
#    variant, with its Jacobian and Haar factor; B2 called alone, with the
#    data), and the bookkeeping of each;
# 2. the prior invariance of B1 by iid prior draws through the package's own
#    kernel (`_bcf_coding_scale_kernel!`), with controls that must fail;
# 4. the kernel identities of A and B2 on every structure triple of three
#    treatment trees and pair of two prognostic trees of depth at most one,
#    with controls;
# 5. Geweke joint-distribution tests (a) to (h) with their controls;
# 6. pivots of A, B1 and B2 on the diagnostic's generator, after the forest;
# 7. the detection of the level column;
# 8. fits without a level column or adaptive coding take no new variate;
# 9. the stored draws' functionals under A and B1, and cate_gp;
# 10. fit format 15;
# 12. a seeded two-chain fit does not depend on the number of threads.
#
# (Item 3, the GIG sampler, is test/test_gig.jl; item 11, the mixing run, is
# an observation outside the suite.) Seeds are fixed and were not selected.
# Thresholds: 5 standard errors with a bound of 0.05 max(1, |exact|) on each
# Monte Carlo standard error; a control that must fail exceeds 3 x 5. Uses
# helpers of test_leaf_scale.jl (ls_*) and sampler_test_support.jl.

using LinearAlgebra: Symmetric, Cholesky, PosDefException, cholesky, I, dot, diagm
using Statistics: mean, var
using StableRNGs: StableRNG
using Random: Xoshiro

const LM_Z = 5.0
const LM_EULER = Base.MathConstants.eulergamma

# The six-row problem: one covariate, a binary treatment, three groups.
const LM_X = reshape(collect(0.0:5.0), 6, 1)
const LM_Z1 = [0.0, 1.0, 1.0, 0.0, 1.0, 0.0]
const LM_Z2 = [1.0, 0.0, 1.0, 1.0, 0.0, 0.0]
const LM_Y = [0.3, -0.2, 0.5, 0.1, -0.4, 0.2]
const LM_LABELS = [0.0, 1.0, 1.0, 0.0, 1.0, 0.0]
const LM_G = [1, 1, 2, 2, 3, 3]
const LM_W = [1.0, 2.0, 0.5, 1.5, 1.0, 0.8]
const LM_ONES = ones(6, 1)
const LM_ONE_Z = hcat(ones(6), LM_Z1)

# digamma at a positive half-integer or integer, by recurrence from
# psi(1/2) = -gamma - 2 log 2 and psi(1) = -gamma (no special functions).
function lm_digamma(x::Real)
    r = 2x
    (isinteger(r) && r >= 1) || error("lm_digamma needs a positive half-integer")
    v, y = isinteger(x) ? (-LM_EULER, 1.0) : (-LM_EULER - 2log(2.0), 0.5)
    while y < x
        v += 1 / y
        y += 1
    end
    return v
end

# A chain of `bcf` on the six-row problem with three treatment trees.
function lm_chain(Z, y, rng; kw...)
    opts = merge(
        (
            propensity = nothing, ntrees_mu = 2, ntrees_tau = 3, max_depth_mu = 2,
            max_depth_tau = 2, seed = 1, groups = LM_G, rfx_basis = LM_ONES,
        ), (; kw...)
    )
    prep = BART._bcf_prepare(LM_X, Z, y; opts...)
    mu, tau = prep.make_samplers(rng)
    return prep, BART._bcf_new_chain(prep, mu, tau)
end

# A whole fit through the internal entry points (the switches reach it).
function lm_fit(X, Z, y; kw...)
    prep = BART._bcf_prepare(X, Z, y; kw...)
    parts = BART._run_chains(c -> BART._bcf_run_chain(prep, c), prep.nchains)
    return BART._bcf_assemble(prep, parts)
end

lm_counts(sampler) = [count(Returns(true), BART.leaves(s.tree)) for s in sampler.trees]

# Sweep until both forests have unequal leaf counts.
function lm_unequal!(ch; max_sweeps = 4_000)
    for _ in 1:max_sweeps
        BART._bcf_sweep!(ch)
        tau_ok = length(unique(lm_counts(ch.tau))) > 1
        mu_ok = length(ch.mu.trees) == 1 || length(unique(lm_counts(ch.mu))) > 1
        tau_ok && mu_ok && return true
    end
    return false
end

# The working parameters of the random effects away from 0 and +-1 (state).
function lm_fix_alpha!(ch)
    st = ch.rfx
    st === nothing && return nothing
    for j in eachindex(st.alpha)
        if abs(st.alpha[j]) < 0.05 || abs(abs(st.alpha[j]) - 1) < 1.0e-3
            st.alpha[j] = isodd(j) ? 0.7 : -1.3
        end
    end
    BART._rfx_effects!(ch.rfx_fit, st)
    return nothing
end

# The prognostic fit at the training rows from the trees (`values[t][j]`, the
# j-th leaf of tree t, when given).
function lm_mu_trees(ch, values = nothing)
    f = zeros(length(ch.offset))
    for (t, state) in enumerate(ch.mu.trees), (j, leaf) in enumerate(BART.leaves(state.tree))
        v = values === nothing ? Float64(state.tree.value[leaf]) : values[t][j]
        for i in BART._node_rows(state, leaf)
            f[i] += v
        end
    end
    return f
end
lm_mu_values(ch) = [
    Float64[Float64(s.tree.value[l]) for l in BART.leaves(s.tree)]
        for s in ch.mu.trees
]

# The treatment forest at the training rows, one column per coefficient.
function lm_forest(ch, coefs = ch.tau.coefficients)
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
# The unit-basis forest (q = 1) from leaf values by tree.
function lm_unit_forest(ch, values)
    f = zeros(length(ch.offset))
    for (t, state) in enumerate(ch.tau.trees), (j, leaf) in enumerate(BART.leaves(state.tree))
        for i in BART._node_rows(state, leaf)
            f[i] += values[t][j]
        end
    end
    return f
end
# b_i'(tau_0 + tau(x_i)) recomputed, with the basis `B`.
function lm_term(ch, t0, coefs = ch.tau.coefficients; B = ch.tau.basis)
    F = lm_forest(ch, coefs)
    t = isempty(t0) ? zeros(size(B, 2)) : t0
    return [dot(B[i, :], t .+ F[i, :]) for i in axes(B, 1)]
end
function lm_effects(ch, xi = ch.rfx.xi, alpha = ch.rfx.alpha)
    st = ch.rfx
    return [
        sum(st.basis[i, j] * alpha[j] * xi[j, st.group[i]] for j in axes(xi, 1))
            for i in eachindex(st.group)
    ]
end
function lm_icpt(ch)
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
lm_bz(ch, coding = ch.coding) = [z == 1.0 ? coding[2] : coding[1] for z in ch.z]
lm_lambda(ch) = isempty(ch.tau.precision) ? ones(length(ch.offset)) : copy(ch.tau.precision)

function lm_report(label, z)
    REFERENCE_MODE.progress && println(
        stderr, "  bcf level/scale moves, ", label, ": ",
        z isa Real ? round(z; sigdigits = 3) : z
    )
    return nothing
end

# ─── Item 1: move A ─────────────────────────────────────────────────────────

# The dense coordinates of move A (tau_0; every treatment leaf, q each; every
# prognostic leaf; xi[j, g]), their prior precision Lam, the matrix D of the
# move's directions and the current point x.
function lm_dense_A(ch, A0, Ab, Am, U, w, wm, V0; xi_alpha = true)
    tau, mu, st = ch.tau, ch.mu, ch.rfx
    q = size(tau.basis, 2)
    k, G = size(st.xi)
    intercept = !isempty(ch.tau0)
    tblocks = [(t, l) for (t, s) in enumerate(tau.trees) for l in BART.leaves(s.tree)]
    mblocks = [(t, l) for (t, s) in enumerate(mu.trees) for l in BART.leaves(s.tree)]
    n0 = intercept ? q : 0
    nt = q * length(tblocks)
    nm = length(mblocks)
    dim = n0 + nt + nm + k * G
    d = size(Ab, 2)
    Lam = zeros(dim, dim)
    D = zeros(dim, d)
    x = zeros(dim)
    if intercept
        Lam[1:q, 1:q] = Matrix(1.0I, q, q) ./ V0
        D[1:q, :] = A0
        x[1:q] = ch.tau0
    end
    for (b, (t, l)) in enumerate(tblocks)
        rows = (n0 + q * (b - 1) + 1):(n0 + q * b)
        Lam[rows, rows] = tau.leaf_precision
        D[rows, :] = -w[t] .* Ab
        x[rows] = tau.coefficients[t][:, l]
    end
    tau2 = Float64(mu.tau2)
    for (b, (t, l)) in enumerate(mblocks)
        row = n0 + nt + b
        Lam[row, row] = 1 / tau2
        D[row, :] = wm[t] .* Am[1, :]
        x[row] = Float64(mu.trees[t].tree.value[l])
    end
    for j in 1:k, g in 1:G
        row = n0 + nt + nm + (j - 1) * G + g
        Lam[row, row] = 1 / st.s[j]
        D[row, :] = -U[j, :] ./ (xi_alpha ? st.alpha[j] : 1.0)
        x[row] = st.xi[j, g]
    end
    return (; Lam, D, x, tblocks, mblocks, n0, nt, nm, dim)
end

# Item 1 for move A in one chain state; returns the spread of log pi(x + D c)
# - log N(c; mean, P^{-1}) over five c, and checks the bookkeeping of the move.
function lm_A_closed_form(ch, V0)
    tau, mu, st = ch.tau, ch.mu, ch.rfx
    lm_fix_alpha!(ch)
    @test all(a -> !(a in (-1.0, 0.0, 1.0)), st.alpha)
    q = size(tau.basis, 2)
    k, G = size(st.xi)
    intercept = !isempty(ch.tau0)
    F, m, w, wm, A0, Ab, Am, U = BART._bcf_joint_conditional(ch)
    P = Matrix(F)
    d = size(P, 1)
    Lt, Lm = lm_counts(tau), lm_counts(mu)
    @test w ≈ (1 ./ Lt) ./ sum(1 ./ Lt) rtol = 1.0e-14
    @test wm ≈ (1 ./ Lm) ./ sum(1 ./ Lm) rtol = 1.0e-14
    @test Am[1, :] == [zeros(d - 1); 1.0] && U[:, end] == [
        j == ch.opts.level_column ? 1.0 : 0.0
            for j in 1:k
    ]
    dense = lm_dense_A(ch, A0, Ab, Am, U, w, wm, V0)
    Pd = dense.D' * dense.Lam * dense.D
    @test P ≈ Pd rtol = 1.0e-12
    md = -(Pd \ (dense.D' * dense.Lam * dense.x))
    @test isapprox(m, md; rtol = 1.0e-10, atol = 1.0e-12 * max(1.0, maximum(abs, md)))
    Sinv = tau.leaf_precision
    tau2 = Float64(mu.tau2)
    lambda = lm_lambda(ch)
    v = tau.sigma2
    values0 = lm_mu_values(ch)
    function logpi(c)
        t0 = intercept ? ch.tau0 .+ A0 * c : Float64[]
        db = Ab * c
        du = U * c
        dm = (Am * c)[1]
        coefs = [copy(b) for b in tau.coefficients]
        lp = intercept ? -sum(abs2, t0) / (2V0) : 0.0
        for (t, state) in enumerate(tau.trees), leaf in BART.leaves(state.tree)
            coefs[t][:, leaf] .-= w[t] .* db
            lp -= dot(coefs[t][:, leaf], Sinv * coefs[t][:, leaf]) / 2
        end
        vals = [vt .+ wm[t] * dm for (t, vt) in enumerate(values0)]
        lp -= sum(sum(abs2, vt) for vt in vals) / (2tau2)
        xi = [st.xi[j, g] - du[j] / st.alpha[j] for j in 1:k, g in 1:G]
        for j in 1:k
            lp -= sum(abs2, view(xi, j, :)) / (2 * st.s[j])
        end
        resid = ch.ystar .- lm_mu_trees(ch, vals) .- lm_term(ch, t0, coefs) .- lm_effects(ch, xi)
        return lp - sum(lambda .* resid .^ 2) / (2v)
    end
    lognormal(c) = -dot(c .- m, P * (c .- m)) / 2
    crng = StableRNG(2000 + d)
    cs = vcat([zeros(d)], [2.0 .* randn(crng, d) for _ in 1:4])
    vals = [logpi(c) - lognormal(c) for c in cs]
    spread = maximum(abs.(vals .- vals[1]))
    @test spread <= 1.0e-11 * max(1.0, abs(vals[1]))
    # The bookkeeping of the move.
    before = ch.mu_fit .+ ch.tau_fit .+ ch.rfx_fit
    scale = max(1.0, maximum(abs, before), maximum(abs, ch.mu_fit))
    c = BART._bcf_translate_joint!(ch)
    @test length(c) == d
    trees = lm_mu_trees(ch)
    @test maximum(abs.(Float64.(mu.target .- mu.residual) .- trees)) <= 1.0e-12 * scale
    @test maximum(abs.(ch.mu_fit .- trees)) <= 1.0e-12 * scale
    @test maximum(abs.(ch.mu_fit .+ ch.tau_fit .+ ch.rfx_fit .- before)) <= 1.0e-12 * scale
    @test ch.rfx_fit == BART._rfx_effects!(zeros(length(ch.rfx_fit)), st)
    @test maximum(abs.(lm_term(ch, ch.tau0) .- ch.tau_fit)) <= 1.0e-12 * scale
    intercept && @test ch.icpt_fit == lm_icpt(ch)
    @test mu.magnitude >= maximum(abs, mu.residual)
    @test BART._check_residual!(mu, false) <= 1.0e-12 * scale
    return spread
end

# ─── Item 1: move B1 ────────────────────────────────────────────────────────

# The log prior of the coordinates B1 moves, at a state (coding, tau_0, the
# leaves by tree, the leaf variance), with the leaves' normalizers and, for a
# sampled leaf variance, its inverse-gamma density.
function lm_b1_logprior(coding, t0, values, s2, V0; ig = nothing)
    K = sum(length, values)
    lp = -(coding[1]^2 + coding[2]^2)
    isempty(t0) || (lp -= t0[1]^2 / (2V0))
    lp -= sum(sum(abs2, v) for v in values) / (2s2) + K * log(s2) / 2
    if ig !== nothing
        a, b = ig
        lp += -(a + 1) * log(s2) - b / s2
    end
    return lp
end

# Item 1 for B1 at the move's site (the `recode!` hook, after the coding's
# conditional draw): the closed form in its variant over five x, then B1
# alone through the package and its bookkeeping. Pushes the spread to `out`.
function lm_B1_check!(ch, variant, V0, out)
    tau = ch.tau
    sampled = BART._samples_leaf_variance(tau.model)
    shape = sampled ? Float64(tau.model.leaf_variance_shape) : NaN
    scale = sampled ? Float64(tau.model.leaf_variance_scale) : NaN
    ig = variant === :with_scale ? (shape, scale) : nothing
    s2 = tau.leaf_covariance[1, 1]
    values = BART._bcf_leaf_values(tau)
    K = sum(length, values)
    m = length(values)
    i0 = length(ch.tau0)
    @test K == sum(lm_counts(tau))
    cond = BART._bcf_scale_conditional(
        ch.coding, ch.tau0, values, s2, V0, variant;
        shape = shape, scale = scale
    )
    @test cond.K == K && cond.m == m && cond.i0 == i0
    variant === :projected && @test cond.r == K - m + 1
    lambda = lm_lambda(ch)
    v = tau.sigma2
    base = ch.ystar .- ch.mu_fit .- ch.rfx_fit
    function at(x)
        coding, t0, vals = copy(ch.coding), copy(ch.tau0), deepcopy(values)
        c, s2n = BART._bcf_scale_apply!(coding, t0, vals, x, cond, s2)
        T = lm_unit_forest(ch, vals) .+ (isempty(t0) ? 0.0 : t0[1])
        loglik = -sum(lambda .* (base .- lm_bz(ch, coding) .* T) .^ 2) / (2v)
        lp = lm_b1_logprior(coding, t0, vals, s2n, V0; ig = ig)
        jac = if variant === :with_scale
            (2 - K - i0 - 2) * log(c) - log(c) - log(2c)
        else
            (2 - cond.r) * log(c) - log(c) - log(2c)
        end
        lgig = (cond.lambda - 1) * log(x) - (cond.chi / x + cond.psi * x) / 2
        return (lp + loglik + jac - lgig, loglik)
    end
    xs = [0.31, 0.77, 1.0, 1.6, 3.2]
    pairs = at.(xs)
    vals = first.(pairs)
    lls = last.(pairs)
    spread = maximum(abs.(vals .- vals[1]))
    @test spread <= 1.0e-11 * max(1.0, abs(vals[1]))
    @test maximum(abs.(lls .- lls[1])) <= 1.0e-12 * max(1.0, abs(lls[1]))
    push!(out, spread)
    # B1 alone through the package, and its bookkeeping.
    tau_fit = copy(ch.tau_fit)
    c = BART._bcf_coding_scale!(ch; variant = variant)
    @test c > 0
    T = lm_unit_forest(ch, BART._bcf_leaf_values(tau)) .+ (i0 == 1 ? ch.tau0[1] : 0.0)
    sc = max(1.0, maximum(abs, tau_fit))
    @test ch.tau_fit == tau_fit
    @test maximum(abs.(lm_bz(ch) .* T .- ch.tau_fit)) <= 1.0e-12 * sc
    @test maximum(abs.(ch.unit_fit .- T)) <= 1.0e-12 * max(1.0, maximum(abs, T))
    @test tau.basis[:, 1] == lm_bz(ch)
    i0 == 1 && @test ch.icpt_fit == [b * ch.tau0[1] for b in lm_bz(ch)]
    if variant === :with_scale
        s2n = tau.leaf_covariance[1, 1]
        @test s2n ≈ s2 / c^2 rtol = 1.0e-14
        @test tau.leaf_precision[1, 1] == 1 / s2n && tau.logdet_covariance == log(s2n)
    else
        @test tau.leaf_covariance[1, 1] == s2
    end
    return nothing
end

# ─── Item 1: move B2 ────────────────────────────────────────────────────────

# The dense coordinates of B2 (b0, b1, every prognostic leaf, xi[j0, g]), their
# prior precision, the data design of the row means, D, and x.
function lm_dense_B2(ch, wm, n_on; T = ch.unit_fit)
    mu, st = ch.mu, ch.rfx
    mblocks = [(t, l) for (t, s) in enumerate(mu.trees) for l in BART.leaves(s.tree)]
    j0 = ch.opts.level_column
    G = n_on ? size(st.xi, 2) : 0
    nm = length(mblocks)
    dim = 2 + nm + G
    d = n_on ? 3 : 2
    n = length(ch.offset)
    Lam = zeros(dim, dim)
    D = zeros(dim, d)
    Xd = zeros(n, dim)
    x = zeros(dim)
    Lam[1, 1] = Lam[2, 2] = 2.0
    D[1, 1] = D[2, 1] = 1.0
    x[1:2] = ch.coding
    for i in 1:n
        Xd[i, ch.z[i] == 1.0 ? 2 : 1] = T[i]
    end
    tau2 = Float64(mu.tau2)
    for (b, (t, l)) in enumerate(mblocks)
        Lam[2 + b, 2 + b] = 1 / tau2
        D[2 + b, 2] = wm[t]
        x[2 + b] = Float64(mu.trees[t].tree.value[l])
        for i in BART._node_rows(mu.trees[t], l)
            Xd[i, 2 + b] = 1.0
        end
    end
    if n_on
        for g in 1:G
            row = 2 + nm + g
            Lam[row, row] = 1 / st.s[j0]
            D[row, 3] = 1 / st.alpha[j0]
            x[row] = st.xi[j0, g]
        end
        for i in 1:n
            Xd[i, 2 + nm + st.group[i]] = st.alpha[j0] * st.basis[i, j0]
        end
    end
    return (; Lam, D, Xd, x, mblocks, dim, nm)
end

# Item 1 for B2 alone at the move's site; returns the spread and checks the
# bookkeeping.
function lm_B2_check!(ch, out; with_n = true)
    tau, mu, st = ch.tau, ch.mu, ch.rfx
    lm_fix_alpha!(ch)
    F, m, wm, n_on = BART._bcf_shift_conditional(ch; with_n = with_n)
    P = Matrix(F)
    d = size(P, 1)
    @test d == (n_on ? 3 : 2)
    lambda = lm_lambda(ch)
    v = tau.sigma2
    T = lm_unit_forest(ch, BART._bcf_leaf_values(tau)) .+ (isempty(ch.tau0) ? 0.0 : ch.tau0[1])
    @test maximum(abs.(ch.unit_fit .- T)) <= 1.0e-12 * max(1.0, maximum(abs, T))
    dense = lm_dense_B2(ch, wm, n_on; T = T)
    Dd, Lam, Xd = dense.D, dense.Lam, dense.Xd
    Q = Lam .+ Xd' * ((lambda ./ v) .* Xd)
    @test P ≈ Dd' * Q * Dd rtol = 1.0e-12
    res = ch.ystar .- lm_mu_trees(ch) .- (st === nothing ? 0.0 : lm_effects(ch)) .-
        lm_bz(ch) .* T
    rd = Dd' * (Xd' * ((lambda ./ v) .* res) .- Lam * dense.x)
    @test isapprox(P * m, rd; rtol = 1.0e-10, atol = 1.0e-12 * max(1.0, maximum(abs, rd)))
    values0 = lm_mu_values(ch)
    tau2 = Float64(mu.tau2)
    j0 = ch.opts.level_column
    function logpi(c)
        coding = ch.coding .+ c[1]
        vals = [vt .+ wm[t] * c[2] for (t, vt) in enumerate(values0)]
        lp = -sum(abs2, coding) - sum(sum(abs2, vt) for vt in vals) / (2tau2)
        mean = ch.ystar .- lm_mu_trees(ch, vals) .- lm_bz(ch, coding) .* T
        if st !== nothing
            xi = copy(st.xi)
            n_on && (xi[j0, :] .+= c[3] / st.alpha[j0])
            for j in axes(xi, 1)
                lp -= sum(abs2, view(xi, j, :)) / (2 * st.s[j])
            end
            mean .-= lm_effects(ch, xi)
        end
        return lp - sum(lambda .* mean .^ 2) / (2v)
    end
    lognormal(c) = -dot(c .- m, P * (c .- m)) / 2
    crng = StableRNG(3000 + d)
    cs = vcat([zeros(d)], [0.8 .* randn(crng, d) for _ in 1:4])
    vals = [logpi(c) - lognormal(c) for c in cs]
    spread = maximum(abs.(vals .- vals[1]))
    @test spread <= 1.0e-11 * max(1.0, abs(vals[1]))
    push!(out, spread)
    # B2 through the package, and its bookkeeping.
    before = ch.mu_fit .+ ch.tau_fit .+ ch.rfx_fit
    scale = max(1.0, maximum(abs, before), maximum(abs, ch.mu_fit))
    c = BART._bcf_coding_shift!(ch; with_n = with_n)
    @test length(c) == d
    @test ch.unit_fit == T || maximum(abs.(ch.unit_fit .- T)) <= 1.0e-12 * scale
    @test ch.tau_fit == [b * t for (b, t) in zip(lm_bz(ch), ch.unit_fit)]
    @test tau.basis[:, 1] == lm_bz(ch)
    isempty(ch.tau0) || @test ch.icpt_fit == [b * ch.tau0[1] for b in lm_bz(ch)]
    trees = lm_mu_trees(ch)
    @test maximum(abs.(Float64.(mu.target .- mu.residual) .- trees)) <= 1.0e-12 * scale
    @test maximum(abs.(ch.mu_fit .- trees)) <= 1.0e-12 * scale
    st === nothing || @test ch.rfx_fit == BART._rfx_effects!(zeros(length(ch.rfx_fit)), st)
    @test tau.residual ≈ ch.ystar .- ch.mu_fit .- ch.rfx_fit .- ch.tau_fit atol = 1.0e-12 * scale
    @test BART._check_residual!(mu, false) <= 1.0e-12 * scale
    return nothing
end

# ─── Item 2: iid prior draws through the package's kernel ───────────────────

# The statistics of the coordinates B1 moves under the prior (and their
# exact values): the coding, Bs, the within-tree energy, the level pivot,
# exchange pivots and their crosses with the level, tau_0, one tree's mean
# leaf, and with a sampled leaf variance 1/s2 and log s2. The crosses of the
# exchanges with the level are scale-free only with a fixed s2 (`crosses`).
function lm_iid_stats!(out, coding, t0, values, s2, V0; crosses = true)
    b0, b1 = coding
    Bs = b0^2 + b1^2
    m = length(values)
    L = length.(values)
    K = sum(L)
    means = [sum(v) / length(v) for v in values]
    within = sum(sum(abs2, values[t] .- means[t]) for t in 1:m)
    level = sum(means) + (isempty(t0) ? 0.0 : t0[1])
    H = sum(1 ./ L)
    vt = H * s2 + (isempty(t0) ? 0.0 : V0)
    k = 0
    put(x) = (k += 1; out[k] = x)
    put(b0^2); put(b1^2); put(b0 * b1); put(Bs); put(Bs^2); put(log(Bs))
    if K > m
        e = within / (s2 * (K - m))
        put(e); put(log(e)); put(Bs * e)
    end
    put(level^2 / vt); put(Bs * level^2 / vt)
    if m >= 4
        e12 = (means[1] - means[2]) / sqrt(s2 * (1 / L[1] + 1 / L[2]))
        e34 = (means[3] - means[4]) / sqrt(s2 * (1 / L[3] + 1 / L[4]))
        put(e12^2); put(e34^2)
        crosses && (put(e12 * level / sqrt(vt)); put(e34 * level / sqrt(vt)))
    end
    isempty(t0) || put(t0[1]^2 / V0)
    put(means[m]^2 / (s2 / L[m]))
    return k
end
function lm_iid_exact(L, i0, s2, V0; ig = nothing)
    m = length(L)
    K = sum(L)
    vt = sum(1 ./ L) * s2 + (i0 == 1 ? V0 : 0.0)
    out = [0.5, 0.5, 0.0, 1.0, 2.0, -LM_EULER]
    if K > m
        k = K - m
        append!(out, [1.0, lm_digamma(k / 2) + log(2 / k), 1.0])
    end
    append!(out, [1.0, 1.0])
    if m >= 4
        cov(a, b) = s2 * (1 / L[a] - 1 / L[b]) / sqrt(s2 * (1 / L[a] + 1 / L[b]) * vt)
        append!(out, [1.0, 1.0])
        ig === nothing && append!(out, [cov(1, 2), cov(3, 4)])
    end
    i0 == 1 && push!(out, 1.0)
    push!(out, 1.0)
    if ig !== nothing
        a, b = ig
        append!(out, [a / b, log(b) - lm_digamma(a)])
    end
    return out
end

# N iid prior draws, one move each (`move!(rng, coding, t0, values, s2)`
# returning the new s2), and the worst |z| of the statistics after the move.
function lm_iid_run(move!, L, i0, s2fixed, V0; N, seed, ig = nothing)
    rng = StableRNG(seed)
    exact = lm_iid_exact(L, i0, s2fixed, V0; ig = ig)
    nstat = length(exact)
    sums = zeros(nstat)
    sq = zeros(nstat)
    buf = zeros(nstat)
    coding = zeros(2)
    t0 = zeros(i0)
    values = [zeros(l) for l in L]
    for _ in 1:N
        # s2 from its inverse-gamma prior with shape 3/2: b / (chi^2_3 / 2).
        s2 = ig === nothing ? s2fixed :
            ig[2] / ((randn(rng)^2 + randn(rng)^2 + randn(rng)^2) / 2)
        coding[1] = sqrt(0.5) * randn(rng)
        coding[2] = sqrt(0.5) * randn(rng)
        i0 == 1 && (t0[1] = sqrt(V0) * randn(rng))
        for v in values, j in eachindex(v)
            v[j] = sqrt(s2) * randn(rng)
        end
        s2 = move!(rng, coding, t0, values, s2)
        k = lm_iid_stats!(buf, coding, t0, values, s2, V0; crosses = ig === nothing)
        if ig !== nothing
            buf[k + 1] = 1 / s2
            buf[k + 2] = log(s2)
            k += 2
        end
        @assert k == nstat
        sums .+= buf
        sq .+= buf .^ 2
    end
    est = sums ./ N
    se = sqrt.(max.(sq ./ N .- est .^ 2, 0.0) ./ N)
    z = abs.(est .- exact) ./ se
    return maximum(z), all(se .<= 0.05 .* max.(1.0, abs.(exact)))
end

# ─── Item 4: kernel identities on every small structure ─────────────────────

# Replace the treatment trees by stumps or one split at `splits_tau[t]` (0: a
# stump) and the prognostic trees likewise; zero leaves.
function lm_set_structures!(ch, splits_tau, splits_mu)
    tau, mu = ch.tau, ch.mu
    q = size(tau.basis, 2)
    for (t, split) in enumerate(splits_tau)
        tree = Tree{Float64}(; capacity = 3)
        split > 0 && grow!(tree, 1, 1, split)
        tau.trees[t] = BART.TreeState(tree, tau.data, tau.prior)
        tau.coefficients[t] = zeros(q, length(tau.trees[t].tree.value))
    end
    for (t, split) in enumerate(splits_mu)
        tree = Tree{Float64}(; capacity = 3)
        split > 0 && grow!(tree, 1, 1, split)
        mu.trees[t] = BART.TreeState(tree, mu.data, mu.prior)
    end
    return ch
end

# Set the coordinates of move A (the order of `lm_dense_A`) to x.
function lm_set_A!(ch, dense, x)
    tau, mu, st = ch.tau, ch.mu, ch.rfx
    q = size(tau.basis, 2)
    k, G = size(st.xi)
    isempty(ch.tau0) || (ch.tau0 .= x[1:q])
    for (b, (t, l)) in enumerate(dense.tblocks)
        tau.coefficients[t][:, l] = x[(dense.n0 + q * (b - 1) + 1):(dense.n0 + q * b)]
    end
    for (b, (t, l)) in enumerate(dense.mblocks)
        mu.trees[t].tree.value[l] = x[dense.n0 + dense.nt + b]
    end
    for j in 1:k, g in 1:G
        st.xi[j, g] = x[dense.n0 + dense.nt + dense.nm + (j - 1) * G + g]
    end
    return ch
end

# The kernel identity of a Gaussian move x -> x + D c, c ~ N(M x + b, P^{-1}),
# on the model x ~ N(mpost, Q^{-1}): (A mpost + D b, A Q^{-1} A' + D P^{-1}
# D') with A = I + D M, to equal (mpost, Q^{-1}).
function lm_kernel(D, M, b, P, mpost, Qi)
    A = Matrix(1.0I, size(D, 1), size(D, 1)) .+ D * M
    return (A * mpost .+ D * b, A * Qi * A' .+ D * (P \ D'))
end
lm_close(a, b) = isapprox(a, b; atol = 1.0e-11, rtol = 1.0e-11)
lm_relerr(a, b) = maximum(abs.(a .- b)) / maximum(abs.(b))

# Item 4 for move A on one configuration: every structure triple of three
# treatment trees and pair of two prognostic trees of depth at most 1.
function lm_kernel_A(label, ch, V0; coupled = false, tau2_initial = nothing)
    tau, mu, st = ch.tau, ch.mu, ch.rfx
    q = size(tau.basis, 2)
    k, G = size(st.xi)
    icpt = !isempty(ch.tau0)
    B = copy(tau.basis)
    W = st.basis
    ncut = length(tau.data.cutpoints[1])
    lambda = lm_lambda(ch)
    v = tau.sigma2
    y = copy(ch.ystar)
    worst = 0.0
    ok = true
    n = 0
    fails = Dict{String, Vector{Float64}}()
    applicable = Dict{String, Int}()
    function control(name, Dk, Mk, bk, Pk, mpost, Qi)
        applicable[name] = get(applicable, name, 0) + 1
        mk, lk = lm_kernel(Dk, Mk, bk, Pk, mpost, Qi)
        return (lm_close(mk, mpost) && lm_close(lk, Qi)) ||
            push!(get!(fails, name, Float64[]), lm_relerr(lk, Qi))
    end
    for s1 in 0:ncut, s2 in 0:ncut, s3 in 0:ncut, m1 in 0:ncut, m2 in 0:ncut
        n += 1
        lm_set_structures!(ch, (s1, s2, s3), (m1, m2))
        F0, _, w, wm, A0, Ab, Am, U = BART._bcf_joint_conditional(ch)
        P = Matrix(F0)
        dense = lm_dense_A(ch, A0, Ab, Am, U, w, wm, V0)
        dim, Lam, D = dense.dim, dense.Lam, dense.D
        Xz = zeros(6, dim)
        for i in 1:6
            icpt && (Xz[i, 1:q] = B[i, :])
            for j in 1:k
                Xz[i, dense.n0 + dense.nt + dense.nm + (j - 1) * G + st.group[i]] = st.alpha[j] * W[i, j]
            end
        end
        for (b, (t, l)) in enumerate(dense.tblocks), i in BART._node_rows(tau.trees[t], l)
            Xz[i, (dense.n0 + q * (b - 1) + 1):(dense.n0 + q * b)] = B[i, :]
        end
        for (b, (t, l)) in enumerate(dense.mblocks), i in BART._node_rows(mu.trees[t], l)
            Xz[i, dense.n0 + dense.nt + b] = 1.0
        end
        ok &= maximum(abs.(Xz * D)) <= 1.0e-13
        Q = Lam .+ Xz' * (lambda .* Xz) ./ v
        Qi = inv(Symmetric(Q))
        mpost = Qi * (Xz' * (lambda .* y) ./ v)
        # The implementation's conditional mean as a linear map x -> M x.
        function meanmap()
            M = zeros(size(P, 1), dim)
            for col in 1:dim
                e = zeros(dim)
                e[col] = 1.0
                lm_set_A!(ch, dense, e)
                M[:, col] = BART._bcf_joint_conditional(ch)[2]
            end
            return M
        end
        M = meanmap()
        zb = zeros(size(P, 1))
        am, lhs = lm_kernel(D, M, zb, P, mpost, Qi)
        ok &= lm_close(am, mpost) && lm_close(lhs, Qi)
        worst = max(worst, lm_relerr(lhs, Qi))
        gibbs(Dk) = (Pk = Dk' * Lam * Dk; (-(Pk \ (Dk' * Lam)), Pk))
        # Controls, each required to break the identity where it applies.
        Dx = lm_dense_A(ch, A0, Ab, Am, U, w, wm, V0; xi_alpha = false).D
        Mx, Px = gibbs(Dx)
        control("xi units", Dx, Mx, zb, Px, mpost, Qi)
        if length(unique(lm_counts(mu))) > 1
            Du = lm_dense_A(
                ch, A0, Ab, Am, U, w, fill(1 / length(mu.trees), length(mu.trees)),
                V0
            ).D
            control("uniform prognostic weights", Du, M, zb, P, mpost, Qi)
        end
        if tau2_initial !== nothing
            saved = mu.tau2
            mu.tau2 = tau2_initial
            P0 = Matrix(BART._bcf_joint_conditional(ch)[1])
            M0 = meanmap()
            mu.tau2 = saved
            control("tau2_mu from its initial value", D, M0, zb, P0, mpost, Qi)
        end
        if coupled
            d = size(P, 1)
            Pc = copy(P)
            Pc[1:(d - 1), d] .= 0.0
            Pc[d, 1:(d - 1)] .= 0.0
            control("coupling with D-2 dropped", D, Pc \ (P * M), zb, Pc, mpost, Qi)
        end
    end
    @test ok
    @test n == (ncut + 1)^5
    for (name, count) in applicable
        @test length(get(fails, name, Float64[])) == count
    end
    lm_report(
        "kernel identity A, $label", "$n structures, worst relative error " *
            "$(round(worst; sigdigits = 2)); controls " * join(
            [
                "$name broken on " *
                    "$(length(get(fails, name, Float64[])))/$c" for (name, c) in applicable
            ], ", "
        )
    )
    return nothing
end

# Item 4 for B2 on one configuration, with fixed treatment leaves (T held).
function lm_kernel_B2(label, ch; weighted)
    tau, mu, st = ch.tau, ch.mu, ch.rfx
    ncut = length(tau.data.cutpoints[1])
    lambda = lm_lambda(ch)
    v = tau.sigma2
    y = copy(ch.ystar)
    lrng = StableRNG(41)
    worst = 0.0
    ok = true
    n = 0
    fails = Dict{String, Int}()
    applicable = Dict{String, Int}()
    for s1 in 0:ncut, s2 in 0:ncut, s3 in 0:ncut, m1 in 0:ncut, m2 in 0:ncut
        n += 1
        lm_set_structures!(ch, (s1, s2, s3), (m1, m2))
        for (t, state) in enumerate(tau.trees), leaf in BART.leaves(state.tree)
            tau.coefficients[t][1, leaf] = 0.3 * randn(lrng)
        end
        BART._bcf_unit_fit!(ch.unit_fit, tau, ch.tau0)
        _, _, wm, n_on = BART._bcf_shift_conditional(ch)
        dense = lm_dense_B2(ch, wm, n_on)
        dim, Lam, D, Xd = dense.dim, dense.Lam, dense.D, dense.Xd
        function setx!(x)
            ch.coding .= x[1:2]
            for i in 1:6
                b = ch.z[i] == 1.0 ? x[2] : x[1]
                tau.basis[i, 1] = b
                ch.tau_fit[i] = b * ch.unit_fit[i]
            end
            for (b, (t, l)) in enumerate(dense.mblocks)
                mu.trees[t].tree.value[l] = x[2 + b]
            end
            ch.mu_fit .= lm_mu_trees(ch)
            return if n_on
                st.xi[ch.opts.level_column, :] .= x[(2 + dense.nm + 1):end]
                BART._rfx_effects!(ch.rfx_fit, st)
            end
        end
        setx!(zeros(dim))
        F0, b0 = BART._bcf_shift_conditional(ch)
        P = Matrix(F0)
        M = zeros(size(P, 1), dim)
        for col in 1:dim
            e = zeros(dim)
            e[col] = 1.0
            setx!(e)
            M[:, col] = BART._bcf_shift_conditional(ch)[2] .- b0
        end
        wl = lambda ./ v
        Q = Lam .+ Xd' * (wl .* Xd)
        Qi = inv(Symmetric(Q))
        mpost = Qi * (Xd' * (wl .* y))
        ok &= isapprox(P, D' * Q * D; rtol = 1.0e-12)
        am, lhs = lm_kernel(D, M, b0, P, mpost, Qi)
        ok &= lm_close(am, mpost) && lm_close(lhs, Qi)
        worst = max(worst, lm_relerr(lhs, Qi))
        function control(name, Qk, yk)
            applicable[name] = get(applicable, name, 0) + 1
            mk = Qk \ yk
            Pk = D' * Qk * D
            Mk = -(Pk \ (D' * Qk))
            bk = Pk \ (D' * Qk * mk)
            ak, lk = lm_kernel(D, Mk, bk, Pk, mpost, Qi)
            return (lm_close(ak, mpost) && lm_close(lk, Qi)) || (fails[name] = get(fails, name, 0) + 1)
        end
        control("P without the likelihood", Lam, zeros(dim))
        weighted && control("the weights ignored", Lam .+ Xd' * Xd ./ v, Xd' * y ./ v)
    end
    @test ok
    @test n == (ncut + 1)^5
    for (name, count) in applicable
        @test get(fails, name, 0) == count
    end
    lm_report(
        "kernel identity B2, $label", "$n structures, worst relative error " *
            "$(round(worst; sigdigits = 2)); controls " * join(
            [
                "$name broken on " *
                    "$(get(fails, name, 0))/$c" for (name, c) in applicable
            ], ", "
        )
    )
    return nothing
end

# ─── Item 5: Geweke ─────────────────────────────────────────────────────────

# The weights and level of the prognostic forest, independently of the
# package: w_t = (1/L_t)/H, h = 1/H, Lambda = sum_t w_t S_t.
function lm_level(mu)
    L = lm_counts(mu)
    H = sum(1 ./ L)
    S = [sum(Float64(s.tree.value[l]) for l in BART.leaves(s.tree)) for s in mu.trees]
    return sum((1 ./ L) ./ H .* S), 1 / H
end

const LM_TREE = (alpha_tau = 0.95, beta_tau = 2.0, rfx_shape = 2.0, rfx_scale = 1.0)

# A Geweke configuration: `make()` returns a fresh chain with its
# regeneration of the data, its statistics and their exact prior values.
function lm_geweke_make(; seed, Z = LM_Z1, y = LM_Y, probit = false, kw...)
    return function ()
        prep, ch = lm_chain(Z, y, StableRNG(seed); LM_TREE..., kw...)
        mu, tau, st, ve = ch.mu, ch.tau, ch.rfx, ch.ve
        rng = StableRNG(seed + 1)
        transform = mu.data.transform
        icpt = !isempty(ch.tau0)
        V0 = icpt ? prep.tau0_var : 1.0
        adaptive, arm = prep.adaptive_coding, prep.arm_variances
        sampled, hc = prep.tau_sampled, prep.half_cauchy
        j0 = prep.level_column
        o = probit ? Float64(mu.model.offset) : 0.0
        omega = isempty(ch.omega) ? ones(6) : copy(ch.omega)
        base = arm ? copy(ch.base) : omega
        mprior = ls_leaf_count_prior(LM_X, mu.data.cutpoints, 0.95, 2.0, 2, 4)
        tprior = ls_leaf_count_prior(LM_X, tau.data.cutpoints, 0.95, 2.0, 2, 4)
        noise = probit ? Float64[] :
            ls_precision_moments(mu.model.nu / 2, mu.model.nu * mu.model.lambda / 2)
        exact = vcat(repeat(mprior, length(mu.trees)), repeat(tprior, 3))
        nprob = length(exact)
        probit || append!(exact, noise)
        arm && append!(exact, noise)
        icpt && append!(exact, [1.0, 0.5])
        append!(exact, ones(3), ones(length(mu.trees)), [1.0])
        if st !== nothing
            append!(exact, repeat([1.0, 2.0, 1.0], size(st.xi, 1)))
            j0 === nothing || append!(exact, [1.0, 0.0])
        end
        adaptive && append!(exact, [0.5, 0.5, 0.0, 0.5, 2.0, -LM_EULER, 1.0])
        sampled && append!(
            exact, ls_precision_moments(
                tau.model.leaf_variance_shape,
                tau.model.leaf_variance_scale
            )
        )
        hc && append!(exact, [1.0, 1.0])
        ve === nothing || append!(
            exact, [
                prep.vshape / prep.vscale,
                prep.vshape * (prep.vshape + 1) / prep.vscale^2,
            ]
        )
        function regenerate!()
            f = Float64.(mu.target .- mu.residual)
            if probit
                set_response!(
                    mu, [
                        o + f[i] + ch.tau_fit[i] + ch.rfx_fit[i] + randn(rng) > 0 ?
                            1.0 : 0.0 for i in 1:6
                    ]
                )
                return nothing
            end
            for i in 1:6
                var = arm ? ch.arm_sigma2[ch.z[i] == 1.0 ? 2 : 1] / base[i] :
                    Float64(mu.sigma2) * (ve === nothing ? 1.0 : exp(ve.g[i])) / omega[i]
                ch.ystar[i] = f[i] + ch.tau_fit[i] + ch.rfx_fit[i] + sqrt(var) * randn(rng)
            end
            set_response!(mu, Float64(transform.offset) .+ Float64(transform.scale) .* ch.ystar)
            return nothing
        end
        function stats()
            out = Float64[]
            for s in mu.trees
                append!(out, ls_indicators(ls_leafcount(s.tree), 4))
            end
            for s in tau.trees
                append!(out, ls_indicators(ls_leafcount(s.tree), 4))
            end
            v0 = arm ? ch.arm_sigma2[1] : Float64(mu.sigma2)
            probit || append!(out, [1 / v0, 1 / v0^2])
            arm && append!(out, [1 / ch.arm_sigma2[2], 1 / ch.arm_sigma2[2]^2])
            icpt && append!(out, [ch.tau0[1]^2 / V0, ch.tau0[1] > 0])
            s2 = tau.leaf_covariance[1, 1]
            for (t, s) in enumerate(tau.trees)
                ls = collect(BART.leaves(s.tree))
                push!(out, sum(tau.coefficients[t][1, l]^2 for l in ls) / length(ls) / s2)
            end
            tau2 = Float64(mu.tau2)
            for s in mu.trees
                ls = collect(BART.leaves(s.tree))
                push!(out, sum(Float64(s.tree.value[l])^2 for l in ls) / length(ls) / tau2)
            end
            level, h = lm_level(mu)
            push!(out, level^2 / (h * tau2))
            if st !== nothing
                G = size(st.xi, 2)
                for j in axes(st.xi, 1)
                    append!(
                        out, [
                            st.alpha[j]^2, 1 / st.s[j],
                            mean(abs2, view(st.xi, j, :)) / st.s[j],
                        ]
                    )
                end
                if j0 !== nothing
                    a, s = st.alpha[j0], st.s[j0]
                    icm = a * mean(view(st.xi, j0, :))
                    vi = a^2 * s / G
                    append!(out, [icm^2 / vi, level * icm / sqrt(h * tau2 * vi)])
                end
            end
            if adaptive
                b0, b1 = ch.coding
                Bs = b0^2 + b1^2
                leaves2 = [
                    tau.coefficients[t][1, l]^2 / s2 for (t, s) in enumerate(tau.trees)
                        for l in BART.leaves(s.tree)
                ]
                append!(
                    out, [
                        b0^2, b1^2, b0 * b1, b1 > b0, Bs^2, log(Bs),
                        (b1 - b0)^2 * mean(leaves2),
                    ]
                )
            end
            sampled && append!(out, [1 / s2, 1 / s2^2])
            hc && append!(out, [ch.expansion[1]^2, ch.expansion[2]])
            if ve !== nothing
                vt = ve.trees[1].tree
                ls = collect(BART.leaves(vt))
                append!(
                    out, [
                        sum(exp(-vt.value[l]) for l in ls) / length(ls),
                        sum(exp(-2vt.value[l]) for l in ls) / length(ls),
                    ]
                )
            end
            return out
        end
        return (; ch, regenerate!, stats, exact, nprob)
    end
end

# B1 replicated in the test with the package's pieces, the conditional passed
# through `transform` (the identity: the package's move, draw for draw);
# `variant` and the leaf variance `s2` the conditional reads may be given
# (amendment 1's control: V-S2 reading the s2 from before V-S1).
function lm_scale!(
        ch, transform = identity; variant = BART._bcf_scale_variant(ch),
        s2 = ch.tau.leaf_covariance[1, 1]
    )
    tau = ch.tau
    values = BART._bcf_leaf_values(tau)
    V0 = isempty(ch.tau0) ? NaN : 1 / ch.tau0_precision
    sampled = BART._samples_leaf_variance(tau.model)
    shape = sampled ? Float64(tau.model.leaf_variance_shape) : NaN
    scale = sampled ? Float64(tau.model.leaf_variance_scale) : NaN
    cond = transform(
        BART._bcf_scale_conditional(
            ch.coding, ch.tau0, values, s2, V0, variant;
            shape = shape, scale = scale
        )
    )
    x = BART._bcf_scale_draw(tau.rng, cond)
    c, s2n = BART._bcf_scale_apply!(ch.coding, ch.tau0, values, x, cond, s2)
    BART._bcf_set_leaf_values!(tau, values)
    variant === :with_scale && BART._bcf_set_leaf_variance!(tau, s2n)
    for i in eachindex(ch.z)
        tau.basis[i, 1] = ch.z[i] == 1.0 ? ch.coding[2] : ch.coding[1]
    end
    BART._bcf_unit_fit!(ch.unit_fit, tau, ch.tau0)
    if !isempty(ch.tau0)
        for i in eachindex(ch.icpt_fit)
            ch.icpt_fit[i] = tau.basis[i, 1] * ch.tau0[1]
        end
    end
    return c
end
lm_haar(cond) = merge(cond, (lambda = cond.lambda + 0.5,))
lm_full_rank(cond) = merge(cond, (lambda = 1 - (cond.K + cond.i0) / 2,))

# B2 with the likelihood removed (zero precisions in its conditional).
function lm_shift_no_lik!(ch; with_n = true)
    p = ch.tau.precision
    saved = copy(p)
    resize!(p, length(ch.offset))
    fill!(p, 0.0)
    try
        BART._bcf_coding_shift!(ch; with_n = with_n)
    finally
        resize!(p, length(saved))
        copyto!(p, saved)
    end
    return nothing
end

function lm_xi_units!(ch)
    st = ch.rfx
    saved = copy(st.alpha)
    st.alpha .= 1.0
    try
        BART._bcf_translate_joint!(ch)
    finally
        st.alpha .= saved
    end
    BART._rfx_effects!(ch.rfx_fit, st)
    return nothing
end
function lm_stale_residual!(ch)
    saved = copy(ch.mu.residual)
    BART._bcf_translate_joint!(ch)
    ch.mu.residual .= saved
    return nothing
end

# The hooks (translate!, recode!) of a variant; `mode` the configuration's
# coding moves: :none (no adaptive coding), :all (the package's default
# path), :composed (the default path with a sampled scale: V-S1, V-S2, B2;
# amendment 1), :b1 (B1 alone) or :no_n (B2 without the random intercepts).
function lm_hooks(variant::Symbol, mode::Symbol)
    b2!(c) = mode in (:all, :composed) ? BART._bcf_coding_shift!(c) :
        mode === :no_n ? BART._bcf_coding_shift!(c; with_n = false) : nothing
    correct = mode in (:none, :all, :composed) ? nothing :
        (c -> (BART._bcf_coding_scale!(c); b2!(c)))
    variant === :correct && return (nothing, correct)
    if mode === :composed
        # The composition replicated (V-S1, then V-S2 re-reading the state),
        # and its two controls: V-S2 reading the s2 from before V-S1, and
        # the Haar factor omitted in V-S2.
        variant === :replica && return (
            nothing, c -> (
                lm_scale!(c; variant = :with_scale);
                lm_scale!(c; variant = :projected); b2!(c)
            ),
        )
        variant === :stale_s2_vs2 && return (
            nothing, c -> (
                s2 = c.tau.leaf_covariance[1, 1];
                lm_scale!(c; variant = :with_scale); lm_scale!(c; variant = :projected, s2 = s2);
                b2!(c)
            ),
        )
        variant === :haar_vs2 && return (
            nothing, c -> (
                lm_scale!(c; variant = :with_scale);
                lm_scale!(c, lm_haar; variant = :projected); b2!(c)
            ),
        )
        error("unknown variant $variant of the composed path")
    end
    variant === :replica && return (nothing, c -> (lm_scale!(c); b2!(c)))
    variant === :xi_units && return (lm_xi_units!, correct)
    variant === :stale_residual && return (lm_stale_residual!, correct)
    variant === :haar && return (nothing, c -> (lm_scale!(c, lm_haar); b2!(c)))
    variant === :full_rank && return (nothing, c -> (lm_scale!(c, lm_full_rank); b2!(c)))
    variant === :b2_no_lik && return (
        nothing, c -> (
            BART._bcf_coding_scale!(c);
            lm_shift_no_lik!(c; with_n = mode !== :no_n)
        ),
    )
    variant === :stale_icpt && return (
        nothing, c -> (
            saved = copy(c.icpt_fit);
            BART._bcf_coding_scale!(c); c.icpt_fit .= saved; b2!(c)
        ),
    )
    error("unknown variant $variant")
end

function lm_run_config(
        label, make; mode = :all, controls = Symbol[], raises = Symbol[],
        observed = Symbol[], reported = Symbol[], replicate = false
    )
    function run(variant; sequence = 0)
        cfg = make()
        tr, rc = lm_hooks(variant, mode)
        step!() = (
            BART._bcf_sweep!(cfg.ch; translate! = tr, recode! = rc); cfg.regenerate!();
            cfg.stats()
        )
        cfg.regenerate!()
        sequence > 0 && return [step!() for _ in 1:sequence]
        for _ in 1:2_000
            step!()
        end
        estimate, mcse = ls_batch_means(step!, length(cfg.exact); len = 5_000)
        return ls_worst(
            estimate, mcse, cfg.exact, 0.05 .* max.(1.0, abs.(cfg.exact));
            nprob = cfg.nprob
        )
    end
    zmax, bounded = run(:correct)
    lm_report("Geweke $label", zmax)
    @test zmax < LM_Z
    @test bounded
    reference = isempty(observed) && !replicate ? nothing : run(:correct; sequence = 1_000)
    replicate && @test run(:replica; sequence = 1_000) == reference
    for variant in controls
        zc = try
            first(run(variant))
        catch err
            err isa PosDefException || err isa BART.NumericalStateError || rethrow()
            lm_report(
                "Geweke $label, $variant (control, diverged: $(nameof(typeof(err))))",
                Inf
            )
            Inf
        end
        isfinite(zc) && lm_report("Geweke $label, $variant (control)", zc)
        @test zc > 3 * LM_Z
    end
    for variant in raises
        @test_throws BART.NumericalStateError run(variant)
        lm_report("Geweke $label, $variant (raised NumericalStateError, asserted)", "")
    end
    for variant in observed
        zc, _ = run(variant)
        lm_report("Geweke $label, $variant (observed, asserted to differ)", zc)
        @test run(variant; sequence = 1_000) != reference
    end
    for variant in reported
        zc, _ = run(variant)
        lm_report("Geweke $label, $variant (observed, not asserted)", zc)
    end
    return nothing
end

# ─── Item 6: pivots on the diagnostic's generator ───────────────────────────

# The diagnostic's data (lab diagnostics of 2026-12-05): n rows, 5
# covariates, mu(x) = 1 + 2 sin(pi x1) + x2^2, tau(x) = 1 + x3, propensity
# 0.3 + 0.4 x1, group intercepts N(0, 0.5^2), noise sd 1.
function lm_simulate(n, G; seed = 20261205)
    rng = Xoshiro(seed)
    X = rand(rng, n, 5)
    pihat = 0.3 .+ 0.4 .* X[:, 1]
    z = Float64.(rand(rng, n) .< pihat)
    mu = 1 .+ 2 .* sin.(pi .* X[:, 1]) .+ X[:, 2] .^ 2
    tau = 1 .+ X[:, 3]
    u = 0.5 .* randn(rng, G)
    g = rand(rng, 1:G, n)
    y = mu .+ tau .* z .+ u[g] .+ randn(rng, n)
    return (; X, z, pihat, g, y)
end

# The distribution function at x = 1 of the GIG conditional `cond` of x, by
# the trapezoidal rule on a grid of u = log x around the mode.
function lm_gig_cdf_at_one(cond)
    eta, a, b = cond.lambda, cond.chi / 2, cond.psi / 2
    h(u) = eta * u - a * exp(-u) - b * exp(u)
    mode = log((eta + sqrt(eta^2 + 4a * b)) / (2b))
    sd = 1 / sqrt(a * exp(-mode) + b * exp(mode))
    lo, hi = mode - 40sd, mode + 40sd
    0.0 <= lo && return 0.0
    0.0 >= hi && return 1.0
    grid = range(lo, hi; length = 8_001)
    hm = h(mode)
    f = exp.(h.(grid) .- hm)
    du = step(grid)
    total = du * (sum(f) - (f[1] + f[end]) / 2)
    k = searchsortedlast(grid, 0.0)
    below = du * (sum(view(f, 1:k)) - (f[1] + f[k]) / 2) +
        (0.0 - grid[k]) * (f[k] + exp(h(0.0) - hm)) / 2
    return below / total
end

@testset "bcf: the level translation and the coding moves (fit format 15)" begin
    k = 2.0
    fixed = 0.25 / (k^2 * 3)
    V = 0.7
    @testset "1(A). the level translation in closed form" begin
        spreads = Float64[]
        function state(Z, y, seed; kw...)
            prep, ch = lm_chain(Z, y, StableRNG(seed); k_tau = k, kw...)
            @test prep.level_translation === :translation && prep.level_column == 1
            @test lm_unequal!(ch)
            return prep, ch
        end
        v0(ch) = V / Float64(ch.mu.data.transform.scale)^2
        # The check at the move's site (the `translate!` hook, which it
        # replaces; it runs the package's move itself): after the half-Cauchy
        # block `mu_fit` is stale until the next sweep.
        function at_site(ch, V0)
            out = Float64[]
            BART._bcf_sweep!(ch; translate! = c -> push!(out, lm_A_closed_form(c, V0)))
            @test length(out) == 1
            return out[1]
        end
        # (i) W = [1], intercept on and off, weights and a variance forest.
        for icpt in (true, false)
            kw = icpt ? (; tau0_prior_variance = V) : (;)
            prep, ch = state(
                LM_Z1, LM_Y, icpt ? 11 : 12; treatment_intercept = icpt,
                weights = LM_W, ntrees_variance = 1, variance_min_leaf_n = 1,
                variance_max_depth = 2, kw...
            )
            @test prep.rfx_ridge === nothing
            push!(spreads, at_site(ch, v0(ch)))
        end
        # (ii) [1 z] with the intercept (the D-1 direction and the level).
        prep, ch = state(
            LM_Z1, LM_Y, 13; treatment_intercept = true, tau0_prior_variance = V,
            rfx_basis = LM_ONE_Z
        )
        @test prep.rfx_ridge !== nothing && !prep.rfx_ridge.coding
        push!(spreads, at_site(ch, v0(ch)))
        # (iii) Adaptive coding with [1 z] and [1 1-z] (D-2 coupled with the
        # level), intercept on and off.
        for (Wb, pattern) in ((LM_ONE_Z, :one_z), (hcat(ones(6), 1 .- LM_Z1), :one_omz)),
                icpt in (true, false)
            kw = icpt ? (; tau0_prior_variance = V) : (;)
            prep, ch = state(
                LM_Z1, LM_Y, 14; treatment_intercept = icpt, rfx_basis = Wb,
                sample_leaf_scale_tau = :half_normal, kw...
            )
            @test prep.rfx_ridge.pattern === pattern
            push!(spreads, at_site(ch, v0(ch)))
        end
        # (iv) Two treatment columns, [1 z1 z2], intercept.
        prep, ch = state(
            hcat(LM_Z1, LM_Z2), LM_Y, 15; treatment_intercept = true,
            tau0_prior_variance = V, rfx_basis = hcat(ones(6), LM_Z1, LM_Z2), weights = LM_W
        )
        push!(spreads, at_site(ch, v0(ch)))
        # (v) The inverse-gamma and (vi) half-Cauchy prognostic scales.
        prep, ch = state(LM_Z1, LM_Y, 16; sample_leaf_scale_mu = true)
        push!(spreads, at_site(ch, 1.0))
        prep, ch = state(LM_Z1, LM_Y, 17; sample_leaf_scale_mu = :half_cauchy)
        push!(spreads, at_site(ch, 1.0))
        # (vii) Probit with the intercept.
        prep, ch = state(
            LM_Z1, LM_LABELS, 18; treatment_intercept = true,
            tau0_prior_variance = V, outcome = ProbitOutcome(; offset = 0.2)
        )
        @test ch.scale == 1.0
        push!(spreads, at_site(ch, V))
        # A zero working parameter on the level column is refused.
        ch.rfx.alpha[1] = 0.0
        @test_throws BART.NumericalStateError BART._bcf_joint_conditional(ch)
        lm_report("closed form A, spreads", round.(spreads; sigdigits = 2))
    end

    @testset "1(B1). the coding scale move alone, per variant" begin
        spreads = Float64[]
        icpt_kw = (; treatment_intercept = true, tau0_prior_variance = V)
        cases = [
            ("V-F, intercept", LM_Y, (; adaptive_coding = true, icpt_kw...), :projected),
            ("V-F, no intercept", LM_Y, (; adaptive_coding = true), :projected),
            (
                "half-normal, intercept", LM_Y, (;
                    sample_leaf_scale_tau = :half_normal,
                    icpt_kw...,
                ), :projected,
            ),
            (
                "V-S1, intercept", LM_Y, (;
                    adaptive_coding = true, sample_leaf_scale_tau = true,
                    icpt_kw...,
                ), :with_scale,
            ),
            (
                "V-S1, no intercept", LM_Y, (;
                    adaptive_coding = true,
                    sample_leaf_scale_tau = true,
                ), :with_scale,
            ),
            (
                "V-S2, intercept", LM_Y, (;
                    adaptive_coding = true, sample_leaf_scale_tau = true,
                    icpt_kw...,
                ), :projected,
            ),
            (
                "V-S2, no intercept", LM_Y, (;
                    adaptive_coding = true,
                    sample_leaf_scale_tau = true,
                ), :projected,
            ),
            (
                "full-scale form (control), intercept", LM_Y, (;
                    adaptive_coding = true,
                    icpt_kw...,
                ), :full,
            ),
            (
                "probit", LM_LABELS, (;
                    adaptive_coding = true, icpt_kw...,
                    outcome = ProbitOutcome(; offset = 0.2),
                ), :projected,
            ),
            (
                "deeper trees", LM_Y, (;
                    adaptive_coding = true, icpt_kw..., alpha_tau = 0.95,
                    beta_tau = 1.0, max_depth_tau = 3,
                ), :projected,
            ),
        ]
        for (n, (label, y, kw, variant)) in enumerate(cases)
            prep, ch = lm_chain(LM_Z1, y, StableRNG(100 + n); k_tau = k, kw...)
            @test prep.coding_update ===
                (prep.tau_sampled ? :scale_shift_composed : :scale_shift)
            @test lm_unequal!(ch)
            if label == "deeper trees"
                # A tree with at least three leaves, and fewer leaves than
                # node slots (the leaf-versus-slot count).
                for _ in 1:4_000
                    maximum(lm_counts(ch.tau)) >= 3 && break
                    BART._bcf_sweep!(ch)
                end
                @test maximum(lm_counts(ch.tau)) >= 3
                @test sum(lm_counts(ch.tau)) < sum(size(b, 2) for b in ch.tau.coefficients)
            end
            V0 = isempty(ch.tau0) ? NaN : V / Float64(ch.mu.data.transform.scale)^2
            out = Float64[]
            for _ in 1:3
                BART._bcf_sweep!(ch; recode! = c -> lm_B1_check!(c, variant, V0, out))
            end
            @test length(out) == 3
            append!(spreads, out)
        end
        lm_report("closed form B1, spreads", round.(spreads; sigdigits = 2))
    end

    @testset "1(B2). the coding shift move alone, with the data" begin
        spreads = Float64[]
        cases = [
            (
                "weights, variance forest, intercept", LM_Y, (;
                    adaptive_coding = true,
                    treatment_intercept = true, weights = LM_W, ntrees_variance = 1,
                    variance_min_leaf_n = 1, variance_max_depth = 2,
                ), true,
            ),
            (
                "arm variances, weights", LM_Y, (;
                    adaptive_coding = true, arm_variances = true,
                    weights = LM_W,
                ), true,
            ),
            (
                "probit with its latents, intercept", LM_LABELS, (;
                    adaptive_coding = true,
                    treatment_intercept = true, outcome = ProbitOutcome(; offset = 0.2),
                ), true,
            ),
            (
                "half-Cauchy prognostic scale", LM_Y, (;
                    adaptive_coding = true,
                    sample_leaf_scale_mu = :half_cauchy,
                ), true,
            ),
            (
                "no random effects, weights", LM_Y, (;
                    adaptive_coding = true, weights = LM_W,
                    groups = nothing, rfx_basis = nothing,
                ), true,
            ),
            ("without n", LM_Y, (; adaptive_coding = true, treatment_intercept = true), false),
        ]
        for (n, (label, y, kw, with_n)) in enumerate(cases)
            prep, ch = lm_chain(LM_Z1, y, StableRNG(200 + n); k_tau = k, kw...)
            @test lm_unequal!(ch)
            out = Float64[]
            for _ in 1:3
                BART._bcf_sweep!(ch; recode! = c -> lm_B2_check!(c, out; with_n = with_n))
            end
            @test length(out) == 3
            append!(spreads, out)
            if ch.rfx !== nothing
                # A zero working parameter on the level column is refused.
                ch.rfx.alpha[1] = 0.0
                @test_throws BART.NumericalStateError BART._bcf_shift_conditional(ch)
                with_n || @test BART._bcf_shift_conditional(ch; with_n = false)[1] isa Cholesky
            end
        end
        lm_report("closed form B2, spreads", round.(spreads; sigdigits = 2))
    end

    @testset "2. prior invariance of B1, iid draws through the package's kernel" begin
        V0, s2, b_s = 0.8, 0.3, 0.4
        ig = (1.5, b_s)
        L4 = [1, 2, 3, 4]
        kernel(variant; ig = nothing) = function (rng, coding, t0, values, s)
            sh, sc = ig === nothing ? (NaN, NaN) : ig
            return BART._bcf_coding_scale_kernel!(
                rng, coding, t0, values, s, V0, variant;
                shape = sh, scale = sc
            )[2]
        end
        control(variant, transform; ig = nothing) = function (rng, coding, t0, values, s)
            sh, sc = ig === nothing ? (NaN, NaN) : ig
            cond = transform(
                BART._bcf_scale_conditional(
                    coding, t0, values, s, V0, variant;
                    shape = sh, scale = sc
                )
            )
            x = BART._bcf_scale_draw(rng, cond)
            return BART._bcf_scale_apply!(coding, t0, values, x, cond, s)[2]
        end
        one_coordinate(cond) = merge(cond, (lambda = cond.lambda - 0.5,))
        correct = [
            ("projected, L = (1,2,3,4), intercept", kernel(:projected), L4, 1, nothing),
            ("projected, L = (1,2,3,4), no intercept", kernel(:projected), L4, 0, nothing),
            ("full, L = (1,2,3,4), intercept", kernel(:full), L4, 1, nothing),
            ("full, L = (1,2,3,4), no intercept", kernel(:full), L4, 0, nothing),
            ("V-S1, L = (1,2,3,4), intercept (GIG)", kernel(:with_scale; ig = ig), L4, 1, ig),
            (
                "V-S1, L = (1,2,3,4), no intercept (gamma)", kernel(:with_scale; ig = ig), L4, 0,
                ig,
            ),
            ("projected, L = (1), intercept", kernel(:projected), [1], 1, nothing),
            ("projected, L = (1), no intercept", kernel(:projected), [1], 0, nothing),
            ("projected, L = (3), intercept", kernel(:projected), [3], 1, nothing),
            ("projected, L = (3), no intercept", kernel(:projected), [3], 0, nothing),
        ]
        for (n, (label, mv, L, i0, igp)) in enumerate(correct)
            z, bounded = lm_iid_run(mv, L, i0, s2, V0; N = 1_000_000, seed = 300 + n, ig = igp)
            lm_report("iid prior, $label", z)
            @test z < LM_Z
            @test bounded
        end
        controls = [
            ("projected, Haar omitted", control(:projected, lm_haar), L4, 1, nothing),
            (
                "projected, coding as one coordinate", control(:projected, one_coordinate), L4, 1,
                nothing,
            ),
            (
                "projected, full rank, intercept", control(:projected, lm_full_rank), L4, 1,
                nothing,
            ),
            (
                "projected, full rank, no intercept", control(:projected, lm_full_rank), L4, 0,
                nothing,
            ),
            ("full, Haar omitted", control(:full, lm_haar), L4, 0, nothing),
            ("V-S1 (GIG), Haar omitted", control(:with_scale, lm_haar; ig = ig), L4, 1, ig),
            ("V-S1 (gamma), Haar omitted", control(:with_scale, lm_haar; ig = ig), L4, 0, ig),
        ]
        for (n, (label, mv, L, i0, igp)) in enumerate(controls)
            z, _ = lm_iid_run(mv, L, i0, s2, V0; N = 200_000, seed = 400 + n, ig = igp)
            lm_report("iid prior, $label (control)", z)
            @test z > 3 * LM_Z
        end
        # The draw refuses a coding at zero and chi = 0 where the GIG needs it.
        cond = BART._bcf_scale_conditional(
            [0.0, 0.0], Float64[], [[0.1, 0.2]], s2, V0,
            :projected
        )
        @test_throws BART.NumericalStateError BART._bcf_scale_draw(StableRNG(1), cond)
        cond = BART._bcf_scale_conditional([0.3, 0.5], Float64[], [[0.0]], s2, V0, :projected)
        @test cond.chi == 0
        @test_throws BART.NumericalStateError BART._bcf_scale_draw(StableRNG(1), cond)
        @test_throws ArgumentError BART._bcf_scale_conditional(
            [0.3, 0.5], Float64[], [[0.1]],
            s2, V0, :with_scale
        )
        @test_throws ArgumentError BART._bcf_scale_conditional(
            [0.3, 0.5], Float64[], [[0.1]],
            s2, V0, :sign
        )
    end

    @testset "4. kernel identities on every small structure (depth at most 1)" begin
        a1, s1 = [0.7], [0.5]
        a2, s2v = [0.7, -1.3], [0.5, 0.8]
        a3, s3v = [0.7, -1.3, 1.6], [0.5, 0.8, 0.6]
        function setup(Z, seed; alpha, s, coding = nothing, kw...)
            prep, ch = lm_chain(
                Z, LM_Y, StableRNG(seed); max_depth_tau = 1, max_depth_mu = 1,
                weights = LM_W, adaptive_coding = coding !== nothing, kw...
            )
            BART._bcf_sweep!(ch)
            ch.rfx.alpha .= alpha
            ch.rfx.s .= s
            if coding !== nothing
                ch.coding .= coding
                for i in 1:6
                    ch.tau.basis[i, 1] = LM_Z1[i] == 1.0 ? coding[2] : coding[1]
                end
            end
            return prep, ch
        end
        icpt_kw = (; treatment_intercept = true, tau0_prior_variance = V)
        for icpt in (true, false)
            prep, ch = setup(LM_Z1, 21; alpha = a1, s = s1, (icpt ? icpt_kw : (;))...)
            lm_kernel_A("W = [1], intercept $icpt", ch, icpt ? prep.tau0_var : 1.0)
        end
        prep, ch = setup(LM_Z1, 22; alpha = a2, s = s2v, rfx_basis = LM_ONE_Z, icpt_kw...)
        lm_kernel_A("[1 z], intercept (D-1 and the level)", ch, prep.tau0_var)
        for Wb in (LM_ONE_Z, hcat(ones(6), 1 .- LM_Z1)), icpt in (true, false)
            prep, ch = setup(
                LM_Z1, 23; alpha = a2, s = s2v, rfx_basis = Wb,
                coding = [-0.4, 0.9], (icpt ? icpt_kw : (;))...
            )
            lm_kernel_A(
                "adaptive, basis $(Int.(Wb[1:2, :])), intercept $icpt (coupled)", ch,
                icpt ? prep.tau0_var : 1.0; coupled = true
            )
        end
        prep, ch = setup(
            hcat(LM_Z1, LM_Z2), 24; alpha = a3, s = s3v,
            rfx_basis = hcat(ones(6), LM_Z1, LM_Z2), icpt_kw...
        )
        lm_kernel_A("[1 z1 z2], intercept", ch, prep.tau0_var)
        # A sampled prognostic scale whose current value is not its initial one.
        prep, ch = setup(LM_Z1, 25; alpha = a1, s = s1, sample_leaf_scale_mu = true)
        initial = Float64(ch.mu.tau2)
        ch.mu.tau2 = 1.7 * initial
        lm_kernel_A("W = [1], inverse-gamma prognostic scale", ch, 1.0; tau2_initial = initial)
        # B2, called alone: adaptive coding with W = [1], with and without the
        # intercept, and without random effects.
        for icpt in (true, false), coding in ([-0.4, 0.9], [0.6, -1.1])
            prep, ch = setup(
                LM_Z1, 26; alpha = a1, s = s1, coding = coding,
                (icpt ? icpt_kw : (;))...
            )
            icpt && (ch.tau0[1] = 0.4)
            lm_kernel_B2("coding $coding, intercept $icpt", ch; weighted = true)
        end
        prep, ch = lm_chain(
            LM_Z1, LM_Y, StableRNG(27); max_depth_tau = 1, max_depth_mu = 1,
            adaptive_coding = true, groups = nothing, rfx_basis = nothing
        )
        BART._bcf_sweep!(ch)
        lm_kernel_B2("no random effects, no weights", ch; weighted = false)
    end

    @testset "5(a). Geweke: Gaussian, intercept, A, two prognostic trees" begin
        lm_run_config(
            "(a)", lm_geweke_make(; seed = 31, treatment_intercept = true);
            mode = :none, controls = [:xi_units], raises = [:stale_residual]
        )
    end

    @testset "5(b). Geweke: half-normal, intercept, all moves" begin
        lm_run_config(
            "(b)", lm_geweke_make(;
                seed = 41, ntrees_mu = 1, treatment_intercept = true,
                sample_leaf_scale_tau = :half_normal
            );
            controls = [:xi_units, :haar, :full_rank, :b2_no_lik], replicate = true
        )
    end

    @testset "5(b1). Geweke: half-normal, intercept, A and B1 alone" begin
        lm_run_config(
            "(b1)", lm_geweke_make(;
                seed = 45, ntrees_mu = 1,
                treatment_intercept = true, sample_leaf_scale_tau = :half_normal
            );
            mode = :b1, controls = [:full_rank], reported = [:stale_icpt]
        )
    end

    # (c) and (c2): the default path with a sampled scale, the composition
    # V-S1, V-S2, B2 (amendment 1), with its two controls; and the 5fb1954
    # kernel (V-S1, B2) through the explicit switch, with the Haar control
    # of V-S1.
    @testset "5(c). Geweke: inverse-gamma treatment scale, no intercept (composed; V-S1 gamma path)" begin
        lm_run_config(
            "(c)", lm_geweke_make(;
                seed = 51, ntrees_mu = 1, adaptive_coding = true,
                sample_leaf_scale_tau = true
            ); mode = :composed,
            controls = [:stale_s2_vs2, :haar_vs2], replicate = true
        )
        lm_run_config(
            "(c), V-S1 then B2", lm_geweke_make(;
                seed = 51, ntrees_mu = 1,
                adaptive_coding = true, sample_leaf_scale_tau = true,
                _coding_update = :scale_shift
            ); controls = [:haar], replicate = true
        )
    end

    @testset "5(c2). Geweke: inverse-gamma treatment scale, intercept (composed; V-S1 GIG path)" begin
        lm_run_config(
            "(c2)", lm_geweke_make(;
                seed = 55, ntrees_mu = 1, adaptive_coding = true,
                sample_leaf_scale_tau = true, treatment_intercept = true
            ); mode = :composed,
            controls = [:stale_s2_vs2, :haar_vs2], replicate = true
        )
        lm_run_config(
            "(c2), V-S1 then B2", lm_geweke_make(;
                seed = 55, ntrees_mu = 1,
                adaptive_coding = true, sample_leaf_scale_tau = true, treatment_intercept = true,
                _coding_update = :scale_shift
            ); controls = [:haar], replicate = true
        )
    end

    @testset "5(d). Geweke: half-Cauchy prognostic scale, adaptive, two prognostic trees" begin
        lm_run_config(
            "(d)", lm_geweke_make(;
                seed = 61, adaptive_coding = true,
                sample_leaf_scale_mu = :half_cauchy
            ); observed = [:stale_residual]
        )
    end

    @testset "5(e). Geweke: intercept, B2 without n" begin
        lm_run_config(
            "(e)", lm_geweke_make(;
                seed = 65, ntrees_mu = 1, adaptive_coding = true,
                treatment_intercept = true
            ); mode = :no_n
        )
    end

    @testset "5(f). Geweke: probit, adaptive, all moves" begin
        lm_run_config(
            "(f)", lm_geweke_make(;
                seed = 71, ntrees_mu = 1, y = LM_LABELS,
                probit = true, adaptive_coding = true, outcome = ProbitOutcome(; offset = 0.2)
            )
        )
    end

    @testset "5(g). Geweke: weights and a variance forest, adaptive, all moves" begin
        lm_run_config(
            "(g)", lm_geweke_make(;
                seed = 75, ntrees_mu = 1, adaptive_coding = true,
                weights = LM_W, ntrees_variance = 1, variance_min_leaf_n = 1,
                variance_max_depth = 2
            )
        )
    end

    @testset "5(g2). Geweke: arm variances and weights, adaptive, all moves" begin
        lm_run_config(
            "(g2)", lm_geweke_make(;
                seed = 79, ntrees_mu = 1, adaptive_coding = true,
                arm_variances = true, weights = LM_W
            )
        )
    end

    @testset "5(h). Geweke: [1 z], adaptive (D-2 coupled with the level), all moves" begin
        lm_run_config(
            "(h)", lm_geweke_make(;
                seed = 85, ntrees_mu = 1, adaptive_coding = true,
                rfx_basis = LM_ONE_Z
            )
        )
    end

    @testset "6. pivots of A, B1 and B2 on the diagnostic's generator, after the forest" begin
        data = lm_simulate(400, 5)
        prep = BART._bcf_prepare(
            data.X, data.z, data.y; propensity = data.pihat,
            groups = data.g, adaptive_coding = true, ntrees_mu = 50, ntrees_tau = 20,
            seed = 20261206
        )
        @test prep.level_translation === :translation && prep.coding_update === :scale_shift
        ch = BART._bcf_new_chain(prep, 1)
        s2 = ch.tau.leaf_covariance[1, 1]
        uA = zeros(1)
        uB = zeros(3)
        pit = Ref(0.0)
        function hook(c)
            # T from the leaves (unit_fit is stale here; the coding block
            # recomputes it later in the sweep).
            BART._bcf_unit_fit!(c.unit_fit, c.tau, c.tau0)
            F, m = BART._bcf_joint_conditional(c)
            uA .= -(F.U * m)
            F, m = BART._bcf_shift_conditional(c)
            uB .= -(F.U * m)
            cond = BART._bcf_scale_conditional(
                c.coding, c.tau0, BART._bcf_leaf_values(c.tau),
                s2, NaN, :projected
            )
            pit[] = lm_gig_cdf_at_one(cond)
            return nothing
        end
        for _ in 1:500
            BART._bcf_sweep!(ch)
        end
        pairs = [(1, 2), (1, 3), (2, 3)]
        function step!()
            BART._bcf_sweep!(ch; after_forest = hook)
            return vcat(
                uA, uA .^ 2, uB, uB .^ 2, [uB[a] * uB[b] for (a, b) in pairs],
                [pit[], pit[]^2]
            )
        end
        exact = vcat(0.0, 1.0, zeros(3), ones(3), zeros(3), [0.5, 1 / 3])
        estimate, mcse = ls_batch_means(step!, length(exact); batches = 40, len = 2_000)
        z = abs.(estimate .- exact) ./ mcse
        lm_report(
            "pivots after the forest (A, B2: N(0, I); B1: F(1) uniform), worst |z|",
            maximum(z)
        )
        lm_report("pivots, PIT mean and second moment", round.(estimate[(end - 1):end]; digits = 4))
        @test maximum(z) < LM_Z
        @test all(mcse[1:(end - 2)] .<= 0.05)
        @test all(mcse[(end - 1):end] .<= 0.01)
    end

    @testset "7. detection of the level column" begin
        lc(W) = BART._bcf_level_column(Matrix{Float64}(W))
        z, one = LM_Z1, ones(6)
        @test lc(LM_ONES) == 1
        @test lc(LM_ONE_Z) == 1
        @test lc(reshape(z, 6, 1)) === nothing
        @test lc(hcat(1 .- z, z)) === nothing
        @test lc(hcat(z, one, one)) == 2
        @test lc(hcat(z, 1.0 .+ 0 .* z, 2 .* one)) == 2
        @test lc(hcat(z, nextfloat.(one), 0.5 .* (one .+ one))) == 3
        base = (propensity = nothing, ntrees_mu = 1, ntrees_tau = 1, seed = 1)
        prep = BART._bcf_prepare(LM_X, z, LM_Y; base..., groups = LM_G)
        @test prep.level_column == 1 && prep.level_translation === :translation
        @test prep.coding_update === :none
        prep = BART._bcf_prepare(
            LM_X, z, LM_Y; base..., groups = LM_G,
            rfx_basis = Float32.(hcat(z, one))
        )
        @test prep.level_column == 2 && prep.level_translation === :translation
        prep = BART._bcf_prepare(
            LM_X, z, LM_Y; base..., groups = LM_G,
            rfx_basis = hcat(1 .- z, z)
        )
        # No all-ones column; the column span finds the level (fit format 16,
        # design note specs/rfx-level-ridge-and-detection), the exact-column
        # rule alone does not.
        @test prep.level_column === nothing && prep.level_translation === :span
        prep = BART._bcf_prepare(
            LM_X, z, LM_Y; base..., groups = LM_G,
            rfx_basis = hcat(1 .- z, z), _ridge_detection = :columns
        )
        @test prep.level_column === nothing && prep.level_translation === :none
        prep = BART._bcf_prepare(LM_X, z, LM_Y; base...)
        @test prep.level_column === nothing && prep.level_translation === :none
        prep = BART._bcf_prepare(
            LM_X, z, LM_Y; base..., groups = LM_G,
            _level_translation = :none
        )
        @test prep.level_column === nothing && prep.level_translation === :none
        prep = BART._bcf_prepare(LM_X, z, LM_Y; base..., adaptive_coding = true)
        @test prep.coding_update === :scale_shift
        prep = BART._bcf_prepare(LM_X, z, LM_Y; base..., sample_leaf_scale_tau = :half_normal)
        @test prep.coding_update === :scale_shift
        prep = BART._bcf_prepare(
            LM_X, z, LM_Y; base..., adaptive_coding = true,
            _coding_update = :conditional
        )
        @test prep.coding_update === :conditional
        prep = BART._bcf_prepare(LM_X, z, LM_Y; base..., _coding_update = :conditional)
        @test prep.coding_update === :none
    end

    @testset "8. fits that take no new move" begin
        X = reshape(collect(range(0.0, 1.0; length = 40)), 40, 1)
        z = repeat([0.0, 1.0], 20)
        y = vec(X) .+ z .+ 0.1 .* cos.(1:40)
        g = repeat([1, 2, 3, 4], 10)
        base = (
            propensity = nothing, ntrees_mu = 3, ntrees_tau = 2, nsave = 6, nburn = 4,
            nchains = 2, seed = 9,
        )
        off = (_level_translation = :none, _coding_update = :conditional)
        same(a, b) = isequal(BART._fit_document(a)["fit"], BART._fit_document(b)["fit"])
        # Without random effects with an all-ones column and without adaptive
        # coding the switches change nothing: no new variate is drawn.
        for kw in (
                (;), (; treatment_intercept = true), (; groups = g, rfx_basis = X),
                (; groups = g, rfx_basis = reshape(z, 40, 1), treatment_intercept = true),
                (; sample_leaf_scale_mu = :half_cauchy, sample_leaf_scale_tau = true),
            )
            on = bcf(X, z, y; base..., kw...)
            @test on.level_translation === :none && on.coding_update === :none
            @test same(on, lm_fit(X, z, y; base..., kw..., off...))
        end
        # With them, the switches off are the parent moves' path, and the
        # records say so; on, the draws change.
        for kw in (
                (; groups = g), (; adaptive_coding = true),
                (; groups = g, adaptive_coding = true, treatment_intercept = true),
            )
            on = bcf(X, z, y; base..., kw...)
            parent = lm_fit(X, z, y; base..., kw..., off...)
            @test on.level_translation === (haskey(kw, :groups) ? :translation : :none)
            @test on.coding_update === (haskey(kw, :adaptive_coding) ? :scale_shift : :none)
            @test parent.level_translation === :none
            @test parent.coding_update === (haskey(kw, :adaptive_coding) ? :conditional : :none)
            @test on.sigma != parent.sigma
        end
    end

    @testset "9. the stored draws' functionals under A and B1" begin
        X = reshape(collect(range(0.0, 1.0; length = 40)), 40, 1)
        z = repeat([0.0, 1.0], 20)
        g = repeat([1, 2, 3, 4], 10)
        y = sin.(3 .* vec(X)) .+ (1 .+ vec(X)) .* z .+ 0.3 .* g .+ 0.2 .* cos.(1:40)
        close(a, b) = isapprox(a, b; atol = 1.0e-11, rtol = 1.0e-11)
        # A: every stored draw d translated by c_d: prognostic leaves +
        # w^mu_t c_d (that draw's weights), effects - scale c_d on column 1.
        fit = bcf(
            X, z, y; propensity = nothing, ntrees_mu = 4, ntrees_tau = 3, nsave = 6,
            nburn = 30, seed = 4, treatment_intercept = true, groups = g
        )
        @test fit.level_translation === :translation
        scale = Float64(fit.mu_data.transform.scale)
        cs = [0.7 * (-1)^d + 0.1d for d in 1:6]
        moved = deepcopy(fit)
        for d in eachindex(fit.mu_trees)
            wm, _ = BART._bcf_translation_weights(moved.mu_trees[d])
            for (t, tree) in enumerate(moved.mu_trees[d]), leaf in BART.leaves(tree)
                tree.value[leaf] += wm[t] * cs[d]
            end
            moved.rfx_effects[1, :, d] .-= scale * cs[d]
        end
        P(f) = predict(f, X, z; propensity = nothing, groups = g, draws = true)
        @test !close(
            P(moved), predict(
                moved, X, z; propensity = nothing, draws = true,
                groups = g, rfx_basis = 2 .* ones(40, 1)
            )
        )
        @test close(P(moved), P(fit))
        @test close(fitted(moved), fitted(fit))
        @test close(
            predict(moved, X, 1 .- z; propensity = nothing, groups = g),
            predict(fit, X, 1 .- z; propensity = nothing, groups = g)
        )
        @test moved.rfx_group_variance == fit.rfx_group_variance
        @test cate(moved, X) == cate(fit, X) && ate(moved) == ate(fit)
        @test close(
            random_effects(moved),
            random_effects(fit) .- reshape(scale .* cs, 1, 1, 6)
        )
        pa = potential_outcomes(fit; rho = 0.3, rng = StableRNG(2))
        pb = potential_outcomes(moved; rho = 0.3, rng = StableRNG(2))
        @test close(pa.y0, pb.y0) && close(pa.y1, pb.y1)
        # B1: every stored draw scaled along the orbit with the projected
        # update (one c for every draw): cate, ate, predict and
        # potential_outcomes are unchanged; cate_gp changes, and is unchanged
        # when its kernel amplitude tau is divided by c^2 too.
        fitb = bcf(
            X, z, y; propensity = nothing, ntrees_mu = 4, ntrees_tau = 3, nsave = 6,
            nburn = 30, seed = 5, treatment_intercept = true, adaptive_coding = true
        )
        @test fitb.coding_update === :scale_shift
        c = 1.7
        movedb = deepcopy(fitb)
        for d in eachindex(fitb.tau_trees)
            trees = movedb.tau_trees[d]
            coding = [movedb.b0[d], movedb.b1[d]]
            t0 = movedb.tau0[:, d]
            values = [
                Float64[movedb.tau_coefficients[d][t][leaf] for leaf in BART.leaves(tree)]
                    for (t, tree) in enumerate(trees)
            ]
            cond = BART._bcf_scale_conditional(coding, t0, values, 0.05, 0.9, :projected)
            BART._bcf_scale_apply!(coding, t0, values, c^2, cond, 0.05)
            movedb.b0[d], movedb.b1[d] = coding
            movedb.tau0[:, d] .= t0
            for (t, tree) in enumerate(trees), (j, leaf) in enumerate(BART.leaves(tree))
                movedb.tau_coefficients[d][t][leaf] = values[t][j]
            end
        end
        @test movedb.b0 ≈ c .* fitb.b0
        Xnew = reshape([-0.5, 0.2, 0.8, 1.6], 4, 1)
        @test close(cate(movedb, X), cate(fitb, X)) && close(cate(movedb, Xnew), cate(fitb, Xnew))
        @test close(ate(movedb), ate(fitb))
        @test close(
            predict(movedb, X, z; propensity = nothing, draws = true),
            predict(fitb, X, z; propensity = nothing, draws = true)
        )
        pa = potential_outcomes(fitb; rho = 0.3, rng = StableRNG(2))
        pb = potential_outcomes(movedb; rho = 0.3, rng = StableRNG(2))
        @test close(pa.y0, pb.y0) && close(pa.y1, pb.y1)
        ta = 0.02
        ga = cate_gp(fitb, X, Xnew; tau = ta, rng = StableRNG(3))
        gb = cate_gp(movedb, X, Xnew; tau = ta, rng = StableRNG(3))
        gc = cate_gp(movedb, X, Xnew; tau = ta / c^2, rng = StableRNG(3))
        @test !close(ga, gb)
        @test close(ga, gc)
    end

    @testset "10. fit format 15" begin
        X = reshape(collect(range(0.0, 1.0; length = 40)), 40, 1)
        z = repeat([0.0, 1.0], 20)
        y = vec(X) .+ z .+ 0.1 .* cos.(1:40)
        g = repeat([1, 2, 3, 4], 10)
        base = (
            propensity = nothing, ntrees_mu = 3, ntrees_tau = 2, nsave = 6, nburn = 4,
            nchains = 2, seed = 9,
        )
        same(a, b) = isequal(BART._fit_document(a)["fit"], BART._fit_document(b)["fit"])
        level = bcf(X, z, y; base..., groups = g)
        coded = bcf(X, z, y; base..., adaptive_coding = true)
        both = bcf(
            X, z, y; base..., groups = g, rfx_basis = hcat(ones(40), z),
            adaptive_coding = true, treatment_intercept = true
        )
        plain = bcf(X, z, y; base...)
        switched = lm_fit(
            X, z, y; base..., groups = g, adaptive_coding = true,
            _level_translation = :none, _coding_update = :conditional
        )
        @test (level.level_translation, level.coding_update) === (:translation, :none)
        @test (coded.level_translation, coded.coding_update) === (:none, :scale_shift)
        @test (both.level_translation, both.coding_update) === (:translation, :scale_shift)
        @test (plain.level_translation, plain.coding_update) === (:none, :none)
        @test (switched.level_translation, switched.coding_update) === (:none, :conditional)
        @test same(lm_fit(X, z, y; base..., groups = g), level)
        fits = (level, coded, both, plain, switched)
        for fit in fits
            back = BART._fit_from_document(BART._fit_document(fit))
            @test same(back, fit)
            @test back.level_translation === fit.level_translation &&
                back.coding_update === fit.coding_update
        end
        document = BART._fit_document(both)
        @test document["version"] == 16 == BART._FIT_FORMAT_VERSION
        @test BART._FIT_FORMAT_VERSIONS_READ == Tuple(1:16)
        @test BART._FIELDS_ADDED[end - 1] == (15 => BART._FIELDS_ADDED_V15)
        @test Dict(t => first.(l) for (t, l) in BART._FIELDS_ADDED_V15) ==
            Dict("BCFFit" => ["level_translation", "coding_update"])
        # A format-14 record loads with :none and, with adaptive coding,
        # :conditional; nothing else changes.
        for fit in fits
            old = deepcopy(BART._fit_document(fit))
            old["version"] = 14
            BART._strip_added_fields!(old["fit"], 14)
            @test !haskey(old["fit"]["fields"], "level_translation")
            @test !haskey(old["fit"]["fields"], "coding_update")
            up = BART._fit_from_document(old)
            @test up.level_translation === :none
            @test up.coding_update === (fit.adaptive_coding ? :conditional : :none)
            @test up.tau_coefficients == fit.tau_coefficients &&
                isequal(up.rfx_effects, fit.rfx_effects) && isequal(up.b0, fit.b0)
        end
        # A format-14 record that already has a field is damaged.
        message(f) = try
            f()
            ""
        catch e
            e isa ArgumentError ? e.msg : sprint(showerror, e)
        end
        for name in ("level_translation", "coding_update")
            bad = deepcopy(document)
            bad["version"] = 14
            delete!(
                bad["fit"]["fields"], name == "level_translation" ? "coding_update" :
                    "level_translation"
            )
            @test occursin(
                "older than version 15 has the field",
                message(() -> BART._fit_from_document(bad))
            )
        end
        # Records claiming a move they could not have made are refused.
        function corrupt(fit, field, value; basis = nothing)
            d = deepcopy(BART._fit_document(fit))
            d["fit"]["fields"][field]["v"] = value
            basis === nothing || (d["fit"]["fields"]["rfx_basis"] = BART._encode_node(basis))
            return d
        end
        for (d, field) in (
                (corrupt(plain, "level_translation", "translation"), "level_translation"),
                (corrupt(coded, "level_translation", "translation"), "level_translation"),
                (corrupt(level, "level_translation", "translation"; basis = X), "level_translation"),
                (corrupt(level, "level_translation", "joint"), "level_translation"),
                (corrupt(plain, "coding_update", "scale_shift"), "coding_update"),
                (corrupt(plain, "coding_update", "conditional"), "coding_update"),
                (corrupt(coded, "coding_update", "none"), "coding_update"),
                (corrupt(coded, "coding_update", "scale"), "coding_update"),
            )
            msg = message(() -> BART._fit_from_document(d))
            @test occursin("corrupt fit record", msg) && occursin(field, msg)
        end
        # The genuine records with their values written back load.
        @test BART._fit_from_document(
            corrupt(
                level, "level_translation", "translation";
                basis = ones(40, 1)
            )
        ).level_translation === :translation
        @test BART._fit_from_document(
            corrupt(
                coded, "coding_update",
                "conditional"
            )
        ).coding_update === :conditional
        @test BART._fit_from_document(
            corrupt(
                level, "level_translation",
                "none"
            )
        ).level_translation === :none
        # The internal switches: refused by bcf, checked by _bcf_prepare.
        msg = message(() -> bcf(X, z, y; base..., groups = g, _level_translation = :none))
        @test occursin("_level_translation", msg) && occursin(":none", msg)
        msg = message(
            () -> bcf(
                X, z, y; base..., adaptive_coding = true,
                _coding_update = :conditional
            )
        )
        @test occursin("_coding_update", msg) && occursin(":conditional", msg)
        @test_throws ArgumentError bcf(X, z, y; base..., _level_translation = :translation)
        @test_throws ArgumentError bcf(X, z, y; base..., _coding_update = :scale_shift)
        @test_throws ArgumentError BART._bcf_prepare(X, z, y; base..., _level_translation = :joint)
        @test_throws ArgumentError BART._bcf_prepare(X, z, y; base..., _coding_update = :scale)
    end

    @testset "13. amendment 1: the composed path's bookkeeping, V-S2 after V-S1" begin
        # Sampled-scale states, intercept on and off, every treatment tree
        # with more than one leaf at the check: V-S1 then V-S2 through
        # `recode!`, the bookkeeping, the log likelihood, and item 1's closed
        # form for V-S2 at the post-V-S1 state (s2 held).
        spreads = Float64[]
        for icpt in (true, false)
            kw = icpt ? (; treatment_intercept = true, tau0_prior_variance = V) : (;)
            prep, ch = lm_chain(
                LM_Z1, LM_Y, StableRNG(icpt ? 501 : 502); k_tau = k,
                adaptive_coding = true, sample_leaf_scale_tau = true, alpha_tau = 0.95,
                beta_tau = 1.0, kw...
            )
            @test prep.coding_update === :scale_shift_composed
            V0 = icpt ? V / Float64(ch.mu.data.transform.scale)^2 : NaN
            checked = Ref(0)
            function hook(c)
                tau = c.tau
                lam = lm_lambda(c)
                v = tau.sigma2
                base = c.ystar .- c.mu_fit .- c.rfx_fit
                function loglik()
                    T = lm_unit_forest(c, BART._bcf_leaf_values(tau)) .+
                        (isempty(c.tau0) ? 0.0 : c.tau0[1])
                    return -sum(lam .* (base .- lm_bz(c) .* T) .^ 2) / (2v)
                end
                multi = all(>(1), lm_counts(tau))
                ll0 = loglik()
                s2 = tau.leaf_covariance[1, 1]
                BART._bcf_coding_scale!(c; variant = :with_scale)
                @test tau.leaf_covariance[1, 1] != s2
                lm_B1_check!(c, :projected, V0, spreads)
                @test tau.leaf_precision[1, 1] == 1 / tau.leaf_covariance[1, 1]
                @test tau.logdet_covariance == log(tau.leaf_covariance[1, 1])
                @test abs(loglik() - ll0) <= 1.0e-12 * max(1.0, abs(ll0))
                BART._bcf_coding_shift!(c)
                multi && (checked[] += 1)
                return nothing
            end
            for _ in 1:2_000
                checked[] >= 3 && break
                BART._bcf_sweep!(ch; recode! = hook)
            end
            @test checked[] >= 3
        end
        lm_report(
            "amendment 1, closed form V-S2 after V-S1, spreads",
            round.(spreads; sigdigits = 2)
        )
    end

    @testset "14. amendment 1: records, the switch and unchanged configurations" begin
        X = reshape(collect(range(0.0, 1.0; length = 40)), 40, 1)
        z = repeat([0.0, 1.0], 20)
        y = vec(X) .+ z .+ 0.1 .* cos.(1:40)
        g = repeat([1, 2, 3, 4], 10)
        base = (
            propensity = nothing, ntrees_mu = 3, ntrees_tau = 2, nsave = 6, nburn = 4,
            nchains = 2, seed = 9,
        )
        same(a, b) = isequal(BART._fit_document(a)["fit"], BART._fit_document(b)["fit"])
        sampled = (; adaptive_coding = true, sample_leaf_scale_tau = true, groups = g)
        composed = bcf(X, z, y; base..., sampled...)
        explicit = lm_fit(X, z, y; base..., sampled..., _coding_update = :scale_shift)
        fixed = bcf(X, z, y; base..., adaptive_coding = true)
        halfn = bcf(X, z, y; base..., sample_leaf_scale_tau = :half_normal)
        plain = bcf(X, z, y; base..., sample_leaf_scale_tau = true)
        @test composed.coding_update === :scale_shift_composed
        @test explicit.coding_update === :scale_shift && composed.b0 != explicit.b0
        @test same(
            lm_fit(X, z, y; base..., sampled..., _coding_update = :scale_shift_composed),
            composed
        )
        @test fixed.coding_update === :scale_shift && halfn.coding_update === :scale_shift
        @test same(
            lm_fit(
                X, z, y; base..., adaptive_coding = true,
                _coding_update = :scale_shift
            ), fixed
        )
        @test plain.coding_update === :none
        # The default's resolution, and the refusal of the composition
        # without a sampled scale.
        prepkw = (propensity = nothing, ntrees_mu = 1, ntrees_tau = 1, seed = 1)
        @test BART._bcf_prepare(
            X, z, y; prepkw..., adaptive_coding = true,
            sample_leaf_scale_tau = InverseGammaLeafScale()
        ).coding_update === :scale_shift_composed
        @test BART._bcf_prepare(X, z, y; prepkw..., adaptive_coding = true).coding_update ===
            :scale_shift
        @test BART._bcf_prepare(
            X, z, y; prepkw...,
            sample_leaf_scale_tau = true
        ).coding_update === :none
        message(f) = try
            f()
            ""
        catch e
            e isa ArgumentError ? e.msg : sprint(showerror, e)
        end
        for kw in (
                (; adaptive_coding = true), (; sample_leaf_scale_tau = :half_normal),
                (; sample_leaf_scale_tau = true), (;),
            )
            msg = message(
                () -> BART._bcf_prepare(
                    X, z, y; prepkw..., kw...,
                    _coding_update = :scale_shift_composed
                )
            )
            @test occursin("_coding_update = :scale_shift_composed", msg) &&
                occursin("sample_leaf_scale_tau", msg)
        end
        @test occursin(
            "_coding_update", message(
                () -> bcf(
                    X, z, y; base..., sampled...,
                    _coding_update = :scale_shift_composed
                )
            )
        )
        # Records: round trips; the composition claimed without a sampled
        # treatment scale is refused; :scale_shift with a sampled scale loads.
        for fit in (composed, explicit)
            back = BART._fit_from_document(BART._fit_document(fit))
            @test same(back, fit) && back.coding_update === fit.coding_update
        end
        function recoded(fit, value)
            d = deepcopy(BART._fit_document(fit))
            d["fit"]["fields"]["coding_update"]["v"] = value
            return d
        end
        for fit in (fixed, halfn, plain)
            msg = message(() -> BART._fit_from_document(recoded(fit, "scale_shift_composed")))
            @test occursin("corrupt fit record", msg) && occursin("coding_update", msg)
        end
        @test BART._fit_from_document(recoded(composed, "scale_shift")).coding_update ===
            :scale_shift
        # A format-14 sampled-scale record loads as :conditional.
        old = deepcopy(BART._fit_document(composed))
        old["version"] = 14
        BART._strip_added_fields!(old["fit"], 14)
        @test BART._fit_from_document(old).coding_update === :conditional
    end

    @testset "12. threads" begin
        # A seeded two-chain fit with random intercepts and adaptive coding
        # does not depend on the number of threads (every move draws from its
        # chain's own stream).
        code = """
        using BayesianAdditiveRegressionTrees
        X = reshape(collect(range(0.0, 1.0; length = 60)), 60, 1); z = repeat([0.0, 1.0], 30)
        g = repeat([1, 2, 3, 4, 5], 12)
        y = sin.(3 .* vec(X)) .+ (1 .+ vec(X)) .* z .+ 0.2 .* g .+ 0.2 .* cos.(1:60)
        f = bcf(X, z, y; propensity = nothing, ntrees_mu = 4, ntrees_tau = 3, nsave = 8,
            nburn = 4, nchains = 2, seed = 11, treatment_intercept = true, groups = g,
            adaptive_coding = true, sample_leaf_scale_tau = true)
        (f.level_translation, f.coding_update) === (:translation, :scale_shift_composed) ||
            error("record")
        print(Threads.nthreads(), " ", join(string.(vcat(vec(f.tau0), vec(f.sigma), vec(f.b0),
            vec(f.b1), vec(f.rfx_effects), ate(f))), ","))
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
