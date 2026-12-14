# The level translation of `bart_random_effects` and `bart_composite`, and
# the detection of ridge directions by the column span in those models and
# in `bcf` (design note specs/rfx-level-ridge-and-detection; src/ridgedetection.jl,
# src/randomeffects.jl, src/composite.jl, src/bcf.jl), and fit format 16.
#
# In the order of the note's test plan (section 9):
#
# 1. detection, exact: every row of its table 3.4, rescaled and
#    unrepresentable directions, a rank-deficient Phi, order independence, a
#    floating-point proposal of dependent rows, the early exit, coverage by
#    spans and the error-free verification;
# 2. deterministic checks of the move: closed forms along it (log pi minus
#    log N(c; P^{-1} r, P^{-1}) constant over five c), P and r against the
#    dense D' Lam_0 D and -D' Lam_0 x, the bookkeeping, the weights and the
#    leaf slots, the current leaf variance, the leaf-basis residual against
#    the response, and the refusals;
# 3. exact posteriors: iid draws from the Gaussian sub-model with the
#    structures, variances, alpha, s and the coding held, one move each
#    through the package's own functions, with controls that must fail (the
#    sweep-level exact posteriors are in test/test_composite.jl);
# 4. Geweke joint-distribution tests whose statistics include the
#    standardized squared residuals, recorded after the sweep and before the
#    data are redrawn, with controls;
# 5. draws unchanged where main's directions span S;
# 6. fit format 16;
# 7. a seeded multi-chain run does not depend on the number of threads.
#
# Seeds are fixed and were not selected. Thresholds: 5 standard errors with a
# bound of 0.05 max(1, |exact|) on each Monte Carlo standard error; a
# control exceeds 3 x 5. Uses helpers of test_leaf_scale.jl (ls_*) and
# test_bcf_level_scale_moves.jl (lm_*), which run before it.

using LinearAlgebra: Symmetric, cholesky, dot, qr
using Statistics: mean
using StableRNGs: StableRNG
using Random: Xoshiro, randperm

const RL_Z = 5.0

function rl_report(label, z)
    REFERENCE_MODE.progress && println(
        stderr, "  rfx level translation, ", label, ": ",
        z isa Real ? round(z; sigdigits = 3) : z
    )
    return nothing
end

rl_dirs(found) = [(d.a, d.u, d.kind) for d in found]
rl_counts(trees) = [count(Returns(true), BART.leaves(s.tree)) for s in trees]

# The six-row problem of the random-effects models: one covariate, a binary
# z, three groups of two rows.
const RL_X = reshape(collect(0.0:5.0), 6, 1)
const RL_ZB = [0.0, 1.0, 1.0, 0.0, 1.0, 0.0]
const RL_Y = [0.3, -0.2, 0.5, 0.1, -0.4, 0.2]
const RL_G = [1, 1, 2, 2, 3, 3]
const RL_W = [1.0, 2.0, 0.5, 1.5, 1.0, 0.8]
const RL_V = [0.6, 1.4, -0.8, 1.0, 0.3, -1.2]
const RL_OMZ_Z = hcat(1 .- RL_ZB, RL_ZB)

# ─── Item 2 helpers: the random-effects models' states ──────────────────────

# The working parameters away from 0 and +-1, the effects recomputed.
function rl_fix_alpha!(st, effects)
    for j in eachindex(st.alpha)
        if abs(st.alpha[j]) < 0.05 || abs(abs(st.alpha[j]) - 1) < 1.0e-3
            st.alpha[j] = isodd(j) ? 0.7 : -1.3
        end
    end
    BART._rfx_effects!(effects, st)
    return nothing
end

# Sweep until the forest has a tree of depth at least 2 and unequal leaf
# counts.
function rl_unequal!(sweep!, trees; max_sweeps = 5_000)
    for _ in 1:max_sweeps
        sweep!()
        L = rl_counts(trees)
        (length(unique(L)) > 1 && maximum(L) >= 3) && return true
    end
    return false
end

# A chain of `bart_random_effects` on the six-row problem in a state with
# unequal leaf counts.
function rl_rfx_chain(W; weights = nothing, seed = 3, ntrees = 3, rule = :span, kw...)
    prep = BART._rfx_prepare(
        RL_X, RL_Y, RL_G; basis = W, ntrees, max_depth = 3, weights,
        rfx_shape = 2.0, seed, _rfx_level_rule = rule, kw...
    )
    ch = BART._rfx_new_chain(prep, 1)
    @test rl_unequal!(() -> BART._rfx_sweep!(ch), ch.sampler.trees)
    rl_fix_alpha!(ch.st, ch.effects)
    BART.set_offset!(ch.sampler, ch.effects .* ch.scale)
    return prep, ch
end

# A composite chain on the six-row problem in a state with unequal leaf
# counts (and alpha away from 0 and +-1).
function rl_composite_chain(; seed = 5, kw...)
    opts = merge(
        (groups = RL_G, ntrees = 3, max_depth = 3, rfx_shape = 2.0, seed = seed),
        (; kw...)
    )
    prep = BART._composite_prepare(RL_X, RL_Y, 1; opts...)
    ch = BART._CompositeChain(prep.spec, prep.first)
    @test rl_unequal!(() -> BART._composite_sweep!(ch), ch.mean.trees)
    rl_fix_alpha!(ch.rfx, ch.effects)
    BART._composite_rfx_inputs!(ch)
    BART._composite_set_offsets!(ch)
    return prep, ch
end

# The forest's leaf blocks (tree, leaf), the leaf values as a vector (a
# p-vector per leaf with a basis) and the fit of given values at the rows.
rl_blocks(s) = [(t, l) for (t, st) in enumerate(s.trees) for l in BART.leaves(st.tree)]
rl_leaf(s::BARTSampler, t, l) = [Float64(s.trees[t].tree.value[l])]
rl_leaf(s::BasisSampler, t, l) = s.coefficients[t][:, l]
rl_basis(s::BARTSampler) = ones(length(s.residual), 1)
rl_basis(s::BasisSampler) = s.basis
function rl_forest(s, values)
    Z = rl_basis(s)
    f = zeros(size(Z, 1))
    for (b, (t, l)) in enumerate(rl_blocks(s)), i in BART._node_rows(s.trees[t], l)
        f[i] += dot(view(Z, i, :), values[b])
    end
    return f
end
rl_effects(st, xi) = [
    sum(
        st.basis[i, j] * st.alpha[j] * xi[j, st.group[i]]
            for j in axes(xi, 1)
    ) for i in eachindex(st.group)
]

# The dense coordinates of the move (every leaf of every tree, a p-block
# each; xi[j, g]), their prior precision Lam_0, D and the point x.
function rl_dense(s, st, ridge, w)
    Sinv = BART._rfx_forest_level(s)[4]
    blocks = rl_blocks(s)
    p = size(ridge.A, 1)
    k, G = size(st.xi)
    d = size(ridge.A, 2)
    dim = p * length(blocks) + k * G
    Lam = zeros(dim, dim)
    D = zeros(dim, d)
    x = zeros(dim)
    for (b, (t, l)) in enumerate(blocks)
        rows = (p * (b - 1) + 1):(p * b)
        Lam[rows, rows] = Sinv
        D[rows, :] = w[t] .* ridge.A
        x[rows] = rl_leaf(s, t, l)
    end
    off = p * length(blocks)
    for j in 1:k, g in 1:G
        row = off + (j - 1) * G + g
        Lam[row, row] = 1 / st.s[j]
        D[row, :] = -ridge.U[j, :] ./ st.alpha[j]
        x[row] = st.xi[j, g]
    end
    return (; Lam, D, x, blocks, p, off)
end

#     rl_move_check(s, st, effects, partial, ridge; ystar, lambda, v, after)
#
# Item 2 for the level translation in one state of a mean sampler `s`:
# the weights (normative, from `leaves`), P and r against the dense forms,
# log pi(x + D c) - log N(c; P^{-1} r, P^{-1}) over five c, then the move
# through the package and `after(c)` for the bookkeeping. Returns the spread.
function rl_move_check(s, st, effects, partial, ridge; ystar, lambda, v)
    w, h, level, Sinv = BART._rfx_forest_level(s)
    L = rl_counts(s.trees)
    @test length(unique(L)) > 1 && maximum(L) >= 3
    @test w ≈ (1 ./ L) ./ sum(1 ./ L) rtol = 1.0e-14
    @test h ≈ 1 / sum(1 ./ L) rtol = 1.0e-14
    @test all(a -> !(a in (-1.0, 0.0, 1.0)), st.alpha)
    P, r = BART._rfx_ridge_conditional(ridge.A, ridge.U, Sinv, h, level, st)
    dense = rl_dense(s, st, ridge, w)
    Pd = dense.D' * dense.Lam * dense.D
    rd = -(dense.D' * dense.Lam * dense.x)
    @test P ≈ Pd rtol = 1.0e-12
    @test isapprox(r, rd; rtol = 1.0e-12, atol = 1.0e-12 * max(1.0, maximum(abs, rd)))
    m = P \ r
    k, G = size(st.xi)
    function logpi(c)
        x = dense.x .+ dense.D * c
        values = [x[(dense.p * (b - 1) + 1):(dense.p * b)] for b in eachindex(dense.blocks)]
        xi = [x[dense.off + (j - 1) * G + g] for j in 1:k, g in 1:G]
        resid = ystar .- rl_forest(s, values) .- rl_effects(st, xi)
        return -dot(x, dense.Lam * x) / 2 - sum(lambda .* resid .^ 2) / (2v)
    end
    lognormal(c) = -dot(c .- m, P * (c .- m)) / 2
    d = length(r)
    crng = StableRNG(4000 + d)
    cs = vcat([zeros(d)], [2.0 .* randn(crng, d) for _ in 1:4])
    vals = [logpi(c) - lognormal(c) for c in cs]
    spread = maximum(abs.(vals .- vals[1]))
    @test spread <= 1.0e-11 * max(1.0, abs(vals[1]))
    return spread
end

# The bookkeeping of one move of a `BARTSampler` chain (`ystar` the
# transformed response): target - residual is the trees, the identified sum
# is unchanged, the effects are current, only leaf slots move, and after the
# offsets are set the residual check passes.
function rl_bookkeeping_bart(s, st, effects, partial, ridge, scale)
    trees_before = rl_forest(s, [rl_leaf(s, t, l) for (t, l) in rl_blocks(s)])
    before = trees_before .+ effects
    values0 = [copy(state.tree.value) for state in s.trees]
    BART._rfx_level_translate!(s, st, effects, partial, ridge)
    trees = rl_forest(s, [rl_leaf(s, t, l) for (t, l) in rl_blocks(s)])
    big = max(1.0, maximum(abs, before))
    @test maximum(abs.(Float64.(s.target .- s.residual) .- trees)) <= 1.0e-12 * big
    @test maximum(abs.(trees .+ effects .- before)) <= 1.0e-12 * big
    @test effects == BART._rfx_effects!(zeros(length(effects)), st)
    for (t, state) in enumerate(s.trees)
        leafset = Set(BART.leaves(state.tree))
        @test all(
            i -> i in leafset || state.tree.value[i] == values0[t][i],
            eachindex(state.tree.value)
        )
    end
    @test s.magnitude >= maximum(abs, s.residual)
    BART.set_offset!(s, effects .* scale)
    @test BART._check_residual!(s, false) <= 1.0e-12 * big
    return nothing
end

# ─── Item 3 helpers: iid exact posteriors ───────────────────────────────────

#     rl_iid(label, model, move!; N, seed) -> worst |z|
#
# iid draws x ~ N(m, Q^{-1}) of a linear-Gaussian sub-model (`model`: its
# design Xd, prior precision Lam, precisions over the noise variance, the
# response, the move's directions D and `set!`/`get` of the state), one move
# each through `move!()`, and the whitened coordinates z = U (x' - m)
# (Q = U'U): their means (0), squares (1), the chi-square sum (dim) and the
# whitened directions of the move (0, 1). Worst |z| over every statistic.
function rl_iid(model, move!; N = 200_000, seed = 1)
    Q = model.Lam .+ model.Xd' * (model.prec .* model.Xd)
    F = cholesky(Symmetric(Q))
    m = F \ (model.Xd' * (model.prec .* model.ystar))
    dim = length(m)
    Dw = Matrix(qr(F.U * model.D).Q)[:, 1:size(model.D, 2)]
    nd = size(Dw, 2)
    nstat = 2dim + 1 + 2nd
    total = zeros(nstat)
    total2 = zeros(nstat)
    rng = StableRNG(seed)
    s = zeros(nstat)
    for _ in 1:N
        x = m .+ (F.U \ randn(rng, dim))
        model.set!(x)
        move!()
        z = F.U * (model.get() .- m)
        s[1:dim] = z
        s[(dim + 1):2dim] = z .^ 2
        s[2dim + 1] = (sum(abs2, z) - dim) / sqrt(2dim)
        proj = Dw' * z
        s[(2dim + 2):(2dim + 1 + nd)] = proj
        s[(2dim + 2 + nd):end] = proj .^ 2
        total .+= s
        total2 .+= s .^ 2
    end
    est = total ./ N
    se = sqrt.(max.(total2 ./ N .- est .^ 2, 0.0) ./ N)
    exact = vcat(zeros(dim), ones(dim), 0.0, zeros(nd), ones(nd))
    return maximum(abs.(est .- exact) ./ se)
end

# The linear-Gaussian sub-model of a random-effects chain (forest leaves and
# xi; the structures, the leaf variance, sigma2, alpha and s held), with the
# directions `ridge` for D.
function rl_rfx_model(s, st, ridge; ystar, lambda, v)
    w = BART._rfx_forest_level(s)[1]
    dense = rl_dense(s, st, ridge, w)
    Z = rl_basis(s)
    n = length(ystar)
    k, G = size(st.xi)
    p = dense.p
    Xd = zeros(n, length(dense.x))
    for (b, (t, l)) in enumerate(dense.blocks), i in BART._node_rows(s.trees[t], l)
        Xd[i, (p * (b - 1) + 1):(p * b)] = Z[i, :]
    end
    for i in 1:n, j in 1:k
        Xd[i, dense.off + (j - 1) * G + st.group[i]] = st.basis[i, j] * st.alpha[j]
    end
    function set!(x)
        for (b, (t, l)) in enumerate(dense.blocks)
            if s isa BARTSampler
                s.trees[t].tree.value[l] = x[b]
            else
                s.coefficients[t][:, l] = x[(p * (b - 1) + 1):(p * b)]
            end
        end
        for j in 1:k, g in 1:G
            st.xi[j, g] = x[dense.off + (j - 1) * G + g]
        end
        return nothing
    end
    get() = vcat(
        [rl_leaf(s, t, l) for (t, l) in dense.blocks]...,
        [st.xi[j, g] for j in 1:k for g in 1:G]
    )
    return (; Xd, Lam = dense.Lam, prec = lambda ./ v, ystar, D = dense.D, set!, get)
end

# Draw c from the level translation's conditional with `transform` applied
# to its inputs, then apply the move with the given directions.
function rl_rfx_move!(
        s, st, effects, partial, ridge; cond_ridge = ridge, tau2_factor = 1.0,
        no_rfx_prior = false, xi_units = false
    )
    w, h, level, Sinv = BART._rfx_forest_level(s)
    U = no_rfx_prior ? zeros(size(cond_ridge.U)) : cond_ridge.U
    saved = copy(st.alpha)
    xi_units && (st.alpha .= 1.0)
    P, r = BART._rfx_ridge_conditional(cond_ridge.A, U, Sinv ./ tau2_factor, h, level, st)
    F = cholesky(Symmetric(P))
    c = (F \ r) .+ (F.U \ randn(s.rng, length(r)))
    BART._rfx_apply_translation!(s, st, effects, partial, ridge, w, c)
    xi_units && (st.alpha .= saved; BART._rfx_effects!(effects, st))
    return c
end

# The linear-Gaussian sub-model of a bcf chain for the joint translation
# with the column span (tau_0, the treatment leaves, the prognostic leaves,
# xi; the structures, leaf variances, sigma2, alpha, s and the coding held).
function rl_bcf_model(ch)
    tau, mu, st = ch.tau, ch.mu, ch.rfx
    V0 = isempty(ch.tau0) ? 1.0 : 1 / ch.tau0_precision
    F, m, w, wm, A0, Ab, Am, U = BART._bcf_span_conditional(ch)
    dense = lm_dense_A(ch, A0, Ab, Am, U, w, wm, V0)
    q = size(tau.basis, 2)
    k, G = size(st.xi)
    n = length(ch.offset)
    B = tau.basis
    Xd = zeros(n, dense.dim)
    for i in 1:n
        dense.n0 > 0 && (Xd[i, 1:q] = B[i, :])
        for j in 1:k
            Xd[i, dense.n0 + dense.nt + dense.nm + (j - 1) * G + st.group[i]] = st.basis[i, j] * st.alpha[j]
        end
    end
    for (b, (t, l)) in enumerate(dense.tblocks), i in BART._node_rows(tau.trees[t], l)
        Xd[i, (dense.n0 + q * (b - 1) + 1):(dense.n0 + q * b)] = B[i, :]
    end
    for (b, (t, l)) in enumerate(dense.mblocks), i in BART._node_rows(mu.trees[t], l)
        Xd[i, dense.n0 + dense.nt + b] = 1.0
    end
    function set!(x)
        dense.n0 > 0 && (ch.tau0 .= x[1:q])
        for (b, (t, l)) in enumerate(dense.tblocks)
            tau.coefficients[t][:, l] = x[(dense.n0 + q * (b - 1) + 1):(dense.n0 + q * b)]
        end
        for (b, (t, l)) in enumerate(dense.mblocks)
            mu.trees[t].tree.value[l] = x[dense.n0 + dense.nt + b]
        end
        for j in 1:k, g in 1:G
            st.xi[j, g] = x[dense.n0 + dense.nt + dense.nm + (j - 1) * G + g]
        end
        return nothing
    end
    get() = vcat(
        dense.n0 > 0 ? ch.tau0 : Float64[],
        [tau.coefficients[t][:, l] for (t, l) in dense.tblocks]...,
        [Float64(mu.trees[t].tree.value[l]) for (t, l) in dense.mblocks],
        [st.xi[j, g] for j in 1:k for g in 1:G]
    )
    prec = lm_lambda(ch) ./ tau.sigma2
    return (; Xd, Lam = dense.Lam, prec, ystar = copy(ch.ystar), D = dense.D, set!, get)
end

# The joint translation with modified columns (controls): c from the span
# conditional with the columns `modify` returns, applied along them, or with
# P made block diagonal (main's first `block` columns against the span's).
function rl_bcf_span_move!(ch; modify = identity, block = 0)
    cols = BART._bcf_span_columns(ch)
    mod = modify(deepcopy(cols))
    F, m, w, wm, = BART._bcf_span_conditional(ch; columns = mod)
    if block > 0
        P = Matrix(F)
        P[1:block, (block + 1):end] .= 0.0
        P[(block + 1):end, 1:block] .= 0.0
        Fd = cholesky(Symmetric(P))
        r = Matrix(F) * m
        m = Fd \ r
        F = Fd
    end
    c = m .+ (F.U \ randn(ch.tau.rng, length(m)))
    BART._bcf_apply_joint!(ch, c, w, wm, mod...)
    return c
end

# The linear-Gaussian sub-model of B2 with a span-found level (b0, b1, the
# prognostic leaves, xi; T = tau_0 + tau(x), alpha, s and sigma2 held).
function rl_b2_model(ch)
    mu, st, tau = ch.mu, ch.rfx, ch.tau
    level = ch.opts.span_level
    wm = BART._bcf_prognostic_level(mu)[1]
    mblocks = [(t, l) for (t, s) in enumerate(mu.trees) for l in BART.leaves(s.tree)]
    k, G = size(st.xi)
    nm = length(mblocks)
    n = length(ch.offset)
    dim = 2 + nm + k * G
    Lam = zeros(dim, dim)
    D = zeros(dim, 3)
    Xd = zeros(n, dim)
    T = copy(ch.unit_fit)
    Lam[1, 1] = Lam[2, 2] = 2.0
    D[1, 1] = D[2, 1] = 1.0
    for i in 1:n
        Xd[i, ch.z[i] == 1.0 ? 2 : 1] = T[i]
    end
    tau2 = Float64(mu.tau2)
    for (b, (t, l)) in enumerate(mblocks)
        Lam[2 + b, 2 + b] = 1 / tau2
        D[2 + b, 2] = wm[t]
        for i in BART._node_rows(mu.trees[t], l)
            Xd[i, 2 + b] = 1.0
        end
    end
    for j in 1:k, g in 1:G
        row = 2 + nm + (j - 1) * G + g
        Lam[row, row] = 1 / st.s[j]
        D[row, 3] = level.u[j] / st.alpha[j]
    end
    for i in 1:n, j in 1:k
        Xd[i, 2 + nm + (j - 1) * G + st.group[i]] = st.basis[i, j] * st.alpha[j]
    end
    function set!(x)
        ch.coding .= x[1:2]
        for i in 1:n
            b = ch.z[i] == 1.0 ? ch.coding[2] : ch.coding[1]
            tau.basis[i, 1] = b
            ch.tau_fit[i] = b * T[i]
            isempty(ch.tau0) || (ch.icpt_fit[i] = b * ch.tau0[1])
        end
        for (b, (t, l)) in enumerate(mblocks)
            mu.trees[t].tree.value[l] = x[2 + b]
        end
        ch.mu_fit .= lm_mu_trees(ch)
        for j in 1:k, g in 1:G
            st.xi[j, g] = x[2 + nm + (j - 1) * G + g]
        end
        BART._rfx_effects!(ch.rfx_fit, st)
        return nothing
    end
    get() = vcat(
        ch.coding, [Float64(mu.trees[t].tree.value[l]) for (t, l) in mblocks],
        [st.xi[j, g] for j in 1:k for g in 1:G]
    )
    prec = lm_lambda(ch) ./ tau.sigma2
    return (; Xd, Lam, prec, ystar = copy(ch.ystar), D, set!, get)
end

# ─── Item 4 helpers: Geweke ─────────────────────────────────────────────────

# The statistics of a random-effects chain with a constant-leaf
# `BARTSampler` (or a `BasisSampler`): noise precision moments, per tree the
# mean of the leaves' prior energy, the level pivot, per random-effects
# column alpha^2, 1/s, the mean of xi^2/s, the pivot of xi's mean and its
# cross with the level (constant leaves), the leaf variance's precision
# moments when sampled; then the standardized squared residuals of the
# response the sweep saw, with f from the trees and u from the effects.
function rl_stats(s, st, effects, ystar, lambda; probit = false, sampled = false)
    out = Float64[]
    v = probit ? 1.0 : Float64(s.sigma2)
    probit || append!(out, [1 / v, 1 / v^2])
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
    for j in axes(st.xi, 1)
        xb = mean(view(st.xi, j, :))
        append!(
            out, [
                st.alpha[j]^2, 1 / st.s[j], mean(abs2, view(st.xi, j, :)) / st.s[j],
                xb^2 / (st.s[j] / G),
            ]
        )
        p == 1 && push!(out, level[1] * xb * sqrt(Sinv[1, 1] / (h * st.s[j] / G)))
    end
    sampled && append!(out, [Sinv[1, 1], Sinv[1, 1]^2])
    f = rl_forest(s, [rl_leaf(s, t, l) for (t, l) in rl_blocks(s)])
    append!(out, lambda .* (ystar .- f .- effects) .^ 2 ./ v)
    return out
end

function rl_exact(s, st; probit = false, sampled = false, shape = 2.0, scale = 1.0)
    out = Float64[]
    probit || append!(out, ls_precision_moments(s.model.nu / 2, s.model.nu * s.model.lambda / 2))
    p = size(rl_basis(s), 2)
    append!(out, ones(length(s.trees) + 1))
    for _ in axes(st.xi, 1)
        append!(out, [1.0, shape / scale, 1.0, 1.0])
        p == 1 && push!(out, 0.0)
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

# A Geweke run: `make()` returns (sweep!, stats, regenerate!, exact); the
# statistics are recorded after the sweep and before the redraw.
function rl_geweke(make; len = 5_000, burn = 2_000)
    cfg = make()
    cfg.regenerate!()
    step!() = (cfg.sweep!(); s = cfg.stats(); cfg.regenerate!(); s)
    for _ in 1:burn
        step!()
    end
    estimate, mcse = ls_batch_means(step!, length(cfg.exact); len = len)
    return ls_worst(estimate, mcse, cfg.exact, 0.05 .* max.(1.0, abs.(cfg.exact)))
end

# A `bart_random_effects` configuration on the six-row problem; `variant`
# replaces the move (controls): :correct (the package's sweep), :xi_units,
# :tau2_doubled, :no_rfx_prior, :stale_residual, or a ridge (`ridge`) used
# in place of the detected one.
function rl_rfx_make(
        W; seed, weights = nothing, ntrees = 2, max_depth = 2, variant = :correct,
        ridge = nothing
    )
    return function ()
        prep = BART._rfx_prepare(
            RL_X, RL_Y, RL_G; basis = W, ntrees, max_depth, weights,
            rfx_shape = 2.0, seed
        )
        ch = BART._rfx_new_chain(prep, 1)
        s, st = ch.sampler, ch.st
        true_ridge = ch.ridge
        @test true_ridge !== nothing
        moved = ridge === nothing ? true_ridge : ridge
        omega = weights === nothing ? ones(6) : Float64.(weights)
        transform = s.data.transform
        ystar = zeros(6)
        rng = StableRNG(seed + 1)
        function sweep!()
            if variant === :correct && ridge === nothing
                BART._rfx_sweep!(ch)
                return nothing
            end
            BART.sample!(s, 1)
            for i in 1:6
                ch.partial[i] = s.residual[i] + ch.effects[i]
            end
            BART._rfx_update!(s.rng, st, ch.partial, Float64(s.sigma2))
            BART._rfx_effects!(ch.effects, st)
            if variant === :stale_residual
                saved = copy(s.residual)
                BART._rfx_level_translate!(s, st, ch.effects, ch.partial, moved)
                s.residual .= saved
            else
                rl_rfx_move!(
                    s, st, ch.effects, ch.partial, moved;
                    tau2_factor = variant === :tau2_doubled ? 2.0 : 1.0,
                    no_rfx_prior = variant === :no_rfx_prior, xi_units = variant === :xi_units
                )
            end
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
        stats() = rl_stats(s, st, ch.effects, ystar, omega)
        return (; sweep!, stats, regenerate!, exact = rl_exact(s, st))
    end
end

# A composite configuration on the six-row problem.
function rl_composite_make(;
        seed, probit = false, variance = false, sampled = false,
        basis = nothing, kw...
    )
    return function ()
        opts = merge(
            (
                groups = RL_G, ntrees = 2, max_depth = 2, rfx_shape = 2.0, seed = seed,
                cutpoints = [[0.5, 1.5, 2.5, 3.5, 4.5]],
            ), (; kw...)
        )
        y = probit ? Int.(RL_Y .> 0) : RL_Y
        probit && (opts = merge(opts, (outcome = ProbitOutcome(; offset = 0.1),)))
        variance && (
            opts = merge(
                opts, (
                    ntrees_variance = 1, variance_max_depth = 2,
                    variance_min_leaf_n = 1, variance_shape = 2.5, variance_scale = 1.5,
                    weights = RL_W,
                )
            )
        )
        sampled && (
            opts = merge(
                opts, (
                    sample_leaf_scale = InverseGammaLeafScale(;
                        shape = 3.0,
                        scale = 0.6
                    ),
                )
            )
        )
        basis === nothing || (opts = merge(opts, (basis = basis,)))
        prep = BART._composite_prepare(RL_X, y, 1; opts...)
        @test prep.spec.ridge !== nothing
        ch = BART._CompositeChain(prep.spec, prep.first)
        s, st = ch.mean, ch.rfx
        omega = variance ? copy(RL_W) : ones(6)
        ystar = zeros(6)
        rng = StableRNG(seed + 1)
        offsets = zeros(6)
        lam() = omega .* (ch.ve === nothing ? ones(6) : exp.(-cm_log_variance(ch)))
        function sweep!()
            offsets .= ch.effects
            BART._composite_sweep!(ch)
            # Probit: the latents the sweep drew, z = target + o + offset.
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
                lambda = lam()
                for i in 1:6
                    s.residual[i] = sqrt(v / lambda[i]) * randn(rng)
                    ystar[i] = s.residual[i] + ch.effects[i] + f[i]
                end
            else
                v = Float64(s.sigma2)
                lambda = lam()
                for i in 1:6
                    ystar[i] = f[i] + ch.effects[i] + sqrt(v / lambda[i]) * randn(rng)
                end
                tr = s.data.transform
                BART.set_response!(s, Float64(tr.offset) .+ Float64(tr.scale) .* ystar)
            end
            return nothing
        end
        # Probit: y* is the latent less the offset o, target + offset (the
        # forest and effects are on the latent scale without o).
        stats() = probit ?
            rl_stats(s, st, ch.effects, ystar, ones(6); probit = true) :
            rl_stats(s, st, ch.effects, ystar, lam(); sampled)
        return (;
            sweep!, stats, regenerate!,
            exact = rl_exact(s, st; probit, sampled, shape = 2.0, scale = 1.0),
        )
    end
end

# A bcf configuration (the lm_geweke_make chain), with the standardized
# squared residuals recorded before its redraw; `translate!` replaces the
# translation (controls).
function rl_bcf_make(W; seed, translate! = nothing, kw...)
    inner = lm_geweke_make(; seed, rfx_basis = W, kw...)
    return function ()
        cfg = inner()
        ch = cfg.ch
        @test !isempty(ch.opts.span_columns)
        sweep!() = (BART._bcf_sweep!(ch; translate! = translate!); nothing)
        function stats()
            v = Float64(ch.mu.sigma2)
            resid = ch.ystar .- lm_mu_trees(ch) .- lm_term(ch, ch.tau0) .- lm_effects(ch)
            return vcat(cfg.stats(), lm_lambda(ch) .* resid .^ 2 ./ v)
        end
        return (; sweep!, stats, cfg.regenerate!, exact = vcat(cfg.exact, ones(6)))
    end
end

function rl_assert_correct(label, run)
    z, bounded = run()
    rl_report("Geweke $label", z)
    @test z < RL_Z
    @test bounded
    return z
end
function rl_assert_control(label, run)
    z = try
        first(run())
    catch err
        err isa BART.NumericalStateError || rethrow()
        Inf
    end
    rl_report("Geweke $label (control)", z)
    @test z > 3 * RL_Z
    return z
end

# ─── The tests ───────────────────────────────────────────────────────────────

@testset "the level translation of the random effects and the column span (fit format 16)" begin
    n = 1000
    drng = Xoshiro(1)
    z = Float64.(rand(drng, 0:1, n))
    z1 = Float64.(rand(drng, 0:1, n))
    z2 = Float64.(rand(drng, 0:1, n))
    x = rand(drng, n)
    xd = round.(rand(drng, n); digits = 2)
    o = ones(n)
    Z1 = reshape(z, :, 1)

    @testset "1. detection, exact" begin
        # Table 3.4: the random-effects models (Phi = [1]).
        rfx(W) = BART._rfx_ridge_directions(nothing, W, :span)
        dimS(Phi, W) = BART._ridge_span(Phi, W).dim
        for (W, U, kind) in (
                (o[:, :], [1.0], :column), (hcat(o, z), [1.0, 0.0], :column),
                (hcat(o, x), [1.0, 0.0], :column), (hcat(1 .- z, z, o), [0.0, 0.0, 1.0], :column),
                (hcat(1 .- z, z), [1.0, 1.0], :span), (hcat(z, 1 .- z), [1.0, 1.0], :span),
                (hcat(z1 .* (1 .- z2), z2, 1 .- z1 .* (1 .- z2) .- z2), [1.0, 1.0, 1.0], :span),
                (hcat(x, 1 .- x), [1.0, 1.0], :span),
            )
            found = rfx(W)
            @test found.A == fill(1.0, 1, 1) && vec(found.U) == U && found.kinds == [kind]
            @test found.record === (kind === :column ? :translation : :span)
            @test dimS(o[:, :], W) == 1
        end
        for W in (hcat(xd, 1 .- xd), Z1, reshape(x, :, 1))
            found = rfx(W)
            @test size(found.A, 2) == 0 && found.record === :none && dimS(o[:, :], W) == 0
        end
        # A decimal complement: the floating sum is one on every row, the
        # exact sum is not (section 3.5).
        @test all(xd .+ (1 .- xd) .== 1.0)
        @test count(i -> BART._BigQ(xd[i]) + BART._BigQ(1 - xd[i]) == 1, 1:n) < n
        # Rescaled directions (3.2 step 6).
        for (c, a, u) in ((2.0, 1.0, 0.5), (3.0, 1.5, 0.5), (0.1, 0.1, 1.0))
            found = rfx(fill(c, n, 1))
            @test found.A == fill(a, 1, 1) && found.U == fill(u, 1, 1) && found.kinds == [:span]
        end
        # The reviewer's unrepresentable direction: dropped, the record :none.
        Wbad = [2.0^30 + 1 1.0; 1.0 2.0^30 + 3]
        span = BART._ridge_span(ones(2, 1), Wbad)
        @test span.full_rank && span.dim == 1 && span.dropped == 1 && isempty(span.directions)
        @test rfx(Wbad).record === :none
        # bcf with a fixed coding, B = z.
        bcfd(W, B, adaptive) = rl_dirs(BART._bcf_span_directions(W, B, adaptive, :span))
        Phi = hcat(o, z)
        for (W, want, d) in (
                (o[:, :], [], 1), (hcat(o, z), [], 2), (Z1, [], 1),
                (hcat(1 .- z, z), [([1.0, 0.0], [1.0, 1.0], :span)], 2),
                (hcat(o, 2 .* z), [([0.0, 1.0], [0.0, 0.5], :span)], 2),
                (hcat(o, 1 .- z), [([0.0, 1.0], [1.0, -1.0], :span)], 2),
                (reshape(1 .+ z, :, 1), [([1.0, 1.0], [1.0], :span)], 1),
            )
            @test bcfd(W, Z1, false) == want
            @test dimS(Phi, W) == d
        end
        B2 = hcat(z1, z2)
        for (W, want, d) in (
                (hcat(o, z1, z2), [], 3),
                (hcat(o, z1 .+ z2), [([0.0, 1.0, 1.0], [0.0, 1.0], :span)], 2),
                (hcat(1 .- z1, z1), [([1.0, 0.0, 0.0], [1.0, 1.0], :span)], 2),
            )
            @test bcfd(W, B2, false) == want
            @test dimS(hcat(o, B2), W) == d
        end
        # bcf under adaptive coding (coding-free Phi = [1 z]).
        for (W, want) in (
                (o[:, :], []), (hcat(o, z), []), (hcat(o, 1 .- z), []),
                (hcat(1 .- z, z), [([1.0, 0.0], [1.0, 1.0], :span)]),
                (Z1, [([0.0, 1.0], [1.0], :column)]),
                (reshape(1 .- z, :, 1), [([1.0, -1.0], [1.0], :span)]),
                (reshape(1 .+ z, :, 1), [([1.0, 1.0], [1.0], :span)]),
                (hcat(o, 2 .* z), [([0.0, 1.0], [0.0, 0.5], :span)]),
            )
            @test bcfd(W, Z1, true) == want
        end
        # The leaf basis of the composite.
        found = BART._rfx_ridge_directions(hcat(o, x), hcat(o, x), :span)
        @test found.A == [1.0 0.0; 0.0 1.0] && found.U == [1.0 0.0; 0.0 1.0]
        @test found.kinds == [:column, :column] && found.record === :translation
        found = BART._rfx_ridge_directions(hcat(o, z), hcat(1 .- z, z), :span)
        @test found.A == [0.0 1.0; 1.0 0.0] && found.U == [0.0 1.0; 1.0 1.0]
        @test found.kinds == [:column, :span] && found.record === :span
        found = BART._rfx_ridge_directions(hcat(o, z), hcat(1 .- z, z), :columns)
        @test found.A == reshape([0.0, 1.0], 2, 1) && found.record === :translation
        # A rank-deficient Phi: the span rule does not run; the exact-column
        # pairs remain (3.2 step 1).
        Zd = hcat(o, o)
        @test !BART._ridge_span(Zd, hcat(1 .- z, z)).full_rank
        @test BART._rfx_ridge_directions(Zd, hcat(1 .- z, z), :span).record === :none
        found = BART._rfx_ridge_directions(Zd, hcat(o, x), :span)
        @test found.A == [1.0 0.0; 0.0 1.0] && found.U == [1.0 1.0; 0.0 0.0]
        @test found.kinds == [:column, :column]
        # Order independence: rows permuted and duplicated.
        W = hcat(1 .- z, z, x)
        perm = randperm(Xoshiro(2), n)
        dup = vcat(perm, perm[1:200])
        @test rl_dirs(BART._ridge_span(o[:, :], W).directions) ==
            rl_dirs(BART._ridge_span(o[dup, :], W[dup, :]).directions)
        @test rl_dirs(BART._bcf_span_directions(hcat(1 .- z1, z1, x), B2, false, :span)) ==
            rl_dirs(
            BART._bcf_span_directions(
                hcat(1 .- z1, z1, x)[dup, :], B2[dup, :], false,
                :span
            )
        )
        # A floating-point proposal of dependent rows still converges to the
        # exact null space (its RREF, which is canonical).
        M = hcat(o, -(1 .- z), -z, -x)[1:50, :]
        M = vcat(M[1:1, :], 2 .* M[1:1, :], M[2:end, :])
        canon(N) = (R = permutedims(N); BART._ridge_rref!(R); R)
        Nd = BART._ridge_nullspace(M; proposal = [1, 2])
        @test canon(Nd) == canon(BART._ridge_nullspace(M))
        @test all(iszero, BART._BigQ.(M) * Nd) && size(Nd, 2) == 1
        # The early exit (3.2 step 8): M-2 is not entered on [1] or on any
        # basis whose exact-column directions already reach min(a, rank W).
        entries() = BART._RIDGE_SPAN_ENTRIES[]
        before = entries()
        rfx(o[:, :])
        rfx(hcat(o, x))
        BART._rfx_ridge_directions(hcat(o, x), hcat(o, x), :span)
        BART._bcf_span_directions(o[:, :], Z1, false, :span)
        BART._bcf_span_directions(o[:, :], Z1, true, :span)
        BART._bcf_span_directions(hcat(o, z), Z1, true, :span)
        BART._bcf_span_directions(hcat(o, 1 .- z), Z1, true, :span)
        BART._bcf_span_directions(hcat(o, z1, z2), B2, false, :span)
        BART._bcf_span_directions(hcat(o, z1, z1), reshape(z1, :, 1), false, :span)
        @test entries() == before
        rfx(hcat(1 .- z, z))
        @test entries() == before + 1
        # Coverage compares spans: on [1 z1 z1] main's D-1 pairs z1 with both
        # columns (more directions than dim A_S) and the span adds nothing.
        Wd = hcat(o, z1, z1)
        @test BART._bcf_rfx_ridge(Wd, reshape(z1, :, 1), false).rfx == [2, 3]
        @test isempty(BART._bcf_span_directions(Wd, reshape(z1, :, 1), false, :span))
        # The error-free verification: a row whose floating dot product
        # rounds to zero though its exact value does not, and the reverse.
        terms, expansion = Float64[], Float64[]
        row, v = [1.0, 2.0^-60, -1.0], [1.0, 1.0, 1.0]
        @test (row[1] + row[2]) + row[3] == 0.0
        @test BART._ridge_dot_is_zero(row, v, terms, expansion) === false
        row = [2.0^53, 1.0, -2.0^53, -1.0]
        @test ((row[1] + row[2]) + row[3]) + row[4] != 0.0
        @test BART._ridge_dot_is_zero(row, ones(4), terms, expansion) === true
        # Outside the range of TwoProduct it defers to exact arithmetic.
        @test BART._ridge_dot_is_zero(
            [1.0e-200, -1.0e-200], [1.0e-200, 1.0e-200], terms,
            expansion
        ) === nothing
        @test BART._ridge_dot_is_zero_exact([1.0e-200, -1.0e-200], [1.0e-200, 1.0e-200])
        @test !BART._ridge_dot_is_zero_exact([1.0e-200, -1.0e-200], [1.0e-200, 2.0e-200])
        # In the detection: a column that differs from the constant by less
        # than the rounding of a floating sum is not the constant.
        Wt = reshape([1.0, 1.0, 1.0, 1.0 + 2.0^-52], 4, 1)
        @test BART._ridge_span(ones(4, 1), Wt).dim == 0
        @test BART._rfx_ridge_directions(nothing, Wt, :span).record === :none
    end

    @testset "2. deterministic checks of the move" begin
        spreads = Float64[]
        # bart_random_effects: [1], [1-z z], the rescaled [3] and [0.1], and
        # weights.
        for (label, W, weights, wantA) in (
                ("[1]", ones(6, 1), nothing, 1.0),
                ("[1-z z]", RL_OMZ_Z, nothing, 1.0), ("[3]", fill(3.0, 6, 1), nothing, 1.5),
                ("[0.1]", fill(0.1, 6, 1), nothing, 0.1), ("[1] weights", ones(6, 1), RL_W, 1.0),
            )
            prep, ch = rl_rfx_chain(W; weights)
            s, st = ch.sampler, ch.st
            @test ch.ridge.A == fill(wantA, 1, 1)
            ystar = Float64.(s.target) .+ ch.effects
            lambda = weights === nothing ? ones(6) : copy(RL_W)
            push!(
                spreads, rl_move_check(
                    s, st, ch.effects, ch.partial, ch.ridge; ystar, lambda,
                    v = Float64(s.sigma2)
                )
            )
            rl_bookkeeping_bart(s, st, ch.effects, ch.partial, ch.ridge, ch.scale)
        end
        # The composite: constant leaves Gaussian and probit, a variance
        # forest, a sampled leaf scale, and the leaf basis [1 x] / [1 x].
        for (label, kw) in (
                ("constant", (;)), ("[1-z z]", (rfx_basis = RL_OMZ_Z,)),
                ("probit", (outcome = ProbitOutcome(; offset = 0.1),)),
                ("variance", (ntrees_variance = 1, variance_min_leaf_n = 1, weights = RL_W)),
                ("sampled", (sample_leaf_scale = InverseGammaLeafScale(; shape = 3.0, scale = 0.6),)),
            )
            y = label == "probit" ? Int.(RL_Y .> 0) : RL_Y
            prep = BART._composite_prepare(
                RL_X, y, 1; groups = RL_G, ntrees = 3, max_depth = 3,
                rfx_shape = 2.0, seed = 7, kw...
            )
            ch = BART._CompositeChain(prep.spec, prep.first)
            s = ch.mean
            tau2_initial = Float64(s.tau2)
            @test rl_unequal!(() -> BART._composite_sweep!(ch), s.trees)
            rl_fix_alpha!(ch.rfx, ch.effects)
            BART._composite_set_offsets!(ch)
            if label == "sampled"
                # The conditional reads the current leaf variance.
                @test Float64(s.tau2) != tau2_initial
                @test BART._rfx_forest_level(s)[4] == fill(1 / Float64(s.tau2), 1, 1)
            end
            lambda = ch.ve === nothing ? ones(6) : RL_W .* exp.(-cm_log_variance(ch))
            v = label == "probit" ? 1.0 : Float64(s.sigma2)
            ystar = Float64.(s.target) .+ ch.effects
            push!(
                spreads, rl_move_check(
                    s, ch.rfx, ch.effects, ch.partial, ch.ridge; ystar,
                    lambda, v
                )
            )
            label == "probit" && continue
            rl_bookkeeping_bart(s, ch.rfx, ch.effects, ch.partial, ch.ridge, ch.scale)
        end
        # Probit's bookkeeping: the residual keeps -a c and the target is left
        # alone, so target - residual is the moved forest and the latents'
        # mean, target + offset ... + f, is unchanged.
        prep = BART._composite_prepare(
            RL_X, Int.(RL_Y .> 0), 1; groups = RL_G, ntrees = 3,
            max_depth = 3, outcome = ProbitOutcome(; offset = 0.1), seed = 7
        )
        ch = BART._CompositeChain(prep.spec, prep.first)
        @test rl_unequal!(() -> BART._composite_sweep!(ch), ch.mean.trees)
        s = ch.mean
        target0 = copy(s.target)
        before = Float64.(s.target .- s.residual) .+ ch.effects
        BART._rfx_level_translate!(s, ch.rfx, ch.effects, ch.partial, ch.ridge)
        BART._composite_set_offsets!(ch)
        @test s.target == target0
        f = rl_forest(s, [rl_leaf(s, t, l) for (t, l) in rl_blocks(s)])
        @test maximum(abs.(Float64.(s.target .- s.residual) .- f)) <= 1.0e-12
        @test maximum(abs.(f .+ ch.effects .- before)) <= 1.0e-12 * max(1.0, maximum(abs, before))
        # The leaf basis [1 x] / [1 x] (two directions), with a non-diagonal
        # leaf covariance.
        xb = [0.3, 0.9, 0.1, 0.7, 0.5, 0.2]
        Zx = hcat(ones(6), xb)
        prep = BART._composite_prepare(
            RL_X, RL_Y, 1; groups = RL_G, rfx_basis = Zx, basis = Zx,
            ntrees = 3, max_depth = 3, rfx_shape = 2.0, leaf_covariance = [0.5 0.1; 0.1 0.3],
            seed = 9
        )
        @test size(prep.spec.ridge.A) == (2, 2) && prep.spec.rfx_translation === :translation
        ch = BART._CompositeChain(prep.spec, prep.first)
        s = ch.mean
        @test rl_unequal!(() -> BART._composite_sweep!(ch), s.trees)
        rl_fix_alpha!(ch.rfx, ch.effects)
        BART._composite_set_offsets!(ch)
        ystar = Float64.(s.data.y)
        push!(
            spreads, rl_move_check(
                s, ch.rfx, ch.effects, ch.partial, ch.ridge; ystar,
                lambda = ones(6), v = s.sigma2
            )
        )
        coefs0 = [copy(b) for b in s.coefficients]
        BART._rfx_level_translate!(s, ch.rfx, ch.effects, ch.partial, ch.ridge)
        f = rl_forest(s, [rl_leaf(s, t, l) for (t, l) in rl_blocks(s)])
        # partial == y* - f with y* from the data, not residual + effects.
        @test maximum(abs.(ch.partial .- (ystar .- f))) <= 1.0e-12
        for (t, state) in enumerate(s.trees)
            leafset = Set(BART.leaves(state.tree))
            @test all(
                j -> j in leafset || s.coefficients[t][:, j] == coefs0[t][:, j],
                axes(s.coefficients[t], 2)
            )
        end
        # A leaf basis with a sampled (1 x 1) leaf covariance: P reads the
        # current one.
        prep = BART._composite_prepare(
            RL_X, RL_Y, 1; groups = RL_G, basis = ones(6),
            ntrees = 3, max_depth = 3, sample_leaf_scale = true, seed = 11
        )
        ch = BART._CompositeChain(prep.spec, prep.first)
        s = ch.mean
        initial = copy(s.leaf_covariance)
        for _ in 1:20
            BART._composite_sweep!(ch)
        end
        @test s.leaf_covariance != initial
        @test BART._rfx_forest_level(s)[4] === s.leaf_precision
        @test s.leaf_precision[1, 1] ≈ 1 / s.leaf_covariance[1, 1] rtol = 1.0e-14
        rl_report("closed forms along the move (largest spread)", maximum(spreads))

        @testset "the leaf-basis residual against the response" begin
            # On fixed data, after 200 sweeps with the move, the residual is
            # y* - u - f with f from the trees and coefficients; without the
            # update of `partial` it drifts.
            function drift(update)
                prep = BART._composite_prepare(
                    RL_X, RL_Y, 1; groups = RL_G, basis = hcat(
                        ones(6),
                        RL_V
                    ), ntrees = 2, max_depth = 2, seed = 13
                )
                ch = BART._CompositeChain(prep.spec, prep.first)
                s = ch.mean
                ridge = ch.ridge
                @test ridge !== nothing
                ystar = Float64.(s.data.y)
                worst = 0.0
                for _ in 1:200
                    if update
                        BART._composite_sweep!(ch)
                    else
                        # The sweep with the move but without its update of
                        # `partial` (a control).
                        BART._composite_mean_sweep!(ch, false)
                        BART._composite_rfx_inputs!(ch)
                        BART._rfx_update!(s.rng, ch.rfx, ch.partial, Float64(s.sigma2))
                        BART._rfx_effects!(ch.effects, ch.rfx)
                        saved = copy(ch.partial)
                        BART._rfx_level_translate!(s, ch.rfx, ch.effects, ch.partial, ridge)
                        ch.partial .= saved
                        BART._composite_set_offsets!(ch)
                    end
                    f = rl_forest(s, [rl_leaf(s, t, l) for (t, l) in rl_blocks(s)])
                    worst = max(worst, maximum(abs.(s.residual .- (ystar .- ch.effects .- f))))
                end
                return worst
            end
            good, bad = drift(true), drift(false)
            rl_report(
                "leaf-basis residual after 200 sweeps (with, without the update)",
                (good, bad)
            )
            @test good <= 1.0e-12
            @test bad > 1.0e-3
        end

        @testset "refusals" begin
            # alpha_j = 0 on each moved column: NumericalStateError naming it,
            # the state unchanged.
            for (W, cols) in ((ones(6, 1), [1]), (RL_OMZ_Z, [1, 2]))
                prep, ch = rl_rfx_chain(W)
                s, st = ch.sampler, ch.st
                for j in cols
                    saved = copy(st.alpha)
                    st.alpha[j] = 0.0
                    xi, values, res = copy(st.xi), [copy(t.tree.value) for t in s.trees],
                        copy(s.residual)
                    err = try
                        BART._rfx_level_translate!(s, st, ch.effects, ch.partial, ch.ridge)
                        nothing
                    catch e
                        e
                    end
                    @test err isa BART.NumericalStateError
                    @test occursin("alpha[$j]", sprint(showerror, err))
                    @test st.xi == xi && s.residual == res &&
                        all(t -> s.trees[t].tree.value == values[t], eachindex(values))
                    st.alpha .= saved
                end
            end
        end

        @testset "bcf: the joint draw with the span's columns, and B2 along u_L" begin
            bspreads = Float64[]
            for (label, Z, W, kw) in (
                    (
                        "[1-z z] fixed, intercept", LM_Z1, RL_OMZ_Z,
                        (treatment_intercept = true,),
                    ),
                    ("[1-z z] fixed, no intercept", LM_Z1, RL_OMZ_Z, (;)),
                    (
                        "[1-z z] adaptive", LM_Z1, RL_OMZ_Z, (
                            adaptive_coding = true,
                            treatment_intercept = true,
                        ),
                    ),
                    ("[z] adaptive", LM_Z1, reshape(LM_Z1, :, 1), (adaptive_coding = true,)),
                    ("[1+z] fixed", LM_Z1, reshape(1 .+ LM_Z1, :, 1), (treatment_intercept = true,)),
                )
                prep, ch = lm_chain(Z, LM_Y, StableRNG(31); rfx_basis = W, kw...)
                @test !isempty(ch.opts.span_columns)
                @test lm_unequal!(ch)
                lm_fix_alpha!(ch)
                V0 = isempty(ch.tau0) ? 1.0 : 1 / ch.tau0_precision
                F, m, w, wm, A0, Ab, Am, U = BART._bcf_span_conditional(ch)
                P = Matrix(F)
                d = size(P, 1)
                dense = lm_dense_A(ch, A0, Ab, Am, U, w, wm, V0)
                Pd = dense.D' * dense.Lam * dense.D
                @test P ≈ Pd rtol = 1.0e-12
                md = -(Pd \ (dense.D' * dense.Lam * dense.x))
                @test isapprox(m, md; rtol = 1.0e-10, atol = 1.0e-12 * max(1.0, maximum(abs, md)))
                # (N) on the rows: each column of the move leaves the mean
                # unchanged.
                B = ch.tau.basis
                for col in 1:d
                    mu_change = Am[1, col]
                    tchange = [
                        dot(B[i, :], (isempty(ch.tau0) ? 0.0 : A0[:, col]) .- Ab[:, col])
                            for i in 1:6
                    ]
                    uchange = [dot(ch.rfx.basis[i, :], U[:, col]) for i in 1:6]
                    @test maximum(abs.(mu_change .+ tchange .- uchange)) <= 1.0e-12
                end
                tau, mu, st = ch.tau, ch.mu, ch.rfx
                intercept = !isempty(ch.tau0)
                values0 = lm_mu_values(ch)
                lambda = lm_lambda(ch)
                Sinv = tau.leaf_precision
                tau2 = Float64(mu.tau2)
                function logpi(c)
                    t0 = intercept ? ch.tau0 .+ A0 * c : Float64[]
                    db, du, dm = Ab * c, U * c, (Am * c)[1]
                    coefs = [copy(b) for b in tau.coefficients]
                    lp = intercept ? -sum(abs2, t0) / (2V0) : 0.0
                    for (t, state) in enumerate(tau.trees), leaf in BART.leaves(state.tree)
                        coefs[t][:, leaf] .-= w[t] .* db
                        lp -= dot(coefs[t][:, leaf], Sinv * coefs[t][:, leaf]) / 2
                    end
                    vals = [vt .+ wm[t] * dm for (t, vt) in enumerate(values0)]
                    lp -= sum(sum(abs2, vt) for vt in vals) / (2tau2)
                    xi = [
                        st.xi[j, g] - du[j] / st.alpha[j] for j in axes(st.xi, 1),
                            g in axes(st.xi, 2)
                    ]
                    for j in axes(xi, 1)
                        lp -= sum(abs2, view(xi, j, :)) / (2 * st.s[j])
                    end
                    resid = ch.ystar .- lm_mu_trees(ch, vals) .- lm_term(ch, t0, coefs) .-
                        lm_effects(ch, xi)
                    return lp - sum(lambda .* resid .^ 2) / (2 * tau.sigma2)
                end
                lognormal(c) = -dot(c .- m, P * (c .- m)) / 2
                crng = StableRNG(5000 + d)
                cs = vcat([zeros(d)], [2.0 .* randn(crng, d) for _ in 1:4])
                vals = [logpi(c) - lognormal(c) for c in cs]
                spread = maximum(abs.(vals .- vals[1]))
                @test spread <= 1.0e-11 * max(1.0, abs(vals[1]))
                push!(bspreads, spread)
                # The bookkeeping.
                before = ch.mu_fit .+ ch.tau_fit .+ ch.rfx_fit
                big = max(1.0, maximum(abs, before), maximum(abs, ch.mu_fit))
                BART._bcf_translate_span!(ch)
                trees = lm_mu_trees(ch)
                @test maximum(abs.(Float64.(mu.target .- mu.residual) .- trees)) <= 1.0e-12 * big
                @test maximum(abs.(ch.mu_fit .- trees)) <= 1.0e-12 * big
                @test maximum(abs.(ch.mu_fit .+ ch.tau_fit .+ ch.rfx_fit .- before)) <= 1.0e-12 * big
                @test ch.rfx_fit == BART._rfx_effects!(zeros(6), st)
                @test maximum(abs.(lm_term(ch, ch.tau0) .- ch.tau_fit)) <= 1.0e-12 * big
                @test BART._check_residual!(mu, false) <= 1.0e-12 * big
                # The refusal on each moved column.
                for j in axes(U, 1)
                    any(!iszero, view(U, j, :)) || continue
                    saved = st.alpha[j]
                    st.alpha[j] = 0.0
                    xi = copy(st.xi)
                    err = try
                        BART._bcf_translate_span!(ch)
                        nothing
                    catch e
                        e
                    end
                    @test err isa BART.NumericalStateError &&
                        occursin("alpha[$j]", sprint(showerror, err))
                    @test st.xi == xi
                    st.alpha[j] = saved
                end
            end
            rl_report("bcf span closed forms (largest spread)", maximum(bspreads))
            # B2 along a span-found level, rescaled (a_L = 1.5) and not
            # ((1, 1) on [1-z z]).
            for (W, aL) in ((fill(3.0, 6, 1), 1.5), (RL_OMZ_Z, 1.0))
                prep, ch = lm_chain(
                    LM_Z1, LM_Y, StableRNG(37); rfx_basis = W,
                    adaptive_coding = true
                )
                @test ch.opts.span_level !== nothing && ch.opts.span_level.a == aL
                @test prep.level_translation === :span
                @test lm_unequal!(ch)
                lm_fix_alpha!(ch)
                mu, st, tau = ch.mu, ch.rfx, ch.tau
                F, m, wm, n_on = BART._bcf_shift_conditional(ch)
                @test n_on
                P = Matrix(F)
                level = ch.opts.span_level
                model = rl_b2_model(ch)
                Q = model.Lam .+ model.Xd' * (model.prec .* model.Xd)
                @test P ≈ model.D' * Q * model.D rtol = 1.0e-12
                x0 = model.get()
                rd = model.D' * (model.Xd' * (model.prec .* model.ystar) .- Q * x0)
                @test isapprox(P * m, rd; rtol = 1.0e-10, atol = 1.0e-12 * max(1.0, maximum(abs, rd)))
                logpi(x) = -dot(x, model.Lam * x) / 2 -
                    sum(model.prec .* (model.ystar .- model.Xd * x) .^ 2) / 2
                lognormal(c) = -dot(c .- m, P * (c .- m)) / 2
                crng = StableRNG(6000)
                cs = vcat([zeros(3)], [0.8 .* randn(crng, 3) for _ in 1:4])
                vals = [logpi(x0 .+ model.D * c) - lognormal(c) for c in cs]
                @test maximum(abs.(vals .- vals[1])) <= 1.0e-11 * max(1.0, abs(vals[1]))
                # B2 through the package, and the refusal on every column of
                # u_L, before anything changes.
                BART._bcf_coding_shift!(ch)
                @test maximum(abs.(lm_mu_trees(ch) .- ch.mu_fit)) <= 1.0e-12
                @test ch.rfx_fit == BART._rfx_effects!(zeros(6), st)
                @test tau.residual ≈ ch.ystar .- ch.mu_fit .- ch.rfx_fit .- ch.tau_fit atol = 1.0e-12
                for j in eachindex(level.u)
                    level.u[j] == 0 && continue
                    saved = st.alpha[j]
                    st.alpha[j] = 0.0
                    coding, xi = copy(ch.coding), copy(st.xi)
                    err = try
                        BART._bcf_coding_shift!(ch)
                        nothing
                    catch e
                        e
                    end
                    @test err isa BART.NumericalStateError &&
                        occursin("alpha[$j]", sprint(showerror, err))
                    @test ch.coding == coding && st.xi == xi
                    st.alpha[j] = saved
                end
            end
        end
    end

    @testset "3. exact posteriors (iid draws, one move each)" begin
        # The random-effects sub-model through the package's own move.
        function rfx_case(W; ridge = nothing, seed = 41, controls = ())
            prep, ch = rl_rfx_chain(W; seed = seed)
            s, st = ch.sampler, ch.st
            truth = ch.ridge
            ystar = Float64.(s.target) .+ ch.effects
            model = rl_rfx_model(s, st, truth; ystar, lambda = ones(6), v = Float64(s.sigma2))
            correct = rl_iid(
                model, () -> BART._rfx_level_translate!(
                    s, st, ch.effects,
                    ch.partial, truth
                ); seed = seed
            )
            out = [correct]
            for control in controls
                zc = rl_iid(
                    model, () -> rl_rfx_move!(
                        s, st, ch.effects, ch.partial,
                        control === :nonnull ? BART._RfxRidge(fill(1.0, 1, 1), [1.0 0.0]') :
                            control === :a_as_one ? BART._RfxRidge(fill(1.0, 1, 1), truth.U) : truth;
                        no_rfx_prior = control === :no_rfx_prior,
                        xi_units = control === :xi_units
                    ); seed = seed + 1
                )
                push!(out, zc)
            end
            return out
        end
        r0 = rfx_case(ones(6, 1))
        rl_report("iid (R0) [1], M-1", r0[1])
        @test r0[1] < RL_Z
        r1 = rfx_case(RL_OMZ_Z; controls = (:nonnull, :xi_units, :no_rfx_prior))
        rl_report("iid (R1) [1-z z]; controls non-null, xi units, rfx prior dropped", r1)
        @test r1[1] < RL_Z
        @test all(>(3 * RL_Z), r1[2:end])
        r2 = rfx_case(fill(3.0, 6, 1); controls = (:a_as_one,))
        rl_report("iid (R2) [3] rescaled (1.5, 0.5); control a as 1", r2)
        @test r2[1] < RL_Z && r2[2] > 3 * RL_Z
        # The composite's leaf basis: (C1) Z = W = [1 x], two directions,
        # non-diagonal Sigma, with the xi-units control; (C2) Z = [1 x],
        # W = [1-z z].
        xb = [0.3, 0.9, 0.1, 0.7, 0.5, 0.2]
        for (label, W) in (("C1", hcat(ones(6), xb)), ("C2", RL_OMZ_Z))
            prep = BART._composite_prepare(
                RL_X, RL_Y, 1; groups = RL_G, rfx_basis = W,
                basis = hcat(ones(6), xb), ntrees = 3, max_depth = 3, rfx_shape = 2.0,
                leaf_covariance = [0.5 0.1; 0.1 0.3], seed = 43
            )
            ch = BART._CompositeChain(prep.spec, prep.first)
            s, st = ch.mean, ch.rfx
            @test rl_unequal!(() -> BART._composite_sweep!(ch), s.trees)
            rl_fix_alpha!(st, ch.effects)
            model = rl_rfx_model(
                s, st, ch.ridge; ystar = Float64.(s.data.y), lambda = ones(6),
                v = s.sigma2
            )
            zc = rl_iid(
                model, () -> BART._rfx_level_translate!(
                    s, st, ch.effects, ch.partial,
                    ch.ridge
                ); seed = 45
            )
            rl_report("iid ($label) leaf basis", zc)
            @test zc < RL_Z
            if label == "C1"
                zx = rl_iid(
                    model, () -> rl_rfx_move!(
                        s, st, ch.effects, ch.partial, ch.ridge;
                        xi_units = true
                    ); seed = 46
                )
                rl_report("iid (C1) control xi units", zx)
                @test zx > 3 * RL_Z
            end
        end
        # bcf: (B1) fixed [1-z z], c_1 + D-1 + span level; (B2) adaptive [z],
        # c_1 + the z direction; (B3) adaptive [1-z z], c_1 + D-2 + span level;
        # (B4) as B3 without an intercept (D-2 on the leaves).
        function bcf_case(W; seed, kw...)
            prep, ch = lm_chain(LM_Z1, LM_Y, StableRNG(seed); rfx_basis = W, kw...)
            @test lm_unequal!(ch)
            lm_fix_alpha!(ch)
            return ch, rl_bcf_model(ch)
        end
        nmain(ch) = size(BART._bcf_span_columns(ch)[2], 2) - length(ch.opts.span_columns)
        level_10(cols) = (cols[4][:, end] .= [1.0, 0.0]; cols)
        ch, model = bcf_case(RL_OMZ_Z; seed = 51, treatment_intercept = true)
        b1 = rl_iid(model, () -> BART._bcf_translate_span!(ch); seed = 52)
        b1c = rl_iid(model, () -> rl_bcf_span_move!(ch; modify = level_10); seed = 53)
        b1d = rl_iid(model, () -> rl_bcf_span_move!(ch; block = nmain(ch)); seed = 54)
        rl_report(
            "iid (B1) fixed [1-z z]; controls level (1, 0), block-diagonal P",
            (b1, b1c, b1d)
        )
        @test b1 < RL_Z && b1c > 3 * RL_Z && b1d > 3 * RL_Z
        ch, model = bcf_case(
            reshape(LM_Z1, :, 1); seed = 55, adaptive_coding = true,
            treatment_intercept = true
        )
        no_amu(cols) = (cols[3][1, end] = 0.0; cols)
        # 800,000 draws: at the state the chain reaches with the scale move of
        # the working parameter (design note specs/rfx-scale-move) the
        # control reached 12.1 at 200,000; lengthened, not dropped.
        b2 = rl_iid(model, () -> BART._bcf_translate_span!(ch); seed = 56, N = 800_000)
        b2c = rl_iid(
            model, () -> rl_bcf_span_move!(ch; modify = no_amu); seed = 57,
            N = 800_000
        )
        rl_report("iid (B2) adaptive [z]; control without A_mu", (b2, b2c))
        @test b2 < RL_Z && b2c > 3 * RL_Z
        ch, model = bcf_case(
            RL_OMZ_Z; seed = 58, adaptive_coding = true,
            treatment_intercept = true
        )
        b3 = rl_iid(model, () -> BART._bcf_translate_span!(ch); seed = 59)
        b3c = rl_iid(model, () -> rl_bcf_span_move!(ch; modify = level_10); seed = 60)
        rl_report("iid (B3) adaptive [1-z z]; control level (1, 0)", (b3, b3c))
        @test b3 < RL_Z && b3c > 3 * RL_Z
        ch, model = bcf_case(RL_OMZ_Z; seed = 61, adaptive_coding = true)
        flip(cols) = (cols[2][:, 1] .*= -1; cols)
        b4 = rl_iid(model, () -> BART._bcf_translate_span!(ch); seed = 62)
        b4c = rl_iid(model, () -> rl_bcf_span_move!(ch; modify = flip); seed = 63)
        rl_report(
            "iid (B4) adaptive [1-z z], no intercept; control D-2 leaves' sign",
            (b4, b4c)
        )
        @test b4 < RL_Z && b4c > 3 * RL_Z
        # B2 along the rescaled span level of [3] (a_L = 1.5), with the
        # control that takes its data term as 1.
        prep, ch = lm_chain(
            LM_Z1, LM_Y, StableRNG(64); rfx_basis = fill(3.0, 6, 1),
            adaptive_coding = true
        )
        @test lm_unequal!(ch)
        lm_fix_alpha!(ch)
        model = rl_b2_model(ch)
        uL = ch.opts.span_level.u
        b2r = rl_iid(model, () -> BART._bcf_coding_shift!(ch); seed = 65)
        b2rc = rl_iid(
            model, () -> BART._bcf_coding_shift!(ch; span_level = (a = 1.0, u = uL));
            seed = 66
        )
        rl_report("iid (B2r) B2 along the rescaled level; control data term 1", (b2r, b2rc))
        @test b2r < RL_Z && b2rc > 3 * RL_Z
    end

    @testset "4. Geweke (statistics recorded before the data are redrawn)" begin
        # bart_random_effects.
        rl_assert_correct("(a) [1], M-1", () -> rl_geweke(rl_rfx_make(ones(6, 1); seed = 71)))
        for variant in (:xi_units, :tau2_doubled)
            rl_assert_control(
                "(a) [1], $variant",
                () -> rl_geweke(rl_rfx_make(ones(6, 1); seed = 71, variant))
            )
        end
        @test_throws BART.NumericalStateError rl_geweke(
            rl_rfx_make(
                ones(6, 1); seed = 71,
                variant = :stale_residual
            )
        )
        rl_report("Geweke (a) [1], stale residual", "raised NumericalStateError")
        zp, _ = rl_geweke(rl_rfx_make(ones(6, 1); seed = 71, variant = :no_rfx_prior))
        rl_report("Geweke (a) [1], rfx prior dropped (observed, not asserted)", zp)
        rl_assert_correct("(b) [1-z z], M-2", () -> rl_geweke(rl_rfx_make(RL_OMZ_Z; seed = 73)))
        rl_assert_control(
            "(b) [1-z z], non-null u = (1, 0)", () -> rl_geweke(
                rl_rfx_make(
                    RL_OMZ_Z; seed = 73, ridge = BART._RfxRidge(fill(1.0, 1, 1), [1.0 0.0]')
                )
            )
        )
        rl_assert_correct(
            "(c) [1], weights",
            () -> rl_geweke(rl_rfx_make(ones(6, 1); seed = 75, weights = RL_W))
        )
        rl_assert_correct(
            "(d) [3], rescaled (1.5, 0.5), 40 x 20,000",
            () -> rl_geweke(rl_rfx_make(fill(3.0, 6, 1); seed = 77); len = 20_000)
        )
        rl_assert_control(
            "(d) [3], a taken as 1", () -> rl_geweke(
                rl_rfx_make(
                    fill(3.0, 6, 1);
                    seed = 77, ridge = BART._RfxRidge(fill(1.0, 1, 1), fill(0.5, 1, 1))
                )
            )
        )
        rl_assert_correct(
            "(e) [1-z z], three trees of depth up to 3",
            () -> rl_geweke(rl_rfx_make(RL_OMZ_Z; seed = 79, ntrees = 3, max_depth = 3))
        )
        rl_assert_control(
            "(e) [1-z z], three trees, non-null u = (1, 0)",
            () -> rl_geweke(
                rl_rfx_make(
                    RL_OMZ_Z; seed = 79, ntrees = 3, max_depth = 3,
                    ridge = BART._RfxRidge(fill(1.0, 1, 1), [1.0 0.0]')
                )
            )
        )
        # bart_composite.
        rl_assert_correct(
            "(f) composite, probit, [1]",
            () -> rl_geweke(rl_composite_make(; seed = 81, probit = true))
        )
        rl_assert_correct(
            "(g) composite, variance forest and weights, [1-z z]",
            () -> rl_geweke(
                rl_composite_make(;
                    seed = 83, variance = true,
                    rfx_basis = RL_OMZ_Z
                )
            )
        )
        rl_assert_correct(
            "(h) composite, sampled leaf scale, [1]",
            () -> rl_geweke(rl_composite_make(; seed = 85, sampled = true))
        )
        rl_assert_correct(
            "(i) composite, leaf basis [1 v], [1-z z]",
            () -> rl_geweke(
                rl_composite_make(;
                    seed = 87, basis = hcat(ones(6), RL_V),
                    rfx_basis = RL_OMZ_Z
                )
            )
        )
        # bcf.
        level_10!(c) = rl_bcf_span_move!(
            c; modify = cols -> (
                cols[4][:, end] .= [1.0, 0.0];
                cols
            )
        )
        rl_assert_correct(
            "(j) bcf, fixed [1-z z], intercept",
            () -> rl_geweke(rl_bcf_make(RL_OMZ_Z; seed = 91, treatment_intercept = true))
        )
        rl_assert_control(
            "(j) bcf, fixed [1-z z], level u = (1, 0)",
            () -> rl_geweke(
                rl_bcf_make(
                    RL_OMZ_Z; seed = 91, treatment_intercept = true,
                    translate! = level_10!
                )
            )
        )
        rl_assert_correct(
            "(k) bcf, adaptive [1-z z] (B2 along u_L)",
            () -> rl_geweke(
                rl_bcf_make(
                    RL_OMZ_Z; seed = 93, adaptive_coding = true,
                    treatment_intercept = true
                )
            )
        )
        rl_assert_correct(
            "(l) bcf, adaptive [z]",
            () -> rl_geweke(
                rl_bcf_make(
                    reshape(LM_Z1, :, 1); seed = 95,
                    adaptive_coding = true
                )
            )
        )
    end

    @testset "5. draws unchanged where main's directions span S" begin
        Xb = reshape(collect(range(0.0, 1.0; length = 40)), 40, 1)
        zb = Float64.(repeat([0, 1, 1, 0], 10))
        z2b = Float64.(repeat([1, 0, 0, 1, 1], 8))
        gb = repeat(1:4, 10)
        yb = sin.(3 .* vec(Xb)) .+ zb .+ [-0.4, 0.1, 0.3, 0.6][gb]
        base = (
            propensity = nothing, ntrees_mu = 4, ntrees_tau = 2, nsave = 6, nburn = 6,
            nchains = 2, seed = 23, groups = gb,
        )
        fitdoc(Z, kw) = BART._fit_document(lm_fit(Xb, Z, yb; base..., kw...))["fit"]
        for (Z, kw) in (
                (zb, (;)), (zb, (rfx_basis = hcat(ones(40), zb),)),
                (
                    zb, (
                        rfx_basis = hcat(ones(40), 1 .- zb), adaptive_coding = true,
                        treatment_intercept = true,
                    ),
                ),
                (hcat(zb, z2b), (rfx_basis = hcat(ones(40), zb, z2b),)),
                (zb, (rfx_basis = hcat(ones(40), zb, zb),)),
            )
            a = fitdoc(Z, (; kw..., _ridge_detection = :span))
            b = fitdoc(Z, (; kw..., _ridge_detection = :columns))
            @test isequal(a, b)
        end
        # bart_random_effects with the switch at :none: the recorded short run
        # of the function before the change (main a89db97).
        Xs = reshape(collect(0.0:0.05:1.95), 40, 1)
        gs = repeat([1, 2, 3, 4], 10)
        ys = vec(Xs) .+ [-1.0, -0.2, 0.3, 1.1][gs] .+ 0.1 .* cos.(7 .* (1:40))
        kws = (
            ntrees = 3, nsave = 4, nburn = 3, nchains = 2, seed = 17,
            basis = hcat(ones(40), Float64.(gs .> 2)),
        )
        # Main's kernel of the block (the scale move of the working parameter
        # off, design note specs/rfx-scale-move): the recorded run predates it.
        function short(rule)
            prep = BART._rfx_prepare(
                Xs, ys, gs; kws..., _rfx_level_rule = rule,
                _rfx_scale_move = :none
            )
            parts = [BART._rfx_run_chain(prep, c) for c in 1:2]
            return (
                effects = vec(cat([p.effects for p in parts]...; dims = 3)),
                sigma = vcat([p.sigma for p in parts]...),
                group_variance = vec(hcat([p.group_variance for p in parts]...)),
            )
        end
        recorded_effects = [
            -0.48549541930236767, -2.2654588852446493, 0.4719998585968843,
            -1.0648592670848307, 0.6524949649765289, 0.27136209303453424, 1.0576312392918352,
            0.602220944833091, -0.43568418854588814, 0.4336336582481695, 0.5993146137871591,
            -1.0285696016046242, -0.9567790239713437, 1.8242302739652392, 0.6901389326291574,
            0.9974543899582405, -0.440265565800389, 0.513860610689435, 0.44905435646037073,
            0.769715079211, 0.7282235877189972, 0.21823673535486346, 2.0717204545620875,
            -0.33189759675071556, -0.3591107148752814, 1.334004352337929, 0.45503103057869443,
            1.9960279950904507, 1.909734412351341, -0.9352725486762388, -0.2674306180095731,
            1.9941063863051458, -1.2374830794777025, 1.6167336266695829, -0.380863924475158,
            -1.1599936156213364, -0.6341522962611834, 0.6880868769235213, -1.292671567721255,
            2.050551365517368, -1.072032472249809, -1.9246970548716864, -0.49305152797621765,
            0.6162633156810728, -0.4178038726559491, 0.5248897797300798, 1.4318838785493786,
            -0.4713505931296694, -1.1100438952917135, 1.1010553712024664, -0.2971124885530363,
            -3.142555886657016, 0.4250277798198547, -0.26367656873858586, 0.535116998313483,
            0.5000337277367154, -1.1123944406127595, 1.2610801817072212, -0.29787201150249254,
            3.9362210059679374, 0.48978245173268586, -0.2649590793577432, 0.9752594007936577,
            0.05392447263584108,
        ]
        recorded_sigma = [
            0.19797797925927893, 0.23081336509075023, 0.2047654258866505,
            0.15077295345722594, 0.31247862256935166, 0.3035020989582039, 0.25056263200099,
            0.17590609813986163,
        ]
        recorded_group_variance = [
            3.442326433666108, 1.7634466151417516, 4.91530399945063,
            2.5133849871314755, 4.566526012521803, 3.632841549797652, 5.474457770169462,
            2.009062287640323, 3.035988068174148, 5.308364696882146, 2.5584287753922714,
            2.2395956169731024, 1.0557361316371165, 2.37567000429165, 1.1147912991999234,
            3.1337988673854094,
        ]
        off = short(:none)
        @test isapprox(off.effects, recorded_effects; atol = 1.0e-11, rtol = 1.0e-11)
        @test isapprox(off.sigma, recorded_sigma; atol = 1.0e-11, rtol = 1.0e-11)
        @test isapprox(off.group_variance, recorded_group_variance; atol = 1.0e-11, rtol = 1.0e-11)
        @test short(:span).effects != off.effects
        @test short(:columns).effects == short(:span).effects
        # The bcf switches act on what the span finds: _level_translation =
        # :none removes the span level of [1-z z]; _rfx_translation = :none
        # the combined direction of [1+z].
        omz = hcat(1 .- zb, zb)
        for (W, kw, field) in (
                (omz, (_level_translation = :none,), :level_translation),
                (reshape(1 .+ zb, :, 1), (_rfx_translation = :none,), :rfx_translation),
            )
            prep = BART._bcf_prepare(Xb, zb, yb; base..., rfx_basis = W, kw...)
            @test isempty(prep.span_columns) && getfield(prep, field) === :none
            a = BART._fit_document(lm_fit(Xb, zb, yb; base..., rfx_basis = W, kw...))["fit"]
            b = BART._fit_document(
                lm_fit(
                    Xb, zb, yb; base..., rfx_basis = W, kw...,
                    _ridge_detection = :columns
                )
            )["fit"]
            @test isequal(a, b)
            on = BART._bcf_prepare(Xb, zb, yb; base..., rfx_basis = W)
            @test getfield(on, field) === :span && !isempty(on.span_columns)
        end
        # The exported functions refuse the internal switches.
        for f in (
                () -> bart_random_effects(Xs, ys, gs; nsave = 1, _rfx_level_rule = :none),
                () -> bart_composite(Xs, ys; groups = gs, nsave = 1, _rfx_level_rule = :none),
                () -> bcf(Xb, zb, yb; propensity = nothing, nsave = 1, _ridge_detection = :columns),
            )
            err = try
                f()
                nothing
            catch e
                e
            end
            @test err isa ArgumentError
            @test occursin("_rfx_level_rule", sprint(showerror, err)) ||
                occursin("_ridge_detection", sprint(showerror, err))
        end
        @test_throws ArgumentError BART._rfx_prepare(
            Xs, ys, gs; nsave = 1,
            _rfx_level_rule = :sometimes
        )
        @test_throws ArgumentError BART._composite_prepare(
            Xs, ys, 1; groups = gs,
            _rfx_level_rule = :sometimes
        )
        @test_throws ArgumentError BART._bcf_prepare(Xb, zb, yb; base..., _ridge_detection = :all)
    end

    @testset "6. fit format 16" begin
        Xs = reshape(collect(0.0:0.05:1.95), 40, 1)
        gs = repeat([1, 2, 3, 4], 10)
        zs = Float64.(gs .> 2)
        ys = vec(Xs) .+ [-1.0, -0.2, 0.3, 1.1][gs] .+ 0.3 .* zs
        small = (ntrees = 3, nsave = 4, nburn = 3, seed = 19)
        roundtrip(fit) = load_fit(seekstart((io = IOBuffer(); save_fit(io, fit); io)))
        doc(fit) = BART._fit_document(fit)
        # The three fits with each value; a round trip keeps every field.
        rfx_fits = Dict(
            :translation => bart_random_effects(Xs, ys, gs; small...),
            :span => bart_random_effects(Xs, ys, gs; basis = hcat(1 .- zs, zs), small...),
            :none => bart_random_effects(Xs, ys, gs; basis = zs, small...)
        )
        for (value, fit) in rfx_fits
            @test fit.level_translation === value
            back = roundtrip(fit)
            @test isequal(doc(back)["fit"], doc(fit)["fit"])
            @test doc(fit)["version"] == 16 == BART._FIT_FORMAT_VERSION
        end
        cmp_fits = Dict(
            :translation => bart_composite(Xs, ys; groups = gs, small...),
            :span => bart_composite(
                Xs, ys; groups = gs, rfx_basis = hcat(1 .- zs, zs),
                small...
            ),
            :none => bart_composite(Xs, ys; small...)
        )
        for (value, fit) in cmp_fits
            @test fit.rfx_translation === value
            @test isequal(doc(roundtrip(fit))["fit"], doc(fit)["fit"])
        end
        bk = (
            propensity = nothing, ntrees_mu = 3, ntrees_tau = 2, nsave = 4, nburn = 3,
            seed = 29, groups = gs,
        )
        bcf_span_level = bcf(Xs, zs, ys; bk..., rfx_basis = hcat(1 .- zs, zs))
        bcf_span_rfx = bcf(Xs, zs, ys; bk..., rfx_basis = 1 .+ zs)
        @test bcf_span_level.level_translation === :span &&
            bcf_span_level.rfx_translation === :translation
        @test bcf_span_rfx.level_translation === :none && bcf_span_rfx.rfx_translation === :span
        for fit in (bcf_span_level, bcf_span_rfx)
            @test isequal(doc(roundtrip(fit))["fit"], doc(fit)["fit"])
        end
        @test BART._FIT_FORMAT_VERSIONS_READ == Tuple(1:16)
        @test BART._FIELDS_ADDED[end] == (16 => BART._FIELDS_ADDED_V16)
        # (The scale move of the working parameter, design note
        # specs/rfx-scale-move, joined format 16 later with `rfx_scale_move`.)
        @test Dict(t => first.(l) for (t, l) in BART._FIELDS_ADDED_V16) ==
            Dict(
            "RandomEffectsFit" => ["level_translation", "rfx_scale_move"],
            "CompositeFit" => ["rfx_translation", "rfx_scale_move"],
            "BCFFit" => ["rfx_scale_move"]
        )
        # A format-15 record loads with :none (and a BCFFit's values unchanged).
        for fit in (rfx_fits[:translation], cmp_fits[:translation])
            old = deepcopy(doc(fit))
            old["version"] = 15
            BART._strip_added_fields!(old["fit"], 15)
            loaded = BART._fit_from_document(old)
            @test (
                loaded isa RandomEffectsFit ? loaded.level_translation :
                    loaded.rfx_translation
            ) === :none
            # A record older than version 16 that has the field is damaged.
            bad = deepcopy(doc(fit))
            bad["version"] = 15
            @test_throws ArgumentError BART._fit_from_document(bad)
        end
        bcf_default = bcf(Xs, zs, ys; bk...)
        old = deepcopy(doc(bcf_default))
        old["version"] = 15
        BART._strip_added_fields!(old["fit"], 15)    # a BCFFit's rfx_scale_move
        loaded = BART._fit_from_document(old)
        @test loaded.level_translation === :translation && loaded.rfx_translation === :none
        @test loaded.rfx_scale_move === :none
        # The loader accepts the fits the internal switches make.
        switched = Any[]
        prep = BART._rfx_prepare(Xs, ys, gs; small..., _rfx_level_rule = :none)
        @test prep.level_translation === :none
        push!(switched, BART._rfx_assemble(prep, [BART._rfx_run_chain(prep, 1)]))
        # A leaf-basis composite made with :columns where the span would add.
        prep = BART._composite_prepare(
            Xs, ys, 1; groups = gs, basis = hcat(ones(40), zs),
            rfx_basis = hcat(1 .- zs, zs), _rfx_level_rule = :columns, ntrees = 3, seed = 19
        )
        @test prep.spec.rfx_translation === :translation
        push!(switched, BART._composite_run(prep, 4, 3, 1, 1))
        push!(
            switched, lm_fit(
                Xs, zs, ys; bk..., rfx_basis = hcat(1 .- zs, zs),
                _ridge_detection = :columns
            )
        )
        push!(
            switched, lm_fit(
                Xs, zs, ys; bk..., rfx_basis = hcat(1 .- zs, zs),
                _level_translation = :none
            )
        )
        push!(switched, lm_fit(Xs, zs, ys; bk..., _level_translation = :none))
        for fit in switched
            @test isequal(doc(roundtrip(fit))["fit"], doc(fit)["fit"])
        end
        @test switched[3].rfx_translation === :translation &&
            switched[3].level_translation === :none
        # Each refusal.
        function refuses(fit, field, value)
            bad = deepcopy(doc(fit))
            bad["fit"]["fields"][field] = BART._node("symbol", "v" => value)
            return try
                BART._fit_from_document(bad)
                false
            catch err
                err isa ArgumentError && occursin("corrupt fit record", sprint(showerror, err))
            end
        end
        @test refuses(rfx_fits[:translation], "level_translation", "span")   # rerun: M-1
        @test refuses(rfx_fits[:none], "level_translation", "span")          # rerun: nothing
        @test refuses(rfx_fits[:span], "level_translation", "translation")   # no M-1 column
        @test refuses(rfx_fits[:none], "level_translation", "translation")
        @test refuses(rfx_fits[:span], "level_translation", "sometimes")
        @test refuses(cmp_fits[:none], "rfx_translation", "translation")     # no groups
        @test refuses(cmp_fits[:span], "rfx_translation", "translation")     # no M-1 column
        @test refuses(cmp_fits[:translation], "rfx_translation", "span")     # rerun: M-1
        @test refuses(cmp_fits[:translation], "rfx_translation", "always")
        @test refuses(bcf_default, "level_translation", "span")              # M-1 column
        @test refuses(bcf_default, "rfx_translation", "span")                # nothing added
        @test refuses(bcf_span_rfx, "level_translation", "span")             # no level added
        @test refuses(bcf_span_level, "rfx_translation", "span")             # no treatment part
        @test refuses(
            bcf(Xs, zs, ys; bk..., rfx_basis = hcat(ones(40), zs)),
            "rfx_translation", "span"
        )                                       # main covers S
        @test !refuses(bcf_span_level, "level_translation", "none")          # :none accepted
    end

    @testset "7. threads" begin
        code = """
        using BayesianAdditiveRegressionTrees, SHA
        X = reshape(collect(0.005:0.01:0.995), 100, 1); g = repeat(1:4, 25)
        z = Float64.(repeat([0, 1, 1, 0], 25))
        y = sin.(6 .* vec(X)) .+ [-1.0, -0.3, 0.3, 1.0][g] .+ 0.5 .* z
        a = bart_random_effects(X, y, g; basis = hcat(1 .- z, z), ntrees = 5, nsave = 10,
            nburn = 5, nchains = 3, seed = 9)
        b = bart_random_effects(X, y, g; ntrees = 5, nsave = 10, nburn = 5, nchains = 3,
            seed = 9)
        print(bytes2hex(sha256(reinterpret(UInt8, vcat(vec(a.effects), vec(a.sigma),
            vec(b.effects), vec(b.sigma), fitted(a), fitted(b))))))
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
