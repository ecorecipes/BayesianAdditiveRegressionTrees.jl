# The ratio direction of `bcf` under adaptive coding: move B3, the subspace
# translation of the coding shift with the prognostic leaves (design note
# specs/bcf-ratio-direction, src/bcf.jl), and its values of
# `coding_update` in fit format 16.
#
# B3 translates zeta = (b0, b1, every prognostic leaf, xi of the random
# intercepts' level) along the columns of D: e (b0 and b1 by 1), m (the
# prognostic level), n (the intercepts' level (a_L, u_L)) and k Krylov
# vectors of the leaves' conditional precision seeded by Phi' Lambda T; D is
# a function of the held state alone, and the step c is drawn from its
# Gaussian conditional.
#
# In the order of the note's test plan (section 7):
#
# 1. closed forms at B3's site (inside `recode!`, after B1) in every
#    configuration: (P, r) against the dense D'QD and D'(beta - Q zeta),
#    the log density along D, and the bookkeeping of 3.3;
# 2. D recomputed after a step is bitwise equal to D before it (required);
# 3. iid exact posteriors at frozen states through the package's function,
#    with controls that must fail (the residual seed, the leaves' prior
#    halved, a stale T in X D and tau_fit, a_L taken as 1);
# 4. Geweke joint-distribution tests on 40 rows with parameter statistics
#    and standardized residual pivots recorded before the redraw, k = 3 and
#    k = 8, with the controls of item 3;
# 6. the explicit switches reach B2 and B3 and the defaults; refusals;
# 7. the record of fit format 16 and its loader rules;
# and the threads.
#
# (Item 5, the mixing run that decides adoption, is an observation outside
# the suite.) Seeds are fixed and were not selected. Thresholds: 5 standard
# errors with a bound of 0.05 max(1, |exact|) on each Monte Carlo standard
# error; a control exceeds 3 x 5. Uses helpers of test_leaf_scale.jl (ls_*),
# test_bcf_level_scale_moves.jl (lm_*) and test_rfx_level_translation.jl
# (rl_iid), which run before it.

using LinearAlgebra: Symmetric, cholesky, dot
using Statistics: mean
using StableRNGs: StableRNG

const RD_Z = 5.0
const RD_EULER = Base.MathConstants.eulergamma

rd_fmt(x::Real) = abs(x) < 0.01 && x != 0 ? string(round(x; sigdigits = 2)) :
    string(round(x; digits = 2))
function rd_report(label, z)
    REFERENCE_MODE.progress && println(
        stderr, "  bcf ratio direction, ", label, ": ",
        z isa Real ? rd_fmt(z) : z isa Tuple ? join(rd_fmt.(z), ", ") : z
    )
    return nothing
end

# ─── The chains of items 1 to 3 ─────────────────────────────────────────────

# 80 rows, two covariates, four groups, six prognostic trees and three
# treatment trees of depth at most two, adaptive coding.
const RD_N = 80
const RD_DATA = let rng = StableRNG(2026_12_10)
    X = rand(rng, RD_N, 2)
    z = Float64.(rand(rng, RD_N) .< 0.5)
    g = repeat(1:4, RD_N ÷ 4)
    y = sin.(3 .* X[:, 1]) .+ (0.5 .+ X[:, 2]) .* z .+ [-0.6, -0.2, 0.3, 0.5][g] .+
        0.3 .* randn(rng, RD_N)
    w = 0.5 .+ 1.5 .* rand(rng, RD_N)
    (; X, z, g, y, w)
end

# The configurations of item 1: each a keyword set of `rd_chain`.
const RD_CONFIGS = [
    "fixed scale" => (;),
    "intercept" => (treatment_intercept = true,),
    "sampled treatment scale, intercept (composed)" => (
        treatment_intercept = true,
        sample_leaf_scale_tau = true,
    ),
    "sampled prognostic scale" => (sample_leaf_scale_mu = true,),
    "half-Cauchy prognostic scale" => (sample_leaf_scale_mu = :half_cauchy,),
    "half-normal treatment scale, intercept" => (
        treatment_intercept = true,
        sample_leaf_scale_tau = :half_normal,
    ),
    "probit" => (outcome = ProbitOutcome(; offset = 0.1),),
    "weights" => (weights = RD_DATA.w,),
    "variance forest, weights" => (
        weights = RD_DATA.w, ntrees_variance = 2,
        variance_max_depth = 2, variance_min_leaf_n = 5,
    ),
    "arm variances" => (arm_variances = true,),
    "rescaled basis [3]" => (rfx_basis = fill(3.0, RD_N, 1),),
]
rd_y(kw) = haskey(kw, :outcome) ? Float64.(RD_DATA.y .> 0.3) : RD_DATA.y

function rd_config_chain(kw; seed)
    d = RD_DATA
    opts = merge(
        (
            propensity = nothing, ntrees_mu = 6, ntrees_tau = 3, max_depth_mu = 2,
            max_depth_tau = 2, seed = 1, groups = d.g, rfx_shape = 2.0,
            adaptive_coding = true,
        ), kw
    )
    prep = BART._bcf_prepare(d.X, d.z, rd_y(kw); opts...)
    mu, tau = prep.make_samplers(StableRNG(seed))
    return prep, BART._bcf_new_chain(prep, mu, tau)
end

# B1 as the sweep runs it for the chain's coding_update (V-S1 then V-S2 with
# a sampled treatment scale, else the default variant).
function rd_b1!(ch)
    if BART._samples_leaf_variance(ch.tau.model)
        BART._bcf_coding_scale!(ch; variant = :with_scale)
        BART._bcf_coding_scale!(ch; variant = :projected)
    else
        BART._bcf_coding_scale!(ch)
    end
    return nothing
end

# Sweep with B1 and B3 until both forests have unequal leaf counts, then
# return the chain at B3's site (inside `recode!`, after B1) by running
# `at_site(ch)` there once.
function rd_at_site!(ch, at_site; sweeps = 30)
    for _ in 1:sweeps
        BART._bcf_sweep!(ch; recode! = c -> (rd_b1!(c); BART._bcf_coding_subspace!(c)))
    end
    for _ in 1:2_000
        BART._bcf_sweep!(ch; recode! = c -> (rd_b1!(c); BART._bcf_coding_subspace!(c)))
        length(unique(lm_counts(ch.mu))) > 1 && length(unique(lm_counts(ch.tau))) > 1 && break
    end
    out = Ref{Any}(nothing)
    BART._bcf_sweep!(ch; recode! = c -> (rd_b1!(c); out[] = at_site(c)))
    return out[]
end

# The dense linear-Gaussian sub-model of a chain at B3's site in zeta =
# (b0, b1, every prognostic leaf, every xi_{jg}) with the structures, T,
# the precisions, the variances, alpha and s held; D from `dirs` (columns
# e, m, n, Krylov) or none. In the form `rl_iid` reads.
function rd_model(ch, dirs)
    mu, st, tau = ch.mu, ch.rfx, ch.tau
    level = BART._bcf_subspace_level(ch)
    cols = dirs.cols
    k, G = size(st.xi)
    K = length(cols)
    n = length(ch.z)
    dim = 2 + K + k * G
    Lam = zeros(dim, dim)
    Xd = zeros(n, dim)
    T = copy(ch.unit_fit)
    Lam[1, 1] = Lam[2, 2] = 2.0
    for i in 1:n
        Xd[i, ch.z[i] == 1.0 ? 2 : 1] = T[i]
    end
    tau2 = Float64(mu.tau2)
    for (b, (t, l)) in enumerate(cols)
        Lam[2 + b, 2 + b] = 1 / tau2
        for i in BART._node_rows(mu.trees[t], l)
            Xd[i, 2 + b] = 1.0
        end
    end
    for j in 1:k, g in 1:G
        row = 2 + K + (j - 1) * G + g
        Lam[row, row] = 1 / st.s[j]
    end
    for i in 1:n, j in 1:k
        Xd[i, 2 + K + (j - 1) * G + st.group[i]] = st.basis[i, j] * st.alpha[j]
    end
    o = level === nothing ? 2 : 3
    kq = size(dirs.Q, 2)
    D = zeros(dim, o + kq)
    D[1, 1] = D[2, 1] = 1.0
    D[3:(2 + K), 2] .= dirs.w
    if level !== nothing
        for j in 1:k, g in 1:G
            D[2 + K + (j - 1) * G + g, 3] = level.u[j] / st.alpha[j]
        end
    end
    D[3:(2 + K), (o + 1):end] .= dirs.Q
    function set!(x)
        ch.coding .= x[1:2]
        for i in 1:n
            b = ch.z[i] == 1.0 ? ch.coding[2] : ch.coding[1]
            tau.basis[i, 1] = b
            ch.tau_fit[i] = b * T[i]
            isempty(ch.tau0) || (ch.icpt_fit[i] = b * ch.tau0[1])
        end
        for (b, (t, l)) in enumerate(cols)
            mu.trees[t].tree.value[l] = x[2 + b]
        end
        ch.mu_fit .= lm_mu_trees(ch)
        for j in 1:k, g in 1:G
            st.xi[j, g] = x[2 + K + (j - 1) * G + g]
        end
        BART._rfx_effects!(ch.rfx_fit, st)
        return nothing
    end
    get() = vcat(
        ch.coding, [Float64(mu.trees[t].tree.value[l]) for (t, l) in cols],
        [st.xi[j, g] for j in 1:k for g in 1:G]
    )
    prec = lm_lambda(ch) ./ tau.sigma2
    return (; Xd, Lam, prec, ystar = copy(ch.ystar), D, set!, get)
end

# log pi(zeta) of the dense sub-model, up to a constant.
function rd_logpi(model, x)
    res = model.ystar .- model.Xd * x
    return -sum(model.prec .* res .^ 2) / 2 - dot(x, model.Lam * x) / 2
end

rd_rel(a, b) = maximum(abs.(a .- b)) / max(maximum(abs.(b)), 1.0e-300)

# Item 1 at B3's site: (P, r) against the dense conditional, the log density
# along D, the bookkeeping of one step through the package, and item 2 (D
# bitwise unchanged; the residual seed's D moves).
function rd_closed_form!(ch; k)
    dirs = BART._bcf_subspace_directions(ch; k = k)
    model = rd_model(ch, dirs)
    P, r, XD = BART._bcf_subspace_conditional(ch, dirs)
    x = model.get()
    Q = model.Lam .+ model.Xd' * (model.prec .* model.Xd)
    beta = model.Xd' * (model.prec .* model.ystar)
    D = model.D
    out = Dict{String, Float64}()
    out["P"] = rd_rel(P, D' * Q * D)
    out["r"] = rd_rel(r, D' * (beta .- Q * x))
    out["XD"] = rd_rel(XD, model.Xd * D)
    # The log density along D: log pi(zeta + D c) - log pi(zeta) = r'c - c'Pc/2.
    rng = StableRNG(7)
    worst = 0.0
    for _ in 1:5
        c = randn(rng, length(r)) ./ sqrt.(diag_of(P))
        lhs = rd_logpi(model, x .+ D * c) - rd_logpi(model, x)
        rhs = dot(r, c) - dot(c, P * c) / 2
        worst = max(worst, abs(lhs - rhs) / max(abs(lhs), abs(dot(r, c)), 1.0))
    end
    out["logpi"] = worst
    # One step through the package, then the bookkeeping (3.3).
    T = copy(ch.unit_fit)
    xi = ch.rfx === nothing ? nothing : copy(ch.rfx.xi)
    c = BART._bcf_coding_subspace!(ch; k = k)
    after = BART._bcf_subspace_directions(ch; k = k)
    out["D bitwise"] = Float64(
        !(
            after.Q == dirs.Q && after.PQ == dirs.PQ &&
                after.w == dirs.w && after.cols == dirs.cols &&
                after.hm == dirs.hm
        )
    )
    out["moved"] = rd_rel(model.get(), x .+ D * c)
    out["mu_fit"] = maximum(abs.(ch.mu_fit .- lm_mu_trees(ch)))
    mres = Float64.(ch.mu.target .- ch.mu.residual)
    out["mu residual"] = maximum(abs.(mres .- ch.mu_fit))
    bz = lm_bz(ch)
    out["tau_fit"] = maximum(abs.(ch.tau_fit .- bz .* T))
    out["basis"] = maximum(abs.(ch.tau.basis[:, 1] .- bz))
    out["icpt_fit"] = isempty(ch.tau0) ? 0.0 : maximum(abs.(ch.icpt_fit .- bz .* ch.tau0[1]))
    out["unit_fit"] = Float64(ch.unit_fit != T)
    out["rfx_fit"] = maximum(abs.(ch.rfx_fit .- lm_effects(ch)))
    out["tau residual"] = maximum(
        abs.(
            ch.tau.residual .-
                (ch.ystar .- ch.mu_fit .- ch.rfx_fit .- ch.tau_fit)
        )
    )
    # The residual seed reads the moved state: its D changes.
    s1 = BART._bcf_subspace_directions(ch; k = k, seed = :residual)
    BART._bcf_coding_subspace!(ch; k = k)
    s2 = BART._bcf_subspace_directions(ch; k = k, seed = :residual)
    out["residual seed moves"] = rd_rel(s2.Q, s1.Q)
    out["krylov"] = size(dirs.Q, 2)
    out["d"] = length(r)
    return out
end
diag_of(P) = [P[i, i] for i in axes(P, 1)]

# The checks of rd_closed_form! held to their tolerances (review note 7):
# 1e-12 relative against the dense form, 1e-10 for the log density, 1e-12
# for the bookkeeping; D bitwise equal; the residual seed's D moves.
function rd_assert_closed(out)
    @test out["P"] <= 1.0e-12
    @test out["r"] <= 1.0e-12
    @test out["XD"] <= 1.0e-12
    @test out["logpi"] <= 1.0e-10
    @test out["moved"] <= 1.0e-12
    @test out["mu_fit"] <= 1.0e-12
    @test out["mu residual"] <= 1.0e-12
    @test out["tau_fit"] == 0.0 && out["basis"] == 0.0 && out["icpt_fit"] == 0.0
    @test out["unit_fit"] == 0.0
    @test out["rfx_fit"] <= 1.0e-12
    @test out["tau residual"] == 0.0
    @test out["D bitwise"] == 0.0
    @test out["residual seed moves"] > 1.0e-3
    return nothing
end


# ─── Item 4 helpers: Geweke on 40 rows ──────────────────────────────────────

const RD_NG = 40
const RD_GX = reshape(collect(0.0:(RD_NG - 1)), RD_NG, 1)
const RD_GZ = repeat([0.0, 1.0, 1.0, 0.0], RD_NG ÷ 4)
const RD_GY = 0.1 .* (collect(0:(RD_NG - 1)) .- (RD_NG - 1) / 2)
const RD_GL = Float64.(isodd.(div.(0:(RD_NG - 1), 3)))
const RD_GG = repeat([1, 2, 3], cld(RD_NG, 3))[1:RD_NG]
const RD_GW = repeat([1.0, 2.0, 0.5, 1.5, 1.0, 0.8, 1.2, 0.6], RD_NG ÷ 8)

# A Geweke configuration on 40 rows, three groups, three prognostic trees and
# two treatment trees of depth at most two, adaptive coding. The sweep is the
# package's (`recode! = nothing`, the kernel of the chain's coding_update)
# or, when `recode!` is given, B1 and B3 through it. Recorded after the sweep
# and before the data are redrawn: the parameter statistics of
# test_bcf_level_scale_moves.jl's Geweke runs (without the tree-size
# indicators) and the standardized residual pivots: per prognostic tree the
# mean over its leaves of z_l^2, z_l = sum_{i in l} lambda_i res_i /
# sqrt(sum_{i in l} lambda_i); z_T = sum lambda res T / sqrt(sum lambda T^2)
# and z_T^2; the level pivot sum lambda res / sqrt(sum lambda) and its
# square; each exactly N(0, 1) (or chi-squared 1) under the joint
# distribution.
function rd_geweke_make(; seed, recode! = nothing, probit = false, kw...)
    return function ()
        opts = merge(
            (
                propensity = nothing, ntrees_mu = 3, ntrees_tau = 2, max_depth_mu = 2,
                max_depth_tau = 2, seed = 1, groups = RD_GG, rfx_shape = 2.0,
                rfx_scale = 1.0, adaptive_coding = true,
            ), (; kw...)
        )
        prep = BART._bcf_prepare(RD_GX, RD_GZ, probit ? RD_GL : RD_GY; opts...)
        mu, tau = prep.make_samplers(StableRNG(seed))
        ch = BART._bcf_new_chain(prep, mu, tau)
        st, ve = ch.rfx, ch.ve
        n = RD_NG
        rng = StableRNG(seed + 1)
        transform = mu.data.transform
        icpt = !isempty(ch.tau0)
        V0 = icpt ? prep.tau0_var : 1.0
        arm, sampled, hc = prep.arm_variances, prep.tau_sampled, prep.half_cauchy
        o = probit ? Float64(mu.model.offset) : 0.0
        omega = isempty(ch.omega) ? ones(n) : copy(ch.omega)
        base = arm ? copy(ch.base) : omega
        exact = Float64[]
        probit || append!(
            exact, ls_precision_moments(
                mu.model.nu / 2,
                mu.model.nu * mu.model.lambda / 2
            )
        )
        arm && append!(
            exact, ls_precision_moments(
                mu.model.nu / 2,
                mu.model.nu * mu.model.lambda / 2
            )
        )
        icpt && append!(exact, [1.0, 0.5])
        append!(exact, ones(length(tau.trees)), ones(length(mu.trees)), [1.0])
        for _ in axes(st.xi, 1)
            append!(exact, [1.0, 2.0, 1.0, 1.0, 0.0])
        end
        append!(exact, [0.5, 0.5, 0.0, 0.5, 2.0, -RD_EULER, 1.0])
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
        npar = length(exact)
        append!(exact, ones(length(mu.trees)), [0.0, 1.0, 0.0, 1.0])
        # The noise variance of row i in the current state.
        rowvar(i) = probit ? 1.0 :
            arm ? ch.arm_sigma2[ch.z[i] == 1.0 ? 2 : 1] / base[i] :
            Float64(mu.sigma2) * (ve === nothing ? 1.0 : exp(ve.g[i])) / omega[i]
        function regenerate!()
            f = Float64.(mu.target .- mu.residual)
            if probit
                set_response!(
                    mu, [
                        o + f[i] + ch.tau_fit[i] + ch.rfx_fit[i] + randn(rng) > 0 ?
                            1.0 : 0.0 for i in 1:n
                    ]
                )
                return nothing
            end
            for i in 1:n
                ch.ystar[i] = f[i] + ch.tau_fit[i] + ch.rfx_fit[i] + sqrt(rowvar(i)) * randn(rng)
            end
            set_response!(mu, Float64(transform.offset) .+ Float64(transform.scale) .* ch.ystar)
            return nothing
        end
        function stats()
            out = Float64[]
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
            G = size(st.xi, 2)
            # Per column: alpha^2, 1/s, the mean of xi^2/s, and the pivot of
            # the column's mean effect with its cross with the prognostic
            # level (the intercepts' level of every basis, rescaled or not).
            for j in axes(st.xi, 1)
                a, s = st.alpha[j], st.s[j]
                icm = a * mean(view(st.xi, j, :))
                vi = a^2 * s / G
                append!(
                    out, [
                        a^2, 1 / s, mean(abs2, view(st.xi, j, :)) / s, icm^2 / vi,
                        level * icm / sqrt(h * tau2 * vi),
                    ]
                )
            end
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
            # The residual pivots, from the trees, the coding, T and the
            # random effects recomputed.
            f = Float64.(mu.target .- mu.residual)
            T = BART._bcf_unit_fit!(zeros(n), tau, ch.tau0)
            u = lm_effects(ch)
            lam = [1 / rowvar(i) for i in 1:n]
            res = [ch.ystar[i] - f[i] - (ch.z[i] == 1.0 ? b1 : b0) * T[i] - u[i] for i in 1:n]
            for state in mu.trees
                ls = collect(BART.leaves(state.tree))
                acc = 0.0
                for l in ls
                    rows = BART._node_rows(state, l)
                    acc += sum(lam[i] * res[i] for i in rows)^2 / sum(lam[i] for i in rows)
                end
                push!(out, acc / length(ls))
            end
            zT = sum(lam .* res .* T) / sqrt(sum(lam .* T .^ 2))
            zL = sum(lam .* res) / sqrt(sum(lam))
            append!(out, [zT, zT^2, zL, zL^2])
            return out
        end
        sweep!() = (BART._bcf_sweep!(ch; recode! = recode!); nothing)
        return (; ch, sweep!, stats, regenerate!, exact, npar)
    end
end

# A Geweke run (40 batches of `len` after `burn`), statistics recorded after
# the sweep and before the redraw: (worst |z|, every SE within its bound,
# the statistic of the worst |z|).
function rd_geweke(make; len = 5_000, burn = 2_000)
    cfg = make()
    cfg.regenerate!()
    step!() = (cfg.sweep!(); s = cfg.stats(); cfg.regenerate!(); s)
    for _ in 1:burn
        step!()
    end
    estimate, mcse = ls_batch_means(step!, length(cfg.exact); len = len)
    z = abs.(estimate .- cfg.exact) ./ max.(mcse, 1.0e-12)
    bound = 0.05 .* max.(1.0, abs.(cfg.exact))
    j = argmax(z)
    over = findall(mcse .> bound)
    isempty(over) || rd_report(
        "  statistics over their SE bound (SE / bound)",
        join(["$j ($(round(mcse[j] / bound[j]; digits = 2)))" for j in over], ", ")
    )
    return z[j], isempty(over), j > cfg.npar ? "residual pivot $(j - cfg.npar)" :
        "parameter statistic $j"
end

function rd_assert_correct(label, run)
    z, bounded, which = run()
    rd_report("Geweke $label (worst: $which)", z)
    @test z < RD_Z
    @test bounded
    return z
end
function rd_assert_control(label, run)
    z, _, which = try
        run()
    catch err
        err isa BART.NumericalStateError || rethrow()
        (Inf, false, "raised NumericalStateError")
    end
    rd_report("Geweke $label (control; worst: $which)", z)
    @test z > 3 * RD_Z
    return z
end

# Geweke batch lengths: 20,000 for the correct runs (at 5,000 standard errors
# exceeded their bounds, as in the note's prototype), lengthened further by
# configuration and k where needed (never a bound widened); the controls'
# 5,000, and the a_L control's own length.
# At 20,000 the standard errors of the random effects' alpha^2, xi energy
# and intercepts'-mean pivot (moved by neither B2 nor B3) exceeded their
# bounds in these runs (at 60,000 still for (r): SE / bound 1.12 and 1.31; 1.01 for k = 8
# at 120,000),
# and the a_L control reached 11.0 (13.8 at 80,000).
# With the scale move of the random effects' working parameter (design note
# specs/rfx-scale-move) the chains' paths changed, and at the lengths above
# three standard errors exceeded their bounds: alpha^2 in (c2), k = 3 (1.36
# at 20,000) and (g2), k = 8 (1.04 at 20,000), the half-Cauchy expansion's
# square in (d2), k = 3 (1.96 at 60,000); lengthened.
const RD_GEWEKE_LEN = Dict{Tuple{String, Int}, Int}(
    ("(g1)", 3) => 60_000,
    ("(c2)", 3) => 60_000, ("(c4)", 8) => 60_000, ("(d2)", 3) => 240_000,
    ("(g2)", 3) => 60_000, ("(g2)", 8) => 60_000, ("(r)", 3) => 100_000,
    ("(r)", 8) => 160_000
)
const RD_AL_LEN = 200_000

# B1 as the chain's default path runs it, with or without the composition.
rd_scale!(c; composed) = composed ?
    (
        BART._bcf_coding_scale!(c; variant = :with_scale);
        BART._bcf_coding_scale!(c; variant = :projected)
    ) :
    BART._bcf_coding_scale!(c)
# B1 then B3 (k columns, the keywords the controls pass) through `recode!`.
rd_b3(k; composed = false, kw...) = c -> (
    rd_scale!(c; composed);
    BART._bcf_coding_subspace!(c; k = k, kw...)
)
# The stale-T control (3.6 item 2): X D's e column and tau_fit from the
# unit_fit before B1.
rd_b3_stale(k) = c -> (
    pre = copy(c.unit_fit); BART._bcf_coding_scale!(c);
    BART._bcf_coding_subspace!(c; k = k, unit = pre)
)

@testset "bcf: the ratio direction (move B3, fit format 16)" begin
    @testset "1-2. closed forms at B3's site and D bitwise unchanged" begin
        for (i, (label, kw)) in enumerate(RD_CONFIGS), k in (3, 8)
            prep, ch = rd_config_chain(kw; seed = 100 + i)
            if label == "rescaled basis [3]"
                @test ch.opts.level_column === nothing && ch.opts.span_level !== nothing
                @test ch.opts.span_level.a != 1.0
            else
                @test ch.opts.level_column !== nothing
            end
            out = rd_at_site!(ch, c -> rd_closed_form!(c; k = k))
            rd_report(
                "closed form, $label, k = $k (d = $(Int(out["d"])), " *
                    "$(Int(out["krylov"])) Krylov columns)",
                (out["P"], out["r"], out["logpi"], out["mu_fit"])
            )
            # Fewer than k columns only by deflation on a small leaf set.
            @test 1 <= out["krylov"] <= k
            rd_assert_closed(out)
        end
    end

    @testset "3. iid exact posteriors at frozen states, through the package's move" begin
        # One B3 step from iid draws of the dense conditional of zeta, at B3's
        # site; whitened moments, their squares, |zeta|^2 and D's projections.
        function iid_at_site(
                kw, seed, k; N = 150_000,
                move = c -> () -> BART._bcf_coding_subspace!(c; k = k)
            )
            prep, ch = rd_config_chain(kw; seed = seed)
            return rd_at_site!(
                ch, c -> begin
                    dirs = BART._bcf_subspace_directions(c; k = k)
                    rl_iid(rd_model(c, dirs), move(c); N = N, seed = seed + 1)
                end
            )
        end
        for (i, (label, kw)) in enumerate(RD_CONFIGS)
            z = iid_at_site(kw, 300 + i, 8; N = 100_000)
            rd_report("iid, $label, k = 8", z)
            @test z < RD_Z
        end
        fixed = RD_CONFIGS[1][2]
        z3 = iid_at_site(fixed, 351, 3)
        controls = (
            iid_at_site(
                fixed, 352, 8;
                move = c -> () -> BART._bcf_coding_subspace!(c; seed = :residual)
            ),
            iid_at_site(
                fixed, 353, 8;
                move = c -> () -> BART._bcf_coding_subspace!(c; leaf_prior = 0.5)
            ),
            iid_at_site(
                fixed, 354, 8;
                move = c -> () -> BART._bcf_coding_subspace!(c; unit = 1.3 .* c.unit_fit)
            ),
        )
        rd_report(
            "iid, fixed scale, k = 3; controls residual seed, leaves' prior halved, " *
                "stale T (1.3 T) in X D and tau_fit", (z3, controls...)
        )
        @test z3 < RD_Z
        @test all(>(3 * RD_Z), controls)
        rescaled = RD_CONFIGS[end][2]
        za = iid_at_site(
            rescaled, 355, 8; move = c -> () ->
            BART._bcf_coding_subspace!(c; level = (a = 1.0, u = c.opts.span_level.u))
        )
        rd_report("iid, rescaled basis [3]; control a_L taken as 1", za)
        @test za > 3 * RD_Z
    end

    @testset "4. Geweke, 40 rows, residual pivots before the redraw" begin
        configs = [
            ("(g1) W = [1], fixed scale", (;), false, 11),
            (
                "(b) half-normal, intercept", (
                    treatment_intercept = true,
                    sample_leaf_scale_tau = :half_normal,
                ), false, 13,
            ),
            (
                "(c2) sampled scale, intercept, V-S1 then B3", (
                    treatment_intercept = true,
                    sample_leaf_scale_tau = true, _coding_update = :scale_subspace,
                ), false, 15,
            ),
            (
                "(c3) sampled scale, no intercept, V-S1, V-S2, B3",
                (sample_leaf_scale_tau = true,), true, 17,
            ),
            (
                "(c4) sampled scale, intercept, V-S1, V-S2, B3", (
                    treatment_intercept = true,
                    sample_leaf_scale_tau = true,
                ), true, 19,
            ),
            (
                "(d2) half-Cauchy prognostic scale", (sample_leaf_scale_mu = :half_cauchy,),
                false, 21,
            ),
            ("(f) probit", (probit = true, outcome = ProbitOutcome(; offset = 0.2)), false, 23),
            (
                "(g) weights, a variance forest", (
                    weights = RD_GW, ntrees_variance = 1,
                    variance_min_leaf_n = 1, variance_max_depth = 2,
                ), false, 25,
            ),
            ("(g2) arm variances, weights", (arm_variances = true, weights = RD_GW), false, 27),
            ("(r) rescaled basis [3]", (rfx_basis = fill(3.0, RD_NG, 1),), false, 29),
        ]
        for (label, kw, composed, seed) in configs, k in (3, 8)
            len = get(RD_GEWEKE_LEN, (String(first(split(label))), k), 20_000)
            rd_assert_correct(
                "$label, k = $k, 40 x $len",
                () -> rd_geweke(
                    rd_geweke_make(; seed, recode! = rd_b3(k; composed), kw...);
                    len = len
                )
            )
        end
        # The package's own path (no recode!) with the B3 values.
        rd_assert_correct(
            "(g1) through the package's sweep, :scale_subspace, 40 x 60000",
            () -> rd_geweke(
                rd_geweke_make(; seed = 31, _coding_update = :scale_subspace);
                len = 60_000
            )
        )
        rd_assert_correct(
            "(c4) through the package's sweep, :scale_subspace_composed, " *
                "40 x 80000",
            () -> rd_geweke(
                rd_geweke_make(;
                    seed = 33, treatment_intercept = true,
                    sample_leaf_scale_tau = true, _coding_update = :scale_subspace_composed
                );
                len = 80_000
            )
        )
        # Controls on (g1) and on the rescaled basis.
        rd_assert_control(
            "(g1), k = 3, residual seed",
            () -> rd_geweke(rd_geweke_make(; seed = 11, recode! = rd_b3(3; seed = :residual)))
        )
        rd_assert_control(
            "(g1), k = 3, leaves' prior halved",
            () -> rd_geweke(rd_geweke_make(; seed = 11, recode! = rd_b3(3; leaf_prior = 0.5)))
        )
        rd_assert_control(
            "(g1), k = 3, stale T in X D and tau_fit",
            () -> rd_geweke(rd_geweke_make(; seed = 11, recode! = rd_b3_stale(3)))
        )
        rd_assert_control(
            "(r), k = 3, a_L taken as 1, 40 x $(RD_AL_LEN)",
            () -> rd_geweke(
                rd_geweke_make(;
                    seed = 29, rfx_basis = fill(3.0, RD_NG, 1),
                    recode! = c -> (
                        BART._bcf_coding_scale!(c); BART._bcf_coding_subspace!(
                            c;
                            k = 3, level = (a = 1.0, u = c.opts.span_level.u)
                        )
                    )
                ); len = RD_AL_LEN
            )
        )
    end

    @testset "6. switches, defaults and refusals" begin
        d = RD_DATA
        base = (
            propensity = nothing, ntrees_mu = 6, ntrees_tau = 3, nsave = 5, nburn = 5,
            seed = 41, groups = d.g, adaptive_coding = true,
        )
        prep(; kw...) = BART._bcf_prepare(d.X, d.z, d.y; base..., kw...)
        # The defaults and every value of the switch.
        @test prep().coding_update === BART._BCF_CODING_DEFAULT.single
        @test prep(; sample_leaf_scale_tau = true).coding_update ===
            BART._BCF_CODING_DEFAULT.composed
        @test prep(; sample_leaf_scale_tau = :half_normal).coding_update ===
            BART._BCF_CODING_DEFAULT.single
        @test prep(; adaptive_coding = false).coding_update === :none
        for rule in (:scale_subspace, :scale_shift, :conditional)
            @test prep(; _coding_update = rule).coding_update === rule
            @test prep(; _coding_update = rule, sample_leaf_scale_tau = true).coding_update ===
                rule
        end
        for rule in (:scale_subspace_composed, :scale_shift_composed)
            @test prep(;
                _coding_update = rule,
                sample_leaf_scale_tau = true
            ).coding_update === rule
            err = try
                prep(; _coding_update = rule)
                nothing
            catch e
                e
            end
            @test err isa ArgumentError && occursin(repr(rule), sprint(showerror, err))
            @test_throws ArgumentError prep(;
                _coding_update = rule,
                sample_leaf_scale_tau = :half_normal
            )
        end
        @test_throws ArgumentError prep(; _coding_update = :subspace)
        @test_throws ArgumentError bcf(
            d.X, d.z, d.y; propensity = nothing, nsave = 1,
            _coding_update = :scale_subspace
        )
        # The default fit is the fit of its explicit value; B2 and B3 differ.
        fit(; kw...) = lm_fit(d.X, d.z, d.y; base..., kw...)
        same(a, b) = isequal(BART._fit_document(a)["fit"], BART._fit_document(b)["fit"])
        @test same(fit(), fit(; _coding_update = BART._BCF_CODING_DEFAULT.single))
        b2, b3 = fit(; _coding_update = :scale_shift), fit(; _coding_update = :scale_subspace)
        @test b2.coding_update === :scale_shift && b3.coding_update === :scale_subspace
        @test b2.b0 != b3.b0
        @test same(
            fit(; sample_leaf_scale_tau = true), fit(;
                sample_leaf_scale_tau = true,
                _coding_update = BART._BCF_CODING_DEFAULT.composed
            )
        )
        @test fit(; adaptive_coding = false).coding_update === :none
        # The refusals, before anything changes: alpha_j = 0 on a moved column
        # names it; a precision that is not positive definite names d and k'.
        # The state is the one main's kernel of the random effects reaches
        # (the scale move off, design note specs/rfx-scale-move): with the
        # move the precision at tau2 -> -tau2 stayed positive definite there.
        prep3, ch = rd_config_chain(
            merge(RD_CONFIGS[end][2], (_rfx_scale_move = :none,));
            seed = 61
        )
        for _ in 1:20
            BART._bcf_sweep!(ch; recode! = c -> (rd_b1!(c); BART._bcf_coding_subspace!(c)))
        end
        st = ch.rfx
        coding, xi = copy(ch.coding), copy(st.xi)
        leaves0 = lm_mu_values(ch)
        saved = copy(st.alpha)
        st.alpha .= 0.0
        err = try
            BART._bcf_coding_subspace!(ch)
            nothing
        catch e
            e
        end
        @test err isa BART.NumericalStateError && occursin("alpha[1]", sprint(showerror, err))
        @test ch.coding == coding && st.xi == xi && lm_mu_values(ch) == leaves0
        st.alpha .= saved
        tau2 = ch.mu.tau2
        ch.mu.tau2 = -abs(tau2)
        err = try
            BART._bcf_coding_subspace!(ch)
            nothing
        catch e
            e
        end
        ch.mu.tau2 = tau2
        @test err isa BART.NumericalStateError &&
            occursin("not positive definite", sprint(showerror, err))
        @test ch.coding == coding && lm_mu_values(ch) == leaves0
        @test_throws ArgumentError BART._bcf_subspace_directions(ch; seed = :theta)
    end

    @testset "7. fit format 16: the values of coding_update and the loader" begin
        d = RD_DATA
        base = (
            propensity = nothing, ntrees_mu = 4, ntrees_tau = 2, nsave = 4, nburn = 3,
            seed = 43, groups = d.g, adaptive_coding = true,
        )
        fit(; kw...) = lm_fit(d.X, d.z, d.y; base..., kw...)
        doc(f) = BART._fit_document(f)
        roundtrip(f) = load_fit(seekstart((io = IOBuffer(); save_fit(io, f); io)))
        single = fit(; _coding_update = :scale_subspace)
        composed = fit(; sample_leaf_scale_tau = true, _coding_update = :scale_subspace_composed)
        vs1 = fit(; sample_leaf_scale_tau = true, _coding_update = :scale_subspace)
        halfnormal = fit(;
            sample_leaf_scale_tau = :half_normal,
            _coding_update = :scale_subspace
        )
        for f in (single, composed, vs1, halfnormal)
            @test doc(f)["version"] == 16
            back = roundtrip(f)
            @test back.coding_update === f.coding_update
            @test isequal(doc(back)["fit"], doc(f)["fit"])
        end
        function refuses(f, value)
            bad = deepcopy(doc(f))
            bad["fit"]["fields"]["coding_update"] = BART._node("symbol", "v" => value)
            return try
                BART._fit_from_document(bad)
                false
            catch err
                err isa ArgumentError && occursin("corrupt fit record", sprint(showerror, err))
            end
        end
        fixedcoding = fit(; adaptive_coding = false)
        @test refuses(fixedcoding, "scale_subspace")
        @test refuses(fixedcoding, "scale_subspace_composed")
        @test refuses(single, "scale_subspace_composed")       # a fixed treatment scale
        @test refuses(halfnormal, "scale_subspace_composed")   # a half-normal one
        @test refuses(single, "scale_subspace_k8")
        @test !refuses(single, "scale_shift")                  # the old values keep
        @test !refuses(composed, "scale_shift_composed")       # their meaning
        @test !refuses(composed, "scale_subspace")             # V-S1, then B3
        @test !refuses(vs1, "scale_subspace_composed")
    end

    @testset "threads" begin
        code = """
        using BayesianAdditiveRegressionTrees, SHA
        const B = BayesianAdditiveRegressionTrees
        X = reshape(collect(0.005:0.01:0.995), 100, 1); g = repeat(1:4, 25)
        z = Float64.(repeat([0, 1, 1, 0], 25))
        y = sin.(6 .* vec(X)) .+ [-1.0, -0.3, 0.3, 1.0][g] .+ 0.5 .* z
        prep = B._bcf_prepare(X, z, y; propensity = nothing, ntrees_mu = 10, ntrees_tau = 5,
            nsave = 10, nburn = 5, nchains = 3, seed = 9, groups = g, adaptive_coding = true,
            _coding_update = :scale_subspace)
        fit = B._bcf_assemble(prep, B._run_chains(c -> B._bcf_run_chain(prep, c), 3))
        print(bytes2hex(sha256(reinterpret(UInt8, vcat(vec(fit.b0), vec(fit.b1),
            vec(fit.sigma), fitted(fit))))))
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
