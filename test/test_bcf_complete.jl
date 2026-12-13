# The rest of BCF (backlog gap 3, decision 0021 item 3, src/bcf.jl): the
# treatment intercept, probit BCF, several treatment columns, random effects
# and a variance forest inside `bcf`, and the joint posterior of both
# potential outcomes under an assumed correlation rho.
#
# Checks, in the order of CLAUDE.md:
#
# - the full conditional of the treatment intercept in closed form: log prior
#   plus log likelihood minus the log of the stated normal density is the
#   same at every value (one column), and the stated mean and precision equal
#   the weighted least-squares solution written out with dense matrices (two
#   columns), in a chain state with weights, a variance forest, random
#   effects and adaptive coding;
# - Geweke joint-distribution tests (successive conditional simulation: a
#   sweep of the package's own chain, then the response drawn again from the
#   model given the parameters) whose stationary distribution is the prior,
#   checked on tree sizes, leaf values and every new parameter, for
#   (a) a Gaussian model with the intercept, random effects, a variance
#   forest and observation weights, (b) a probit model with the intercept,
#   adaptive coding and random effects, (c) a treatment matrix of two
#   columns with the intercept; each with a negative control that must fail
#   (a regeneration that ignores the weights, a probit regeneration with the
#   wrong latent scale, a sampler whose intercept prior is doubled);
# - the potential outcomes: the observed arm is the observed response, rho =
#   +-1 gives the deterministic imputation, and with the response of a row
#   drawn from the model the pair (Y(0), Y(1)) has the stated means,
#   variances and correlation rho;
# - recovery of a probit effect, of two treatment effects, of a variance that
#   grows with x and of group effects; determinism; fit formats 11 and 12; the
#   refusals.
#
# Seeds are fixed and were not selected. Thresholds: 5 Monte Carlo standard
# errors, with a separate bound on each standard error. Uses helpers of
# test_leaf_scale.jl (ls_*) and sampler_test_support.jl.

using LinearAlgebra: Symmetric, cholesky, I
using Statistics: mean, var, cor
using SpecialFunctions: erf

const BC_Z = 5.0

bc_normal_cdf(x) = (1 + erf(x / sqrt(2))) / 2

# The tiny problem of the Geweke tests: six rows, one covariate, a binary
# treatment, three groups.
const BC_X = reshape(collect(0.0:5.0), 6, 1)
const BC_Z1 = [0.0, 1.0, 1.0, 0.0, 1.0, 0.0]
const BC_Z2 = [1.0, 0.0, 1.0, 1.0, 0.0, 0.0]
const BC_Y = [0.3, -0.2, 0.5, 0.1, -0.4, 0.2]
const BC_G = [1, 1, 2, 2, 3, 3]
const BC_W = [1.0, 2.0, 0.5, 1.5, 1.0, 0.8]

# A chain of `bcf` (its own constructor and sweep) for the options `kw`.
function bc_chain(Z, y, rng; kw...)
    prep = BART._bcf_prepare(
        BC_X, Z, y; propensity = nothing, ntrees_mu = 1,
        ntrees_tau = 1, max_depth_mu = 2, max_depth_tau = 2, seed = 1, kw...
    )
    mu, tau = prep.make_samplers(rng)
    return prep, BART._bcf_new_chain(prep, mu, tau)
end

# The fit of the prognostic trees at the training rows.
bc_mu_fit(ch) = [Float64(ch.mu.target[i] - ch.mu.residual[i]) for i in eachindex(ch.offset)]

# Mean over the leaves of tree `t` of `f(value)`.
function bc_leaf_mean(f, tree)
    ls = collect(BART.leaves(tree))
    return sum(f(tree.value[l]) for l in ls) / length(ls)
end

# Mean over the leaves of a treatment tree of `f(coefficients)`.
function bc_coef_mean(f, tau, t = 1)
    state = tau.trees[t]
    ls = collect(BART.leaves(state.tree))
    return sum(f(tau.coefficients[t][:, l]) for l in ls) / length(ls)
end

function bc_geweke(step!, regenerate!, exact; nprob, burn = 2_000)
    regenerate!()
    for _ in 1:burn
        step!()
    end
    estimate, mcse = ls_batch_means(step!, length(exact))
    return ls_worst(estimate, mcse, exact, 0.05 .* max.(1.0, abs.(exact)); nprob = nprob)
end

@testset "bcf: intercept, probit, treatment matrix, random effects, variance forest (gap 3)" begin
    @testset "the treatment intercept's conditional in closed form" begin
        # One column, with weights, a variance forest, random effects and
        # adaptive coding, after some sweeps.
        prep, ch = bc_chain(
            BC_Z1, BC_Y, StableRNG(11); treatment_intercept = true,
            adaptive_coding = true, groups = BC_G, ntrees_variance = 1,
            variance_min_leaf_n = 1, variance_max_depth = 2, weights = BC_W
        )
        for _ in 1:50
            BART._bcf_sweep!(ch)
        end
        F, m = BART._bcf_intercept_conditional(ch)
        P = Matrix(F)
        # Independently: the coding b_z, the unit-basis forest fit, the
        # precisions from the weights and the variance forest, sigma2.
        tau, mu = ch.tau, ch.mu
        unit = zeros(6)
        for (t, state) in enumerate(tau.trees), leaf in BART.leaves(state.tree)
            for i in BART._node_rows(state, leaf)
                unit[i] += tau.coefficients[t][1, leaf]
            end
        end
        b = [z == 1.0 ? ch.coding[2] : ch.coding[1] for z in BC_Z1]
        lambda = BC_W .* exp.(-ch.ve.g)
        v = Float64(mu.sigma2)
        r = ch.ystar .- bc_mu_fit(ch) .- ch.rfx_fit .- b .* unit
        V0 = prep.tau0_var
        logpost(t) = -t^2 / (2V0) - sum(lambda .* (r .- b .* t) .^ 2) / (2v)
        lognormal(t) = -P[1, 1] * (t - m[1])^2 / 2
        values = [logpost(t) - lognormal(t) for t in (-2.0, -0.3, 0.0, 0.7, 3.1)]
        @test maximum(abs.(values .- values[1])) < 1.0e-10 * max(1.0, abs(values[1]))
        @test P[1, 1] ≈ 1 / V0 + sum(lambda .* b .^ 2) / v rtol = 1.0e-12
        # Two columns: the dense weighted least-squares form.
        Z2 = hcat(BC_Z1, BC_Z2)
        prep2, ch2 = bc_chain(
            Z2, BC_Y, StableRNG(12); treatment_intercept = true,
            groups = BC_G, weights = BC_W
        )
        for _ in 1:50
            BART._bcf_sweep!(ch2)
        end
        F2, m2 = BART._bcf_intercept_conditional(ch2)
        tau2 = ch2.tau
        forest = zeros(6)
        for (t, state) in enumerate(tau2.trees), leaf in BART.leaves(state.tree)
            for i in BART._node_rows(state, leaf)
                forest[i] += Z2[i, :]' * tau2.coefficients[t][:, leaf]
            end
        end
        v2 = Float64(ch2.mu.sigma2)
        r2 = ch2.ystar .- bc_mu_fit(ch2) .- ch2.rfx_fit .- forest
        Lam = BC_W
        Pdense = Matrix(1.0I, 2, 2) ./ prep2.tau0_var .+ Z2' * (Lam .* Z2) ./ v2
        mdense = Pdense \ (Z2' * (Lam .* r2) ./ v2)
        @test Matrix(F2) ≈ Pdense rtol = 1.0e-12
        @test m2 ≈ mdense rtol = 1.0e-10
        # The draw keeps the treatment term consistent.
        BART._bcf_draw_intercept!(ch2)
        @test ch2.tau_fit ≈ forest .+ Z2 * ch2.tau0 rtol = 1.0e-12
    end

    @testset "Geweke (a): Gaussian with intercept, random effects, variance forest, weights" begin
        kw = (
            treatment_intercept = true, groups = BC_G, rfx_shape = 2.0, rfx_scale = 1.0,
            ntrees_variance = 1, variance_min_leaf_n = 1, variance_max_depth = 2,
            weights = BC_W,
        )
        for control in (false, true)
            prep, ch = bc_chain(BC_Z1, BC_Y, StableRNG(21); kw...)
            mu, tau, ve, rfx = ch.mu, ch.tau, ch.ve, ch.rfx
            rng = StableRNG(22)
            transform = mu.data.transform
            nu, lambda = mu.model.nu, mu.model.lambda
            V0 = prep.tau0_var
            a, bv = prep.vshape, prep.vscale
            exact = vcat(
                ls_leaf_count_prior(BC_X, mu.data.cutpoints, 0.95, 2.0, 2, 4),
                ls_leaf_count_prior(BC_X, tau.data.cutpoints, 0.25, 3.0, 2, 4),
                ls_leaf_count_prior(BC_X, mu.data.cutpoints, 0.95, 2.0, 2, 4),
                ls_precision_moments(nu / 2, nu * lambda / 2),
                [1.0, 0.5, 1.0, 2.0, 0.5, 1.0, a / bv, a * (a + 1) / bv^2]
            )
            function regenerate!()
                f = bc_mu_fit(ch)
                for i in 1:6
                    w = control ? 1.0 : BC_W[i]
                    sd = sqrt(Float64(mu.sigma2) * exp(ve.g[i]) / w)
                    ch.ystar[i] = f[i] + ch.tau_fit[i] + ch.rfx_fit[i] + sd * randn(rng)
                end
                set_response!(
                    mu, Float64(transform.offset) .+
                        Float64(transform.scale) .* ch.ystar
                )
            end
            function step!()
                BART._bcf_sweep!(ch)
                regenerate!()
                t0 = ch.tau0[1]
                return vcat(
                    ls_indicators(ls_leafcount(mu.trees[1].tree), 4),
                    ls_indicators(ls_leafcount(tau.trees[1].tree), 4),
                    ls_indicators(ls_leafcount(ve.trees[1].tree), 4),
                    [
                        1 / mu.sigma2, 1 / mu.sigma2^2, t0^2 / V0, t0 > 0, rfx.alpha[1]^2,
                        1 / rfx.s[1], rfx.xi[1, 1] > 0, rfx.xi[1, 1]^2 / rfx.s[1],
                        bc_leaf_mean(x -> exp(-x), ve.trees[1].tree),
                        bc_leaf_mean(x -> exp(-2x), ve.trees[1].tree),
                    ]
                )
            end
            zmax, bounded = bc_geweke(step!, regenerate!, exact; nprob = 12)
            if control
                ls_report("bcf Geweke (a), weights ignored (negative control)", zmax)
                @test zmax > 3 * BC_Z
            else
                ls_report("bcf Geweke (a), intercept, random effects, variance forest", zmax)
                @test zmax < BC_Z
                @test bounded
            end
        end
    end

    @testset "Geweke (b): probit with intercept, adaptive coding, random effects" begin
        labels = [0.0, 1.0, 1.0, 0.0, 1.0, 0.0]
        kw = (
            outcome = ProbitOutcome(; offset = 0.2), treatment_intercept = true,
            adaptive_coding = true, groups = BC_G, rfx_shape = 2.0, rfx_scale = 1.0,
        )
        for control in (false, true)
            prep, ch = bc_chain(BC_Z1, labels, StableRNG(31); kw...)
            mu, tau, rfx = ch.mu, ch.tau, ch.rfx
            @test ch.probit && ch.scale == 1.0
            rng = StableRNG(32)
            V0 = prep.tau0_var
            s2_mu = Float64(mu.tau2)
            s2_tau = tau.leaf_covariance[1, 1]
            @test s2_tau ≈ BART._bcf_delta_max_leaf_variance(0.9, 1)
            o = Float64(mu.model.offset)
            exact = vcat(
                ls_leaf_count_prior(BC_X, mu.data.cutpoints, 0.95, 2.0, 2, 4),
                ls_leaf_count_prior(BC_X, tau.data.cutpoints, 0.25, 3.0, 2, 4),
                [1.0, 0.5, 0.5, 0.5, 0.5, 1.0, 2.0, 0.5, 1.0, 1.0, 1.0]
            )
            function regenerate!()
                f = bc_mu_fit(ch)
                sd = control ? 1.5 : 1.0
                new = [
                    o + f[i] + ch.tau_fit[i] + ch.rfx_fit[i] + sd * randn(rng) > 0 ?
                        1.0 : 0.0 for i in 1:6
                ]
                set_response!(mu, new)
            end
            function step!()
                BART._bcf_sweep!(ch)
                regenerate!()
                t0 = ch.tau0[1]
                b0, b1 = ch.coding
                return vcat(
                    ls_indicators(ls_leafcount(mu.trees[1].tree), 4),
                    ls_indicators(ls_leafcount(tau.trees[1].tree), 4),
                    [
                        t0^2 / V0, t0 > 0, b0^2, b1^2, b1 > b0, rfx.alpha[1]^2, 1 / rfx.s[1],
                        rfx.xi[1, 1] > 0, rfx.xi[1, 1]^2 / rfx.s[1],
                        bc_leaf_mean(x -> x^2 / s2_mu, mu.trees[1].tree),
                        bc_coef_mean(c -> c[1]^2 / s2_tau, tau),
                    ]
                )
            end
            zmax, bounded = bc_geweke(step!, regenerate!, exact; nprob = 8)
            if control
                ls_report("bcf Geweke (b), wrong latent scale (negative control)", zmax)
                @test zmax > 3 * BC_Z
            else
                ls_report("bcf Geweke (b), probit, intercept, coding, random effects", zmax)
                @test zmax < BC_Z
                @test bounded
            end
        end
    end

    @testset "Geweke (c): a treatment matrix of two columns with the intercept" begin
        Z2 = hcat(BC_Z1, BC_Z2)
        exact_V0 = Ref(0.0)
        for control in (false, true)
            # The negative control's sampler has its intercept prior doubled;
            # the target stays the original prior.
            V = BART._bcf_tau0_default_variance(BC_Y)
            prep, ch = bc_chain(
                Z2, BC_Y, StableRNG(41); treatment_intercept = true,
                tau0_prior_variance = control ? 2V : V
            )
            control || (exact_V0[] = prep.tau0_var)
            V0 = exact_V0[]
            mu, tau = ch.mu, ch.tau
            rng = StableRNG(42)
            transform = mu.data.transform
            nu, lambda = mu.model.nu, mu.model.lambda
            s2 = tau.leaf_covariance[1, 1]
            @test tau.leaf_covariance == [s2 0.0; 0.0 s2]
            exact = vcat(
                ls_leaf_count_prior(BC_X, mu.data.cutpoints, 0.95, 2.0, 2, 4),
                ls_leaf_count_prior(BC_X, tau.data.cutpoints, 0.25, 3.0, 2, 4),
                ls_precision_moments(nu / 2, nu * lambda / 2),
                [1.0, 1.0, 0.0, 1.0, 1.0, 0.0]
            )
            function regenerate!()
                f = bc_mu_fit(ch)
                for i in 1:6
                    ch.ystar[i] = f[i] + ch.tau_fit[i] + sqrt(Float64(mu.sigma2)) * randn(rng)
                end
                set_response!(
                    mu, Float64(transform.offset) .+
                        Float64(transform.scale) .* ch.ystar
                )
            end
            function step!()
                BART._bcf_sweep!(ch)
                regenerate!()
                t = ch.tau0
                return vcat(
                    ls_indicators(ls_leafcount(mu.trees[1].tree), 4),
                    ls_indicators(ls_leafcount(tau.trees[1].tree), 4),
                    [
                        1 / mu.sigma2, 1 / mu.sigma2^2, t[1]^2 / V0, t[2]^2 / V0,
                        t[1] * t[2] / V0, bc_coef_mean(c -> c[1]^2 / s2, tau),
                        bc_coef_mean(c -> c[2]^2 / s2, tau),
                        bc_coef_mean(c -> c[1] * c[2] / s2, tau),
                    ]
                )
            end
            zmax, bounded = bc_geweke(step!, regenerate!, exact; nprob = 8)
            if control
                ls_report("bcf Geweke (c), intercept prior doubled (negative control)", zmax)
                @test zmax > 3 * BC_Z
            else
                ls_report("bcf Geweke (c), treatment matrix with intercept", zmax)
                @test zmax < BC_Z
                @test bounded
            end
        end
    end

    @testset "potential outcomes under an assumed correlation" begin
        n = 20
        X = reshape(collect(range(0.0, 1.0; length = n)), n, 1)
        z = repeat([0.0, 1.0], 10)
        y = sin.(3 .* vec(X)) .+ (1 .+ vec(X)) .* z .+ 0.2 .* cos.(37 .* (1:n))
        w = 0.5 .+ (1:n) ./ n
        fit = bcf(
            X, z, y; propensity = nothing, ntrees_mu = 3, ntrees_tau = 2, nsave = 3,
            nburn = 20, seed = 5, arm_variances = true, weights = w,
            treatment_intercept = true
        )
        # The means of the two arms and the standard deviations of each row
        # and draw, independently of potential_outcomes.
        m0 = predict(fit, X, zeros(n); propensity = nothing, draws = true)
        m1 = predict(fit, X, ones(n); propensity = nothing, draws = true)
        s0 = [fit.sigma[d] / sqrt(w[i]) for i in 1:n, d in 1:3]
        s1 = [fit.sigma1[d] / sqrt(w[i]) for i in 1:n, d in 1:3]
        po = potential_outcomes(fit; rho = 0.3, rng = StableRNG(1))
        @test po.ite == po.y1 .- po.y0
        for i in 1:n, d in 1:3
            observed = z[i] == 1.0 ? po.y1[i, d] : po.y0[i, d]
            @test observed ≈ y[i] rtol = 1.0e-12
        end
        # rho = +-1: the deterministic imputation.
        for rho in (1.0, -1.0)
            p = potential_outcomes(fit; rho = rho, rng = StableRNG(2))
            for i in 1:n, d in 1:3
                if z[i] == 1.0
                    @test p.y0[i, d] ≈ m0[d, 1, i] + rho * s0[i, d] / s1[i, d] *
                        (y[i] - m1[d, 1, i]) rtol = 1.0e-10
                else
                    @test p.y1[i, d] ≈ m1[d, 1, i] + rho * s1[i, d] / s0[i, d] *
                        (y[i] - m0[d, 1, i]) rtol = 1.0e-10
                end
            end
        end
        # The joint law: draw the response of rows 1 (control) and 2
        # (treated) from the model given draw d, impute, and compare the pair
        # with N((m0, m1), [s0^2, rho s0 s1; rho s0 s1, s1^2]).
        d = 2
        rho = 0.6
        work = deepcopy(fit)
        t = work.mu_data.transform
        rng = StableRNG(3)
        N = 20_000
        pairs = Dict(i => zeros(N, 2) for i in (1, 2))
        for k in 1:N
            for i in (1, 2)
                yi = z[i] == 1.0 ? m1[d, 1, i] + s1[i, d] * randn(rng) :
                    m0[d, 1, i] + s0[i, d] * randn(rng)
                work.mu_data.y[i] = (yi - Float64(t.offset)) / Float64(t.scale)
            end
            p = potential_outcomes(work; rho = rho, rng = rng)
            for i in (1, 2)
                pairs[i][k, 1] = p.y0[i, d]
                pairs[i][k, 2] = p.y1[i, d]
            end
        end
        worst = 0.0
        for i in (1, 2)
            P = pairs[i]
            for (a, m, s) in ((1, m0[d, 1, i], s0[i, d]), (2, m1[d, 1, i], s1[i, d]))
                x = P[:, a]
                worst = max(worst, abs(mean(x) - m) / (s / sqrt(N)))
                # var(x) has standard error about s^2 sqrt(2 / N).
                worst = max(worst, abs(var(x) - s^2) / (s^2 * sqrt(2 / N)))
            end
            # The correlation: standard error about (1 - rho^2) / sqrt(N).
            worst = max(worst, abs(cor(P[:, 1], P[:, 2]) - rho) / ((1 - rho^2) / sqrt(N)))
        end
        REFERENCE_MODE.progress && println(
            stderr, "  bcf potential outcomes: worst |z| = ",
            round(worst; digits = 2)
        )
        @test worst < BC_Z
        # Variance forest and random effects (default basis) are accepted.
        g = repeat([1, 2], 10)
        vf = bcf(
            X, z, y; propensity = nothing, ntrees_mu = 3, ntrees_tau = 2, nsave = 3,
            nburn = 5, seed = 5, ntrees_variance = 2, groups = g
        )
        pv = potential_outcomes(vf; rho = 0.0, rng = StableRNG(4))
        @test all(isfinite, pv.ite)
        @test pv.y1[2, 1] ≈ y[2] rtol = 1.0e-12
        # Refusals.
        @test_throws ArgumentError potential_outcomes(fit; rho = 1.5)
        @test_throws ArgumentError potential_outcomes(fit; rho = NaN)
        cont = bcf(
            X, vec(X), y; propensity = nothing, ntrees_mu = 2, ntrees_tau = 2,
            nsave = 2, nburn = 2, seed = 1
        )
        @test_throws ArgumentError potential_outcomes(cont; rho = 0.0)
        custom = bcf(
            X, z, y; propensity = nothing, ntrees_mu = 2, ntrees_tau = 2,
            nsave = 2, nburn = 2, seed = 1, groups = g, rfx_basis = hcat(ones(n), z)
        )
        @test_throws BART.NotImplementedError potential_outcomes(custom; rho = 0.0)
    end

    @testset "recovery" begin
        rng = StableRNG(7)
        n = 600
        X = rand(rng, n, 2)
        z = Float64.(rand(rng, n) .< 0.5)
        # Probit: P(y = 1) = Phi(-0.3 + x1 + 0.8 z).
        latent = -0.3 .+ X[:, 1] .+ 0.8 .* z .+ randn(rng, n)
        yb = latent .> 0
        pf = bcf(
            X, z, yb; propensity = nothing, outcome = ProbitOutcome(), ntrees_mu = 20,
            ntrees_tau = 10, nsave = 400, nburn = 400, seed = 1, treatment_intercept = true
        )
        @test pf.outcome === :probit && pf.tau0 !== nothing
        @test 0.5 < mean(ate(pf)) < 1.1
        p1 = predict(pf, X, ones(n); propensity = nothing)
        p0 = predict(pf, X, zeros(n); propensity = nothing)
        truth = mean(
            bc_normal_cdf.(-0.3 .+ X[:, 1] .+ 0.8) .-
                bc_normal_cdf.(-0.3 .+ X[:, 1])
        )
        @test abs(mean(p1 .- p0) - truth) < 0.06
        @test all(0 .< fitted(pf) .< 1)
        pp = posterior_predictive(
            pf, X[1:3, :], z[1:3]; propensity = nothing,
            rng = StableRNG(1)
        )
        @test all(x -> x == 0.0 || x == 1.0, pp)
        # Two treatments: effects 1 + x1 and -0.5.
        Z2 = hcat(z, Float64.(rand(rng, n) .< 0.5))
        y2 = sin.(3 .* X[:, 1]) .+ (1 .+ X[:, 1]) .* Z2[:, 1] .- 0.5 .* Z2[:, 2] .+
            0.2 .* randn(rng, n)
        f2 = bcf(
            X, Z2, y2; propensity = nothing, ntrees_mu = 20, ntrees_tau = 10,
            nsave = 300, nburn = 300, seed = 2, treatment_intercept = true
        )
        effects = vec(mean(ate(f2); dims = 1))
        @test size(ate(f2)) == (300, 2)
        @test abs(effects[1] - (1 + mean(X[:, 1]))) < 0.15
        @test abs(effects[2] + 0.5) < 0.15
        c = cate(f2, [0.1 0.5; 0.9 0.5])
        @test size(c) == (2, 2, 300)
        @test mean(c[2, 1, :]) > mean(c[1, 1, :])
        # A variance that grows with x2.
        yh = sin.(3 .* X[:, 1]) .+ z .+ (0.05 .+ X[:, 2]) .* randn(rng, n)
        fh = bcf(
            X, z, yh; propensity = nothing, ntrees_mu = 20, ntrees_tau = 10,
            ntrees_variance = 10, nsave = 300, nburn = 300, seed = 3
        )
        v = vec(
            mean(
                conditional_variance(fh, [0.5 0.1; 0.5 0.9]; propensity = nothing);
                dims = 2
            )
        )
        @test v[2] > 4 * v[1]
        # Group effects.
        groups = rand(rng, ["a", "b", "c", "d", "e"], n)
        shift = Dict("a" => -1.0, "b" => -0.5, "c" => 0.0, "d" => 0.5, "e" => 1.0)
        yg = sin.(3 .* X[:, 1]) .+ z .+ [shift[s] for s in groups] .+ 0.2 .* randn(rng, n)
        fg = bcf(
            X, z, yg; propensity = nothing, ntrees_mu = 20, ntrees_tau = 10,
            nsave = 300, nburn = 300, seed = 4, groups = groups
        )
        b = vec(mean(random_effects(fg); dims = 3))
        @test cor(b, [shift[s] for s in fg.rfx_labels]) > 0.95
        @test abs(mean(ate(fg)) - 1.0) < 0.15
        D = predict(
            fg, X[1:2, :], z[1:2]; propensity = nothing, groups = groups[1:2],
            draws = true
        )
        @test size(D) == (300, 1, 2)
    end

    @testset "determinism, fit format 11 and the shared verbs" begin
        X = reshape(collect(range(0.0, 1.0; length = 40)), 40, 1)
        z = repeat([0.0, 1.0], 20)
        y = vec(X) .+ z .+ 0.1 .* cos.(1:40)
        g = repeat([1, 2, 3, 4], 10)
        same(a, b) = isequal(BART._fit_document(a)["fit"], BART._fit_document(b)["fit"])
        run(; kw...) = bcf(
            X, z, y; propensity = nothing, ntrees_mu = 3, ntrees_tau = 2,
            nsave = 6, nburn = 4, nchains = 2, seed = 9, kw...
        )
        full = () -> run(; treatment_intercept = true, groups = g, ntrees_variance = 2)
        a = full()
        @test same(a, full())
        # Without the new options the draws are those of a fit made without
        # them (the defaults change nothing).
        @test same(run(), run(; treatment_intercept = false, ntrees_variance = 0))
        @test size(a.tau0) == (1, 12) && size(a.rfx_effects) == (1, 4, 12)
        @test length(a.variance_trees) == 12 && a.variance_prior !== nothing
        back = BART._fit_from_document(BART._fit_document(a))
        @test same(back, a) && cate(back) == cate(a)
        document = BART._fit_document(a)
        @test document["version"] == 15
        @test BART._FIELDS_ADDED[end - 4] == (11 => BART._FIELDS_ADDED_V11)
        @test Set(first.(BART._FIELDS_ADDED_V11["BCFFit"])) ==
            Set(
            [
                "outcome", "latent_offset", "treatment_columns", "tau0",
                "tau0_prior_variance", "rfx_effects", "rfx_group_variance", "rfx_labels",
                "rfx_groups", "rfx_basis", "variance_trees", "variance_prior",
                "variance_tau_trees", "variance_tau_prior", "variance_nosplit_penalty",
                "variance_nosplit_penalty_tau", "min_arm_n",
            ]
        )
        @test all(
            name -> Symbol(name) in fieldnames(BCFFit),
            first.(BART._FIELDS_ADDED_V11["BCFFit"])
        )
        plain = run()
        old = deepcopy(BART._fit_document(plain))
        old["version"] = 10
        BART._strip_added_fields!(old["fit"], 10)
        @test !haskey(old["fit"]["fields"], "outcome")
        upgraded = BART._fit_from_document(old)
        @test same(upgraded, plain)
        @test upgraded.outcome === :gaussian && upgraded.treatment_columns == 0
        # Probit and matrix fits round-trip.
        pb = bcf(
            X, z, y .> 1.0; propensity = nothing, outcome = ProbitOutcome(),
            ntrees_mu = 3, ntrees_tau = 2, nsave = 4, nburn = 4, seed = 1,
            treatment_intercept = true
        )
        @test same(BART._fit_from_document(BART._fit_document(pb)), pb)
        @test sprint(show, pb) == "BCFFit(probit, 4 draws, 3 prognostic trees, 2 treatment trees)"
        Z2 = hcat(z, reverse(z))
        mf = bcf(
            X, Z2, y; propensity = nothing, ntrees_mu = 3, ntrees_tau = 2, nsave = 4,
            nburn = 4, seed = 1
        )
        @test same(BART._fit_from_document(BART._fit_document(mf)), mf)
        @test mf.treatment_columns == 2 && length(mf.treatment) == 80
        # Shared verbs: the functionals name the intercept and each ATE.
        names = first.(BART._scalar_functionals(a))
        @test "tau0" in names && "ate" in names && "sigma" in names
        @test first.(BART._scalar_functionals(mf)) == ["sigma", "mean_f", "ate[1]", "ate[2]"]
        @test !("sigma" in first.(BART._scalar_functionals(pb)))
        @test size(BART._pd_predict(mf, X[1:3, :], 1:3)) == (4, 1, 3, 2)
        # The intercept enters the CATE: tau_0 + tau(x), times the scale.
        bins = BART.bin_predictors(a.tau_data, X[1:1, :])
        s = Float64(a.mu_data.transform.scale)
        manual = [s * (BART._bcf_tau(a, k, bins, 1) + a.tau0[1, k]) for k in 1:12]
        @test vec(cate(a, X[1:1, :])) ≈ manual
    end

    @testset "refusals" begin
        X = reshape(collect(range(0.0, 1.0; length = 30)), 30, 1)
        z = repeat([0.0, 1.0], 15)
        y = vec(X) .+ z
        yb = y .> 1.0
        g = repeat([1, 2, 3], 10)
        base = (
            propensity = nothing, ntrees_mu = 2, ntrees_tau = 2, nsave = 2, nburn = 0,
            seed = 1,
        )
        NIE = BART.NotImplementedError
        probit = (; outcome = ProbitOutcome())
        @test_throws NIE bcf(X, z, y; base..., outcome = LogitOutcome())
        @test_throws NIE bcf(X, z, yb; base..., probit..., weights = ones(30))
        @test_throws NIE bcf(X, z, yb; base..., probit..., arm_variances = true)
        @test_throws NIE bcf(X, z, yb; base..., probit..., ntrees_variance = 2)
        @test_throws NIE bcf(X, z, yb; base..., probit..., sample_leaf_scale_mu = :half_cauchy)
        @test_throws NIE bcf(X, z, yb; base..., probit..., sample_leaf_scale_tau = :half_normal)
        @test_throws NIE bcf(X, z, yb; base..., probit..., sample_leaf_scale_tau = true)
        @test_throws ArgumentError bcf(X, z, yb; base..., probit..., sigest = 1.0)
        @test_throws ArgumentError bcf(X, z, yb; base..., probit..., nu = 3.0)
        @test_throws ArgumentError bcf(
            X, z, yb; base..., probit..., k_tau = 2.0,
            delta_max = 0.5
        )
        @test_throws ArgumentError bcf(X, z, yb; base..., probit..., delta_max = 1.0)
        @test_throws ArgumentError bcf(X, z, y; base..., delta_max = 0.5)
        Z2 = hcat(z, reverse(z))
        @test_throws NIE bcf(X, Z2, y; base..., adaptive_coding = true)
        @test_throws NIE bcf(X, Z2, y; base..., arm_variances = true)
        @test_throws NIE bcf(X, Z2, y; base..., sample_leaf_scale_tau = true)
        @test_throws ArgumentError bcf(X, hcat(z .== 1, z .== 0), y; base...)
        @test_throws ArgumentError bcf(X, Z2[1:29, :], y; base...)
        @test_throws ArgumentError bcf(X, z, y; base..., tau0_prior_variance = 1.0)
        @test_throws ArgumentError bcf(
            X, z, y; base..., treatment_intercept = true,
            tau0_prior_variance = -1.0
        )
        @test_throws ArgumentError bcf(X, z, y; base..., treatment_intercept = 1)
        @test_throws ArgumentError bcf(X, z, y; base..., rfx_basis = ones(30))
        @test_throws ArgumentError bcf(X, z, y; base..., groups = ones(Int, 30))
        @test_throws ArgumentError bcf(X, z, y; base..., groups = g[1:29])
        @test_throws ArgumentError bcf(X, z, y; base..., variance_shape = 2.0)
        @test_throws NIE bcf(X, z, y; base..., ntrees_variance = 2, arm_variances = true)
        # The verbs.
        fit = bcf(X, z, y; base...)
        rf = bcf(X, z, y; base..., groups = g)
        pf = bcf(X, z, yb; base..., probit...)
        mf = bcf(X, Z2, y; base...)
        @test_throws ArgumentError sigma(pf)
        @test_throws ArgumentError predictive_interval(pf, X, z; propensity = nothing)
        @test_throws ArgumentError conditional_variance(fit, X; propensity = nothing)
        @test_throws ArgumentError random_effects(fit)
        @test_throws ArgumentError predict(rf, X, z; propensity = nothing)
        @test_throws ArgumentError predict(fit, X, z; propensity = nothing, groups = g)
        @test_throws ArgumentError predict(
            rf, X, z; propensity = nothing,
            groups = fill(7, 30)
        )
        @test_throws ArgumentError predict(fit, X, Z2; propensity = nothing)
        @test_throws ArgumentError predict(mf, X, z; propensity = nothing)
        @test_throws ArgumentError predict(mf, X, hcat(Z2, z); propensity = nothing)
        @test_throws NIE potential_outcomes(pf; rho = 0.0)
        @test_throws NIE potential_outcomes(mf; rho = 0.0)
    end
end
