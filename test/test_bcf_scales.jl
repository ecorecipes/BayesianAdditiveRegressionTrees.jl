# bcf's propensity placement, separate covariates, treatment coding and the
# learned scales (backlog gaps 3 and 1; the approved specification
# design note specs/bcf-note, decision 0020 item 6, src/bcf.jl).
#
# Checks, in the order of CLAUDE.md:
#
# - the two new conditionals in closed form: the multiplier m of the
#   half-Cauchy expansion (normal, a regression without intercept) and its
#   precision delta (gamma): log prior plus log likelihood minus the log of
#   the stated density is the same constant at every value; bcf 2.0.2's
#   update of delta is that conditional only at delta = 1;
# - the exact joint posterior of one prognostic tree and one treatment tree
#   with the half-Cauchy scale: every leaf integrated (the dense normal of the
#   response), the scale r = m^2 / delta (F(1, 1) a priori, the leaves of
#   m f being N(0, r s^2)) and the noise variance integrated by Simpson's rule
#   in (log v, log r), against the long-run frequencies of `bcf` over 40
#   independent chains;
# - a Geweke joint-distribution test of the bcf sweep with both learned
#   scales (written out from the package's own steps, and shown to reproduce
#   `bcf` bit for bit), with bcf 2.0.2's update of delta as the negative
#   control;
# - a no-data run of the update of delta: the exact conditional has the
#   chi-squared(1) prior as its marginal, bcf 2.0.2's update does not;
# - include_pi, x_moderate, a logical treatment, the exchangeability of the
#   arms under the learned coding, the stored draws, fit format 9 and the
#   refusals.
#
# Seeds are fixed and were not selected. Thresholds: 5 Monte Carlo standard
# errors, with a separate bound on each standard error. Uses helpers of
# test_bcf.jl (bcf_design, bcf_logpdf) and test_leaf_scale.jl (ls_*).

using LinearAlgebra: Symmetric, eigen
using SpecialFunctions: erf, erfinv
using Statistics: mean, std, var, cor

const BS_Z = 5.0
# The median of chi-squared(1), (Phi^{-1}(3/4))^2.
const BS_CHISQ1_MEDIAN = (sqrt(2.0) * erfinv(0.5))^2

# The exact joint posterior of one prognostic tree and one treatment tree with
# the half-Cauchy prognostic scale (the testset below): every leaf integrated,
# y* ~ N(0, v I + r s2 Dm Dm' + t_tau E E'), and (v, r) integrated by
# Simpson's rule in (log v, log r) against the noise prior and the F(1, 1)
# prior of r = m^2 / delta, whose density in log r is sqrt(r) / (pi (1 + r)).
# Returns the tree-pair probabilities, E[1/v], E[1/(1 + r)] and E[log r].
# Independent of the package's sampler.
function bs_exact_half_cauchy(
        s_mu, s_tau, trees_mu, trees_tau, z, ystar, s2, t_tau, nu,
        lambda
    )
    simpson(k) = [i == 1 || i == k + 1 ? 1.0 : (iseven(i) ? 4.0 : 2.0) for i in 1:(k + 1)]
    av = collect(range(-25.0, 15.0; length = 401))
    br = collect(range(-40.0, 30.0; length = 401))
    wv = simpson(400) .* ((av[2] - av[1]) / 3)
    wr = simpson(400) .* ((br[2] - br[1]) / 3)
    sv, rv = nu / 2, nu * lambda / 2
    log_pv = sv * log(rv) - BayesianAdditiveRegressionTrees.loggamma(sv) .- sv .* av .-
        rv ./ exp.(av)
    log_pr = br ./ 2 .- log(pi) .- log1p.(exp.(br))
    nm, nt = length(trees_mu), length(trees_tau)
    logw = zeros(nm, nt, length(av), length(br))
    for (i, (tm, pm)) in enumerate(trees_mu), (j, (tt, pt)) in enumerate(trees_tau)
        Dm = bcf_design(s_mu, tm)
        E = z .* bcf_design(s_tau, tt)
        for (gb, b) in enumerate(br)
            K = exp(b) * s2 .* (Dm * Dm') .+ t_tau .* (E * E')
            dec = eigen(Symmetric(K))
            d = max.(dec.values, 0.0)
            q = dec.vectors' * ystar
            for (ga, a) in enumerate(av)
                vv = exp(a)
                ll = 0.0
                for k in eachindex(d)
                    total = vv + d[k]
                    ll -= (log(2pi * total) + q[k]^2 / total) / 2
                end
                logw[i, j, ga, gb] = log(pm) + log(pt) + log_pv[ga] + log_pr[gb] + ll
            end
        end
    end
    top = maximum(logw)
    dens = exp.(logw .- top)
    for gb in eachindex(br), ga in eachindex(av)
        dens[:, :, ga, gb] .*= wv[ga] * wr[gb]
    end
    Z = sum(dens)
    exact = [sum(view(dens, i, j, :, :)) for i in 1:nm, j in 1:nt] ./ Z
    marg_v = vec(sum(dens; dims = (1, 2, 4))) ./ Z
    marg_r = vec(sum(dens; dims = (1, 2, 3))) ./ Z
    return exact, sum(marg_v ./ exp.(av)), sum(marg_r ./ (1 .+ exp.(br))), sum(marg_r .* br)
end

@testset "bcf: include_pi, x_moderate and the learned scales (gaps 1 and 3)" begin
    BART = BayesianAdditiveRegressionTrees

    @testset "the conditionals in closed form" begin
        rng = StableRNG(5)
        n = 9
        f = randn(rng, n)
        r = randn(rng, n) .+ 0.7 .* f
        w = 0.5 .+ rand(rng, n)
        v = 0.37
        mean_m, P = BART._half_cauchy_multiplier_conditional(f, r, w, v)
        # log N(m; 0, 1) + sum log N(r_i; m f_i, v / w_i), constants dropped,
        # minus log N(m; mean, 1 / P), constants dropped.
        joint(m) = -m^2 / 2 - sum(w .* (r .- m .* f) .^ 2) / (2v)
        diffs = [joint(m) + P * (m - mean_m)^2 / 2 for m in -3.0:0.25:3.0]
        @test maximum(diffs) - minimum(diffs) < 1.0e-11 * max(1.0, maximum(abs, diffs))
        @test P ≈ 1 + sum(w .* f .^ 2) / v
        @test BART._half_cauchy_multiplier_conditional(f, r, Float64[], v) ==
            BART._half_cauchy_multiplier_conditional(f, r, ones(n), v)
        # delta ~ Gamma(1/2, rate 1/2), the leaves N(0, s2 / delta).
        s2 = 0.04
        leaves = 0.3 .* randn(rng, 6)
        L = length(leaves)
        S = sum(abs2, leaves) / s2
        shape, rate = BART._half_cauchy_precision_conditional(L, S, 2.0, :exact)
        @test (shape, rate) == ((1 + L) / 2, (1 + S) / 2)
        logjoint(d) = -log(d) / 2 - d / 2 + sum(log(d) / 2 .- d .* leaves .^ 2 ./ (2s2))
        loggam(d, a, b) = (a - 1) * log(d) - b * d
        grid = 0.05:0.05:5.0
        diffs = [logjoint(d) - loggam(d, shape, rate) for d in grid]
        @test maximum(diffs) - minimum(diffs) < 1.0e-11 * max(1.0, maximum(abs, diffs))
        # bcf 2.0.2's update is that conditional at delta = 1 only.
        @test BART._half_cauchy_precision_conditional(L, S, 1.0, :bcf) == (shape, rate)
        bshape, brate = BART._half_cauchy_precision_conditional(L, S, 2.0, :bcf)
        @test bshape == shape && brate ≈ (1 + 2.0 * S) / 2
        wrong = [logjoint(d) - loggam(d, bshape, brate) for d in grid]
        @test maximum(wrong) - minimum(wrong) > 1.0
        @test_throws ArgumentError BART._half_cauchy_precision_conditional(L, S, 1.0, :other)
        # The median of |N(0, 1)| used by the half-normal calibration.
        @test BART._HALF_NORMAL_MEDIAN ≈ sqrt(2.0) * erfinv(0.5) atol = 1.0e-15
    end

    @testset "exact joint posterior with the half-Cauchy prognostic scale" begin
        X = reshape(collect(0.0:6.0), 7, 1)
        z = [0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0]
        y = [0.1, 0.9, 0.7, -0.2, 1.6, 0.4, 1.9]
        kw = (;
            propensity = nothing, ntrees_mu = 1, ntrees_tau = 1, max_depth_mu = 1,
            max_depth_tau = 1, sample_leaf_scale_mu = :half_cauchy,
        )
        data = BARTData(X, y)
        ystar = Float64.(data.y)
        model = BARTSampler(X, y; ntrees = 1, seed = 0).model
        nu, lambda = model.nu, model.lambda
        s2 = 0.25 / (2.0^2 * 1)
        t_tau = 0.25 / (2.0^2 * 1)
        s_mu = TreeReference.Support(
            Matrix{Float64}(X), deepcopy(data.cutpoints), 0.95, 2.0, 1,
            1, ones(1)
        )
        s_tau = TreeReference.Support(
            Matrix{Float64}(X), deepcopy(data.cutpoints), 0.25, 3.0, 1,
            1, ones(1)
        )
        trees_mu = TreeReference.enumerate_trees(s_mu)
        trees_tau = TreeReference.enumerate_trees(s_tau)
        exact, mean_prec, mean_shrink, mean_logr = bs_exact_half_cauchy(
            s_mu, s_tau,
            trees_mu, trees_tau, z, ystar, s2, t_tau, nu, lambda
        )
        nm, nt = size(exact)
        @test count(>(0.02), exact) >= 4
        index_mu = Dict(TreeReference.key(t) => i for (i, (t, _)) in enumerate(trees_mu))
        index_tau = Dict(TreeReference.key(t) => i for (i, (t, _)) in enumerate(trees_tau))
        chains = 40
        freq = zeros(nm * nt, chains)
        scalars = zeros(3, chains)
        for c in 1:chains
            fit = bcf(X, z, y; kw..., nsave = 10_000, nburn = 500, seed = 2900 + c)
            scale = Float64(fit.mu_data.transform.scale)
            for d in 1:fit.nsave
                i = index_mu[tree_key(fit.mu_trees[d][1])]
                j = index_tau[tree_key(fit.tau_trees[d][1])]
                freq[(j - 1) * nm + i, c] += 1 / fit.nsave
            end
            ratio = vec(fit.mu_multiplier .^ 2 ./ fit.mu_precision)
            scalars[:, c] = [
                mean((scale ./ fit.sigma) .^ 2), mean(1 ./ (1 .+ ratio)),
                mean(log.(ratio)),
            ]
        end
        got = vec(mean(freq; dims = 2))
        se = vec(std(freq; dims = 2)) ./ sqrt(chains)
        want = vec(exact)
        zs = abs.(got .- want) ./ max.(se, 1.0e-12)
        @test maximum(zs[want .> 1.0e-3]) < BS_Z
        @test all(got[want .<= 1.0e-3] .< 5.0e-3)
        @test maximum(se) < 0.01
        target = [mean_prec, mean_shrink, mean_logr]
        got_s = vec(mean(scalars; dims = 2))
        se_s = vec(std(scalars; dims = 2)) ./ sqrt(chains)
        z_s = abs.(got_s .- target) ./ se_s
        REFERENCE_MODE.progress && println(
            stderr, "  bcf half-Cauchy, exact posterior: ",
            "worst |z| of the trees = ", round(maximum(zs[want .> 1.0e-3]); digits = 2),
            ", |z| of E[1/v], E[1/(1+r)], E[log r] = ", round.(z_s; digits = 2)
        )
        @test all(z_s .< BS_Z)
        @test se_s[1] < 0.05 * target[1] && se_s[2] < 0.02 && se_s[3] < 0.2
    end

    @testset "Geweke: the bcf sweep with both learned scales" begin
        n = 6
        X = reshape(collect(0.0:(n - 1)), n, 1)
        zt = [0.0, 1.0, 1.0, 0.0, 1.0, 0.0]
        y0 = [0.3, -0.2, 0.5, 0.1, -0.4, 0.2]
        basis0 = [t == 1.0 ? 0.5 : -0.5 for t in zt]
        function pair(rng)
            mu = BARTSampler(
                X, y0; ntrees = 1, k = 2.0, alpha = 0.95, beta = 2.0,
                max_depth = 2, rng = rng
            )
            tau = BasisSampler(
                X, y0, basis0; ntrees = 1, k = 2.0 * BART._HALF_NORMAL_MEDIAN,
                alpha = 0.25, beta = 3.0, max_depth = 2, sigest = mu.sigest,
                sample_sigma2 = false, initial_sigma2 = Float64(mu.sigma2), rng = rng
            )
            return mu, tau
        end
        # The sweep of bcf (src/bcf.jl) with adaptive coding and the
        # half-Cauchy expansion, written out from the package's steps.
        function chain(rng, rule)
            mu, tau = pair(rng)
            st = (;
                mu, tau, scale = Float64(mu.data.transform.scale), ystar = tau.data.y,
                mu_fit = zeros(n), tau_fit = zeros(n), offset = zeros(n),
                unit_fit = zeros(n), coding = [-0.5, 0.5], expansion = [1.0, 1.0],
                base = Float64(mu.tau2), rule,
            )
            return st
        end
        function sweep!(st)
            mu, tau = st.mu, st.tau
            for i in 1:n
                st.offset[i] = st.scale * st.tau_fit[i]
            end
            set_offset!(mu, st.offset)
            sample!(mu, 1)
            for i in 1:n
                st.mu_fit[i] = Float64(mu.target[i] - mu.residual[i])
                tau.residual[i] = st.ystar[i] - st.mu_fit[i] - st.tau_fit[i]
            end
            tau.sigma2 = Float64(mu.sigma2)
            sample!(tau, 1)
            BART._bcf_draw_coding!(
                st.coding, tau, st.unit_fit, zt, st.ystar, st.mu_fit,
                st.tau_fit
            )
            BART._bcf_draw_expansion!(st.expansion, mu, st.ystar, st.tau_fit, st.base, st.rule)
            return nothing
        end
        # The mirror reproduces bcf bit for bit, with the coding's conditional
        # alone: the coding scale and shift moves that bcf runs after it (design
        # note specs/bcf-level-and-scale-moves) are switched off through the
        # internal entry points; test_bcf_level_scale_moves.jl checks them.
        for rule in (:exact, :bcf)
            prep = BART._bcf_prepare(
                X, zt, y0; propensity = nothing, ntrees_mu = 1,
                ntrees_tau = 1, max_depth_mu = 2, max_depth_tau = 2, nsave = 6, nburn = 4,
                seed = 26, sample_leaf_scale_mu = :half_cauchy,
                sample_leaf_scale_tau = :half_normal, half_cauchy_update = rule,
                _coding_update = :conditional
            )
            fit = BART._bcf_assemble(
                prep,
                BART._run_chains(c -> BART._bcf_run_chain(prep, c), prep.nchains)
            )
            streams, _ = BART._chain_streams(26, nothing, 1)
            st = chain(streams[1], rule)
            rows = zeros(10, 5)
            for s in 1:10
                sweep!(st)
                rows[s, :] = [st.coding..., st.expansion..., sqrt(st.mu.sigma2) * st.scale]
            end
            @test rows[5:10, 1] == vec(fit.b0) && rows[5:10, 2] == vec(fit.b1)
            @test rows[5:10, 3] == vec(fit.mu_multiplier)
            @test rows[5:10, 4] == vec(fit.mu_precision)
            @test rows[5:10, 5] == vec(fit.sigma)
        end
        q = BART._HALF_NORMAL_MEDIAN
        for rule in (:exact, :bcf)
            rng = StableRNG(27)
            st = chain(StableRNG(28), rule)
            mu, tau = st.mu, st.tau
            transform = mu.data.transform
            nu, lambda = mu.model.nu, mu.model.lambda
            muprior = ls_leaf_count_prior(X, mu.data.cutpoints, 0.95, 2.0, 2, 4)
            tauprior = ls_leaf_count_prior(X, tau.data.cutpoints, 0.25, 3.0, 2, 4)
            exact = vcat(
                muprior, tauprior, ls_precision_moments(nu / 2, nu * lambda / 2),
                [1.0, 0.5, 1.0, 0.5, 0.5, 0.5, 0.5]
            )
            function regenerate!()
                for i in 1:n
                    g = Float64(mu.target[i] - mu.residual[i])
                    st.ystar[i] = g + st.tau_fit[i] + sqrt(mu.sigma2) * randn(rng)
                end
                set_response!(
                    mu, [
                        Float64(transform.offset) + st.scale * st.ystar[i]
                            for i in 1:n
                    ]
                )
            end
            function step!()
                sweep!(st)
                regenerate!()
                m, delta = st.expansion
                b0, b1 = st.coding
                return vcat(
                    ls_indicators(ls_leafcount(mu.trees[1].tree), 4),
                    ls_indicators(ls_leafcount(tau.trees[1].tree), 4),
                    [
                        1 / mu.sigma2, 1 / mu.sigma2^2, m^2, abs(m) < q, delta,
                        delta < BS_CHISQ1_MEDIAN, b0^2, b1^2, b1 > b0,
                    ]
                )
            end
            regenerate!()
            for _ in 1:2_000
                step!()
            end
            estimate, mcse = ls_batch_means(step!, length(exact))
            zmax, bounded = ls_worst(
                estimate, mcse, exact, 0.05 .* max.(1.0, abs.(exact));
                nprob = 8
            )
            if rule === :bcf
                ls_report("bcf half-Cauchy update (negative control)", zmax)
                @test zmax > 3 * BS_Z
            else
                ls_report("Geweke bcf, half-Cauchy and half-normal", zmax)
                @test zmax < BS_Z
                @test bounded
            end
        end
    end

    @testset "no data: the bcf update of delta does not target the half-Cauchy prior" begin
        # With the likelihood switched off the trees and leaves are drawn from
        # their prior given delta (leaf variance s2 / delta); the exact
        # conditional of delta then leaves chi-squared(1) invariant, bcf
        # 2.0.2's update concentrates delta near one (specification D5).
        X = reshape(collect(0.0:0.05:1.95), 40, 1)
        y = sin.(3 .* vec(X))
        for rule in (:exact, :bcf)
            rng = StableRNG(31)
            mu = BARTSampler(X, y; ntrees = 10, prior_only = true, rng = StableRNG(32))
            s2 = Float64(mu.tau2)
            delta = Ref(1.0)
            function step!()
                mu.tau2 = s2 / delta[]
                sample!(mu, 1)
                L, S = BART._forest_leaf_sumsq(mu.trees)
                shape, rate = BART._half_cauchy_precision_conditional(L, S / s2, delta[], rule)
                delta[] = BART._rand_gamma(rng, shape) / rate
                return [delta[] < BS_CHISQ1_MEDIAN, delta[] < 0.1, delta[]]
            end
            for _ in 1:2_000
                step!()
            end
            exact = [0.5, erf(sqrt(0.05)), 1.0]
            estimate, mcse = ls_batch_means(step!, 3)
            zs = abs.(estimate .- exact) ./ mcse
            if rule === :exact
                ls_report("no data, exact update of delta", maximum(zs))
                @test maximum(zs) < BS_Z
                @test all(mcse .< [0.02, 0.02, 0.05])
            else
                ls_report("no data, bcf update of delta (must fail)", maximum(zs))
                @test maximum(zs) > 3 * BS_Z
                # delta stays near one: hardly ever below the prior's median.
                @test estimate[1] < 0.2 && estimate[2] < 0.01
            end
        end
    end

    @testset "include_pi, x_moderate and the logical treatment" begin
        rng = StableRNG(41)
        n = 120
        X = rand(rng, n, 3)
        pihat = 0.2 .+ 0.6 .* X[:, 1]
        z = Float64.(rand(rng, n) .< pihat)
        y = 2 .* X[:, 1] .+ (1 .+ X[:, 2]) .* z .+ 0.3 .* randn(rng, n)
        kw = (; ntrees_mu = 8, ntrees_tau = 4, nsave = 30, nburn = 20, seed = 5)
        same(a, b) = isequal(BART._fit_document(a)["fit"], BART._fit_document(b)["fit"])
        control = bcf(X, z, y; propensity = pihat, kw...)
        @test same(control, bcf(X, z, y; propensity = pihat, include_pi = :control, kw...))
        @test control.with_propensity && !control.propensity_in_tau && !control.separate_moderate
        ncol(fit) = (size(fit.mu_data.bins, 2), size(fit.tau_data.bins, 2))
        @test ncol(control) == (4, 3)
        moderate = bcf(X, z, y; propensity = pihat, include_pi = :moderate, kw...)
        @test ncol(moderate) == (3, 4) && !moderate.with_propensity &&
            moderate.propensity_in_tau
        both = bcf(X, z, y; propensity = pihat, include_pi = :both, kw...)
        @test ncol(both) == (4, 4) && both.with_propensity && both.propensity_in_tau
        none = bcf(X, z, y; propensity = nothing, kw...)
        @test ncol(none) == (3, 3)
        @test same(none, bcf(X, z, y; propensity = nothing, include_pi = :none, kw...))
        # The propensity is the last predictor of the treatment forest.
        @test BART._binned_rows(both.tau_data)[:, 4] ≈ BART._binned_rows(both.mu_data)[:, 4]
        # x_moderate: X itself changes nothing but the record; one column.
        own = bcf(X, z, y; propensity = pihat, x_moderate = X, kw...)
        @test own.separate_moderate && cate(own) == cate(control) && sigma(own) == sigma(control)
        Xm = X[:, 2:2]
        sep = bcf(X, z, y; propensity = pihat, include_pi = :both, x_moderate = Xm, kw...)
        @test ncol(sep) == (4, 2)
        # The verbs: training rows again give the training draws.
        @test predict(sep, X, z; propensity = pihat, x_moderate = Xm) ≈ fitted(sep)
        @test cate(sep, Xm; propensity = pihat) == cate(sep)
        @test cate(moderate, X; propensity = pihat) == cate(moderate)
        @test cate(control, X) == cate(control)
        ci = credible_interval(
            sep, X[1:3, :], z[1:3]; propensity = pihat[1:3],
            x_moderate = Xm[1:3, :]
        )
        @test all(ci.lower .<= ci.upper)
        band = predictive_interval(
            sep, X[1:3, :], z[1:3]; propensity = pihat[1:3],
            x_moderate = Xm[1:3, :], rng = StableRNG(1)
        )
        @test all(band.lower .< band.upper)
        @test size(
            posterior_predictive(
                sep, X[1:3, :], z[1:3]; propensity = pihat[1:3],
                x_moderate = Xm[1:3, :], rng = StableRNG(1)
            )
        ) == (30, 1, 3)
        pd = partial_dependence(sep, 1; ngrid = 4)
        @test length(pd.mean) == length(pd.grid) == 4 && all(isfinite, pd.mean)
        # A logical treatment is the 0/1 treatment.
        @test same(bcf(X, z .== 1.0, y; propensity = pihat, kw...), control)
        @test predict(control, X, z .== 1.0; propensity = pihat) ==
            predict(control, X, z; propensity = pihat)
        # Refusals, each naming what was received.
        @test_throws ArgumentError bcf(X, z, y; propensity = pihat, include_pi = "control", kw...)
        @test_throws ArgumentError bcf(X, z, y; propensity = pihat, include_pi = :Control, kw...)
        @test_throws ArgumentError bcf(X, z, y; propensity = pihat, include_pi = :none, kw...)
        @test_throws ArgumentError bcf(X, z, y; propensity = nothing, include_pi = :both, kw...)
        @test_throws ArgumentError bcf(X, z, y; propensity = pihat, x_moderate = X[:, 2], kw...)
        @test_throws ArgumentError bcf(
            X, z, y; propensity = pihat, x_moderate = X[1:119, :],
            kw...
        )
        @test_throws ArgumentError bcf(
            X, z, y; propensity = pihat,
            x_moderate = [X[1:(end - 1), :]; NaN 0.0 0.0], kw...
        )
        @test_throws ArgumentError predict(sep, X, z; propensity = pihat)
        @test_throws ArgumentError predict(control, X, z; propensity = pihat, x_moderate = X)
        @test_throws ArgumentError predict(moderate, X, z; propensity = nothing)
        @test_throws ArgumentError cate(moderate, X)
        @test_throws ArgumentError cate(control, X; propensity = pihat)
        err = try
            bcf(X, z, y; propensity = pihat, include_pi = "moderate", kw...)
        catch e
            e
        end
        @test occursin("\"moderate\"", sprint(showerror, err))
    end

    @testset "learned scales: stored draws, calibration and refusals" begin
        X = reshape(collect(0.005:0.01:0.995), 100, 1)
        z = repeat([0.0, 1.0], 50)
        y = sin.(3 .* vec(X)) .+ (1 .+ vec(X)) .* z .+ 0.1 .* cos.(97 .* (1:100))
        run(; kw...) = bcf(
            X, z, y; propensity = fill(0.5, 100), ntrees_mu = 10,
            ntrees_tau = 5, nsave = 60, nburn = 40, seed = 7, kw...
        )
        same(a, b) = isequal(BART._fit_document(a)["fit"], BART._fit_document(b)["fit"])
        plain = run()
        @test plain.half_cauchy_update === :none && plain.mu_multiplier === nothing &&
            plain.mu_precision === nothing && !plain.half_normal_tau
        @test same(plain, run(; half_cauchy_update = :exact))
        hc = run(; sample_leaf_scale_mu = :half_cauchy)
        @test hc.half_cauchy_update === :exact && size(hc.mu_multiplier) == (60, 1)
        @test !hc.adaptive_coding && hc.mu_leaf_prior === nothing
        # The leaf variance of m f is m^2 s^2 / delta, s^2 the fixed one.
        s2 = 0.25 / (2.0^2 * 10)
        @test vec(hc.mu_leaf_variance) ≈ vec(hc.mu_multiplier .^ 2 .* s2 ./ hc.mu_precision)
        @test leaf_scale(hc, :mu) == sqrt.(hc.mu_leaf_variance)
        @test haskey(Dict(BART._scalar_functionals(hc)), "mu_leaf_scale")
        @test same(hc, run(; sample_leaf_scale_mu = :half_cauchy))
        coded = run(; sample_leaf_scale_mu = :half_cauchy, half_cauchy_update = :bcf)
        @test coded.half_cauchy_update === :bcf && !same(coded, hc)
        # The half-normal treatment scale: the learned coding with the leaf
        # standard deviation divided by the median of |N(0, 1)|.
        hn = run(; sample_leaf_scale_tau = :half_normal)
        @test hn.adaptive_coding && hn.half_normal_tau
        d2 = 0.25 / ((2.0 * BART._HALF_NORMAL_MEDIAN)^2 * 5)
        @test vec(hn.tau_leaf_variance) ≈ vec((hn.b1 .- hn.b0) .^ 2 .* d2)
        @test leaf_scale(hn, :tau) ≈ abs.(hn.b1 .- hn.b0) .* sqrt(d2)
        @test same(hn, run(; sample_leaf_scale_tau = :half_normal, adaptive_coding = true))
        @test !same(hn, run(; adaptive_coding = true))
        # Composition with weights, variances by arm and several chains; a
        # seed alone reproduces a multi-chain run.
        full(; kw...) = run(;
            sample_leaf_scale_mu = :half_cauchy,
            sample_leaf_scale_tau = :half_normal, arm_variances = true,
            weights = 1.0 .+ (1:100) ./ 100, nchains = 2, kw...
        )
        a = full()
        @test same(a, full()) && size(a.mu_precision) == (60, 2)
        @test all(isfinite, a.mu_multiplier) && all(>(0), a.mu_precision)
        # Fit format 9: a round trip, and a record of version 8 loads as a fit
        # without the new options.
        for fit in (hc, coded, hn, a)
            @test same(BART._fit_from_document(BART._fit_document(fit)), fit)
        end
        Xp = hcat(X, X)
        sep = bcf(
            X, z, y; propensity = fill(0.5, 100), include_pi = :both, x_moderate = Xp,
            ntrees_mu = 4, ntrees_tau = 2, nsave = 5, nburn = 5, seed = 2
        )
        @test same(BART._fit_from_document(BART._fit_document(sep)), sep)
        document = BART._fit_document(plain)
        @test document["version"] == 16
        @test BART._FIELDS_ADDED[9 - 3] == (9 => BART._FIELDS_ADDED_V9)
        @test Set(first.(BART._FIELDS_ADDED_V9["BCFFit"])) ==
            Set(
            [
                "propensity_in_tau", "separate_moderate", "half_cauchy_update",
                "mu_multiplier", "mu_precision", "half_normal_tau",
            ]
        )
        old = deepcopy(document)
        old["version"] = 8
        BART._strip_added_fields!(old["fit"], 8)
        @test !haskey(old["fit"]["fields"], "half_cauchy_update")
        @test same(BART._fit_from_document(old), plain)
        # Refusals.
        @test_throws ArgumentError run(; half_cauchy_update = :bcf)
        @test_throws ArgumentError run(;
            sample_leaf_scale_mu = :half_cauchy,
            half_cauchy_update = :approximate
        )
        @test_throws ArgumentError run(; sample_leaf_scale_mu = :half_normal)
        @test_throws ArgumentError run(; sample_leaf_scale_tau = :half_cauchy)
        @test_throws ArgumentError run(;
            sample_leaf_scale_tau = :half_normal,
            adaptive_coding = false
        )
        @test_throws ArgumentError bcf(
            X, X[:, 1], y; propensity = nothing, ntrees_mu = 2,
            ntrees_tau = 2, nsave = 2, nburn = 0, sample_leaf_scale_tau = :half_normal,
            seed = 1
        )
        @test_throws BART.NotImplementedError run(;
            sample_leaf_scale_mu = :half_cauchy,
            ngfr = 2
        )
        @test_throws ArgumentError leaf_scale(hc, :tau)
    end

    @testset "the learned coding treats the arms alike" begin
        # Recoding z as 1 - z negates the effect in distribution (the prior of
        # b0 and b1 is exchangeable; the propensity is not used).
        rng = StableRNG(51)
        n = 80
        X = rand(rng, n, 2)
        z = Float64.(rand(rng, n) .< 0.5)
        y = X[:, 1] .+ (0.5 .+ X[:, 2]) .* z .+ 0.3 .* randn(rng, n)
        chains = 8
        kw = (;
            propensity = nothing, ntrees_mu = 10, ntrees_tau = 5, nsave = 400,
            nburn = 200, nchains = chains, sample_leaf_scale_mu = :half_cauchy,
            sample_leaf_scale_tau = :half_normal,
        )
        a = bcf(X, z, y; kw..., seed = 61)
        b = bcf(X, 1 .- z, y; kw..., seed = 62)
        per_chain(fit) = vec(mean(reshape(ate(fit), fit.nsave, fit.nchains); dims = 1))
        ma, mb = per_chain(a), per_chain(b)
        se = sqrt(var(ma) / chains + var(mb) / chains)
        zscore = abs(mean(ma) + mean(mb)) / se
        REFERENCE_MODE.progress && println(
            stderr, "  bcf coding exchangeability: |z| = ",
            round(zscore; digits = 2), ", ATE ", round(mean(ma); digits = 3), " and ",
            round(mean(mb); digits = 3)
        )
        @test zscore < BS_Z
        @test se < 0.05
        @test mean(ma) > 0.5
    end
end
