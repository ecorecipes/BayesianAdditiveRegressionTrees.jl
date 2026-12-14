# Soft trees with learned bandwidths (milestone M9, SoftBart strand). The
# gate and leaf weights, the integrated likelihood and the leaf conditional
# against the observation-space Gaussian of m9_softbart_reference.jl (which
# does not use the package); the hard-tree limit as the bandwidth goes to
# zero; the tree prior; the exactness of the scale, split-proportion and
# concentration steps against quadrature; the exact posterior of a one-tree
# problem, with the bandwidth fixed and learned; a probit check against
# quadrature; a joint (Geweke) check of the whole transition with several
# deep trees and the bandwidth learned; and the interface. Seeds are fixed and
# were not selected.

using LinearAlgebra: I, LowerTriangular
using StableRNGs: StableRNG
using Statistics: mean, std, var

const SBR = M9SoftReference

@testset "soft trees (M9)" begin
    S = BART

    # A tree of the package from a reference tree (columns of the reference
    # are the package's columns).
    function package_tree(ref, tau)
        t = S._soft_stump(Float64(tau))
        function build(node, i)
            node.leaf && return
            S._soft_split!(t, i, node.j, Float64(node.c))
            l, r = t.left[i], t.right[i]
            build(node.left, l)
            build(node.right, r)
        end
        build(ref, 1)
        return S._soft_compact!(t)
    end

    ref3 = SBR.branch(
        1, 0.5, SBR.branch(2, 0.3, SBR.leaf(), SBR.leaf()),
        SBR.branch(1, 0.8, SBR.leaf(), SBR.branch(2, 0.6, SBR.leaf(), SBR.leaf()))
    )

    # Batch-means mean and standard error of draws pooled over chains
    # (`chains x draws`), 25 batches per chain.
    function batch_mean(x::AbstractMatrix)
        nb = 25
        len = size(x, 2) ÷ nb
        means = [mean(x[c, ((b - 1) * len + 1):(b * len)]) for c in axes(x, 1) for b in 1:nb]
        return mean(means), std(means) / sqrt(length(means))
    end

    @testset "gate and leaf weights" begin
        tree = package_tree(ref3, 0.1)
        rng = StableRNG(1)
        X = rand(rng, 30, 2)
        Phi = S._soft_phi(tree, X)
        @test size(Phi) == (30, 5)
        @test all(abs.(sum(Phi; dims = 2) .- 1) .< 1.0e-14)
        @test isapprox(Phi, SBR.weight_matrix(ref3, X, 0.1); atol = 1.0e-14, rtol = 1.0e-12)
        # Small values go left; the gate is one half at the cutpoint.
        stump = package_tree(SBR.branch(1, 0.4, SBR.leaf(), SBR.leaf()), 0.05)
        P = S._soft_phi(stump, [0.0 0.0; 0.4 0.0; 1.0 0.0])
        @test P[1, 1] > 0.99 && P[3, 2] > 0.99
        @test P[2, 1] == 0.5 == P[2, 2]
        # Predictors are not clipped: the gate is defined for any real x.
        @test all(isfinite, S._soft_phi(stump, [-3.0 0.0; 7.0 0.0]))
        # Extreme ratios do not overflow.
        far = S._soft_phi(
            package_tree(SBR.branch(1, 0.5, SBR.leaf(), SBR.leaf()), 1.0e-9),
            [0.0 0.0; 1.0 0.0]
        )
        @test far == [1.0 0.0; 0.0 1.0]
    end

    @testset "cell ranges" begin
        tree = package_tree(ref3, 0.1)
        # Preorder: 1 root(x1, .5), 2 (x2, .3), 3, 4, 5 (x1, .8), 6, 7 (x2, .6), 8, 9.
        @test S._soft_range(tree, 2, 1) == (0.0, 0.5)
        @test S._soft_range(tree, 5, 1) == (0.5, 1.0)
        @test S._soft_range(tree, 7, 1) == (0.8, 1.0)
        @test S._soft_range(tree, 7, 2) == (0.0, 1.0)
        @test S._soft_range(tree, 8, 2) == (0.0, 0.6)
        @test S._soft_range(tree, 4, 2) == (0.3, 1.0)
        @test length(S._soft_nogs(tree)) == 2
        @test S._soft_nleaves(tree) == 5
        collapsed = S._soft_collapse!(copy(tree), 7)
        @test S._soft_nleaves(collapsed) == 4
        @test collapsed.var == [1, 2, 0, 0, 1, 0, 0]
    end

    @testset "integrated likelihood and leaf conditional" begin
        rng = StableRNG(2)
        for trial in 1:8
            n = 5 + 3 * trial
            X = rand(rng, n, 2)
            r = randn(rng, n)
            tau = 0.02 + 0.3 * rand(rng)
            sigma, sigma_mu = 0.3 + rand(rng), 0.1 + rand(rng)
            tree = package_tree(
                trial <= 4 ? ref3 : SBR.branch(
                        2, rand(rng), SBR.leaf(),
                        SBR.leaf()
                    ), tau
            )
            Phi = S._soft_phi(tree, X)
            got = S._soft_marginal(Phi, r, sigma, sigma_mu)
            @test isapprox(got.logm, SBR.log_marginal(Phi, r, sigma, sigma_mu); rtol = 1.0e-11)
            # Conditional mean C' \ v.
            C = LowerTriangular(got.C)
            muhat = C' \ got.v
            @test isapprox(
                muhat, SBR.leaf_mean(Phi, r, sigma, sigma_mu); rtol = 1.0e-10,
                atol = 1.0e-12
            )
            # Precision C C' equals Phi'Phi / sigma^2 + I / sigma_mu^2.
            @test isapprox(C * C', Phi' * Phi / sigma^2 + I / sigma_mu^2; rtol = 1.0e-12)
        end
        # The leaf draws have the conditional mean and covariance.
        X = rand(StableRNG(3), 25, 2)
        r = randn(StableRNG(4), 25)
        tree = package_tree(ref3, 0.15)
        Phi = S._soft_phi(tree, X)
        m = S._soft_marginal(Phi, r, 0.5, 0.4)
        rng = StableRNG(5)
        N = 40_000
        draws = reduce(hcat, [S._soft_draw_leaves(rng, m.C, m.v) for _ in 1:N])
        mu_ref = SBR.leaf_mean(Phi, r, 0.5, 0.4)
        cov_ref = SBR.leaf_covariance(Phi, 0.5, 0.4)
        for l in 1:5
            se = sqrt(cov_ref[l, l] / N)
            @test abs(mean(draws[l, :]) - mu_ref[l]) < 4.5 * se
            # Variance of a normal sample: standard error sqrt(2/N) var.
            @test abs(var(draws[l, :]) - cov_ref[l, l]) < 4.5 * sqrt(2 / N) * cov_ref[l, l]
        end
    end

    @testset "hard-tree limit as the bandwidth goes to zero" begin
        rng = StableRNG(6)
        X = rand(rng, 40, 2)
        r = randn(rng, 40)
        hard = package_tree(ref3, 1.0e-10)
        Phi = S._soft_phi(hard, X)
        @test all(x -> x == 0 || x == 1, Phi)
        @test all(sum(Phi; dims = 2) .== 1)
        sigma, sigma_mu = 0.7, 0.4
        # The soft marginal is the product of the hard leaves' marginals, each
        # the package's hard-tree reference kernel.
        hard_total = sum(
            leaf_log_marginal_reference(r[Phi[:, l] .== 1], sigma^2, sigma_mu^2)
                for l in 1:5 if any(==(1), Phi[:, l])
        )
        @test isapprox(S._soft_marginal(Phi, r, sigma, sigma_mu).logm, hard_total; rtol = 1.0e-10)
        # And the soft marginal converges to it as tau decreases.
        gaps = [
            abs(
                S._soft_marginal(
                    S._soft_phi(package_tree(ref3, t), X), r, sigma,
                    sigma_mu
                ).logm - hard_total
            ) for t in (1.0e-2, 1.0e-3, 1.0e-4)
        ]
        @test gaps[1] > gaps[2] > gaps[3]
        @test gaps[3] < 1.0e-3
    end

    @testset "tree prior draws" begin
        settings = S._SoftSettings(
            1, 0.95, 1.0, 0.4, 0.7, log(5.0), 0.1, 10.0, true, true,
            true, false, 1, 2.0, (0.5, 1.0), 1.0, 1.0
        )
        s = S._SoftSampler(
            rand(StableRNG(7), 5, 2), zeros(5), nothing, 0.0, [1, 2], settings,
            Xoshiro(8)
        )
        N = 40_000
        trees = [S._soft_draw_tree(s, 0.1) for _ in 1:N]
        # E[leaves] by the recursion E_d = (1 - q_d) + 2 q_d E_{d+1}, truncated
        # where q_d E_d is negligible.
        q(d) = 0.95 / (1 + d)
        E = 1.0
        for d in 40:-1:0
            E = (1 - q(d)) + 2 * q(d) * E
        end
        leaves = S._soft_nleaves.(trees)
        @test abs(mean(leaves) - E) < 4.5 * std(leaves) / sqrt(N)
        @test abs(mean(==(1), leaves) - 0.05) < 4.5 * sqrt(0.05 * 0.95 / N)
        # Every cutpoint lies in its cell, and a root cutpoint is uniform.
        @test all(
            all(
                t.cut[b] >= S._soft_range(t, b, t.var[b])[1] &&
                    t.cut[b] <= S._soft_range(t, b, t.var[b])[2]
                    for b in S._soft_branches(t)
            ) for t in trees
        )
        roots = [t.cut[1] for t in trees if t.var[1] != 0]
        @test abs(mean(roots) - 0.5) < 4.5 * sqrt(1 / 12 / length(roots))
        @test abs(mean(t.var[1] == 1 for t in trees if t.var[1] != 0) - 0.5) <
            4.5 * sqrt(0.25 / length(roots))
    end

    @testset "scale step leaves its conditional invariant" begin
        # sigma | ss ~ sigma^-n exp(-ss / (2 sigma^2)) Cauchy+(sigma; 0, A).
        n, ss, A = 7, 3.0, 0.4
        grid = range(1.0e-4, 10; length = 400_000)
        logp = @. -n * log(grid) - ss / (2 * grid^2) - log1p((grid / A)^2)
        w = exp.(logp .- maximum(logp))
        exact = sum(w .* grid) / sum(w)
        rng = StableRNG(9)
        x = 1.0
        draws = zeros(4, 20_000)
        for c in 1:4, k in 1:20_000
            x, _ = S._soft_scale_step(rng, x, n, ss, A)
            draws[c, k] = x
        end
        est, se = batch_mean(draws)
        @test se < 0.01
        @test abs(est - exact) < 4.5 * se
    end

    @testset "split proportions and concentration" begin
        # Trees fixed with branch counts (5, 1, 0) over three columns: the
        # Gibbs pair (s | rho, rho | s) against the marginal of rho, in which
        # s is integrated: Beta(rho) Gamma(a) / Gamma(a/G)^G
        # prod Gamma(a/G + n_g) / Gamma(a + N).
        counts = [5, 1, 0]
        G, A = 3, 3.0
        settings = S._SoftSettings(
            3, 0.95, 2.0, 0.4, 0.7, log(5.0), 0.1, 10.0, false,
            false, false, true, 0, A, (0.5, 1.0), 1.0, 1.0
        )
        s = S._SoftSampler(
            rand(StableRNG(10), 5, 3), zeros(5), nothing, 0.0, [1, 2, 3],
            settings, Xoshiro(11)
        )
        # A chain of left splits with columns (1, 1, 1, 1, 1, 2).
        t = S._soft_stump(0.1)
        node = 1
        for j in [1, 1, 1, 1, 1, 2]
            S._soft_split!(t, node, j, 0.5)
            node = t.left[node]
        end
        S._soft_compact!(t)
        tally = zeros(Int, 3)
        foreach(b -> tally[t.var[b]] += 1, S._soft_branches(t))
        @test tally == counts
        s.trees[1] = t
        logmarg(rho) = begin
            a = A * rho / (1 - rho)
            -0.5 * log(rho) + S.loggamma(a) - G * S.loggamma(a / G) +
                sum(S.loggamma(a / G + c) for c in counts) - S.loggamma(a + sum(counts))
        end
        grid = range(1.0e-7, 1 - 1.0e-7; length = 400_001)
        lp = logmarg.(grid)
        w = exp.(lp .- maximum(lp))
        exact_rho = sum(w .* grid) / sum(w)
        # E[s_1] = E[(a/G + 5) / (a + 6)].
        exact_s1 = sum(w .* [(A * r / (1 - r) / G + 5) / (A * r / (1 - r) + 6) for r in grid]) /
            sum(w)
        rho = zeros(4, 20_000)
        s1 = zeros(4, 20_000)
        for c in 1:4, k in 1:20_000
            S._soft_global_update!(s)
            rho[c, k] = s.concentration / (s.concentration + A)
            s1[c, k] = exp(s.logs[1])
        end
        est, se = batch_mean(rho)
        @test se < 0.01
        @test abs(est - exact_rho) < 4.5 * se
        est, se = batch_mean(s1)
        @test se < 0.01
        @test abs(est - exact_s1) < 4.5 * se
    end

    @testset "exact posterior of one tree" begin
        rng = StableRNG(12)
        n = 12
        X = rand(rng, n, 2)
        y = 0.2 .* (X[:, 1] .> 0.5) .+ 0.3 .* randn(rng, n)
        probes = [0.2 0.5; 0.5 0.5; 0.8 0.5]
        common = (
            ntrees = 1, alpha = 0.2, beta = 50.0, sparse = false, update_sigma = false,
            update_sigma_mu = false, sigma_hat = 0.3, sigma_mu = 0.5, predictors = :identity,
            standardize = false, nchains = 4, nburn = 500, nsave = 25_000,
        )
        for (label, kw, exact) in (
                (
                    "fixed bandwidth", (update_bandwidth = false, width = 0.1),
                    SBR.one_tree_posterior(
                        X, y, probes; sigma = 0.3, sigma_mu = 0.5,
                        alpha = 0.2, beta = 50.0, tau = 0.1, nc = 2000
                    ),
                ),
                (
                    "learned bandwidth", (update_bandwidth = true, bandwidth_rate = 10.0),
                    SBR.one_tree_posterior(
                        X, y, probes; sigma = 0.3, sigma_mu = 0.5,
                        alpha = 0.2, beta = 50.0, rate = 10.0, nc = 1000, nu = 100
                    ),
                ),
            )
            @testset "$label" begin
                # The leaf and the stump both have substantial mass, so the
                # birth-death balance is tested, not only the stump's interior.
                @test 0.3 < exact.p_stump < 0.7
                fit = bart_soft(X, y; common..., kw..., seed = 13)
                @test maximum(fit.nleaves) <= 2
                stump = permutedims(Float64.(fit.nleaves .== 2))
                est, se = batch_mean(stump)
                @test se < 0.01
                @test abs(est - exact.p_stump) < 4.5 * se
                draws = predict(fit, probes; draws = true)
                for q in 1:3
                    est, se = batch_mean(permutedims(draws[:, :, q]))
                    @test se < 0.01
                    @test abs(est - exact.f[q]) < 4.5 * se
                end
            end
        end
    end

    @testset "probit against quadrature" begin
        # alpha tiny: the tree is a single leaf, P(y = 1) = Phi(a + mu),
        # mu ~ N(0, sigma_mu^2); the latent augmentation is checked against
        # quadrature over mu.
        y = [1, 1, 1, 0, 1, 0, 1, 1, 0, 1]
        X = reshape(collect(0.05:0.1:0.95), 10, 1)
        smu = 0.8
        a = S._normal_quantile(0.7)
        grid = range(-8, 8; length = 200_001)
        lp = [
            -(m / smu)^2 / 2 + sum(
                yi == 1 ? log(S._normal_cdf(a + m)) :
                    log(S._normal_cdf(-(a + m))) for yi in y
            ) for m in grid
        ]
        w = exp.(lp .- maximum(lp))
        exact = sum(w .* S._normal_cdf.(a .+ grid)) / sum(w)
        fit = bart_soft(
            X, y; outcome = ProbitOutcome(), ntrees = 1, alpha = 1.0e-12, sparse = false,
            update_sigma_mu = false, sigma_mu = smu, nchains = 4, nburn = 200, nsave = 10_000,
            seed = 14
        )
        @test fit.probit_offset ≈ a
        @test all(==(1), fit.nleaves)
        draws = predict(fit, [0.5;;]; draws = true)
        est, se = batch_mean(permutedims(draws[:, :, 1]))
        @test se < 0.01
        @test abs(est - exact) < 4.5 * se
    end

    @testset "joint (Geweke) check, several trees, bandwidth learned" begin
        # Successive-conditional simulator (Geweke 2004): one sweep given y,
        # then a fresh y ~ N(f(x), sigma^2) given the state. If every step
        # leaves its conditional invariant, the prior is the stationary law
        # of the trees, bandwidths and leaves. The one-tree checks above reach
        # only a leaf or a stump; here beta = 1 lets trees grow to depth 6 or
        # more, so the change move with descendants, deaths below the root,
        # the bandwidth walk and the prior redraw act together with the
        # likelihood and several trees' residuals. Exact values: leaves per
        # tree sum_d N_d (1 - q(d)) with N_0 = 1, N_{d+1} = 2 q(d) N_d; mean
        # bandwidth 1 / rate; mean squared leaf sigma_mu^2.
        n, p, T = 15, 3, 3
        alpha, beta, rate, sigma, sigma_mu = 0.95, 1.0, 10.0, 0.5, 0.6
        q(d) = alpha * (1 + d)^(-beta)
        leaves_exact = let N = 1.0, L = 0.0
            for d in 0:80
                L += N * (1 - q(d))
                N *= 2 * q(d)
            end
            L
        end
        X = rand(StableRNG(3), n, p)
        settings = S._SoftSettings(
            T, alpha, beta, 0.4, 0.7, log(5.0), 0.1, rate, true, false,
            false, false, 1, Float64(p), (0.5, 1.0), sigma, sigma_mu
        )
        nchains, nsave, thin, warm = 4, 15_000, 3, 500
        leaves, tau, mu2 = (zeros(nchains, nsave) for _ in 1:3)
        for c in 1:nchains
            rng = S._chain_rng(UInt64(17), c)
            s = S._SoftSampler(X, zeros(n), nothing, 0.0, collect(1:p), settings, rng)
            s.y .= sigma .* randn(rng, n)
            for d in 1:(warm + nsave), r in 1:thin
                S._soft_iterate!(s)
                s.y .= s.total .+ sigma .* randn(rng, n)
                if d > warm && r == thin
                    k = d - warm
                    leaves[c, k] = mean(S._soft_nleaves(t) for t in s.trees)
                    tau[c, k] = mean(t.tau for t in s.trees)
                    mu2[c, k] = mean(t.mu[l]^2 for t in s.trees for l in S._soft_leaves(t))
                end
            end
        end
        for (draws, exact, bound) in (
                (leaves, leaves_exact, 0.02), (tau, 1 / rate, 0.001),
                (mu2, sigma_mu^2, 0.004),
            )
            est, se = batch_mean(draws)
            @test se < bound
            @test abs(est - exact) < 4.5 * se
        end
    end

    @testset "interface" begin
        rng = StableRNG(15)
        X = rand(rng, 60, 3)
        y = sin.(3 .* X[:, 1]) .+ 0.1 .* randn(rng, 60)
        fit = bart_soft(X, y; nburn = 20, nsave = 10, nchains = 2, seed = 16)
        again = bart_soft(X, y; nburn = 20, nsave = 10, nchains = 2, seed = 16)
        @test again.sigma == fit.sigma && again.bandwidths == fit.bandwidths
        @test predict(again, X) == predict(fit, X)
        # A chain depends on (seed, chain) only, not on threads or chain count.
        single = bart_soft(X, y; nburn = 20, nsave = 10, nchains = 1, seed = 16)
        @test single.sigma[:, 1] == fit.sigma[:, 1]
        @test size(predict(fit, X; draws = true)) == (10, 2, 60)
        @test length(fitted(fit)) == 60
        @test size(fit.split_proportions) == (10, 2, 3)
        @test all(isapprox.(sum(fit.split_proportions; dims = 3), 1; atol = 1.0e-12))
        @test length(posterior_inclusion_probabilities(fit)) == 3
        @test fit.seed == 16
        @test sprint(show, fit) == "SoftFit(gaussian, 10 draws x 2 chains, 20 soft trees)"
        # Groups: one Dirichlet component per group.
        g = bart_soft(X, y; groups = [1, 1, 2], nburn = 4, nsave = 2, seed = 1)
        @test size(g.split_proportions, 3) == 2
        @test length(posterior_inclusion_probabilities(g)) == 2
        # Predictor maps fitted on the training rows.
        m = BART._soft_column_map([3.0, 1.0, 2.0, 2.0], :ecdf)
        @test BART._soft_apply.(Ref(m), [0.0, 1.0, 2.0, 2.5, 3.0, 9.0]) ==
            [0.0, 0.25, 0.75, 0.75, 1.0, 1.0]
        m2 = BART._soft_column_map([5.0, 7.0, 5.0], :ecdf)
        @test BART._soft_apply.(Ref(m2), [5.0, 7.0, 9.0]) == [0.0, 1.0, 2.0]
        @test BART._soft_apply(BART._soft_column_map([4.0, 4.0], :ecdf), 4.0) == 4.0
        # Refusals.
        @test_throws ArgumentError bart_soft(X, y; outcome = LogitOutcome())
        @test_throws TypeError bart_soft(X, y; outcome = :probit)
        fixed = bart_soft(
            X, Int.(y .> 0.5); outcome = ProbitOutcome(; offset = 0.25),
            ntrees = 2, nburn = 2, nsave = 2, seed = 1
        )
        @test fixed.probit_offset == 0.25
        @test_throws ArgumentError bart_soft(X, y; predictors = :ranks)
        @test_throws ArgumentError bart_soft(X, y; alpha = 1.0)
        @test_throws ArgumentError bart_soft(X, [y; 1.0])
        @test_throws ArgumentError bart_soft(X, fill(2.0, 60))
        @test_throws ArgumentError bart_soft(X, ones(Int, 60); outcome = ProbitOutcome())
        @test_throws ArgumentError bart_soft(
            X, Int.(y .> 0.5); outcome = ProbitOutcome(),
            sigma_hat = 1.0
        )
        @test_throws ArgumentError bart_soft(
            X, Int.(y .> 0.5); outcome = ProbitOutcome(),
            update_sigma = true
        )
        @test_throws ArgumentError bart_soft(X, y; seed = 1, rng = Xoshiro(1))
        @test_throws ArgumentError bart_soft([X[:, 1:2] fill(NaN, 60)], y)
        @test_throws ArgumentError predict(fit, X[:, 1:2])
    end

    @testset "sparsity selects the active columns" begin
        rng = StableRNG(17)
        X = rand(rng, 200, 8)
        y = 2 .* sin.(pi .* X[:, 1]) .+ 2 .* X[:, 2] .+ 0.3 .* randn(rng, 200)
        fit = bart_soft(X, y; nburn = 300, nsave = 200, seed = 18)
        pip = posterior_inclusion_probabilities(fit)
        @test pip[1] > 0.9 && pip[2] > 0.9
        @test maximum(pip[3:end]) < 0.5
    end
end
