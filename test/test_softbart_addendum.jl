# SoftBart's addendum (backlog gap 8): observation weights and tempering in
# the soft-tree kernel, the learned tree-prior parameters and bandwidth rate,
# the tree-count move, the varying-coefficient and partial-linear models and
# the embeddable soft forest. The kernels against the dense Gaussian of
# m9_softbart_reference.jl; the noise and shape steps against quadrature; a
# one-tree model with weights and temperature against its exact posterior;
# the count law against the stated prior with a flat likelihood and the whole
# transition by a successive-conditional (Geweke) simulator, each with
# negative controls (SoftBart 1.0.3's unweighted ratio; an added rescaling
# Jacobian) that the same harness rejects; the two models against the closed
# forms of single-leaf ensembles; and the interface. Seeds are fixed and were
# not selected. Derivations: design note specs/observation-weights-soft and
# design note specs/softbart-addendum-1.

using LinearAlgebra: I, LowerTriangular, Diagonal
using StableRNGs: StableRNG
using Statistics: mean, std, var

@testset "soft trees, addendum (gap 8)" begin
    S = BART
    SBR = M9SoftReference

    function package_tree(ref, tau)
        t = S._soft_stump(Float64(tau))
        function build(node, i)
            node.leaf && return
            S._soft_split!(t, i, node.j, Float64(node.c))
            build(node.left, t.left[i])
            build(node.right, t.right[i])
        end
        build(ref, 1)
        return S._soft_compact!(t)
    end
    ref3 = SBR.branch(
        1, 0.5, SBR.branch(2, 0.3, SBR.leaf(), SBR.leaf()),
        SBR.branch(1, 0.8, SBR.leaf(), SBR.branch(2, 0.6, SBR.leaf(), SBR.leaf()))
    )

    # Batch-means mean and standard error of `chains x draws`, 25 batches per chain.
    function batch_mean(x::AbstractMatrix)
        nb = 25
        len = size(x, 2) ÷ nb
        means = [mean(x[c, ((b - 1) * len + 1):(b * len)]) for c in axes(x, 1) for b in 1:nb]
        return mean(means), std(means) / sqrt(length(means))
    end

    # Settings of a sampler with the options of the addendum (positional),
    # with the bound `cap` on the redraw and count-birth proposals (design
    # note specs/soft-bounded-redraw; none by default).
    settings(;
        T = 3, alpha = 0.95, beta = 2.0, rate = 10.0, update_bandwidth = true,
        update_sigma = false, update_sigma_mu = false, sigma = 1.0, sigma_mu = 0.5, P = 2,
        update_alpha = false, update_beta = false, update_rate = false, update_ntrees = false,
        q = 0.5, kappa = 1.0, cap = typemax(Int)
    ) =
        S._SoftSettings(
        T, alpha, beta, 0.4, 0.7, log(5.0), 0.1, rate, update_bandwidth,
        update_sigma, update_sigma_mu, false, 1, Float64(P), (0.5, 1.0), sigma, sigma_mu,
        update_alpha, update_beta, update_rate, update_ntrees, q, kappa, cap
    )

    @testset "weighted and tempered kernel" begin
        rng = StableRNG(101)
        for trial in 1:6
            n = 6 + 3 * trial
            X = rand(rng, n, 2)
            r = randn(rng, n)
            tau = 0.05 + 0.3 * rand(rng)
            sigma, smu = 0.3 + rand(rng), 0.1 + rand(rng)
            p = 0.6 .* (0.2 .+ 3 .* rand(rng, n))
            tree = package_tree(
                trial <= 3 ? ref3 : SBR.branch(
                        2, rand(rng), SBR.leaf(),
                        SBR.leaf()
                    ), tau
            )
            Phi = S._soft_phi(tree, X)
            got = S._soft_marginal(Phi, r, sigma, smu, p, sum(log, p), n)
            @test isapprox(
                got.logm, SBR.log_marginal(Phi, r, sigma, smu; precision = p);
                rtol = 1.0e-11
            )
            C = LowerTriangular(got.C)
            @test isapprox(
                C' \ got.v, SBR.leaf_mean(Phi, r, sigma, smu; precision = p);
                rtol = 1.0e-10, atol = 1.0e-12
            )
            @test isapprox(C * C', Phi' * Diagonal(p) * Phi / sigma^2 + I / smu^2; rtol = 1.0e-12)
            # A zero precision removes the row.
            p0 = copy(p)
            p0[2] = 0.0
            keep = [1; 3:n]
            zero = S._soft_marginal(Phi, r, sigma, smu, p0, sum(log, p0[keep]), n - 1)
            @test isapprox(
                zero.logm, SBR.log_marginal(
                    Phi[keep, :], r[keep], sigma, smu;
                    precision = p0[keep]
                ); rtol = 1.0e-11
            )
        end
        # The slope ensemble of the varying-coefficient model: the kernel of
        # the pseudo-response (y - alpha) / z with precisions kappa omega z^2
        # is the density of y - alpha under diag(z) Phi, times prod |z| (the
        # change of variables), over the rows with z != 0.
        n = 14
        X = rand(StableRNG(102), n, 2)
        r = randn(StableRNG(103), n)
        z = randn(StableRNG(104), n)
        z[5] = 0.0
        omega = 0.3 .+ 2 .* rand(StableRNG(105), n)
        kappa = 0.7
        tree = package_tree(ref3, 0.12)
        Phi = S._soft_phi(tree, X)
        pseudo = [zi == 0 ? 0.0 : ri / zi for (ri, zi) in zip(r, z)]
        p = kappa .* omega .* z .^ 2
        nz = findall(!iszero, z)
        got = S._soft_marginal(Phi, pseudo, 0.6, 0.4, p, sum(log, p[nz]), length(nz))
        dense = SBR.log_marginal(
            Diagonal(z[nz]) * Phi[nz, :], r[nz], 0.6, 0.4;
            precision = kappa .* omega[nz]
        )
        @test isapprox(got.logm, dense + sum(log, abs.(z[nz])); rtol = 1.0e-11)
    end

    @testset "unit weights and conventions are bit-identical" begin
        rng = StableRNG(106)
        X = rand(rng, 40, 2)
        y = sin.(3 .* X[:, 1]) .+ 0.2 .* randn(rng, 40)
        run = (ntrees = 4, nburn = 30, nsave = 20, seed = 7)
        plain = bart_soft(X, y; run...)
        for kw in (
                (weights = ones(40),), (weights = ones(40), weight_convention = :sd_multiplier),
                (temperature = 1.0,),
            )
            other = bart_soft(X, y; run..., kw...)
            @test other.sigma == plain.sigma && other.bandwidths == plain.bandwidths
            @test predict(other, X; draws = true) == predict(plain, X; draws = true)
        end
        @test plain.weights === nothing && plain.weight_convention === :none
        @test plain.temperature == 1.0 && plain.ntrees === nothing && plain.tree_alpha === nothing
        # Standard-deviation multipliers w are precisions 1 / w^2.
        w = 0.5 .+ rand(StableRNG(107), 40)
        a = bart_soft(X, y; run..., weights = w, weight_convention = :sd_multiplier)
        b = bart_soft(X, y; run..., weights = 1 ./ (w .* w))
        @test a.sigma == b.sigma && predict(a, X) == predict(b, X)
        @test a.weights == w && a.weight_convention === :sd_multiplier
    end

    @testset "noise step with a tempered weighted likelihood" begin
        # sigma | S ~ sigma^-(kappa n) exp(-S / (2 sigma^2)) Cauchy+(sigma; 0, A),
        # kappa n not an integer.
        nk, ss, A = 7 * 0.45, 2.0, 0.5
        grid = range(1.0e-4, 20; length = 400_000)
        logp = @. -nk * log(grid) - ss / (2 * grid^2) - log1p((grid / A)^2)
        w = exp.(logp .- maximum(logp))
        exact = sum(w .* grid) / sum(w)
        rng = StableRNG(108)
        x = 1.0
        draws = zeros(4, 20_000)
        for c in 1:4, k in 1:20_000
            x, _ = S._soft_scale_step(rng, x, nk, ss, A)
            draws[c, k] = x
        end
        est, se = batch_mean(draws)
        @test se < 0.02
        @test abs(est - exact) < 4.5 * se
        # The sampler's step uses S = sum kappa omega r^2 and kappa n.
        n = 9
        st = settings(; update_sigma = true, update_bandwidth = false, kappa = 0.45)
        s = S._SoftSampler(
            rand(StableRNG(109), n, 2), randn(StableRNG(110), n), nothing, 0.0,
            [1, 2], st, Xoshiro(111); precision = 0.45 .* (0.5 .+ rand(StableRNG(112), n))
        )
        ssum = sum(s.precision .* s.y .^ 2)
        logq = @. -(0.45 * n) * log(grid) - ssum / (2 * grid^2) - log1p((grid / 1.0)^2)
        wq = exp.(logq .- maximum(logq))
        exact2 = sum(wq .* grid) / sum(wq)
        draws2 = zeros(4, 20_000)
        for c in 1:4, k in 1:20_000
            S._soft_global_update!(s)
            draws2[c, k] = s.sigma
        end
        est, se = batch_mean(draws2)
        @test se < 0.02
        @test abs(est - exact2) < 4.5 * se
    end

    @testset "exact posterior of one tree with weights and temperature" begin
        rng = StableRNG(113)
        n = 12
        X = rand(rng, n, 2)
        y = 0.6 .* (X[:, 1] .> 0.5) .+ 0.3 .* randn(rng, n)
        w = 0.3 .+ 2.7 .* rand(rng, n)
        kappa = 0.6
        probes = [0.2 0.5; 0.5 0.5; 0.8 0.5]
        exact = SBR.one_tree_posterior(
            X, y, probes; sigma = 0.3, sigma_mu = 0.5, alpha = 0.2,
            beta = 50.0, tau = 0.1, nc = 2000, precision = kappa .* w
        )
        @test 0.3 < exact.p_stump < 0.7
        fit = bart_soft(
            X, y; ntrees = 1, alpha = 0.2, beta = 50.0, sparse = false,
            update_sigma = false, update_sigma_mu = false, sigma_hat = 0.3, sigma_mu = 0.5,
            predictors = :identity, standardize = false, nchains = 4, nburn = 500,
            nsave = 25_000, update_bandwidth = false, width = 0.1, weights = w,
            temperature = kappa, seed = 114
        )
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

    @testset "tree-prior parameters given the trees" begin
        # Three fixed trees (a leaf, a stump and ref3): (alpha, beta) against
        # 2-d quadrature of Uniform(0.5, 1) x N+(0, 2^2) times the branching
        # likelihood.
        st = settings(; update_alpha = true, update_beta = true, update_bandwidth = false)
        s = S._SoftSampler(
            rand(StableRNG(115), 5, 2), zeros(5), nothing, 0.0, [1, 2], st,
            Xoshiro(116)
        )
        s.trees[2] = package_tree(SBR.branch(1, 0.5, SBR.leaf(), SBR.leaf()), 0.1)
        s.trees[3] = package_tree(ref3, 0.1)
        branches, leaves = S._soft_depth_counts(s)
        @test branches == [2, 2, 1, 0] && leaves == [1, 2, 3, 2]
        as = range(0.5, 1; length = 802)[2:(end - 1)]
        bs = range(0, 14; length = 1401)[2:end]
        lp = [S._soft_shape_loglik(branches, leaves, a, b) - b^2 / 8 for a in as, b in bs]
        wgt = exp.(lp .- maximum(lp))
        Ea = sum(wgt .* as) / sum(wgt)
        Eb = sum(wgt .* bs') / sum(wgt)
        A = zeros(4, 10_000)
        B = zeros(4, 10_000)
        for c in 1:4, k in 1:10_000
            S._soft_update_shape!(s)
            A[c, k] = s.alpha
            B[c, k] = s.beta
        end
        for (draws, exact) in ((A, Ea), (B, Eb))
            est, se = batch_mean(draws)
            @test se < 0.01
            @test abs(est - exact) < 4.5 * se
        end
        @test s.proposed[:alpha] == s.proposed[:beta] == 400_000
    end

    @testset "bandwidth rate given the bandwidths" begin
        st = settings(; update_rate = true)
        s = S._SoftSampler(
            rand(StableRNG(117), 5, 2), zeros(5), nothing, 0.0, [1, 2], st,
            Xoshiro(118)
        )
        for (t, tau) in zip(s.trees, (0.05, 0.3, 0.12))
            t.tau = tau
        end
        shape, rate = 4.0, 0.1 + 0.47
        draws = [(S._soft_global_update!(s); s.bandwidth_rate) for _ in 1:100_000]
        @test abs(mean(draws) - shape / rate) < 4.5 * sqrt(shape) / rate / sqrt(100_000)
        @test abs(var(draws) - shape / rate^2) < 4.5 * sqrt(2 / 100_000) * 3 * shape / rate^2
    end

    # The count law under a flat likelihood (sigma = 1e6): with q, P~(1)
    # proportional to q/2 and P~(T) to q (1 - q)^(T - 1) for T >= 2.
    function count_law(q, Tmax = 200)
        m = [T == 1 ? q / 2 : q * (1 - q)^(T - 1) for T in 1:Tmax]
        return m ./ sum(m)
    end

    # Successive iterations of the full sampler plus a tree-count move of the
    # given variant; the count, the half-Cauchy scale ratio and the leaves.
    function count_chain(
            st, X, precision, variant, nchains, warm, nsave, seed; y = nothing,
            sigma = nothing
        )
        n = size(X, 1)
        out = Dict(k => zeros(nchains, nsave) for k in (:T1, :T2, :T, :ratio, :mu2, :scale0))
        T0 = st.ntrees
        for c in 1:nchains
            rng = S._chain_rng(UInt64(seed), c)
            s = S._SoftSampler(
                X, zeros(n), nothing, 0.0, collect(1:size(X, 2)), st, rng;
                precision = precision
            )
            s.proposed[:ntrees] = 0
            s.accepted[:ntrees] = 0
            for d in 1:(warm + nsave)
                S._soft_iterate!(s)
                S._soft_ntrees_move!(
                    s; jacobian = variant === :jacobian,
                    unweighted = variant === :unweighted
                )
                if d > warm
                    k = d - warm
                    T = length(s.trees)
                    out[:T1][c, k] = T == 1
                    out[:T2][c, k] = T == 2
                    out[:T][c, k] = T
                    out[:ratio][c, k] = s.sigma_mu < s.sigma_mu_0
                    out[:mu2][c, k] = mean(
                        t.mu[l]^2 for t in s.trees
                            for l in S._soft_leaves(t)
                    ) / s.sigma_mu^2
                    out[:scale0][c, k] = s.sigma_mu_0 * sqrt(T / T0)
                end
            end
        end
        return out
    end

    @testset "tree-count move with a flat likelihood" begin
        q, T0, n = 0.5, 4, 10
        law = count_law(q)
        X = rand(StableRNG(119), n, 2)
        st = settings(; T = T0, sigma = 1.0e6, sigma_mu = 0.5, update_sigma_mu = true, q = q)
        exact = Dict(:T1 => law[1], :T2 => law[2], :T => sum((1:200) .* law), :ratio => 0.5)
        @test isapprox(law[1:5], [1 / 3, 1 / 3, 1 / 6, 1 / 12, 1 / 24]; rtol = 1.0e-12)
        good = count_chain(st, X, Float64[], :exact, 4, 200, 60_000, 120)
        for (k, bound) in ((:T1, 0.01), (:T2, 0.01), (:T, 0.03), (:ratio, 0.01))
            est, se = batch_mean(good[k])
            @test se < bound
            @test abs(est - exact[k]) < 4.5 * se
        end
        # sigma_mu_0 follows sigma_mu_0(T0) sqrt(T0 / T) through the moves.
        @test all(x -> isapprox(x, 0.5; rtol = 1.0e-10), good[:scale0])
        # Negative control: a rescaling Jacobian added to the same move moves
        # the count law far from P~.
        bad = count_chain(st, X, Float64[], :jacobian, 4, 200, 20_000, 120)
        est, se = batch_mean(bad[:T1])
        @test abs(est - exact[:T1]) > 10 * se
        # The entry point: the count of every draw, against P~.
        fit = bart_soft(
            X, randn(StableRNG(121), n); ntrees = T0, update_ntrees = true,
            ntrees_probability = q, update_sigma = false, sigma_hat = 1.0e6, standardize = false,
            sparse = false, nchains = 4, nburn = 200, nsave = 20_000, seed = 122
        )
        @test fit.ntrees_probability == q
        @test fit.ntrees == [length(f) for f in fit.forests]
        @test size(fit.bandwidths, 3) == maximum(fit.ntrees)
        @test all(
            isnan(fit.bandwidths[d, c, t]) == (t > fit.ntrees[d, c])
                for d in 1:100, c in 1:4, t in axes(fit.bandwidths, 3)
        )
        est, se = batch_mean(permutedims(Float64.(fit.ntrees .== 1)))
        @test se < 0.01
        @test abs(est - exact[:T1]) < 4.5 * se
        est, se = batch_mean(permutedims(Float64.(fit.ntrees)))
        @test abs(est - exact[:T]) < 4.5 * se
    end

    @testset "joint (Geweke) check: weights, temperature, learned shape, rate and count" begin
        # Successive-conditional simulator (Geweke 2004): a sweep given y,
        # then y ~ N(f(x), sigma^2 / (kappa omega)) given the state (sigma
        # fixed, so the tempered likelihood is that Gaussian up to a
        # constant). The prior is then the stationary law: the count P~,
        # alpha ~ U(0.5, 1), beta ~ N+(0, 4), lambda ~ Exp(0.1), tau lambda
        # ~ Exp(1), and leaves N(0, sigma_mu(T)^2). beta is fixed here: its
        # prior N+(0, 4) puts mass near 0, where trees drawn from the tree
        # prior are very deep and the simulator, which explores the prior,
        # stalls; its step is checked exactly given the trees above. The
        # temperature 0.15 makes SoftBart 1.0.3's unweighted, untempered
        # ratio (the negative control) far from the chain's likelihood.
        # The harness runs a second time with the bound on the redraw and
        # count-birth proposals set to 3 leaves, where it acts (design note
        # specs/soft-bounded-redraw, test 5); the per-tree leaf-count law is
        # then a functional too, its exact value the Uniform(0.5, 1) mixture
        # over alpha of the prior's leaf law at the fixed beta.
        n, p, T0, q, kappa, sigma, smu0 = 12, 2, 3, 0.4, 0.15, 0.5, 0.6
        X = rand(StableRNG(41), n, p)
        prec = kappa .* (0.25 .+ 3.75 .* rand(StableRNG(42), n))
        law = count_law(q)
        exact = Dict(
            :T1 => law[1], :T => sum((1:200) .* law), :alpha => 0.75,
            :lam => 1 - exp(-1), :taulam => 1.0, :mu2 => 1.0
        )
        @test isapprox(exact[:T], 2.875; rtol = 1.0e-12) && isapprox(exact[:T1], 0.25; rtol = 1.0e-12)
        # P(L = 1), P(L = 2), P(L = 3) of the branching prior q(d) = a (1 + d)^-b
        # (a tree of at most 3 leaves has depth at most 2), and P(L >= 4).
        function small_leaf_law(a, b)
            q0, q1, q2 = a, a * 2.0^-b, a * 3.0^-b
            p1 = 1 - q0
            p2 = q0 * (1 - q1)^2
            p3 = q0 * 2 * q1 * (1 - q1) * (1 - q2)^2
            return [p1, p2, p3, 1 - p1 - p2 - p3]
        end
        # The mixture over alpha ~ U(0.5, 1), by the midpoint rule (the law is a
        # polynomial in alpha; 4000 points give an error far below 1e-6).
        nodes = 0.5 .+ 0.5 .* ((1:4000) .- 0.5) ./ 4000
        mixture = sum(small_leaf_law(a, 2.0) for a in nodes) ./ length(nodes)
        leaf_keys = (:L1, :L2, :L3, :L4)
        for (key, value) in zip(leaf_keys, mixture)
            exact[key] = value
        end
        function geweke(variant; cap = typemax(Int))
            st = settings(;
                T = T0, P = p, sigma = sigma, sigma_mu = smu0, update_alpha = true,
                update_rate = true, q = q, kappa = kappa, cap = cap
            )
            nchains, nsave, thin, warm = 4, 30_000, 2, 300
            out = Dict(k => zeros(nchains, nsave) for k in keys(exact))
            events = 0
            for c in 1:nchains
                rng = S._chain_rng(UInt64(43), c)
                s = S._SoftSampler(
                    X, zeros(n), nothing, 0.0, collect(1:p), st, rng;
                    precision = prec
                )
                s.proposed[:ntrees] = 0
                s.accepted[:ntrees] = 0
                s.y .= sigma ./ sqrt.(prec) .* randn(rng, n)
                for d in 1:(warm + nsave), r in 1:thin
                    S._soft_iterate!(s)
                    S._soft_ntrees_move!(s; unweighted = variant === :unweighted)
                    s.y .= s.total .+ sigma ./ sqrt.(prec) .* randn(rng, n)
                    if d > warm && r == thin
                        k = d - warm
                        T = length(s.trees)
                        out[:T1][c, k] = T == 1
                        out[:T][c, k] = T
                        out[:alpha][c, k] = s.alpha
                        out[:lam][c, k] = s.bandwidth_rate < 10
                        out[:taulam][c, k] = mean(t.tau for t in s.trees) * s.bandwidth_rate
                        out[:mu2][c, k] = mean(
                            t.mu[l]^2 for t in s.trees
                                for l in S._soft_leaves(t)
                        ) / s.sigma_mu^2
                        for (j, key) in enumerate(leaf_keys)
                            out[key][c, k] = count(
                                t -> min(S._soft_nleaves(t), 4) == j,
                                s.trees
                            ) / T
                        end
                    end
                end
                events += sum(values(s.cap_events))
            end
            return out, events
        end
        bounds = (
            (:T1, 0.01), (:T, 0.05), (:alpha, 0.002), (:lam, 0.01), (:taulam, 0.01),
            (:mu2, 0.01), (:L1, 0.01), (:L2, 0.01), (:L3, 0.01), (:L4, 0.01),
        )
        good, events = geweke(:exact)
        @test events == 0
        worst = 0.0
        for (k, bound) in bounds
            est, se = batch_mean(good[k])
            @test se < bound
            @test abs(est - exact[k]) < 4.5 * se
            worst = max(worst, abs(est - exact[k]) / se)
        end
        REFERENCE_MODE.progress && println(
            stderr, "  soft addendum Geweke without the ",
            "bound: worst |z| = ", round(worst; digits = 2)
        )
        # With the bound at 3 leaves, which acts, the same stationary law.
        capped, events = geweke(:exact; cap = 3)
        @test events > 0
        worst = 0.0
        for (k, bound) in bounds
            est, se = batch_mean(capped[k])
            @test se < bound
            @test abs(est - exact[k]) < 4.5 * se
            worst = max(worst, abs(est - exact[k]) / se)
        end
        REFERENCE_MODE.progress && println(
            stderr, "  soft addendum Geweke with the bound ",
            "at 3 leaves: $events events, worst |z| = ", round(worst; digits = 2)
        )
        # Negative control: SoftBart 1.0.3's acceptance (unweighted and
        # untempered) through the same harness is rejected on the count.
        bad, _ = geweke(:unweighted)
        est, se = batch_mean(bad[:T1])
        @test abs(est - exact[:T1]) > 10 * se
    end

    @testset "varying-coefficient model against a single-leaf closed form" begin
        # One tree per ensemble that stays a leaf (alpha tiny): alpha(x) = a,
        # beta(x) = b with a ~ N(0, sa^2), b ~ N(0, sb^2), y ~ N(a + z b,
        # sigma^2 / (kappa w)), sigma fixed: (a, b) is Gaussian in closed form.
        # A zero z, weights and a temperature are included.
        rng = StableRNG(130)
        n = 15
        X = rand(rng, n, 2)
        z = randn(rng, n)
        z[2] = 0.0
        w = 0.3 .+ 2.7 .* rand(rng, n)
        kappa, sigma, sa, sb = 0.7, 0.4, 0.8, 0.5
        y = 0.3 .+ 0.6 .* z .+ sigma .* randn(rng, n)
        p = kappa .* w
        W = hcat(ones(n), z)
        Q = Diagonal([1 / sa^2, 1 / sb^2]) + W' * Diagonal(p) * W / sigma^2
        m = Q \ (W' * (p .* y)) / sigma^2
        V = inv(Q)
        fit = bart_soft_varying(
            X, z, y; ntrees = 1, alpha = 1.0e-12, sparse = false,
            update_bandwidth = false, update_sigma = false, sigma_hat = sigma,
            update_sigma_mu = false, sigma_mu = sa, sigma_mu_slope = sb, standardize = false,
            predictors = :identity, weights = w, temperature = kappa, nchains = 4, nburn = 200,
            nsave = 10_000, seed = 131
        )
        @test all(==(1), fit.intercept.nleaves) && all(==(1), fit.slope.nleaves)
        vc = varying_coefficients(fit, X[1:1, :])
        for j in 1:2
            draws = permutedims(reshape(vc[:, 1, j], fit.nsave, fit.nchains))
            est, se = batch_mean(draws)
            @test se < 0.01
            @test abs(est - m[j]) < 4.5 * se
            est, se = batch_mean((draws .- m[j]) .^ 2)
            @test abs(est - V[j, j]) < 4.5 * se
        end
        # The regression function is alpha + z beta, draw by draw.
        both = predict(fit, X, z; draws = true)
        @test isapprox(
            both[:, :, 3], reshape(vc[:, 1, 1] .+ z[3] .* vc[:, 1, 2], 10_000, 4);
            rtol = 1.0e-12
        )
    end

    @testset "partial-linear model against a single-leaf closed form" begin
        # r(x) = a ~ N(0, smu^2), flat prior on b, y ~ N(a + Z b, sigma^2 /
        # (kappa w)), sigma fixed: (a, b) is Gaussian in closed form. The draw
        # of b is tempered with the forest.
        rng = StableRNG(132)
        n = 18
        X = rand(rng, n, 2)
        Z = randn(rng, n, 2)
        w = 0.3 .+ 2.7 .* rand(rng, n)
        kappa, sigma, smu = 0.5, 0.4, 0.7
        y = 0.2 .+ Z * [1.0, -0.5] .+ sigma .* randn(rng, n)
        p = kappa .* w
        W = hcat(ones(n), Z)
        Q = Diagonal([1 / smu^2, 0.0, 0.0]) + W' * Diagonal(p) * W / sigma^2
        m = Q \ (W' * (p .* y)) / sigma^2
        V = inv(Q)
        fit = bart_soft_partial_linear(
            X, Z, y; ntrees = 1, alpha = 1.0e-12, sparse = false,
            update_bandwidth = false, update_sigma = false, sigma_hat = sigma,
            update_sigma_mu = false, sigma_mu = smu, standardize = false,
            predictors = :identity, weights = w, temperature = kappa, nchains = 4, nburn = 200,
            nsave = 10_000, seed = 133
        )
        for j in 1:2
            draws = permutedims(fit.coefficients[:, :, j])
            est, se = batch_mean(draws)
            @test se < 0.01
            @test abs(est - m[j + 1]) < 4.5 * se
            est, se = batch_mean((draws .- m[j + 1]) .^ 2)
            @test abs(est - V[j + 1, j + 1]) < 4.5 * se
        end
        level = permutedims(predict(fit, X[1:1, :], [0.0 0.0]; draws = true)[:, :, 1])
        est, se = batch_mean(level)
        @test abs(est - m[1]) < 4.5 * se
    end

    @testset "embeddable soft forest" begin
        rng = StableRNG(134)
        X = rand(rng, 60, 3)
        y = sin.(3 .* X[:, 1]) .+ 0.1 .* randn(rng, 60)
        # SoftSampler with the stream of chain c and bart_soft's sparse start
        # runs bart_soft's chain c.
        fit = bart_soft(
            X, y; ntrees = 6, nburn = 40, nsave = 10, nchains = 2, seed = 16,
            update_ntrees = true, update_alpha = true
        )
        s = SoftSampler(
            X, y; ntrees = 6, seed = 16, chain = 2, sparse_start = 21,
            update_ntrees = true, update_alpha = true
        )
        @test sprint(show, s) == "SoftSampler(60 observations, 3 predictors, 6 trees, 0 sweeps)"
        sample!(s, 50)
        @test predict(s, X) == predict(fit, X; draws = true)[end, 2, :]
        @test sigma(s) == fit.sigma[end, 2]
        @test isapprox(fitted(s), predict(s, X); rtol = 1.0e-12)
        @test s.nsweeps == 50
        # Weights and responses between sweeps.
        set_weights!(s, fill(2.0, 60); weight_convention = :sd_multiplier)
        @test s.weight_convention === :sd_multiplier && all(==(0.25), s.state.precision)
        set_weights!(s, fill(3.0, 60))
        @test s.weight_convention === :sd_multiplier && all(==(1 / 9), s.state.precision)
        set_weights!(s, nothing)
        @test s.weight_convention === :none && isempty(s.state.precision)
        set_response!(s, 2 .* y)
        @test s.state.y ≈ (2 .* y .- s.response_offset) ./ s.response_scale
        sample!(s, 3)
        @test all(isfinite, fitted(s))
        @test_throws ArgumentError set_response!(s, y[1:5])
        @test_throws ArgumentError set_weights!(s, fill(-1.0, 60))
        tempered = SoftSampler(X, y; ntrees = 3, temperature = 0.5, seed = 1)
        set_weights!(tempered, nothing)
        @test all(==(0.5), tempered.state.precision)
    end

    @testset "interface, threads and refusals" begin
        rng = StableRNG(135)
        X = rand(rng, 50, 2)
        y = sin.(3 .* X[:, 1]) .+ 0.1 .* randn(rng, 50)
        z = randn(rng, 50)
        Z = randn(rng, 50, 2)
        labels = Int.(y .> 0.5)
        run = (ntrees = 4, nburn = 10, nsave = 6)
        # A chain depends on (seed, chain) only, not on threads or chain count.
        for f in (
                kw -> bart_soft(
                    X, y; run..., update_ntrees = true, update_beta = true,
                    update_bandwidth_rate = true, weights = 1 .+ X[:, 2],
                    temperature = 0.8, kw...
                ),
                kw -> bart_soft_varying(X, z, y; run..., update_ntrees = true, kw...),
                kw -> bart_soft_partial_linear(
                    X, Z, y; run..., weights = 1 .+ X[:, 1],
                    kw...
                ),
            )
            two = f((nchains = 2, seed = 9))
            one = f((nchains = 1, seed = 9))
            @test one.sigma[:, 1] == two.sigma[:, 1]
            again = f((nchains = 2, seed = 9))
            @test again.sigma == two.sigma
        end
        v = bart_soft_varying(X, z, y; run..., seed = 1)
        @test sprint(show, v) == "SoftVaryingFit(6 draws x 1 chain)"
        @test size(varying_coefficients(v, X)) == (6, 50, 2) && length(fitted(v)) == 50
        @test sigma(v) == v.sigma && v.z == z && v.y ≈ y
        pl = bart_soft_partial_linear(X, Z, y; run..., seed = 1)
        @test sprint(show, pl) == "SoftPartialLinearFit(2 linear terms, 6 draws x 1 chain)"
        @test length(fitted(pl)) == 50 && size(pl.coefficients) == (6, 1, 2)
        @test_throws ArgumentError predict(pl, X, Z[:, 1])
        f = bart_soft(
            X, y; run..., update_ntrees = true, update_alpha = true,
            update_beta = true, update_bandwidth_rate = true, seed = 2
        )
        rates = acceptance_rates(f)
        @test all(k -> haskey(rates, k), (:alpha, :beta, :ntrees))
        @test size(f.tree_alpha) == size(f.tree_beta) == size(f.bandwidth_rate) == (6, 1)
        @test all(0.5 .< f.tree_alpha .< 1) && all(f.tree_beta .>= 0)
        # Saved and loaded, binary and JSON; a record of version 8 holds a
        # SoftFit without the new fields and cannot hold the new types.
        for fit in (f, v, pl), format in (:binary, :json)
            io = IOBuffer()
            save_fit(io, fit; format = format)
            back = load_fit(seekstart(io))
            @test typeof(back) == typeof(fit)
            @test isequal(BART._fit_document(back)["fit"], BART._fit_document(fit)["fit"])
        end
        io = IOBuffer()
        save_fit(io, v)
        @test predict(load_fit(seekstart(io)), X, z) == predict(v, X, z)
        plain = bart_soft(X, y; run..., seed = 3)
        document = BART._fit_document(plain)
        @test document["version"] == 16 == BART._FIT_FORMAT_VERSION
        @test first.(BART._FIELDS_ADDED_V9["SoftFit"]) ==
            [
            "tree_alpha", "tree_beta", "bandwidth_rate", "ntrees",
            "ntrees_probability", "temperature", "weights", "weight_convention",
        ]
        old = deepcopy(document)
        old["version"] = 8
        BART._strip_added_fields!(old["fit"], 8)
        eight = BART._fit_from_document(old)
        @test eight.temperature == 1.0 && eight.weights === nothing &&
            eight.weight_convention === :none && eight.ntrees === nothing
        @test predict(eight, X) == predict(plain, X)
        for fit in (v, pl)
            older = deepcopy(BART._fit_document(fit))
            older["version"] = 8
            @test_throws ArgumentError BART._fit_from_document(older)
        end
        # Refusals name the keyword and the value received.
        NIE = BART.NotImplementedError
        @test_throws NIE bart_soft(
            X, labels; outcome = ProbitOutcome(), run...,
            weights = ones(50)
        )
        @test_throws "temperature = 0.5 with ProbitOutcome()" bart_soft(
            X, labels;
            outcome = ProbitOutcome(), run..., temperature = 0.5
        )
        for kw in (
                (update_bandwidth_rate = true, update_bandwidth = false),
                (update_alpha = true, alpha = 0.4), (ntrees_probability = 0.3,),
                (update_ntrees = true, ntrees = 2),
                (update_ntrees = true, ntrees_probability = 1.0), (temperature = 0.0,),
                (temperature = Inf,), (weights = fill(-1.0, 50),), (weights = ones(49),),
                (weight_convention = :frequency,), (update_alpha = 1,),
            )
            @test_throws ArgumentError bart_soft(X, y; run..., kw...)
        end
        @test_throws "alpha (its initial value) must lie in (0.5, 1.0)" bart_soft(
            X, y; run...,
            update_alpha = true, alpha = 0.4
        )
        @test_throws ArgumentError bart_soft_varying(X, zeros(50), y; run...)
        @test_throws ArgumentError bart_soft_varying(X, Z, y; run...)
        @test_throws ArgumentError bart_soft_varying(X, z[1:10], y; run...)
        @test_throws ArgumentError bart_soft_partial_linear(X, hcat(z, 2 .* z), y; run...)
        @test_throws ArgumentError bart_soft_partial_linear(X, fill(NaN, 50), y; run...)
        # A probit fit with the shape and count options is accepted.
        pf = bart_soft(
            X, labels; outcome = ProbitOutcome(), run..., update_ntrees = true,
            update_alpha = true, seed = 4
        )
        @test pf.ntrees !== nothing && all(0 .<= predict(pf, X) .<= 1)
        # The shared summaries refuse the two models with a reason.
        for fit in (v, pl), f in (
                    fit -> partial_dependence(fit, 1),
                    fit -> convergence_diagnostics(fit),
                    fit -> variable_inclusion(fit), fit -> varcount(fit),
                    fit -> acceptance_rates(fit),
                )
            @test_throws ArgumentError f(fit)
        end
    end
end
