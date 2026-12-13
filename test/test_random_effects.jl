# The native additive random effects (milestone M7, part 3): the three
# conditionals against closed forms derived independently, the block's
# stationary distribution against the prior and against a posterior computed
# by quadrature, and the behaviour of `bart_random_effects`.

using LinearAlgebra: Symmetric, diagm, I, det, inv, dot
using Random: Xoshiro

@testset "random effects (M7)" begin
    function rfx_state(; basis, group, G, alpha, xi, s, v = 1.0, shape = 1.0, scale = 1.0)
        st = BART._RandomEffectsState(group, basis, G; working_variance = v, shape, scale)
        st.alpha .= alpha
        st.xi .= xi
        st.s .= s
        return st
    end

    # Gaussian conditioning: x ~ N(0, S), r = Z x + e, e ~ N(0, sigma2 I).
    function conditioned(S, Z, r, sigma2)
        K = Z * S * Z' + sigma2 * I
        return (S * Z' * (K \ r), S - S * Z' * (K \ (Z * S)))
    end

    @testset "conditionals against Gaussian conditioning" begin
        rng = Xoshiro(11)
        for k in 1:3, trial in 1:5
            G = 3
            group = rand(rng, 1:G, 25)
            foreach(g -> push!(group, g), 1:G)
            n = length(group)
            basis = k == 1 ? randn(rng, n, 1) : hcat(ones(n), randn(rng, n, k - 1))
            alpha, xi, s = randn(rng, k), randn(rng, k, G), rand(rng, k) .+ 0.2
            v = 0.5 + rand(rng)
            st = rfx_state(; basis, group, G, alpha, xi, s, v)
            r = randn(rng, n)
            sigma2 = 0.3 + rand(rng)
            for g in 1:G
                rows = findall(==(g), group)
                Z = basis[rows, :] * diagm(alpha)
                want_mean, want_cov = conditioned(diagm(s), Z, r[rows], sigma2)
                mean, cov = BART._rfx_group_conditional(st, r, sigma2, g)
                @test mean ≈ want_mean rtol = 1.0e-10 atol = 1.0e-12
                @test cov ≈ want_cov rtol = 1.0e-10 atol = 1.0e-12
            end
            Z = vcat([basis[i:i, :] .* xi[:, group[i]]' for i in 1:n]...)
            want_mean, want_cov = conditioned(v * Matrix(1.0I, k, k), Z, r, sigma2)
            mean, cov = BART._rfx_working_conditional(st, r, sigma2)
            @test mean ≈ want_mean rtol = 1.0e-10 atol = 1.0e-12
            @test cov ≈ want_cov rtol = 1.0e-10 atol = 1.0e-12
            # With sigma2 = Inf the data drop out.
            mean, cov = BART._rfx_group_conditional(st, r, Inf, 1)
            @test mean == zeros(k) && cov ≈ diagm(s)
        end
    end

    @testset "variance-component conditional" begin
        # log IG(s; shape', scale') minus the log prior and the log likelihood
        # of the group parameters must not depend on s.
        loginvgamma(x, a, b) = a * log(b) - BART.loggamma(a) - (a + 1) * log(x) - b / x
        lognormal0(x, s) = -0.5 * log(2pi * s) - x^2 / (2s)
        xi = [0.3 -1.2 0.7 2.0 -0.1]
        st = rfx_state(;
            basis = ones(5, 1), group = collect(1:5), G = 5, alpha = [1.0],
            xi, s = [1.0], shape = 2.5, scale = 0.75
        )
        shape, scale = BART._rfx_variance_parameters(st, 1)
        @test shape == 2.5 + 5 / 2
        @test scale == 0.75 + sum(abs2, xi) / 2
        gaps = [
            loginvgamma(s, shape, scale) - loginvgamma(s, 2.5, 0.75) -
                sum(lognormal0(x, s) for x in xi) for s in (0.1, 0.5, 1.0, 3.0, 20.0)
        ]
        @test maximum(gaps) - minimum(gaps) < 1.0e-10
    end

    # Batch means of a scalar series: (mean, standard error).
    function batch_mean(x; batches = 50)
        m = length(x) ÷ batches
        b = [sum(view(x, ((j - 1) * m + 1):(j * m))) / m for j in 1:batches]
        mu = sum(b) / batches
        return mu, sqrt(sum(abs2, b .- mu) / (batches - 1) / batches)
    end

    @testset "the block's stationary distribution is the prior without data" begin
        # sigma2 = Inf removes the likelihood: alpha ~ N(0, v), s ~ IG(a, b),
        # xi | s ~ N(0, s). With a = 4, b = 3: E[s] = 1, Var[s] = 1/2.
        rng = Xoshiro(21)
        group = repeat(1:3, 4)
        st = rfx_state(;
            basis = ones(12, 1), group, G = 3, alpha = [1.0], xi = zeros(1, 3),
            s = [1.0], v = 2.0, shape = 4.0, scale = 3.0
        )
        r = randn(rng, 12)
        N = 200_000
        alpha2, s, xi2 = zeros(N), zeros(N), zeros(N)
        for t in 1:N
            BART._rfx_update!(rng, st, r, Inf)
            alpha2[t] = st.alpha[1]^2
            s[t] = st.s[1]
            xi2[t] = st.xi[1, 2]^2
        end
        worst = 0.0
        for (series, want) in ((alpha2, 2.0), (s, 1.0), (xi2, 1.0), (s .^ 2, 1.5))
            mu, se = batch_mean(series)
            @test se < 0.05
            worst = max(worst, abs(mu - want) / se)
        end
        @test worst < 5
        get(ENV, "BART_TEST_PROGRESS", "false") == "true" && println("  random effects, prior: worst |z| = ", round(worst; digits = 2))
    end

    @testset "the block's stationary distribution against quadrature" begin
        # Two groups, random intercepts, fixed sigma2: integrate xi out
        # analytically and (alpha, s) on a grid.
        r = [0.9, 1.4, 0.4, -0.6, -1.1]
        group = [1, 1, 1, 2, 2]
        sigma2 = 0.5
        v, a, b = 1.0, 2.0, 1.0
        alphas = range(-7, 7; length = 1401)
        logs = range(log(1.0e-4), log(200); length = 1200)
        sums = [sum(r[group .== g]) for g in 1:2]
        sizes = [count(==(g), group) for g in 1:2]
        total = 0.0
        m_beta = zeros(2)
        m_beta2 = 0.0
        m_s = 0.0
        for al in alphas, ls in logs
            sv = exp(ls)
            logp = -al^2 / (2v) + (-(a + 1) * ls - b / sv) + ls      # Jacobian of log s
            ebeta = zeros(2)
            vbeta1 = 0.0
            for g in 1:2
                rg = r[group .== g]
                K = sigma2 * Matrix(1.0I, sizes[g], sizes[g]) .+ al^2 * sv
                logp += -0.5 * log(det(K)) - 0.5 * dot(rg, K \ rg)
                d = sigma2 + sizes[g] * al^2 * sv
                ebeta[g] = al^2 * sv * sums[g] / d
                g == 1 && (vbeta1 = al^2 * sv * sigma2 / d)
            end
            w = exp(logp)
            total += w
            m_beta .+= w .* ebeta
            m_beta2 += w * (vbeta1 + ebeta[1]^2)
            m_s += w * sv
        end
        want = (m_beta[1] / total, m_beta[2] / total, m_beta2 / total, m_s / total)
        rng = Xoshiro(31)
        st = rfx_state(;
            basis = ones(5, 1), group, G = 2, alpha = [1.0], xi = zeros(1, 2),
            s = [1.0], v, shape = a, scale = b
        )
        N = 400_000
        beta1, beta2, beta12, s = zeros(N), zeros(N), zeros(N), zeros(N)
        for t in 1:N
            BART._rfx_update!(rng, st, r, sigma2)
            beta1[t] = st.alpha[1] * st.xi[1, 1]
            beta2[t] = st.alpha[1] * st.xi[1, 2]
            beta12[t] = beta1[t]^2
            s[t] = st.s[1]
        end
        worst = 0.0
        for (series, w) in zip((beta1, beta2, beta12, s), want)
            mu, se = batch_mean(series)
            @test se < 0.05
            worst = max(worst, abs(mu - w) / se)
        end
        @test worst < 5
        get(ENV, "BART_TEST_PROGRESS", "false") == "true" &&
            println("  random effects, quadrature: worst |z| = ", round(worst; digits = 2))
    end

    @testset "bart_random_effects" begin
        X = reshape(collect(0.0:0.0125:0.9875), 80, 1)
        g = repeat(["d", "a", "c", "b"], 20)
        effect = Dict("a" => -1.5, "b" => -0.5, "c" => 0.5, "d" => 1.5)
        y = sin.(3 .* vec(X)) .+ [effect[l] for l in g] .+ 0.1 .* cos.(17 .* (1:80))
        fit = bart_random_effects(X, y, g; ntrees = 10, nsave = 300, nburn = 300, seed = 7)
        @test fit.labels == ["a", "b", "c", "d"]
        b = vec(sum(random_effects(fit); dims = 3)) ./ 300
        @test issorted(b)
        @test b[4] - b[1] ≈ 3.0 atol = 0.3
        @test maximum(abs, fitted(fit) .- y) < 0.5
        @test predict(fit, X, g) ≈ fitted(fit)
        again = bart_random_effects(X, y, g; ntrees = 10, nsave = 300, nburn = 300, seed = 7)
        @test random_effects(again) == random_effects(fit) && sigma(again) == sigma(fit)
        unseeded = bart_random_effects(X, y, g; ntrees = 3, nsave = 2, nburn = 0)
        @test unseeded.seed isa UInt64
        # Random slopes on a second basis column.
        w = repeat([-1.0, 1.0], 40)
        slope = Dict("a" => 1.0, "b" => -1.0, "c" => 1.0, "d" => -1.0)
        y2 = vec(X) .+ [slope[l] for l in g] .* w
        fit2 = bart_random_effects(
            X, y2, g; basis = hcat(ones(80), w), ntrees = 10,
            nsave = 300, nburn = 300, seed = 8
        )
        b2 = dropdims(sum(random_effects(fit2); dims = 3); dims = 3) ./ 300
        @test size(b2) == (2, 4)
        @test all(sign.(b2[2, :]) .== [1, -1, 1, -1])
        @test length(predict(fit2, X[1:2, :], ["a", "b"]; basis = [1.0 1.0; 1.0 -1.0])) == 2
        @test all(>(0), fit2.group_variance)
        # What it refuses.
        @test_throws ArgumentError predict(fit, X[1:2, :], ["a", "z"])
        @test_throws ArgumentError predict(fit2, X[1:2, :], ["a", "b"])
        @test_throws ArgumentError bart_random_effects(X, y, fill(1, 80); nsave = 1)
        @test_throws ArgumentError bart_random_effects(X, y, g[1:79]; nsave = 1)
        @test_throws ArgumentError bart_random_effects(X, y, g; basis = ones(79), nsave = 1)
        @test_throws ArgumentError bart_random_effects(X, y, g; rfx_shape = 0, nsave = 1)
        # Observation weights are supported since M11 (test_m11_uniform.jl);
        # prior_only is not.
        @test_throws BART.NotImplementedError bart_random_effects(
            X, y, g; nsave = 1,
            prior_only = true
        )
        @test_throws ArgumentError bart_random_effects(X, y, g; nsave = 1, weights = zeros(80))
        @test_throws BART.NotImplementedError bart_random_effects(
            X, y, g; nsave = 1,
            outcome = ProbitOutcome()
        )
        @test_throws BART.NotImplementedError bart_random_effects(
            X, y, g; nsave = 1,
            float_type = Float32
        )
        @test sprint(show, fit) == "RandomEffectsFit(300 draws, 10 trees, 4 groups, 1 basis column)"
    end
end
