# M8: categorical outcomes (src/multinomial.jl).
#
# - The factorization that makes independent fits exact for the sequential
#   construction: the multinomial log likelihood with the conditional
#   probabilities equals the sum of the binary log likelihoods on the nested
#   sets, for arbitrary probabilities (to rounding).
# - Exactness of the whole: on a tiny problem with three categories and one
#   tree per model, the posterior of the components is a product, so the
#   posterior mean of every class probability is a product of exact
#   component means (m8_binary_reference.jl). The fit's means are compared
#   at three probes, for probit and for logit, within 5 batch-means standard
#   errors with a bound on each.
# - Combination of draws (sequential products and softmax) against the
#   component fits, offsets, labels matched by value, seeds, refusals.

using StableRNGs: StableRNG

function m8m_batch(x::AbstractVector, nbatches::Int)
    len = length(x) ÷ nbatches
    means = [sum(view(x, ((b - 1) * len + 1):(b * len))) / len for b in 1:nbatches]
    m = sum(means) / nbatches
    se = sqrt(sum(abs2, means .- m) / (nbatches - 1) / nbatches)
    return m, se
end

@testset "Multinomial outcomes" begin
    @testset "sequential likelihood factorizes into binary likelihoods" begin
        rng = StableRNG(81)
        n, K = 50, 4
        y = rand(rng, 1:K, n)
        p = rand(rng, n, K - 1)
        multinomial = 0.0
        for i in 1:n
            remaining = 1.0
            for j in 1:(K - 1)
                if y[i] == j
                    multinomial += log(remaining * p[i, j])
                    break
                end
                remaining *= 1 - p[i, j]
            end
            y[i] == K && (multinomial += log(remaining))
        end
        binary = 0.0
        for j in 1:(K - 1), i in 1:n
            y[i] >= j || continue
            binary += y[i] == j ? log(p[i, j]) : log(1 - p[i, j])
        end
        @test isapprox(multinomial, binary; rtol = 1.0e-13)
    end

    X15 = reshape(repeat([0.0, 1.0, 2.0, 3.0, 4.0]; inner = 3), 15, 1)
    y15 = [1, 1, 2, 1, 2, 2, 2, 3, 2, 3, 3, 2, 3, 3, 1]
    probes = reshape([0.2, 2.0, 3.7], 3, 1)

    @testset "exact class probabilities: $link" for link in (:probit, :logit)
        k, alpha, beta = 1.0, 0.95, 1.0
        nsave = 120_000
        fit = bart_multinomial(
            X15, y15; link = link, ntrees = 1, k = k, alpha = alpha,
            beta = beta, nburn = 1_000, nsave = nsave, seed = 11
        )
        cuts = fit.fits[1].data.cutpoints
        cdf = link === :probit ? BinaryReference.normal_cdf : BinaryReference.logistic_cdf
        tau2 = link === :probit ? (3 / k)^2 : (6 / k)^2
        component = map(1:2) do j
            members = fit.rows[j]
            Xj = X15[members, :]
            labels = [y15[i] == j for i in members]
            offset = fit.fits[j].model.offset
            # The default offset is F^-1 of the proportion of ones in S_j.
            quantile = link === :probit ? BART._normal_quantile : BART._logistic_quantile
            @test offset ≈ quantile(count(labels) / length(labels))
            support = TreeReference.Support(Xj, cuts, alpha, beta, nothing, 1, ones(1))
            BinaryReference.posterior(
                support, labels, offset, tau2, probes; cdf = cdf,
                nodes = 40
            ).probe_mean
        end
        p1, p2 = component
        exact = hcat(p1, p2 .* (1 .- p1), (1 .- p1) .* (1 .- p2))
        draws = predict(fit, probes; draws = true)
        @test size(draws) == (nsave, 1, 3, 3)
        @test all(x -> isapprox(x, 1; atol = 1.0e-12), sum(draws; dims = 4))
        worst = 0.0
        for i in 1:3, j in 1:3
            m, se = m8m_batch(vec(draws[:, 1, i, j]), 60)
            @test 0 < se < 0.01
            z = abs(m - exact[i, j]) / se
            worst = max(worst, z)
            @test z <= 5
        end
        @test predict(fit, probes) ≈ dropdims(sum(draws; dims = (1, 2)); dims = (1, 2)) ./ nsave
        REFERENCE_MODE.progress && println(
            stderr, "  multinomial exact, ", link,
            ": worst |z| ", round(worst; digits = 2)
        )
    end

    @testset "combination, labels, offsets, seeds" begin
        X = reshape(collect(0.0:0.05:2.95), 60, 1)
        codes = [x < 1 ? 1 : x < 2 ? 2 : 3 for x in vec(X)]
        common = (ntrees = 5, nburn = 20, nsave = 15, nchains = 2, seed = 5)
        sequential = bart_multinomial(X, codes; common...)
        @test sequential.construction === :sequential && sequential.link === :probit
        @test length(sequential.fits) == 2
        @test sequential.rows[1] == 1:60 && sequential.rows[2] == findall(>=(2), codes)
        @test all(f -> f.model isa ProbitModelConfig, sequential.fits)
        # Every model uses the grid of all rows.
        @test sequential.fits[2].data.cutpoints == sequential.fits[1].data.cutpoints
        Xn = X[1:7:end, :]
        draws = predict(sequential, Xn; draws = true)
        p = [BART._normal_cdf.(predict_latent(f, Xn; draws = true)) for f in sequential.fits]
        @test draws[:, :, :, 1] ≈ p[1]
        @test draws[:, :, :, 2] ≈ p[2] .* (1 .- p[1])
        @test draws[:, :, :, 3] ≈ (1 .- p[1]) .* (1 .- p[2])
        # One against the rest: K models on all rows, softmax of the latents.
        rest = bart_multinomial(X, codes; construction = :one_vs_rest, link = :logit, common...)
        @test length(rest.fits) == 3 && all(r -> r == 1:60, rest.rows)
        @test all(f -> f.model isa LogitModelConfig, rest.fits)
        latent = [predict_latent(f, Xn; draws = true) for f in rest.fits]
        total = exp.(latent[1]) .+ exp.(latent[2]) .+ exp.(latent[3])
        softmax = predict(rest, Xn; draws = true)
        for j in 1:3
            @test softmax[:, :, :, j] ≈ exp.(latent[j]) ./ total
            @test rest.fits[j].model.offset ≈ BART._logistic_quantile(count(==(j), codes) / 60)
        end
        # Labels are matched by value: any sorted labels give the same fit.
        shifted = bart_multinomial(X, codes .- 1; common...)
        named = bart_multinomial(X, ["c$(c)" for c in codes]; common...)
        @test shifted.categories == [0, 1, 2] && named.categories == ["c1", "c2", "c3"]
        @test predict(shifted, Xn) == predict(sequential, Xn) == predict(named, Xn)
        # Supplied offsets; the seed reproduces the fit; components differ.
        supplied = bart_multinomial(X, codes; offsets = [0.1, -0.2], common...)
        @test [f.model.offset for f in supplied.fits] == [0.1, -0.2]
        @test predict(bart_multinomial(X, codes; common...), Xn) == predict(sequential, Xn)
        @test sequential.fits[1].transition.seed != sequential.fits[2].transition.seed
        summary = class_probabilities(sequential, Xn)
        @test size(summary.probability) == (size(Xn, 1), 3)
        @test all(summary.lower .<= summary.probability .<= summary.upper)
        @test occursin("MultinomialFit(sequential", sprint(show, sequential))
        # Refusals.
        @test_throws "at least two distinct labels" bart_multinomial(X, ones(Int, 60); common...)
        @test_throws "construction must be one of" bart_multinomial(
            X, codes;
            construction = :softmax, common...
        )
        @test_throws "link must be one of" bart_multinomial(X, codes; link = :cloglog, common...)
        @test_throws "offsets must have one entry per model" bart_multinomial(
            X, codes;
            offsets = [0.0, 0.0, 0.0], common...
        )
        @test_throws "tau_numerator belongs to the logit link" bart_multinomial(
            X, codes;
            tau_numerator = 3.0, common...
        )
        @test_throws "retain must keep :trees" bart_multinomial(
            X, codes; retain = :fitted,
            common...
        )
        @test_throws "not an option of bart_multinomial" bart_multinomial(
            X, codes;
            outcome = ProbitOutcome(), common...
        )
        @test_throws "one row per label" bart_multinomial(X[1:10, :], codes; common...)
    end
end
