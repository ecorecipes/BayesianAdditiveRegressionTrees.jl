# Posterior predictive draws of the categorical fits (gap 19 of the superset
# audit): `posterior_predictive` for `CloglogFit` and `MultinomialFit`.
#
# - Exact: the draws equal an independent inversion of the class
#   probabilities by the same uniforms, taken in the storage order of the
#   result; reproducible by `rng`; labels from the fit.
# - Statistical: over many predictive draws, the count of each category at
#   each row equals the sum over draws of its probability, within 5 standard
#   errors (the count is a sum of independent Bernoulli variables given the
#   probabilities), with a bound on each standard error.

using Random: Xoshiro

function _invert_categories(probabilities, labels, rng)
    nsave, nchains, nrows, K = size(probabilities)
    # Scalar draws (a vector `rand(rng, n)` of Xoshiro uses a bulk stream).
    u = [rand(rng) for _ in 1:(nsave * nchains * nrows)]
    out = similar(labels, nsave, nchains, nrows)
    for (index, I) in enumerate(CartesianIndices((nsave, nchains, nrows)))
        d, c, i = Tuple(I)
        cumulative = cumsum([probabilities[d, c, i, k] for k in 1:K])
        k = findfirst(>(u[index]), cumulative)
        out[d, c, i] = labels[k === nothing ? K : k]
    end
    return out
end

function _check_category_frequencies(fit, X, labels; repeats)
    probabilities = predict(fit, X; draws = true)
    nsave, nchains, nrows, K = size(probabilities)
    rng = Xoshiro(20261130)
    counts = zeros(nrows, K)
    for _ in 1:repeats
        draws = posterior_predictive(fit, X; rng = rng)
        for I in CartesianIndices(draws)
            counts[I[3], findfirst(==(draws[I]), labels)] += 1
        end
    end
    total = repeats * nsave * nchains
    worst = 0.0
    for i in 1:nrows, k in 1:K
        p = vec(probabilities[:, :, i, k])
        expected = repeats * sum(p)
        se = sqrt(repeats * sum(p .* (1 .- p)))
        # Informative: the frequency's standard error is below 0.01.
        @test se / total < 0.01
        se > 0 || (@test counts[i, k] == expected; continue)
        z = (counts[i, k] - expected) / se
        worst = max(worst, abs(z))
        @test abs(z) < 5
    end
    return worst
end

@testset "categorical posterior predictive" begin
    @testset "CloglogFit" begin
        X = reshape(collect(0.01:0.02:0.99), 50, 1)
        y = [x < 0.3 ? 0 : x < 0.7 ? 1 : 2 for x in vec(X)]
        fit = bart_cloglog(X, y; ntrees = 5, nsave = 40, nburn = 40, nchains = 2, seed = 3)
        Xnew = [0.1; 0.5; 0.9;;]
        draws = posterior_predictive(fit, Xnew; rng = Xoshiro(7))
        @test size(draws) == (40, 2, 3)
        @test eltype(draws) == Int
        @test all(in(fit.labels), draws)
        @test draws == posterior_predictive(fit, Xnew; rng = Xoshiro(7))
        @test draws == _invert_categories(
            predict(fit, Xnew; draws = true), fit.labels,
            Xoshiro(7)
        )
        worst = _check_category_frequencies(fit, Xnew, fit.labels; repeats = 250)
        get(ENV, "BART_TEST_PROGRESS", "false") == "true" &&
            println(stderr, "  cloglog predictive worst |z| = ", worst)
    end

    @testset "MultinomialFit" begin
        X = reshape(collect(0.0:0.05:2.95), 60, 1)
        y = [x < 1 ? "a" : x < 2 ? "b" : "c" for x in vec(X)]
        Xnew = X[[5, 30, 55], :]
        for construction in (:sequential, :one_vs_rest)
            fit = bart_multinomial(
                X, y; construction = construction, ntrees = 10,
                nburn = 50, nsave = 40, seed = 4
            )
            draws = posterior_predictive(fit, Xnew; rng = Xoshiro(9))
            @test size(draws) == (40, 1, 3)
            @test eltype(draws) == String
            @test all(in(fit.categories), draws)
            @test draws == posterior_predictive(fit, Xnew; rng = Xoshiro(9))
            @test draws == _invert_categories(
                predict(fit, Xnew; draws = true),
                fit.categories, Xoshiro(9)
            )
            worst = _check_category_frequencies(fit, Xnew, fit.categories; repeats = 250)
            get(ENV, "BART_TEST_PROGRESS", "false") == "true" &&
                println(stderr, "  multinomial ($construction) predictive worst |z| = ", worst)
        end
    end
end
