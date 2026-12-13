# M3: prediction from retained trees, posterior predictive draws, intervals
# and the back-transformation to original response units.
#
# The reference for a prediction is built without the retained trees and
# without bins: the state of a `BARTSampler` advanced to the same point of
# the same stream, each new row routed through each of its trees on the raw
# predictor values with the literal rule `x <= c` (`leaf_node_reference`),
# the leaf values added in tree order and mapped by `c_y + s_y * f`.

# The ensemble at raw rows, on the transformed scale, by reference routing.
function m3_reference_prediction(sampler::BARTSampler{T}, Xnew::AbstractMatrix) where {T}
    f = zeros(T, size(Xnew, 1))
    for state in sampler.trees
        tree = state.tree
        for i in axes(Xnew, 1)
            f[i] += tree.value[leaf_node_reference(tree, sampler.data, Xnew[i, :])]
        end
    end
    return f
end

@testset "Prediction" begin
    rng = StableRNG(404)
    n, p = 80, 4
    X = hcat(rand(rng, n), round.(rand(rng, n); digits = 1), rand(rng, n), fill(1.0, n))
    # A response far from zero with a range far from one, so that a missing
    # or doubled back-transformation cannot go unnoticed.
    y = 1000 .+ 40 .* X[:, 1] .- 25 .* (X[:, 2] .> 0.4) .+ 3 .* randn(rng, n)
    common = (ntrees = 15, nburn = 60, nsave = 25, nthin = 2, nchains = 2, seed = 12)
    fit = bart(X, y; common...)
    data = fit.data
    offset, scale = data.transform.offset, data.transform.scale
    @test scale == maximum(y) - minimum(y)
    @test offset == (maximum(y) + minimum(y)) / 2

    # New rows: training rows, values exactly on cutpoints (which go left),
    # values just above them, values far outside the training range on both
    # sides, and a different value of the constant predictor.
    cut1 = data.cutpoints[1][[1, 17, end]]
    cut2 = data.cutpoints[2][[1, 3, end]]
    Xnew = vcat(
        X[1:5, :],
        hcat(cut1, cut2, data.cutpoints[3][[2, 9, 30]], fill(1.0, 3)),
        hcat(nextfloat.(cut1), nextfloat.(cut2), fill(0.5, 3), fill(1.0, 3)),
        [-1.0e6 -1.0e6 -1.0e6 -1.0e6; 1.0e6 1.0e6 1.0e6 1.0e6; -1.0e300 1.0e300 0.5 7.0],
        [minimum(X[:, 1]) maximum(X[:, 2]) minimum(X[:, 3]) 1.0]
    )
    nnew = size(Xnew, 1)

    @testset "draws against reference routing, in original units" begin
        draws = predict(fit, Xnew; draws = true)
        @test size(draws) == (25, 2, nnew)
        @test eltype(draws) == Float64
        for chain in 1:2
            sampler = BARTSampler(X, y; ntrees = 15, seed = 12, chain = chain)
            sample!(sampler, 60)
            for s in 1:25
                sample!(sampler, 2)
                f = m3_reference_prediction(sampler, Xnew)
                @test draws[s, chain, :] == offset .+ scale .* f
                @test fit.sigma[s, chain] == scale * sqrt(sampler.sigma2)
            end
        end
        # Equality with a cutpoint goes left: a row exactly on cutpoints is
        # predicted like the row just below them, at every draw.
        below = hcat(
            prevfloat.(cut1), prevfloat.(cut2), data.cutpoints[3][[2, 9, 30]],
            fill(1.0, 3)
        )
        @test predict(fit, Xnew[6:8, :]; draws = true) == predict(fit, below; draws = true)
        # And the bins say so: on the cutpoint and just below it share a bin,
        # just above it is the next one.
        @test bin_predictors(data, Xnew[6:8, :])[:, 1:2] == bin_predictors(data, below)[:, 1:2]
        @test bin_predictors(data, Xnew[9:11, :])[:, 1:2] ==
            bin_predictors(data, below)[:, 1:2] .+ 0x01
        # Outside the training range nothing is clamped or extrapolated: the
        # prediction is that of the extreme leaf, and it does not change
        # further out.
        far = predict(fit, [-1.0e6 -1.0e6 -1.0e6 -1.0e6; 1.0e6 1.0e6 1.0e6 1.0e6]; draws = true)
        farther = predict(fit, [-1.0e12 -1.0e12 -1.0e12 0.0; 1.0e12 1.0e12 1.0e12 2.0]; draws = true)
        @test far == farther
        @test all(isfinite, draws)
        # Predictions stay in the scale of the response.
        @test all(minimum(y) - scale .< draws .< maximum(y) + scale)
    end

    @testset "posterior mean, in-place and chunked forms" begin
        draws = predict(fit, Xnew; draws = true)
        mean_function = predict(fit, Xnew)
        @test size(mean_function) == (nnew,)
        @test isapprox(mean_function, vec(sum(draws; dims = (1, 2))) ./ 50; rtol = 1.0e-12)
        @test predict(fit, X) ≈ fitted(fit)
        @test predict(fit) == fitted(fit)
        for chunk_size in (1, 3, nnew, 10_000)
            @test predict(fit, Xnew; chunk_size = chunk_size) == mean_function
            @test predict(fit, Xnew; draws = true, chunk_size = chunk_size) == draws
        end
        dest = fill(NaN, nnew)
        @test predict!(dest, fit, Xnew) === dest
        @test dest == mean_function
        dest3 = fill(NaN, 25, 2, nnew)
        @test predict!(dest3, fit, Xnew; chunk_size = 4) === dest3
        @test dest3 == draws
        @test (@inferred predict!(dest, fit, Xnew)) === dest
        # A view and an integer matrix are accepted like training predictors.
        @test predict(fit, view(Xnew, 2:4, :)) == mean_function[2:4]
        @test predict(fit, [0 0 0 1; 1 1 1 1]) == predict(fit, [0.0 0.0 0.0 1.0; 1.0 1.0 1.0 1.0])
        @test size(predict(fit, zeros(0, p))) == (0,)
        @test size(predict(fit, zeros(0, p); draws = true)) == (25, 2, 0)

        @test_throws ArgumentError predict(fit, Xnew[:, 1:3])
        @test_throws ArgumentError predict(fit, Xnew[:, 1])
        @test_throws ArgumentError predict(fit, [NaN 0.0 0.0 0.0])
        @test_throws ArgumentError predict(fit, Xnew; chunk_size = 0)
        @test_throws ArgumentError predict!(zeros(nnew + 1), fit, Xnew)
        @test_throws ArgumentError predict!(zeros(25, 2, nnew + 1), fit, Xnew)
        @test_throws ArgumentError predict!(zeros(2, nnew), fit, Xnew)
    end

    @testset "posterior predictive draws" begin
        draws = predict(fit, Xnew; draws = true)
        outcomes = posterior_predictive(fit, Xnew; rng = Xoshiro(3))
        @test size(outcomes) == size(draws)
        @test outcomes == posterior_predictive(fit, Xnew; rng = Xoshiro(3))
        @test outcomes == posterior_predictive(fit, Xnew; rng = Xoshiro(3), chunk_size = 2)
        @test outcomes != posterior_predictive(fit, Xnew; rng = Xoshiro(4))
        @test posterior_predictive(fit, Xnew) != posterior_predictive(fit, Xnew)   # unseeded
        # y = c + s (f + sqrt(v) z) = f_original + sigma_original z, with the
        # variates taken in storage order.
        # (scalar draws: the array form of `randn` consumes the stream
        # differently).
        z = similar(draws)
        z_rng = Xoshiro(3)
        for index in eachindex(z)
            z[index] = randn(z_rng)
        end
        @test outcomes == draws .+ fit.sigma .* z
        dest = similar(draws)
        @test posterior_predictive!(dest, fit, Xnew; rng = Xoshiro(3)) === dest
        @test dest == outcomes
        @test_throws ArgumentError posterior_predictive!(zeros(nnew), fit, Xnew)
        @test_throws ArgumentError posterior_predictive!(zeros(25, 2, 1), fit, Xnew)
        # The noise has the standard deviation of the sigma draw: standardized
        # by it, the added noise has unit variance.
        many = posterior_predictive(fit, repeat(X, 20); rng = Xoshiro(5))
        standardized = (many .- predict(fit, repeat(X, 20); draws = true)) ./ fit.sigma
        moments = m3_moments(vec(standardized))
        @test abs(moments.mean) <= 4.5 * moments.mean_se
        @test abs(moments.variance - 1) <= 4.5 * moments.variance_se
    end

    @testset "credible and predictive intervals" begin
        draws = predict(fit, Xnew; draws = true)
        for level in (0.5, 0.9, 0.95)
            interval = credible_interval(fit, Xnew; level = level)
            @test keys(interval) == (:lower, :upper)
            for i in 1:nnew
                pooled = vec(draws[:, :, i])
                @test isapprox(
                    interval.lower[i], m3_quantile(pooled, (1 - level) / 2);
                    rtol = 1.0e-13
                )
                @test isapprox(
                    interval.upper[i], m3_quantile(pooled, (1 + level) / 2);
                    rtol = 1.0e-13
                )
            end
            @test credible_interval(fit, Xnew; level = level, chunk_size = 3) == interval
        end
        @test credible_interval(fit, Xnew) == credible_interval(fit, Xnew; level = 0.95)
        narrow = credible_interval(fit, Xnew; level = 0.5)
        wide = credible_interval(fit, Xnew; level = 0.95)
        @test all(wide.lower .<= narrow.lower .<= narrow.upper .<= wide.upper)

        # The predictive interval is the same quantile rule applied to
        # outcome draws, one noise variate per retained draw, row by row.
        predictive = predictive_interval(fit, Xnew; level = 0.9, rng = Xoshiro(8))
        noise_rng = Xoshiro(8)
        for i in 1:nnew
            pooled = vec(draws[:, :, i]) .+ vec(fit.sigma) .* [randn(noise_rng) for _ in 1:50]
            @test isapprox(predictive.lower[i], m3_quantile(pooled, 0.05); rtol = 1.0e-13)
            @test isapprox(predictive.upper[i], m3_quantile(pooled, 0.95); rtol = 1.0e-13)
        end
        @test predictive == predictive_interval(fit, Xnew; level = 0.9, rng = Xoshiro(8))
        credible = credible_interval(fit, Xnew; level = 0.9)
        # Wider than the credible interval on average. (Not necessarily at
        # every row: with 50 draws the endpoints carry Monte Carlo error.)
        @test sum(predictive.upper .- predictive.lower) > sum(credible.upper .- credible.lower)

        for level in (0, 1, -0.1, 1.5, NaN, "0.9")
            @test_throws ArgumentError credible_interval(fit, Xnew; level = level)
            @test_throws ArgumentError predictive_interval(fit, Xnew; level = level)
        end
        @test_throws ArgumentError credible_interval(fit, Xnew[:, 1:2])
    end

    @testset "Float32" begin
        fit32 = bart(X, y; common..., float_type = Float32)
        # A value that is not finite as Float32 is rejected, as in training.
        @test_throws ArgumentError predict(fit32, Xnew)
        Xnew = Xnew[[1:13; 15:nnew], :]
        draws = predict(fit32, Xnew; draws = true)
        @test eltype(draws) == Float32 && eltype(predict(fit32, Xnew)) == Float32
        @test eltype(sigma(fit32)) == Float32
        @test eltype(posterior_predictive(fit32, Xnew; rng = Xoshiro(1))) == Float32
        @test eltype(credible_interval(fit32, Xnew).lower) == Float32
        sampler = BARTSampler(X, y; ntrees = 15, seed = 12, chain = 2, float_type = Float32)
        sample!(sampler, 62)
        transform = sampler.data.transform
        @test draws[1, 2, :] ==
            transform.offset .+ transform.scale .* m3_reference_prediction(sampler, Xnew)
        # The two precisions fit the same model to rounding of the data.
        @test isapprox(Float64.(predict(fit32, Xnew)), predict(fit, Xnew); atol = 0.5 * scale)
        @test Xnew[14, 1] == minimum(X[:, 1])     # the row with -1e300 is gone
    end

    @testset "sigma" begin
        draws = sigma(fit)
        @test size(draws) == (25, 2)
        @test draws == fit.sigma && draws !== fit.sigma
        @test all(>(0), draws)
        # Of the order of the simulated noise (3), not of the transformed
        # scale (3 / range).
        @test 1.0 < sum(draws) / length(draws) < 10.0
    end
end
