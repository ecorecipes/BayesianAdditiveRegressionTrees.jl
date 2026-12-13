# M3: the default noise-scale estimate (`noise_scale_estimate`) and each of
# its written fallbacks.
#
# The reference for the least-squares estimate is the textbook route: the
# normal equations on a full-rank design with an explicit intercept column,
# solved with the backslash operator of LinearAlgebra, and
# sqrt(RSS / (n - rank)). The package uses a column-pivoted QR of the centred
# and scaled design instead.

using LinearAlgebra: rank

function m3_ols_sigma(X::AbstractMatrix, y::AbstractVector)
    n = size(X, 1)
    design = hcat(ones(n), X)
    coefficients = (design' * design) \ (design' * y)
    residual = y .- design * coefficients
    return sqrt(sum(abs2, residual) / (n - size(design, 2)))
end

m3_sample_sd(y) = sqrt(sum(abs2, y .- sum(y) / length(y)) / (length(y) - 1))

@testset "Noise-scale estimate" begin
    rng = StableRNG(2718)
    n, p = 60, 4
    X = randn(rng, n, p)
    y = 2 .+ X * [1.0, -2.0, 0.5, 0.0] .+ 0.7 .* randn(rng, n)

    @testset "full rank: ordinary least squares" begin
        estimate = noise_scale_estimate(X, y)
        @test estimate.method === :ols
        @test estimate.rank == p + 1
        @test estimate.residual_df == n - p - 1
        @test isapprox(estimate.sigest, m3_ols_sigma(X, y); rtol = 1.0e-10)
        # Invariant to the location and scale of every predictor, and
        # equivariant to those of the response.
        shifted = X .* [3.0 0.001 1.0e6 -2.0] .+ [10.0 -4.0 1.0e9 0.5]
        @test isapprox(noise_scale_estimate(shifted, y).sigest, estimate.sigest; rtol = 1.0e-6)
        @test isapprox(
            noise_scale_estimate(X, 5 .* y .- 100).sigest, 5 * estimate.sigest;
            rtol = 1.0e-10
        )
        # Integer and Float32 input are computed in Float64.
        Xi = round.(Int, 10 .* X)
        @test isapprox(
            noise_scale_estimate(Xi, y).sigest, m3_ols_sigma(Float64.(Xi), y);
            rtol = 1.0e-10
        )
        @test noise_scale_estimate(Float32.(X), Float32.(y)).sigest isa Float64
        # No predictor: the intercept-only fit, whose estimate is the sample
        # standard deviation, reported as least squares.
        none = noise_scale_estimate(zeros(n, 0), y)
        @test none.method === :ols && none.rank == 1 && none.residual_df == n - 1
        @test isapprox(none.sigest, m3_sample_sd(y); rtol = 1.0e-12)
    end

    @testset "rank deficient with residual degrees of freedom: least squares on the rank" begin
        # A constant column, a duplicated column and an exact linear
        # combination add nothing to the column space.
        deficient = hcat(X, fill(3.0, n), X[:, 1], X[:, 2] .- 2 .* X[:, 3])
        @test rank(hcat(ones(n), deficient)) == p + 1
        estimate = noise_scale_estimate(deficient, y)
        @test estimate.method === :ols
        @test estimate.rank == p + 1
        @test estimate.residual_df == n - p - 1
        @test isapprox(estimate.sigest, m3_ols_sigma(X, y); rtol = 1.0e-9)
        # Only constant columns: the intercept-only fit.
        constant = noise_scale_estimate(fill(2.0, n, 3), y)
        @test constant.method === :ols && constant.rank == 1
        @test isapprox(constant.sigest, m3_sample_sd(y); rtol = 1.0e-12)
    end

    @testset "no residual degrees of freedom: sample standard deviation" begin
        for columns in (9, 10, 11, 40)       # p = n - 1, n, n + 1 and p >> n
            wide_X = randn(StableRNG(columns), 10, columns)
            wide_y = randn(StableRNG(columns + 1), 10)
            estimate = noise_scale_estimate(wide_X, wide_y)
            @test estimate.method === :sample_sd_no_residual_df
            @test estimate.residual_df <= 0
            @test estimate.rank == 10
            @test isapprox(estimate.sigest, m3_sample_sd(wide_y); rtol = 1.0e-12)
        end
        # p = n - 2 leaves one degree of freedom and is still least squares.
        wide_X = randn(StableRNG(1), 10, 8)
        wide_y = randn(StableRNG(2), 10)
        estimate = noise_scale_estimate(wide_X, wide_y)
        @test estimate.method === :ols && estimate.residual_df == 1
        @test isapprox(estimate.sigest, m3_ols_sigma(wide_X, wide_y); rtol = 1.0e-8)
        # Two observations and one predictor: a perfect fit by counting.
        two = noise_scale_estimate(reshape([0.0, 1.0], 2, 1), [1.0, 4.0])
        @test two.method === :sample_sd_no_residual_df
        @test isapprox(two.sigest, m3_sample_sd([1.0, 4.0]); rtol = 1.0e-12)
    end

    @testset "zero residual: sample standard deviation" begin
        exact = 1 .+ X * [2.0, 0.0, -1.0, 0.25]
        estimate = noise_scale_estimate(X, exact)
        @test estimate.method === :sample_sd_zero_residual
        @test estimate.residual_df == n - p - 1
        @test isapprox(estimate.sigest, m3_sample_sd(exact); rtol = 1.0e-12)
        # A residual that is small but real is kept.
        nearly = exact .+ 1.0e-5 .* randn(StableRNG(3), n)
        small = noise_scale_estimate(X, nearly)
        @test small.method === :ols
        @test isapprox(small.sigest, m3_ols_sigma(X, nearly); rtol = 1.0e-5)
    end

    @testset "no estimate, and invalid input" begin
        @test_throws ArgumentError noise_scale_estimate(X, fill(4.0, n))
        @test_throws ArgumentError noise_scale_estimate(reshape([1.0], 1, 1), [2.0])
        @test_throws ArgumentError noise_scale_estimate(X, y[1:(end - 1)])
        @test_throws ArgumentError noise_scale_estimate(X[:, 1], y)
        @test_throws ArgumentError noise_scale_estimate(zeros(0, 2), Float64[])
        @test_throws ArgumentError noise_scale_estimate([X[1:(end - 1), :]; NaN 0 0 0], y)
        @test_throws ArgumentError noise_scale_estimate(X, [y[1:(end - 1)]; Inf])
        message = try
            noise_scale_estimate(X, fill(4.0, n))
        catch err
            err.msg
        end
        @test occursin("constant response", message) && occursin("sigest", message)
        # Extreme magnitudes do not overflow.
        huge = noise_scale_estimate(1.0e150 .* X, 1.0e150 .* y)
        @test huge.method === :ols
        @test isapprox(huge.sigest, 1.0e150 * m3_ols_sigma(X, y); rtol = 1.0e-8)
    end

    @testset "the estimate reaches the model" begin
        estimate = noise_scale_estimate(X, y)
        sampler = BARTSampler(X, y; ntrees = 3, seed = 1)
        @test sampler.sigest == estimate.sigest
        @test sampler.sigest_method === :ols
        @test sampler.model.sigest_transformed ≈ estimate.sigest / (maximum(y) - minimum(y))
        @test sampler.model.lambda ==
            calibrate_lambda(sampler.model.sigest_transformed, 3.0, 0.9)
        # The same model as supplying the number.
        supplied = BARTSampler(X, y; ntrees = 3, seed = 1, sigest = estimate.sigest)
        @test supplied.sigest_method === :supplied
        @test model_fingerprint(supplied.model) == model_fingerprint(sampler.model)
        # The fallbacks reach it too.
        exact = 1 .+ X * [2.0, 0.0, -1.0, 0.25]
        @test BARTSampler(X, exact; ntrees = 3).sigest_method === :sample_sd_zero_residual
        wide = BARTSampler(randn(StableRNG(5), 6, 9), randn(StableRNG(6), 6); ntrees = 3)
        @test wide.sigest_method === :sample_sd_no_residual_df
        # The strict path is unchanged: a configuration from prepared data
        # still requires a supplied scale.
        @test_throws ArgumentError gaussian_model_config(BARTData(X, y))
    end
end
