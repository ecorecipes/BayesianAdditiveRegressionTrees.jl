# Layer T3 (conditional simulation): draws of the leaf value and of the noise
# variance against their analytic distributions.
#
# Every comparison is `abs(estimate - truth) <= M1_Z * mcse`, with the Monte
# Carlo standard error computed from the same draws. The seeds are fixed
# (StableRNGs), so the suite is deterministic; the threshold of 4.5 standard
# errors is what an honest sampler passes for essentially any seed (a
# two-sided normal tail of 7e-6 per comparison, about 200 comparisons), so a
# failure after a code change is a defect and not bad luck. Seeds were not
# selected to pass.

using Random: Xoshiro
using SpecialFunctions: erf, gamma_inc
using StableRNGs: StableRNG

const M1_Z = 4.5

m1_mean(x) = sum(x) / length(x)

# Sample mean and variance with their standard errors. The standard error of
# the variance uses the sample fourth central moment, so it assumes nothing
# about the distribution being tested.
function m1_moments(x::AbstractVector{<:Real})
    n = length(x)
    mean = m1_mean(x)
    centered = x .- mean
    variance = sum(abs2, centered) / (n - 1)
    fourth = sum(d -> d^4, centered) / n
    return (
        mean = mean, mean_se = sqrt(variance / n),
        variance = variance, variance_se = sqrt(max(fourth - variance^2, 0.0) / n),
    )
end

# Fraction of draws at or below `threshold`, with its binomial standard error.
function m1_fraction_below(x::AbstractVector{<:Real}, threshold::Real)
    n = length(x)
    fraction = count(<=(threshold), x) / n
    return fraction, sqrt(fraction * (1 - fraction) / n)
end

m1_normal_cdf(z) = (1 + erf(z / sqrt(2))) / 2

@testset "Conditional draws" begin
    ndraws = 200_000

    @testset "leaf value: analytic mean, variance and distribution function" begin
        cases = [
            # (residuals, v, tau2)
            ([0.75], 1.0, 0.25),
            ([1.0, 2.0, -0.5], 0.7, 0.2),
            ([0.3, 0.3, 0.3, 0.3], 0.01, 0.5),
            (0.2 .+ 0.05 .* randn(StableRNG(1), 150), 0.0025, 0.25 / (4 * 200)),
            (Float64[], 0.3, 0.04),   # empty leaf: the prior N(0, tau2)
        ]
        for (index, (r, v, tau2)) in enumerate(cases)
            stats = leaf_sufficient_stats(r)
            conditional = leaf_conditional(stats, v, tau2)
            rng = StableRNG(1000 + index)
            draws = [draw_leaf_mean(rng, stats, v, tau2) for _ in 1:ndraws]
            moments = m1_moments(draws)
            @test abs(moments.mean - conditional.mean) <= M1_Z * moments.mean_se
            @test abs(moments.variance - conditional.variance) <= M1_Z * moments.variance_se
            # The standard errors themselves are the size theory predicts.
            @test isapprox(moments.mean_se, sqrt(conditional.variance / ndraws); rtol = 0.02)
            for z in (
                    -1.9599639845400545, -0.6744897501960817, 0.0, 0.6744897501960817,
                    1.9599639845400545,
                )
                threshold = conditional.mean + z * sqrt(conditional.variance)
                fraction, se = m1_fraction_below(draws, threshold)
                @test abs(fraction - m1_normal_cdf(z)) <= M1_Z * se
            end
        end
        # The empty-leaf draw is the prior draw, with the leaf standard
        # deviation sqrt(tau2) and no further factor of the number of trees.
        empty = leaf_sufficient_stats(Float64[])
        @test draw_leaf_mean(StableRNG(3), empty, 0.3, 0.04) ==
            sqrt(0.04) * randn(StableRNG(3))
        # One standard normal variate per draw, in the stated form.
        stats = leaf_sufficient_stats([1.0, 2.0, -0.5])
        conditional = leaf_conditional(stats, 0.7, 0.2)
        @test draw_leaf_mean(StableRNG(4), stats, 0.7, 0.2) ==
            conditional.mean + sqrt(conditional.variance) * randn(StableRNG(4))
    end

    @testset "gamma sampler: Gamma(shape, 1) moments and distribution function" begin
        for (index, shape) in enumerate((0.05, 0.3, 0.999, 1.0, 1.0001, 1.5, 2.5, 3.5, 50.0, 501.5))
            rng = StableRNG(2000 + index)
            draws = [BART._rand_gamma(rng, shape) for _ in 1:ndraws]
            @test all(>(0), draws)
            moments = m1_moments(draws)
            @test abs(moments.mean - shape) <= M1_Z * moments.mean_se
            @test abs(moments.variance - shape) <= M1_Z * moments.variance_se
            for threshold in shape .* (0.2, 0.6, 1.0, 1.5) .+ (0.0, 0.0, 0.0, sqrt(shape))
                fraction, se = m1_fraction_below(draws, threshold)
                expected = gamma_inc(shape, threshold)[1]
                # A zero standard error means every draw fell on one side;
                # that is consistent only if the expected probability is
                # within one draw of 0 or 1.
                if se == 0
                    @test min(expected, 1 - expected) <= 20 / ndraws
                else
                    @test abs(fraction - expected) <= M1_Z * se
                end
            end
        end
    end

    @testset "noise variance: the precision 1/v is Gamma(shape, rate = scale)" begin
        # The moments of v itself need shape > 2; the precision has all
        # moments for every shape, so the precision is what is tested
        # (AGENTS.md, work item 4).
        cases = [
            # (nu, lambda, n, rss)
            (3.0, 0.5, 4, 2.5),        # the supplied fixture: shape 3.5, scale 2
            (3.0, 0.012, 0, 0.0),      # the prior with default nu
            (0.5, 2.0, 0, 0.0),        # shape 0.25: v has no mean
            (2.0, 0.3, 0, 0.0),        # shape exactly 1
            (1.0, 0.1, 1, 0.4),        # shape exactly 1 again, via n
            (3.0, 0.012, 1000, 9.7),   # a large-n conditional
        ]
        for (index, (nu, lambda, n, rss)) in enumerate(cases)
            conditional = noise_variance_conditional(nu, lambda, n, rss)
            shape, scale = conditional.shape, conditional.scale
            rng = StableRNG(3000 + index)
            draws = [draw_noise_variance(rng, nu, lambda, n, rss) for _ in 1:ndraws]
            @test all(v -> v > 0 && isfinite(v), draws)
            precision = 1 ./ draws
            moments = m1_moments(precision)
            @test abs(moments.mean - shape / scale) <= M1_Z * moments.mean_se
            @test abs(moments.variance - shape / scale^2) <= M1_Z * moments.variance_se
            # Distribution function of v at several points:
            # P(v <= x) = P(1/v >= 1/x) = Q(shape, scale / x).
            # Points are placed where the precision is `shape + z sqrt(shape)`
            # (its mean plus z standard deviations, in units of 1/scale), so
            # that they are informative for small and large shapes alike, and
            # at fixed multiples of scale/shape.
            points = Float64[
                scale / (shape + z * sqrt(shape))
                    for z in (-1.5, -0.5, 0.0, 0.5, 1.5) if shape + z * sqrt(shape) > 0
            ]
            append!(points, (0.25, 0.6, 1.6, 4.0) .* (scale / shape))
            informative = 0
            for x in points
                fraction, se = m1_fraction_below(draws, x)
                expected = gamma_inc(shape, scale / x)[2]
                if se == 0
                    # Every draw fell on one side: consistent only if the
                    # probability of the other side is negligible.
                    @test min(expected, 1 - expected) <= 20 / ndraws
                else
                    informative += 1
                    @test abs(fraction - expected) <= M1_Z * se
                end
            end
            @test informative >= 3
            if shape > 2
                # Where the inverse-gamma mean and variance exist, check them
                # too: scale/(shape-1) and scale^2/((shape-1)^2 (shape-2)).
                direct = m1_moments(draws)
                @test abs(direct.mean - scale / (shape - 1)) <= M1_Z * direct.mean_se
            end
        end
    end

    @testset "the variance, not the standard deviation, is drawn" begin
        # If the draw were sigma, its square would follow the stated law and
        # the draw itself would not. For the fixture conditional the median of
        # v is scale / (median of Gamma(3.5, 1)); the latter is found here by
        # bisection on the distribution function.
        shape, scale = 3.5, 2.0
        lo, hi = 0.0, 50.0
        for _ in 1:200
            mid = (lo + hi) / 2
            gamma_inc(shape, mid)[1] < 0.5 ? (lo = mid) : (hi = mid)
        end
        median_v = scale / ((lo + hi) / 2)
        rng = StableRNG(41)
        draws = [draw_noise_variance(rng, 3.0, 0.5, 4, 2.5) for _ in 1:ndraws]
        fraction, se = m1_fraction_below(draws, median_v)
        @test abs(fraction - 0.5) <= M1_Z * se
        fraction_if_sigma, _ = m1_fraction_below(draws .^ 2, median_v)
        @test abs(fraction_if_sigma - 0.5) > 20 * se
    end

    @testset "prior calibration direction by simulation" begin
        # Draw v from the prior InverseGamma(nu/2, nu*lambda/2) with lambda
        # from `calibrate_lambda`; the fraction of draws with sqrt(v) below
        # sigest must be q. With the quantile taken at q instead of 1 - q it
        # would be 1 - q.
        for (index, (sigest, nu, q)) in enumerate(
                (
                    (0.25, 3.0, 0.9), (1.7, 10.0, 0.75),
                    (0.05, 3.0, 0.99), (0.4, 1.0, 0.6),
                )
            )
            lambda = calibrate_lambda(sigest, nu, q)
            rng = StableRNG(5000 + index)
            draws = [draw_noise_variance(rng, nu, lambda, 0, 0.0) for _ in 1:ndraws]
            fraction, se = m1_fraction_below(sqrt.(draws), sigest)
            @test abs(fraction - q) <= M1_Z * se
            @test abs(fraction - (1 - q)) > 20 * se
        end
    end

    @testset "reproducibility, types and invalid states" begin
        stats = leaf_sufficient_stats([0.2, 0.3, 0.1])
        @test draw_leaf_mean(StableRNG(7), stats, 0.01, 0.25) ==
            draw_leaf_mean(StableRNG(7), stats, 0.01, 0.25)
        @test draw_noise_variance(StableRNG(7), 3.0, 0.5, 4, 2.5) ==
            draw_noise_variance(StableRNG(7), 3.0, 0.5, 4, 2.5)
        @test draw_noise_variance(StableRNG(7), 3.0, 0.5, 4, 2.5) !=
            draw_noise_variance(StableRNG(8), 3.0, 0.5, 4, 2.5)
        # Any AbstractRNG works, including the default generator type.
        @test draw_noise_variance(Xoshiro(1), 3.0, 0.5, 4, 2.5) > 0
        @test isfinite(draw_leaf_mean(Xoshiro(1), stats, 0.01, 0.25))

        stats32 = leaf_sufficient_stats(Float32[0.2, 0.3, 0.1])
        @test draw_leaf_mean(StableRNG(7), stats32, 0.01f0, 0.25f0) isa Float32
        @test draw_noise_variance(StableRNG(7), 3.0f0, 0.5f0, 4, 2.5f0) isa Float32
        rng = StableRNG(6000)
        draws32 = [draw_noise_variance(rng, 3.0f0, 0.5f0, 4, 2.5f0) for _ in 1:50_000]
        moments = m1_moments(Float64.(1 ./ draws32))
        @test abs(moments.mean - 3.5 / 2.0) <= M1_Z * moments.mean_se
        @test abs(moments.variance - 3.5 / 4.0) <= M1_Z * moments.variance_se

        # Integer and mixed arguments promote to a float.
        @test draw_noise_variance(StableRNG(7), 3, 1, 4, 2) isa Float64

        # A shape so small that the gamma variate underflows to zero gives an
        # infinite variance: reported, not returned.
        @test_throws BART.NumericalStateError draw_noise_variance(StableRNG(1), 1.0e-6, 1.0, 0, 0.0)
        @test_throws ArgumentError draw_noise_variance(StableRNG(1), 0.0, 1.0, 0, 0.0)
        @test_throws ArgumentError draw_noise_variance(StableRNG(1), 3.0, 0.5, 4, -1.0)
        @test_throws ArgumentError draw_leaf_mean(StableRNG(1), stats, 0.0, 0.25)
    end
end
