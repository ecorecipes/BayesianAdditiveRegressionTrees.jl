# M3 gate, statistical sanity on data with a known truth: Friedman's function
# on ten uniform predictors (five of them irrelevant) with unit Gaussian
# noise. This is a sanity check of the whole path (fit, prediction, intervals,
# back-transformation), not a calibration study; coverage properly belongs to
# the repeated-simulation layer T7.
#
# Configuration: n = 500 training rows, 500 test rows, 50 trees, k = 3, two
# chains of 1000 burn-in and 1000 saved sweeps.
#
# Why k = 3 and not the default k = 2. While this file was written the
# default k = 2 was run first, and the posterior of sigma settled *below* the
# true noise standard deviation, more so with more trees: for n = 300 and
# 200 trees its mean was 0.67 to 0.69 after 1000 or 5000 burn-in sweeps, and
# with 50 trees and n = 500 the trace was still drifting down after 8000
# sweeps (block means 1.14, 1.00, 0.97, 0.94, 0.91, 0.92, 0.92, 0.90). The
# signal here has a standard deviation of about 5 against a noise of 1, and
# with k = 2 the ensemble is free enough to attribute part of the noise to
# the function. This is a property of the model on these data, not of this
# implementation: dbarts 0.9-34, run through its public interface on the same
# training rows with 1000 burn-in and 1000 draws, gave posterior means of
# sigma of 0.87, 0.77 and 0.67 for 50, 100 and 200 trees where this package
# gave 0.89 and 0.69 for 50 and 200. An assertion that the default posterior
# of sigma covers the truth would therefore be false, and is not made. With
# k = 3 the trace is stable from the second thousand sweeps (block means
# 1.12, 1.01, 0.98, 0.97, 0.98, 0.95, 0.99, 0.99), which is the configuration
# tested.
#
# Thresholds. The configuration was run for 20 seeds (1 to 10 and 20261101 to
# 20261110); every threshold below holds for all 20, with the observed ranges
# given beside it. The three seeds run by default were not selected: they are
# the first three of the second block. `BART_TEST_LONG=true` runs all 20.

const M3F_SEEDS = (20261101, 20261102, 20261103)
const M3F_LONG_SEEDS = (1:10..., 20261101:20261110...)

function m3_friedman_run(seed)
    d = m3_friedman_data(seed; n = 500, ntest = 500, p = 10, noise_sd = 1.0)
    fit = bart(
        d.X, d.y; ntrees = 50, k = 3.0, nburn = 1000, nsave = 1000, nchains = 2,
        seed = seed
    )
    prediction = predict(fit, d.Xtest)
    ntest = length(prediction)
    rmse = sqrt(sum(abs2, prediction .- d.truth_test) / ntest)
    baseline = sqrt(sum(abs2, d.truth_test .- sum(d.y) / length(d.y)) / ntest)
    draws = vec(sigma(fit))
    interval = credible_interval(fit, d.Xtest)
    coverage = count(interval.lower .<= d.truth_test .<= interval.upper) / ntest
    predictive = predictive_interval(fit, d.Xtest; rng = Xoshiro(seed))
    outcomes = d.truth_test .+ d.noise_sd .* randn(Xoshiro(seed + 7), ntest)
    predictive_coverage = count(predictive.lower .<= outcomes .<= predictive.upper) / ntest
    return (
        fit = fit, data = d, rmse = rmse, baseline = baseline,
        sigma_mean = sum(draws) / length(draws),
        sigma_95 = (m3_quantile(draws, 0.025), m3_quantile(draws, 0.975)),
        sigma_99 = (m3_quantile(draws, 0.005), m3_quantile(draws, 0.995)),
        coverage = coverage, predictive_coverage = predictive_coverage,
        interval = interval, predictive = predictive,
    )
end

@testset "Friedman data: statistical sanity" begin
    long = lowercase(get(ENV, "BART_TEST_LONG", "false")) == "true"
    seeds = long ? M3F_LONG_SEEDS : M3F_SEEDS
    covered_95 = 0
    for seed in seeds
        result = m3_friedman_run(seed)
        REFERENCE_MODE.progress && println(
            stderr, "  Friedman seed ", seed, ": rmse = ",
            round(result.rmse; digits = 3), ", sigma = ", round(result.sigma_mean; digits = 3),
            " ", round.(result.sigma_95; digits = 3), ", coverage = ", result.coverage,
            ", predictive coverage = ", result.predictive_coverage
        )
        # Held-out error of the posterior mean against the true function.
        # The mean predictor has an error of 4.7 to 5.1 here. Observed 0.69 to
        # 0.86: below the noise standard deviation of one observation, and
        # below a quarter of the mean predictor's error.
        @test result.rmse < result.data.noise_sd
        @test result.rmse < 0.25 * result.baseline
        @test 4.5 < result.baseline < 5.3
        # Noise standard deviation: the posterior mean was 0.90 to 1.01 and
        # the central 99 % interval contained the truth for all 20 seeds; the
        # central 95 % interval did for 18 of 20, which is what a calibrated
        # interval does, so it is asserted only as a count in the long run.
        @test 0.85 < result.sigma_mean < 1.15
        @test result.sigma_99[1] <= result.data.noise_sd <= result.sigma_99[2]
        covered_95 += result.sigma_95[1] <= result.data.noise_sd <= result.sigma_95[2]
        # Coverage of the true function by the 95 % credible interval over
        # the 500 test points: observed 0.904 to 0.970.
        @test 0.85 <= result.coverage <= 1.0
        # Coverage of new outcomes by the 95 % predictive interval: observed
        # 0.924 to 0.966.
        @test 0.9 <= result.predictive_coverage <= 0.99
        # The two kinds of interval are different objects.
        @test sum(result.predictive.upper .- result.predictive.lower) >
            1.5 * sum(result.interval.upper .- result.interval.lower)
        # The sampler moved: every predictor got some splits, the relevant
        # ones more than the irrelevant ones in total.
        counts = vec(sum(varcount(result.fit); dims = (1, 2)))
        @test all(>(0), counts)
        @test sum(counts[1:5]) > sum(counts[6:10])
        @test all(0.05 .< acceptance_rates(result.fit).overall .< 0.6)
    end
    if long
        # With 20 seeds, at least 16 intervals of 95 % should cover: fewer
        # has probability 0.003 for a calibrated interval.
        @test covered_95 >= 16
    end
end
