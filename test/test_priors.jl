# Prior calibration (src/priors.jl): leaf scale, the noise-prior scale
# lambda, the calibration consistency check deferred from M0, and the
# constructor of a realized configuration.
#
# The chi-squared distribution function used as the reference here is written
# in this file from its power series and evaluated in BigFloat. It does not
# call the incomplete gamma routines of SpecialFunctions.jl that the package
# uses (`gamma_inc`, `gamma_inc_inv`); only the complete gamma function, which
# for BigFloat is MPFR's.

using SpecialFunctions: erf, gamma

# Regularized lower incomplete gamma function P(a, x) by the series
# P(a, x) = x^a e^(-x) Σ_{k>=0} x^k / Γ(a + k + 1), in 512-bit arithmetic.
# The chi-squared distribution function with nu degrees of freedom at x is
# P(nu/2, x/2).
function m1_big_chisq_cdf(nu::Real, x::Real)
    return setprecision(BigFloat, 512) do
        a = BigFloat(nu) / 2
        z = BigFloat(x) / 2
        term = 1 / gamma(a + 1)
        total = BigFloat(0)
        k = 0
        while true
            total += term
            k += 1
            term *= z / (a + k)
            abs(term) <= abs(total) * BigFloat(2)^-400 && break
        end
        exp(a * log(z) - z) * total
    end
end

@testset "Prior calibration" begin
    @testset "leaf scale" begin
        @test leaf_scale(2.0, 200) == 0.5 / (2.0 * sqrt(200))
        @test leaf_scale(2.0, 100) == 0.025
        @test leaf_scale(1, 1) == 0.5
        @test leaf_scale(2, 200) isa Float64
        # It is a standard deviation: the variance is 0.25 / (k^2 m), and the
        # ensemble of m leaves has prior standard deviation 0.5 / k.
        for k in (0.5, 1.0, 2.0, 3.0), m in (1, 50, 200, 1000)
            tau = leaf_scale(k, m)
            @test isapprox(tau^2, 0.25 / (k^2 * m); rtol = 4 * eps())
            @test isapprox(sqrt(m) * tau, 0.5 / k; rtol = 4 * eps())
        end
        # Agrees with the leaf variance the model fingerprint serializes.
        config = reference_model(; k = 3.0, ntrees = 50)
        @test isapprox(leaf_scale(3.0, 50)^2, BART._leaf_variance(config); rtol = 4 * eps())

        @test_throws ArgumentError leaf_scale(0.0, 200)
        @test_throws ArgumentError leaf_scale(-2.0, 200)
        @test_throws ArgumentError leaf_scale(NaN, 200)
        @test_throws ArgumentError leaf_scale(Inf, 200)
        @test_throws ArgumentError leaf_scale(true, 200)
        @test_throws ArgumentError leaf_scale(2.0, 0)
        @test_throws ArgumentError leaf_scale(2.0, -5)
        @test_throws ArgumentError leaf_scale(2.0, 200.0)
        @test_throws ArgumentError leaf_scale(1.0e200, 200)   # variance underflows to zero
        message = try
            leaf_scale(-2.0, 200)
        catch err
            sprint(showerror, err)
        end
        @test occursin("k must be positive, got -2.0", message)
    end

    @testset "lambda: closed forms" begin
        # nu = 2: the chi-squared distribution function is 1 - exp(-x/2), so
        # the (1 - q) quantile is -2 log(q) and lambda = -sigest^2 log(q).
        for sigest in (0.05, 0.25, 1.0, 40.0), q in (0.01, 0.5, 0.75, 0.9, 0.99)
            @test isapprox(calibrate_lambda(sigest, 2.0, q), -sigest^2 * log(q); rtol = 1.0e-13)
        end
        # nu = 4: F(x) = 1 - exp(-x/2) (1 + x/2).
        for q in (0.1, 0.5, 0.9, 0.99)
            x = 4 * calibrate_lambda(1.0, 4.0, q)
            @test isapprox(1 - exp(-x / 2) * (1 + x / 2), 1 - q; rtol = 1.0e-12)
        end
        # nu = 1: F(x) = erf(sqrt(x/2)). nu = 3: F(x) = erf(sqrt(x/2)) -
        # sqrt(2x/pi) exp(-x/2).
        for q in (0.1, 0.5, 0.9, 0.99)
            x1 = calibrate_lambda(1.0, 1.0, q)
            @test isapprox(erf(sqrt(x1 / 2)), 1 - q; rtol = 1.0e-12)
            x3 = 3 * calibrate_lambda(1.0, 3.0, q)
            @test isapprox(
                erf(sqrt(x3 / 2)) - sqrt(2 * x3 / pi) * exp(-x3 / 2), 1 - q;
                rtol = 1.0e-12
            )
        end
        # The default calibration, to the digits of a chi-squared table:
        # the 0.1 quantile of chi-squared(3) is 0.584374.
        @test isapprox(calibrate_lambda(1.0, 3.0, 0.9), 0.584374 / 3; rtol = 1.0e-6)
        # lambda scales with the square of the noise estimate.
        @test isapprox(
            calibrate_lambda(0.5, 3.0, 0.9), calibrate_lambda(1.0, 3.0, 0.9) / 4;
            rtol = 4 * eps()
        )
    end

    @testset "lambda: direction of the quantile by an independent CDF" begin
        # Under the prior, nu*lambda/v is chi-squared(nu), so
        # P(sigma < sigest) = P(chi2 > nu*lambda/sigest^2) = q requires the
        # distribution function at nu*lambda/sigest^2 to be 1 - q, not q.
        worst = 0.0
        for nu in (0.05, 0.5, 1.0, 2.0, 3.0, 4.5, 10.0, 30.0, 100.0, 1000.0),
                q in (0.01, 0.1, 0.5, 0.75, 0.9, 0.99, 0.999)

            sigest = 0.37
            lambda = calibrate_lambda(sigest, nu, q)
            cdf = Float64(m1_big_chisq_cdf(nu, nu * lambda / sigest^2))
            error = abs(cdf - (1 - q)) / min(q, 1 - q)
            worst = max(worst, error)
            q == 0.5 || @test abs(cdf - q) > 0.01   # not the other tail
        end
        # Observed maximum 6.7e-15, relative to the smaller tail.
        @test worst <= 3.0e-14
        @info "Chi-squared quantile error against an independent BigFloat CDF" worst

        # Monotone in the right direction: more prior mass below sigest means
        # a smaller scale.
        @test calibrate_lambda(1.0, 3.0, 0.99) < calibrate_lambda(1.0, 3.0, 0.9) <
            calibrate_lambda(1.0, 3.0, 0.5) < calibrate_lambda(1.0, 3.0, 0.1)
        # The internal check accepts a correct quantile and its helper agrees
        # with the independent CDF.
        x = BART._chisq_quantile(3.0, 0.1, 0.9)
        lower, upper = BART._chisq_tails(3.0, x)
        @test isapprox(lower, 0.1; rtol = 1.0e-13)
        @test isapprox(upper, 0.9; rtol = 1.0e-13)
        @test isapprox(Float64(m1_big_chisq_cdf(3.0, x)), 0.1; rtol = 1.0e-13)
    end

    @testset "lambda: validation" begin
        for bad in (
                (0.0, 3.0, 0.9), (-1.0, 3.0, 0.9), (NaN, 3.0, 0.9), (Inf, 3.0, 0.9),
                (0.25, 0.0, 0.9), (0.25, -3.0, 0.9), (0.25, NaN, 0.9), (0.25, 3.0, 0.0),
                (0.25, 3.0, 1.0), (0.25, 3.0, -0.1), (0.25, 3.0, 1.1), (0.25, 3.0, NaN),
                ("0.25", 3.0, 0.9), (0.25, true, 0.9),
            )
            @test_throws ArgumentError calibrate_lambda(bad...)
        end
        message = try
            calibrate_lambda(0.25, 3.0, 1.5)
        catch err
            sprint(showerror, err)
        end
        @test occursin("calibration_q must satisfy 0 < calibration_q < 1, got 1.5", message)
        # A quantile that underflows to zero is reported with its inputs.
        @test_throws ArgumentError calibrate_lambda(1.0, 0.001, 0.9)
        message = try
            calibrate_lambda(1.0, 0.001, 0.9)
        catch err
            sprint(showerror, err)
        end
        @test occursin("nu = 0.001", message)
        @test calibrate_lambda(1, 3, 9 // 10) == calibrate_lambda(1.0, 3.0, 0.9)
    end

    @testset "check_calibration" begin
        consistent = reference_model(; lambda = calibrate_lambda(0.25, 3.0, 0.9))
        @test check_calibration(consistent) === consistent
        # The M0 test realization pairs lambda = 0.012 with sigest 0.25, which
        # is close to, but not, the calibrated value 0.0121745.
        @test_throws ArgumentError check_calibration(reference_model())
        @test check_calibration(reference_model(); rtol = 0.05) isa GaussianModelConfig
        message = try
            check_calibration(reference_model())
        catch err
            sprint(showerror, err)
        end
        @test occursin("lambda = 0.012 is not consistent", message)
        @test occursin("0.012174466", message)

        # Each calibration input is seen by the check.
        lambda = calibrate_lambda(0.25, 3.0, 0.9)
        @test_throws ArgumentError check_calibration(
            reference_model(; lambda, sigest_transformed = 0.26)
        )
        @test_throws ArgumentError check_calibration(reference_model(; lambda, nu = 3.1))
        @test_throws ArgumentError check_calibration(
            reference_model(; lambda, calibration_q = 0.91)
        )
        # The classic mistake: the quantile taken at q instead of 1 - q.
        wrong_tail = 0.25^2 * BART._chisq_quantile(3.0, 0.9, 0.1) / 3
        @test_throws ArgumentError check_calibration(reference_model(; lambda = wrong_tail))
        # One ulp is inside the default tolerance; a part in 1e9 is not.
        @test check_calibration(reference_model(; lambda = nextfloat(lambda))) isa
            GaussianModelConfig
        @test_throws ArgumentError check_calibration(reference_model(; lambda = lambda * (1 + 1.0e-9)))
        @test check_calibration(reference_model(; lambda = lambda * (1 + 1.0e-9)); rtol = 1.0e-8) isa
            GaussianModelConfig
        @test_throws ArgumentError check_calibration(consistent; rtol = -1.0)
        @test_throws ArgumentError check_calibration(consistent; rtol = NaN)
    end

    @testset "gaussian_model_config" begin
        X = [0.0 5.0; 1.0 5.0; 2.0 5.0; 3.0 5.0]
        y = [1.0, 2.0, 4.0, 5.0]
        data = BARTData(X, y)
        config = gaussian_model_config(data; sigest = 1.0)
        @test config isa GaussianModelConfig
        @test config.response_offset == 3.0
        @test config.response_scale == 4.0
        @test config.response_transform === :training_range_half_unit
        # A sigest in original units is divided by the response scale.
        @test config.sigest_transformed == 0.25
        @test config.lambda == calibrate_lambda(0.25, 3.0, 0.9)
        @test config.cutpoints === :training_midpoints
        @test config.cutpoints_sha256 == data.cutpoints_sha256
        @test config.features_sha256 == data.features_sha256
        @test (config.ntrees, config.k, config.nu, config.calibration_q) == (200, 2.0, 3.0, 0.9)
        @test check_calibration(config) === config
        @test occursin(r"^[0-9a-f]{64}$", model_fingerprint(config))

        # The two ways of supplying the noise scale agree.
        @test model_fingerprint(gaussian_model_config(data; sigest_transformed = 0.25)) ==
            model_fingerprint(config)
        # Hyperparameters and pass-through keywords reach the configuration.
        custom = gaussian_model_config(
            data; sigest = 2.0, ntrees = 50, k = 3.0, nu = 10.0,
            calibration_q = 0.75, alpha = 0.5, beta = 1.0, min_leaf_n = 5, max_depth = 3,
            model_id = "custom"
        )
        @test (custom.ntrees, custom.k, custom.nu, custom.calibration_q) == (50, 3.0, 10.0, 0.75)
        @test (custom.alpha, custom.beta, custom.min_leaf_n, custom.max_depth, custom.model_id) ==
            (0.5, 1.0, 5, 3, "custom")
        @test custom.lambda == calibrate_lambda(0.5, 10.0, 0.75)
        @test check_calibration(custom) === custom

        # The model fingerprint follows the data: another response, another
        # grid or another feature layout is another model.
        base = model_fingerprint(config)
        @test model_fingerprint(gaussian_model_config(BARTData(X, 2 .* y); sigest = 1.0)) != base
        X2 = copy(X)
        X2[4, 1] = 3.5
        @test model_fingerprint(gaussian_model_config(BARTData(X2, y); sigest = 1.0)) != base
        @test model_fingerprint(
            gaussian_model_config(
                BARTData(X, y; feature_names = ["a", "b"]); sigest = 1.0
            )
        ) != base
        # Reordering rows changes neither the grid nor the transform.
        order = [3, 1, 4, 2]
        @test model_fingerprint(
            gaussian_model_config(
                BARTData(X[order, :], y[order]);
                sigest = 1.0
            )
        ) == base

        @testset "noise scale must be supplied, once" begin
            @test_throws ArgumentError gaussian_model_config(data)
            @test_throws ArgumentError gaussian_model_config(
                data; sigest = 1.0,
                sigest_transformed = 0.25
            )
            @test_throws ArgumentError gaussian_model_config(data; sigest = 0.0)
            @test_throws ArgumentError gaussian_model_config(data; sigest = -1.0)
            @test_throws ArgumentError gaussian_model_config(data; sigest = NaN)
            @test_throws ArgumentError gaussian_model_config(data; sigest_transformed = 0.0)
            message = try
                gaussian_model_config(data)
            catch err
                sprint(showerror, err)
            end
            @test occursin("got neither", message)
        end

        @testset "realized keywords cannot be overridden" begin
            for kw in (
                    (; lambda = 0.5), (; response_offset = 0.0), (; response_scale = 1.0),
                    (; response_transform = :training_range_half_unit),
                    (; cutpoints = :training_midpoints), (; cutpoints_sha256 = "0"^64),
                    (; features_sha256 = "0"^64),
                )
                @test_throws ArgumentError gaussian_model_config(data; sigest = 1.0, kw...)
            end
            message = try
                gaussian_model_config(data; sigest = 1.0, lambda = 0.5)
            catch err
                sprint(showerror, err)
            end
            @test occursin("lambda = 0.5", message)
            # Invalid and unimplemented hyperparameters fail as in the config.
            @test_throws ArgumentError gaussian_model_config(data; sigest = 1.0, alpha = 1.5)
            @test_throws ArgumentError gaussian_model_config(data; sigest = 1.0, k = 0.0)
            @test_throws ArgumentError gaussian_model_config(data; sigest = 1.0, ntrees = 0)
            @test_throws ArgumentError gaussian_model_config(data; sigest = 1.0, nu = -1.0)
            @test_throws ArgumentError gaussian_model_config(
                data; sigest = 1.0,
                calibration_q = 1.0
            )
            @test_throws BART.NotImplementedError gaussian_model_config(
                data; sigest = 1.0,
                min_leaf_n = 0
            )
            @test_throws BART.NotImplementedError gaussian_model_config(
                data; sigest = 1.0,
                routing = :soft
            )
        end

        @testset "constant response" begin
            constant = BARTData(X, fill(7.5, 4))
            @test constant.transform.kind === :constant_response_unit_scale
            # A positive supplied calibration is required; nothing is
            # estimated from a response with zero range.
            @test_throws ArgumentError gaussian_model_config(constant)
            config = gaussian_model_config(constant; sigest = 0.3)
            @test config.response_transform === :constant_response_unit_scale
            @test (config.response_offset, config.response_scale) == (7.5, 1.0)
            @test config.sigest_transformed == 0.3
            @test check_calibration(config) === config
            # The fallback is part of the model's identity.
            ranged = gaussian_model_config(BARTData(X, [7.0, 7.5, 7.5, 8.0]); sigest = 0.3)
            @test (ranged.response_offset, ranged.response_scale) == (7.5, 1.0)
            @test ranged.response_transform === :training_range_half_unit
            @test model_fingerprint(ranged) != model_fingerprint(config)
        end

        @testset "supplied transform and supplied grid" begin
            supplied = BARTData(X, y; response_transform = ResponseTransform(3.0, 4.0))
            # Same numbers as the fitted transform, but a declared choice: the
            # leaf prior must then be declared too.
            @test_throws ArgumentError gaussian_model_config(supplied; sigest = 1.0)
            message = try
                gaussian_model_config(supplied; sigest = 1.0)
            catch err
                sprint(showerror, err)
            end
            @test occursin("k must be passed explicitly", message)
            config = gaussian_model_config(supplied; sigest = 1.0, k = 2.0)
            @test config.response_transform === :supplied_affine
            @test config.sigest_transformed == 0.25
            @test model_fingerprint(config) !=
                model_fingerprint(gaussian_model_config(data; sigest = 1.0))

            gridded = BARTData(X, y; cutpoints = [[0.5, 1.5, 2.5], Float64[]])
            config = gaussian_model_config(gridded; sigest = 1.0)
            @test config.cutpoints === :supplied_grid
            # Same grid values, same digest; the source still distinguishes
            # the two models.
            @test config.cutpoints_sha256 == data.cutpoints_sha256
            @test model_fingerprint(config) !=
                model_fingerprint(gaussian_model_config(data; sigest = 1.0))
            @test_throws BART.NotImplementedError reference_model(; cutpoints = :equally_spaced)
        end

        @testset "Float32 data and no predictors" begin
            data32 = BARTData(X, y; float_type = Float32)
            config = gaussian_model_config(data32; sigest = 1.0)
            @test (config.response_offset, config.response_scale, config.sigest_transformed) ==
                (3.0, 4.0, 0.25)
            # A Float32 grid is a different grid from the Float64 one.
            @test config.cutpoints_sha256 != data.cutpoints_sha256
            @test check_calibration(config) === config

            intercept_only = BARTData(zeros(4, 0), y)
            config = gaussian_model_config(intercept_only; sigest = 1.0)
            @test config.cutpoints_sha256 == intercept_only.cutpoints_sha256
            @test check_calibration(config) === config
        end
    end
end
