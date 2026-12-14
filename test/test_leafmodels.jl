# Layer T1 (analytic kernels) and T8 (quality) for the Gaussian constant-leaf
# model in src/leafmodels.jl.
#
# Three references, none of which shares code with the package:
#   1. the six supplied leaf fixtures and the sigma2 fixture
#      (test/fixtures/bart-review/benchmark-kit/gaussian-kernel-fixtures.json),
#      at the deterministic-fixture tolerance atol = rtol = 1e-11;
#   2. a dense-covariance calculation: build v*I + tau2*11', factor it, and
#      evaluate the multivariate normal log density;
#   3. the closed formula of AGENTS.md evaluated in 512-bit BigFloat from the
#      residuals themselves.
#
# Error tolerances against the BigFloat reference are stated in units of
# `eps(scale)`, where `scale` is the sum of the magnitudes of the three terms
# of the log likelihood. The result is a signed sum of those terms and can be
# much smaller than each of them, so an error relative to the result itself
# would measure the conditioning of the sum, not the quality of the code.
# Each tolerance is between two and five times the largest error observed on
# the development machine (Julia 1.13.4, aarch64 macOS, --check-bounds=yes);
# the factor allows for a different libm or LAPACK, and the observed value is
# quoted beside it.

using LinearAlgebra: Symmetric, cholesky, diag, dot
using StableRNGs: StableRNG

const M1_FIXTURES = JSON.parsefile(
    joinpath(
        _REPO, "test", "fixtures", "bart-review",
        "benchmark-kit", "gaussian-kernel-fixtures.json"
    )
)

m1_fixture_close(a, b) = isapprox(a, b; atol = 1.0e-11, rtol = 1.0e-11)

# Reference 2. Independent of the package: no sufficient statistic, no
# determinant lemma, no Sherman-Morrison identity.
function m1_dense_log_marginal(r::AbstractVector{Float64}, v::Float64, tau2::Float64)
    n = length(r)
    n == 0 && return 0.0
    covariance = fill(tau2, n, n)
    for i in 1:n
        covariance[i, i] += v
    end
    lower = cholesky(Symmetric(covariance)).L
    z = lower \ r
    return -(n * log(2 * pi) + 2 * sum(log, diag(lower)) + dot(z, z)) / 2
end

# Reference 3. Returns the value and the sum of the magnitudes of its terms.
function m1_big_log_marginal(r::AbstractVector, v, tau2)
    return setprecision(BigFloat, 512) do
        n = length(r)
        rb = BigFloat.(r)
        vb, tb = BigFloat(v), BigFloat(tau2)
        s = sum(rb; init = BigFloat(0))
        q = sum(abs2, rb; init = BigFloat(0))
        constant = n * log(2 * BigFloat(pi) * vb) / 2
        logdet = log1p(n * tb / vb) / 2
        quadratic = (q - tb * s^2 / (vb + n * tb)) / (2 * vb)
        (-(constant + logdet + quadratic), abs(constant) + logdet + quadratic)
    end
end

# |x - reference| in units of eps(scale), as a Float64.
function m1_scaled_error(x::T, reference::BigFloat, scale::BigFloat) where {T <: AbstractFloat}
    return setprecision(BigFloat, 512) do
        Float64(abs(BigFloat(x) - reference) / eps(T(scale)))
    end
end

# The AGENTS.md bracket evaluated naively in Float64 from plain running sums,
# with no detection and no clamping: what the centered form replaces.
function m1_naive_log_marginal(r::AbstractVector{Float64}, v::Float64, tau2::Float64)
    n = length(r)
    s = 0.0
    q = 0.0
    for x in r
        s += x
        q += x * x
    end
    return -(n * log(2 * pi * v) + log1p(n * tau2 / v) + (q - tau2 * s^2 / (v + n * tau2)) / v) / 2
end

@testset "Gaussian leaf kernels" begin
    @testset "supplied leaf fixtures at atol = rtol = 1e-11" begin
        leaves = M1_FIXTURES["leaf_fixtures"]
        @test length(leaves) == 6
        @test [f["name"] for f in leaves] == [
            "empty_leaf", "single_observation",
            "centered_residuals", "nonzero_sum", "tied_residuals", "weak_leaf_prior",
        ]
        for fixture in leaves
            @testset "$(fixture["name"])" begin
                r = Float64.(fixture["residuals"])
                v = Float64(fixture["sigma2"])
                tau2 = Float64(fixture["tau2"])
                expected = Float64(fixture["log_marginal_including_constants"])
                expected_mean = Float64(fixture["conditional_mu"]["mean"])
                expected_variance = Float64(fixture["conditional_mu"]["variance"])

                stats = leaf_sufficient_stats(r)
                @test stats.n == fixture["n"]
                @test m1_fixture_close(stats.sum, fixture["sum"])
                @test m1_fixture_close(stats.sumsq, fixture["sum_of_squares"])

                # Optimized form, slow reference form, and the formula as
                # printed, from the fixture's own n, S and Q.
                @test m1_fixture_close(leaf_log_marginal(stats, v, tau2), expected)
                @test m1_fixture_close(leaf_log_marginal_reference(r, v, tau2), expected)
                @test m1_fixture_close(
                    BART._leaf_log_marginal_sums(
                        fixture["n"],
                        Float64(fixture["sum"]), Float64(fixture["sum_of_squares"]), v, tau2
                    ),
                    expected
                )
                from_sums = LeafSufficientStats(
                    fixture["n"], Float64(fixture["sum"]),
                    Float64(fixture["sum_of_squares"])
                )
                @test m1_fixture_close(leaf_log_marginal(from_sums, v, tau2), expected)

                # Independent dense-covariance reference.
                dense = m1_dense_log_marginal(r, v, tau2)
                @test m1_fixture_close(dense, expected)
                @test m1_fixture_close(leaf_log_marginal(stats, v, tau2), dense)
                @test m1_fixture_close(leaf_log_marginal_reference(r, v, tau2), dense)

                # High-precision reference.
                reference, _ = m1_big_log_marginal(r, v, tau2)
                @test m1_fixture_close(Float64(reference), expected)

                fast = leaf_conditional(stats, v, tau2)
                slow = leaf_conditional_reference(r, v, tau2)
                @test m1_fixture_close(fast.mean, expected_mean)
                @test m1_fixture_close(fast.variance, expected_variance)
                @test m1_fixture_close(slow.mean, expected_mean)
                @test m1_fixture_close(slow.variance, expected_variance)
            end
        end
    end

    @testset "supplied sigma2 conditional fixture at atol = rtol = 1e-11" begin
        fixture = M1_FIXTURES["sigma2_conditional_fixture"]
        conditional = noise_variance_conditional(
            Float64(fixture["nu"]),
            Float64(fixture["lambda"]), fixture["n"], Float64(fixture["rss"])
        )
        @test m1_fixture_close(conditional.shape, fixture["posterior_shape"])
        @test m1_fixture_close(conditional.scale, fixture["posterior_scale"])
        # The prior is the n = 0, rss = 0 case: shape nu/2, scale nu*lambda/2.
        prior = noise_variance_conditional(3.0, 0.5, 0, 0.0)
        @test prior == (shape = 1.5, scale = 0.75)
        @test keys(conditional) == (:shape, :scale)
    end

    @testset "bounded-tree fixture state likelihoods" begin
        # The one-tree fixture's states are sums of leaf likelihoods. Routing
        # is done here by the literal rule `x <= c`; trees are M2 work.
        tree = M1_FIXTURES["bounded_tree_fixture"]
        x = Float64.(tree["x"])
        r = Float64.(tree["residuals"])
        v, tau2 = Float64(tree["sigma2"]), Float64(tree["tau2"])
        for state in tree["states"]
            expected = Float64(state["log_likelihood"])
            if state["cutpoint"] === nothing
                @test m1_fixture_close(leaf_log_marginal(leaf_sufficient_stats(r), v, tau2), expected)
            else
                c = Float64(state["cutpoint"])
                left = findall(<=(c), x)
                right = findall(>(c), x)
                total = leaf_log_marginal(leaf_sufficient_stats(r, left), v, tau2) +
                    leaf_log_marginal(leaf_sufficient_stats(r, right), v, tau2)
                @test m1_fixture_close(total, expected)
                @test m1_fixture_close(
                    leaf_log_marginal_reference(r[left], v, tau2) +
                        leaf_log_marginal_reference(r[right], v, tau2), expected
                )
            end
        end
    end

    @testset "empty leaf" begin
        for T in (Float64, Float32)
            empty = leaf_sufficient_stats(T[])
            @test empty === LeafSufficientStats{T}(0, 0, 0)
            @test (empty.n, empty.sum, empty.sumsq, empty.mean, empty.m2) == (0, 0, 0, 0, 0)
            # Exactly zero, not merely small, for any variances.
            @test leaf_log_marginal(empty, T(0.3), T(7)) === zero(T)
            @test leaf_log_marginal_reference(T[], T(0.3), T(7)) === zero(T)
            # The empty-leaf conditional is the prior.
            @test leaf_conditional(empty, T(0.3), T(7)) === (mean = zero(T), variance = T(7))
            # The reference inverts the prior precision, 1 / (1 / tau2), which
            # is tau2 only up to rounding.
            reference = leaf_conditional_reference(T[], T(0.3), T(7))
            @test reference.mean === zero(T)
            @test isapprox(reference.variance, T(7); rtol = 2 * eps(T))
        end
        # Indexed path with no indices.
        @test leaf_sufficient_stats([1.0, 2.0], Int[]).n == 0
        @test leaf_sufficient_stats([1.0, 2.0], 1:0) === leaf_sufficient_stats(Float64[])
    end

    @testset "high-precision reference: moderate, near-constant, large-n, extreme" begin
        rng = StableRNG(20261127)
        cases = [
            # (name, residuals, v, tau2, whether the dense reference is usable)
            ("moderate", 0.3 .* randn(rng, 50), 0.04, 0.25 / (4 * 200), true),
            (
                "near-constant, mean 1e6, spread 1e-3",
                1.0e6 .+ 1.0e-3 .* randn(rng, 200), 0.01, 0.25, true,
            ),
            (
                "near-constant, mean 0.3, spread 1e-9",
                0.3 .+ 1.0e-9 .* randn(rng, 1000), 1.0e-6, 3.0e-4, true,
            ),
            ("exactly constant", fill(0.1, 64), 1.0e-4, 0.01, true),
            ("large n", 0.2 .+ 0.1 .* randn(rng, 200_000), 0.01, 3.125e-4, false),
            ("tiny scale", 1.0e-150 .* randn(rng, 40), 1.0e-300, 1.0e-290, false),
            ("huge scale", 1.0e120 .* randn(rng, 40), 1.0e240, 1.0e250, false),
            ("huge variance ratio", 1.0 .+ 1.0e-6 .* randn(rng, 500), 1.0e-8, 1.0e6, false),
            ("tiny variance ratio", randn(rng, 30), 1.0e3, 1.0e-12, true),
            ("cancellation-prone", 1.0e3 .+ 1.0e-2 .* randn(rng, 1000), 1.0e-4, 1.0, true),
        ]
        worst_fast = 0.0
        worst_slow = 0.0
        worst_dense = 0.0
        for (name, r, v, tau2, dense_usable) in cases
            @testset "$name" begin
                reference, scale = m1_big_log_marginal(r, v, tau2)
                fast = leaf_log_marginal(leaf_sufficient_stats(r), v, tau2)
                slow = leaf_log_marginal_reference(r, v, tau2)
                fast_error = m1_scaled_error(fast, reference, scale)
                slow_error = m1_scaled_error(slow, reference, scale)
                worst_fast = max(worst_fast, fast_error)
                worst_slow = max(worst_slow, slow_error)
                # Observed maxima over these ten cases: optimized 1.46,
                # reference 0.46, in units of eps(scale).
                @test fast_error <= 4
                @test slow_error <= 2
                if dense_usable
                    # The dense factorization is itself limited by the
                    # conditioning of v*I + tau2*11'; it is compared only
                    # where n*tau2/v is at most 1e7. Observed maximum
                    # relative difference from the BigFloat value: 6.2e-15.
                    dense = m1_dense_log_marginal(r, v, tau2)
                    dense_error = Float64(abs(big(dense) - reference) / abs(reference))
                    worst_dense = max(worst_dense, dense_error)
                    @test dense_error <= 2.5e-14
                    @test isapprox(fast, dense; rtol = 2.5e-14)
                    @test isapprox(slow, dense; rtol = 2.5e-14)
                end
            end
        end
        @test worst_fast > 0  # the loop ran and measured something
        # Recorded so that a run on another platform shows what it observed.
        @info "Leaf likelihood error against the 512-bit reference" worst_fast worst_slow worst_dense
    end

    @testset "sufficient statistics against the high-precision reference" begin
        rng = StableRNG(11)
        worst_mean = 0.0
        worst_m2 = 0.0
        worst_sum = 0.0
        for trial in 1:300
            n = rand(rng, 1:400)
            center = randn(rng) * exp(8 * randn(rng))
            spread = exp(8 * randn(rng))
            r = center .+ spread .* randn(rng, n)
            stats = leaf_sufficient_stats(r)
            mean_big, m2_big, sum_big, sumsq_big, abs_sum_big = setprecision(BigFloat, 512) do
                rb = BigFloat.(r)
                mb = sum(rb) / n
                (mb, sum(abs2, rb .- mb), sum(rb), sum(abs2, rb), sum(abs, rb))
            end
            @test stats.n == n
            # A sum can cancel, so its error is measured against Σ|r|.
            worst_sum = max(worst_sum, Float64(abs(stats.sum - sum_big) / abs_sum_big))
            @test Float64(abs(stats.sumsq - sumsq_big) / sumsq_big) <= 4 * eps()
            worst_mean = max(worst_mean, Float64(abs(stats.mean - mean_big) / (abs_sum_big / n)))
            if n > 1 && m2_big > 0
                worst_m2 = max(worst_m2, Float64(abs(stats.m2 - m2_big) / m2_big))
            else
                @test stats.m2 == 0
            end
        end
        # Observed relative errors: sum 1.0e-16, mean 1.1e-16, centered sum
        # of squares 1.4e-16, each about half of eps = 2.2e-16.
        @test worst_sum <= 2 * eps()
        @test worst_mean <= 2 * eps()
        @test worst_m2 <= 2 * eps()
        @info "Sufficient statistics, maximum relative error" worst_sum worst_mean worst_m2

        # Large and nearly constant: the centered sum of squares keeps its
        # full relative accuracy although it is 1e-18 of the sum of squares.
        r = 1.0e6 .+ 1.0e-3 .* randn(rng, 500)
        stats = leaf_sufficient_stats(r)
        m2_big = setprecision(BigFloat, 512) do
            rb = BigFloat.(r)
            sum(abs2, rb .- sum(rb) / length(rb))
        end
        @test Float64(abs(stats.m2 - m2_big) / m2_big) <= 2 * eps()
        naive_m2 = sum(abs2, r) - sum(r)^2 / length(r)
        @test Float64(abs(naive_m2 - m2_big) / m2_big) > 0.01  # what is being avoided

        # Exactly constant residuals have a centered sum of squares of exactly
        # zero, never a small negative number.
        for value in (0.1, 0.3, 1 / 3, 1.0e10 / 3, -7.3e-5), n in (1, 2, 3, 7, 64, 1000)
            constant = leaf_sufficient_stats(fill(value, n))
            @test constant.m2 >= 0
            @test constant.m2 <= 4 * eps() * n * value^2
            @test isapprox(constant.mean, value; rtol = 2 * eps())
        end
    end

    @testset "indexed path equals the subset" begin
        rng = StableRNG(5)
        r = randn(rng, 200)
        for indices in (
                collect(1:200), [7], [3, 3, 3], collect(200:-3:1), 5:60,
                rand(rng, 1:200, 37), UInt8[1, 9, 200], Int32[4, 5],
            )
            direct = leaf_sufficient_stats(r, indices)
            copied = leaf_sufficient_stats(r[indices])
            @test direct === copied
        end
        @test leaf_sufficient_stats(r) === leaf_sufficient_stats(r, eachindex(r))
        @test leaf_sufficient_stats(view(r, 10:50)) === leaf_sufficient_stats(r, 10:50)
        # An index outside the residual vector is an error, not a wild read.
        @test_throws BoundsError leaf_sufficient_stats(r, [1, 201])
        # Reading does not modify the residuals.
        before = copy(r)
        leaf_sufficient_stats(r, 1:100)
        @test r == before
    end

    @testset "slow and optimized forms agree over a randomized sweep" begin
        # Variances over about 30 orders of magnitude, means and spreads over
        # about 15. Tolerances, in eps(scale): 16 for the optimized form and 8
        # for the reference form against the BigFloat value, 24 between the
        # two. Observed maxima over these 3000 cases: 7.9 (optimized), 3.2
        # (reference), 11.0 (between).
        rng = StableRNG(7)
        worst_fast = 0.0
        worst_slow = 0.0
        worst_between = 0.0
        for trial in 1:3000
            n = rand(rng, 1:60)
            v = exp(6 * randn(rng))
            tau2 = exp(6 * randn(rng))
            r = randn(rng) * exp(3 * randn(rng)) .+ exp(3 * randn(rng)) .* randn(rng, n)
            reference, scale = m1_big_log_marginal(r, v, tau2)
            fast = leaf_log_marginal(leaf_sufficient_stats(r), v, tau2)
            slow = leaf_log_marginal_reference(r, v, tau2)
            unit = eps(Float64(scale))
            worst_fast = max(worst_fast, m1_scaled_error(fast, reference, scale))
            worst_slow = max(worst_slow, m1_scaled_error(slow, reference, scale))
            worst_between = max(worst_between, abs(fast - slow) / unit)
        end
        @test worst_fast <= 16
        @test worst_slow <= 8
        @test worst_between <= 24
        @info "Randomized sweep, errors in eps(scale)" worst_fast worst_slow worst_between

        # Conditional mean and variance, same sweep design. The mean is
        # compared on the scale tau2 Σ|r| / (v + n tau2), because the sum of
        # the residuals can cancel. Observed maxima, in eps:
        # variance 1.7, mean 3.5.
        rng = StableRNG(8)
        worst_variance = 0.0
        worst_mean = 0.0
        for trial in 1:2000
            n = rand(rng, 0:60)
            v = exp(6 * randn(rng))
            tau2 = exp(6 * randn(rng))
            r = randn(rng) .+ exp(2 * randn(rng)) .* randn(rng, n)
            fast = leaf_conditional(leaf_sufficient_stats(r), v, tau2)
            slow = leaf_conditional_reference(r, v, tau2)
            worst_variance = max(
                worst_variance,
                abs(fast.variance - slow.variance) / slow.variance / eps()
            )
            mean_scale = tau2 * sum(abs, r; init = 0.0) / (v + n * tau2)
            n > 0 && (worst_mean = max(worst_mean, abs(fast.mean - slow.mean) / mean_scale / eps()))
            n == 0 && @test fast.mean == 0 && slow.mean == 0
        end
        @test worst_variance <= 4
        @test worst_mean <= 8
        @info "Conditional mean and variance, optimized against reference, in eps" worst_variance worst_mean
    end

    @testset "dense-covariance reference over randomized moderate cases" begin
        # Well-conditioned covariances, where the dense factorization is a
        # trustworthy reference. Observed maximum relative difference: 1.5e-14.
        rng = StableRNG(2)
        worst = 0.0
        for trial in 1:1500
            n = rand(rng, 1:40)
            v = exp(randn(rng))
            tau2 = exp(randn(rng))
            r = randn(rng) .+ randn(rng, n)
            dense = m1_dense_log_marginal(r, v, tau2)
            fast = leaf_log_marginal(leaf_sufficient_stats(r), v, tau2)
            slow = leaf_log_marginal_reference(r, v, tau2)
            worst = max(worst, abs(fast - dense) / abs(dense), abs(slow - dense) / abs(dense))
        end
        @test worst <= 6.0e-14
        @info "Dense-covariance reference, maximum relative difference" worst
    end

    @testset "the centered form survives cancellation that the naive form does not" begin
        # Residuals near 1000 with spread 0.01, v = 1e-4, tau2 = 1. The bracket
        # Q - tau2 S^2 / (v + n tau2) is about 0.2, the difference of two
        # numbers near 1e9: the naive form keeps about seven digits of it.
        rng = StableRNG(20261127)
        r = 1.0e3 .+ 1.0e-2 .* randn(rng, 1000)
        v, tau2 = 1.0e-4, 1.0
        reference, _ = m1_big_log_marginal(r, v, tau2)
        exact = Float64(reference)
        fast = leaf_log_marginal(leaf_sufficient_stats(r), v, tau2)
        slow = leaf_log_marginal_reference(r, v, tau2)
        naive = m1_naive_log_marginal(r, v, tau2)
        # Observed: the optimized form is off by one ulp (5.8e-11), the
        # reference form by less than half an ulp, and the naive form by
        # 9.0e-3, about 1.5e8 ulps.
        @info "Cancellation case, absolute errors" fast_error = abs(fast - exact) slow_error =
            abs(slow - exact) naive_error = abs(naive - exact) ulp = eps(exact)
        @test abs(fast - exact) <= 4 * eps(exact)
        @test abs(slow - exact) <= 4 * eps(exact)
        @test abs(naive - exact) >= 1.0e4 * eps(exact)
        # The assertion the naive form fails:
        @test !(abs(naive - exact) <= 4 * eps(exact))
        # An error of this size matters: it is compared with log-uniform
        # variates in a Metropolis-Hastings acceptance step.
        @test abs(naive - exact) > 1.0e-6
        @test abs(fast - exact) < 1.0e-9
    end

    @testset "a substantially negative bracket is an invalid state, not clamped" begin
        # Sums that no data set can produce: Q < S^2 / n.
        impossible = LeafSufficientStats(4, 4.0, 3.0)
        @test impossible.m2 == -1.0
        @test_throws BART.NumericalStateError leaf_log_marginal(impossible, 1.0, 0.25)
        @test_throws BART.NumericalStateError BART._leaf_log_marginal_sums(4, 40.0, 3.0, 1.0e-8, 1.0)
        message = try
            leaf_log_marginal(impossible, 1.0, 0.25)
        catch err
            sprint(showerror, err)
        end
        @test occursin("NumericalStateError", message)
        @test occursin("m2 = -1.0", message)
        @test occursin("n = 4", message)

        # A negative value of rounding size is tolerated and treated as zero:
        # the tied fixture's sums give m2 = 0.36 - 1.2^2/4, which is not
        # exactly zero in floating point.
        tied = LeafSufficientStats(4, 1.2, 0.36)
        @test abs(tied.m2) <= 4 * eps()
        @test isfinite(leaf_log_marginal(tied, 0.01, 0.5))
        slightly_negative = BART._leaf_stats_unchecked(4, 1.2, 0.36, 0.3, -1.0e-17)
        zero_m2 = BART._leaf_stats_unchecked(4, 1.2, 0.36, 0.3, 0.0)
        @test leaf_log_marginal(slightly_negative, 0.01, 0.5) ==
            leaf_log_marginal(zero_m2, 0.01, 0.5)
        # The threshold is sqrt(eps) * Q; just beyond it is an error.
        beyond = BART._leaf_stats_unchecked(4, 1.2, 0.36, 0.3, -2 * sqrt(eps()) * 0.36)
        @test_throws BART.NumericalStateError leaf_log_marginal(beyond, 0.01, 0.5)
    end

    @testset "argument validation" begin
        stats = leaf_sufficient_stats([0.1, 0.2])
        for (v, tau2) in (
                (0.0, 1.0), (-1.0, 1.0), (1.0, 0.0), (1.0, -2.0), (NaN, 1.0),
                (1.0, NaN), (Inf, 1.0), (1.0, Inf),
            )
            @test_throws ArgumentError leaf_log_marginal(stats, v, tau2)
            @test_throws ArgumentError leaf_log_marginal_reference([0.1, 0.2], v, tau2)
            @test_throws ArgumentError leaf_conditional(stats, v, tau2)
            @test_throws ArgumentError leaf_conditional_reference([0.1, 0.2], v, tau2)
            @test_throws ArgumentError BART._leaf_log_marginal_sums(2, 0.3, 0.05, v, tau2)
            # Rejected for an empty leaf too.
            @test_throws ArgumentError leaf_log_marginal(leaf_sufficient_stats(Float64[]), v, tau2)
        end
        message = try
            leaf_log_marginal(stats, -1.0, 0.25)
        catch err
            sprint(showerror, err)
        end
        @test occursin("v = -1.0", message)
        @test occursin("tau2 = 0.25", message)

        @test_throws ArgumentError LeafSufficientStats(-1, 0.0, 0.0)
        @test_throws ArgumentError LeafSufficientStats(0, 1.0, 1.0)
        @test_throws ArgumentError LeafSufficientStats(2, 1.0, -1.0)
        @test_throws ArgumentError LeafSufficientStats(2, NaN, 1.0)
        @test_throws ArgumentError LeafSufficientStats(2, 1.0, Inf)
        @test LeafSufficientStats(2, 1, 1) isa LeafSufficientStats{Float64}
        @test LeafSufficientStats(2, 1.0f0, 1.0f0) isa LeafSufficientStats{Float32}

        @test_throws ArgumentError noise_variance_conditional(0.0, 0.5, 4, 2.5)
        @test_throws ArgumentError noise_variance_conditional(-3.0, 0.5, 4, 2.5)
        @test_throws ArgumentError noise_variance_conditional(3.0, 0.0, 4, 2.5)
        @test_throws ArgumentError noise_variance_conditional(3.0, 0.5, -1, 2.5)
        @test_throws ArgumentError noise_variance_conditional(3.0, 0.5, 4, -2.5)
        @test_throws ArgumentError noise_variance_conditional(3.0, 0.5, 4, NaN)
        @test_throws ArgumentError noise_variance_conditional(3.0, Inf, 4, 2.5)
        @test_throws ArgumentError noise_variance_conditional(NaN, 0.5, 4, 2.5)
        message = try
            noise_variance_conditional(3.0, 0.5, 4, -2.5)
        catch err
            sprint(showerror, err)
        end
        @test occursin("-2.5", message)
    end

    @testset "Float32 path" begin
        rng = StableRNG(3)
        worst_fast = 0.0
        worst_slow = 0.0
        for trial in 1:1000
            n = rand(rng, 1:60)
            v = Float32(exp(2 * randn(rng)))
            tau2 = Float32(exp(2 * randn(rng)))
            r = Float32.(randn(rng) .+ randn(rng, n))
            stats = leaf_sufficient_stats(r)
            fast = leaf_log_marginal(stats, v, tau2)
            slow = leaf_log_marginal_reference(r, v, tau2)
            @test fast isa Float32
            @test slow isa Float32
            reference, scale = m1_big_log_marginal(r, v, tau2)
            worst_fast = max(worst_fast, m1_scaled_error(fast, reference, scale))
            worst_slow = max(worst_slow, m1_scaled_error(slow, reference, scale))
        end
        # Observed maxima, in eps(Float32 scale): 2.7 (optimized) and
        # 1.7 (reference).
        @test worst_fast <= 6
        @test worst_slow <= 6
        @info "Float32 sweep, errors in eps(scale)" worst_fast worst_slow
        stats = leaf_sufficient_stats(Float32[0.75])
        conditional = leaf_conditional(stats, 1.0f0, 0.25f0)
        @test conditional isa @NamedTuple{mean::Float32, variance::Float32}
        @test conditional.mean ≈ 0.15f0
        @test conditional.variance ≈ 0.2f0
        # Mixed argument types are converted to the type of the statistics.
        @test leaf_log_marginal(stats, 1, 0.25) isa Float32
        @test leaf_conditional(stats, 1.0, 0.25) isa @NamedTuple{mean::Float32, variance::Float32}
        @test noise_variance_conditional(3.0f0, 0.5f0, 4, 2.5f0) === (shape = 3.5f0, scale = 2.0f0)
    end

    @testset "type stability and allocations (T8)" begin
        r = randn(StableRNG(1), 257)
        indices = collect(3:2:201)
        node_range = 10:120
        stats = leaf_sufficient_stats(r)
        for T in (Float64, Float32)
            rt = T.(r)
            st = leaf_sufficient_stats(rt)
            v, tau2 = T(0.3), T(0.01)
            @test (@inferred leaf_sufficient_stats(rt)) isa LeafSufficientStats{T}
            @test (@inferred leaf_sufficient_stats(rt, indices)) isa LeafSufficientStats{T}
            @test (@inferred leaf_sufficient_stats(rt, node_range)) isa LeafSufficientStats{T}
            @test (@inferred leaf_log_marginal(st, v, tau2)) isa T
            @test (@inferred leaf_log_marginal_reference(rt, v, tau2)) isa T
            @test (@inferred leaf_conditional(st, v, tau2)) isa
                @NamedTuple{mean::T, variance::T}
            @test (@inferred leaf_conditional_reference(rt, v, tau2)) isa
                @NamedTuple{mean::T, variance::T}
            @test (@inferred draw_leaf_mean(StableRNG(1), st, v, tau2)) isa T
            @test (@inferred noise_variance_conditional(T(3), T(0.5), 4, T(2.5))) isa
                @NamedTuple{shape::T, scale::T}
            @test (@inferred draw_noise_variance(StableRNG(1), T(3), T(0.5), 4, T(2.5))) isa T
            @test (@inferred BART._rand_gamma(StableRNG(1), T(0.4))) isa T
        end
        @test isbitstype(LeafSufficientStats{Float64})

        # Zero allocations after warm-up. Each measurement is wrapped in a
        # function so that no global is touched inside the measured call.
        likelihood_allocations(st, v, tau2) = @allocated leaf_log_marginal(st, v, tau2)
        conditional_allocations(st, v, tau2) = @allocated leaf_conditional(st, v, tau2)
        stats_allocations(x) = @allocated leaf_sufficient_stats(x)
        indexed_allocations(x, idx) = @allocated leaf_sufficient_stats(x, idx)
        function chained_allocations(x, idx, v, tau2)
            return @allocated leaf_log_marginal(leaf_sufficient_stats(x, idx), v, tau2)
        end
        draw_allocations(rng, st, v, tau2) = @allocated draw_leaf_mean(rng, st, v, tau2)
        rng = StableRNG(9)
        view_of_r = view(r, 5:90)
        for warm_up in 1:2
            likelihood_allocations(stats, 0.3, 0.01)
            conditional_allocations(stats, 0.3, 0.01)
            stats_allocations(r)
            stats_allocations(view_of_r)
            indexed_allocations(r, indices)
            indexed_allocations(r, node_range)
            chained_allocations(r, indices, 0.3, 0.01)
            draw_allocations(rng, stats, 0.3, 0.01)
        end
        @test likelihood_allocations(stats, 0.3, 0.01) == 0
        @test conditional_allocations(stats, 0.3, 0.01) == 0
        @test stats_allocations(r) == 0
        @test stats_allocations(view_of_r) == 0
        @test indexed_allocations(r, indices) == 0
        @test indexed_allocations(r, node_range) == 0
        @test chained_allocations(r, indices, 0.3, 0.01) == 0
        @test draw_allocations(rng, stats, 0.3, 0.01) == 0
    end
end
