# M5: the probit outcome (src/outcomes.jl, src/outcome_predict.jl).
#
# - The truncated-normal sampler against the analytic mean and variance of a
#   standard normal truncated below at `a`, from moderate to far tails
#   (a = 1e3 and 1e8), computed in 256-bit arithmetic; every draw lies above
#   `a`. Each comparison passes within 5 standard errors of the sample mean
#   or variance (the standard error of the variance from the sample fourth
#   central moment), with a bound on each standard error; seeds fixed.
# - The full sampler against the exact posterior of tiny problems
#   (m5_probit_reference.jl, composite Gauss-Legendre quadrature validated
#   by doubling the panels): structure-state frequencies and the class
#   probability at three probes, one tree with no depth limit and two trees
#   of depth at most one. Batch means as in test_sampler_exact.jl (60
#   batches, 5 standard errors, a bound on each standard error).
# - Configuration, labels, offset handling and the quantities `predict`,
#   `predict_latent`, `class_probabilities` and `posterior_predictive` return.
# - Simulated data: test-set log loss below that of the base rate and
#   calibration of the posterior mean probability by bins (`BART_TEST_LONG`
#   adds seeds).

using StableRNGs: StableRNG
using SpecialFunctions: erfc

const M5P_BATCHES = 60
const M5P_Z = 5.0

# Mean and variance of N(0, 1) truncated to (a, Inf), in BigFloat: with the
# hazard h = phi(a) / Q(a), the mean is h and the variance 1 + a h - h^2.
# For a >= 30 the tail probability is replaced by its asymptotic series
# Q(a) / phi(a) = (1/a) sum_k (-1)^k (2k - 1)!! / a^(2k), whose truncation
# error is below the first omitted term (below 1e-40 relative at a = 30
# with 12 terms).
function m5p_truncated_moments(a::Float64)
    return setprecision(BigFloat, 256) do
        A = big(a)
        h = if a < 30
            phi = exp(-A^2 / 2) / sqrt(2 * big(pi))
            q = erfc(A / sqrt(big(2))) / 2
            phi / q
        else
            ratio = big(0)
            term = 1 / A
            for k in 0:12
                ratio += term
                term *= -(2k + 1) / A^2
            end
            1 / ratio
        end
        return (mean = h, variance = 1 + A * h - h^2)
    end
end

function m5p_probit_case(
        name, X, labels, probes; m, offset, k = 2.0, max_depth = nothing,
        alpha = 0.95, beta = 1.0
    )
    sampler = BARTSampler(
        X, labels; outcome = ProbitOutcome(; offset = offset),
        ntrees = m, k = k, max_depth = max_depth, alpha = alpha, beta = beta, seed = 0
    )
    support = TreeReference.Support(
        Matrix{Float64}(X), deepcopy(sampler.data.cutpoints),
        alpha, beta, max_depth, 1, ones(size(X, 2))
    )
    tau2 = (3 / (k * sqrt(m)))^2
    bits = Bool.(labels)
    # Quadrature panels (16 nodes each); the finer rule must agree.
    # One tree: 40 and 80 panels, agreeing to 1e-12. Two trees: the outer
    # integral is two-dimensional, so 8 and 12 panels, agreeing to 1e-6; the
    # batch-means standard errors below are at least of order 1e-3, so a
    # reference error under 1e-6 moves a comparison by less than 0.001 of a
    # standard error.
    panels = m == 1 ? (40, 80) : (8, 12)
    reference = ProbitReference.posterior(
        support, bits, offset, tau2, m, probes;
        nodes = panels[1]
    )
    fine = ProbitReference.posterior(
        support, bits, offset, tau2, m, probes;
        nodes = panels[2]
    )
    quadrature_tol = m == 1 ? 1.0e-12 : 1.0e-6
    return (
        name = name, X = X, labels = labels, probes = probes, m = m, offset = offset,
        k = k, max_depth = max_depth, alpha = alpha, beta = beta, reference = reference,
        fine = fine, tau2 = tau2, quadrature_tol = quadrature_tol,
    )
end

function m5p_chain(case, seed; batch_length)
    sampler = BARTSampler(
        case.X, case.labels; outcome = ProbitOutcome(; offset = case.offset),
        ntrees = case.m, k = case.k, max_depth = case.max_depth, alpha = case.alpha,
        beta = case.beta, seed = seed
    )
    reference = case.reference
    tree_index = Dict(TreeReference.key(tree) => i for (i, tree) in enumerate(reference.trees))
    state_index = Dict(state => i for (i, state) in enumerate(reference.states))
    nstates = length(reference.states)
    nprobes = size(case.probes, 1)
    sample!(sampler, 1_000)
    means = zeros(M5P_BATCHES, nstates + nprobes)
    for batch in 1:M5P_BATCHES
        for _ in 1:batch_length
            sample!(sampler, 1)
            state = Tuple(tree_index[tree_key(t.tree)] for t in sampler.trees)
            means[batch, state_index[state]] += 1
            f = predict(sampler, case.probes)
            for q in 1:nprobes
                means[batch, nstates + q] += ProbitReference.normal_cdf(case.offset + f[q])
            end
        end
    end
    means ./= batch_length
    @test validate_sampler(sampler)
    return means
end

function m5p_logloss(p, y)
    return -sum(
        yi == 1 ? log(max(pi, 1.0e-15)) : log(max(1 - pi, 1.0e-15))
            for (pi, yi) in zip(p, y)
    ) / length(y)
end

@testset "Probit outcome" begin

    @testset "truncated normal: analytic moments and far tails" begin
        n = 200_000
        for (index, a) in enumerate((-6.0, -1.0, 0.0, 0.3, 1.0, 3.0, 8.0, 40.0, 1.0e3, 1.0e8))
            rng = StableRNG(100 + index)
            # The excess over `a` is drawn directly, so that the far-tail
            # draws keep their digits (a + excess rounds to a at a = 1e8).
            d = [BART._rand_normal_excess(rng, a) for _ in 1:n]
            @test all(>(0), d)
            @test all(x -> x >= a, a .+ d)
            exact = m5p_truncated_moments(a)
            moments = m3_moments(d)
            expected_mean = Float64(exact.mean - big(a))
            @test abs(moments.mean - expected_mean) <= M5P_Z * moments.mean_se
            @test moments.mean_se <= 0.01 * max(expected_mean, 1.0e-300) + 1.0e-3 * (a <= 0)
            @test abs(moments.variance - Float64(exact.variance)) <=
                M5P_Z * moments.variance_se
        end
        # The latent of a label: above zero for one, at or below zero for zero.
        rng = StableRNG(7)
        @test all(BART._draw_probit_latent(rng, true, -40.0) > 0 for _ in 1:1000)
        @test all(BART._draw_probit_latent(rng, false, 40.0) <= 0 for _ in 1:1000)
        @test all(BART._draw_probit_latent(rng, false, 1.0e9) <= 0 for _ in 1:1000)
    end

    @testset "configuration, labels and offset" begin
        X = reshape(collect(0.0:1.0:9.0), 10, 1)
        y = [0, 0, 0, 1, 0, 1, 1, 1, 1, 1]
        sampler = BARTSampler(X, y; outcome = ProbitOutcome(), seed = 1)
        @test sampler.model isa ProbitModelConfig
        @test sampler.model.offset == BART._normal_quantile(0.6)
        @test sampler.model.offset_source === :normal_quantile_of_mean
        @test sampler.model.ntrees == 50
        @test sampler.tau2 ≈ (3 / (2 * sqrt(50)))^2
        @test sampler.sigma2 == 1
        @test isnan(sampler.sigest) && sampler.sigest_method === :not_applicable
        @test BARTSampler(
            X, Bool.(y); outcome = ProbitOutcome(; offset = 0.2),
            seed = 1
        ).model.offset == 0.2
        @test_throws ArgumentError BARTSampler(
            X, [0, 1, 2, 0, 1, 1, 0, 0, 1, 1];
            outcome = ProbitOutcome()
        )
        @test_throws ArgumentError BARTSampler(X, fill(1, 10); outcome = ProbitOutcome())
        @test_throws ArgumentError BARTSampler(X, y; outcome = ProbitOutcome(), sigest = 1.0)
        @test_throws BART.NotImplementedError BARTSampler(
            X, y; outcome = ProbitOutcome(),
            weights = ones(10)
        )
        # The latent variance is never sampled.
        sample!(sampler, 20)
        @test sampler.sigma2 == 1 && validate_sampler(sampler)
        # Fingerprints: the probit format, and a change of offset changes it.
        config = sampler.model
        @test startswith(BART._canonical_string(config), "{\"format\":\"bart-probit-model/1\"")
        other = BARTSampler(X, y; outcome = ProbitOutcome(; offset = 0.0), seed = 1).model
        @test model_fingerprint(config) != model_fingerprint(other)
        @test_throws ArgumentError GaussianModelConfig(;
            response_offset = 0.0,
            response_scale = 1.0, sigest_transformed = 0.25, lambda = 0.012,
            cutpoints_sha256 = "0"^64, features_sha256 = "f"^64,
            likelihood = :probit_bernoulli
        )

        fit = bart(
            X, y; outcome = ProbitOutcome(), ntrees = 5, nburn = 10, nsave = 20, seed = 3,
            retain = (:trees, :fitted)
        )
        @test fit.model isa ProbitModelConfig
        @test_throws ArgumentError sigma(fit)
        @test size(fit.sigma) == (0, 0)
        probability = predict(fit, X; draws = true)
        latent = predict_latent(fit, X; draws = true)
        @test probability ≈ ProbitReference.normal_cdf.(latent)
        @test predict(fit, X) ≈ vec(sum(probability; dims = (1, 2))) ./ 20
        @test fitted(fit) ≈ predict(fit, X)
        @test fit.fitted_draws ≈ probability
        summary = class_probabilities(fit, X; level = 0.9)
        @test summary.probability ≈ predict(fit, X)
        @test all(summary.lower .<= summary.probability .<= summary.upper)
        outcomes = posterior_predictive(fit, X; rng = StableRNG(1))
        @test all(in((0.0, 1.0)), outcomes)
        @test_throws ArgumentError predictive_interval(fit, X)
        gaussian = bart(X, Float64.(y); ntrees = 5, nburn = 5, nsave = 5, seed = 1)
        @test_throws ArgumentError class_probabilities(gaussian, X)
        @test_throws ArgumentError predict_latent(gaussian, X)
    end

    # One predictor with three values, nine rows; supplied offset.
    X9 = reshape([0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0], 9, 1)
    labels9 = [0, 0, 1, 0, 1, 1, 1, 1, 0]
    probes9 = reshape([-1.0, 1.2, 5.0], 3, 1)
    cases = [
        m5p_probit_case(
            "one tree, no depth limit", X9, labels9, probes9; m = 1,
            offset = 0.3, k = 1.0
        ),
        m5p_probit_case(
            "two trees, max_depth = 1", X9, labels9, probes9; m = 2,
            offset = -0.2, k = 1.0, max_depth = 1
        ),
    ]

    @testset "exact reference: $(case.name)" for case in cases
        # The quadrature has converged: doubling the panels changes nothing.
        @test maximum(abs, case.reference.probabilities .- case.fine.probabilities) <=
            case.quadrature_tol
        @test maximum(abs, case.reference.probe_mean .- case.fine.probe_mean) <=
            case.quadrature_tol
        @test isapprox(sum(case.reference.probabilities), 1.0; atol = 1.0e-12)
        exact = vcat(case.reference.probabilities, case.reference.probe_mean)
        worst = 0.0
        for seed in 1:2
            means = m5p_chain(case, seed; batch_length = case.m == 1 ? 3_000 : 2_000)
            estimate, mcse = m3_batch_summary(means)
            for j in eachindex(exact)
                @test mcse[j] < 0.01
                exact[j] > 1.0e-3 && @test mcse[j] > 0
                z = abs(estimate[j] - exact[j]) / max(mcse[j], 1.0e-12)
                worst = max(worst, z)
                @test abs(estimate[j] - exact[j]) <= M5P_Z * mcse[j]
            end
        end
        REFERENCE_MODE.progress && println(
            stderr, "  probit exact, ", case.name,
            ": worst |z| ", round(worst; digits = 2)
        )
    end

    @testset "simulated data: log loss and calibration" begin
        seeds = lowercase(get(ENV, "BART_TEST_LONG", "false")) == "true" ? (1:5) : (1:2)
        for seed in seeds
            rng = StableRNG(500 + seed)
            n, ntest, p = 600, 2000, 5
            X = rand(rng, n, p)
            Xtest = rand(rng, ntest, p)
            latent(x) = 1.5 * sin(pi * x[1]) + 1.2 * (x[2] - 0.5) - 0.8
            truth = [ProbitReference.normal_cdf(latent(view(X, i, :))) for i in 1:n]
            truth_test = [ProbitReference.normal_cdf(latent(view(Xtest, i, :))) for i in 1:ntest]
            y = Int.(rand(rng, n) .< truth)
            ytest = Int.(rand(rng, ntest) .< truth_test)
            fit = bart(
                X, y; outcome = ProbitOutcome(), ntrees = 50, nburn = 300, nsave = 300,
                seed = seed
            )
            estimate = predict(fit, Xtest)
            model_loss = m5p_logloss(estimate, ytest)
            base = sum(y) / n
            base_loss = m5p_logloss(fill(base, ntest), ytest)
            oracle_loss = m5p_logloss(truth_test, ytest)
            # The fit must beat the base rate clearly and come close to the
            # true probabilities: an excess log loss of 0.05 nats over the
            # oracle is a fifth of the gap between oracle and base rate here.
            @test model_loss < base_loss - 0.05
            @test model_loss - oracle_loss < 0.05
            # Calibration on the test set: five bins of the estimate; the
            # observed frequency within 4.5 binomial standard errors of the
            # mean estimate (about 4e-5 two-sided per bin under calibration).
            edges = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
            for b in 1:5
                members = findall(
                    p -> edges[b] <= p < edges[b + 1] || (b == 5 && p == 1.0),
                    estimate
                )
                length(members) >= 50 || continue
                predicted = sum(estimate[members]) / length(members)
                observed = sum(ytest[members]) / length(members)
                se = sqrt(predicted * (1 - predicted) / length(members))
                @test abs(observed - predicted) <= 4.5 * se
            end
            REFERENCE_MODE.progress && println(
                stderr, "  probit simulation seed ", seed,
                ": log loss ", round(model_loss; digits = 4), " (oracle ",
                round(oracle_loss; digits = 4), ", base rate ", round(base_loss; digits = 4),
                ")"
            )
        end
    end
end
