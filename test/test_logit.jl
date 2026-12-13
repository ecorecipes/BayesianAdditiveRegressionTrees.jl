# M8: the logit outcome (src/logit.jl).
#
# - The Polya-Gamma sampler PG(1, c) against its analytic mean, variance and
#   Laplace transform at one point, for c from 0 to 30 (closed forms from the
#   definition of PG as an infinite convolution of gammas, Polson, Scott and
#   Windle 2013; the mean and variance are also checked against the series
#   itself). Each comparison within 5 standard errors, with a bound on the
#   standard error; seeds fixed.
# - The full sampler against the exact posterior of tiny one-tree problems
#   (m8_binary_reference.jl with the logistic link, quadrature validated by
#   doubling the panels): structure frequencies and the class probability at
#   three probes, under the default prior and under the globally conditioned
#   prior with min_leaf_n = 2. Batch means, 5 standard errors.
# - Configuration, labels, offsets, fingerprints, the quantities predict,
#   predict_latent, class_probabilities and posterior_predictive return,
#   refusals, serialization.
# - Simulated data: log loss and calibration (`BART_TEST_LONG` adds seeds).

using StableRNGs: StableRNG

const M8L_BATCHES = 60
const M8L_Z = 5.0

# The mean and variance of PG(1, c) from the series
# omega = (1 / (2 pi^2)) sum_k g_k / ((k - 1/2)^2 + c^2 / (4 pi^2)), g_k
# standard exponential: E = sum_k a_k, Var = sum_k a_k^2 with
# a_k = 1 / (2 pi^2 ((k - 1/2)^2 + d)), d = c^2 / (4 pi^2). The tails beyond
# K terms are bounded by the integrals of the summands (below 1e-7 and 1e-20
# for K = 10^6).
function m8l_series_moments(c)
    d = c^2 / (4 * pi^2)
    mean = 0.0
    var = 0.0
    for k in 1:1_000_000
        a = 1 / (2 * pi^2 * ((k - 0.5)^2 + d))
        mean += a
        var += a^2
    end
    return mean, var
end

m8l_mean(c) = c == 0 ? 0.25 : tanh(c / 2) / (2c)
m8l_var(c) = c == 0 ? 1 / 24 : (sinh(c) - c) / (4 * c^3 * cosh(c / 2)^2)
# E[exp(-s omega)] = cosh(c / 2) / cosh(sqrt((s + c^2 / 2) / 2)).
m8l_laplace(c, s) = cosh(c / 2) / cosh(sqrt((s + c^2 / 2) / 2))

function m8l_case(
        name, X, labels, probes; offset, k = 1.0, alpha = 0.95, beta = 1.0,
        tau_numerator = 6.0, policy = (;)
    )
    outcome = LogitOutcome(; offset = offset, tau_numerator = tau_numerator)
    sampler = BARTSampler(
        X, labels; outcome = outcome, ntrees = 1, k = k, alpha = alpha,
        beta = beta, seed = 0, policy...
    )
    cuts = deepcopy(sampler.data.cutpoints)
    p = size(X, 2)
    support = TreeReference.Support(Matrix{Float64}(X), cuts, alpha, beta, nothing, 1, ones(p))
    enumerated = if isempty(policy)
        TreeReference.enumerate_trees(support)
    else
        grid = GridTreeReference.Support(
            Matrix{Float64}(X), cuts, alpha, beta, nothing,
            policy.min_leaf_n, ones(p), false, 0, 1.0
        )
        GridTreeReference.enumerate_trees(grid)
    end
    tau2 = (tau_numerator / k)^2
    bits = Bool.(labels)
    reference = BinaryReference.posterior(
        support, bits, offset, tau2, probes;
        cdf = BinaryReference.logistic_cdf, nodes = 40, enumerated = enumerated
    )
    fine = BinaryReference.posterior(
        support, bits, offset, tau2, probes;
        cdf = BinaryReference.logistic_cdf, nodes = 80, enumerated = enumerated
    )
    return (
        name = name, X = X, labels = labels, probes = probes, offset = offset, k = k,
        alpha = alpha, beta = beta, outcome = outcome, policy = policy,
        reference = reference, fine = fine,
    )
end

function m8l_chain(case, seed; batch_length)
    sampler = BARTSampler(
        case.X, case.labels; outcome = case.outcome, ntrees = 1,
        k = case.k, alpha = case.alpha, beta = case.beta, seed = seed, case.policy...
    )
    reference = case.reference
    tree_index = Dict(TreeReference.key(tree) => i for (i, tree) in enumerate(reference.trees))
    ntrees_support = length(reference.trees)
    nprobes = size(case.probes, 1)
    sample!(sampler, 1_000)
    means = zeros(M8L_BATCHES, ntrees_support + nprobes)
    for batch in 1:M8L_BATCHES
        for _ in 1:batch_length
            sample!(sampler, 1)
            means[batch, tree_index[tree_key(sampler.trees[1].tree)]] += 1
            f = predict(sampler, case.probes)
            for q in 1:nprobes
                means[batch, ntrees_support + q] +=
                    BinaryReference.logistic_cdf(case.offset + f[q])
            end
        end
    end
    means ./= batch_length
    @test validate_sampler(sampler)
    return means
end

m8l_logloss(p, y) = -sum(
    yi == 1 ? log(max(pi, 1.0e-15)) : log(max(1 - pi, 1.0e-15))
        for (pi, yi) in zip(p, y)
) / length(y)

@testset "Logit outcome" begin
    @testset "Polya-Gamma PG(1, c): analytic moments" begin
        # The closed forms equal the defining series.
        for c in (0.0, 0.3, 2.0, 7.5)
            mean, var = m8l_series_moments(c)
            @test isapprox(mean, m8l_mean(c); rtol = 1.0e-6)
            @test isapprox(var, m8l_var(c); rtol = 1.0e-9)
        end
        worst = 0.0
        for (index, c) in enumerate(
                (
                    0.0, 0.1, 0.5, 1.0, 1.5625, 2.0, 3.5, 7.0, 15.0, 30.0,
                    -2.5,
                )
            )
            rng = StableRNG(8100 + index)
            n = 200_000
            x = [BART._rand_polya_gamma(rng, c) for _ in 1:n]
            @test all(>(0), x)
            m = sum(x) / n
            centred = x .- m
            v = sum(abs2, centred) / (n - 1)
            se_mean = sqrt(v / n)
            se_var = sqrt((sum(c4 -> c4^4, centred) / n - v^2) / n)
            s = 1.0
            e = exp.(-s .* x)
            ml = sum(e) / n
            se_l = sqrt(sum(abs2, e .- ml) / (n - 1) / n)
            @test se_mean < 0.002 && se_var < 0.002 && se_l < 0.002
            for (estimate, exact, se) in (
                    (m, m8l_mean(c), se_mean), (v, m8l_var(c), se_var),
                    (ml, m8l_laplace(c, s), se_l),
                )
                z = abs(estimate - exact) / se
                worst = max(worst, z)
                @test z <= M8L_Z
            end
        end
        REFERENCE_MODE.progress && println(
            stderr, "  Polya-Gamma moments: worst |z| ",
            round(worst; digits = 2)
        )
    end

    @testset "configuration, labels and offset" begin
        X = reshape(collect(0.0:0.1:1.9), 20, 1)
        y = Int.(vec(X) .> 0.45)
        fit = bart(X, y; outcome = LogitOutcome(), ntrees = 5, nburn = 10, nsave = 10, seed = 1)
        @test fit.model isa LogitModelConfig
        @test fit.model.offset ≈ log(15 / 5)
        @test fit.model.offset_source === :logistic_quantile_of_mean
        @test fit.model.ntrees == 5
        @test BART._leaf_variance(fit.model) ≈ (6 / (2 * sqrt(5)))^2
        @test isempty(fit.sigma) && isnan(fit.sigest) && fit.sigest_method === :not_applicable
        @test startswith(BART._canonical_string(fit.model), "{\"format\":\"bart-logit-model/1\"")
        @test fit.model_fingerprint == model_fingerprint(fit.model)
        # The defaults are binary gbart's: 50 trees, numerator 6, k = 2.
        default = logit_model_config(BARTData(X, Float64.(y)), y)
        @test default.ntrees == 50 && default.tau_numerator == 6.0 && default.k == 2.0
        # The fingerprint changes with every model number.
        other = bart(
            X, y; outcome = LogitOutcome(; tau_numerator = 3.0), ntrees = 5,
            nburn = 10, nsave = 10, seed = 1
        )
        @test other.model_fingerprint != fit.model_fingerprint
        supplied = bart(
            X, y; outcome = LogitOutcome(; offset = 0.0), ntrees = 5, nburn = 10,
            nsave = 10, seed = 1
        )
        @test supplied.model.offset == 0.0 && supplied.model.offset_source === :supplied
        # Probabilities, latents and the posterior predictive.
        probability = predict(fit, X; draws = true)
        latent = predict_latent(fit, X; draws = true)
        @test probability ≈ BinaryReference.logistic_cdf.(latent)
        @test predict(fit, X) ≈ fit.fitted_mean
        @test all(0 .< fit.fitted_mean .< 1)
        summary = class_probabilities(fit, X)
        @test all(summary.lower .<= summary.probability .<= summary.upper)
        outcomes = posterior_predictive(fit, X; rng = StableRNG(3))
        @test all(in((0.0, 1.0)), outcomes)
        # Refusals.
        @test_throws "a logit model has no noise standard deviation" sigma(fit)
        @test_throws "predictive interval" predictive_interval(fit, X)
        @test_throws "sigest must not be given" bart(
            X, y; outcome = LogitOutcome(),
            sigest = 1.0, nburn = 1, nsave = 1, seed = 1
        )
        @test_throws BART.NotImplementedError bart(
            X, y; outcome = LogitOutcome(),
            weights = ones(20), nburn = 1, nsave = 1, seed = 1
        )
        @test_throws "exactly 0 or 1" bart(
            X, y .+ 1; outcome = LogitOutcome(), nburn = 1,
            nsave = 1, seed = 1
        )
        @test_throws "needs both labels" bart(
            X, ones(Int, 20); outcome = LogitOutcome(),
            nburn = 1, nsave = 1, seed = 1
        )
        @test_throws ArgumentError LogitOutcome(; tau_numerator = 0.0)
        @test_throws ArgumentError LogitOutcome(; offset = NaN)
        # The sampler: weights are the Polya-Gamma draws and cannot be set.
        sampler = BARTSampler(X, y; outcome = LogitOutcome(), ntrees = 3, seed = 2)
        @test occursin("logit", sprint(show, sampler))
        sample!(sampler, 5)
        @test validate_sampler(sampler)
        @test all(>(0), sampler.workspace.weights)
        @test_throws BART.NotImplementedError set_weights!(sampler, ones(20))
        # Reproducible from the seed, threads or not.
        again = bart(
            X, y; outcome = LogitOutcome(), ntrees = 5, nburn = 10, nsave = 10,
            seed = 1
        )
        @test isequal(again.fitted_mean, fit.fitted_mean)
        # Serialization round trip.
        path = tempname()
        save_fit(path, fit)
        loaded = load_fit(path)
        @test loaded.model == fit.model
        @test isequal(predict(loaded, X), predict(fit, X))
        rm(path)
    end

    X9 = reshape([0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0], 9, 1)
    labels9 = [0, 0, 1, 0, 1, 1, 1, 1, 0]
    probes9 = reshape([-1.0, 1.2, 5.0], 3, 1)
    X12 = [
        0.0 0.0; 0.0 0.0; 1.0 0.0; 1.0 0.0; 2.0 0.0; 2.0 0.0;
        0.0 1.0; 0.0 1.0; 1.0 1.0; 1.0 1.0; 2.0 1.0; 2.0 1.0
    ]
    labels12 = [0, 0, 1, 0, 1, 1, 0, 1, 1, 1, 1, 1]
    probes12 = [0.0 0.0; 2.0 1.0; 1.0 0.0]
    cases = [
        m8l_case("one predictor, default prior", X9, labels9, probes9; offset = 0.3),
        m8l_case(
            "two predictors, conditioned prior, min_leaf_n = 2", X12, labels12,
            probes12; offset = -0.4, k = 1.5, alpha = 0.8, beta = 1.0,
            policy = (constraint_policy = :globally_conditioned_prior, min_leaf_n = 2)
        ),
    ]

    @testset "exact reference: $(case.name)" for case in cases
        @test maximum(abs, case.reference.probabilities .- case.fine.probabilities) <= 1.0e-12
        @test maximum(abs, case.reference.probe_mean .- case.fine.probe_mean) <= 1.0e-12
        exact = vcat(case.reference.probabilities, case.reference.probe_mean)
        worst = 0.0
        for seed in 1:2
            means = m8l_chain(case, seed; batch_length = 3_000)
            estimate, mcse = m3_batch_summary(means)
            for j in eachindex(exact)
                @test mcse[j] < 0.01
                exact[j] > 1.0e-3 && @test mcse[j] > 0
                z = abs(estimate[j] - exact[j]) / max(mcse[j], 1.0e-12)
                worst = max(worst, z)
                @test abs(estimate[j] - exact[j]) <= M8L_Z * mcse[j]
            end
        end
        REFERENCE_MODE.progress && println(
            stderr, "  logit exact, ", case.name,
            ": worst |z| ", round(worst; digits = 2)
        )
    end

    @testset "simulated data: log loss and calibration" begin
        seeds = lowercase(get(ENV, "BART_TEST_LONG", "false")) == "true" ? (1:5) : (1:2)
        for seed in seeds
            rng = StableRNG(800 + seed)
            n, ntest, p = 600, 2000, 5
            X = rand(rng, n, p)
            Xtest = rand(rng, ntest, p)
            latent(x) = 2.5 * sin(pi * x[1]) + 2.0 * (x[2] - 0.5) - 1.3
            truth = [BinaryReference.logistic_cdf(latent(view(X, i, :))) for i in 1:n]
            truth_test = [
                BinaryReference.logistic_cdf(latent(view(Xtest, i, :)))
                    for i in 1:ntest
            ]
            y = Int.(rand(rng, n) .< truth)
            ytest = Int.(rand(rng, ntest) .< truth_test)
            fit = bart(X, y; outcome = LogitOutcome(), nburn = 300, nsave = 300, seed = seed)
            estimate = predict(fit, Xtest)
            model_loss = m8l_logloss(estimate, ytest)
            base = sum(y) / n
            base_loss = m8l_logloss(fill(base, ntest), ytest)
            oracle_loss = m8l_logloss(truth_test, ytest)
            @test model_loss < base_loss - 0.05
            @test model_loss - oracle_loss < 0.05
            edges = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
            for b in 1:5
                members = findall(
                    q -> edges[b] <= q < edges[b + 1] || (b == 5 && q == 1.0),
                    estimate
                )
                length(members) >= 50 || continue
                predicted = sum(estimate[members]) / length(members)
                observed = sum(ytest[members]) / length(members)
                se = sqrt(predicted * (1 - predicted) / length(members))
                @test abs(observed - predicted) <= 4.5 * se
            end
            REFERENCE_MODE.progress && println(
                stderr, "  logit simulation seed ", seed,
                ": log loss ", round(model_loss; digits = 4), " (oracle ",
                round(oracle_loss; digits = 4), ", base rate ", round(base_loss; digits = 4),
                ")"
            )
        end
    end
end
