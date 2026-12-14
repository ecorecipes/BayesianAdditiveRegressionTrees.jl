# M5: known observation weights (src/leafmodels.jl, src/sampler.jl), in both
# conventions: precision weights (observation i has variance sigma2 / w_i)
# and standard-deviation multipliers (standard deviation sigma * w_i, the
# precision 1 / w_i^2).
#
# - The weighted leaf kernels against a dense multivariate-normal reference
#   (log marginal likelihood by Cholesky factorization of
#   tau2 11' + v diag(1 / w), conditional by the precision form), at the
#   deterministic tolerance of 1e-11.
# - Unit weights reproduce the unweighted sampler bit for bit; the two
#   conventions agree bit for bit when they state the same precisions.
# - The full sampler with weights against the exact posterior of small
#   problems (m5_ensemble_reference.jl): state frequencies, f at probes, the
#   noise variance and its reciprocal. Batch means, 5 standard errors with a
#   bound on each standard error; seeds fixed.

using LinearAlgebra: cholesky, Symmetric, logdet, Diagonal

const M5W_BATCHES = 60
const M5W_Z = 5.0

function m5w_dense_loglik(r, w, v, tau2)
    n = length(r)
    Sigma = Symmetric(fill(tau2, n, n) .+ Diagonal(v ./ w))
    F = cholesky(Sigma)
    return -(n * log(2pi) + logdet(F) + r' * (F \ r)) / 2
end

function m5w_dense_conditional(r, w, v, tau2)
    precision = 1 / tau2 + sum(w) / v
    return (mean = sum(w .* r) / v / precision, variance = 1 / precision)
end

function m5w_case(name, X, y, weights, probes; m, k, sigest, convention = :precision)
    sampler = BARTSampler(
        X, y; ntrees = m, k = k, sigest = sigest, seed = 0,
        weights = weights, weight_convention = convention
    )
    precision = convention === :precision ? Float64.(weights) : 1 ./ Float64.(weights) .^ 2
    support = TreeReference.Support(
        Matrix{Float64}(X), deepcopy(sampler.data.cutpoints),
        sampler.prior.alpha, sampler.prior.beta, nothing, 1, ones(size(X, 2))
    )
    ystar = Float64.(sampler.data.y)
    tau2 = Float64(sampler.tau2)
    enumerated = TreeReference.enumerate_trees(support)
    trees = first.(enumerated)
    functionals = state -> [
        M5EnsembleReference.probe_functional(
            support, trees, state,
            probes[q, :], tau2, m
        ) for q in axes(probes, 1)
    ]
    reference = M5EnsembleReference.posterior(
        support, ystar, m, tau2, sampler.model.nu,
        sampler.model.lambda; weights = precision, functionals = functionals,
        enumerated = enumerated
    )
    coarse = M5EnsembleReference.posterior(
        support, ystar, m, tau2, sampler.model.nu,
        sampler.model.lambda; weights = precision, functionals = functionals,
        enumerated = enumerated, intervals = 500
    )
    return (
        name = name, X = X, y = y, weights = weights, convention = convention,
        probes = probes, m = m, k = k, sigest = sigest, reference = reference,
        coarse = coarse,
    )
end

# Batch means of the joint state indicators, f at the probes, v and 1 / v.
function m5w_chain(case, sampler; batch_length, burn = 2_000)
    reference = case.reference
    tree_index = Dict(TreeReference.key(tree) => i for (i, tree) in enumerate(reference.trees))
    state_index = Dict(state => i for (i, state) in enumerate(reference.states))
    nstates = length(reference.states)
    nprobes = size(case.probes, 1)
    sample!(sampler, burn)
    means = zeros(M5W_BATCHES, nstates + nprobes + 2)
    transform = sampler.data.transform
    for batch in 1:M5W_BATCHES
        for _ in 1:batch_length
            sample!(sampler, 1)
            state = Tuple(tree_index[tree_key(t.tree)] for t in sampler.trees)
            means[batch, state_index[state]] += 1
            f = (predict(sampler, case.probes) .- transform.offset) ./ transform.scale
            for q in 1:nprobes
                means[batch, nstates + q] += f[q]
            end
            means[batch, nstates + nprobes + 1] += sampler.sigma2
            means[batch, nstates + nprobes + 2] += 1 / sampler.sigma2
        end
    end
    means ./= batch_length
    @test validate_sampler(sampler)
    return means
end

function m5w_compare(case, means; label)
    reference = case.reference
    exact = vcat(
        reference.probabilities, reference.functional_mean, reference.mean_v,
        reference.mean_precision
    )
    estimate, mcse = m3_batch_summary(means)
    worst = 0.0
    for j in eachindex(exact)
        @test mcse[j] < 0.02 * max(1.0, abs(exact[j]))
        z = abs(estimate[j] - exact[j]) / mcse[j]
        worst = max(worst, z)
        @test abs(estimate[j] - exact[j]) <= M5W_Z * mcse[j]
    end
    REFERENCE_MODE.progress && println(
        stderr, "  ", label, ": worst |z| ",
        round(worst; digits = 2)
    )
    return worst
end

@testset "Observation weights" begin

    @testset "weighted kernels against the dense reference" begin
        rng = StableRNG(41)
        for n in (1, 2, 5, 20), trial in 1:5
            r = randn(rng, n) .* 2 .+ 0.3
            w = exp.(randn(rng, n))
            v = exp(randn(rng))
            tau2 = exp(randn(rng))
            stats = leaf_sufficient_stats(r; weights = w)
            @test stats.n == n && stats.wsum ≈ sum(w)
            @test m2_close(leaf_log_marginal(stats, v, tau2), m5w_dense_loglik(r, w, v, tau2))
            conditional = leaf_conditional(stats, v, tau2)
            dense = m5w_dense_conditional(r, w, v, tau2)
            @test m2_close(conditional.mean, dense.mean)
            @test m2_close(conditional.variance, dense.variance)
            # A subset of the rows, as a node's rows are passed.
            rows = 1:2:n
            sub = leaf_sufficient_stats(r, rows; weights = w)
            @test m2_close(
                leaf_log_marginal(sub, v, tau2),
                m5w_dense_loglik(r[rows], w[rows], v, tau2)
            )
        end
        # Weighted with weights 2 equals unweighted with each row duplicated,
        # up to the Jacobian term (sum log w) / 2.
        r = [0.3, -1.1, 2.0]
        doubled = leaf_log_marginal(leaf_sufficient_stats(r; weights = fill(2.0, 3)), 0.7, 0.4)
        @test m2_close(
            doubled,
            m5w_dense_loglik(r, fill(2.0, 3), 0.7, 0.4)
        )
        @test_throws ArgumentError leaf_sufficient_stats(r; weights = [1.0, 0.0, 1.0])
        @test_throws ArgumentError leaf_sufficient_stats(r; weights = [1.0, 1.0])
        @test_throws ArgumentError leaf_sufficient_stats(r; weights = [1.0, Inf, 1.0])
        # Unit weights: the same statistics, bit for bit.
        x = randn(StableRNG(2), 50)
        @test leaf_sufficient_stats(x; weights = ones(50)) === leaf_sufficient_stats(x)
        @test leaf_sufficient_stats(x, 3:40; weights = ones(50)) ===
            leaf_sufficient_stats(x, 3:40)
    end

    @testset "unit weights and the two conventions, bit for bit" begin
        data = m3_friedman_data(3; n = 120, ntest = 10, p = 6)
        common = (
            ntrees = 20, nburn = 30, nsave = 30, seed = 9, retain = (:trees, :fitted),
            change_weight = 0.2, swap_weight = 0.1,
        )
        plain = bart(data.X, data.y; common...)
        unit = bart(data.X, data.y; common..., weights = ones(120))
        @test unit.sigma == plain.sigma
        @test unit.fitted_draws == plain.fitted_draws
        @test unit.varcounts == plain.varcounts
        @test predict(unit, data.Xtest; draws = true) == predict(plain, data.Xtest; draws = true)
        @test unit.model_fingerprint != plain.model_fingerprint
        @test unit.model.weights === :precision
        @test startswith(BART._canonical_string(unit.model), "{\"format\":\"bart-gaussian-model/3\"")
        @test plain.model_fingerprint == model_fingerprint(plain.model)
        @test startswith(BART._canonical_string(plain.model), "{\"format\":\"bart-gaussian-model/2\"")

        multipliers = 0.5 .+ rand(StableRNG(4), 120)
        sd = bart(
            data.X, data.y; common..., weights = multipliers,
            weight_convention = :sd_multiplier
        )
        precision = bart(data.X, data.y; common..., weights = 1 ./ (multipliers .* multipliers))
        @test sd.sigma == precision.sigma
        @test sd.fitted_draws == precision.fitted_draws
        @test sd.model.weights === :sd_multiplier && precision.model.weights === :precision
        @test sd.model_fingerprint != precision.model_fingerprint
        @test sd.weights == multipliers
        @test_throws ArgumentError bart(data.X, data.y; common..., weights = zeros(120))
        @test_throws ArgumentError bart(data.X, data.y; common..., weights = ones(3))
        @test_throws ArgumentError bart(
            data.X, data.y; common..., weights = ones(120),
            weight_convention = :variance
        )

        # A sweep with weights allocates nothing.
        sampler = BARTSampler(
            data.X, data.y; ntrees = 20, seed = 1, weights = multipliers,
            change_weight = 0.2, swap_weight = 0.2
        )
        sample!(sampler, 50)
        @test m3_sweep_allocations(sampler, 100) == 0
    end

    X6 = reshape([0.0, 0.0, 1.0, 1.0, 2.0, 2.0], 6, 1)
    y6 = [0.2, -0.4, 1.3, 0.7, -0.6, 0.1]
    w6 = [0.5, 2.0, 1.0, 4.0, 0.25, 1.5]
    probes6 = reshape([-1.0, 1.0, 3.0], 3, 1)
    cases = [
        m5w_case(
            "one tree, precision weights", X6, y6, w6, probes6; m = 1, k = 1.5,
            sigest = 0.6
        ),
        m5w_case(
            "two trees, standard-deviation multipliers", X6, y6, sqrt.(w6), probes6;
            m = 2, k = 1.5, sigest = 0.6, convention = :sd_multiplier
        ),
    ]
    @testset "exact posterior with weights: $(case.name)" for case in cases
        # Simpson's rule has converged.
        @test maximum(abs, case.reference.probabilities .- case.coarse.probabilities) <= 1.0e-10
        @test isapprox(case.reference.mean_v, case.coarse.mean_v; rtol = 1.0e-10)
        for seed in 1:2
            sampler = BARTSampler(
                case.X, case.y; ntrees = case.m, k = case.k,
                sigest = case.sigest, seed = seed, weights = case.weights,
                weight_convention = case.convention, change_weight = 0.2, swap_weight = 0.2
            )
            means = m5w_chain(case, sampler; batch_length = 4_000)
            m5w_compare(case, means; label = "weights exact, " * case.name * ", seed $seed")
        end
    end
end
