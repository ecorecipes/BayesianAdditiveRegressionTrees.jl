# M5: the embeddable sampler (src/sampler.jl, "Embedding"): replacing the
# response, the offsets and the weights between sweeps, reading back fitted
# values and trees.
#
# Conditional-draw tests. Each check runs a chain whose target is known
# exactly (m5_ensemble_reference.jl, m5_probit_reference.jl) only if the
# replacement functions condition the sampler on what they were given:
#
# - an outer Gibbs step around the sampler: y* = theta + f + e with a scalar
#   intercept theta ~ N(0, s0^2), drawn from its conditional given the
#   sampler's fitted values and noise variance and passed back through
#   `set_offset!`. The joint target of (T, v, theta) is the ensemble posterior
#   with the extra covariance s0^2 11'; theta is a linear functional of it.
# - `set_response!` after sampling on another response, for a Gaussian and a
#   probit model, against the posterior given the new response (the
#   calibration and the transform stay those of the first response);
# - `set_weights!` on a sampler created without weights, against the exact
#   weighted posterior.
#
# Batch means as in test_weights.jl (60 batches, 5 standard errors, a bound
# on each standard error); seeds fixed.

@testset "Embeddable sampler" begin
    X6 = reshape([0.0, 0.0, 1.0, 1.0, 2.0, 2.0], 6, 1)
    y6 = [0.2, -0.4, 1.3, 0.7, -0.6, 0.1]
    probes6 = reshape([-1.0, 1.0, 3.0], 3, 1)

    @testset "replacement keeps the fit and the cache consistent" begin
        sampler = sample!(BARTSampler(X6, y6; ntrees = 3, sigest = 0.5, seed = 1), 20)
        before = fitted(sampler)
        set_response!(sampler, y6 .+ 3.0)
        @test fitted(sampler) ≈ before
        @test validate_sampler(sampler)
        set_offset!(sampler, fill(2.0, 6))
        @test fitted(sampler) ≈ before
        @test validate_sampler(sampler)
        @test sampler.target ≈ BART.transform_response.(
            Ref(sampler.data.transform),
            y6 .+ 1.0
        )
        set_offset!(sampler, nothing)
        @test isempty(sampler.offsets) && validate_sampler(sampler)
        set_weights!(sampler, fill(2.0, 6))
        @test sampler.weight_convention === :precision
        sample!(sampler, 10)
        @test validate_sampler(sampler)
        for state in sampler.trees
            @test validate_state(state, sampler.data, sampler.prior)
        end
        set_weights!(sampler, nothing)
        @test sampler.weight_convention === :none && isempty(sampler.workspace.weights)
        @test predict(sampler, X6) ≈ fitted(sampler)
        @test_throws ArgumentError set_response!(sampler, ones(5))
        @test_throws ArgumentError set_offset!(sampler, ones(5))
        @test_throws ArgumentError set_weights!(sampler, -ones(6))
        @test_throws ArgumentError set_weights!(sampler, ones(6); weight_convention = :other)
        probit = BARTSampler(
            X6, [0, 1, 1, 0, 1, 0]; outcome = ProbitOutcome(), ntrees = 2,
            seed = 1
        )
        @test_throws BART.NotImplementedError set_weights!(probit, ones(6))
        @test_throws ArgumentError set_response!(probit, [0, 1, 2, 0, 1, 0])
        # The sweep after a replacement allocates nothing.
        sampler = BARTSampler(X6, y6; ntrees = 3, sigest = 0.5, seed = 2)
        set_offset!(sampler, fill(0.1, 6))
        sample!(sampler, 20)
        @test m3_sweep_allocations(sampler, 50) == 0
    end

    @testset "an outer Gibbs step through set_offset!" begin
        m, k, sigest, s0 = 2, 1.5, 0.6, 0.4
        sampler = BARTSampler(X6, y6; ntrees = m, k = k, sigest = sigest, seed = 3)
        transform = sampler.data.transform
        support = TreeReference.Support(
            Matrix{Float64}(X6), deepcopy(sampler.data.cutpoints),
            sampler.prior.alpha, sampler.prior.beta, nothing, 1, [1.0]
        )
        enumerated = TreeReference.enumerate_trees(support)
        trees = first.(enumerated)
        tau2 = Float64(sampler.tau2)
        n = 6
        functionals = state -> [
            (s0^2, fill(s0^2, n)),
            M5EnsembleReference.probe_functional(support, trees, state, probes6[2, :], tau2, m),
        ]
        reference = M5EnsembleReference.posterior(
            support, Float64.(sampler.data.y), m, tau2,
            sampler.model.nu, sampler.model.lambda; extra_cov = fill(s0^2, n, n),
            functionals = functionals, enumerated = enumerated
        )
        tree_index = Dict(TreeReference.key(tree) => i for (i, tree) in enumerate(trees))
        state_index = Dict(state => i for (i, state) in enumerate(reference.states))
        nstates = length(reference.states)
        rng = StableRNG(17)
        theta = 0.0
        batches = 60
        batch_length = 4_000
        means = zeros(batches, nstates + 3)
        ystar = Float64.(sampler.data.y)
        function outer_step!()
            # theta | f, v, y*: N(V sum(y* - f) / v, V), V = 1 / (1 / s0^2 + n / v).
            f = (fitted(sampler) .- transform.offset) ./ transform.scale
            v = Float64(sampler.sigma2)
            V = 1 / (1 / s0^2 + n / v)
            theta = V * sum(ystar .- f) / v + sqrt(V) * randn(rng)
            set_offset!(sampler, fill(transform.scale * theta, n))
            sample!(sampler, 1)
        end
        for _ in 1:2_000
            outer_step!()
        end
        for batch in 1:batches, _ in 1:batch_length
            outer_step!()
            state = Tuple(tree_index[tree_key(t.tree)] for t in sampler.trees)
            means[batch, state_index[state]] += 1
            means[batch, nstates + 1] += theta
            means[batch, nstates + 2] += theta^2
            means[batch, nstates + 3] += (
                predict(sampler, probes6[2:2, :])[1] -
                    transform.offset
            ) / transform.scale
        end
        means ./= batch_length
        exact = vcat(
            reference.probabilities, reference.functional_mean[1],
            reference.functional_second[1], reference.functional_mean[2]
        )
        estimate, mcse = m3_batch_summary(means)
        worst = 0.0
        for j in eachindex(exact)
            @test mcse[j] < 0.02
            worst = max(worst, abs(estimate[j] - exact[j]) / mcse[j])
            @test abs(estimate[j] - exact[j]) <= 5 * mcse[j]
        end
        @test validate_sampler(sampler)
        REFERENCE_MODE.progress && println(
            stderr, "  outer Gibbs through set_offset!: ",
            "worst |z| ", round(worst; digits = 2)
        )
    end

    @testset "set_response! and set_weights! condition on the new data" begin
        y_new = [0.9, 0.4, -0.8, -1.2, 0.5, 1.1]
        weights = [0.5, 2.0, 1.0, 4.0, 0.25, 1.5]
        for (label, use_weights) in (("set_response!", false), ("set_weights!", true))
            sampler = BARTSampler(X6, y6; ntrees = 2, k = 1.5, sigest = 0.6, seed = 5)
            sample!(sampler, 200)
            set_response!(sampler, y_new)
            use_weights && set_weights!(sampler, weights)
            support = TreeReference.Support(
                Matrix{Float64}(X6),
                deepcopy(sampler.data.cutpoints), sampler.prior.alpha, sampler.prior.beta,
                nothing, 1, [1.0]
            )
            enumerated = TreeReference.enumerate_trees(support)
            trees = first.(enumerated)
            tau2 = Float64(sampler.tau2)
            ystar = Float64.(BART.transform_response.(Ref(sampler.data.transform), y_new))
            functionals = state -> [
                M5EnsembleReference.probe_functional(
                    support, trees,
                    state, probes6[q, :], tau2, 2
                ) for q in 1:3
            ]
            reference = M5EnsembleReference.posterior(
                support, ystar, 2, tau2,
                sampler.model.nu, sampler.model.lambda;
                weights = use_weights ? weights : ones(6), functionals = functionals,
                enumerated = enumerated
            )
            case = (reference = reference, probes = probes6)
            means = m5w_chain(case, sampler; batch_length = 4_000)
            m5w_compare(case, means; label = label)
        end
    end

    @testset "set_response! of a probit sampler" begin
        X9 = reshape([0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0], 9, 1)
        first_labels = [1, 1, 1, 0, 0, 0, 1, 0, 1]
        labels = [0, 0, 1, 0, 1, 1, 1, 1, 0]
        case = m5p_probit_case(
            "one tree", X9, labels, reshape([-1.0, 1.2, 5.0], 3, 1);
            m = 1, offset = 0.3, k = 1.0
        )
        sampler = BARTSampler(
            X9, first_labels; outcome = ProbitOutcome(; offset = 0.3),
            ntrees = 1, k = 1.0, alpha = 0.95, beta = 1.0, seed = 8
        )
        sample!(sampler, 300)
        set_response!(sampler, labels)
        reference = case.reference
        tree_index = Dict(TreeReference.key(tree) => i for (i, tree) in enumerate(reference.trees))
        means = zeros(60, length(reference.trees) + 3)
        sample!(sampler, 1_000)
        for batch in 1:60, _ in 1:3_000
            sample!(sampler, 1)
            means[batch, tree_index[tree_key(sampler.trees[1].tree)]] += 1
            f = predict(sampler, case.probes)
            for q in 1:3
                means[batch, length(reference.trees) + q] += ProbitReference.normal_cdf(0.3 + f[q])
            end
        end
        means ./= 3_000
        exact = vcat(reference.probabilities, reference.probe_mean)
        estimate, mcse = m3_batch_summary(means)
        for j in eachindex(exact)
            @test mcse[j] < 0.01
            @test abs(estimate[j] - exact[j]) <= 5 * mcse[j]
        end
    end
end
