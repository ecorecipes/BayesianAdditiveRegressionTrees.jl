# M3 gate, layer T4: invariants of the sampler and of the fit. Everything
# here is deterministic.

using Random: Random

include(joinpath(_TESTDIR, "m3_thread_support.jl"))

# The script a subprocess runs to produce the digest of one fixed fit; the
# test runs it with different thread counts.
const M3_THREAD_SCRIPT = """
using BayesianAdditiveRegressionTrees, SHA
include(ARGS[1])
X, y = m3_thread_problem()
fit = bart(X, y; ntrees = 12, nburn = 40, nsave = 30, nthin = 2, nchains = 4, seed = 20261127,
    retain = (:trees, :fitted))
print(Threads.nthreads(), " ", m3_fit_digest(fit))
"""

@testset "Sampler invariants" begin
    rng = StableRNG(77)
    n, p = 100, 5
    X = hcat(rand(rng, n, 3), round.(rand(rng, n); digits = 1), fill(2.5, n))
    y = 4 .* X[:, 1] .- 2 .* (X[:, 2] .> 0.5) .+ X[:, 4] .+ 0.2 .* randn(rng, n)

    @testset "residual cache equals a full recomputation ($T)" for T in (Float64, Float32)
        # No periodic refresh: the cache is carried through every sweep.
        sampler = BARTSampler(X, y; ntrees = 20, seed = 1, float_type = T, check_every = 0)
        for _ in 1:6
            sample!(sampler, 500)
            @test validate_sampler(sampler)
            # Independently: full routing, no partition.
            deviation = maximum(abs, sampler.residual .- (sampler.data.y .- m3_full_fit(sampler)))
            magnitude = maximum(abs, sampler.data.y) + sampler.magnitude + 20 * 0.5
            @test deviation <= eps(T) * (2 * 20 * sampler.nsweeps + 8) * magnitude
            # Far tighter than a wrong update: one leaf value is of order
            # tau = 0.5 / (2 sqrt(20)) = 0.056.
            @test deviation < (T === Float64 ? 1.0e-11 : 1.0e-2)
        end
        @test sampler.nsweeps == 3000
        @test sampler.sweeps_since_check == 3000

        # With the periodic check the cache is replaced by the recomputed
        # value at each check, bit for bit.
        checked = BARTSampler(X, y; ntrees = 20, seed = 1, float_type = T, check_every = 7)
        sample!(checked, 70)
        @test checked.sweeps_since_check == 0
        fit = zeros(T, n)
        BART._ensemble_fit!(fit, checked.trees)
        @test checked.residual == checked.data.y .- fit
        @test fit == m3_full_fit(checked)
        sample!(checked, 3)
        @test checked.sweeps_since_check == 3
        @test validate_sampler(checked)
    end

    @testset "a corrupted cache is detected" begin
        sampler = BARTSampler(X, y; ntrees = 10, seed = 2, check_every = 5)
        sample!(sampler, 12)
        sampler.residual[17] += 1.0e-6
        @test_throws BART.NumericalStateError validate_sampler(sampler)
        # The periodic check raises at the next multiple of `check_every`.
        @test_throws BART.NumericalStateError sample!(sampler, 10)
        # A stale partition is detected too.
        broken = BARTSampler(X, y; ntrees = 3, seed = 2)
        sample!(broken, 20)
        state = broken.trees[1]
        state.indices[1], state.indices[end] = state.indices[end], state.indices[1]
        @test_throws ErrorException validate_sampler(broken)
    end

    @testset "burn-in, thinning and the number of saved draws" begin
        for (nburn, nsave, nthin, nchains) in ((0, 5, 1, 1), (7, 4, 3, 2), (13, 1, 5, 3))
            fit = bart(
                X, y; ntrees = 6, nburn = nburn, nsave = nsave, nthin = nthin,
                nchains = nchains, seed = 4, retain = (:trees, :fitted)
            )
            @test fit.nsweeps == fill(nburn + nthin * nsave, nchains)
            @test size(fit.sigma) == (nsave, nchains)
            @test size(fit.fitted_draws) == (nsave, nchains, n)
            @test size(fit.nleaves) == (nsave, nchains)
            @test size(fit.varcounts) == (nsave, nchains, p)
            @test fit.move_counts.steps == fill(6 * nthin * nsave, nchains)
            @test fit.transition.nburn == nburn && fit.transition.nsave == nsave
            @test fit.transition.nthin == nthin && fit.transition.nchains == nchains
            @test all(length(forest.offset) == 6 * nsave + 1 for forest in fit.forests)
            # Draw s of chain c is the state of the stream (seed, c) after
            # exactly nburn + s * nthin sweeps.
            for chain in 1:nchains
                sampler = BARTSampler(X, y; ntrees = 6, seed = 4, chain = chain)
                sample!(sampler, nburn)
                for s in 1:nsave
                    sample!(sampler, nthin)
                    @test fit.sigma[s, chain] ==
                        sigma_to_original(sampler.data.transform, sqrt(sampler.sigma2))
                    expected = mean_to_original.(
                        Ref(sampler.data.transform),
                        m3_full_fit(sampler)
                    )
                    @test fit.fitted_draws[s, chain, :] == expected
                    @test fit.nleaves[s, chain] ==
                        sum(state.tree.nleaves for state in sampler.trees)
                end
                @test sampler.nsweeps == fit.nsweeps[chain]
            end
        end
        @test_throws ArgumentError bart(X, y; nsave = 0)
        @test_throws ArgumentError bart(X, y; nthin = 0)
        @test_throws ArgumentError bart(X, y; nburn = -1)
        @test_throws ArgumentError bart(X, y; nchains = 0)
    end

    @testset "reproducibility and seeding" begin
        kwargs = (ntrees = 8, nburn = 20, nsave = 15, nchains = 3, retain = (:trees, :fitted))
        a = bart(X, y; seed = 10, kwargs...)
        b = bart(X, y; seed = 10, kwargs...)
        @test a == b
        @test m3_fit_digest(a) == m3_fit_digest(b)
        @test a.transition.seed == 10
        @test a.transition_fingerprint == b.transition_fingerprint
        # A different seed gives different draws and a different transition
        # fingerprint, but the same model.
        c = bart(X, y; seed = 11, kwargs...)
        @test c != a
        @test c.sigma != a.sigma
        @test c.transition_fingerprint != a.transition_fingerprint
        @test c.model_fingerprint == a.model_fingerprint
        # Chains differ from one another.
        @test a.sigma[:, 1] != a.sigma[:, 2] && a.sigma[:, 2] != a.sigma[:, 3]
        # The stream of chain c depends on (seed, c) only, not on the number
        # of chains.
        single = bart(X, y; seed = 10, kwargs..., nchains = 1)
        @test single.sigma[:, 1] == a.sigma[:, 1]
        @test single.fitted_draws[:, 1, :] == a.fitted_draws[:, 1, :]
        # An rng supplies the seed.
        d = bart(X, y; rng = StableRNG(5), kwargs...)
        e = bart(X, y; rng = StableRNG(5), kwargs...)
        @test d == e
        @test d.transition.seed == rand(StableRNG(5), UInt64)
        @test_throws ArgumentError bart(X, y; seed = 1, rng = StableRNG(5), kwargs...)
        @test_throws ArgumentError bart(X, y; rng = 5, kwargs...)
        @test_throws ArgumentError bart(X, y; seed = -1, kwargs...)
        @test_throws ArgumentError bart(X, y; seed = 1.5, kwargs...)
        # Unseeded: the seed comes from the default generator, so two calls
        # differ, and seeding that generator reproduces the run.
        f = bart(X, y; kwargs...)
        g = bart(X, y; kwargs...)
        @test f.transition.seed != g.transition.seed
        @test f != g
        Random.seed!(123)
        h = bart(X, y; kwargs...)
        Random.seed!(123)
        i = bart(X, y; kwargs...)
        @test h == i
        # The chain streams are distinct and stable.
        @test BART._chain_rng(UInt64(1), 1) != BART._chain_rng(UInt64(1), 2)
        @test BART._chain_rng(UInt64(1), 1) != BART._chain_rng(UInt64(2), 1)
        @test BART._chain_rng(UInt64(1), 2) != BART._chain_rng(UInt64(2), 1)
        @test BART._chain_rng(UInt64(7), 3) == BART._chain_rng(UInt64(7), 3)
        # SplitMix64 against the first outputs of the reference generator
        # seeded with 0 (Vigna's splitmix64.c): the state advances by the
        # golden-ratio constant and the output is the mixed state.
        @test BART._splitmix64(UInt64(0)) == 0xe220a8397b1dcdaf
        @test BART._splitmix64(0x9e3779b97f4a7c15) == 0x6e789e6aa1b965f4
    end

    @testset "a seed reproduces a threaded run for any number of threads" begin
        support = joinpath(_TESTDIR, "m3_thread_support.jl")
        # The subprocess needs the two helper functions and nothing else.
        project = Base.active_project()
        outputs = String[]
        for threads in (1, 2, 4)
            command = `$(Base.julia_cmd()) --project=$project --threads=$threads --startup-file=no -e $M3_THREAD_SCRIPT $support`
            push!(outputs, read(command, String))
        end
        counts = [parse(Int, first(split(output))) for output in outputs]
        digests = [last(split(output)) for output in outputs]
        @test counts == [1, 2, 4]
        @test digests[1] == digests[2] == digests[3]
        # And the same digest in this process.
        Xt, yt = m3_thread_problem()
        here = bart(
            Xt, yt; ntrees = 12, nburn = 40, nsave = 30, nthin = 2, nchains = 4,
            seed = 20261127, retain = (:trees, :fitted)
        )
        @test m3_fit_digest(here) == digests[1]
    end

    @testset "continuation" begin
        once = BARTSampler(X, y; ntrees = 10, seed = 3, check_every = 7)
        sample!(once, 60)
        twice = BARTSampler(X, y; ntrees = 10, seed = 3, check_every = 7)
        sample!(twice, 25)
        @test validate_sampler(twice)      # reads only
        sample!(twice, 0)
        sample!(twice, 35)
        @test once.nsweeps == twice.nsweeps == 60
        @test once.sigma2 == twice.sigma2
        @test once.residual == twice.residual
        @test all(m2_identical_states(a, b) for (a, b) in zip(once.trees, twice.trees))
        @test move_counts(once) == move_counts(twice)
        @test rand(once.rng, UInt64) == rand(twice.rng, UInt64)
        # A caller-supplied generator is used in place, and equal generators
        # give equal chains.
        mine = StableRNG(8)
        a = BARTSampler(X, y; ntrees = 4, rng = mine)
        @test a.rng === mine && a.seed === nothing
        sample!(a, 30)
        b = sample!(BARTSampler(X, y; ntrees = 4, rng = StableRNG(8)), 30)
        @test a.sigma2 == b.sigma2 && a.residual == b.residual
        @test_throws ArgumentError BARTSampler(X, y; rng = mine, seed = 1)
        @test_throws ArgumentError sample!(a, -1)
        @test_throws ArgumentError sample!(a, 1.5)
        # A sampler built from prepared data needs a supplied noise scale.
        data = BARTData(X, y)
        @test_throws ArgumentError BARTSampler(data)
        @test_throws ArgumentError BARTSampler(data; sigest = 0.3, float_type = Float32)
        from_data = sample!(BARTSampler(data; sigest = 0.3, ntrees = 4, seed = 6), 20)
        from_matrix = sample!(BARTSampler(X, y; sigest = 0.3, ntrees = 4, seed = 6), 20)
        @test from_data.sigma2 == from_matrix.sigma2
        @test from_data.sigest_method === :supplied
        @test_throws ArgumentError BARTSampler(X, y; check_every = -1)
        @test_throws ArgumentError BARTSampler(X, y; chain = 0)
        @test_throws ArgumentError BARTSampler(X, y; initial_sigma2 = 0.0)
        @test_throws ArgumentError BARTSampler([1.0, 2.0], [1.0, 2.0])
        @test BARTSampler(X, y; initial_sigma2 = 0.5).sigma2 == 0.5
    end

    @testset "retention policies" begin
        common = (ntrees = 7, nburn = 15, nsave = 12, nchains = 2, seed = 21)
        probes = [0.5 0.5 0.5 0.5 2.5; -3.0 9.0 0.25 0.1 0.0; X[3:3, :]]
        everything = bart(X, y; common..., retain = (:probes, :fitted, :trees), probes = probes)
        @test everything.retain == (:trees, :fitted, :probes)
        trees_only = bart(X, y; common...)
        @test trees_only.retain == (:trees,)
        @test trees_only.fitted_draws === nothing && trees_only.probe_draws === nothing
        @test trees_only.probes === nothing && trees_only.probe_mean === nothing
        fitted_only = bart(X, y; common..., retain = :fitted)
        @test fitted_only.forests === nothing
        probes_only = bart(X, y; common..., retain = [:probes], probes = probes)
        @test probes_only.retain == (:probes,)
        summary = bart(X, y; common..., retain = :summary)
        @test summary.retain == (:summary,)
        @test summary.forests === nothing && summary.fitted_draws === nothing

        # What is kept does not change the chain.
        for other in (trees_only, fitted_only, probes_only, summary)
            @test other.sigma == everything.sigma
            @test other.fitted_mean == everything.fitted_mean
            @test other.fitted_sd == everything.fitted_sd
            @test other.varcounts == everything.varcounts
            @test other.move_counts == everything.move_counts
        end
        @test fitted_only.fitted_draws == everything.fitted_draws
        @test probes_only.probe_draws == everything.probe_draws

        # Retained trees reproduce the retained fitted draws exactly when
        # re-predicted on the training matrix, and the probe draws likewise.
        @test predict(everything, X; draws = true) == everything.fitted_draws
        @test predict(everything, probes; draws = true) == everything.probe_draws
        @test everything.probe_draws[:, :, 3] == everything.fitted_draws[:, :, 3]
        f32 = bart(X, y; common..., retain = (:trees, :fitted), float_type = Float32)
        @test eltype(f32.fitted_draws) == Float32 && eltype(f32.sigma) == Float32
        @test predict(f32, X; draws = true) == f32.fitted_draws

        # Summaries are those of the draws.
        ndraws = 24
        mean_of_draws = vec(sum(everything.fitted_draws; dims = (1, 2))) ./ ndraws
        @test isapprox(everything.fitted_mean, mean_of_draws; rtol = 1.0e-12)
        sd_of_draws = [
            sqrt(
                sum(abs2, everything.fitted_draws[:, :, i] .- mean_of_draws[i]) /
                    (ndraws - 1)
            ) for i in 1:n
        ]
        @test isapprox(everything.fitted_sd, sd_of_draws; rtol = 1.0e-8)
        @test isapprox(
            everything.probe_mean,
            vec(sum(everything.probe_draws; dims = (1, 2))) ./ ndraws; rtol = 1.0e-12
        )
        @test fitted(summary) == summary.fitted_mean
        @test residuals(summary) == y .- summary.fitted_mean
        @test predict(summary) == summary.fitted_mean
        # Qualified: test_partitions.jl defines its own `response` helper in
        # `Main`, which shadows the exported StatsAPI name there.
        @test BART.response(summary) == y && BART.nobs(summary) == n

        # A fit without trees refuses prediction at new points, and says why.
        for fit in (summary, fitted_only, probes_only)
            for call in (
                    () -> predict(fit, X), () -> predict(fit, X; draws = true),
                    () -> predict!(zeros(n), fit, X), () -> posterior_predictive(fit, X),
                    () -> credible_interval(fit, X), () -> predictive_interval(fit, X),
                )
                err = try
                    call()
                    nothing
                catch caught
                    caught
                end
                @test err isa ArgumentError
                @test occursin("retained trees", err.msg)
                @test occursin(string(fit.retain), err.msg)
            end
        end

        @test_throws ArgumentError bart(X, y; common..., retain = :everything)
        @test_throws ArgumentError bart(X, y; common..., retain = (:summary, :trees))
        @test_throws ArgumentError bart(X, y; common..., retain = (:trees, :trees))
        @test_throws ArgumentError bart(X, y; common..., retain = ())
        @test_throws ArgumentError bart(X, y; common..., retain = "trees")
        @test_throws ArgumentError bart(X, y; common..., retain = :probes)
        @test_throws ArgumentError bart(X, y; common..., probes = probes)
        @test_throws ArgumentError bart(X, y; common..., retain = :probes, probes = probes[:, 1:2])
        @test_throws ArgumentError bart(X, y; common..., retain = :probes, probes = [1.0, 2.0])
        @test_throws ArgumentError bart(
            X, y; common..., retain = :probes,
            probes = fill(NaN, 1, 5)
        )
    end

    @testset "tree statistics" begin
        fit = bart(X, y; ntrees = 9, nburn = 30, nsave = 20, nchains = 2, seed = 5)
        counts = varcount(fit)
        @test size(counts) == (20, 2, p)
        # The constant fifth predictor is never used.
        @test all(==(0), counts[:, :, 5])
        @test sum(counts) > 0
        # Internal nodes = leaves - trees, at every draw.
        @test dropdims(sum(counts; dims = 3); dims = 3) == fit.nleaves .- 9
        @test tree_sizes(fit) == fit.nleaves ./ 9
        @test all(>=(1), tree_sizes(fit))
        @test tree_depths(fit) == fit.depth_sum ./ 9
        @test all(tree_depths(fit) .<= tree_sizes(fit) .- 1 .+ 1.0e-12)
        moves = move_counts(fit)
        @test moves.steps == moves.grow_proposed .+ moves.prune_proposed .+ moves.no_move
        @test all(moves.grow_accepted .<= moves.grow_proposed)
        @test all(moves.prune_accepted .<= moves.prune_proposed)
        @test all(moves.no_move .== 0)
        rates = acceptance_rates(fit)
        @test rates.grow == moves.grow_accepted ./ moves.grow_proposed
        @test all(0 .< rates.overall .< 1)
        # A depth limit is respected by every tree of every draw.
        shallow = bart(X, y; ntrees = 9, nburn = 30, nsave = 20, seed = 5, max_depth = 1)
        @test all(shallow.depth_sum .<= 9)
        @test all(shallow.nleaves .<= 18)
        @test all(shallow.move_counts.grow_unavailable .> 0)
        # min_leaf_n reaches the sampler.
        sampler = sample!(BARTSampler(X, y; ntrees = 5, seed = 1, min_leaf_n = 20), 200)
        @test validate_sampler(sampler)
        @test all(
            all(state.count[leaf] >= 20 for leaf in leaves(state.tree))
                for state in sampler.trees
        )
    end

    @testset "degenerate designs" begin
        # p = 0: an intercept-only ensemble.
        y0 = [1.0, 3.0, 2.0, 6.0, 4.0]
        intercept = bart(
            zeros(5, 0), y0; ntrees = 4, nburn = 200, nsave = 400, seed = 3,
            retain = (:trees, :fitted)
        )
        @test intercept.sigest_method === :ols
        @test size(intercept.varcounts) == (400, 1, 0)
        @test all(intercept.nleaves .== 4) && all(intercept.depth_sum .== 0)
        @test intercept.move_counts.no_move == intercept.move_counts.steps == [1600]
        # Every row has the same fit at every draw.
        @test all(intercept.fitted_draws[:, :, i] == intercept.fitted_draws[:, :, 1] for i in 2:5)
        new_rows = predict(intercept, zeros(3, 0); draws = true)
        @test size(new_rows) == (400, 1, 3)
        @test new_rows[:, :, 2] == intercept.fitted_draws[:, :, 1]
        @test predict(intercept, zeros(2, 0)) ≈ fill(intercept.fitted_mean[1], 2)
        @test minimum(y0) < intercept.fitted_mean[1] < maximum(y0)

        # Constant predictor columns only: the same model.
        constant = bart(
            fill(3.0, 5, 2), y0; ntrees = 4, nburn = 200, nsave = 400, seed = 3,
            retain = (:trees, :fitted)
        )
        @test constant.sigma == intercept.sigma
        @test constant.fitted_draws == intercept.fitted_draws
        @test all(==(0), constant.varcounts)
        @test predict(constant, [100.0 -100.0]) ≈ [constant.fitted_mean[1]]

        # A constant response needs a supplied noise scale.
        @test_throws ArgumentError bart(X, fill(2.0, n); nburn = 1, nsave = 1)
        flat = bart(X, fill(2.0, n); sigest = 0.5, ntrees = 5, nburn = 50, nsave = 50, seed = 1)
        @test flat.model.response_transform === :constant_response_unit_scale
        @test flat.sigest_method === :supplied
        @test all(isfinite, flat.fitted_mean)
        @test maximum(abs, flat.fitted_mean .- 2.0) < 0.5

        # One observation.
        one = bart(
            reshape([1.0], 1, 1), [4.0]; sigest = 1.0, ntrees = 3, nburn = 20,
            nsave = 20, seed = 1
        )
        @test BART.nobs(one) == 1 && all(one.nleaves .== 3)

        # Invalid input is rejected with what was received.
        @test_throws ArgumentError bart(X, y[1:(end - 1)])
        @test_throws ArgumentError bart(X, [y[1:(end - 1)]; NaN])
        @test_throws ArgumentError bart(X, y; ntrees = 0)
        @test_throws ArgumentError bart(X, y; sigest = -1.0)
        @test_throws ArgumentError bart(X, y; sigest = 0)
        @test_throws ArgumentError bart(X, y; alpha = 1.0)
        @test_throws ArgumentError bart(vec(X[:, 1]), y)
        @test_throws ArgumentError bart(X, y; chain = 2)
        @test_throws BART.NotImplementedError bart(X, y; min_leaf_n = 0)
        @test_throws ArgumentError bart(X, y; response_transform = ResponseTransform(0.0, 1.0))
        scaled = bart(
            X, y; response_transform = ResponseTransform(1.0, 5.0), k = 2.0,
            ntrees = 4, nburn = 10, nsave = 10, seed = 1
        )
        @test scaled.model.response_transform === :supplied_affine
        @test scaled.model.response_scale == 5.0
    end

    @testset "the fit records the realized model and run" begin
        fit = bart(
            X, y; ntrees = 6, nburn = 10, nsave = 10, seed = 99, k = 3.0, nu = 4.0,
            calibration_q = 0.75, alpha = 0.9, beta = 1.5, max_depth = 3, min_leaf_n = 2,
            grow_weight = 0.3, prune_weight = 0.7, initial_sigma2 = 0.04
        )
        model = fit.model
        @test (model.ntrees, model.k, model.nu, model.calibration_q) == (6, 3.0, 4.0, 0.75)
        @test (model.alpha, model.beta, model.max_depth, model.min_leaf_n) == (0.9, 1.5, 3, 2)
        @test check_calibration(model) === model
        @test model.cutpoints_sha256 == fit.data.cutpoints_sha256
        @test fit.model_fingerprint == model_fingerprint(model)
        transition = fit.transition
        @test (transition.grow_weight, transition.prune_weight) == (0.3, 0.7)
        @test transition.initial_sigma2 == 0.04
        @test (transition.nburn, transition.nsave, transition.nthin) == (10, 10, 1)
        @test transition.seed == 99
        @test fit.transition_fingerprint == transition_fingerprint(transition)
        # The estimated noise scale is recorded and enters the model.
        estimate = noise_scale_estimate(X, y)
        @test fit.sigest == estimate.sigest && fit.sigest_method === estimate.method
        @test model.sigest_transformed ≈ estimate.sigest / model.response_scale
        supplied = bart(X, y; ntrees = 6, nburn = 10, nsave = 10, seed = 99, sigest = 0.9)
        @test supplied.sigest == 0.9 && supplied.sigest_method === :supplied
        @test supplied.model_fingerprint != bart(
            X, y; ntrees = 6, nburn = 10, nsave = 10,
            seed = 99
        ).model_fingerprint
        # The default initial variance is the square of the calibration scale.
        @test supplied.transition.initial_sigma2 == supplied.model.sigest_transformed^2
        # Display.
        text = sprint(show, MIME("text/plain"), supplied)
        @test occursin("Gaussian BART", text) && occursin("sigest = 0.9 (supplied)", text)
        @test occursin("retained: trees", text)
        @test occursin(
            "BARTFit{Float64}(100 observations, 5 predictors, 6 trees",
            sprint(show, supplied)
        )
        @test hash(supplied) == hash(
            bart(
                X, y; ntrees = 6, nburn = 10, nsave = 10, seed = 99,
                sigest = 0.9
            )
        )
        via_statsapi = BART.StatsAPI.fit(
            BARTFit, X, y; ntrees = 6, nburn = 10, nsave = 10,
            seed = 99, sigest = 0.9
        )
        @test via_statsapi == supplied
    end
end
