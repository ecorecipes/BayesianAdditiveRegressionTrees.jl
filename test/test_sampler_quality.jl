# M3, layer T8: type stability and allocations of the sampler's hot path.
#
# `Pkg.test()` runs with `--check-bounds=yes`; the zero-allocation assertions
# hold there too. The measured calls are wrapped in functions so that the
# measurement does not include a global-scope call.

function m3_sweep_allocations(sampler::BARTSampler, nsweeps::Int)
    return @allocated sample!(sampler, nsweeps)
end

function m3_single_sweep_allocations(sampler::BARTSampler)
    return @allocated BART._sweep!(sampler)
end

function m3_save_allocations(output, sampler::BARTSampler, draw::Int)
    return @allocated BART._save_draw!(output, sampler, draw, 1)
end

@testset "Sampler quality: inference and allocations" begin
    rng = StableRNG(55)
    n = 150
    X = hcat(rand(rng, n, 4), round.(rand(rng, n); digits = 1), fill(1.0, n))
    y = 5 .* X[:, 1] .+ sin.(6 .* X[:, 2]) .+ 0.4 .* randn(rng, n)

    configurations = [
        (name = "Float64", kwargs = (ntrees = 25, seed = 1)),
        (name = "Float32", kwargs = (ntrees = 25, seed = 2, float_type = Float32)),
        (
            name = "min_leaf_n = 5, max_depth = 3, unequal move weights",
            kwargs = (
                ntrees = 10, seed = 3, min_leaf_n = 5, max_depth = 3,
                grow_weight = 0.3, prune_weight = 0.7,
            ),
        ),
        (name = "prior only", kwargs = (ntrees = 10, seed = 4, prior_only = true)),
        (name = "caller-supplied generator", kwargs = (ntrees = 10, rng = StableRNG(9))),
        (name = "no periodic check", kwargs = (ntrees = 10, seed = 5, check_every = 0)),
    ]
    for configuration in configurations
        @testset "$(configuration.name)" begin
            sampler = BARTSampler(X, y; configuration.kwargs...)
            T = typeof(sampler.sigma2)
            @test (@inferred BART._sweep!(sampler)) === sampler
            @test (@inferred sample!(sampler, 2)) === sampler
            @test (@inferred BART._draw_sigma2!(sampler)) isa T
            @test (@inferred BART._check_residual!(sampler, false)) isa T
            @test (@inferred move_counts(sampler)) isa NamedTuple
            @test (@inferred validate_sampler(sampler)) === true
            reserved = [length(state.first) for state in sampler.trees]
            # Warm up: compile, and let the trees reach their working sizes.
            sample!(sampler, 300)
            @test m3_single_sweep_allocations(sampler) == 0
            # 250 sweeps span accepted grows, accepted prunes, rejections and
            # (with the default `check_every = 100`) two residual checks.
            before = move_counts(sampler)
            @test m3_sweep_allocations(sampler, 250) == 0
            after = move_counts(sampler)
            @test after.grow_accepted > before.grow_accepted
            @test after.prune_accepted > before.prune_accepted
            @test after.grow_proposed - after.grow_accepted >
                before.grow_proposed - before.grow_accepted
            @test validate_sampler(sampler)
            # No tree outgrew the reserved capacity, which is what the
            # zero-allocation statement is conditional on.
            @test [length(state.first) for state in sampler.trees] == reserved
            @test all(<=(63), reserved)
        end
    end

    @testset "saving a draw with retention off allocates nothing" begin
        sampler = BARTSampler(X, y; ntrees = 25, seed = 1)
        sample!(sampler, 100)
        probe_bins = similar(sampler.data.bins, 0, size(X, 2))
        summary_output = BART._Output(sampler.data, sampler.model, 50, 1, (:summary,), probe_bins, 0)
        fitted_output = BART._Output(sampler.data, sampler.model, 50, 1, (:fitted,), probe_bins, 0)
        probes = bin_predictors(sampler.data, X[1:7, :])
        probes_output = BART._Output(sampler.data, sampler.model, 50, 1, (:probes,), probes, 0)
        for output in (summary_output, fitted_output, probes_output)
            m3_save_allocations(output, sampler, 1)
            sample!(sampler, 1)
            @test m3_save_allocations(output, sampler, 2) == 0
            @test (@inferred BART._save_draw!(output, sampler, 3, 1)) === nothing
        end
        # The draw arrays are allocated once, before sampling.
        @test size(fitted_output.fitted_draws) == (50, 1, n)
        @test size(probes_output.probe_draws) == (50, 1, 7)
        @test isempty(summary_output.fitted_draws) && isempty(summary_output.probe_draws)
    end

    @testset "prediction" begin
        fit = bart(X, y; ntrees = 10, nburn = 20, nsave = 20, seed = 6)
        @test (@inferred sigma(fit)) isa Matrix{Float64}
        @test (@inferred fitted(fit)) isa Vector{Float64}
        @test (@inferred credible_interval(fit, X)) isa NamedTuple
        @test (@inferred tree_sizes(fit)) isa Matrix{Float64}
        @test (@inferred varcount(fit)) isa Array{Int, 3}
        @test (@inferred acceptance_rates(fit)) isa NamedTuple
        @test (@inferred posterior_predictive(fit, X; rng = Xoshiro(1))) isa Array{Float64, 3}
    end
end
