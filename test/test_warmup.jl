# Gap 28 of the feature-superset audit: keeping the grow-from-root and
# burn-in draws (StochTree's keep_gfr and keep_burnin). Keeping them must not
# change the chain, and each kept draw must be the state of the chain after
# that sweep, which a hand-driven sampler with the same seed reproduces.

@testset "Kept grow-from-root and burn-in draws" begin
    message_of(f) = try
        f()
        ""
    catch err
        sprint(showerror, err)
    end

    rng = StableRNG(2026113028)
    n = 30
    X = hcat(rand(rng, n), rand(rng, n))
    y = sin.(3 .* X[:, 1]) .+ 0.1 .* randn(rng, n)
    Xnew = hcat(rand(rng, 4), rand(rng, 4))
    common = (
        ntrees = 6, ngfr = 3, nburn = 7, nsave = 5, nchains = 2, seed = 28,
        retain = (:trees, :fitted),
    )

    default = bart(X, y; common...)
    kept = bart(X, y; common..., keep_gfr = true, keep_burnin = true)

    @testset "keeping does not change the chain" begin
        @test default.warmup === nothing
        @test kept.warmup !== nothing
        for name in fieldnames(BARTFit)
            name === :warmup && continue
            @test BART._same_optional(getfield(kept, name), getfield(default, name)) ||
                name in (:data, :forests, :move_counts, :model, :transition)
        end
        @test kept.sigma == default.sigma && kept.fitted_draws == default.fitted_draws
        @test predict(kept, Xnew; draws = true) == predict(default, Xnew; draws = true)
        @test kept.move_counts == default.move_counts
        @test kept.model_fingerprint == default.model_fingerprint
        @test kept.transition_fingerprint == default.transition_fingerprint
        @test kept != default
        only_burnin = bart(X, y; common..., keep_burnin = true)
        only_gfr = bart(X, y; common..., keep_gfr = true)
        @test only_burnin.sigma == default.sigma && only_gfr.sigma == default.sigma
    end

    @testset "each kept draw is the state after its sweep" begin
        warm = warmup_draws(kept)
        @test warm.phase == vcat(fill(:gfr, 3), fill(:burnin, 7))
        @test size(warm.sigma) == (10, 2) && size(warm.fitted) == (10, 2, n)
        @test size(warm.varcounts) == (10, 2, 2)
        for chain in 1:2
            sampler = BARTSampler(X, y; ntrees = 6, seed = 28, chain = chain)
            for draw in 1:10
                draw <= 3 ? grow_from_root!(sampler, 1) : sample!(sampler, 1)
                @test sigma_to_original(sampler.data.transform, sqrt(sampler.sigma2)) ==
                    warm.sigma[draw, chain]
                @test fitted(sampler) == warm.fitted[draw, chain, :]
                @test sum(state.tree.nleaves for state in sampler.trees) ==
                    warm.nleaves[draw, chain]
                @test sum(warm.varcounts[draw, chain, :]) == warm.nleaves[draw, chain] - 6
            end
        end
        # The draws from the trees equal the kept training-row draws.
        @test warmup_draws(kept, X).fitted == warm.fitted
        trees_only = bart(
            X, y; common..., retain = :trees, keep_burnin = true,
            keep_gfr = true
        )
        @test warmup_draws(trees_only).fitted == warm.fitted
        @test trees_only.warmup.fitted_draws === nothing
        @test size(warmup_draws(trees_only, Xnew).fitted) == (10, 2, 4)
        # Only the burn-in, or only the grow-from-root sweeps.
        burnin = warmup_draws(bart(X, y; common..., keep_burnin = true))
        @test burnin.phase == fill(:burnin, 7)
        @test burnin.sigma == warm.sigma[4:10, :]
        gfr = warmup_draws(bart(X, y; common..., keep_gfr = true))
        @test gfr.phase == fill(:gfr, 3)
        @test gfr.fitted == warm.fitted[1:3, :, :]
        # No grow-from-root sweeps: nothing to keep of them.
        none = warmup_draws(bart(X, y; common..., ngfr = 0, keep_gfr = true))
        @test isempty(none.phase) && size(none.sigma) == (0, 2)
        summary = warmup_draws(bart(X, y; common..., retain = :summary, keep_burnin = true))
        @test summary.fitted === nothing && size(summary.sigma) == (7, 2)
    end

    @testset "binary outcomes, offsets and saving" begin
        labels = Float64.(y .> sort(y)[n ÷ 2])
        probit = bart(
            X, labels; outcome = ProbitOutcome(), ntrees = 6, nburn = 4, nsave = 3,
            seed = 5, retain = (:trees, :fitted), keep_burnin = true
        )
        pw = warmup_draws(probit)
        @test size(pw.sigma) == (0, 0)
        @test all(0 .<= pw.fitted .<= 1)
        o = randn(rng, n)
        with = bart(
            X, y .+ o; offset = o, ntrees = 6, nburn = 4, nsave = 3, seed = 6,
            keep_burnin = true, retain = (:trees, :fitted)
        )
        plain = bart(
            X, (y .+ o) .- o; ntrees = 6, nburn = 4, nsave = 3, seed = 6,
            keep_burnin = true,
            retain = (:trees, :fitted)
        )
        @test warmup_draws(with).sigma == warmup_draws(plain).sigma
        @test warmup_draws(with).fitted == warmup_draws(plain).fitted .+ reshape(o, 1, 1, n)
        @test warmup_draws(with, Xnew; offset = zeros(4)).fitted ==
            warmup_draws(plain, Xnew).fitted
        @test occursin("needs offset", message_of(() -> warmup_draws(with, Xnew)))
        for format in (:binary, :json)
            io = IOBuffer()
            save_fit(io, kept; format = format)
            loaded = load_fit(seekstart(io))
            @test loaded == kept
            @test warmup_draws(loaded) == warmup_draws(kept)
        end
    end

    @testset "refusals" begin
        @test occursin("kept no warm-up draws", message_of(() -> warmup_draws(default)))
        @test occursin(
            "keep_burnin must be true or false",
            message_of(() -> bart(X, y; ntrees = 2, nburn = 1, nsave = 1, keep_burnin = 1))
        )
        @test occursin(
            "keep_gfr must be true or false",
            message_of(() -> bart(X, y; ntrees = 2, nburn = 1, nsave = 1, keep_gfr = :yes))
        )
        summary = bart(
            X, y; ntrees = 2, nburn = 2, nsave = 1, seed = 1, retain = :summary,
            keep_burnin = true
        )
        @test occursin("needs retained trees", message_of(() -> warmup_draws(summary, Xnew)))
    end
end
