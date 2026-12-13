# Backlog gap 31: R BART's divide-and-combine probit model (`bart_sharded`,
# `rs.pbart`) and its stratified shard assignment (`stratified_shards`,
# `stratrs`), src/sharded.jl.
#
# - Shard assignment: the floor-or-ceiling balance of every stratum and of the
#   shards, checked over seeds; each row equally likely to reach each shard
#   (frequencies within 5 standard errors); quantile bands of R's type 7;
#   reproducibility from a seed; refusals.
# - The model is exactly its definition: each shard is `bart` on its own rows
#   with the full-data grid, the common offset and the seed derived from
#   `(seed, h)`, bit for bit; the pooled draws are their concatenation.
# - The pooled mean against the exact equal-weight mixture of the two shard
#   posteriors of a tiny one-tree problem (m5_probit_reference.jl,
#   quadrature), within 5 Monte Carlo standard errors with a bound on each.
# - Refusals, show, fitted, save and load.

using StableRNGs: StableRNG

@testset "Sharded probit BART (gap 31)" begin

    @testset "stratified_shards: balance, randomness, bands" begin
        rng = StableRNG(31)
        for trial in 1:40
            n = rand(rng, 5:200)
            C = rand(rng, 2:7)
            y = rand(rng, 0:2, n)
            shards = stratified_shards(y, C; seed = trial)
            @test all(in(1:C), shards)
            sizes = [count(==(h), shards) for h in 1:C]
            @test all(s -> s in (fld(n, C), cld(n, C)), sizes)
            for level in unique(y)
                M = count(==(level), y)
                counts = [count(i -> y[i] == level && shards[i] == h, eachindex(y)) for h in 1:C]
                @test all(c -> c in (fld(M, C), cld(M, C)), counts)
            end
            @test stratified_shards(y, C; seed = trial) == shards
            @test stratified_shards(y, C; rng = StableRNG(trial)) ==
                stratified_shards(y, C; rng = StableRNG(trial))
        end
        # A continuous y with distinct values: balanced, unlike stratrs, which
        # sends every row to shard 2 (a recorded divergence).
        z = randn(StableRNG(2), 10)
        @test sort([count(==(h), stratified_shards(z, 3; seed = 1)) for h in 1:3]) == [3, 3, 4]
        # Each row reaches each shard with probability 1/C: frequencies over
        # independent assignments within 5 standard errors.
        y = [0, 0, 0, 0, 0, 1, 1, 1, 2, 2, 2, 2, 2]
        C, reps = 3, 6000
        hits = zeros(length(y), C)
        for r in 1:reps
            shards = stratified_shards(y, C; seed = 10_000 + r)
            for i in eachindex(y)
                hits[i, shards[i]] += 1
            end
        end
        se = sqrt((1 / C) * (1 - 1 / C) / reps)
        @test maximum(abs, hits ./ reps .- 1 / C) <= 5se
        # Quantile bands: R's type-7 quantiles; each band balanced.
        w = collect(1.0:20.0)
        @test BART._quantile_type7(sort(w), 0.25) == 5.75
        strata, nbands = BART._strata(w, 4)
        @test nbands == 4 && strata == vcat(fill(1, 5), fill(2, 5), fill(3, 5), fill(4, 5))
        shards = stratified_shards(w, 2; bands = 4, seed = 3)
        for b in 1:4
            @test count(==(1), shards[strata .== b]) in (2, 3)
        end
        # One band is one stratum; bands = 0 stratifies by value.
        @test BART._strata(w, 1) == (ones(Int, 20), 1)
        @test BART._strata([2, 1, 2], 0) == ([2, 1, 2], 2)
        # Refusals name the value received.
        @test_throws ArgumentError stratified_shards([1.0, missing, 0.0], 2)
        @test_throws ArgumentError stratified_shards([1.0, NaN, 0.0], 2)
        @test_throws ArgumentError stratified_shards([0, 1], 0)
        @test_throws ArgumentError stratified_shards([0, 1], 2.5)
        @test_throws ArgumentError stratified_shards([0, 1], 2; bands = -1)
        @test_throws ArgumentError stratified_shards(["a", "b"], 2; bands = 2)
        @test_throws ArgumentError stratified_shards(Int[], 2)
        @test_throws ArgumentError stratified_shards([0, 1], 2; seed = 1, rng = StableRNG(1))
        @test occursin(
            "2.5", sprint(
                showerror,
                try
                    stratified_shards([0, 1], 2.5)
                catch err
                    err
                end
            )
        )
    end

    rng = StableRNG(310)
    n = 90
    X = rand(rng, n, 2)
    y = Int.(rand(rng, n) .< BART._normal_cdf.(1.5 .* (X[:, 1] .- 0.5)))
    run = (ntrees = 8, nburn = 15, nsave = 12, nchains = 2)

    @testset "the model is its definition" begin
        fit = bart_sharded(X, y; nshards = 3, seed = 77, run...)
        @test fit isa ShardedFit && length(fit.fits) == 3 && nobs(fit) == n
        @test fit.seed == 77
        # The assignment is stratified_shards from the seed derived from (seed, 0).
        @test fit.shards == stratified_shards(Bool.(y), 3; seed = BART._component_seed(UInt64(77), 0))
        # The common offset: Phi^-1 of the mean label over all rows.
        @test fit.offset == BART._normal_quantile(sum(y) / n)
        grid = BARTData(X, zeros(n); cutpoints = UniformGrid(100)).cutpoints
        for (h, f) in enumerate(fit.fits)
            rows = findall(==(h), fit.shards)
            @test f.data.cutpoints == grid
            @test f.model.offset == fit.offset && f.model.ntrees == 8
            expected = bart(
                X[rows, :], y[rows]; outcome = ProbitOutcome(; offset = fit.offset),
                cutpoints = grid, seed = BART._component_seed(UInt64(77), h), run...
            )
            @test f == expected
        end
        # The pooled draws are the shards' draws side by side, chains of shard 1
        # first; the mean weights every draw equally.
        Xnew = [0.1 0.2; 0.5 0.5; 0.9 0.4]
        pooled = predict(fit, Xnew; draws = true)
        @test size(pooled) == (12, 6, 3)
        @test pooled == cat((predict(f, Xnew; draws = true) for f in fit.fits)...; dims = 2)
        @test predict(fit, Xnew) ≈ vec(sum(pooled; dims = (1, 2))) ./ 72
        @test predict(fit, Xnew) ≈ sum(predict(f, Xnew) for f in fit.fits) ./ 3
        latent = predict_latent(fit, Xnew; draws = true)
        @test pooled ≈ BART._normal_cdf.(latent)
        @test predict_latent(fit, Xnew) ≈ vec(sum(latent; dims = (1, 2))) ./ 72
        # fitted: each row from its own shard's fit.
        f2 = fitted(fit)
        for (h, f) in enumerate(fit.fits)
            @test f2[fit.shards .== h] == fitted(f)
        end
        # Reproducible from the seed; another seed gives another assignment.
        @test bart_sharded(X, y; nshards = 3, seed = 77, run...).fits == fit.fits
        @test bart_sharded(X, y; nshards = 3, seed = 78, run...).shards != fit.shards
        # rs.pbart's offset 0, a supplied assignment and a supplied grid.
        zero_offset = bart_sharded(
            X, y; shards = fit.shards,
            outcome = ProbitOutcome(; offset = 0), cutpoints = MidpointGrid(), seed = 77, run...
        )
        @test zero_offset.offset == 0.0 && zero_offset.shards == fit.shards
        @test all(f.data.cutpoints == BARTData(X, zeros(n)).cutpoints for f in zero_offset.fits)
        supplied = bart_sharded(X, y; shards = fit.shards, cutpoints = grid, seed = 77, run...)
        @test supplied.fits == fit.fits
        @test occursin("3 shards", sprint(show, fit))
    end

    @testset "refusals" begin
        @test_throws ArgumentError bart_sharded(X, y; run...)      # floor(90/2000) = 0
        message = sprint(
            showerror, try
                bart_sharded(X, y; run...)
            catch err
                err
            end
        )
        @test occursin("floor(n / 2000)", message) && occursin("90", message)
        @test_throws ArgumentError bart_sharded(X, y; nshards = 1, run...)
        @test_throws ArgumentError bart_sharded(X, y; nshards = 2.0, run...)
        @test_throws ArgumentError bart_sharded(X, y; nshards = 100, run...)
        @test_throws ArgumentError bart_sharded(X, y .+ 1; nshards = 2, run...)
        @test_throws ArgumentError bart_sharded(X[1:10, :], y; nshards = 2, run...)
        @test_throws BART.NotImplementedError bart_sharded(
            X, y; nshards = 2,
            outcome = GaussianOutcome(), run...
        )
        @test_throws BART.NotImplementedError bart_sharded(
            X, y; nshards = 2,
            outcome = LogitOutcome(), run...
        )
        @test_throws BART.NotImplementedError bart_sharded(
            X, y; nshards = 2,
            weights = ones(n), run...
        )
        @test_throws ArgumentError bart_sharded(X, y; nshards = 2, retain = :summary, run...)
        bad = vcat(fill(1, 45), fill(3, 45))
        @test_throws ArgumentError bart_sharded(X, y; shards = bad, run...)
        @test_throws ArgumentError bart_sharded(X, y; shards = fill(1, n), run...)
        @test_throws ArgumentError bart_sharded(
            X, y; shards = repeat([1, 2], 45),
            nshards = 3, run...
        )
        @test_throws ArgumentError bart_sharded(X, y; shards = repeat([1, 2], 44), run...)
        @test_throws ArgumentError bart_sharded(X, y; shards = repeat([0, 1], 45), run...)
        @test_throws ArgumentError bart_sharded(
            X, y; nshards = 2, seed = 1,
            rng = StableRNG(1), run...
        )
        @test_throws ArgumentError bart_sharded(
            X, y; nshards = 2,
            outcome = ProbitOutcome(), cutpoints = [[0.5]], run...
        )
        @test_throws ArgumentError bart_sharded("X", y; nshards = 2)
        # The verbs that would treat the pooled draws as one posterior refuse
        # by name and point to the shards.
        fit = bart_sharded(X, y; nshards = 2, seed = 4, run...)
        for verb in (
                f -> partial_dependence(f, 1), convergence_diagnostics, varcount,
                variable_inclusion, acceptance_rates, f -> BART._chains_functionals(f),
            )
            message = sprint(
                showerror, try
                    verb(fit)
                catch err
                    err
                end
            )
            @test occursin("ShardedFit", message) && occursin("fit.fits", message)
        end
    end

    @testset "fit format 9: save and load" begin
        fit = bart_sharded(X, y; nshards = 2, seed = 5, run...)
        document = BART._fit_document(fit)
        @test document["version"] == 15
        loaded = BART._fit_from_document(deepcopy(document))
        @test loaded isa ShardedFit && loaded.shards == fit.shards && loaded.seed == fit.seed
        @test predict(loaded, X; draws = true) == predict(fit, X; draws = true)
        for format in (:binary, :json)
            io = IOBuffer()
            save_fit(io, fit; format = format)
            @test predict(load_fit(IOBuffer(take!(io))), X) == predict(fit, X)
        end
        # A record older than version 9 cannot hold a ShardedFit.
        old = deepcopy(document)
        old["version"] = 8
        @test_throws ArgumentError BART._fit_from_document(old)
    end

    @testset "exact: the pooled mean is the mixture of the shard posteriors" begin
        # Twelve rows, one predictor with four values, two shards of six rows
        # each; one tree, supplied offset. Each shard's exact posterior class
        # probability at three probes is computed by quadrature on the
        # full-data grid (validated by doubling the panels), and the pooled
        # mean must be their average.
        Xs = reshape([0.0, 0.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 0.0, 1.0, 2.0, 3.0], 12, 1)
        labels = [0, 0, 0, 1, 1, 0, 1, 1, 1, 0, 1, 1]
        shards = [1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2]
        probes = reshape([-0.5, 1.5, 3.5], 3, 1)
        offset, k, alpha, beta = 0.2, 1.0, 0.95, 1.0
        nbatch, batch = 60, 2_000
        fit = bart_sharded(
            Xs, labels; shards = shards,
            outcome = ProbitOutcome(; offset = offset), cutpoints = MidpointGrid(),
            ntrees = 1, k = k, alpha = alpha, beta = beta, nchains = 1, nburn = 1_000,
            nsave = nbatch * batch, seed = 2026120131
        )
        grid = fit.fits[1].data.cutpoints
        @test grid == [[0.5, 1.5, 2.5]]
        tau2 = (3 / k)^2
        exact = zeros(3)
        for h in 1:2
            rows = findall(==(h), shards)
            support = TreeReference.Support(
                Xs[rows, :], deepcopy(grid), alpha, beta,
                nothing, 1, ones(1)
            )
            reference = ProbitReference.posterior(
                support, Bool.(labels[rows]), offset, tau2, 1,
                probes; nodes = 40
            )
            fine = ProbitReference.posterior(
                support, Bool.(labels[rows]), offset, tau2, 1,
                probes; nodes = 80
            )
            @test maximum(abs, reference.probe_mean .- fine.probe_mean) <= 1.0e-12
            exact .+= reference.probe_mean ./ 2
        end
        draws = predict(fit, probes; draws = true)        # nsave × 2 × 3
        estimate = zeros(3)
        mcse = zeros(3)
        for q in 1:3, h in 1:2
            means = reshape(
                [
                    sum(view(draws, ((b - 1) * batch + 1):(b * batch), h, q)) / batch
                        for b in 1:nbatch
                ], nbatch, 1
            )
            e, s = m3_batch_summary(means)
            estimate[q] += only(e) / 2
            mcse[q] += only(s)^2 / 4
        end
        mcse .= sqrt.(mcse)
        @test all(<(0.01), mcse) && all(>(0), mcse)
        @test all(abs.(estimate .- exact) .<= 5 .* mcse)
        @test estimate ≈ predict(fit, probes)
        REFERENCE_MODE.progress && println(
            stderr, "  sharded exact mixture: worst |z| ",
            round(maximum(abs.(estimate .- exact) ./ mcse); digits = 2)
        )
    end
end
