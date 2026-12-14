# M9, bartMachine features: permutation variable selection and interaction
# detection on refits of the MIA model (src/mia_selection.jl). The
# deterministic parts (quantiles of R's type 7, the bisection for the global
# SE multiplier, the three thresholds) are checked against values worked out
# by hand or recomputed here from the returned null matrix; the refits are
# checked for reproducibility and for agreement with fits made directly.

using Random: Xoshiro

@testset "M9: permutation selection and interaction detection" begin
    BART = BayesianAdditiveRegressionTrees

    @testset "quantile of type 7" begin
        # R: quantile(1:10, 0.95, type = 7) is 9.55; quantile(c(3, 1, 2), 0.5) is 2.
        @test BART._quantile7(1:10, 0.95) ≈ 9.55 atol = 1.0e-12
        @test BART._quantile7([3.0, 1.0, 2.0], 0.5) == 2.0
        @test BART._quantile7([5.0], 0.95) == 5.0
        @test BART._quantile7([0.0, 1.0], 1.0) == 1.0
        @test BART._quantile7([0.0, 1.0], 0.25) == 0.25
    end

    @testset "global SE multiplier by bisection" begin
        # Twenty standardised maxima 1.5, 2.5, ..., 20.5 (some above 20).
        z = collect(1.5:1.0:20.5)
        C = BART._global_se_multiplier(z, 0.05)
        @test 1 <= C <= 20
        cover(c) = count(<=(c), z) / length(z)
        # Coverage reaches 0.95 between 18.5 and 19.5; the bisection lands
        # within its tolerance of that interval.
        @test cover(C + 0.02) >= 0.95
        @test cover(C - 0.02) <= 0.95
        @test BART._global_se_multiplier(fill(0.5, 10), 0.05) < 1.02   # all covered
        @test BART._global_se_multiplier(fill(30.0, 10), 0.05) > 19.98 # none covered
    end

    @testset "selection: thresholds recomputed from the null matrix" begin
        rng = Xoshiro(20261129)
        n = 80
        X = rand(rng, n, 4)
        y = 4 .* X[:, 1] .+ 2 .* sin.(3 .* X[:, 2]) .+ 0.3 .* randn(rng, n)
        sel = permutation_selection(
            X, y; nreplicates = 3, npermutations = 20, ntrees = 10,
            nburn = 50, nsave = 100, seed = 4
        )
        @test sel.names == ["x1", "x2", "x3", "x4"]
        @test size(sel.permuted) == (20, 4)
        @test isapprox(sum(sel.observed), 1.0; atol = 1.0e-12)
        @test all(isapprox.(sum(sel.permuted; dims = 2), 1.0; atol = 1.0e-12))
        P = sel.permuted
        a = 0.05
        for j in 1:4
            @test sel.local_thresholds[j] ≈ BART._quantile7(P[:, j], 1 - a)
        end
        @test sel.global_max_threshold ≈ BART._quantile7(vec(maximum(P; dims = 2)), 1 - a)
        m = vec(sum(P; dims = 1)) ./ 20
        sd = [sqrt(sum(abs2, P[:, j] .- m[j]) / 19) for j in 1:4]
        @test sel.global_se_thresholds ≈ m .+ sel.global_se_multiplier .* sd
        @test sel.local == [
            sel.names[j] for j in 1:4
                if sel.observed[j] > 0 && sel.observed[j] > sel.local_thresholds[j]
        ]
        @test sel.global_max == [
            sel.names[j] for j in 1:4
                if sel.observed[j] > 0 &&
                sel.observed[j] >= sel.global_max_threshold
        ]
        @test sel.global_se == [
            sel.names[j] for j in 1:4
                if sel.observed[j] > 0 &&
                sel.observed[j] >= sel.global_se_thresholds[j]
        ]
        # The strong signal is found by every threshold; x3 and x4 are noise.
        @test "x1" in sel.local && "x1" in sel.global_max && "x1" in sel.global_se
        @test !("x4" in sel.global_max)
        # The observed proportions are the mean over refits made with the seeds
        # the function derives, so a direct fit reproduces the first one.
        first_seed = rand(BART._chain_rng(sel.seed, 2), UInt64)
        direct = BART._mia_fit(
            BART._mia_design(X, nothing, false), y;
            BART._mia_refit_keywords(10, (; nburn = 50, nsave = 100))...,
            seed = first_seed
        )
        @test variable_inclusion(direct).pooled_proportion == let
            props = [
                variable_inclusion(
                    BART._mia_fit(
                        BART._mia_design(X, nothing, false), y;
                        BART._mia_refit_keywords(10, (; nburn = 50, nsave = 100))...,
                        seed = rand(BART._chain_rng(sel.seed, 1 + i), UInt64)
                    )
                ).pooled_proportion for i in 1:3
            ]
            @test sel.observed ≈ sum(props) ./ 3
            props[1]
        end
        # A seed reproduces the selection.
        again = permutation_selection(
            X, y; nreplicates = 3, npermutations = 20, ntrees = 10,
            nburn = 50, nsave = 100, seed = 4
        )
        @test again.permuted == sel.permuted && again.observed == sel.observed
        @test occursin("PermutationSelection", sprint(show, sel))
        # Errors.
        @test_throws ArgumentError permutation_selection(
            hcat(X, ones(n)), y;
            nreplicates = 1, npermutations = 5, ntrees = 5, nburn = 10, nsave = 20, seed = 1
        )
        @test_throws ArgumentError permutation_selection(X, y; npermutations = 1)
        @test_throws ArgumentError permutation_selection(X, y; nchains = 2)
    end

    @testset "interaction detection" begin
        rng = Xoshiro(7)
        n = 80
        X = Matrix{Union{Missing, Float64}}(rand(rng, n, 3))
        X[1:10, 2] .= missing
        y = 3 .* coalesce.(X[:, 1], 0.5) .* coalesce.(X[:, 2], 0.5) .+ 0.1 .* randn(rng, n)
        result = interaction_detection(
            X, y; nreplicates = 3, ntrees = 8, nburn = 30,
            nsave = 50, seed = 9, missing_indicators = true
        )
        @test result.names == ["x1", "x2", "x3", "M_x2"]
        @test size(result.counts) == (4, 4, 3)
        # Each replicate equals a direct fit with the derived seed.
        design = BART._mia_design(X, nothing, true)
        kw = BART._mia_refit_keywords(8, (; sigest = :ols, nburn = 30, nsave = 50))
        for r in 1:3
            direct = BART._mia_fit(
                design, y; kw...,
                seed = rand(BART._chain_rng(UInt64(9), r), UInt64)
            )
            @test result.counts[:, :, r] == interaction_counts(direct).counts
        end
        @test result.mean ≈ dropdims(sum(result.counts; dims = 3); dims = 3) ./ 3
        @test length(result.ranking) == 10
        @test issorted([r.mean for r in result.ranking]; rev = true)
    end
end
