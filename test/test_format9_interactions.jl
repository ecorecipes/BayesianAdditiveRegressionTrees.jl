# The six branches merged into fit format 9 (wave 4: bcf's scales, SoftBart's
# addendum, bartMachine's constraints and imputation, dbarts' live updates
# and the hot deck in bart, flexBART's sparse prior and outcomes, sharded
# probit BART) with each other: one list of added fields and one of added
# types, a record of version 8 holding a type added in version 9 refused by
# name, and the options of two branches on the same model together (the hot
# deck with row blocks and resume; live updates with row blocks), or refused
# by name where they do not combine.

using Random: Xoshiro
import DecisionTree   # forest imputation of bart_mia (an extension)

@testset "Fit format 9: the six branches together" begin
    message_of(f) = try
        f()
        ""
    catch err
        sprint(showerror, err)
    end

    @testset "one version, one list of fields, one list of types" begin
        # Version 10 (gap 24, DART's augment) and version 11 (decision 0021)
        # follow.
        @test BART._FIT_FORMAT_VERSION == 16
        @test BART._FIELDS_ADDED[9 - 3] == (9 => BART._FIELDS_ADDED_V9)
        @test Set(keys(BART._FIELDS_ADDED_V9)) ==
            Set(["BCFFit", "SoftFit", "MIAFit", "_MIADesign", "BARTFit", "FlexFit"])
        for (type, list) in BART._FIELDS_ADDED_V9
            T = getfield(BART, Symbol(type))
            @test all(name -> Symbol(first(name)) in fieldnames(T), list)
            # No field added in version 9 was added before.
            for (version, table) in BART._FIELDS_ADDED
                version < 9 || continue
                earlier = Set(first.(get(table, type, Pair{String, Function}[])))
                @test isempty(intersect(earlier, Set(first.(list))))
            end
        end
        @test BART._TYPES_ADDED_V9 == (
            "SoftVaryingFit", "SoftPartialLinearFit",
            "_MIAForestImputation", "_HotDeckRecord", "ShardedFit",
        )
        @test all(name -> isdefined(BART, Symbol(name)), BART._TYPES_ADDED_V9)
        for T in (SoftVaryingFit, SoftPartialLinearFit, ShardedFit)
            @test T <: BART._SavableFit
        end
    end

    rng = Xoshiro(909)
    n = 120
    Xc = rand(rng, n, 3)
    y = 2 .* Xc[:, 1] .- Xc[:, 2] .+ 0.2 .* randn(rng, n)
    X = Matrix{Union{Missing, Float64}}(Xc)
    for i in 3:11:n
        X[i, 1] = missing
    end
    X[5, 2] = missing
    kw = (ntrees = 6, nburn = 15, nsave = 10)

    @testset "a record of version 8 cannot hold a type added in version 9" begin
        old_message(fit) = message_of() do
            document = BART._fit_document(fit)
            document["version"] = 8
            BART._fit_from_document(document)
        end
        hot = bart(X, y; kw..., nchains = 2, seed = 1, missing_values = :hotdeck)
        @test occursin(
            "record of version 8 holds a _HotDeckRecord, added in version 9",
            old_message(hot)
        )
        labels = Xc[:, 1] .> 0.5
        sharded = bart_sharded(
            Xc, labels; nshards = 2, ntrees = 4, nburn = 5, nsave = 4,
            nchains = 1, seed = 2
        )
        @test occursin(
            "record of version 8 holds a ShardedFit, added in version 9",
            old_message(sharded)
        )
        z = randn(rng, n)
        varying = bart_soft_varying(Xc, z, y; ntrees = 3, nburn = 5, nsave = 4, seed = 3)
        @test occursin(
            "record of version 8 holds a SoftVaryingFit, added in version 9",
            old_message(varying)
        )
        Z = randn(rng, n, 2)
        partial = bart_soft_partial_linear(Xc, Z, y; ntrees = 3, nburn = 5, nsave = 4, seed = 4)
        @test occursin(
            "record of version 8 holds a SoftPartialLinearFit, added in version 9",
            old_message(partial)
        )
        forest = bart_mia(
            X, y; ntrees = 4, nburn = 5, nsave = 4, seed = 5, impute_forest = true,
            forest_options = (ntree = 20, iterations = 1)
        )
        @test occursin(
            "record of version 8 holds a _MIAForestImputation, added in version 9",
            old_message(forest)
        )
        # The same fits read back at version 9.
        for fit in (hot, sharded, varying, partial, forest)
            @test typeof(BART._fit_from_document(BART._fit_document(fit))) == typeof(fit)
        end
    end

    @testset "the hot deck with row blocks and resume" begin
        plain = bart(
            X, y; kw..., nchains = 2, seed = 7, missing_values = :hotdeck,
            retain = (:trees, :fitted)
        )
        # A block of at least n rows is the sampler without blocks.
        whole = bart(
            X, y; kw..., nchains = 2, seed = 7, missing_values = :hotdeck,
            retain = (:trees, :fitted), row_block = n
        )
        @test whole.imputation == plain.imputation
        @test whole.sigma == plain.sigma && whole.fitted_draws == plain.fitted_draws
        # With blocks, each chain is still blocked bart on its completed
        # matrix with the same grids and sigest, draw for draw, and the
        # imputation does not depend on the blocks.
        blocked = bart(
            X, y; kw..., nchains = 2, seed = 7, missing_values = :hotdeck,
            retain = (:trees, :fitted), row_block = 16
        )
        @test blocked.imputation == plain.imputation
        @test blocked.transition.row_block == 16
        @test blocked.model.missing_predictors === :hotdeck_per_chain
        record = blocked.imputation
        for chain in 1:2
            completed = Float64.(coalesce.(X, NaN))
            for (e, (i, j)) in enumerate(zip(record.rows, record.columns))
                completed[i, j] = record.values[e, chain]
            end
            reference = bart(
                completed, y; kw..., nchains = 2, seed = 7, row_block = 16,
                cutpoints = blocked.data.cutpoints, sigest = blocked.sigest,
                retain = (:trees, :fitted)
            )
            @test reference.sigma[:, chain] == blocked.sigma[:, chain]
            @test reference.fitted_draws[:, chain, :] == blocked.fitted_draws[:, chain, :]
        end
        # Resume keeps the blocks and each chain's imputation.
        more = resume(blocked; nsave = 5, seed = 8)
        @test more.imputation == blocked.imputation
        @test more.transition.row_block == 16
        @test more.model_fingerprint == blocked.model_fingerprint
        # Saved and loaded with both.
        io = IOBuffer()
        save_fit(io, blocked)
        @test load_fit(seekstart(io)) == blocked
    end

    @testset "live updates with row blocks" begin
        x_new = Xc[:, 1] .+ 0.01 .* sin.(1:n)
        y_new = 0.5 .* y .+ 1
        states(s) = (
            copy(s.residual), s.sigma2,
            [copy(state.tree.value) for state in s.trees],
            [copy(state.indices) for state in s.trees],
        )
        run!(s, pool) = pool ? BART._with_row_pool(() -> sample!(s, 15), s.workspace.rowpar, 4) :
            sample!(s, 15)
        results = map(((16, false), (16, true), (n, false), (nothing, false))) do (B, pool)
            s = B === nothing ? BARTSampler(Xc, y; ntrees = 6, seed = 12) :
                BARTSampler(Xc, y; ntrees = 6, seed = 12, row_block = B)
            run!(s, pool)
            set_predictor!(s, x_new; column = 1, mode = :force)
            set_response!(s, y_new; update_scale = true)
            run!(s, pool)
            @test validate_sampler(s)
            states(s)
        end
        # With blocks the result does not depend on the workers, and a block
        # of at least n rows is the sampler without blocks.
        @test results[1] == results[2]
        @test results[3] == results[4]
    end

    @testset "refused by name where the branches do not combine" begin
        NIE = BART.NotImplementedError
        # A sampler holds one chain on complete data: the hot deck is bart's.
        @test_throws NIE BARTSampler(Xc, y; missing_values = :hotdeck)
        @test occursin(
            "missing_values = :hotdeck in BARTSampler is not implemented",
            message_of(() -> BARTSampler(Xc, y; missing_values = :hotdeck))
        )
        data = BARTData(Xc, y)
        @test_throws NIE BARTSampler(data; sigest = 1.0, missing_values = :hotdeck)
        # Sharded probit BART does not run the hot deck.
        labels = Xc[:, 1] .> 0.5
        @test occursin(
            "missing_values = :hotdeck in bart_sharded is not implemented",
            message_of(() -> bart_sharded(X, labels; nshards = 2, missing_values = :hotdeck))
        )
    end
end
