# Backlog gap 6: the hot deck inside `bart` (`missing_values = :hotdeck`),
# from design note specs/bart-r-hotdeck-and-weights-addendum-1.
#
# The order of a fit is checked step by step, each step against an
# independent computation: the grids against the grid rule applied to the
# observed values of each column; the default sigest against the
# least-squares estimate on the complete rows; each chain's imputation
# against `hotdeck_impute`'s rule replayed from the chain's stream (whose law
# test/test_hotdeck.jl checks against exact probabilities); and the chains
# against plain `bart` on the completed matrix with the same grids and
# sigest, draw for draw, which shows that nothing is imputed again during the
# sweeps. Then the probes, prediction, resume, save and load, and refusals.

using Random: Xoshiro

@testset "Hot deck inside bart (gap 6)" begin
    rng = Xoshiro(31)
    n = 60
    a = rand(rng, n)
    b = rand(rng, n)
    c = Float64.(rand(rng, 0:9, n))
    y = 3 .* a .+ c ./ 3 .+ randn(rng, n)
    X = Matrix{Union{Missing, Float64}}(hcat(a, b, c))
    for i in (2, 7, 11, 19, 30)
        X[i, 1] = missing
    end
    X[7, 3] = missing
    X[40, 3] = NaN          # NaN counts as missing too
    mask = [ismissing(v) || isnan(v) for v in X]
    complete = [i for i in 1:n if !any(view(mask, i, :))]
    observed(j) = Float64[X[i, j] for i in 1:n if !mask[i, j]]
    kw = (ntrees = 10, nburn = 30, nsave = 20)

    @testset "grids, sigest and imputation per chain" begin
        for grid in (nothing, QuantileGrid(7), UniformGrid(5))
            fit = bart(
                X, y; kw..., nchains = 3, seed = 11, missing_values = :hotdeck,
                cutpoints = grid, retain = (:trees, :fitted)
            )
            @test fit.model.missing_predictors === :hotdeck_per_chain
            # Each column's grid from its observed values only.
            for j in 1:3
                expected = BARTData(
                    reshape(observed(j), :, 1), observed(j);
                    cutpoints = grid
                ).cutpoints[1]
                @test fit.data.cutpoints[j] == expected
            end
            @test fit.data.cutpoint_source ===
                (
                grid === nothing ? :training_midpoints :
                    grid isa QuantileGrid ? :training_quantiles : :training_uniform
            )
            # The default sigest on the complete rows.
            cc = noise_scale_estimate(Float64.(X[complete, :]), y[complete])
            @test fit.sigest == cc.sigest && fit.sigest_method == cc.method
            # Each chain's imputation is the hot deck replayed from its stream.
            record = fit.imputation
            @test [(i, j) for (i, j) in zip(record.rows, record.columns)] ==
                [(i, j) for i in 1:n for j in 1:3 if mask[i, j]]
            values = Float64.(coalesce.(X, NaN))
            for chain in 1:3
                completed = copy(values)
                BART._hotdeck!(
                    BART._hotdeck_rng(fit.transition.seed, chain), completed,
                    BitMatrix(mask), "X"
                )
                @test record.values[:, chain] ==
                    [completed[i, j] for (i, j) in zip(record.rows, record.columns)]
                # Every imputed value is an observed value of its column.
                for (e, j) in enumerate(record.columns)
                    @test record.values[e, chain] in observed(j)
                end
                # The chain is plain bart on its completed matrix, with the same
                # grids and sigest, draw for draw: nothing is redrawn later.
                plain = bart(
                    completed, y; kw..., nchains = 3, seed = 11,
                    cutpoints = fit.data.cutpoints, sigest = fit.sigest,
                    retain = (:trees, :fitted)
                )
                @test plain.sigma[:, chain] == fit.sigma[:, chain]
                @test plain.fitted_draws[:, chain, :] == fit.fitted_draws[:, chain, :]
                @test BART._chain_data(fit, chain).bins ==
                    bin_predictors(fit.data, completed)
            end
            # The chains impute independently.
            @test record.values[:, 1] != record.values[:, 2] ||
                record.values[:, 2] != record.values[:, 3]
            @test fit == bart(
                X, y; kw..., nchains = 3, seed = 11, missing_values = :hotdeck,
                cutpoints = grid, retain = (:trees, :fitted)
            )
        end
    end

    @testset "probes share the training imputation or draw their own" begin
        fit = bart(
            X, y; kw..., nchains = 2, seed = 4, missing_values = :hotdeck,
            probes = X, retain = (:trees, :fitted, :probes)
        )
        @test fit.imputation.probes_shared
        @test fit.probe_draws == fit.fitted_draws
        @test isequal(fit.probes, Float64.(coalesce.(X, NaN)))
        # A probe matrix that differs from X: donors among the probe rows.
        P = Matrix{Union{Missing, Float64}}(fill(5.0, 6, 3))
        P[:, 2] .= 0.1:0.1:0.6
        P[2, 1] = missing
        P[4, 2] = missing
        fit2 = bart(
            X, y; kw..., nchains = 2, seed = 4, missing_values = :hotdeck,
            probes = P, retain = (:trees, :probes)
        )
        @test !fit2.imputation.probes_shared
        @test fit2.imputation.probe_rows == [2, 4] && fit2.imputation.probe_columns == [1, 2]
        @test all(==(5.0), fit2.imputation.probe_values[1, :])
        @test all(v -> v in 0.1:0.1:0.6, fit2.imputation.probe_values[2, :])
        # Each chain's probe draws are its trees at its completed probes.
        for chain in 1:2
            Pc = Float64.(coalesce.(P, 0.0))
            Pc[2, 1] = fit2.imputation.probe_values[1, chain]
            Pc[4, 2] = fit2.imputation.probe_values[2, chain]
            @test fit2.probe_draws[:, chain, :] ≈ predict(fit2, Pc; draws = true)[:, chain, :]
        end
    end

    @testset "no missing value: the plain fit, bit for bit" begin
        Xc = Matrix{Union{Missing, Float64}}(hcat(a, b, c))
        @test bart(Xc, y; kw..., seed = 3, missing_values = :hotdeck) ==
            bart(hcat(a, b, c), y; kw..., seed = 3)
        @test bart(hcat(a, b, c), y; kw..., seed = 3, missing_values = :hotdeck).imputation ===
            nothing
    end

    @testset "outcomes, offsets, weights" begin
        labels = Float64.(y .> sort(y)[n ÷ 2])
        p = bart(
            X, labels; kw..., seed = 2, outcome = ProbitOutcome(),
            missing_values = :hotdeck
        )
        @test p.model.missing_predictors === :hotdeck_per_chain && p.imputation !== nothing
        g = bart(
            X, y; kw..., seed = 2, missing_values = :hotdeck, offset = fill(1.0, n),
            weights = fill(2.0, n), sample_leaf_scale = true
        )
        cc = noise_scale_estimate(Float64.(X[complete, :]), y[complete] .- 1.0)
        @test g.sigest == cc.sigest
        @test g.model.offset_sha256 !== nothing && g.leaf_variance !== nothing
    end

    @testset "prediction, inspection, resume, save and load" begin
        fit = bart(
            X, y; kw..., nchains = 2, seed = 8, missing_values = :hotdeck,
            probes = X, retain = (:trees, :probes), keep_burnin = true
        )
        err = try
            predict(fit, X)
        catch e
            e
        end
        @test err isa ArgumentError && occursin("does not impute", sprint(showerror, err))
        Xdone = Float64.(coalesce.(X, 0.5))
        Xdone[40, 3] = 0.5
        @test length(predict(fit, Xdone)) == n
        # Training-row functions route each chain's own completed rows.
        for chain in 1:2
            bins = BART._chain_data(fit, chain).bins
            nodes = tree_nodes(fit; draw = 1, chain = chain)
            @test all(nodes.n[nodes.node .== 1] .== n)
            @test leaf_membership(fit; draw = 2, chain = chain) ==
                [
                leaf_node(t, bins, i) for i in 1:n, t in retained_trees(
                        fit; draw = 2,
                        chain = chain
                    )
            ]
        end
        warm = warmup_draws(fit)
        @test size(warm.fitted) == (30, 2, n)
        @test size(partial_dependence(fit, 1).mean, 1) > 1
        # Resume continues each chain on its own imputation.
        more = resume(fit; nsave = 10, seed = 9)
        @test more.imputation == fit.imputation
        @test more.model_fingerprint == fit.model_fingerprint
        @test size(more.probe_draws) == (10, 2, n)
        # Save and load.
        io = IOBuffer()
        save_fit(io, fit)
        seekstart(io)
        loaded = load_fit(io)
        @test loaded == fit && loaded.imputation == fit.imputation
        @test BART._chain_data(loaded, 2).bins == BART._chain_data(fit, 2).bins
        # A record of format 8 reads as a fit without imputation.
        plain = bart(hcat(a, b, c), y; kw..., seed = 1)
        document = BART._fit_document(plain)
        BART._strip_added_fields!(document["fit"], 8)
        document["version"] = 8
        @test BART._fit_from_document(document) == plain
    end

    @testset "refusals" begin
        @test_throws ArgumentError bart(X, y; kw..., seed = 1)           # the default
        @test_throws ArgumentError bart(X, y; kw..., seed = 1, missing_values = :median)
        allmissing = copy(X)
        allmissing[:, 2] .= missing
        @test_throws ArgumentError bart(
            allmissing, y; kw..., seed = 1,
            missing_values = :hotdeck
        )
        # No complete row and no sigest: refused; with sigest it runs.
        nocomplete = copy(X)
        nocomplete[1:30, 1] .= missing
        nocomplete[31:60, 2] .= missing
        @test_throws ArgumentError bart(
            nocomplete, y; kw..., seed = 1,
            missing_values = :hotdeck
        )
        @test bart(
            nocomplete, y; kw..., seed = 1, missing_values = :hotdeck,
            sigest = 1.0
        ).sigest_method === :supplied
        bad_probes = Matrix{Union{Missing, Float64}}(fill(1.0, 3, 3))
        bad_probes[:, 1] .= missing
        @test_throws ArgumentError bart(
            X, y; kw..., seed = 1, missing_values = :hotdeck,
            probes = bad_probes, retain = (:trees, :probes)
        )
        table = (a = X[:, 1], b = X[:, 2], c = X[:, 3])
        @test_throws BART.NotImplementedError bart(
            table, y; kw..., seed = 1,
            missing_values = :hotdeck
        )
    end
end
