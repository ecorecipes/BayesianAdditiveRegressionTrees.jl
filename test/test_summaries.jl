# M5: summaries of a fit (src/summaries.jl). Split counts are checked
# against a direct traversal of the retained trees, and partial dependence
# and ICE curves against brute force: prediction at the training rows with
# the variable overwritten, averaged by hand.

@testset "Summaries" begin
    message_of(f) = try
        f()
        ""
    catch err
        sprint(showerror, err)
    end

    rng = StableRNG(20261128)
    n = 50
    x = rand(rng, n)
    z = rand(rng, n)
    g = rand(rng, ["a", "b", "c"], n)
    s = rand(rng, ["lo", "mid", "hi"], n)
    w = Union{Missing, Float64}[rand(rng) < 0.2 ? missing : rand(rng) for _ in 1:n]
    y = sin.(3 .* x) .+ 2 .* (g .== "b") .+ (s .== "hi") .+ 0.1 .* randn(rng, n)
    table = (x = x, z = z, g = g, s = s, w = w)
    fit = bart(
        table, y; ordered = [:s => ["lo", "mid", "hi"]], missing_values = :indicator,
        ntrees = 8, nburn = 30, nsave = 15, nchains = 2, seed = 5
    )
    map = fit.data.preprocessing
    @test fit.data.feature_names ==
        ["x", "z", "g[a]", "g[b]", "g[c]", "s", "w", "w[missing]"]

    @testset "variable inclusion against the retained trees" begin
        # Split counts by model column, read directly from the compact trees.
        nsave, nchains, p = size(fit.varcounts)
        direct = zeros(Int, nsave, nchains, p)
        for (chain, forest) in enumerate(fit.forests), draw in 1:nsave
            for tree in 1:forest.ntrees
                index = (draw - 1) * forest.ntrees + tree
                for k in (forest.offset[index] + 1):forest.offset[index + 1]
                    v = forest.variable[k]
                    v == 0 || (direct[draw, chain, v] += 1)
                end
            end
        end
        @test direct == fit.varcounts

        by_column = variable_inclusion(fit; by = :column)
        @test by_column.names == fit.data.feature_names
        @test by_column.counts == direct
        inclusion = variable_inclusion(fit)
        @test inclusion.names == ["x", "z", "g", "s", "w"]
        groups = predictor_groups(fit)
        @test groups == [1, 2, 3, 3, 3, 4, 5, 5]
        for v in 1:5
            @test inclusion.counts[:, :, v] == dropdims(
                sum(direct[:, :, groups .== v]; dims = 3);
                dims = 3
            )
        end
        totals = sum(direct; dims = 3)
        for chain in 1:nchains, draw in 1:nsave, v in 1:5
            expected = totals[draw, chain] == 0 ? NaN :
                inclusion.counts[draw, chain, v] / totals[draw, chain]
            @test isequal(inclusion.proportions[draw, chain, v], expected)
        end
        @test inclusion.inclusion_probability ≈
            [count(>(0), inclusion.counts[:, :, v]) / (nsave * nchains) for v in 1:5]
        @test inclusion.mean_count ≈ [
            sum(inclusion.counts[:, :, v]) / (nsave * nchains)
                for v in 1:5
        ]
        nonempty = vec(totals) .> 0
        @test inclusion.mean_proportion ≈
            [sum(vec(inclusion.proportions[:, :, v])[nonempty]) / count(nonempty) for v in 1:5]
        @test all(isfinite, inclusion.mean_proportion)
        @test sum(inclusion.mean_proportion) ≈ 1
        @test occursin("by must be one of", message_of(() -> variable_inclusion(fit; by = :tree)))
    end

    # Brute force: overwrite the variable in every training row of the
    # table, predict the draws, average over rows.
    function brute_force(fit, table, name, value)
        columns = Dict(pairs(table))
        nrows = length(first(table))
        modified = merge(table, NamedTuple{(name,)}((fill(value, nrows),)))
        draws = predict(fit, modified; draws = true)
        return dropdims(sum(draws; dims = 3); dims = 3) ./ nrows, draws
    end

    @testset "partial dependence and ICE against brute force" begin
        for (name, grid) in (
                (:x, [0.1, 0.5, 0.9]), (:g, ["a", "b", "c"]),
                (:s, ["lo", "mid", "hi"]), (:w, Union{Missing, Float64}[0.2, missing, 0.8]),
            )
            pd = partial_dependence(fit, name; grid = grid, ice = true, level = 0.9)
            @test pd.variable == String(name)
            @test isequal(pd.grid, collect(grid))
            @test size(pd.draws) == (15, 2, 3)
            for (k, value) in enumerate(grid)
                expected, draws = brute_force(fit, table, name, value)
                @test pd.draws[:, :, k] ≈ expected rtol = 1.0e-12
                pooled = sort(vec(expected))
                @test pd.mean[k] ≈ sum(pooled) / length(pooled) rtol = 1.0e-12
                @test pd.lower[k] ≈ BART._sorted_quantile(pooled, 0.05) rtol = 1.0e-12
                @test pd.upper[k] ≈ BART._sorted_quantile(pooled, 0.95) rtol = 1.0e-12
                for i in (1, 17, n)
                    row = sort(vec(draws[:, :, i]))
                    @test pd.ice_mean[i, k] ≈ sum(row) / length(row) rtol = 1.0e-12
                    @test pd.ice_lower[i, k] ≈ BART._sorted_quantile(row, 0.05) rtol = 1.0e-12
                    @test pd.ice_upper[i, k] ≈ BART._sorted_quantile(row, 0.95) rtol = 1.0e-12
                end
            end
            # The PD curve is the row average of the ICE curves, draw by draw,
            # so its mean is the average of the ICE means.
            @test pd.mean ≈ vec(sum(pd.ice_mean; dims = 1)) ./ n rtol = 1.0e-12
        end
        # A subset of rows, by index of the training rows.
        rows = [3, 9, 27]
        sub = partial_dependence(fit, "x"; grid = [0.3], rows = rows)
        modified = (x = fill(0.3, 3), z = z[rows], g = g[rows], s = s[rows], w = w[rows])
        @test vec(sub.draws) ≈ vec(sum(predict(fit, modified; draws = true); dims = 3)) ./ 3
        # The default grids: training levels of a categorical, training
        # percentiles of a numeric variable.
        @test partial_dependence(fit, :g).grid == ["a", "b", "c"]
        default = partial_dependence(fit, 1; ngrid = 5)
        @test default.grid == unique(map.variables[1].quantiles[[1, 26, 51, 76, 101]])
        @test default.grid[1] == minimum(x) && default.grid[end] == maximum(x)
        # A matrix fit.
        matrix_fit = bart(hcat(x, z), y; ntrees = 5, nburn = 10, nsave = 10, seed = 3)
        pd = partial_dependence(matrix_fit, 2; grid = [0.5])
        X = hcat(x, fill(0.5, n))
        @test vec(pd.draws) ≈ vec(sum(predict(matrix_fit, X; draws = true); dims = 3)) ./ n
    end

    @testset "argument errors" begin
        @test occursin("no input variable \"q\"", message_of(() -> partial_dependence(fit, :q)))
        @test occursin("between 1 and 5", message_of(() -> partial_dependence(fit, 9)))
        @test occursin(
            "was not seen in training",
            message_of(() -> partial_dependence(fit, :g; grid = ["zz"]))
        )
        @test occursin(
            "rows must be between 1 and", message_of(
                () ->
                partial_dependence(fit, :x; rows = [0])
            )
        )
        @test occursin(
            "level must satisfy", message_of(
                () ->
                partial_dependence(fit, :x; level = 1.0)
            )
        )
        summary_only = bart(
            hcat(x, z), y; ntrees = 3, nburn = 3, nsave = 3, seed = 1,
            retain = :summary
        )
        @test occursin(
            "needs retained trees",
            message_of(() -> partial_dependence(summary_only, 1))
        )
        @test size(variable_inclusion(summary_only).counts) == (3, 1, 2)
    end

    @testset "partial dependence of a probit fit follows predict" begin
        binary = Float64.((x .> 0.5) .| (g .== "b"))
        probit = bart(
            (x = x, g = g), binary; outcome = ProbitOutcome(), ntrees = 6,
            nburn = 10, nsave = 10, seed = 7
        )
        pd = partial_dependence(probit, :g; ice = true)
        for (k, level) in enumerate(pd.grid)
            draws = predict(probit, (x = x, g = fill(level, n)); draws = true)
            @test pd.draws[:, :, k] ≈ dropdims(sum(draws; dims = 3); dims = 3) ./ n rtol = 1.0e-12
            @test pd.ice_mean[5, k] ≈ sum(draws[:, :, 5]) / 10 rtol = 1.0e-12
        end
        @test all(0 .<= pd.draws .<= 1)
    end
end
