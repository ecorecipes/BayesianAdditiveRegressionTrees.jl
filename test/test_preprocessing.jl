# M5: predictors from tables (src/preprocessing.jl) and the cutpoint grid
# rules with a maximum count (src/data.jl). Every encoding path is checked
# against a hand-written expected matrix; the map is checked to be fitted on
# the training rows only and applied unchanged to new rows; and the
# fingerprint inputs are checked to record every option that changes the
# model and nothing that does not.

using Tables: Tables

@testset "Predictors from tables" begin
    message_of(f) = try
        f()
        ""
    catch err
        sprint(showerror, err)
    end

    @testset "numeric columns: plain map, same model as the matrix" begin
        x1 = [0.5, 1.5, 2.0, 3.0]
        x2 = [10, 20, 30, 40]                     # integers are numeric
        table = (x1 = x1, x2 = x2)
        map = PredictorMap(table)
        @test map.column_names == ["x1", "x2"]
        @test map.column_variable == [1, 2]
        @test map.column_role == [:numeric, :numeric]
        @test BART._is_plain(map)
        @test encode_predictors(map, table) == hcat(x1, Float64.(x2))
        y = [1.0, 2.0, 0.5, 3.0]
        from_table = BARTData(table, y)
        from_matrix = BARTData(hcat(x1, Float64.(x2)), y; feature_names = ["x1", "x2"])
        @test from_table.features_sha256 == from_matrix.features_sha256
        @test from_table.cutpoints_sha256 == from_matrix.cutpoints_sha256
        @test from_table.bins == from_matrix.bins
        # The digest of a plain map is the one of format 1, unchanged.
        @test from_matrix.features_sha256 ==
            bytes2hex(sha256(BART._features_canonical_string(["x1", "x2"])))
        # A matrix fit records a plain map too, with names x1, x2, ...
        @test BARTData(hcat(x1, x2), y).preprocessing.column_names == ["x1", "x2"]
        @test predictor_groups(from_matrix) == [1, 2]
        # Percentiles are kept for display; they do not enter the digest.
        @test map.variables[1].quantiles[1] == 0.5
        @test map.variables[1].quantiles[end] == 3.0
        @test length(map.variables[1].quantiles) == 101
    end

    @testset "unordered categoricals: dummy coding convention" begin
        table = (
            g3 = ["b", "a", "c", "a"], g2 = [:no, :yes, :yes, :no],
            flag = [true, false, true, true], one = ["k", "k", "k", "k"],
            code = [3, 1, 2, 3],
        )
        map = PredictorMap(table; categorical = [:code])
        # More than two levels: one indicator per level, levels sorted. Two
        # levels: one indicator, for the second level. One level: one
        # (constant) indicator. Bool: levels false, true. Real codes sort
        # numerically.
        @test map.column_names == [
            "g3[a]", "g3[b]", "g3[c]", "g2[yes]", "flag[true]",
            "one[k]", "code[1]", "code[2]", "code[3]",
        ]
        @test map.column_variable == [1, 1, 1, 2, 3, 4, 5, 5, 5]
        @test predictor_groups(
            BARTData(
                table, [1.0, 2.0, 3.0, 4.0];
                categorical = [:code]
            )
        ) == map.column_variable
        @test [v.kind for v in map.variables] == fill(:unordered, 5)
        @test map.variables[3].levels == ["false", "true"]
        expected = [
            0 1 0 0 1 1 0 0 1;
            1 0 0 1 0 1 1 0 0;
            0 0 1 1 1 1 0 1 0;
            1 0 0 0 1 1 0 0 1
        ]
        @test encode_predictors(map, table) == expected
        @test !BART._is_plain(map)
        @test BART._categorical_predictors_option(map) === :one_hot_train_fitted
        # Sorting by value, not by string: 2 before 10.
        @test PredictorMap((c = [10, 2, 2],); categorical = "c").variables[1].levels ==
            ["2", "10"]
    end

    @testset "unseen levels: error by default, OTHER on request" begin
        train = (g = ["a", "b", "a"], h = ["x", "y", "z"])
        strict = PredictorMap(train)
        @test occursin(
            "column g has the level \"c\" at row 2, which was not seen in training",
            message_of(() -> encode_predictors(strict, (g = ["a", "c"], h = ["x", "x"])))
        )
        other = PredictorMap(train; unseen_levels = :other)
        # With OTHER a two-level factor gets both indicators, so OTHER (all
        # zeros) differs from both levels.
        @test other.column_names == ["g[a]", "g[b]", "h[x]", "h[y]", "h[z]"]
        @test encode_predictors(other, (g = ["c", "b"], h = ["w", "z"])) ==
            [0 0 0 0 0; 0 1 0 0 1]
        ordered = PredictorMap(
            (s = ["lo", "hi"],); ordered = [:s => ["lo", "hi"]],
            unseen_levels = :other
        )
        @test occursin(
            "not one of its ordered training levels",
            message_of(() -> encode_predictors(ordered, (s = ["mid"],)))
        )
    end

    @testset "ordered categoricals: integer codes in level order" begin
        table = (size = ["M", "S", "L", "M"], grade = [1, 3, 2, 2])
        map = PredictorMap(
            table; ordered = Dict(
                :size => ["S", "M", "L"],
                "grade" => [3, 2, 1]
            )
        )
        @test map.column_names == ["size", "grade"]
        @test map.column_role == [:ordered, :ordered]
        @test map.variables[1].levels == ["S", "M", "L"]
        @test encode_predictors(map, table) == [2 3; 1 1; 3 2; 2 2]
        @test occursin(
            "not one of its levels",
            message_of(() -> PredictorMap((s = ["S", "XL"],); ordered = [:s => ["S", "M"]]))
        )
        @test occursin(
            "named in both categorical and ordered",
            message_of(
                () -> PredictorMap(
                    (s = ["S"],); categorical = [:s],
                    ordered = [:s => ["S"]]
                )
            )
        )
        @test occursin(
            "is not in the table",
            message_of(() -> PredictorMap((s = ["S"],); ordered = [:t => ["S"]]))
        )
    end

    @testset "missing values: error, impute, indicator" begin
        w = Union{Missing, Float64}[1.0, missing, 4.0, 10.0]
        g = Union{Missing, String}["a", "b", missing, "b"]
        s = Union{Missing, String}["lo", missing, "hi", "hi"]
        table = (w = w, g = g, s = s)
        @test occursin(
            "column w has 1 missing value(s) and missing_values = :error",
            message_of(() -> PredictorMap(table))
        )
        # A column typed to allow missing values but without any is fine.
        @test PredictorMap((w = Union{Missing, Float64}[1.0, 2.0],)).column_names == ["w"]

        imputed = PredictorMap(
            table; missing_values = :impute,
            ordered = [:s => ["lo", "hi"]]
        )
        @test imputed.column_names == ["w", "g[b]", "s"]
        # Median of 1, 4, 10 is 4; the mode of g is b; the lower median code
        # of s (lo, hi, hi) is 2.
        @test imputed.variables[1].impute_value == 4.0
        @test imputed.variables[2].impute_level == 2
        @test imputed.variables[3].impute_level == 2
        @test encode_predictors(imputed, table) == [1 0 1; 4 1 2; 4 1 2; 10 1 2]
        mean_imputed = PredictorMap(
            table; missing_values = :impute, impute = :mean,
            ordered = [:s => ["lo", "hi"]]
        )
        @test mean_imputed.variables[1].impute_value == 5.0
        @test BART._missing_predictors_option(imputed) === :impute_train_fitted
        # Imputation applies to a column that had no missing value in training.
        clean = PredictorMap((x = [1.0, 2.0, 3.0],); missing_values = :impute)
        @test encode_predictors(clean, (x = [missing, 5.0],)) == reshape([2.0, 5.0], 2, 1)

        indicated = PredictorMap(
            table; missing_values = :indicator,
            ordered = [:s => ["lo", "hi"]]
        )
        # g has two levels, so one indicator (for b) plus its missingness
        # indicator.
        @test indicated.column_names ==
            ["w", "w[missing]", "g[b]", "g[missing]", "s", "s[missing]"]
        @test indicated.column_variable == [1, 1, 2, 2, 3, 3]
        @test indicated.column_role == [
            :numeric, :missing_indicator, :dummy,
            :missing_indicator, :ordered, :missing_indicator,
        ]
        # An unordered missing value is a level of its own; numeric and
        # ordered values are imputed and flagged.
        @test encode_predictors(indicated, table) == [
            1 0 0 0 1 0;
            4 1 1 0 2 1;
            4 0 0 1 2 0;
            10 0 1 0 2 0
        ]
        three = PredictorMap(
            (g = Union{Missing, String}["a", "b", "c", missing],);
            missing_values = :indicator
        )
        @test three.column_names == ["g[a]", "g[b]", "g[c]", "g[missing]"]
        @test encode_predictors(three, (g = [missing, "c"],)) == [0 0 0 1; 0 0 1 0]
        @test BART._missing_predictors_option(indicated) ===
            :indicator_and_impute_train_fitted
        # Under :indicator a column without missing values in training has
        # no indicator, so a missing value at prediction is an error.
        partial = PredictorMap(
            (x = [1.0, 2.0], z = Union{Missing, Float64}[missing, 1.0]);
            missing_values = :indicator
        )
        @test partial.column_names == ["x", "z", "z[missing]"]
        @test occursin(
            "column x has a missing value at row 1, but the column had no " *
                "missing value in training",
            message_of(() -> encode_predictors(partial, (x = [missing], z = [1.0])))
        )
        @test occursin("NaN", message_of(() -> PredictorMap((x = [1.0, NaN],))))
        @test occursin(
            "no value that is not missing",
            message_of(
                () -> PredictorMap(
                    (x = [missing, missing],);
                    missing_values = :impute
                )
            )
        )
    end

    @testset "the map is fitted on training rows only" begin
        train = (x = [1.0, 2.0, 3.0, missing], g = ["a", "b", "a", "a"])
        map = PredictorMap(train; missing_values = :impute)
        snapshot = deepcopy(map)
        # New rows with a very different distribution: the imputation value
        # and the levels stay those of training, and the map is not mutated.
        new = (x = [missing, 100.0, missing], g = ["b", "b", "b"])
        encoded = encode_predictors(map, new)
        @test encoded[:, 1] == [2.0, 100.0, 2.0]
        @test encoded[:, 2] == [1.0, 1.0, 1.0]
        @test map == snapshot
        # Encoding the training table reproduces the training model matrix,
        # and binning it reproduces the stored training bins.
        data = BARTData(train, [1.0, 2.0, 3.0, 4.0]; missing_values = :impute)
        @test bin_predictors(data, encode_predictors(data.preprocessing, train)) == data.bins
        # Column order and extra columns of a new table do not matter; a
        # missing column does.
        @test encode_predictors(map, (y = [0, 0], g = ["b", "a"], x = [1.0, 2.0])) ==
            [1.0 1.0; 2.0 0.0]
        @test occursin(
            "the table has no column x",
            message_of(() -> encode_predictors(map, (g = ["a"],)))
        )
    end

    @testset "fingerprint inputs record the encoding" begin
        y = [1.0, 2.0, 3.0, 4.0]
        base = (x = [1.0, 2.0, 3.0, 4.0], g = ["a", "b", "c", "a"])
        digest(table; kwargs...) = BARTData(table, y; kwargs...).features_sha256
        reference = digest(base)
        @test digest(base) == reference
        @test digest(base; unseen_levels = :other) != reference
        @test digest(base; missing_values = :impute) != reference
        @test digest(base; missing_values = :impute, impute = :mean) !=
            digest(base; missing_values = :impute)
        @test digest(merge(base, (g = ["a", "b", "d", "a"],))) != reference
        @test digest(base; categorical = [:x]) != reference
        @test digest(base; ordered = [:g => ["c", "b", "a"]]) != reference
        # A different training distribution of x leaves the map's digest
        # alone (percentiles are display data), while the grids differ.
        other = BARTData(merge(base, (x = [1.0, 2.0, 3.0, 5.0],)), y)
        @test other.features_sha256 == reference
        @test other.cutpoints_sha256 != BARTData(base, y).cutpoints_sha256
        config = gaussian_model_config(
            BARTData(base, y; missing_values = :impute);
            sigest = 1.0
        )
        @test config.categorical_predictors === :one_hot_train_fitted
        @test config.missing_predictors === :impute_train_fitted
        plain = gaussian_model_config(BARTData((x = base.x,), y); sigest = 1.0)
        @test plain.categorical_predictors === :reject
        @test plain.missing_predictors === :reject
        @test_throws ArgumentError gaussian_model_config(
            BARTData(base, y); sigest = 1.0,
            categorical_predictors = :reject
        )
    end

    @testset "argument errors" begin
        @test occursin(
            "missing_values must be one of",
            message_of(() -> PredictorMap((x = [1.0],); missing_values = :drop))
        )
        @test occursin(
            "impute must be one of",
            message_of(() -> PredictorMap((x = [1.0],); impute = :mode))
        )
        @test occursin(
            "unseen_levels must be one of",
            message_of(() -> PredictorMap((x = [1.0],); unseen_levels = :ignore))
        )
        @test occursin("needs a Tables.jl table", message_of(() -> PredictorMap(ones(2, 2))))
        @test occursin(
            "neither real nor categorical",
            message_of(() -> PredictorMap((x = [1.0 + 2im, 3.0im],)))
        )
        @test occursin(
            "model column names derived from the table are not unique",
            message_of(
                () -> PredictorMap(
                    (var"g[a]" = [1.0, 2.0], g = ["a", "b"]);
                    unseen_levels = :other
                )
            )
        )
        @test occursin(
            "feature_names must be nothing",
            message_of(
                () -> BARTData(
                    ones(2, 1), [1.0, 2.0]; feature_names = ["a"],
                    preprocessing = PredictorMap((a = [1.0, 2.0],))
                )
            )
        )
        @test occursin(
            "has 1 model columns, but X has 2",
            message_of(
                () -> BARTData(
                    ones(2, 2), [1.0, 2.0];
                    preprocessing = PredictorMap((a = [1.0, 2.0],))
                )
            )
        )
        @test occursin(
            "a Tables.jl table is also accepted",
            message_of(() -> bart([1.0, 2.0], [1.0, 2.0]))
        )
        @test occursin(
            "feature_names cannot be passed with a table",
            message_of(() -> bart((a = [1.0, 2.0],), [1.0, 2.0]; feature_names = ["b"]))
        )
        # The matrix path names the table route for missing values.
        @test occursin(
            "pass the predictors as a Tables.jl table",
            message_of(() -> BARTData([1.0 missing; 2.0 3.0], [1.0, 2.0]))
        )
    end

    @testset "prediction from tables" begin
        rng = StableRNG(20261128)
        n = 40
        x = rand(rng, n)
        g = rand(rng, ["a", "b", "c"], n)
        y = sin.(3 .* x) .+ (g .== "b")
        table = (x = x, g = g)
        fit = bart(table, y; ntrees = 5, nburn = 10, nsave = 10, seed = 11)
        @test fit.data.feature_names == ["x", "g[a]", "g[b]", "g[c]"]
        encoded = encode_predictors(fit.data.preprocessing, table)
        # A table and its encoding give the same model and the same draws
        # as the matrix fit with the same map.
        same = bart(
            encoded, y; preprocessing = fit.data.preprocessing, ntrees = 5,
            nburn = 10, nsave = 10, seed = 11
        )
        @test same == fit
        @test predict(fit, table; draws = true) == BART._predict!(
            Array{Float64, 3}(undef, 10, 1, n), fit, encoded
        )
        @test fitted(fit) ≈ predict(fit, table) rtol = 1.0e-12
        draws = predict(fit, table; draws = true)
        interval = credible_interval(fit, table; level = 0.8)
        for i in (1, 7, n)
            column = sort(vec(draws[:, :, i]))
            @test interval.lower[i] == BART._sorted_quantile(column, 0.1)
            @test interval.upper[i] == BART._sorted_quantile(column, 0.9)
        end
        # A non-plain fit rejects an unencoded matrix.
        @test occursin(
            "new predictors must be a table",
            message_of(() -> predict(fit, hcat(x, x)))
        )
        # A plain fit accepts both.
        plain = bart((u = x,), y; ntrees = 5, nburn = 5, nsave = 5, seed = 1)
        @test predict(plain, (u = x[1:3],)) == predict(plain, reshape(x[1:3], 3, 1))
        @test plain == bart(
            reshape(x, n, 1), y; feature_names = ["u"], ntrees = 5,
            nburn = 5, nsave = 5, seed = 1
        )
        @test size(posterior_predictive(fit, table; rng = StableRNG(1))) == (10, 1, n)
    end
end

@testset "Cutpoint grids with a maximum count" begin
    message_of(f) = try
        f()
        ""
    catch err
        sprint(showerror, err)
    end
    y4 = [1.0, 2.0, 3.0, 4.0]

    @testset "quantile grid" begin
        rng = StableRNG(7)
        for trial in 1:20
            n = rand(rng, 5:60)
            column = round.(rand(rng, n) .* rand(rng, [3, 10, 1000]))
            m = rand(rng, 1:12)
            data = BARTData(reshape(column, n, 1), collect(1.0:n); cutpoints = QuantileGrid(m))
            full = BARTData(reshape(column, n, 1), collect(1.0:n))
            grid = data.cutpoints[1]
            @test data.cutpoint_source === :training_quantiles
            @test length(grid) <= m
            @test issubset(grid, full.cutpoints[1])
            @test issorted(grid; lt = <)
            if length(full.cutpoints[1]) <= m
                @test grid == full.cutpoints[1]
            end
            # Brute force: the cutpoints are exactly the midpoints above the
            # values of rank ceil(j n / (m + 1)).
            if length(full.cutpoints[1]) > m
                sorted = sort(column)
                distinct = unique(sorted)
                expected = Float64[]
                for j in 1:m
                    a = sorted[max(cld(j * n, m + 1), 1)]
                    d = findfirst(==(a), distinct)
                    d < length(distinct) && push!(expected, (distinct[d] + distinct[d + 1]) / 2)
                end
                @test grid == sort(unique(expected))
            end
            # Routing follows the literal rule x <= c.
            compared, mismatches = m1_check_routing(
                data.bins, reshape(column, n, 1),
                data.cutpoints
            )
            @test mismatches == 0
        end
        @test BARTData(
            reshape(collect(1.0:9.0), 9, 1), collect(1.0:9.0);
            cutpoints = QuantileGrid(2)
        ).cutpoints[1] == [3.5, 6.5]
    end

    @testset "uniform grid" begin
        X = reshape([0.0, 1.0, 2.0, 3.0, 4.0, 10.0], 6, 1)
        data = BARTData(X, collect(1.0:6.0); cutpoints = UniformGrid(4))
        @test data.cutpoints[1] == [2.0, 4.0, 6.0, 8.0]
        @test data.cutpoint_source === :training_uniform
        @test data.bins[:, 1] == UInt8[0, 0, 0, 1, 1, 4]
        # Few distinct values: the midpoint grid.
        @test BARTData(X, collect(1.0:6.0); cutpoints = UniformGrid(5)).cutpoints[1] ==
            [0.5, 1.5, 2.5, 3.5, 7.0]
        @test BARTData(ones(4, 1), y4; cutpoints = UniformGrid(3)).cutpoints[1] == Float64[]
        rng = StableRNG(8)
        for trial in 1:20
            n = rand(rng, 5:60)
            column = randn(rng, n) .* 100
            m = rand(rng, 1:10)
            data = BARTData(reshape(column, n, 1), collect(1.0:n); cutpoints = UniformGrid(m))
            lo, hi = extrema(column)
            if n - 1 > m
                @test data.cutpoints[1] ≈ [lo + k * (hi - lo) / (m + 1) for k in 1:m]
            else
                @test data.cutpoints[1] == BARTData(
                    reshape(column, n, 1),
                    collect(1.0:n)
                ).cutpoints[1]
            end
            @test m1_check_routing(data.bins, reshape(column, n, 1), data.cutpoints)[2] == 0
        end
        @test BARTData(
            reshape([0.0, 1.0, 2.0, 3.0], 4, 1), y4;
            cutpoints = UniformGrid(2), float_type = Float32
        ).cutpoints[1] == Float32[1, 2]
    end

    @testset "grids are recorded in the model" begin
        X = reshape(collect(0.0:0.1:3.0), 31, 1)
        y = sin.(vec(X))
        midpoint = BARTData(X, y)
        @test BARTData(X, y; cutpoints = MidpointGrid()).cutpoints == midpoint.cutpoints
        @test BARTData(X, y; cutpoints = MidpointGrid()).cutpoint_source === :training_midpoints
        quantile = BARTData(X, y; cutpoints = QuantileGrid(5))
        uniform = BARTData(X, y; cutpoints = UniformGrid(5))
        configs = [gaussian_model_config(d; sigest = 0.1) for d in (midpoint, quantile, uniform)]
        @test [c.cutpoints for c in configs] ==
            [:training_midpoints, :training_quantiles, :training_uniform]
        @test length(unique(model_fingerprint.(configs))) == 3
        @test occursin(
            "max_cutpoints must be an integer >= 1, got 0",
            message_of(() -> QuantileGrid(0))
        )
        @test_throws ArgumentError UniformGrid(1.5)
        fit = bart(X, y; ntrees = 5, nburn = 5, nsave = 5, seed = 2, cutpoints = QuantileGrid(4))
        @test fit.model.cutpoints === :training_quantiles
        @test length(fit.data.cutpoints[1]) == 4
    end
end
