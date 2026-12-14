# The training-data layer (src/data.jl): validation, the response transform,
# cutpoint grids, binned predictors and the canonical hashes.

using StableRNGs: StableRNG

# The literal routing rule of the contract, on values already converted to
# the float type of the data: x <= c goes left.
m1_goes_left(x, c) = x <= c

# Check, for every row and every cutpoint of every column, that the integer
# comparison on bins reproduces the literal rule. Returns the number of
# comparisons made so that a vacuous pass is visible.
function m1_check_routing(bins::AbstractMatrix, X::AbstractMatrix, cutpoints)
    compared = 0
    mismatches = 0
    for j in axes(X, 2), i in axes(X, 1), k in eachindex(cutpoints[j])
        compared += 1
        literal = m1_goes_left(X[i, j], cutpoints[j][k])
        binned = BART._routes_left(bins[i, j], k)
        mismatches += literal != binned
    end
    return compared, mismatches
end

@testset "Training data" begin
    X4 = [0.0 5.0; 1.0 5.0; 2.0 5.0; 3.0 5.0]
    y4 = [1.0, 2.0, 4.0, 5.0]

    @testset "construction and fields" begin
        data = BARTData(X4, y4)
        @test data isa BARTData{Float64, UInt8}
        @test !ismutabletype(typeof(data))
        @test data.y == [-0.5, -0.25, 0.25, 0.5]
        @test data.cutpoints == [[0.5, 1.5, 2.5], Float64[]]
        @test data.lower_endpoint_cutpoints == [Int[], Int[]]
        @test data.bins == UInt8[0 0; 1 0; 2 0; 3 0]
        @test data.transform === ResponseTransform{Float64}(3.0, 4.0, :training_range_half_unit)
        @test data.feature_names == ["x1", "x2"]
        @test data.cutpoint_source === :training_midpoints
        @test sprint(show, data) ==
            "BARTData{Float64, UInt8}(4 observations, 2 predictors, 3 cutpoints)"

        # Any real element type is materialized once as the float type.
        for X in (
                Int[0 5; 1 5; 2 5; 3 5], Float32.(X4), Rational{Int}.(X4), big.(X4),
                view(X4, :, :), Real[0 5.0; 1 5; 2 // 1 5; 3 5],
            )
            other = BARTData(X, Int[1, 2, 4, 5])
            @test other.cutpoints == data.cutpoints
            @test other.bins == data.bins
            @test other.y == data.y
            @test other.cutpoints_sha256 == data.cutpoints_sha256
        end
        # The inputs are copied, never aliased or modified.
        X = copy(X4)
        y = copy(y4)
        data = BARTData(X, y)
        @test X == X4 && y == y4
        y[1] = 100.0
        @test data.y[1] == -0.5

        names = BARTData(X4, y4; feature_names = [:age, "dose"])
        @test names.feature_names == ["age", "dose"]
    end

    @testset "validation errors state what was received" begin
        function message_of(f)
            try
                f()
            catch err
                err isa ArgumentError || rethrow()
                return sprint(showerror, err)
            end
            return "no error"
        end

        # Zero rows.
        @test occursin(
            "at least one row, got size (0, 2)",
            message_of(() -> BARTData(zeros(0, 2), Float64[]))
        )
        @test occursin(
            "at least one row, got size (0, 0)",
            message_of(() -> BARTData(zeros(0, 0), Float64[]))
        )
        # Dimension mismatch.
        @test occursin(
            "one element per row of X (4), got length 3",
            message_of(() -> BARTData(X4, [1.0, 2.0, 3.0]))
        )
        @test occursin("got length 5", message_of(() -> BARTData(X4, ones(5))))
        # Nonfinite values, with their position.
        for bad in (NaN, Inf, -Inf)
            X = copy(X4)
            X[3, 2] = bad
            @test occursin(
                "X must be finite as Float64, got $bad at (3, 2)",
                message_of(() -> BARTData(X, y4))
            )
            y = copy(y4)
            y[2] = bad
            @test occursin(
                "y must be finite as Float64, got $bad at 2",
                message_of(() -> BARTData(X4, y))
            )
        end
        # Missing values: by element type, whether or not one is present.
        Xm = Matrix{Union{Missing, Float64}}(X4)
        @test occursin(
            "must not allow missing values",
            message_of(() -> BARTData(Xm, y4))
        )
        @test occursin("Union{Missing, Float64}", message_of(() -> BARTData(Xm, y4)))
        ym = Vector{Union{Missing, Float64}}(y4)
        @test occursin("y must not allow missing values", message_of(() -> BARTData(X4, ym)))
        Xm[1, 1] = missing
        @test_throws ArgumentError BARTData(Xm, y4)
        # Non-real element types.
        @test occursin(
            "real, non-Bool element type, got element type String",
            message_of(() -> BARTData(fill("a", 4, 2), y4))
        )
        @test occursin(
            "got element type ComplexF64",
            message_of(() -> BARTData(complex.(X4), y4))
        )
        @test occursin(
            "got element type Bool",
            message_of(() -> BARTData(X4 .> 1, y4))
        )
        @test occursin(
            "y must have a real, non-Bool element type, got element type Bool",
            message_of(() -> BARTData(X4, y4 .> 2))
        )
        @test occursin("got element type Any", message_of(() -> BARTData(Matrix{Any}(X4), y4)))
        @test occursin("got element type Char", message_of(() -> BARTData(X4, ['a', 'b', 'c', 'd'])))
        # A Bool hidden in an abstractly typed container is still rejected.
        @test occursin(
            "got true of type Bool at (1, 1)",
            message_of(() -> BARTData(Real[true 5.0; 1 5; 2 5; 3 5], y4))
        )
        # Wrong container shapes.
        @test occursin(
            "X must be an AbstractMatrix",
            message_of(() -> BARTData([0.0, 1.0, 2.0, 3.0], y4))
        )
        @test occursin(
            "X must be an AbstractMatrix",
            message_of(() -> BARTData(X4, reshape(y4, 4, 1)))
        )
        @test occursin("X must be an AbstractMatrix", message_of(() -> BARTData(X4, 1.0)))
        # Options.
        @test occursin(
            "float_type must be one of Float64, Float32, got Float16",
            message_of(() -> BARTData(X4, y4; float_type = Float16))
        )
        @test_throws ArgumentError BARTData(X4, y4; float_type = BigFloat)
        @test_throws ArgumentError BARTData(X4, y4; float_type = 64)
        @test occursin(
            "one name per column of X (2), got 3",
            message_of(() -> BARTData(X4, y4; feature_names = ["a", "b", "c"]))
        )
        @test occursin(
            "must be unique",
            message_of(() -> BARTData(X4, y4; feature_names = ["a", "a"]))
        )
        @test_throws ArgumentError BARTData(X4, y4; feature_names = ["a", ""])
        @test_throws ArgumentError BARTData(X4, y4; feature_names = "ab")
        @test_throws ArgumentError BARTData(X4, y4; feature_names = [1, 2])
        @test occursin(
            "response_transform must be nothing or a ResponseTransform",
            message_of(() -> BARTData(X4, y4; response_transform = (3.0, 4.0)))
        )
        # Supplied grids.
        @test occursin(
            "one vector per column of X (2), got 1",
            message_of(() -> BARTData(X4, y4; cutpoints = [[0.5]]))
        )
        @test occursin(
            "cutpoints[1] must be strictly increasing as Float64, got 1.5 followed by 1.5",
            message_of(() -> BARTData(X4, y4; cutpoints = [[0.5, 1.5, 1.5], Float64[]]))
        )
        @test occursin(
            "strictly increasing",
            message_of(() -> BARTData(X4, y4; cutpoints = [[2.5, 1.5], Float64[]]))
        )
        @test occursin(
            "cutpoints[2] must be finite as Float64, got NaN at 1",
            message_of(() -> BARTData(X4, y4; cutpoints = [[0.5], [NaN]]))
        )
        @test occursin(
            "cutpoints[1] must be finite", message_of(
                () -> BARTData(X4, y4; cutpoints = [[0.5, Inf], Float64[]])
            )
        )
        @test_throws ArgumentError BARTData(X4, y4; cutpoints = [0.5, 1.5])
        @test_throws ArgumentError BARTData(X4, y4; cutpoints = 0.5)
        @test_throws ArgumentError BARTData(X4, y4; cutpoints = [[missing, 1.0], Float64[]])
        # -0.0 and 0.0 are one cutpoint.
        @test occursin(
            "strictly increasing",
            message_of(() -> BARTData(X4, y4; cutpoints = [[-0.0, 0.0], Float64[]]))
        )
    end

    @testset "response transform: fit, round trips and scales" begin
        rng = StableRNG(1)
        for trial in 1:200
            n = rand(rng, 2:50)
            y = randn(rng) * exp(4 * randn(rng)) .+ exp(4 * randn(rng)) .* randn(rng, n)
            data = BARTData(zeros(n, 0), y)
            transform = data.transform
            lo, hi = extrema(y)
            @test transform.kind === :training_range_half_unit
            @test transform.scale == hi - lo
            @test isapprox(transform.offset, (lo + hi) / 2; rtol = 2 * eps())
            # The training range maps to [-0.5, 0.5], up to rounding of the
            # offset relative to the range.
            slack = 4 * eps() * max(1.0, abs(transform.offset) / transform.scale)
            @test minimum(data.y) >= -0.5 - slack
            @test maximum(data.y) <= 0.5 + slack
            @test isapprox(minimum(data.y), -0.5; atol = slack)
            @test isapprox(maximum(data.y), 0.5; atol = slack)
            @test data.y == transform_response.(Ref(transform), y)
            # Forward then inverse recovers y to rounding of the larger of
            # |y| and the range.
            back = mean_to_original.(Ref(transform), data.y)
            @test all(
                abs.(back .- y) .<= 4 * eps() .* max.(
                    abs.(y), transform.scale,
                    abs(transform.offset)
                )
            )
        end

        transform = ResponseTransform(10.0, 4.0)
        @test transform.kind === :supplied_affine
        @test transform isa ResponseTransform{Float64}
        @test transform_response(transform, 12.0) == 0.5
        @test mean_to_original(transform, 0.5) == 12.0
        @test sigma_to_original(transform, 0.25) == 1.0
        @test variance_to_original(transform, 0.0625) == 1.0
        @test sigma_to_transformed(transform, 1.0) == 0.25
        # sigma and variance maps are consistent and do not involve the offset.
        @test sigma_to_original(transform, 0.3)^2 ≈ variance_to_original(transform, 0.3^2)
        @test sigma_to_transformed(transform, sigma_to_original(transform, 0.3)) ≈ 0.3
        @test sprint(show, transform) ==
            "ResponseTransform{Float64}(offset = 10.0, scale = 4.0, kind = :supplied_affine)"

        @testset "log-likelihood Jacobian" begin
            # Direct check: the Gaussian log density of y on the original
            # scale, with mean c + s f and standard deviation s sigma, equals
            # the transformed-scale log density minus n log(s).
            rng = StableRNG(2)
            gaussian_loglik(obs, mean, sd) =
                sum(-(log(2 * pi * sd^2) .+ ((obs .- mean) ./ sd) .^ 2) ./ 2)
            for scale in (0.01, 1.0, 37.5), offset in (-3.0, 0.0, 1.0e3)
                tr = ResponseTransform(offset, scale)
                n = 17
                y = offset .+ scale .* randn(rng, n)
                f_star = 0.1 .* randn(rng, n)
                sigma_star = 0.3
                transformed = gaussian_loglik(transform_response.(Ref(tr), y), f_star, sigma_star)
                original = gaussian_loglik(
                    y, mean_to_original.(Ref(tr), f_star),
                    sigma_to_original(tr, sigma_star)
                )
                @test isapprox(
                    loglikelihood_to_original(tr, transformed, n), original;
                    rtol = 1.0e-9, atol = 1.0e-9
                )
            end
            @test loglikelihood_to_original(ResponseTransform(0.0, 1.0), -3.5, 10) == -3.5
            @test loglikelihood_to_original(transform, -3.5, 0) == -3.5
            @test_throws ArgumentError loglikelihood_to_original(transform, -3.5, -1)
        end

        @testset "constructor validation" begin
            @test_throws ArgumentError ResponseTransform(0.0, 0.0)
            @test_throws ArgumentError ResponseTransform(0.0, -1.0)
            @test_throws ArgumentError ResponseTransform(NaN, 1.0)
            @test_throws ArgumentError ResponseTransform(Inf, 1.0)
            @test_throws ArgumentError ResponseTransform(0.0, Inf)
            @test_throws ArgumentError ResponseTransform(0.0, NaN)
            @test_throws ArgumentError ResponseTransform(true, 1.0)
            @test_throws ArgumentError ResponseTransform{Float32}(0.0, 1.0e39)
            @test_throws ArgumentError ResponseTransform{Float64}(0.0, 1.0, :unknown_kind)
            @test ResponseTransform(1, 2) === ResponseTransform(1.0, 2.0)
            @test ResponseTransform{Float32}(1, 2) isa ResponseTransform{Float32}
            @test ResponseTransform(-0.0, 1.0).offset === 0.0
        end

        @testset "supplied transform" begin
            data = BARTData(X4, y4; response_transform = ResponseTransform(1.0, 2.0))
            @test data.transform === ResponseTransform(1.0, 2.0)
            @test data.y == [0.0, 0.5, 1.5, 2.0]   # not confined to [-0.5, 0.5]
            # A fitted transform passed back in is recorded as supplied.
            fitted = BARTData(X4, y4).transform
            again = BARTData(X4, 2 .* y4; response_transform = fitted)
            @test again.transform.kind === :supplied_affine
            @test (again.transform.offset, again.transform.scale) == (3.0, 4.0)
            # It is converted to the float type of the data.
            data32 = BARTData(
                X4, y4; float_type = Float32,
                response_transform = ResponseTransform(1.0, 2.0)
            )
            @test data32.transform isa ResponseTransform{Float32}
            # A supplied transform that overflows the response is rejected.
            @test_throws ArgumentError BARTData(
                X4, [1.0e300, 0.0, 0.0, -1.0e300];
                response_transform = ResponseTransform(0.0, 1.0e-10)
            )
        end
    end

    @testset "constant response fallback" begin
        for value in (7.5, 0.0, -3.0, 1.0e300)
            data = BARTData(X4, fill(value, 4))
            @test data.transform === ResponseTransform{Float64}(
                value, 1.0,
                :constant_response_unit_scale
            )
            @test data.y == zeros(4)
            @test mean_to_original(data.transform, 0.0) == value
            # One original unit: sigma is unchanged by the transform.
            @test sigma_to_transformed(data.transform, 0.3) == 0.3
        end
        # A single row is a constant response.
        single = BARTData(reshape([1.0, 2.0], 1, 2), [4.0])
        @test single.transform.kind === :constant_response_unit_scale
        @test single.y == [0.0]
        # -0.0 and 0.0 are the same value.
        @test BARTData(X4, [0.0, -0.0, 0.0, -0.0]).transform.kind === :constant_response_unit_scale
        # Not constant by one ulp: the range transform, with a tiny scale.
        nearly = BARTData(X4, [1.0, 1.0, 1.0, nextfloat(1.0)])
        @test nearly.transform.kind === :training_range_half_unit
        @test nearly.transform.scale == eps()
        @test maximum(nearly.y) - minimum(nearly.y) == 1.0
    end

    @testset "overflow is rejected, not repaired" begin
        huge = floatmax(Float64)
        message = try
            BARTData(X4, [-huge, 0.0, 0.0, huge])
        catch err
            sprint(showerror, err)
        end
        @test occursin("the range of y overflows Float64", message)
        @test occursin(string(huge), message)
        @test_throws ArgumentError BARTData(X4, [-huge, 0.0, 0.0, huge])
        @test_throws ArgumentError BARTData(X4, [-0.6 * huge, 0.0, 0.0, 0.6 * huge])
        # A finite range whose endpoints sum past the largest float: the
        # midpoint is computed without overflow.
        data = BARTData(X4, [0.5 * huge, 0.6 * huge, 0.9 * huge, huge])
        @test data.transform.kind === :training_range_half_unit
        @test isfinite(data.transform.offset)
        @test isapprox(data.transform.offset, 0.75 * huge; rtol = 4 * eps())
        @test isapprox(minimum(data.y), -0.5; atol = 8 * eps())
        @test isapprox(maximum(data.y), 0.5; atol = 8 * eps())
        # Values finite in Float64 that overflow Float32.
        @test_throws ArgumentError BARTData(X4, [1.0e39, 0.0, 0.0, 1.0]; float_type = Float32)
        X = copy(X4)
        X[2, 1] = -1.0e39
        message = try
            BARTData(X, y4; float_type = Float32)
        catch err
            sprint(showerror, err)
        end
        @test occursin("X must be finite as Float32, got -1.0e39 at (2, 1)", message)
        # The Float32 range can overflow where the Float64 range does not.
        big32 = Float64(floatmax(Float32))
        @test_throws ArgumentError BARTData(X4, [-big32, 0.0, 0.0, big32]; float_type = Float32)
        @test BARTData(X4, [-big32, 0.0, 0.0, big32]).transform.scale == 2 * big32
    end

    @testset "cutpoints: ties and repeated values" begin
        x = [3.0, 1.0, 2.0, 1.0, 3.0, 3.0, 2.0, 1.0]
        data = BARTData(reshape(x, :, 1), collect(1.0:8.0))
        @test data.cutpoints == [[1.5, 2.5]]
        @test data.lower_endpoint_cutpoints == [Int[]]
        @test data.bins[:, 1] == UInt8[2, 0, 1, 0, 2, 2, 1, 0]
        # Row order and multiplicity do not change the grid.
        @test BARTData(reshape([1.0, 2.0, 3.0], :, 1), [1.0, 2.0, 3.0]).cutpoints == [[1.5, 2.5]]
        @test BARTData(reshape(reverse(x), :, 1), collect(1.0:8.0)).cutpoints_sha256 ==
            data.cutpoints_sha256
        # One cutpoint between each adjacent pair of distinct values.
        rng = StableRNG(3)
        for trial in 1:50
            column = round.(randn(rng, rand(rng, 1:80)); digits = 1)
            grid = BARTData(reshape(column, :, 1), zeros(length(column))).cutpoints[1]
            distinct = sort(unique(column .+ 0.0))
            @test length(grid) == length(distinct) - 1
            @test issorted(grid; lt = <=)
            @test all(distinct[k] <= grid[k] < distinct[k + 1] for k in eachindex(grid))
        end
    end

    @testset "cutpoints: constant columns, no columns, one row" begin
        data = BARTData([1.0 2.0; 1.0 3.0; 1.0 2.0], [1.0, 2.0, 3.0])
        @test data.cutpoints == [Float64[], [2.5]]
        @test data.bins == UInt8[0 0; 0 1; 0 0]
        # -0.0 and 0.0 are one value: the column is constant.
        @test BARTData(reshape([0.0, -0.0, 0.0], :, 1), [1.0, 2.0, 3.0]).cutpoints == [Float64[]]

        intercept_only = BARTData(zeros(5, 0), collect(1.0:5.0))
        @test intercept_only isa BARTData{Float64, UInt8}
        @test size(intercept_only.bins) == (5, 0)
        @test intercept_only.cutpoints == Vector{Float64}[]
        @test intercept_only.lower_endpoint_cutpoints == Vector{Int}[]
        @test intercept_only.feature_names == String[]
        @test intercept_only.y == [-0.5, -0.25, 0.0, 0.25, 0.5]

        single = BARTData(reshape([1.0, 2.0, 3.0], 1, 3), [4.0])
        @test single.cutpoints == [Float64[], Float64[], Float64[]]
        @test single.bins == zeros(UInt8, 1, 3)
        @test size(BARTData(zeros(1, 0), [4.0]).bins) == (1, 0)
    end

    @testset "cutpoints: adjacent floats use the lower endpoint" begin
        for T in (Float64, Float32)
            for a in T[
                    1.0, 0.1, -1.0, 1.0e10, 4.0, prevfloat(T(2.0)), 0.0, floatmin(T),
                    prevfloat(floatmax(T)), -floatmax(T), -nextfloat(zero(T)),
                ]
                b = nextfloat(a)
                grid, lower = BART._midpoint_cutpoints(T[a, b])
                # No representable value lies strictly between a and b: the
                # threshold is a itself, and the fallback is recorded.
                @test grid == T[a]
                @test lower == [1]
                @test m1_goes_left(a, grid[1]) && !m1_goes_left(b, grid[1])
            end
            # One representable value in between: it is the midpoint and no
            # fallback is recorded.
            for a in T[1.0, 0.1, -1.0, prevfloat(T(2.0)), 0.0]
                b = nextfloat(nextfloat(a))
                grid, lower = BART._midpoint_cutpoints(T[a, b])
                @test grid == T[nextfloat(a)]
                @test isempty(lower)
            end
        end
        # Recorded per column, by cutpoint index, in a full data set.
        x = [1.0, nextfloat(1.0), 2.0, 3.0, nextfloat(3.0)]
        data = BARTData(hcat(x, collect(1.0:5.0)), zeros(5))
        @test data.cutpoints[1] == [1.0, (nextfloat(1.0) + 2.0) / 2, 2.5, 3.0]
        @test data.lower_endpoint_cutpoints == [[1, 4], Int[]]
        @test data.bins[:, 1] == UInt8[0, 1, 2, 3, 4]
        compared, mismatches = m1_check_routing(data.bins, hcat(x, collect(1.0:5.0)), data.cutpoints)
        @test compared == 5 * 4 + 5 * 4
        @test mismatches == 0

        # Every cutpoint separates its pair: a <= c < b.
        rng = StableRNG(4)
        for trial in 1:200
            a = randn(rng) * exp(20 * randn(rng))
            b = a
            for _ in 1:rand(rng, 1:5)
                b = nextfloat(b)
            end
            grid, lower = BART._midpoint_cutpoints([b, a])
            @test length(grid) == 1
            @test a <= grid[1] < b
            @test (grid[1] == a) == (lower == [1])
            # The fallback is used only when it has to be.
            @test (lower == [1]) == (b == nextfloat(a))
        end
    end

    @testset "cutpoints: extreme magnitudes" begin
        huge = floatmax(Float64)
        # Opposite signs: the sum does not overflow.
        @test BART._midpoint_cutpoints([-huge, huge]) == ([0.0], Int[])
        # Same sign, sum overflows: the halved form is used.
        grid, lower = BART._midpoint_cutpoints([0.75 * huge, huge])
        @test isempty(lower)
        @test 0.75 * huge < grid[1] < huge
        @test isapprox(grid[1], 0.875 * huge; rtol = 4 * eps())
        grid, lower = BART._midpoint_cutpoints([-huge, -0.75 * huge])
        @test -huge < grid[1] < -0.75 * huge
        # Subnormal values.
        tiny = nextfloat(0.0)
        @test BART._midpoint_cutpoints([0.0, 2 * tiny]) == ([tiny], Int[])
        @test BART._midpoint_cutpoints([0.0, tiny]) == ([0.0], [1])
        @test BART._midpoint_cutpoints([-tiny, tiny]) == ([0.0], Int[])
        grid, lower = BART._midpoint_cutpoints([3 * tiny, 6 * tiny])
        @test 3 * tiny < grid[1] < 6 * tiny && isempty(lower)
    end

    @testset "supplied grids" begin
        grids = [[-1.0, 0.25, 0.5, 10.0], Float64[]]
        data = BARTData(X4, y4; cutpoints = grids)
        @test data.cutpoint_source === :supplied_grid
        @test data.cutpoints == grids
        @test data.cutpoints !== grids && data.cutpoints[1] !== grids[1]   # copied
        @test data.lower_endpoint_cutpoints == [Int[], Int[]]
        @test data.bins[:, 1] == UInt8[1, 3, 3, 3]
        compared, mismatches = m1_check_routing(data.bins, X4, data.cutpoints)
        @test (compared, mismatches) == (16, 0)
        # A constant training column may still carry supplied cutpoints.
        data = BARTData(X4, y4; cutpoints = [Float64[], [4.0, 5.0, 6.0]])
        @test data.bins[:, 2] == UInt8[1, 1, 1, 1]
        # Integer and rational grids are converted.
        data = BARTData(X4, y4; cutpoints = [[0, 1, 2], [1 // 2]])
        @test data.cutpoints == [[0.0, 1.0, 2.0], [0.5]]
        # Distinct Float64 cutpoints that collapse in Float32 are rejected.
        @test_throws ArgumentError BARTData(
            X4, y4; float_type = Float32,
            cutpoints = [[1.0, 1.0 + 1.0e-12], Float64[]]
        )
        # Same values as the midpoint grid give the same digest.
        @test BARTData(X4, y4; cutpoints = [[0.5, 1.5, 2.5], Float64[]]).cutpoints_sha256 ==
            BARTData(X4, y4).cutpoints_sha256
    end

    @testset "bins reproduce x <= c exactly" begin
        rng = StableRNG(5)
        total = 0
        for T in (Float64, Float32), trial in 1:40
            n = rand(rng, 1:120)
            p = rand(rng, 1:4)
            # Heavy ties, a constant column now and then, a few adjacent floats.
            X = round.(3 .* randn(rng, n, p); digits = rand(rng, 0:2))
            rand(rng) < 0.3 && (X[:, 1] .= 1.25)
            if n >= 2
                X[2, p] = nextfloat(X[1, p])
            end
            data = BARTData(X, randn(rng, n); float_type = T)
            XT = T.(X)
            @test all(issorted(grid; lt = <=) for grid in data.cutpoints)
            # Every training value against every cutpoint of its column.
            compared, mismatches = m1_check_routing(data.bins, XT, data.cutpoints)
            total += compared
            @test mismatches == 0
            # Bins are the count of cutpoints strictly below the value.
            @test all(
                data.bins[i, j] == count(<(XT[i, j]), data.cutpoints[j])
                    for i in 1:n, j in 1:p
            )
            @test all(maximum(data.bins[:, j]) == length(data.cutpoints[j]) for j in 1:p)
            @test all(minimum(data.bins[:, j]) == 0 for j in 1:p)
            # Training rows binned again as new data give the same bins.
            @test bin_predictors(data, X) == data.bins

            # New data: values equal to cutpoints, their neighbours, values
            # below the minimum and above the maximum, and fresh values.
            columns = Vector{Vector{T}}(undef, p)
            for j in 1:p
                grid = data.cutpoints[j]
                column = T[
                    -floatmax(T), floatmax(T), minimum(XT[:, j]) - 1,
                    maximum(XT[:, j]) + 1, prevfloat(minimum(XT[:, j])),
                    nextfloat(maximum(XT[:, j])), 0, -0.0,
                ]
                append!(column, grid)
                append!(column, prevfloat.(grid))
                append!(column, nextfloat.(grid))
                append!(column, T.(3 .* randn(rng, 20)))
                columns[j] = column
            end
            rows = maximum(length, columns)
            Xnew = Matrix{T}(undef, rows, p)
            for j in 1:p, i in 1:rows
                Xnew[i, j] = columns[j][mod1(i, length(columns[j]))]
            end
            new_bins = bin_predictors(data, Xnew)
            @test eltype(new_bins) == eltype(data.bins)
            compared, mismatches = m1_check_routing(new_bins, Xnew, data.cutpoints)
            total += compared
            @test mismatches == 0
            for j in 1:p
                grid = data.cutpoints[j]
                # Below everything: left of every rule. Above: right of all.
                @test new_bins[1, j] == 0
                @test new_bins[2, j] == length(grid)
                # Binning new data leaves the grid untouched.
                @test data.cutpoints[j] === grid
            end
            # A value equal to a cutpoint goes left at that cutpoint and
            # right at the one before it.
            for j in 1:p, k in eachindex(data.cutpoints[j])
                bin = BART._bin_index(data.cutpoints[j], data.cutpoints[j][k])
                @test bin == k - 1
                @test BART._routes_left(bin, k)
                @test k == 1 || !BART._routes_left(bin, k - 1)
            end
        end
        @test total > 100_000   # the equivalence was not checked vacuously

        data = BARTData(X4, y4)
        @test_throws ArgumentError bin_predictors(data, zeros(3, 1))
        @test_throws ArgumentError bin_predictors(data, [NaN 1.0])
        @test_throws ArgumentError bin_predictors(data, [missing 1.0])
        @test_throws ArgumentError bin_predictors(data, [1.0, 2.0])
        @test size(bin_predictors(data, zeros(0, 2))) == (0, 2)
        intercept_only = BARTData(zeros(4, 0), y4)
        @test size(bin_predictors(intercept_only, zeros(7, 0))) == (7, 0)
    end

    @testset "bin integer type: smallest that fits, chosen per data set" begin
        # Bins take the values 0:K, so K = 255 is the last grid a UInt8 holds.
        @test BART._bin_type(0) === UInt8
        @test BART._bin_type(255) === UInt8
        @test BART._bin_type(256) === UInt16
        @test BART._bin_type(65535) === UInt16
        @test BART._bin_type(65536) === UInt32
        @test BART._bin_type(Int64(typemax(UInt32))) === UInt32
        @test BART._bin_type(Int64(typemax(UInt32)) + 1) === UInt64

        y = zeros(256)
        at_limit = BARTData(reshape(collect(1.0:256.0), :, 1), y)    # 255 cutpoints
        @test length(at_limit.cutpoints[1]) == 255
        @test at_limit isa BARTData{Float64, UInt8}
        @test at_limit.bins[:, 1] == 0x00:0xff      # every UInt8 value, no wraparound
        @test maximum(at_limit.bins) == typemax(UInt8)

        over_limit = BARTData(reshape(collect(1.0:257.0), :, 1), zeros(257))   # 256 cutpoints
        @test length(over_limit.cutpoints[1]) == 256
        @test over_limit isa BARTData{Float64, UInt16}
        @test over_limit.bins[:, 1] == 0:256
        compared, mismatches = m1_check_routing(
            over_limit.bins,
            reshape(collect(1.0:257.0), :, 1), over_limit.cutpoints
        )
        @test (compared, mismatches) == (257 * 256, 0)

        # The widest column decides for the whole matrix.
        mixed = BARTData(hcat(collect(1.0:257.0), repeat([1.0, 2.0, 3.0], 86)[1:257]), zeros(257))
        @test length.(mixed.cutpoints) == [256, 2]
        @test eltype(mixed.bins) === UInt16
        narrow = BARTData(
            hcat(mod.(collect(1.0:257.0), 256), repeat([1.0, 2.0], 129)[1:257]),
            zeros(257)
        )
        @test length.(narrow.cutpoints) == [255, 1]
        @test eltype(narrow.bins) === UInt8

        # The same boundary one size up: 65535 cutpoints fit a UInt16.
        column = collect(1.0:65536.0)
        wide = BARTData(reshape(column, :, 1), zeros(65536))
        @test wide isa BARTData{Float64, UInt16}
        @test wide.bins[end, 1] == typemax(UInt16)
        @test wide.bins[:, 1] == 0:65535
        wider = BARTData(reshape(collect(1.0:65537.0), :, 1), zeros(65537))
        @test wider isa BARTData{Float64, UInt32}
        @test wider.bins[end, 1] == 65536
        # New data keeps the training type and cannot exceed K.
        @test eltype(bin_predictors(at_limit, reshape([1.0e9], 1, 1))) === UInt8
        @test bin_predictors(at_limit, reshape([1.0e9], 1, 1))[1] == 0xff
        # A supplied grid sets the type too.
        supplied = BARTData(X4, y4; cutpoints = [collect(1.0:300.0), Float64[]])
        @test eltype(supplied.bins) === UInt16
    end

    @testset "canonical hashes: pinned, stable and sensitive" begin
        data = BARTData(X4, y4)
        # Pinned bytes and digests. As for the fingerprints, a change here
        # means the serialization changed and its format string must be
        # bumped. Each digest was also checked against `shasum -a 256` of the
        # pinned string.
        cutpoint_string =
            "{\"format\":\"bart-cutpoints/1\",\"float_type\":\"Float64\"," *
            "\"cutpoints\":[[0.5,1.5,2.5],[]]}"
        feature_string =
            "{\"format\":\"bart-features/1\",\"features\":[" *
            "{\"name\":\"x1\",\"kind\":\"numeric\"},{\"name\":\"x2\",\"kind\":\"numeric\"}]}"
        @test BART._cutpoints_canonical_string(data.cutpoints) == cutpoint_string
        @test BART._features_canonical_string(data.feature_names) == feature_string
        @test data.cutpoints_sha256 ==
            "cffcfcb3761bbd50f374f3be9ac9a333fc1f15c58ecf7267335e4a8a38a3f804"
        @test data.features_sha256 ==
            "b3fe5dec2ec9433379ed71c0b3fc29714aaad11a87a77e4778f7c120e4d591bf"
        @test data.cutpoints_sha256 == bytes2hex(sha256(cutpoint_string))
        @test data.features_sha256 == bytes2hex(sha256(feature_string))
        @test JSON.parse(cutpoint_string)["cutpoints"] == [[0.5, 1.5, 2.5], []]
        @test [f["name"] for f in JSON.parse(feature_string)["features"]] == ["x1", "x2"]

        # Float32 and the empty layouts.
        data32 = BARTData(X4, y4; float_type = Float32)
        @test BART._cutpoints_canonical_string(data32.cutpoints) ==
            "{\"format\":\"bart-cutpoints/1\",\"float_type\":\"Float32\"," *
            "\"cutpoints\":[[0.5,1.5,2.5],[]]}"
        @test data32.cutpoints_sha256 == "2dbfaf75de43ec281d9d43b808a6f522ac2d6ba207d142be4d6ae538bb4c2807"
        empty = BARTData(zeros(4, 0), y4)
        @test BART._cutpoints_canonical_string(empty.cutpoints) ==
            "{\"format\":\"bart-cutpoints/1\",\"float_type\":\"Float64\",\"cutpoints\":[]}"
        @test BART._features_canonical_string(empty.feature_names) ==
            "{\"format\":\"bart-features/1\",\"features\":[]}"
        @test empty.cutpoints_sha256 == "6f10c8bcbcab0508e664bdf014206cc5e6d694c41ce231b834309e203e81d427"
        @test empty.features_sha256 == "5164b5979c25052a680d4f82ec0542115950cb9018a3d21bb4b780767602fd8e"

        # Floats are written in their shortest round-trip form, and the bytes
        # parse back to the same numbers.
        awkward = BARTData(reshape([0.1, 0.5, 1.0e22, 1.0e-7], :, 1), y4)
        s = BART._cutpoints_canonical_string(awkward.cutpoints)
        @test s == "{\"format\":\"bart-cutpoints/1\",\"float_type\":\"Float64\"," *
            "\"cutpoints\":[[0.050000050000000004,0.3,5.0e21]]}"
        @test Float64.(JSON.parse(s)["cutpoints"][1]) == awkward.cutpoints[1]
        # Feature names are escaped.
        quoted = BARTData(X4, y4; feature_names = ["a\"b", "c\\d é"])
        @test JSON.parse(BART._features_canonical_string(quoted.feature_names))["features"][1]["name"] ==
            "a\"b"

        # Stable: the same data give the same digests, whatever the element
        # type or row order they arrive in.
        @test BARTData(X4, y4).cutpoints_sha256 == data.cutpoints_sha256
        @test BARTData(Int.(X4), y4).cutpoints_sha256 == data.cutpoints_sha256
        @test BARTData(X4[[4, 2, 3, 1], :], y4).cutpoints_sha256 == data.cutpoints_sha256
        # The response does not enter either digest.
        @test BARTData(X4, 10 .* y4).cutpoints_sha256 == data.cutpoints_sha256
        @test BARTData(X4, 10 .* y4).features_sha256 == data.features_sha256

        # Sensitive: any change of the grid or the layout changes its digest.
        digests = String[data.cutpoints_sha256, data32.cutpoints_sha256, empty.cutpoints_sha256]
        X = copy(X4)
        X[4, 1] = 3.5
        push!(digests, BARTData(X, y4).cutpoints_sha256)                 # one value moved
        push!(
            digests, BARTData(
                X4, y4;                                  # by one ulp
                cutpoints = [[0.5, 1.5, nextfloat(2.5)], Float64[]]
            ).cutpoints_sha256
        )
        # (Moving a training value by one ulp need not move a midpoint: the
        # digest is of the grid, and (2 + nextfloat(3.0)) / 2 rounds to 2.5.)
        X = copy(X4)
        X[4, 1] = nextfloat(3.0)
        @test BARTData(X, y4).cutpoints_sha256 == data.cutpoints_sha256
        push!(digests, BARTData(X4[:, [2, 1]], y4).cutpoints_sha256)     # columns swapped
        push!(digests, BARTData(X4[:, [1]], y4).cutpoints_sha256)        # a column dropped
        push!(digests, BARTData(X4[1:3, :], y4[1:3]).cutpoints_sha256)   # a cutpoint lost
        push!(digests, BARTData(X4, y4; cutpoints = [[0.5, 1.5], [2.5]]).cutpoints_sha256)
        @test allunique(digests)
        feature_digests = String[
            data.features_sha256, empty.features_sha256,
            BARTData(X4, y4; feature_names = ["x2", "x1"]).features_sha256,
            BARTData(X4, y4; feature_names = ["x1", "X2"]).features_sha256,
            BARTData(X4[:, [1]], y4).features_sha256,
            BARTData(hcat(X4, X4[:, 1]), y4).features_sha256,
        ]
        @test allunique(feature_digests)
        @test all(d -> occursin(r"^[0-9a-f]{64}$", d), vcat(digests, feature_digests))
        @test data.cutpoints_sha256 != data.features_sha256
    end

    @testset "Float32 data path" begin
        rng = StableRNG(6)
        X = randn(rng, 60, 3)
        y = 5 .+ 2 .* randn(rng, 60)
        data = BARTData(X, y; float_type = Float32)
        @test data isa BARTData{Float32, UInt8}
        @test eltype(data.y) === Float32
        @test all(grid -> eltype(grid) === Float32, data.cutpoints)
        @test data.transform isa ResponseTransform{Float32}
        y32 = Float32.(y)
        @test data.transform.scale == maximum(y32) - minimum(y32)
        @test isapprox(minimum(data.y), -0.5f0; atol = 32 * eps(Float32))
        @test isapprox(maximum(data.y), 0.5f0; atol = 32 * eps(Float32))
        # Cutpoints separate the Float32 values, which is what is routed.
        X32 = Float32.(X)
        compared, mismatches = m1_check_routing(data.bins, X32, data.cutpoints)
        @test compared == sum(length, data.cutpoints) * 60
        @test mismatches == 0
        for j in 1:3
            distinct = sort(unique(X32[:, j]))
            @test all(
                distinct[k] <= data.cutpoints[j][k] < distinct[k + 1]
                    for k in eachindex(data.cutpoints[j])
            )
        end
        # Two Float64 values that are one Float32 value give no cutpoint.
        close = BARTData(reshape([1.0, 1.0 + 1.0e-12, 2.0], :, 1), zeros(3); float_type = Float32)
        @test close.cutpoints == [Float32[1.5]]
        @test BARTData(reshape([1.0, 1.0 + 1.0e-12, 2.0], :, 1), zeros(3)).cutpoints[1] |> length == 2
        # The transform helpers return the float type of the transform.
        @test transform_response(data.transform, 5.0) isa Float32
        @test mean_to_original(data.transform, 0.1) isa Float32
        @test sigma_to_original(data.transform, 0.1) isa Float32
        @test variance_to_original(data.transform, 0.1) isa Float32
        @test sigma_to_transformed(data.transform, 0.1) isa Float32
        @test loglikelihood_to_original(data.transform, -1.0, 3) isa Float32
        @test eltype(bin_predictors(data, X)) === UInt8
    end

    @testset "type stability of the data helpers (T8)" begin
        transform = ResponseTransform(10.0, 4.0)
        @test (@inferred transform_response(transform, 1.0)) isa Float64
        @test (@inferred mean_to_original(transform, 1.0)) isa Float64
        @test (@inferred sigma_to_original(transform, 1.0)) isa Float64
        @test (@inferred variance_to_original(transform, 1.0)) isa Float64
        @test (@inferred sigma_to_transformed(transform, 1.0)) isa Float64
        @test (@inferred loglikelihood_to_original(transform, 1.0, 3)) isa Float64
        data = BARTData(X4, y4)
        @test (@inferred bin_predictors(data, X4)) isa Matrix{UInt8}
        @test (@inferred BART._bin_index(data.cutpoints[1], 1.2)) isa Int
        @test (@inferred BART._routes_left(0x01, 2)) isa Bool
        @test (@inferred BART._midpoint_cutpoints([1.0, 2.0])) isa Tuple{Vector{Float64}, Vector{Int}}
        # Routing on bins is an integer comparison and allocates nothing.
        route_allocations(bins, k) = @allocated BART._routes_left(bins[2, 1], k)
        route_allocations(data.bins, 2)
        @test route_allocations(data.bins, 2) == 0
    end
end
