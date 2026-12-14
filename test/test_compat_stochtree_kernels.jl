# P0, kernel parity with StochTree 0.4.5 (design note plan/parity-mode): the
# deterministic functions of the profile against values the instrumented
# engine wrote, read from test/fixtures/stochtree-0.4.5-gaussian-mcmc/.
#
# Three kinds of comparison, and what each is required to satisfy:
#
# - Arithmetic kernels (+ - * / sqrt only): identical bits, on any platform.
# - Single calls of log and pow: within 1 ULP of the engine's library for
#   Julia's functions and for the system's; identical bits for the system's
#   on the platform the fixtures were generated on.
# - Kernels that contain a log or pow call, with the engine's value of that
#   call supplied: identical bits, on any platform. This shows that the only
#   difference from the engine is the mathematics library's last bit. The
#   same kernels computed with Julia's or the system's functions are measured
#   and reported; on the generating platform the system's must give identical
#   bits.

@testset "StochTree 0.4.5 kernels (P0)" begin
    S = CompatStochTreeSupport
    C = S.C
    set = S.load_set(S.SET_TAPE)
    generating = S.on_generating_platform(set.manifest)

    @testset "the set is the engine's" begin
        m = set.manifest
        @test m["synthetic"] == false
        @test m["engine"]["id"] == "stochtree" && m["engine"]["version"] == "0.4.5"
        @test m["engine"]["commit"] == C.STOCHTREE_COMMIT
        @test m["profile"]["id"] == C.profile_id(C.StochTree())
        @test m["platform"]["fp_contract"] == "off"
        @test m["variate_source"]["kind"] == "tape"
        ext = m["extensions"]["stochtree"]
        @test ext["compile_lines"] > 0 && ext["compile_lines_without_fp_contract_off"] == 0
        # Where the unpatched engine was available it gave the same bytes.
        @test ext["unpatched_engine_compared"] == 0 || ext["unpatched_engine_output_identical"]
    end

    # Compare every expected output of a case under the class the fixture
    # declares, and keep the worst distance under `label`.
    function check(path, case, actual::AbstractDict, label)
        fixture = set.fixtures[path]
        expected = S.values_of(case["expected"], set.dir)
        @test issubset(keys(expected), keys(actual))
        for (name, want) in expected
            got = actual[name]
            if want isa Union{Float64, AbstractArray{Float64}}
                tolerance = ParitySupport.tolerance_for(set, path, name)
                result = ParitySupport.check_tolerance(tolerance, got, want)
                S.track!(label, got, want, "$(fixture["id"]) $(case["name"]) $name")
                result.pass || @info "kernel mismatch" path case = case["name"] name result.message
                @test result.pass
            else
                @test isequal(got, want)
            end
        end
    end

    cases(path) = set.fixtures[path]["cases"]
    inputs(case) = S.values_of(case["inputs"], set.dir)
    profile = C.StochTree(v"0.4.5")
    exact = "P0 arithmetic kernels (exact bits required)"

    @testset "calibration" begin
        for case in cases("kernel/calibration.json")
            x = inputs(case)
            config = C.StochTreeConfig(
                num_trees = x["num_trees"], standardize = x["standardize"],
                sigma2_leaf_shape = x["sigma2_leaf_shape"]
            )
            cal = C.stochtree_calibrate(profile, config, x["y"])
            check(
                "kernel/calibration.json", case, Dict(
                    "outcome_mean" => cal.outcome_mean,
                    "outcome_scale" => cal.outcome_scale, "resid" => cal.resid,
                    "init_value" => cal.init_value, "sigma2_init" => cal.sigma2_init,
                    "sigma2_leaf_init" => cal.sigma2_leaf_init, "b_leaf" => cal.b_leaf
                ), exact
            )
        end
    end

    @testset "initial state" begin
        for case in cases("kernel/initial-state.json")
            x = inputs(case)
            m = Int(x["num_trees"])
            cal = C.StochTreeCalibration(0.0, 1.0, x["resid"], x["init_value"], 1.0, 1.0, 3.0, 1.0)
            state = C.stochtree_initial_state(
                profile, C.StochTreeConfig(num_trees = m), cal,
                zeros(length(x["resid"]), 1)
            )
            check(
                "kernel/initial-state.json", case, Dict(
                    "leaf_value" => state.trees[1].tree.value[1], "residual" => state.residual,
                    "forest_prediction" => state.forest_prediction
                ), exact
            )
            @test all(==(state.trees[1].tree.value[1]), state.tree_prediction)
        end
        # The engine's starting adjustment is the defect the register records:
        # without standardization the residual is far from the response minus
        # its mean.
        case = only(c for c in cases("kernel/initial-state.json") if c["name"] == "unstandardized")
        x = inputs(case)
        engine = S.values_of(case["expected"], set.dir)["residual"]
        intended = x["resid"] .- x["init_value"]
        @test maximum(abs.(engine .- intended)) > 1000
        # Observation 1 loses c * (1 + 2 + 3 + 4) where c * 4 was meant.
        m = x["num_trees"]
        c = x["init_value"] / m
        @test m == 4
        @test isapprox(intended[1] - engine[1], 6c; rtol = 1.0e-12)
    end

    @testset "53-bit uniform" begin
        for case in cases("kernel/uniform53.json")
            x = inputs(case)
            check(
                "kernel/uniform53.json", case,
                Dict("value" => C.stochtree_uniform53(x["high"], x["low"])), exact
            )
        end
        # The same draws come out of the reimplemented generator.
        generator = C.StochTreeGenerator(101)
        first_values = [
            S.values_of(c["expected"], set.dir)["value"]
                for c in cases("kernel/uniform53.json")
        ]
        @test [C.draw_uniform(generator) for _ in first_values] == first_values
    end

    @testset "library calls" begin
        for (label, math) in S.computed_providers()
            class = "P0 single log / pow call, $label (<= 1 ULP required)"
            for case in cases("kernel/libm-log.json")
                check(
                    "kernel/libm-log.json", case,
                    Dict("value" => C.strict_log(math, inputs(case)["x"])), class
                )
            end
            for case in cases("kernel/libm-pow.json")
                x = inputs(case)
                check(
                    "kernel/libm-pow.json", case,
                    Dict("value" => C.strict_pow(math, x["x"], x["y"])), class
                )
            end
            if generating && math isa C.SystemLibm
                @test S.ULP_RECORDS[class].max_ulp == 0
            end
        end
    end

    # A kernel with transcendental calls: once with the engine's values of
    # those calls (exact bits required), and once per computing provider
    # (measured; exact on the generating platform with the system library).
    function with_math(f, path, case, x)
        replay = S.replay_of(x)
        check(path, case, f(replay), "P0 kernels with the engine's log / pow values (exact bits required)")
        @test C.finish!(replay) == length(x["math_kind"])
        expected = S.values_of(case["expected"], set.dir)
        for (label, math) in S.computed_providers()
            class = "P0 kernels with one or more log / pow calls, $label (measured)"
            actual = f(math)
            for (name, want) in expected
                want isa Float64 || continue
                report = S.track!(
                    class, actual[name], want,
                    "$(set.fixtures[path]["id"]) $(case["name"]) $name"
                )
                @test report.n_undefined == 0
                generating && math isa C.SystemLibm && @test report.n_bit_mismatch == 0
            end
        end
    end

    feeder(values) = (
        position = Ref(0);
        (() -> (position[] += 1; values[position[]]), position)
    )

    @testset "polar normals" begin
        for case in cases("kernel/polar-normal.json")
            x = inputs(case)
            with_math("kernel/polar-normal.json", case, x) do math
                next, position = feeder(x["uniforms"])
                first, second = C.stochtree_polar_pair(math, next)
                @test position[] == length(x["uniforms"])
                Dict("first" => first, "second" => second)
            end
        end
    end

    @testset "gamma variates" begin
        for case in cases("kernel/gamma.json")
            x = inputs(case)
            with_math("kernel/gamma.json", case, x) do math
                next, position = feeder(x["uniforms"])
                value = C.stochtree_gamma(math, next, x["shape"], x["scale"])
                @test position[] == length(x["uniforms"])
                Dict("value" => value)
            end
        end
    end

    @testset "log marginal likelihood" begin
        for case in cases("kernel/log-marginal.json")
            x = inputs(case)
            stat = C.StochTreeSuffStat(0, x["sum_w"], x["sum_yw"])
            with_math("kernel/log-marginal.json", case, x) do math
                Dict(
                    "value" => C.stochtree_log_marginal(
                        C.StochTree(v"0.4.5"; math), x["tau"],
                        stat, x["sigma2"]
                    )
                )
            end
        end
    end

    @testset "leaf conditional and draw" begin
        for case in cases("kernel/leaf-draw.json")
            x = inputs(case)
            stat = C.StochTreeSuffStat(x["n"], x["sum_w"], x["sum_yw"])
            mean, variance = C.stochtree_leaf_posterior(x["tau"], stat, x["sigma2"])
            check(
                "kernel/leaf-draw.json", case, Dict(
                    "mean" => mean, "variance" => variance,
                    "value" => C.stochtree_leaf_draw(mean, variance, x["z"])
                ), exact
            )
        end
    end

    @testset "threshold interval and threshold" begin
        aborted = 0
        not_the_range = 0
        for case in cases("kernel/split-range.json")
            values = inputs(case)["values"]
            lo, hi = C.stochtree_split_range(
                reshape(values, :, 1), 1:length(values),
                1:length(values), 1
            )
            check("kernel/split-range.json", case, Dict("var_min" => lo, "var_max" => hi), exact)
            aborted += hi <= lo
            not_the_range += hi != maximum(values)
        end
        # The fixtures include proposals the engine abandoned and intervals
        # whose upper end is not the maximum: the registered defect.
        @test aborted > 0
        @test not_the_range > 0
        for case in cases("kernel/split-point.json")
            x = inputs(case)
            check(
                "kernel/split-point.json", case, Dict(
                    "value" =>
                        C.stochtree_split_point(x["u"], x["var_min"], x["var_max"])
                ), exact
            )
        end
    end

    @testset "alias draws" begin
        for case in cases("kernel/alias-draw.json")
            x = inputs(case)
            probability, alias = C.stochtree_alias_table(x["weights"])
            check(
                "kernel/alias-draw.json", case, Dict(
                    "index" =>
                        Int64(C.stochtree_alias_index(probability, alias, x["u"]))
                ), exact
            )
        end
    end

    @testset "variance conditionals" begin
        gamma_tape(g) = C.TapeSource(["gamma"], [0], [g])
        for case in cases("kernel/global-variance.json")
            x = inputs(case)
            shape, scale = C.stochtree_global_variance_parameters(x["residual"], x["a"], x["b"])
            source = gamma_tape(x["gamma"])
            check(
                "kernel/global-variance.json", case, Dict(
                    "shape" => shape, "scale" => scale,
                    "gamma_scale" => 1.0 / scale,
                    "value" => C.stochtree_inverse_gamma(source, shape, scale)
                ), exact
            )
            @test C.finish!(source) == 1
        end
        for case in cases("kernel/leaf-scale.json")
            x = inputs(case)
            stops = cumsum(x["leaves_per_tree"])
            by_tree = [
                x["leaf_values"][(stop - count + 1):stop]
                    for (stop, count) in zip(stops, x["leaves_per_tree"])
            ]
            shape, scale, num_leaves, sum_squares =
                C.stochtree_leaf_scale_parameters(by_tree, x["a"], x["b"])
            check(
                "kernel/leaf-scale.json", case, Dict(
                    "num_leaves" => Int64(num_leaves),
                    "sum_squares" => sum_squares, "shape" => shape, "scale" => scale,
                    "gamma_scale" => 1.0 / scale,
                    "value" => C.stochtree_inverse_gamma(gamma_tape(x["gamma"]), shape, scale)
                ),
                exact
            )
        end
    end

    @testset "a reassociated sum is detected" begin
        # The same kernels with the additions in another order: the sum of
        # squared residuals taken from the last element to the first, and
        # the squares of the leaves summed over the whole forest instead of
        # tree by tree. The exact comparison must reject them. (Explicit
        # loops: what Julia's `sum` does depends on vectorization.)
        function reversed_sum_squares(x)
            total = 0.0
            for i in reverse(eachindex(x))
                total += x[i] * x[i]
            end
            return total
        end
        rejected(path, name, value, want) = !ParitySupport.check_tolerance(
            ParitySupport.tolerance_for(set, path, name), value, want
        ).pass
        reversed_fails = 0
        for case in cases("kernel/global-variance.json")
            x = inputs(case)
            want = S.values_of(case["expected"], set.dir)["scale"]
            reversed_fails += rejected(
                "kernel/global-variance.json", "scale",
                x["b"] + 0.5 * reversed_sum_squares(x["residual"]), want
            )
        end
        @test reversed_fails > 0
        flat_fails = 0
        for case in cases("kernel/leaf-scale.json")
            x = inputs(case)
            want = S.values_of(case["expected"], set.dir)["sum_squares"]
            flat_fails += rejected(
                "kernel/leaf-scale.json", "sum_squares",
                C.strict_sum_squares(x["leaf_values"]), want
            )
            flat_fails += rejected(
                "kernel/leaf-scale.json", "sum_squares",
                reversed_sum_squares(x["leaf_values"]), want
            )
        end
        @test flat_fails > 0
    end
end
