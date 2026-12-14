# The compatibility-mode harness (src/compat/): variate sources, strict
# arithmetic, the reimplemented generator and the profile abstraction. No
# engine and no fixture is involved here; the comparisons with StochTree are
# in test_compat_stochtree_*.jl.

using StableRNGs: StableRNG

@testset "Compat harness" begin
    C = BayesianAdditiveRegressionTrees.Compat

    @testset "nothing is exported" begin
        @test !(:Compat in names(BayesianAdditiveRegressionTrees))
        @test isempty(setdiff(names(C), [:Compat]))
    end

    @testset "tape source" begin
        vocabulary = ["uniform", "standard_normal", "gamma"]
        tape = C.TapeSource(vocabulary, [0, 1, 2, 0], [0.25, -1.5, 3.0, 0.75])
        @test length(tape) == 4
        @test C.consumed(tape) == 0
        @test C.draw_uniform(tape) === 0.25
        @test C.draw_standard_normal(tape) === -1.5
        @test C.consumed(tape) == 2
        # Under-consumption: two variates are left.
        @test_throws C.TapeError C.finish!(tape)
        # The shape and scale asked for do not change a recorded gamma.
        @test C.draw_gamma(tape, 2.0, 5.0) === 3.0
        # A request of the wrong kind is an error and consumes nothing.
        @test_throws C.TapeError C.draw_standard_normal(tape)
        @test C.consumed(tape) == 3
        @test C.draw_uniform(tape) === 0.75
        @test C.finish!(tape) == 4
        # Over-consumption.
        @test_throws C.TapeError C.draw_uniform(tape)
        err = try
            C.draw_uniform(tape)
        catch e
            e
        end
        @test occursin("after all 4 recorded variates", sprint(showerror, err))

        # A vocabulary in another order, and bad input.
        other = C.TapeSource(["gamma", "uniform"], [1, 0], [0.5, 2.0])
        @test C.draw_uniform(other) === 0.5
        @test C.draw_gamma(other, 1.0, 1.0) === 2.0
        @test_throws ArgumentError C.TapeSource(["poisson"], [0], [1.0])
        @test_throws ArgumentError C.TapeSource(vocabulary, [3], [1.0])
        @test_throws ArgumentError C.TapeSource(vocabulary, [0, 0], [1.0])
        # begin_block! means nothing to a tape.
        @test C.begin_block!(other) === nothing
    end

    @testset "Julia generator and recording" begin
        source = C.RNGSource(StableRNG(11))
        recording = C.RecordingSource(source)
        u = C.draw_uniform(recording)
        z = C.draw_standard_normal(recording)
        g = C.draw_gamma(recording, 2.5, 0.5)
        @test 0 <= u < 1 && isfinite(z) && g > 0
        @test C.consumed(source) == 3 == C.consumed(recording)
        @test recording.kind == [0, 1, 2]
        @test recording.value == [u, z, g]
        # What was recorded replays.
        tape = C.TapeSource(collect(C.VARIATE_KINDS), recording.kind, recording.value)
        @test (C.draw_uniform(tape), C.draw_standard_normal(tape), C.draw_gamma(tape, 0.0, 0.0)) ===
            (u, z, g)
        # The same seed gives the same variates.
        again = C.RNGSource(StableRNG(11))
        @test C.draw_uniform(again) === u
        # Gamma variates have the right mean: shape * scale.
        many = C.RNGSource(StableRNG(12))
        draws = [C.draw_gamma(many, 3.0, 2.0) for _ in 1:20000]
        @test abs(sum(draws) / length(draws) - 6.0) < 5 * sqrt(12.0 / 20000)
    end

    @testset "MT19937" begin
        # ISO C++ [rand.predef]: the 10000th value of a default-constructed
        # std::mt19937, whose seed is 5489, is 4123659995.
        generator = C.MT19937(5489)
        value = UInt32(0)
        for _ in 1:10000
            value = C.next_u32!(generator)
        end
        @test value == 4123659995
        # The first outputs for seed 1, from the reference implementation
        # (mt19937ar.c, init_genrand(1)).
        @test [C.next_u32!(C.MT19937(1))][1] == 1791095845
        g1 = C.MT19937(1)
        @test [C.next_u32!(g1) for _ in 1:3] == [1791095845, 4282876139, 3093770124]
        # A signed seed is taken modulo 2^32.
        @test C.next_u32!(C.MT19937(-1)) == C.next_u32!(C.MT19937(typemax(UInt32)))
    end

    @testset "StochTree generator" begin
        source = C.StochTreeGenerator(101)
        @test C.raw_draws(source) == 0
        u = C.draw_uniform(source)
        @test 0 <= u < 1
        @test C.raw_draws(source) == 1 == C.consumed(source)
        # A uniform is the engine's combination of two generator outputs.
        g = C.MT19937(101)
        a, b = C.next_u32!(g), C.next_u32!(g)
        @test u === C.stochtree_uniform53(a >> 5, b >> 6)
        @test u === (Float64(a >> 5) * 2.0^26 + Float64(b >> 6)) / 2.0^53
        # Normals come in pairs: the second request draws nothing.
        z1 = C.draw_standard_normal(source)
        raw = C.raw_draws(source)
        z2 = C.draw_standard_normal(source)
        @test C.raw_draws(source) == raw
        # begin_block! discards the cached half of a pair.
        z3 = C.draw_standard_normal(source)
        raw = C.raw_draws(source)
        C.begin_block!(source)
        C.draw_standard_normal(source)
        @test C.raw_draws(source) > raw
        @test all(isfinite, (z1, z2, z3))
        # The three branches of the gamma sampler have the right means.
        for shape in (0.4, 1.0, 3.5)
            s = C.StochTreeGenerator(7)
            draws = [C.draw_gamma(s, shape, 2.0) for _ in 1:20000]
            @test abs(sum(draws) / length(draws) - 2shape) < 5 * sqrt(4shape / 20000)
        end
        @test C.draw_gamma(C.StochTreeGenerator(7), 0.0, 2.0) === 0.0
        # Normal variates have mean 0 and variance 1.
        s = C.StochTreeGenerator(8)
        normals = [C.draw_standard_normal(s) for _ in 1:20000]
        @test abs(sum(normals) / 20000) < 5 / sqrt(20000)
        @test abs(sum(abs2, normals) / 20000 - 1) < 5 * sqrt(2 / 20000)
        @test_throws ArgumentError C.StochTreeGenerator(
            1;
            math = C.ReplayMath(Int[], Float64[], Float64[], Float64[])
        )
    end

    @testset "strict arithmetic" begin
        # Order matters: left to right this is 3.0, pairwise it is not.
        x = [1.0e16, 1.0, -1.0e16, 3.0]
        @test C.strict_sum(x) === 3.0
        @test C.strict_sum(Float64[]) === 0.0
        @test C.strict_sum([-0.0]) === 0.0
        y = [1.0e8, 1.0, 1.0e-8]
        @test C.strict_sum_squares(y) === ((0.0 + 1.0e8 * 1.0e8) + 1.0 * 1.0) + 1.0e-8 * 1.0e-8

        julia = C.JuliaMath()
        @test C.strict_log(julia, 2.0) === log(2.0)
        @test isnan(C.strict_log(julia, -1.0))
        @test C.strict_log(julia, 0.0) === -Inf
        @test C.strict_pow(julia, 3.0, -2.0) === Float64(1 / big(9.0))
        @test C.strict_pow(julia, 2.0, 10.0) === 1024.0
        @test C.strict_pow(julia, 0.0, 2.0) === 0.0
        @test C.strict_pow(julia, Inf, -1.0) === 0.0
        @test isnan(C.strict_pow(julia, -8.0, 1 / 3))
        # Julia's `^` is not this function: for a whole-number exponent it is
        # sometimes the neighbouring double.
        @test any(C.strict_pow(julia, Float64(k), -2.0) !== Float64(k)^-2.0 for k in 1:40)

        @test C.system_libm_name() isa String
        @test C.system_libm_available() == (Sys.isapple() || Sys.islinux()) ||
            !C.system_libm_available()
        if !C.system_libm_available()
            @test_throws Exception C.strict_log(C.SystemLibm(), 1.0)
        end
        if C.system_libm_available()
            system = C.SystemLibm()
            @test C.strict_log(system, 1.0) === 0.0
            @test isnan(C.strict_log(system, -1.0))
            @test C.strict_pow(system, 2.0, 10.0) === 1024.0
            # Two faithful libraries can differ by one unit in the last
            # place and no more.
            rng = StableRNG(5)
            for _ in 1:2000
                v = exp(20 * (rand(rng) - 0.5))
                @test ParitySupport.ulp_distance(
                    C.strict_log(system, v),
                    C.strict_log(julia, v)
                ) <= 1
                @test ParitySupport.ulp_distance(
                    C.strict_pow(system, v, -2.0),
                    C.strict_pow(julia, v, -2.0)
                ) <= 1
            end
        end
    end

    @testset "replayed function values" begin
        kinds = [0, 0, 1, 0]
        xs = [2.0, 3.0, 5.0, 7.0]
        ys = [0.0, 0.0, -2.0, 0.0]
        values = [10.0, 20.0, 30.0, 40.0]
        replay = C.ReplayMath(kinds, xs, ys, values)
        # Calls of one expression may come in another order.
        @test C.strict_log(replay, 3.0) === 20.0
        @test C.strict_log(replay, 2.0) === 10.0
        @test C.consumed(replay) == 2
        @test_throws C.ReplayMismatch C.finish!(replay)
        # A different argument, even by the sign of zero or one ULP, is refused.
        @test_throws C.ReplayMismatch C.strict_pow(replay, nextfloat(5.0), -2.0)
        @test_throws C.ReplayMismatch C.strict_log(replay, 5.0)
        @test C.strict_pow(replay, 5.0, -2.0) === 30.0
        @test C.strict_log(replay, 7.0) === 40.0
        @test C.finish!(replay) == 4
        @test_throws C.ReplayMismatch C.strict_log(replay, 7.0)
        # A record is used once.
        twice = C.ReplayMath([0, 0], [2.0, 2.0], [0.0, 0.0], [1.0, 1.5])
        @test (C.strict_log(twice, 2.0), C.strict_log(twice, 2.0)) === (1.0, 1.5)
        # The window is short: a record far ahead is not reached.
        far = C.ReplayMath(zeros(Int, 40), Float64.(1:40), zeros(40), Float64.(1:40))
        @test_throws C.ReplayMismatch C.strict_log(far, 30.0)
        # Kind 2 is exp (milestone M7); any other kind is an error.
        @test C.strict_exp(C.ReplayMath([2], [1.0], [0.0], [2.5]), 1.0) === 2.5
        @test_throws C.ReplayMismatch C.strict_log(C.ReplayMath([2], [1.0], [0.0], [2.5]), 1.0)
        @test_throws ArgumentError C.ReplayMath([3], [1.0], [0.0], [0.0])
        @test_throws ArgumentError C.ReplayMath([0], [1.0, 2.0], [0.0], [0.0])
    end

    @testset "profile" begin
        profile = C.StochTree(v"0.4.5")
        @test profile isa C.AbstractProfile
        @test C.StochTree() === profile
        @test C.profile_id(profile) == "stochtree-0.4.5-gaussian-mcmc"
        @test C.engine_version(profile) == v"0.4.5"
        @test C.math_provider(profile) === C.JuliaMath()
        @test C.math_provider(C.StochTree(v"0.4.5"; math = C.SystemLibm())) === C.SystemLibm()
        @test_throws ArgumentError C.StochTree(v"0.4.6")
        @test length(C.STOCHTREE_COMMIT) == 40

        register = C.divergences(profile)
        @test length(register) >= 10
        @test allunique(d.id for d in register)
        @test all(
            d -> !isempty(d.location) && !isempty(d.reference) && !isempty(d.profile) &&
                !isempty(d.native), register
        )
        @test :initial_residual_accumulation in [d.id for d in register]

        config = C.StochTreeConfig()
        @test (
            config.num_trees, config.alpha, config.beta, config.min_samples_leaf,
            config.max_depth,
        ) == (200, 0.95, 2.0, 5, 10)
        @test config.standardize && config.sample_sigma2_global && config.sample_sigma2_leaf
        @test_throws ArgumentError C.StochTreeConfig(alpha = 1.5)
        @test_throws ArgumentError C.StochTreeConfig(num_trees = 0)
        @test_throws ArgumentError C.StochTreeConfig(max_depth = 0)
        @test_throws ArgumentError C.StochTreeConfig(variable_weights = [0.0, 0.0])
    end

    @testset "tree bookkeeping" begin
        X = reshape([0.1, 0.9, 0.3, 0.7, 0.5, 0.2, 0.8, 0.4, 0.6, 0.0], 10, 1)
        t = C.StochTreeTree(10)
        @test t.leaves == [1] && isempty(t.leaf_parents)
        left, right = C.stochtree_expand!(t, 1, 1, 0.45, X)
        # A stable partition: those that go left keep their order, then the rest.
        @test t.indices == [1, 3, 6, 8, 10, 2, 4, 5, 7, 9]
        @test t.leaves == [left, right] && t.leaf_parents == [1]
        @test (t.engine_id[left], t.engine_id[right]) == (1, 2)
        l2, r2 = C.stochtree_expand!(t, left, 1, 0.15, X)
        @test t.leaves == [right, l2, r2] && t.leaf_parents == [left]
        @test t.indices[1:5] == [1, 10, 3, 6, 8]
        # A prune leaves the observations where the split put them, frees the
        # left slot and then the right one, and restores the parent to the
        # list of leaf parents.
        C.stochtree_collapse!(t, left)
        @test t.indices[1:5] == [1, 10, 3, 6, 8]
        @test t.leaves == [right, left] && t.leaf_parents == [1]
        @test t.deleted == [3, 4]
        # The slot freed last is reused first.
        l3, r3 = C.stochtree_expand!(t, right, 1, 0.65, X)
        @test (t.engine_id[l3], t.engine_id[r3]) == (4, 3)
        @test t.leaves == [left, l3, r3] && t.leaf_parents == [right]

        arrays = C.stochtree_export_tree(t)
        @test arrays.leaves == [1, 4, 3] && arrays.leaf_parents == [2]
        @test arrays.indices == t.indices .- 1
        back = C.stochtree_import_tree(arrays)
        again = C.stochtree_export_tree(back)
        for field in fieldnames(C.StochTreeTreeArrays)
            @test getfield(again, field) == getfield(arrays, field)
        end
        @test back.tree.nleaves == t.tree.nleaves && back.tree.ncherries == t.tree.ncherries
        broken = C.StochTreeTreeArrays(
            arrays.deleted, arrays.parent, arrays.left, arrays.right,
            arrays.split_feature, arrays.threshold, arrays.leaf_value, arrays.node_begin,
            arrays.node_length, arrays.leaves[1:2], arrays.leaf_parents, arrays.deleted_stack,
            arrays.indices
        )
        @test_throws ArgumentError C.stochtree_import_tree(broken)
    end

    @testset "the sampler as an ordinary chain" begin
        X = [(i * 7 + j * 3) % 16 / 16 for i in 1:24, j in 1:2]
        y = [X[i, 1] - 2X[i, 2] + (i % 5) / 10 for i in 1:24]
        profile = C.StochTree(v"0.4.5")
        config = C.StochTreeConfig(num_trees = 4, min_samples_leaf = 3)
        run(seed) = C.sample(
            profile, X, y; num_mcmc = 20, config,
            source = C.RNGSource(StableRNG(seed))
        )
        a, b = run(1), run(1)
        @test a.sigma2 == b.sigma2 && a.y_hat == b.y_hat
        @test run(2).sigma2 != a.sigma2
        @test size(a.y_hat) == (24, 20) && all(isfinite, a.y_hat)
        @test all(>(0), a.sigma2) && all(>(0), a.sigma2_leaf)
        @test length(a.traces) == 20 && all(t -> length(t.trees) == 4, a.traces)
        # The residual is the standardized response minus the trees, up to
        # the rounding of running sums.
        state = a.state
        fitted = sum(state.tree_prediction; dims = 2)
        @test maximum(abs.(a.calibration.resid .- vec(fitted) .- state.residual)) < 1.0e-12
        # Variances that are not sampled keep their starting values.
        fixed = C.sample(
            profile, X, y; num_mcmc = 5, source = C.RNGSource(StableRNG(3)),
            config = C.StochTreeConfig(
                num_trees = 4, min_samples_leaf = 3,
                sample_sigma2_global = false, sample_sigma2_leaf = false
            )
        )
        @test all(==(fixed.calibration.sigma2_leaf_init), fixed.sigma2_leaf)
        @test allequal(fixed.sigma2)
        # A tree that can neither grow nor be pruned stops the engine; so here.
        @test_throws C.StochTreeInvalidState C.sample(
            profile, X[1:6, :], y[1:6]; num_mcmc = 1,
            source = C.RNGSource(StableRNG(1)), config = C.StochTreeConfig(num_trees = 2)
        )
        @test_throws ArgumentError C.sample(
            profile, X, y[1:5]; num_mcmc = 1,
            source = C.RNGSource(StableRNG(1))
        )

        # The kernel is type-stable for each kind of source and provider.
        calibration = C.stochtree_calibrate(profile, config, y)
        state = C.stochtree_initial_state(profile, config, calibration, X)
        source = C.StochTreeGenerator(5)
        @test (@inferred C.stochtree_sweep!(profile, config, calibration, state, source)) isa
            C.StochTreeSweepTrace
        system = C.StochTree(v"0.4.5"; math = C.JuliaMath())
        @test (
            @inferred C.stochtree_tree_update!(
                system, config, state.trees[1], state.X,
                state.residual, view(state.tree_prediction, :, 1), state.forest_prediction,
                state.weights, state.sigma2, state.tau, C.RNGSource(StableRNG(1))
            )
        ) isa
            C.StochTreeTreeTrace
    end
end
