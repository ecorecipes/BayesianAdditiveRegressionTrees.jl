# P1a, stepwise parity with StochTree 0.4.5 (design note plan/parity-mode):
# from a state the instrumented engine saved, consuming the variates the
# engine consumed, one transition must give the engine's next state.
#
# Every step fixture is run three ways:
#
# - with the engine's own values of its log and pow calls replayed. Then the
#   decision, the number of variates consumed, the argument of every log and
#   pow call, every intermediate quantity and the whole next state must be
#   identical, bit for bit, on any platform;
# - with Julia's functions and with the system library's. The decision and
#   the next state must still be identical (the state involves arithmetic
#   and square roots only; log and pow enter the acceptance ratio, which is
#   measured and reported).
#
# Then the same harness is given two deliberately wrong profiles and must
# reject them.

@testset "StochTree 0.4.5 single transitions (P1a)" begin
    S = CompatStochTreeSupport
    C = S.C
    set = S.load_set(S.SET_TAPE)
    generating = S.on_generating_platform(set.manifest)

    step_files(transition) = sort!(
        [
            path for (path, f) in set.fixtures
                if f["kind"] == "step" && f["transition"] == transition
        ]
    )

    # One tree update of a step fixture. `wrap` may put a wrapper around the
    # tape (for the negative tests). Returns the problems found, as strings.
    function run_tree_update(
            path, step, math; wrap = identity, label = nothing,
            prepare! = identity
        )
        fixture = set.fixtures[path]
        case = S.case_of(set, fixture)
        before = ParitySupport.decode_state(step["state_before"]; root = set.dir)
        expected = step["expected"]
        after = ParitySupport.decode_state(expected["state_after"]; root = set.dir)
        tape = ParitySupport.decode_tape(step["variates"]; root = set.dir)
        source = C.TapeSource(tape.vocabulary, tape.kind, tape.value)
        replay = math === :replay ? S.replay_of(tape.payload) : nothing
        profile = C.StochTree(v"0.4.5"; math = replay === nothing ? math : replay)

        t = S.import_tree(only(before.forests["mean"].trees))
        prepare!(t)
        residual = copy(before.residuals)
        prediction = S.tree_prediction(t)
        forest_prediction = zeros(length(residual))
        problems = String[]
        trace = try
            C.stochtree_tree_update!(
                profile, case.config, t, case.X, residual, prediction, forest_prediction,
                copy(case.weights), before.noise, before.payload["leaf_scale"], wrap(source)
            )
        catch err
            err isa Union{C.TapeError, C.ReplayMismatch, BoundsError} || rethrow()
            return ["threw $(sprint(showerror, err))"]
        end

        C.consumed(source) == expected["variates_consumed"] == length(tape.kind) ||
            push!(problems, "consumed $(C.consumed(source)) of $(length(tape.kind)) variates")
        decisions = S.values_of(expected["decisions"], set.dir)
        if replay !== nothing
            C.consumed(replay) == decisions["math_consumed"] == length(replay.kind) ||
                push!(problems, "made $(C.consumed(replay)) of $(length(replay.kind)) function calls")
        end
        outcome = S.OUTCOMES[trace.outcome]
        got = Dict{String, Any}(
            "step" => trace.outcome <= 5 ? "grow" : "prune",
            "outcome" => outcome, "node" => Int64(trace.node), "depth" => Int64(trace.depth),
            # The engine does not report the split variable of a prune.
            "variable" => trace.outcome >= 6 ? Int64(-1) : Int64(trace.variable),
            "left_n" => Int64(trace.left_n), "right_n" => Int64(trace.right_n),
            "accepted" => trace.accepted, "math_consumed" => decisions["math_consumed"]
        )
        for (name, want) in decisions
            isequal(got[name], want) || push!(problems, "decision $name: $(got[name]), expected $want")
        end

        quantities = Dict(
            "prob_grow" => trace.prob_grow, "var_min" => trace.var_min,
            "var_max" => trace.var_max, "split_value" => trace.split_value,
            "split_log_ml" => trace.split_log_ml, "no_split_log_ml" => trace.no_split_log_ml,
            "log_mh" => trace.log_mh, "log_u" => trace.log_u
        )
        for (name, want) in S.values_of(expected["quantities"], set.dir)
            report = label === nothing ? ParitySupport.compare_ulp(quantities[name], want) :
                S.track!(label, quantities[name], want, "$(fixture["id"]) $(step["name"]) $name")
            # With the engine's function values, intermediate quantities are
            # exact; computed, the ones without a log or pow call still are.
            strict = replay !== nothing || name in ("prob_grow", "var_min", "var_max", "split_value")
            if strict && report.n_bit_mismatch > 0
                push!(problems, "quantity $name: $(quantities[name]), expected $want")
            end
        end

        actual = S.fixture_state(
            [t], residual, before.noise, before.payload["leaf_scale"];
            tree_index = before.forests["mean"].payload["tree_index"]
        )
        append!(
            problems, ParitySupport.compare_state(
                actual, after,
                quantity -> ParitySupport.tolerance_for(set, path, quantity)
            )
        )
        return problems
    end

    tree_steps = [
        (path, step) for path in step_files("stochtree_tree_update")
            for step in set.fixtures[path]["steps"]
    ]

    @testset "coverage" begin
        outcomes = [
            ParitySupport.decode_value(step["expected"]["decisions"]["outcome"])
                for (_, step) in tree_steps
        ]
        # Accepted and rejected grows and prunes, and the three ways a grow
        # ends without a decision.
        @test Set(outcomes) == Set(S.OUTCOMES)
        @test length(tree_steps) >= 12
    end

    @testset "tree updates with the engine's function values" begin
        for (path, step) in tree_steps
            problems = run_tree_update(
                path, step, :replay;
                label = "P1a quantities, engine's log / pow values (exact bits required)"
            )
            isempty(problems) || @info "step mismatch" path step = step["name"] problems
            @test isempty(problems)
        end
    end

    @testset "tree updates with computed functions" begin
        for (name, math) in S.computed_providers(), (path, step) in tree_steps
            problems = run_tree_update(
                path, step, math;
                label = "P1a acceptance-ratio quantities, $name (measured)"
            )
            isempty(problems) || @info "step mismatch" name path step = step["name"] problems
            @test isempty(problems)
        end
        if generating && C.system_libm_available()
            @test S.ULP_RECORDS["P1a acceptance-ratio quantities, SystemLibm (measured)"].max_ulp == 0
        end
    end

    @testset "variance updates" begin
        steps = [
            (path, step) for path in step_files("stochtree_variance_updates")
                for step in set.fixtures[path]["steps"]
        ]
        @test !isempty(steps)
        for (path, step) in steps
            fixture = set.fixtures[path]
            case = S.case_of(set, fixture)
            before = ParitySupport.decode_state(step["state_before"]; root = set.dir)
            expected = step["expected"]
            after = ParitySupport.decode_state(expected["state_after"]; root = set.dir)
            tape = ParitySupport.decode_tape(step["variates"]; root = set.dir)
            source = C.TapeSource(tape.vocabulary, tape.kind, tape.value)
            state = S.profile_state(before, case)
            shapes = C.stochtree_variance_updates!(
                C.StochTree(v"0.4.5"), case.config,
                S.calibration_of(case), state, source
            )
            @test C.finish!(source) == expected["variates_consumed"]
            names = ("sigma2_shape", "sigma2_scale", "leaf_scale_shape", "leaf_scale_scale")
            got = Dict(zip(names, shapes))
            for (name, want) in S.values_of(expected["quantities"], set.dir)
                report = S.track!(
                    "P1a variance-update quantities (exact bits required)",
                    got[name], want, "$(fixture["id"]) $(step["name"]) $name"
                )
                @test report.n_bit_mismatch == 0
            end
            problems = ParitySupport.compare_state(
                S.fixture_state(state), after,
                quantity -> ParitySupport.tolerance_for(set, path, quantity)
            )
            isempty(problems) || @info "variance step mismatch" path problems
            @test isempty(problems)
        end
    end

    # ─── Negative tests ─────────────────────────────────────────────────

    # A profile that consumes its uniforms in the wrong order: the first two
    # requests are served in exchange for one another, as if the leaf were
    # drawn before the choice between grow and prune.
    mutable struct SwappedUniforms{T <: C.VariateSource} <: C.VariateSource
        const source::T
        held::Union{Nothing, Float64}
        served::Int
    end
    function C.draw_uniform(s::SwappedUniforms)
        s.served += 1
        if s.served == 1
            s.held = C.draw_uniform(s.source)
            return C.draw_uniform(s.source)
        elseif s.served == 2
            return s.held
        end
        return C.draw_uniform(s.source)
    end
    C.draw_standard_normal(s::SwappedUniforms) = C.draw_standard_normal(s.source)
    C.draw_gamma(s::SwappedUniforms, shape::Float64, scale::Float64) =
        C.draw_gamma(s.source, shape, scale)

    @testset "a wrong order of consumption is detected" begin
        rejected = count(tree_steps) do (path, step)
            !isempty(
                run_tree_update(
                    path, step, C.JuliaMath();
                    wrap = source -> SwappedUniforms(source, nothing, 0)
                )
            )
        end
        # The perturbed profile must fail the gate, which is that every step
        # passes. (Not every step can tell: in a single-leaf tree the two
        # uniforms often give the same move and the same leaf either way.)
        @test rejected > 0
        # Asking for the wrong kind of variate is an error at once.
        path, step = first(tree_steps)
        tape = ParitySupport.decode_tape(step["variates"]; root = set.dir)
        @test_throws C.TapeError C.draw_standard_normal(
            C.TapeSource(tape.vocabulary, tape.kind, tape.value)
        )
    end

    @testset "a reassociated sum is detected" begin
        # The same transition with every leaf's observations visited from
        # the last to the first, so that every sum over a leaf is taken in
        # the opposite order. On steps that leave the tree as it is, the
        # only effect is on the floats, and the exact comparison of the next
        # state must reject it.
        function reverse_leaves!(t)
            for leaf in t.leaves
                range = t.first[leaf]:(t.first[leaf] + t.count[leaf] - 1)
                reverse!(view(t.indices, range))
            end
            return t
        end
        unchanged = [
            (path, step) for (path, step) in tree_steps
                if !ParitySupport.decode_value(step["expected"]["decisions"]["accepted"])
        ]
        @test !isempty(unchanged)
        float_failures = count(unchanged) do (path, step)
            problems = run_tree_update(path, step, C.JuliaMath(); prepare! = reverse_leaves!)
            any(p -> occursin("leaf_value", p) || occursin("residuals", p), problems)
        end
        @test float_failures > 0
    end
end
