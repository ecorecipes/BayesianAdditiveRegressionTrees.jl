# Parity of the StochTree 0.4.5 profile's grow-from-root sampler and of the
# MCMC chain warm-started from it (milestone M7), against the fixture set
# stochtree-0.4.5-gfr that the instrumented engine wrote
# (test/reference/stochtree/generate-gfr-fixtures.sh). No engine is needed.
#
# - P0: the candidate cutpoints of a node (cutpoint strides), exactly.
# - P1a: one grow-from-root tree update from the engine's saved state with
#   its variates. With the engine's log, pow and exp values replayed, every
#   node decision, every intermediate quantity and the whole next state must
#   be identical on any platform; with Julia's and the system library's
#   functions the decisions and the state must still be identical.
# - P1b: whole runs (grow-from-root sweeps, then MCMC from the last of them)
#   from a tape and from the seed alone.
#
# Grow-from-root is an approximate sampler; parity says the port computes
# the engine's transition, not that the transition samples the posterior.

@testset "StochTree 0.4.5 grow-from-root (M7)" begin
    S = CompatStochTreeSupport
    C = S.C
    set = S.load_set("stochtree-0.4.5-gfr")
    generating = S.on_generating_platform(set.manifest)
    files(kind) = sort!([path for (path, f) in set.fixtures if f["kind"] == kind])
    extension_config(fixture) = S.values_of(fixture["extensions"][S.EXTENSION]["config"], set.dir)
    gfr_of(fixture) = C.StochTreeGFRConfig(
        cutpoint_grid_size = extension_config(fixture)["cutpoint_grid_size"]
    )

    @testset "cutpoint strides (P0)" begin
        fixture = set.fixtures["kernel/cutpoint-strides.json"]
        cases = fixture["cases"]
        @test length(cases) >= 40
        thinned = 0
        for case in cases
            inputs = S.values_of(case["inputs"], set.dir)
            expected = S.values_of(case["expected"], set.dir)
            values = inputs["sorted_values"]
            k = length(values)
            k > inputs["cutpoint_grid_size"] && (thinned += 1)
            begins, lengths, cut_values = C.stochtree_cutpoint_strides(
                reshape(values, k, 1),
                1:k, 1:k, 1, inputs["cutpoint_grid_size"]
            )
            ok = begins .- 1 == expected["begins"] && lengths == expected["lengths"] &&
                ParitySupport.compare_ulp(cut_values, expected["values"]).n_bit_mismatch == 0
            ok || @info "strides mismatch" case["name"]
            @test ok
        end
        # Nodes larger than the grid take the thinning path.
        @test thinned >= 4
    end

    # One grow-from-root tree update of a step fixture. Returns the problems.
    function run_gfr_update(path, step, math; gfr = nothing, label = nothing)
        fixture = set.fixtures[path]
        case = S.case_of(set, fixture)
        gfr = gfr === nothing ? gfr_of(fixture) : gfr
        before = ParitySupport.decode_state(step["state_before"]; root = set.dir)
        expected = step["expected"]
        after = ParitySupport.decode_state(expected["state_after"]; root = set.dir)
        tape = ParitySupport.decode_tape(step["variates"]; root = set.dir)
        source = C.TapeSource(tape.vocabulary, tape.kind, tape.value)
        replay = math === :replay ? S.replay_of(tape.payload) : nothing
        profile = C.StochTree(v"0.4.5"; math = replay === nothing ? math : replay)
        old = S.import_tree(only(before.forests["mean"].trees))
        prediction = S.tree_prediction(old)
        residual = copy(before.residuals)
        problems = String[]
        tree, trace = try
            C.stochtree_gfr_tree_update!(
                profile, case.config, gfr, case.X,
                C.StochTreePresort(case.X), residual, prediction, zeros(length(residual)),
                copy(case.weights), before.noise, before.payload["leaf_scale"], source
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
        nodes = trace.nodes
        got = Dict{String, Any}(
            "visits" => Int64(length(nodes)),
            "math_consumed" => decisions["math_consumed"],
            "node" => Int64[d.node for d in nodes], "depth" => Int64[d.depth for d in nodes],
            "outcome" => Int64[d.outcome for d in nodes],
            "valid_cutpoints" => Int64[d.valid_cutpoints for d in nodes],
            "feature" => Int64[d.feature for d in nodes],
            "cutpoint" => Int64[d.cutpoint for d in nodes],
            "left_n" => Int64[d.left_n for d in nodes],
            "node_begin" => Int64[d.node_begin for d in nodes],
            "node_end" => Int64[d.node_end for d in nodes]
        )
        for (name, want) in decisions
            isequal(got[name], want) || push!(problems, "decision $name differs")
        end
        isempty(problems) || return problems
        quantities = Dict(
            "no_split_log_ml" => [d.no_split_log_ml for d in nodes],
            "prior_adjustment" => [d.prior_adjustment for d in nodes],
            "largest_log_weight" => [d.largest_log_weight for d in nodes],
            "split_value" => [d.split_value for d in nodes]
        )
        for (name, want) in S.values_of(expected["quantities"], set.dir)
            report = label === nothing ? ParitySupport.compare_ulp(quantities[name], want) :
                S.track!(label, quantities[name], want, "$(fixture["id"]) $(step["name"]) $name")
            strict = replay !== nothing || name == "split_value"
            strict && report.n_bit_mismatch > 0 && push!(problems, "quantity $name differs")
        end
        actual = S.fixture_state(
            [tree], residual, before.noise, before.payload["leaf_scale"];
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

    steps = [(path, step) for path in files("step") for step in set.fixtures[path]["steps"]]

    @testset "coverage" begin
        @test length(steps) >= 4
        outcomes = Set{Int64}()
        for (_, step) in steps
            union!(outcomes, ParitySupport.decode_value(step["expected"]["decisions"]["outcome"]))
        end
        # Splits, "no split" draws and nodes at the depth limit.
        @test outcomes == Set(Int64[0, 1, 2])
    end

    @testset "tree updates with the engine's function values (P1a)" begin
        for (path, step) in steps
            problems = run_gfr_update(
                path, step, :replay;
                label = "GFR P1a quantities, engine's log / pow / exp values (exact bits required)"
            )
            isempty(problems) || @info "GFR step mismatch" path step = step["name"] problems
            @test isempty(problems)
        end
    end

    @testset "tree updates with computed functions (P1a)" begin
        for (name, math) in S.computed_providers(), (path, step) in steps
            problems = run_gfr_update(
                path, step, math;
                label = "GFR P1a log-weight quantities, $name (measured)"
            )
            isempty(problems) || @info "GFR step mismatch" name path step = step["name"] problems
            @test isempty(problems)
        end
        if generating && C.system_libm_available()
            @test S.ULP_RECORDS["GFR P1a log-weight quantities, SystemLibm (measured)"].max_ulp == 0
        end
    end

    @testset "a wrong grid size is rejected" begin
        # The thinned case's large nodes bin differently under another grid.
        path = only(p for p in files("step") if occursin("thinned", p))
        step = first(set.fixtures[path]["steps"])
        @test !isempty(
            run_gfr_update(
                path, step, :replay;
                gfr = C.StochTreeGFRConfig(cutpoint_grid_size = 50)
            )
        )
    end

    # A whole run through Compat.sample, compared sweep by sweep.
    function run_whole(path, math, make_source; strict_floats)
        fixture = set.fixtures[path]
        case = S.case_of(set, fixture)
        config = extension_config(fixture)
        source = make_source(case)
        problems = String[]
        sweeps = fixture["sweeps"]
        discrete = S.values_of(sweeps["discrete"], set.dir)
        continuous = S.values_of(sweeps["continuous"], set.dir)
        consumed = ParitySupport.decode_value(sweeps["variates_consumed"]; root = set.dir)
        n_sweeps = fixture["n_sweeps"]
        hashes = sweeps["hashes"]
        got_sigma2 = zeros(n_sweeps)
        got_tau = zeros(n_sweeps)
        float_mismatches = 0
        function callback(sweep, state, _)
            got_sigma2[sweep] = state.sigma2
            got_tau[sweep] = state.tau
            trees = S.exported(state)
            arrays = Dict(
                "structure" => () -> S.structure_words(trees),
                "tree_values" => () -> S.value_words(trees), "residual" => () -> state.residual,
                "forest_prediction" => () -> state.forest_prediction
            )
            for (name, entry) in hashes
                haskey(arrays, name) || continue
                ParitySupport.value_sha256(arrays[name]()) == entry["sha256"][sweep] && continue
                if name == "structure"
                    push!(problems, "sweep $sweep: the forest's structure differs")
                else
                    float_mismatches += 1
                    strict_floats && push!(problems, "sweep $sweep: $name differs")
                end
            end
            [length(t.leaves) for t in state.trees] == discrete["num_leaves"][:, sweep] ||
                push!(problems, "sweep $sweep: leaf counts differ")
            want = source isa C.TapeSource ? consumed[sweep] : discrete["variates_drawn"][sweep]
            C.consumed(source) == want ||
                push!(problems, "sweep $sweep: $(C.consumed(source)) variates, expected $want")
            if source isa C.StochTreeGenerator
                C.raw_draws(source) == discrete["raw_uniforms"][sweep] ||
                    push!(problems, "sweep $sweep: generator draws differ")
            end
        end
        chain = C.sample(
            C.StochTree(v"0.4.5"; math), case.X, case.y;
            num_mcmc = config["num_mcmc"], num_gfr = config["num_gfr"], source,
            config = case.config, gfr = gfr_of(fixture), callback
        )
        @test chain.num_gfr == count(==(1), discrete["gfr"])
        for sweep in 1:n_sweeps
            ParitySupport.value_sha256(chain.y_hat[:, sweep]) ==
                hashes["y_hat_returned"]["sha256"][sweep] && continue
            float_mismatches += 1
            strict_floats && push!(problems, "sweep $sweep: y_hat differs")
        end
        actual = Dict(
            "sigma2" => got_sigma2, "leaf_scale" => got_tau,
            "sigma2_returned" => chain.sigma2, "leaf_scale_returned" => chain.sigma2_leaf
        )
        for (name, want) in continuous
            tolerance = ParitySupport.tolerance_for(set, path, "sweeps.$name")
            strict_floats && (tolerance = ParitySupport.Tolerance(:exact_bits, 0, ""))
            result = ParitySupport.check_tolerance(tolerance, actual[name], want)
            result.pass || push!(problems, "sweeps.$name: $(result.message)")
        end
        return (; problems, float_mismatches, n_sweeps)
    end

    @testset "whole run from the engine's variates (P1b)" begin
        path = "trajectory/gfr-small-tape.json"
        for (name, math) in S.computed_providers()
            result = run_whole(
                path, math, case -> begin
                    tape = ParitySupport.decode_tape(set.fixtures[path]["variates"]; root = set.dir)
                    C.TapeSource(tape.vocabulary, tape.kind, tape.value)
                end; strict_floats = true
            )
            isempty(result.problems) || @info "GFR tape run" name result.problems
            @test isempty(result.problems)
        end
    end

    @testset "whole runs from the seed alone (P1b)" begin
        for path in files("trajectory")
            endswith(path, "-seed.json") || continue
            for (name, math) in S.computed_providers()
                exact = generating && math isa C.SystemLibm
                result = run_whole(
                    path, math, case -> C.StochTreeGenerator(case.seed; math);
                    strict_floats = exact
                )
                isempty(result.problems) || @info "GFR seed run" path name result.problems
                @test isempty(result.problems)
                exact || push!(
                    S.IDENTITY_NOTES, "GFR seed run $(basename(path)), $name: " *
                        "$(result.float_mismatches) float hashes differ over $(result.n_sweeps) sweeps"
                )
            end
        end
    end

    @testset "divergence register" begin
        ids = Set(d.id for d in C.divergences(C.StochTree(v"0.4.5")))
        @test issubset(
            [
                :gfr_options_dropped_by_bart, :gfr_thinned_bin_never_closes,
                :gfr_kepsilon_single_precision, :gfr_cutpoint_mass,
                :gfr_warm_start_residual_rounding,
            ], ids
        )
    end

    @testset "argument checks" begin
        @test_throws ArgumentError C.StochTreeGFRConfig(cutpoint_grid_size = 0)
        @test_throws ArgumentError C.StochTreeGFRConfig(num_features_subsample = 2)
        X = reshape(collect(0.0:0.125:4.875), 20, 2)
        @test_throws ArgumentError C.sample(
            C.StochTree(v"0.4.5"), X, X[:, 1];
            num_mcmc = 1, num_gfr = -1, source = C.StochTreeGenerator(1)
        )
    end
end
