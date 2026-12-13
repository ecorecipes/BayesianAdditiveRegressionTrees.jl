# P1b, free-running parity with StochTree 0.4.5 (design note plan/parity-mode):
# whole runs, never reset to the engine's state.
#
# Two kinds of run:
#
# - Tape. The variates the engine's sampler consumed are replayed. Given
#   them, the state involves arithmetic and square roots only, so the gate
#   here is stricter than a budget: the discrete trajectory, the number of
#   variates consumed after every sweep, and every float (by value or by
#   hash) must be identical on any platform, with Julia's functions and with
#   the system library's.
# - Seed. Nothing is replayed: the engine's generator and transforms are
#   reimplemented and the run starts from the data and the seed. The
#   discrete trajectory and the count of raw generator draws must be
#   identical everywhere. The floats are held to the budget the fixtures
#   declare; whether they are in fact identical is recorded for the report,
#   and required on the generating platform with the system library.

@testset "StochTree 0.4.5 whole runs (P1b)" begin
    S = CompatStochTreeSupport
    C = S.C
    tape_set = S.load_set(S.SET_TAPE)
    seed_set = S.load_set(S.SET_SEED)

    trajectories(set) = sort!([path for (path, f) in set.fixtures if f["kind"] == "trajectory"])

    # Run a trajectory fixture with a given source and provider and compare
    # sweep by sweep. `strict_floats` requires every hashed float array to
    # match; otherwise mismatching hashes are only counted. Returns a named
    # tuple of problems and counts.
    function run_trajectory(
            set, path, math, make_source; strict_floats, label,
            sweep! = nothing
        )
        fixture = set.fixtures[path]
        case = S.case_of(set, fixture)
        profile = C.StochTree(v"0.4.5"; math)
        calibration = C.stochtree_calibrate(profile, case.config, case.y)
        state = C.stochtree_initial_state(profile, case.config, calibration, case.X)
        source = make_source(case)
        problems = String[]

        initial = ParitySupport.decode_state(fixture["initial_state"]; root = set.dir)
        if !isempty(initial.forests["mean"].trees)
            append!(
                problems, "initial state: " .* ParitySupport.compare_state(
                    S.fixture_state(state), initial,
                    quantity -> ParitySupport.tolerance_for(set, path, quantity)
                )
            )
        end

        sweeps = fixture["sweeps"]
        n_sweeps = fixture["n_sweeps"]
        consumed = ParitySupport.decode_value(sweeps["variates_consumed"]; root = set.dir)
        discrete = S.values_of(sweeps["discrete"], set.dir)
        continuous = S.values_of(sweeps["continuous"], set.dir)
        hashes = sweeps["hashes"]
        scale, offset = calibration.outcome_scale, calibration.outcome_mean
        m = length(state.trees)
        float_hash_mismatches = 0
        first_float_mismatch = nothing
        actual_continuous = Dict(name => similar(values) for (name, values) in continuous)

        for sweep in 1:n_sweeps
            C.begin_block!(source)
            traces = sweep! === nothing ?
                C.stochtree_tree_sweep!(profile, case.config, state, source) :
                sweep!(profile, case.config, state, source)
            trees = S.exported(state)
            y_hat = [state.forest_prediction[i] * scale + offset for i in eachindex(case.y)]
            arrays = Dict(
                "structure" => () -> S.structure_words(trees),
                "tree_values" => () -> S.value_words(trees), "residual" => () -> state.residual,
                "forest_prediction" => () -> state.forest_prediction,
                "y_hat_returned" => () -> y_hat
            )
            for (name, entry) in hashes
                same = ParitySupport.value_sha256(arrays[name]()) == entry["sha256"][sweep]
                same && continue
                if name == "structure"
                    push!(problems, "sweep $sweep: the forest's structure differs")
                else
                    float_hash_mismatches += 1
                    first_float_mismatch === nothing && (first_float_mismatch = (sweep, name))
                    strict_floats && push!(problems, "sweep $sweep: $name differs")
                end
            end
            got_discrete = Dict{String, Any}(
                "outcome" => Int64[t.outcome for t in traces],
                "node" => Int64[t.node for t in traces],
                "variable" => Int64[t.outcome >= 6 ? -1 : t.variable for t in traces],
                "left_n" => Int64[t.left_n for t in traces],
                "right_n" => Int64[t.right_n for t in traces],
                "num_leaves" => Int64[length(t.leaves) for t in state.trees]
            )
            for (name, want) in discrete
                name in ("raw_uniforms", "variates_drawn") && continue
                got_discrete[name] == want[:, sweep] ||
                    push!(problems, "sweep $sweep: discrete record $name differs")
            end

            C.stochtree_variance_updates!(profile, case.config, calibration, state, source)
            # A tape's count is the fixture's `variates_consumed`; a generator's
            # is the discrete record `variates_drawn`, where the fixture has one.
            want_consumed = source isa C.TapeSource ? consumed[sweep] :
                haskey(discrete, "variates_drawn") ?
                discrete["variates_drawn"][sweep] : C.consumed(source)
            C.consumed(source) == want_consumed || push!(
                problems,
                "sweep $sweep: $(C.consumed(source)) variates consumed, expected $want_consumed"
            )
            generator = source isa C.RecordingSource ? source.source : source
            if generator isa C.StochTreeGenerator && haskey(discrete, "raw_uniforms")
                C.raw_draws(generator) == discrete["raw_uniforms"][sweep] || push!(
                    problems,
                    "sweep $sweep: $(C.raw_draws(generator)) generator draws, expected " *
                        "$(discrete["raw_uniforms"][sweep])"
                )
            end
            values = Dict(
                "sigma2" => state.sigma2, "leaf_scale" => state.tau,
                "sigma2_returned" => state.sigma2 * (scale * scale),
                "leaf_scale_returned" => state.tau
            )
            for name in keys(continuous)
                actual_continuous[name][sweep] = values[name]
            end
            # Stop at the first discrete divergence: everything after it is noise.
            isempty(problems) || break
        end

        if isempty(problems)
            for (name, want) in continuous
                tolerance = ParitySupport.tolerance_for(set, path, "sweeps.$name")
                result = ParitySupport.check_tolerance(tolerance, actual_continuous[name], want)
                S.track!(label, actual_continuous[name], want, "$(fixture["id"]) sweeps.$name")
                result.pass || push!(problems, "sweeps.$name: $(result.message)")
            end
            for checkpoint in fixture["checkpoints"]
                checkpoint["after_sweep"] == n_sweeps || continue
                expected = ParitySupport.decode_state(checkpoint["state"]; root = set.dir)
                append!(
                    problems, "final state: " .* ParitySupport.compare_state(
                        S.fixture_state(state), expected,
                        quantity -> ParitySupport.tolerance_for(set, path, quantity)
                    )
                )
            end
            if source isa C.TapeSource
                C.consumed(source) == length(source) ||
                    push!(problems, "$(C.consumed(source)) of $(length(source)) variates consumed")
            end
        end
        return (;
            problems, float_hash_mismatches, first_float_mismatch, n_sweeps,
            id = fixture["id"],
        )
    end

    tape_source(set, path) = function (case)
        tape = ParitySupport.decode_tape(set.fixtures[path]["variates"]; root = set.dir)
        return C.TapeSource(tape.vocabulary, tape.kind, tape.value)
    end

    @testset "tape: identical on any platform" begin
        @test !isempty(trajectories(tape_set))
        for path in trajectories(tape_set), (name, math) in S.computed_providers()
            result = run_trajectory(
                tape_set, path, math, tape_source(tape_set, path);
                strict_floats = true,
                label = "P1b tape, per-sweep variances, $name (exact bits required)"
            )
            isempty(result.problems) || @info "trajectory mismatch" path name result.problems
            @test isempty(result.problems)
            @test result.float_hash_mismatches == 0
            push!(
                S.IDENTITY_NOTES, "P1b tape, $(result.id), $name: every float identical " *
                    "over $(result.n_sweeps) sweeps: " *
                    string(isempty(result.problems))
            )
        end
    end

    @testset "seed: the generator reproduces the run" begin
        generating = S.on_generating_platform(seed_set.manifest)
        @test seed_set.manifest["variate_source"]["kind"] == "reimplemented_generator"
        @test length(trajectories(seed_set)) >= 5
        for path in trajectories(seed_set), (name, math) in S.computed_providers()
            gate = generating && math isa C.SystemLibm
            result = run_trajectory(
                seed_set, path, math,
                case -> C.StochTreeGenerator(case.seed; math); strict_floats = gate,
                label = "P1b seed, per-sweep variances, $name (budget $(1024) ULP)"
            )
            isempty(result.problems) || @info "trajectory mismatch" path name result.problems
            @test isempty(result.problems)
            identical = result.float_hash_mismatches == 0
            push!(
                S.IDENTITY_NOTES, "P1b seed, $(result.id), $name: bit-identical over " *
                    "$(result.n_sweeps) sweeps: $identical" *
                    (
                    identical ? "" : " (first difference: sweep " *
                        "$(result.first_float_mismatch[1]), " *
                        "$(result.first_float_mismatch[2]))"
                )
            )
        end
    end

    @testset "seed: the variates are the engine's" begin
        # The generator, run on the case whose tape is stored, must ask for
        # the same kinds of variate in the same order and produce the same
        # uniforms; its normal and gamma variates contain log calls.
        path = "trajectory/small.json"
        fixture = tape_set.fixtures[path]
        tape = ParitySupport.decode_tape(fixture["variates"]; root = tape_set.dir)
        generating = S.on_generating_platform(tape_set.manifest)
        for (name, math) in S.computed_providers()
            recording = Ref{Any}(nothing)
            result = run_trajectory(
                tape_set, path, math, function (case)
                    recording[] = C.RecordingSource(C.StochTreeGenerator(case.seed; math))
                    return recording[]
                end; strict_floats = false, label = "P1b seed on the tape case, $name (measured)"
            )
            # The stored classes of this fixture are exact; a computed normal
            # may miss them by an ULP, so only the discrete part is required.
            discrete_problems = [
                p for p in result.problems if !startswith(p, "sweeps.") &&
                    !startswith(p, "final state")
            ]
            @test isempty(discrete_problems)
            r = recording[]
            @test r.kind == tape.kind
            uniforms = tape.kind .== 0
            normals = tape.kind .== 1
            gammas = tape.kind .== 2
            @test reinterpret(UInt64, r.value[uniforms]) == reinterpret(UInt64, tape.value[uniforms])
            # A normal variate is a function of the uniforms alone, with one
            # log call: a neighbouring log gives a result within a few ULP.
            report = S.track!(
                "P1b seed, normal variates vs the engine's, $name (<= 4 ULP required)",
                r.value[normals], tape.value[normals], "trajectory/small normal variates"
            )
            @test report.n_undefined == 0
            @test report.max_ulp <= 4
            generating && math isa C.SystemLibm && @test report.n_bit_mismatch == 0
            # A gamma variate is scaled by a function of the state, so it
            # carries whatever the run has accumulated: the budget applies.
            report = S.track!(
                "P1b seed, gamma variates vs the engine's, $name (budget 1024 ULP)",
                r.value[gammas], tape.value[gammas], "trajectory/small gamma variates"
            )
            @test report.n_undefined == 0
            @test report.max_ulp <= 1024
            generating && math isa C.SystemLibm && @test report.n_bit_mismatch == 0
        end
    end

    @testset "seed: more seeds" begin
        path = "kernel/replicates.json"
        fixture = seed_set.fixtures[path]
        case = S.case_of(seed_set, fixture)
        entry = only(fixture["cases"])
        inputs = S.values_of(entry["inputs"], seed_set.dir)
        expected = S.values_of(entry["expected"], seed_set.dir)
        generating = S.on_generating_platform(seed_set.manifest)
        for (name, math) in S.computed_providers()
            profile = C.StochTree(v"0.4.5"; math)
            chains = [
                C.sample(
                    profile, case.X, case.y; num_mcmc = inputs["num_mcmc"],
                    config = case.config, source = C.StochTreeGenerator(seed; math)
                )
                    for seed in inputs["seeds"]
            ]
            got = Dict(
                "sigma2_returned" => reduce(hcat, [c.sigma2 for c in chains]),
                "leaf_scale_returned" => reduce(hcat, [c.sigma2_leaf for c in chains])
            )
            for (quantity, want) in expected
                tolerance = ParitySupport.tolerance_for(seed_set, path, quantity)
                result = ParitySupport.check_tolerance(tolerance, got[quantity], want)
                report = S.track!(
                    "P1b seed, $(length(chains)) replicate runs, $name (budget 1024 ULP)",
                    got[quantity], want, "replicates $quantity"
                )
                result.pass || @info "replicate mismatch" name quantity result.message
                @test result.pass
                generating && math isa C.SystemLibm && @test report.n_bit_mismatch == 0
                push!(
                    S.IDENTITY_NOTES, "P1b seed, $(length(chains)) replicates, $quantity, $name: " *
                        "bit-identical: $(report.n_bit_mismatch == 0)"
                )
            end
        end
    end

    @testset "a wrong order of consumption is detected" begin
        # A sweep that updates the trees in reverse order consumes the same
        # kinds of variate in a different order; the first sweeps must fail.
        function reversed_sweep!(profile, config, state, source)
            traces = Vector{C.StochTreeTreeTrace}(undef, length(state.trees))
            for j in reverse(eachindex(state.trees))
                traces[j] = C.stochtree_tree_update!(
                    profile, config, state.trees[j], state.X,
                    state.residual, view(state.tree_prediction, :, j), state.forest_prediction,
                    state.weights, state.sigma2, state.tau, source
                )
            end
            return traces
        end
        path = "trajectory/small.json"
        result = try
            run_trajectory(
                tape_set, path, C.JuliaMath(), tape_source(tape_set, path);
                strict_floats = true, label = "negative test", sweep! = reversed_sweep!
            )
        catch err
            err isa C.TapeError || rethrow()
            (; problems = [sprint(showerror, err)])
        end
        @test !isempty(result.problems)
        delete!(S.ULP_RECORDS, "negative test")
        filter!(!=("negative test"), S.ULP_ORDER)
    end
end
