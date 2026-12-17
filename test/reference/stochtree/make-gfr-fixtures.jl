# Turn the event streams of the instrumented StochTree 0.4.5 (with the
# grow-from-root patch, instrumentation-gfr.patch) into golden parity
# fixtures for the profile's grow-from-root sampler and its warm start, in
# the format bart-parity-fixture/1 (design note specs/parity-fixture-format).
#
#   julia --project=test/reference/stochtree \
#       test/reference/stochtree/make-gfr-fixtures.jl <work directory> <output directory> <compact|full>
#
# The work directory is what generate-gfr-fixtures.sh prepared: `cases/` as
# make-gfr-cases.jl wrote it, with each case's `events.bin`, `instrumented/`
# and `stock-identical.txt`, and `platform.txt`. One set is written:
#
#   <output>/stochtree-0.4.5-gfr/   kernel (cutpoint strides), step (one
#       grow-from-root tree update with the engine's variates and function
#       values) and trajectory (whole runs, grow-from-root sweeps then MCMC
#       sweeps, from a tape and from the seed alone) fixtures.
#
# Like make-fixtures.jl, whose readers and writers it reuses, this script
# transcribes: every expected value is a number the engine wrote, and it does
# not load BayesianAdditiveRegressionTrees.

module StochTreeGFRFixtures

    isdefined(Main, :StochTreeFixtures) ||
        Base.include(Main, joinpath(@__DIR__, "make-fixtures.jl"))

    using Main.ParitySupport: ParitySupport, State, Forest, Tree, Tape, object, to_json,
        encode_value, encode_state, encode_tape, value_sha256
    using Main.StochTreeFixtureLayout: StochTreeFixtureLayout, TAPE_VOCABULARY, EXTENSION,
        structure_words, value_words
    using Main.StochTreeFixtures: StochTreeFixtures, Event, read_events, read_doubles,
        read_config, TreeDump, parse_tree, root_tree, Snapshot, snapshot, recorded, step_tape,
        state_of, Writer, blob!, document!, fixture, read_platform, EXACT, STATE_TOLERANCES,
        COMMIT, UNIFORM, NORMAL, GAMMA, RAW_UNIFORM, SIGMA2, TAU, TREE_BEGIN, TREE_END,
        SWEEP_BEGIN, SWEEP_END, INIT_BEGIN, RESIDUAL, INIT_END, PREDICTION
    using SHA
    using Dates

    const SCRIPT = "test/reference/stochtree/make-gfr-fixtures.jl"
    const SET_GFR = "stochtree-0.4.5-gfr"
    const GFR_SWEEP_BEGIN, GFR_NODE, GFR_STRIDES = 40, 41, 42
    const GFR_OUTCOMES = ["depth_limit", "no_split", "split"]

    struct GFRSweep
        gfr::Bool
        config::Vector{Float64}
        updates::Vector{Tuple{Int, Int, Union{Nothing, Snapshot}, Union{Nothing, Snapshot}}}
        residual::Vector{Float64}
        prediction::Vector{Float64}
        trees::Vector{TreeDump}
        variates_consumed::Int
        raw_uniforms::Int
        sigma2_after::Float64
        tau_after::Float64
    end

    struct GFRCase
        name::String
        note::String
        config::Dict{String, String}
        X::Matrix{Float64}
        y::Vector{Float64}
        scalars::Vector{Float64}
        sigma2_global::Vector{Float64}
        sigma2_leaf::Vector{Float64}
        y_hat::Matrix{Float64}
        events::Vector{Event}
        leaf_init::Float64
        residual0::Vector{Float64}
        prediction0::Vector{Float64}
        sweeps::Vector{GFRSweep}
        num_gfr::Int
        stock_identical::Union{Nothing, Bool}
    end

    function load_gfr_case(dir::AbstractString)
        config = read_config(joinpath(dir, "case.txt"))
        note = chopprefix(readline(joinpath(dir, "case.txt")), "# ")
        n, p = parse(Int, config["n"]), parse(Int, config["p"])
        m = parse(Int, config["num_trees"])
        num_gfr, num_mcmc = parse(Int, config["num_gfr"]), parse(Int, config["num_mcmc"])
        X = reshape(read_doubles(joinpath(dir, "X.f64le")), n, p)
        y = read_doubles(joinpath(dir, "y.f64le"))
        events = read_events(joinpath(dir, "events.bin"))
        events[1].tag == INIT_BEGIN && events[2].tag == RESIDUAL && events[3].tag == INIT_END &&
            events[4].tag == RESIDUAL && events[5].tag == PREDICTION ||
            error("unexpected initialization records")

        sweeps = GFRSweep[]
        variates = 0
        raw = 0
        i = 6
        while i <= length(events)
            tag = events[i].tag
            tag in (GFR_SWEEP_BEGIN, SWEEP_BEGIN) || error("expected the start of a sweep at event $i")
            gfr = tag == GFR_SWEEP_BEGIN
            sweep_config = events[i].data
            i += 1
            updates = Tuple{Int, Int, Union{Nothing, Snapshot}, Union{Nothing, Snapshot}}[]
            for tree in 0:(m - 1)
                before = nothing
                if events[i].tag == TREE_BEGIN
                    Int(events[i].data[1]) == tree || error("tree update out of order")
                    before = snapshot(events, i + 1)
                    i += 6
                end
                first = i
                while !(events[i].tag in (TREE_END, SWEEP_END))
                    e = events[i]
                    e.tag in (UNIFORM, NORMAL, GAMMA) && (variates += 1)
                    e.tag == RAW_UNIFORM && (raw += 1)
                    i += 1
                end
                last = i - 1
                after = nothing
                if events[i].tag == TREE_END
                    after = snapshot(events, i + 1)
                    i += 6
                end
                push!(updates, (first, last, before, after))
                # Without per-tree dumps the whole sweep is one range.
                before === nothing && break
            end
            events[i].tag == SWEEP_END || error("expected the end of a sweep at event $i")
            residual = events[i + 1].data
            prediction = events[i + 2].data
            trees = [parse_tree(events[i + 2 + j].data) for j in 1:m]
            i += 3 + m
            sigma2_event = nothing
            tau_event = nothing
            while i <= length(events) && !(events[i].tag in (SWEEP_BEGIN, GFR_SWEEP_BEGIN))
                e = events[i]
                e.tag == SIGMA2 && (sigma2_event = e.data)
                e.tag == TAU && (tau_event = e.data)
                e.tag in (UNIFORM, NORMAL, GAMMA) && (variates += 1)
                e.tag == RAW_UNIFORM && (raw += 1)
                i += 1
            end
            push!(
                sweeps, GFRSweep(
                    gfr, sweep_config, updates, residual, prediction, trees,
                    variates, raw, sigma2_event === nothing ? sweep_config[5] : sigma2_event[6],
                    tau_event === nothing ? sweep_config[6] : tau_event[7]
                )
            )
        end
        count(s -> s.gfr, sweeps) == num_gfr || error("expected $num_gfr grow-from-root sweeps")
        length(sweeps) == num_gfr + num_mcmc || error("expected $(num_gfr + num_mcmc) sweeps")
        all(s -> s.gfr, sweeps[1:num_gfr]) || error("the grow-from-root sweeps must come first")
        out = joinpath(dir, "instrumented")
        stock = isfile(joinpath(dir, "stock-identical.txt")) ?
            strip(read(joinpath(dir, "stock-identical.txt"), String)) == "true" : nothing
        return GFRCase(
            config["name"], String(note), config, X, y,
            read_doubles(joinpath(out, "scalars.f64le")),
            read_doubles(joinpath(out, "sigma2_global.f64le")),
            read_doubles(joinpath(out, "sigma2_leaf.f64le")),
            reshape(read_doubles(joinpath(out, "y_hat_train.f64le")), n, num_gfr + num_mcmc),
            events, events[3].data[1], events[4].data, events[5].data, sweeps, num_gfr, stock
        )
    end

    has_steps(case::GFRCase) = case.sweeps[1].updates[1][3] !== nothing

    # ─── The case extension ─────────────────────────────────────────────────

    function case_extension(w::Writer, case::GFRCase; with_response = false)
        c = case.config
        first_sweep = case.sweeps[1].config
        p = Int(first_sweep[8])
        config = object(
            "num_trees" => encode_value(Int64(first_sweep[7])),
            "num_gfr" => encode_value(Int64(case.num_gfr)),
            "num_mcmc" => encode_value(Int64(length(case.sweeps) - case.num_gfr)),
            "seed" => encode_value(parse(Int64, c["seed"])),
            "alpha" => encode_value(first_sweep[1]),
            "beta" => encode_value(first_sweep[2]),
            "min_samples_leaf" => encode_value(Int64(first_sweep[3])),
            "max_depth" => encode_value(Int64(first_sweep[4])),
            "standardize" => encode_value(c["standardize"] == "true"),
            "sample_sigma2_global" => encode_value(c["sample_sigma2_global"] == "true"),
            "sigma2_global_shape" => encode_value(case.scalars[5]),
            "sigma2_global_scale" => encode_value(case.scalars[6]),
            "sample_sigma2_leaf" => encode_value(c["sample_sigma2_leaf"] == "true"),
            "sigma2_leaf_shape" => encode_value(case.scalars[7]),
            "sigma2_leaf_scale" => encode_value(case.scalars[8]),
            "variable_weights" => encode_value(first_sweep[9:(8 + p)]),
            # What the sampler used, read from its own record, and what the case
            # asked bart() for: they differ where bart() drops the option.
            "cutpoint_grid_size" => encode_value(Int64(first_sweep[9 + p])),
            "num_features_subsample" => encode_value(Int64(first_sweep[10 + p])),
            "cutpoint_grid_size_requested" => encode_value(parse(Int64, c["cutpoint_grid_size"]))
        )
        out = object(
            "case" => case.name, "note" => case.note, "config" => config,
            "X" => blob!(w, "blobs/$(case.name)-X.f64le", case.X)
        )
        with_response && push!(out, "y" => blob!(w, "blobs/$(case.name)-y.f64le", case.y))
        case.stock_identical === nothing ||
            push!(out, "unpatched_engine_output_identical" => case.stock_identical)
        return object(EXTENSION => out)
    end

    # ─── Kernel: cutpoint strides ───────────────────────────────────────────

    # The candidate bins the engine computed for a node and a predictor, with
    # the node's values of the predictor in increasing order (the order of the
    # engine's presorted index; equal values are interchangeable here). The
    # node's observations are read from the tree the update ended with.
    function strides_cases(case::GFRCase)
        cases = Any[]
        for (sweep_number, sweep) in enumerate(case.sweeps)
            sweep.gfr || continue
            for (k, (first, last, _, after)) in enumerate(sweep.updates)
                after === nothing && continue
                tree = after.tree
                for i in first:last
                    e = case.events[i]
                    e.tag == GFR_STRIDES || continue
                    node, j, count = Int(e.data[1]), Int(e.data[2]), Int(e.data[3])
                    begins = Int64.(e.data[4:(3 + count)])
                    lengths = Int64.(e.data[(4 + count):(3 + 2count)])
                    values = e.data[(4 + 2count):(3 + 3count)]
                    node_begin = tree.node_begin[node + 1]
                    rows = tree.indices[(node_begin + 1):(node_begin + tree.node_length[node + 1])] .+ 1
                    sorted = sort(case.X[rows, j + 1])
                    push!(
                        cases, (
                            sweep = sweep_number, tree = k - 1, node, feature = j,
                            sorted, node_begin, begins, lengths, values,
                            grid = Int(sweep.config[9 + size(case.X, 2)]),
                        )
                    )
                end
            end
        end
        return cases
    end

    function kernel_strides(cases)
        out = Any[]
        for (case, c) in cases
            push!(
                out, object(
                    "name" => "$(case.name)_sweep_$(c.sweep)_tree_$(c.tree)_node_" *
                        "$(c.node)_feature_$(c.feature)",
                    "inputs" => object(
                        "sorted_values" => encode_value(c.sorted),
                        "cutpoint_grid_size" => encode_value(Int64(c.grid))
                    ),
                    "expected" => object(
                        "begins" => encode_value(c.begins .- Int64(c.node_begin)),
                        "lengths" => encode_value(c.lengths),
                        "values" => encode_value(c.values)
                    )
                )
            )
        end
        return fixture(
            "kernel", "stochtree-gfr-cutpoint-strides",
            "The candidate cutpoints of one numeric predictor in one node " *
                "(FeatureCutpointGrid::CalculateStridesNumeric): given the node's values in " *
                "increasing order and the cutpoint grid size, the zero-based start of every bin " *
                "relative to the node, its length, and its largest value.",
            "function" => "stochtree_cutpoint_strides", "cases" => out,
            "tolerances" => object("values" => EXACT)
        )
    end

    # ─── Step: one grow-from-root tree update ───────────────────────────────

    function node_records(case::GFRCase, first, last)
        nodes = [case.events[i].data for i in first:last if case.events[i].tag == GFR_NODE]
        column(k) = Float64[d[k] for d in nodes]
        integer(k) = Int64[Int64(d[k]) for d in nodes]
        nan_integer(k) = Int64[isnan(d[k]) ? -1 : Int64(d[k]) for d in nodes]
        decisions = object(
            "node" => encode_value(integer(1)), "depth" => encode_value(integer(2)),
            "outcome" => encode_value(integer(3)),
            "valid_cutpoints" => encode_value(nan_integer(4)),
            "feature" => encode_value(integer(8)), "cutpoint" => encode_value(integer(9)),
            "left_n" => encode_value(integer(11)), "node_begin" => encode_value(integer(12)),
            "node_end" => encode_value(integer(13))
        )
        quantities = object(
            "no_split_log_ml" => encode_value(column(5)),
            "prior_adjustment" => encode_value(column(6)),
            "largest_log_weight" => encode_value(column(7)),
            "split_value" => encode_value(column(10))
        )
        return (decisions, quantities, length(nodes))
    end

    const GFR_STEP_QUANTITIES = [
        "no_split_log_ml", "prior_adjustment", "largest_log_weight",
        "split_value",
    ]

    function step_object(case::GFRCase, sweep::Int, tree::Int)
        first, last, before, after = case.sweeps[sweep].updates[tree + 1]
        r = recorded(case.events, first:last)
        decisions, quantities, nvisits = node_records(case, first, last)
        push!(
            decisions, "visits" => encode_value(Int64(nvisits)),
            "math_consumed" => encode_value(Int64(length(r.math_kind)))
        )
        return object(
            "name" => "sweep_$(sweep)_tree_$(tree)",
            "note" => "Case $(case.name), grow-from-root sweep $sweep, tree $tree: $nvisits " *
                "node visits, $(length(after.tree.leaves)) leaves.",
            "state_before" => encode_state(state_of(before)),
            "variates" => encode_tape(step_tape(r)),
            "expected" => object(
                "state_after" => encode_state(state_of(after)),
                "variates_consumed" => length(r.kind), "decisions" => decisions,
                "quantities" => quantities
            )
        )
    end

    function step_gfr_updates(w::Writer, case::GFRCase, mode)
        chosen = Tuple{Int, Int}[]
        m = length(case.sweeps[1].updates)
        for s in 1:case.num_gfr, t in 0:(m - 1)
            if mode == "full" || (s == 1 && t == 0) || (s == case.num_gfr && t == m - 1)
                push!(chosen, (s, t))
            end
        end
        return fixture(
            "step", "stochtree-$(case.name)-gfr-tree-updates",
            "Single grow-from-root tree updates of case `$(case.name)`: the engine's state " *
                "before (the tree about to be discarded and the residual), the variates it " *
                "consumed and the values its log, pow and exp calls returned, a record of every " *
                "node it visited, and its state after.",
            "transition" => "stochtree_gfr_tree_update",
            "steps" => Any[step_object(case, s, t) for (s, t) in chosen],
            "tolerances" => object(
                STATE_TOLERANCES...,
                ("quantities.$name" => EXACT for name in GFR_STEP_QUANTITIES)...
            ),
            "extensions" => case_extension(w, case)
        )
    end

    # ─── Trajectories ───────────────────────────────────────────────────────

    function sweep_records(case::GFRCase)
        ns = length(case.sweeps)
        discrete = object(
            "gfr" => encode_value(Int64[s.gfr for s in case.sweeps]),
            "raw_uniforms" => encode_value(Int64[s.raw_uniforms for s in case.sweeps]),
            "num_leaves" => encode_value(
                Int64[
                    length(case.sweeps[s].trees[t].leaves)
                        for t in eachindex(case.sweeps[1].trees), s in 1:ns
                ]
            )
        )
        continuous = object(
            "sigma2" => encode_value([s.sigma2_after for s in case.sweeps]),
            "leaf_scale" => encode_value([s.tau_after for s in case.sweeps]),
            "sigma2_returned" => encode_value(case.sigma2_global),
            "leaf_scale_returned" => encode_value(case.sigma2_leaf)
        )
        hashes(gate) = object(
            "structure" => object(
                "definition" =>
                    "structure_words of test/reference/stochtree/fixture_layout.jl over the " *
                    "forest after the sweep's tree updates.",
                "gate" => "always",
                "sha256" => Any[value_sha256(structure_words(s.trees)) for s in case.sweeps]
            ),
            "tree_values" => object(
                "definition" =>
                    "value_words of the same file over the same forest.",
                "gate" => gate,
                "sha256" => Any[value_sha256(value_words(s.trees)) for s in case.sweeps]
            ),
            "residual" => object(
                "definition" => "The residual after the sweep's tree updates.",
                "gate" => gate, "sha256" => Any[value_sha256(s.residual) for s in case.sweeps]
            ),
            "forest_prediction" => object(
                "definition" =>
                    "The engine's running forest prediction after the sweep's tree updates.",
                "gate" => gate, "sha256" => Any[value_sha256(s.prediction) for s in case.sweeps]
            ),
            "y_hat_returned" => object(
                "definition" =>
                    "The column of y_hat_train that bart() returned for the sweep " *
                    "(keep_gfr = TRUE, so the grow-from-root sweeps come first).",
                "gate" => gate, "sha256" => Any[value_sha256(case.y_hat[:, s]) for s in 1:ns]
            )
        )
        return (;
            discrete, continuous, hashes,
            consumed = encode_value(Int64[s.variates_consumed for s in case.sweeps]),
        )
    end

    function initial_state(case::GFRCase)
        n = length(case.y)
        m = length(case.sweeps[1].trees)
        trees = [root_tree(j - 1, n, case.leaf_init) for j in 1:m]
        return state_of(
            trees, case.residual0, case.prediction0, case.sweeps[1].config[5],
            case.sweeps[1].config[6]
        )
    end

    function trajectory_tape(w::Writer, case::GFRCase)
        r = recorded(case.events, 6:length(case.events))
        records = sweep_records(case)
        tape = object(
            "length" => length(r.kind), "vocabulary" => Any[v for v in TAPE_VOCABULARY],
            "kind" => encode_value(r.kind),
            "value" => blob!(w, "blobs/$(case.name)-tape-value.f64le", r.value)
        )
        last = case.sweeps[end]
        final = state_of(
            last.trees, last.residual, last.prediction, last.sigma2_after,
            last.tau_after
        )
        return fixture(
            "trajectory", "stochtree-$(case.name)-gfr-tape",
            "A whole run of case `$(case.name)`: $(case.num_gfr) grow-from-root sweeps, then " *
                "MCMC sweeps from the last of them, replaying the variates the engine's sampler " *
                "consumed. Given the variates, the state involves arithmetic and square roots " *
                "only; log, pow and exp enter the discrete choices alone.",
            "transition" => "stochtree_gfr_then_mcmc", "n_sweeps" => length(case.sweeps),
            "initial_state" => encode_state(initial_state(case)), "variates" => tape,
            "sweeps" => object(
                "variates_consumed" => records.consumed,
                "discrete" => records.discrete, "continuous" => records.continuous,
                "hashes" => records.hashes("always")
            ),
            "checkpoints" => Any[
                object(
                    "after_sweep" => length(case.sweeps),
                    "state" => encode_state(final)
                ),
            ],
            "tolerances" => object(
                STATE_TOLERANCES...,
                ("sweeps.$name" => EXACT for name in keys(Dict(records.continuous)))...
            ),
            "extensions" => case_extension(w, case; with_response = true)
        )
    end

    const SEED_BUDGET = 1024

    function trajectory_seed(w::Writer, case::GFRCase)
        records = sweep_records(case)
        budget = object(
            "class" => "ulp_budget", "budget" => SEED_BUDGET,
            "basis" => "As for the MCMC seed trajectories (make-fixtures.jl): with the " *
                "generator reimplemented, a log call inside a variate transform can " *
                "differ from the engine's library by 1 ULP and the difference is " *
                "carried from sweep to sweep. On the generating platform with the " *
                "system library the hashes require identical bits instead."
        )
        empty_state = State(
            Dict("mean" => Forest("le_left", 1, Tree[], Dict{String, Any}())),
            nothing, nothing, nothing, nothing, Dict{String, Any}()
        )
        tape = encode_tape(Tape(TAPE_VOCABULARY, Int64[], Float64[], Dict{String, Any}()))
        return fixture(
            "trajectory", "stochtree-$(case.name)-gfr-seed",
            "A whole run of case `$(case.name)` from the engine's seed alone: " *
                "$(case.num_gfr) grow-from-root sweeps, then MCMC sweeps from the last of them.",
            "transition" => "stochtree_bart_gfr", "n_sweeps" => length(case.sweeps),
            "initial_state" => encode_state(empty_state), "variates" => tape,
            "sweeps" => object(
                "variates_consumed" => encode_value(zeros(Int64, length(case.sweeps))),
                "discrete" => vcat(records.discrete, ["variates_drawn" => records.consumed]),
                "continuous" => records.continuous,
                "hashes" => records.hashes("reference_platform")
            ),
            "checkpoints" => Any[],
            "tolerances" => object(
                (
                    "sweeps.$name" => budget
                        for name in keys(Dict(records.continuous))
                )...
            ),
            "extensions" => case_extension(w, case; with_response = true)
        )
    end

    # ─── The set ────────────────────────────────────────────────────────────

    function manifest(w::Writer, platform, cases)
        stock = [c.stock_identical for c in cases if c.stock_identical !== nothing]
        extension = object(
            "commit" => COMMIT,
            "source_archive" => "https://cran.r-project.org/src/contrib/stochtree_0.4.5.tar.gz",
            "source_archive_sha256" => platform["archive_sha256"],
            "instrumentation_patch" => "test/reference/stochtree/instrumentation.patch",
            "instrumentation_patch_sha256" => platform["patch_sha256"],
            "instrumentation_extra_patch" => "test/reference/stochtree/instrumentation-gfr.patch",
            "instrumentation_extra_patch_sha256" => platform["extra_patch_sha256"],
            "compile_lines" => parse(Int, platform["compile_lines"]),
            "compile_lines_without_fp_contract_off" =>
                parse(Int, platform["compile_lines_without_fp_contract_off"]),
            "r_version" => platform["r_version"],
            "reference_manifest_lenient" => platform["reference_manifest_lenient"] == "true",
            "mode" => platform["mode"],
            "cases" => Any[c.name for c in cases],
            "unpatched_engine_compared" => length(stock),
            "unpatched_engine_output_identical" => !isempty(stock) && all(stock)
        )
        return object(
            "format" => ParitySupport.FORMAT, "kind" => "manifest", "set_id" => SET_GFR,
            "synthetic" => false,
            "description" => "Golden fixtures from StochTree 0.4.5 (R package, instrumented " *
                "build with the grow-from-root patch): the grow-from-root sampler " *
                "of the Gaussian constant-leaf model and the MCMC chain started " *
                "from it. Mode: $(platform["mode"]).",
            "generated_at" => Dates.format(Dates.now(Dates.UTC), "yyyy-mm-ddTHH:MM:SSZ"),
            "engine" => object(
                "id" => "stochtree", "version" => "0.4.5",
                "component" => "stochtree-r (instrumented build)", "commit" => COMMIT
            ),
            "profile" => object("id" => "stochtree-0.4.5-gaussian-mcmc"),
            "reference_environment" => object(
                "manifest_sha256" => platform["reference_manifest_sha256"],
                "runner" => platform["runner"]
            ),
            "generator" => object(
                "script" => SCRIPT,
                "sha256" => bytes2hex(open(sha256, @__FILE__))
            ),
            "platform" => object(
                "os" => StochTreeFixtureLayout.platform_os(),
                "arch" => StochTreeFixtureLayout.platform_arch(),
                "libc" => StochTreeFixtureLayout.libm_description(),
                "compiler" => platform["compiler"], "fp_contract" => "off",
                "note" => platform["note"]
            ),
            "variate_source" => object(
                "kind" => "tape",
                "detail" => "Every uniform, standard normal and gamma variate the engine's " *
                    "sampler consumed, logged where the engine produced it; the seed " *
                    "trajectories carry the seed only."
            ),
            "fingerprints" => object(
                "model_fingerprint_sha256" => nothing,
                "transition_fingerprint_sha256" => nothing
            ),
            "tolerances" => object(),
            "files" => w.files,
            "extensions" => object(EXTENSION => extension)
        )
    end

    """
        generate(work_dir, out_dir, mode)

    Write the grow-from-root fixture set under `out_dir` from the engine runs in
    `work_dir/cases`. `mode` is `"compact"` or `"full"`.
    """
    function generate(work_dir::AbstractString, out_dir::AbstractString, mode::AbstractString)
        mode in ("compact", "full") || error("mode must be compact or full, got $mode")
        StochTreeFixtures.MODE[] = mode
        cases_dir = joinpath(work_dir, "cases")
        platform = read_platform(joinpath(cases_dir, "platform.txt"))
        platform["mode"] = mode
        names = ["gfr-small", "gfr-thinned", "gfr-moderate"]
        cases = [load_gfr_case(joinpath(cases_dir, name)) for name in names]
        stepped = [c for c in cases if has_steps(c)]

        w = Writer(joinpath(out_dir, SET_GFR))
        all_strides = [(case, c) for case in stepped for c in strides_cases(case)]
        if mode == "compact"
            # Every node too large for the grid (thinned), every node of one value
            # or one observation, and an even selection of the rest.
            special = [
                x for x in all_strides if length(x[2].sorted) > x[2].grid ||
                    length(x[2].lengths) == 1
            ]
            rest = [x for x in all_strides if !(x in special)]
            all_strides = vcat(special[1:min(end, 24)], StochTreeFixtures.thin(rest, 24))
        end
        document!(w, "kernel/cutpoint-strides.json", "kernel", kernel_strides(all_strides))
        for case in stepped
            document!(
                w, "step/$(case.name)-gfr-tree-updates.json", "step",
                step_gfr_updates(w, case, mode)
            )
        end
        document!(w, "trajectory/gfr-small-tape.json", "trajectory", trajectory_tape(w, cases[1]))
        for case in cases
            document!(w, "trajectory/$(case.name)-seed.json", "trajectory", trajectory_seed(w, case))
        end
        return StochTreeFixtures.finish(w, manifest(w, platform, cases))
    end

end # module

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 3 || error(
        "usage: julia make-gfr-fixtures.jl <work directory> <output directory> <compact|full>"
    )
    StochTreeGFRFixtures.generate(ARGS[1], ARGS[2], ARGS[3])
    println("wrote the StochTree grow-from-root fixture set to ", ARGS[2])
end
