# Turn the event streams of the instrumented StochTree 0.4.5 into golden
# parity fixtures in the format bart-parity-fixture/1
# (lab/wiki/specs/parity-fixture-format.md).
#
#   julia --project=test/reference/stochtree test/reference/stochtree/make-fixtures.jl \
#       <work directory> <output directory> <compact|full>
#
# The work directory is what generate-fixtures.sh prepared: `cases/` as
# make-cases.jl wrote it and the engine was then run on (per case, the
# inputs, `events.bin`, the event stream of the instrumented engine, and
# `instrumented/`, what `bart()` returned; `platform.txt` at the top), and
# `replicates/`, the engine's results for one case under other seeds. Two
# fixture sets are written:
#
#   <output>/stochtree-0.4.5-gaussian-mcmc/        kernel, step and trajectory
#       fixtures whose variates are the engine's own, replayed from a tape;
#   <output>/stochtree-0.4.5-gaussian-mcmc-seed/   trajectories that carry
#       only the engine's seed, for the reimplemented generator.
#
# `compact` selects a small subset for the repository; `full` keeps every
# tree update as a step and is uploaded as a CI artifact.
#
# This script transcribes. Every expected value is a number the engine wrote;
# nothing is computed here except bookkeeping (which events belong together,
# hashes, counts). It does not load BayesianAdditiveRegressionTrees, so the
# fixtures cannot depend on the code they are used to test.

module StochTreeFixtures

    isdefined(Main, :ParitySupport) ||
        Base.include(Main, joinpath(@__DIR__, "..", "..", "parity_support.jl"))
    isdefined(Main, :StochTreeFixtureLayout) ||
        Base.include(Main, joinpath(@__DIR__, "fixture_layout.jl"))

    using Main.ParitySupport: ParitySupport, State, Forest, Tree, Tape, object, to_json,
        encode_value, encode_blob, encode_state, encode_tape, value_sha256
    using Main.StochTreeFixtureLayout: StochTreeFixtureLayout, OUTCOMES, TAPE_VOCABULARY,
        RESIDUAL_CONVENTION, EXTENSION, SET_TAPE, SET_SEED, structure_words, value_words,
        to_fixture_tree
    using SHA
    using Dates

    const SCRIPT = "test/reference/stochtree/make-fixtures.jl"
    const COMMIT = "1c289728d3410b6c97f2991a9c8e3a4b6ae3325b"

    # Event tags of parity_log.h.
    const RAW_UNIFORM, UNIFORM, NORMAL, GAMMA, MATH, MATH_INNER = 1, 2, 3, 4, 5, 6
    const LOG_ML, POSTERIOR, LEAF_DRAW, SPLIT_POINT, SIGMA2, TAU, VAR_RANGE = 10, 11, 12, 13, 15, 16, 17
    const TREE_BEGIN, TREE_END, STEP, GROW, PRUNE = 20, 21, 22, 23, 24
    const TREE_STATE, RESIDUAL, SCALARS, SWEEP_BEGIN, SWEEP_END = 30, 31, 32, 33, 34
    const INIT_BEGIN, INIT_END, PREDICTION, TREE_PREDICTION = 35, 36, 37, 38

    struct Event
        tag::Int
        data::Vector{Float64}
    end

    function read_events(path::AbstractString)
        words = ltoh.(collect(reinterpret(Float64, read(path))))
        events = Event[]
        i = 1
        while i <= length(words)
            tag = Int(words[i])
            count = Int(words[i + 1])
            push!(events, Event(tag, words[(i + 2):(i + 1 + count)]))
            i += 2 + count
        end
        return events
    end

    read_doubles(path) = ltoh.(collect(reinterpret(Float64, read(path))))

    function read_config(path)
        config = Dict{String, String}()
        for line in eachline(path)
            (isempty(line) || startswith(line, "#")) && continue
            key, value = split(line, "="; limit = 2)
            config[key] = value
        end
        return config
    end

    # ─── Trees as the engine wrote them ────────────────────────────────────────

    struct TreeDump
        index::Int
        deleted::Vector{Int}
        parent::Vector{Int}
        left::Vector{Int}
        right::Vector{Int}
        split_feature::Vector{Int}
        threshold::Vector{Float64}
        leaf_value::Vector{Float64}
        node_begin::Vector{Int}
        node_length::Vector{Int}
        leaves::Vector{Int}
        leaf_parents::Vector{Int}
        deleted_stack::Vector{Int}
        indices::Vector{Int}
    end

    function parse_tree(data::Vector{Float64})
        index = Int(data[1])
        slots = Int(data[2])
        field(j) = [data[2 + 9 * (k - 1) + j] for k in 1:slots]
        position = 2 + 9 * slots + 1
        function list()
            n = Int(data[position])
            values = Int.(data[(position + 1):(position + n)])
            position += n + 1
            return values
        end
        leaves = list()
        leaf_parents = list()
        deleted_stack = list()
        indices = list()
        position == length(data) + 1 || error("tree dump has trailing words")
        return TreeDump(
            index, Int.(field(1)), Int.(field(2)), Int.(field(3)), Int.(field(4)),
            Int.(field(5)), field(6), field(7), Int.(field(8)), Int.(field(9)), leaves,
            leaf_parents, deleted_stack, indices
        )
    end

    function root_tree(index::Int, n::Int, leaf_value::Float64)
        return TreeDump(
            index, [0], [-1], [-1], [-1], [-1], [0.0], [leaf_value], [0], [n], [0],
            Int[], Int[], collect(0:(n - 1))
        )
    end

    # The engine stores a tree's prediction per observation; it must equal the
    # value of the leaf the observation is in, or a state built from the tree
    # alone would not be the engine's state.
    function check_tree_prediction(tree::TreeDump, prediction::Vector{Float64})
        for slot in tree.leaves
            range = (tree.node_begin[slot + 1] + 1):(tree.node_begin[slot + 1] + tree.node_length[slot + 1])
            for position in range
                i = tree.indices[position] + 1
                reinterpret(UInt64, prediction[i]) == reinterpret(UInt64, tree.leaf_value[slot + 1]) ||
                    error("the engine's stored tree prediction differs from its leaf value")
            end
        end
        return nothing
    end

    # ─── One case ────────────────────────────────────────────────────────────

    struct Snapshot
        residual::Vector{Float64}
        prediction::Vector{Float64}
        tree::TreeDump
        sigma2::Float64
        tau::Float64
    end

    struct Decision
        outcome::Int
        step::Int
        prob_grow::Float64
        node::Int
        depth::Int
        variable::Int
        left_n::Int
        right_n::Int
        accepted::Bool
        quantities::Vector{Pair{String, Float64}}
    end

    struct TreeUpdate
        sweep::Int
        tree::Int
        first::Int           # event range of the update itself
        last::Int
        before::Union{Nothing, Snapshot}
        after::Union{Nothing, Snapshot}
        decision::Decision
    end

    struct Sweep
        config::Vector{Float64}          # the SWEEP_BEGIN record
        updates::Vector{TreeUpdate}
        residual::Vector{Float64}        # after the trees, before the variances
        prediction::Vector{Float64}
        trees::Vector{TreeDump}
        sigma2_event::Union{Nothing, Vector{Float64}}
        tau_event::Union{Nothing, Vector{Float64}}
        variance_first::Int              # event range of the variance updates
        variance_last::Int
        variates_consumed::Int           # cumulative, after the variance updates
        raw_uniforms::Int
        sigma2_after::Float64
        tau_after::Float64
    end

    struct Case
        name::String
        note::String
        config::Dict{String, String}
        X::Matrix{Float64}
        y::Vector{Float64}
        scalars::Vector{Float64}         # what bart() returned
        sigma2_global::Vector{Float64}
        sigma2_leaf::Vector{Float64}
        y_hat::Matrix{Float64}
        events::Vector{Event}
        init_value::Float64
        resid::Vector{Float64}           # standardized response
        leaf_init::Float64
        residual0::Vector{Float64}       # after initialization
        prediction0::Vector{Float64}
        sweeps::Vector{Sweep}
        stock_identical::Union{Nothing, Bool}
    end

    nan_int(x) = isnan(x) ? -1 : Int(x)

    function decision_from(step::Vector{Float64}, move::Event)
        q = Pair{String, Float64}[]
        keep(name, x) = isnan(x) || push!(q, name => x)
        if move.tag == GROW
            d = move.data
            outcome = Int(d[1])
            keep("var_min", d[5])
            keep("var_max", d[6])
            keep("split_value", d[7])
            keep("split_log_ml", d[14])
            keep("no_split_log_ml", d[15])
            keep("log_mh", d[16])
            keep("log_u", d[17])
            return Decision(
                outcome, Int(step[1]), step[2], Int(d[2]), Int(d[3]), nan_int(d[4]),
                nan_int(d[8]), nan_int(d[9]), outcome == 5, q
            )
        end
        d = move.data
        accepted = d[15] == 1.0
        keep("split_log_ml", d[11])
        keep("no_split_log_ml", d[12])
        keep("log_mh", d[13])
        keep("log_u", d[14])
        return Decision(
            accepted ? 7 : 6, Int(step[1]), step[2], Int(d[1]), Int(d[2]), -1,
            Int(d[5]), Int(d[6]), accepted, q
        )
    end

    function load_case(dir::AbstractString)
        config = read_config(joinpath(dir, "case.txt"))
        note = chopprefix(readline(joinpath(dir, "case.txt")), "# ")
        n, p = parse(Int, config["n"]), parse(Int, config["p"])
        m, num_mcmc = parse(Int, config["num_trees"]), parse(Int, config["num_mcmc"])
        X = reshape(read_doubles(joinpath(dir, "X.f64le")), n, p)
        y = read_doubles(joinpath(dir, "y.f64le"))
        out = joinpath(dir, "instrumented")
        events = read_events(joinpath(dir, "events.bin"))

        # Initialization.
        at = findfirst(e -> e.tag == INIT_BEGIN, events)
        at == 1 || error("the event stream must start with the forest initialization")
        events[2].tag == RESIDUAL && events[3].tag == INIT_END && events[4].tag == RESIDUAL &&
            events[5].tag == PREDICTION || error("unexpected initialization records")
        init_value = events[1].data[1]
        Int(events[1].data[2]) == m || error("the engine reports a different number of trees")

        sweeps = Sweep[]
        variates = 0
        raw = 0
        i = 6
        while i <= length(events)
            events[i].tag == SWEEP_BEGIN || error("expected the start of a sweep at event $i")
            sweep_config = events[i].data
            sweep = length(sweeps) + 1
            i += 1
            updates = TreeUpdate[]
            for tree in 0:(m - 1)
                before = nothing
                if events[i].tag == TREE_BEGIN
                    Int(events[i].data[1]) == tree || error("tree update out of order")
                    before = snapshot(events, i + 1)
                    i += 6
                end
                first = i
                step = nothing
                move = nothing
                while events[i].tag != TREE_END && events[i].tag != SWEEP_END &&
                        !(move !== nothing && starts_next_update(events, i))
                    e = events[i]
                    e.tag == STEP && (step = e.data)
                    (e.tag == GROW || e.tag == PRUNE) && (move = e)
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
                (step === nothing || move === nothing) && error("a tree update has no decision")
                push!(
                    updates, TreeUpdate(
                        sweep, tree, first, last, before, after,
                        decision_from(step, move)
                    )
                )
            end
            events[i].tag == SWEEP_END || error("expected the end of sweep $sweep at event $i")
            residual = events[i + 1].data
            prediction = events[i + 2].data
            trees = [parse_tree(events[i + 2 + j].data) for j in 1:m]
            i += 3 + m
            variance_first = i
            sigma2_event = nothing
            tau_event = nothing
            while i <= length(events) && events[i].tag != SWEEP_BEGIN
                e = events[i]
                e.tag == SIGMA2 && (sigma2_event = e.data)
                e.tag == TAU && (tau_event = e.data)
                e.tag in (UNIFORM, NORMAL, GAMMA) && (variates += 1)
                e.tag == RAW_UNIFORM && (raw += 1)
                i += 1
            end
            sigma2_after = sigma2_event === nothing ? sweep_config[5] : sigma2_event[6]
            tau_after = tau_event === nothing ? sweep_config[6] : tau_event[7]
            push!(
                sweeps, Sweep(
                    sweep_config, updates, residual, prediction, trees, sigma2_event,
                    tau_event, variance_first, i - 1, variates, raw, sigma2_after, tau_after
                )
            )
        end
        length(sweeps) == num_mcmc || error("expected $num_mcmc sweeps, found $(length(sweeps))")

        stock = isfile(joinpath(dir, "stock-identical.txt")) ?
            strip(read(joinpath(dir, "stock-identical.txt"), String)) == "true" : nothing
        return Case(
            config["name"], String(note), config, X, y,
            read_doubles(joinpath(out, "scalars.f64le")),
            read_doubles(joinpath(out, "sigma2_global.f64le")),
            read_doubles(joinpath(out, "sigma2_leaf.f64le")),
            reshape(read_doubles(joinpath(out, "y_hat_train.f64le")), n, num_mcmc), events,
            init_value, events[2].data, events[3].data[1], events[4].data, events[5].data, sweeps,
            stock
        )
    end

    # Without per-tree dumps, an update ends where the next one's first uniform
    # is: the raw draw whose consumer-level record is followed by a STEP record.
    function starts_next_update(events, i)
        return events[i].tag == RAW_UNIFORM && i + 2 <= length(events) &&
            events[i + 1].tag == UNIFORM && events[i + 2].tag == STEP
    end

    function snapshot(events, i)
        events[i].tag == RESIDUAL && events[i + 1].tag == PREDICTION &&
            events[i + 2].tag == TREE_STATE && events[i + 3].tag == TREE_PREDICTION &&
            events[i + 4].tag == SCALARS || error("unexpected per-tree state records at event $i")
        tree = parse_tree(events[i + 2].data)
        check_tree_prediction(tree, events[i + 3].data[2:end])
        scalars = events[i + 4].data
        return Snapshot(events[i].data, events[i + 1].data, tree, scalars[1], scalars[2])
    end

    has_steps(case::Case) = case.sweeps[1].updates[1].before !== nothing

    # ─── Tapes ──────────────────────────────────────────────────────────────

    const TAPE_KIND = Dict(UNIFORM => 0, NORMAL => 1, GAMMA => 2)

    struct Recorded
        kind::Vector{Int64}
        value::Vector{Float64}
        math_kind::Vector{Int64}
        math_x::Vector{Float64}
        math_y::Vector{Float64}
        math_value::Vector{Float64}
    end

    # The variates the sampler consumed and the function values it asked for, in
    # an event range.
    function recorded(events, range)
        r = Recorded(Int64[], Float64[], Int64[], Float64[], Float64[], Float64[])
        for i in range
            e = events[i]
            if e.tag == UNIFORM || e.tag == NORMAL
                push!(r.kind, TAPE_KIND[e.tag])
                push!(r.value, e.data[1])
            elseif e.tag == GAMMA
                push!(r.kind, TAPE_KIND[GAMMA])
                push!(r.value, e.data[3])
            elseif e.tag == MATH
                push!(r.math_kind, Int64(e.data[1]))
                push!(r.math_x, e.data[2])
                push!(r.math_y, e.data[3])
                push!(r.math_value, e.data[4])
            end
        end
        return r
    end

    function step_tape(r::Recorded)
        return Tape(
            TAPE_VOCABULARY, r.kind, r.value, Dict{String, Any}(
                "math_kind" => r.math_kind,
                "math_x" => r.math_x, "math_y" => r.math_y, "math_value" => r.math_value
            )
        )
    end

    # ─── States ─────────────────────────────────────────────────────────────

    function state_of(
            trees::Vector{TreeDump}, residual, prediction, sigma2, tau;
            tree_index = nothing
        )
        payload = tree_index === nothing ? Dict{String, Any}() :
            Dict{String, Any}("tree_index" => Int64(tree_index))
        forest = Forest("le_left", 1, Tree[to_fixture_tree(t) for t in trees], payload)
        state_payload = Dict{String, Any}("leaf_scale" => tau)
        prediction === nothing || (state_payload["forest_prediction"] = prediction)
        return State(
            Dict("mean" => forest), residual, RESIDUAL_CONVENTION, "sigma2", sigma2,
            state_payload
        )
    end

    # The state of a single tree update holds the one tree and the residual. The
    # engine's running forest prediction is left out: the update does not read
    # it, and whole-run fixtures cover how it is maintained.
    state_of(s::Snapshot) =
        state_of([s.tree], s.residual, nothing, s.sigma2, s.tau; tree_index = s.tree.index)

    const EXACT = object("class" => "exact_bits")
    const ULP1 = object("class" => "ulp_1")

    const STATE_TOLERANCES = [
        "residuals" => EXACT, "noise" => EXACT,
        "payload.leaf_scale" => EXACT, "payload.forest_prediction" => EXACT,
        "forests.mean.split_value" => EXACT, "forests.mean.leaf_value" => EXACT,
    ]

    # ─── Writing a set ──────────────────────────────────────────────────────

    mutable struct Writer
        root::String
        files::Vector{Any}
        blobs::Set{String}
    end

    function Writer(root::AbstractString)
        isdir(root) && !isempty(readdir(root)) && error("$root exists and is not empty")
        mkpath(root)
        return Writer(String(root), Any[], Set{String}())
    end

    function entry(w::Writer, path, role)
        bytes = read(joinpath(w.root, split(path, '/')...))
        return object(
            "path" => path, "role" => role, "bytes" => length(bytes),
            "sha256" => bytes2hex(sha256(bytes))
        )
    end

    function blob!(w::Writer, path, a)
        value = encode_blob(w.root, path, a)
        if !(path in w.blobs)
            push!(w.blobs, path)
            push!(w.files, entry(w, path, "blob"))
        end
        return value
    end

    # Fixture files are written without indentation, one member per line. The
    # states are deeply nested and indentation would be a third of every file;
    # the manifest, which people read, keeps it.
    flat_json(document) = replace(to_json(document), r"\n +" => "\n")

    function document!(w::Writer, path, role, document)
        target = joinpath(w.root, split(path, '/')...)
        mkpath(dirname(target))
        write(target, flat_json(document))
        push!(w.files, entry(w, path, role))
        return path
    end

    function case_extension(w::Writer, case::Case; with_response = false)
        c = case.config
        first_sweep = case.sweeps[1].config
        p = Int(first_sweep[8])
        config = object(
            "num_trees" => encode_value(Int64(first_sweep[7])),
            "num_mcmc" => encode_value(Int64(length(case.sweeps))),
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
            "variable_weights" => encode_value(first_sweep[9:(8 + p)])
        )
        out = object(
            "case" => case.name, "note" => case.note, "config" => config,
            "X" => blob!(w, "blobs/$(case.name)-X.f64le", case.X)
        )
        with_response && push!(out, "y" => blob!(w, "blobs/$(case.name)-y.f64le", case.y))
        case.stock_identical === nothing || push!(
            out,
            "unpatched_engine_output_identical" => case.stock_identical
        )
        return object(EXTENSION => out)
    end

    fixture(kind, id, description, pairs...) = object(
        "format" => ParitySupport.FORMAT,
        "kind" => kind, "id" => id, "description" => description, pairs...
    )

    # "compact" or "full"; set by `generate`.
    const MODE = Ref("compact")
    compact() = MODE[] == "compact"

    # At most `limit` items, evenly spaced, in compact mode; four times as many
    # in full mode.
    function thin(items, limit)
        limit = compact() ? limit : 4 * limit
        return length(items) <= limit ? collect(items) :
            [items[1 + ((k - 1) * (length(items) - 1)) ÷ (limit - 1)] for k in 1:limit]
    end

    # ─── Kernel fixtures ────────────────────────────────────────────────────

    function kernel_calibration(cases)
        list = Any[]
        for case in cases
            push!(
                list, object(
                    "name" => case.name,
                    "inputs" => object(
                        "y" => encode_value(case.y),
                        "num_trees" => encode_value(parse(Int64, case.config["num_trees"])),
                        "standardize" => encode_value(case.config["standardize"] == "true"),
                        "sigma2_leaf_shape" => encode_value(case.scalars[7])
                    ),
                    "expected" => object(
                        "outcome_mean" => encode_value(case.scalars[1]),
                        "outcome_scale" => encode_value(case.scalars[2]),
                        "resid" => encode_value(case.resid),
                        "init_value" => encode_value(case.init_value),
                        "sigma2_init" => encode_value(case.scalars[3]),
                        "sigma2_leaf_init" => encode_value(case.scalars[4]),
                        "b_leaf" => encode_value(case.scalars[8])
                    )
                )
            )
        end
        return fixture(
            "kernel", "stochtree-calibration",
            "Response scaling and prior calibration of bart() for a continuous outcome: what " *
                "the engine returned in model_params, and the standardized response and its mean " *
                "as the engine held them when it initialized the forest. Arithmetic and one " *
                "square root.",
            "function" => "stochtree_calibrate", "cases" => list,
            "tolerances" => object(
                (
                    name => EXACT for name in (
                            "outcome_mean", "outcome_scale",
                            "resid", "init_value", "sigma2_init", "sigma2_leaf_init", "b_leaf",
                        )
                )...
            )
        )
    end

    function kernel_initial_state(cases)
        list = Any[]
        for case in cases
            push!(
                list, object(
                    "name" => case.name,
                    "inputs" => object(
                        "resid" => encode_value(case.resid),
                        "init_value" => encode_value(case.init_value),
                        "num_trees" => encode_value(parse(Int64, case.config["num_trees"]))
                    ),
                    "expected" => object(
                        "leaf_value" => encode_value(case.leaf_init),
                        "residual" => encode_value(case.residual0),
                        "forest_prediction" => encode_value(case.prediction0)
                    )
                )
            )
        end
        return fixture(
            "kernel", "stochtree-initial-state",
            "The engine's initialization of the forest: the root value of every tree, the " *
                "residual after its adjustment for the starting forest, and the tracker's " *
                "prediction. Additions and one division.",
            "function" => "stochtree_initial_state", "cases" => list,
            "tolerances" => object(
                "leaf_value" => EXACT, "residual" => EXACT,
                "forest_prediction" => EXACT
            )
        )
    end

    function kernel_uniform(case)
        raws = [e.data for e in case.events if e.tag == RAW_UNIFORM]
        list = Any[
            object(
                "name" => "draw_$(k)",
                "inputs" => object(
                    "high" => encode_value(Int64(d[1])),
                    "low" => encode_value(Int64(d[2]))
                ),
                "expected" => object("value" => encode_value(d[3]))
            )
                for (k, d) in enumerate(raws[1:min(end, 24)])
        ]
        return fixture(
            "kernel", "stochtree-uniform53",
            "The engine's 53-bit uniform from the top 27 bits of one generator output and the " *
                "top 26 of the next: the first draws of case `$(case.name)`.",
            "function" => "stochtree_uniform53", "cases" => list,
            "tolerances" => object("value" => EXACT)
        )
    end

    # Normal and gamma variates with the uniforms and function values that went
    # into each.
    function transforms(case)
        normals = Any[]
        gammas = Any[]
        uniforms = Float64[]
        kind = Int64[]
        x = Float64[]
        y = Float64[]
        value = Float64[]
        clear() = (empty!(uniforms); empty!(kind); empty!(x); empty!(y); empty!(value))
        events = case.events
        for (i, e) in enumerate(events)
            if e.tag == RAW_UNIFORM
                push!(uniforms, e.data[3])
            elseif e.tag == MATH_INNER
                push!(kind, Int64(e.data[1]))
                push!(x, e.data[2])
                push!(y, e.data[3])
                push!(value, e.data[4])
            else
                math = (copy(kind), copy(x), copy(y), copy(value))
                if e.tag == NORMAL && e.data[2] == 0.0
                    # The partner of a fresh variate is the next normal record,
                    # if that one came from the cache.
                    j = findnext(f -> f.tag == NORMAL || f.tag == SWEEP_BEGIN, events, i + 1)
                    second = (j !== nothing && events[j].tag == NORMAL && events[j].data[2] == 1.0) ?
                        events[j].data[1] : nothing
                    second === nothing || push!(normals, (copy(uniforms), math, e.data[1], second))
                elseif e.tag == GAMMA
                    push!(gammas, (copy(uniforms), math, e.data[1], e.data[2], e.data[3]))
                end
                clear()
            end
        end
        return normals, gammas
    end

    math_inputs(math) = (
        "math_kind" => encode_value(math[1]), "math_x" => encode_value(math[2]),
        "math_y" => encode_value(math[3]), "math_value" => encode_value(math[4]),
    )

    function kernel_polar(case, normals)
        list = Any[
            object(
                "name" => "pair_$(k)",
                "inputs" => object("uniforms" => encode_value(u), math_inputs(math)...),
                "expected" => object("first" => encode_value(a), "second" => encode_value(b))
            )
                for (k, (u, math, a, b)) in enumerate(thin(normals, 8))
        ]
        return fixture(
            "kernel", "stochtree-polar-normal",
            "Pairs of standard normal variates from Marsaglia's polar method as the engine " *
                "made them in case `$(case.name)`: the 53-bit uniforms each pair consumed, " *
                "rejected points included, and the value its one log call returned. With that " *
                "value supplied, the rest is arithmetic and a square root.",
            "function" => "stochtree_polar_pair", "cases" => list,
            "tolerances" => object("first" => EXACT, "second" => EXACT)
        )
    end

    function kernel_gamma(cases_gammas)
        list = Any[]
        for (case, gammas) in cases_gammas
            for (k, (u, math, shape, scale, value)) in enumerate(thin(gammas, 4))
                push!(
                    list, object(
                        "name" => "$(case.name)_$(k)",
                        "inputs" => object(
                            "shape" => encode_value(shape),
                            "scale" => encode_value(scale), "uniforms" => encode_value(u),
                            math_inputs(math)...
                        ),
                        "expected" => object("value" => encode_value(value))
                    )
                )
            end
        end
        return fixture(
            "kernel", "stochtree-gamma",
            "Gamma variates as the engine drew them for its two variance updates: shape, " *
                "scale, the 53-bit uniforms consumed and the values its log calls returned. " *
                "Every shape here is above 1 (Marsaglia-Tsang); the engine's paths for shape 1 " *
                "and below are not reached by this model.",
            "function" => "stochtree_gamma", "cases" => list,
            "tolerances" => object("value" => EXACT)
        )
    end

    function kernel_libm(cases)
        logs = Dict{UInt64, Float64}()
        pows = Dict{Tuple{UInt64, UInt64}, Float64}()
        log_order = Float64[]
        pow_order = Tuple{Float64, Float64}[]
        for case in cases, e in case.events
            (e.tag == MATH || e.tag == MATH_INNER) || continue
            if e.data[1] == 0.0
                key = reinterpret(UInt64, e.data[2])
                haskey(logs, key) || push!(log_order, e.data[2])
                logs[key] = e.data[4]
            else
                key = (reinterpret(UInt64, e.data[2]), reinterpret(UInt64, e.data[3]))
                haskey(pows, key) || push!(pow_order, (e.data[2], e.data[3]))
                pows[key] = e.data[4]
            end
        end
        log_cases = Any[
            object(
                "name" => "log_$(k)", "inputs" => object("x" => encode_value(x)),
                "expected" => object("value" => encode_value(logs[reinterpret(UInt64, x)]))
            )
                for (k, x) in enumerate(thin(log_order, 60))
        ]
        pow_cases = Any[
            object(
                "name" => "pow_$(k)",
                "inputs" => object("x" => encode_value(x), "y" => encode_value(y)),
                "expected" => object(
                    "value" => encode_value(
                        pows[(reinterpret(UInt64, x), reinterpret(UInt64, y))]
                    )
                )
            )
                for (k, (x, y)) in enumerate(thin(pow_order, 20))
        ]
        note = "One call of the C library the engine was built against, with its argument " *
            "and result. This is the only kind of quantity in the set that depends on the " *
            "mathematics library: a different correct library may return the neighbouring " *
            "double."
        return (
            fixture(
                "kernel", "stochtree-libm-log", "std::log. " * note,
                "function" => "libm_log", "cases" => log_cases,
                "tolerances" => object("value" => ULP1)
            ),
            fixture(
                "kernel", "stochtree-libm-pow", "std::pow. " * note,
                "function" => "libm_pow", "cases" => pow_cases,
                "tolerances" => object("value" => ULP1)
            ),
        )
    end

    function kernel_log_marginal(cases)
        found = Any[]
        for case in cases
            events = case.events
            for (i, e) in enumerate(events)
                e.tag == LOG_ML || continue
                tau, sum_w, sum_yw, sigma2, value = e.data
                # The argument of the one log call is arithmetic on the inputs.
                x = 1 + tau * (sum_w / sigma2)
                j = findprev(
                    f -> f.tag == MATH && f.data[1] == 0.0 &&
                        reinterpret(UInt64, f.data[2]) == reinterpret(UInt64, x),
                    events, i
                )
                (j === nothing || i - j > 8) &&
                    error("no log call with the expected argument precedes a marginal likelihood")
                push!(found, (case.name, e.data, events[j].data[2], events[j].data[4]))
            end
        end
        list = Any[
            object(
                "name" => "$(name)_$(k)",
                "inputs" => object(
                    "tau" => encode_value(d[1]), "sum_w" => encode_value(d[2]),
                    "sum_yw" => encode_value(d[3]), "sigma2" => encode_value(d[4]),
                    "math_kind" => encode_value(Int64[0]), "math_x" => encode_value([x]),
                    "math_y" => encode_value([0.0]), "math_value" => encode_value([lx])
                ),
                "expected" => object("value" => encode_value(d[5]))
            )
                for (k, (name, d, x, lx)) in enumerate(thin(found, 12))
        ]
        return fixture(
            "kernel", "stochtree-log-marginal",
            "The engine's log marginal likelihood of a node (the term of a split or of no " *
                "split) with its sufficient statistics, the leaf scale, the error variance and " *
                "the value its one log call returned.",
            "function" => "stochtree_log_marginal", "cases" => list,
            "tolerances" => object("value" => EXACT)
        )
    end

    function kernel_leaf_draw(cases)
        found = Any[]
        for case in cases
            events = case.events
            for (i, e) in enumerate(events)
                e.tag == POSTERIOR || continue
                draw = events[i + 1]
                draw.tag == LEAF_DRAW || error("a posterior record has no draw after it")
                j = findprev(f -> f.tag == NORMAL, events, i)
                push!(found, (case.name, e.data, events[j].data[1], draw.data[4]))
            end
        end
        list = Any[
            object(
                "name" => "$(name)_$(k)",
                "inputs" => object(
                    "tau" => encode_value(d[1]), "sum_w" => encode_value(d[2]),
                    "sum_yw" => encode_value(d[3]), "sigma2" => encode_value(d[4]),
                    "n" => encode_value(Int64(d[7])), "z" => encode_value(z)
                ),
                "expected" => object(
                    "mean" => encode_value(d[5]), "variance" => encode_value(d[6]),
                    "value" => encode_value(mu)
                )
            )
                for (k, (name, d, z, mu)) in enumerate(thin(found, 12))
        ]
        return fixture(
            "kernel", "stochtree-leaf-draw",
            "Conditional mean and variance of a leaf value and the value drawn from the " *
                "standard normal variate `z`. Arithmetic and one square root.",
            "function" => "stochtree_leaf_draw", "cases" => list,
            "tolerances" => object("mean" => EXACT, "variance" => EXACT, "value" => EXACT)
        )
    end

    function kernel_split(cases)
        ranges = Any[]
        points = Any[]
        for case in cases
            events = case.events
            for (i, e) in enumerate(events)
                if e.tag == VAR_RANGE
                    push!(ranges, (case.name, e.data[4:end], e.data[1], e.data[2]))
                elseif e.tag == SPLIT_POINT
                    j = findprev(f -> f.tag == UNIFORM, events, i)
                    push!(points, (case.name, events[j].data[1], e.data[1], e.data[2], e.data[3]))
                end
            end
        end
        # Keep the aborted proposals: they show the defect of the range.
        aborted = [r for r in ranges if r[4] <= r[3]]
        kept = vcat(thin(aborted, 6), thin([r for r in ranges if r[4] > r[3]], 14))
        range_cases = Any[
            object(
                "name" => "$(name)_$(k)",
                "inputs" => object("values" => encode_value(values)),
                "expected" => object("var_min" => encode_value(lo), "var_max" => encode_value(hi))
            )
                for (k, (name, values, lo, hi)) in enumerate(kept)
        ]
        point_cases = Any[
            object(
                "name" => "$(name)_$(k)",
                "inputs" => object(
                    "u" => encode_value(u), "var_min" => encode_value(lo),
                    "var_max" => encode_value(hi)
                ),
                "expected" => object("value" => encode_value(value))
            )
                for (k, (name, u, lo, hi, value)) in enumerate(thin(points, 16))
        ]
        return (
            fixture(
                "kernel", "stochtree-split-range",
                "The interval the engine draws a threshold from: the values of the split " *
                    "variable in the leaf, in the order the engine visits them, and the two ends " *
                    "it computed. The upper end is not always the maximum; an interval with " *
                    "var_max <= var_min aborts the proposal.",
                "function" => "stochtree_split_range", "cases" => range_cases,
                "tolerances" => object("var_min" => EXACT, "var_max" => EXACT)
            ),
            fixture(
                "kernel", "stochtree-split-point",
                "The threshold made of a uniform and the interval: one multiplication, one " *
                    "subtraction, one addition.",
                "function" => "stochtree_split_point", "cases" => point_cases,
                "tolerances" => object("value" => EXACT)
            ),
        )
    end

    function kernel_alias(cases)
        found = Any[]
        for case in cases
            has_steps(case) || continue
            events = case.events
            for sweep in case.sweeps, update in sweep.updates
                uniforms = [
                    events[i].data[1] for i in update.first:update.last
                        if events[i].tag == UNIFORM
                ]
                d = update.decision
                push!(
                    found, (
                        "$(case.name)_step", [d.prob_grow, 1.0 - d.prob_grow], uniforms[1],
                        d.step,
                    )
                )
                before = update.before.tree
                if d.step == 0
                    k = length(before.leaves)
                    push!(
                        found, (
                            "$(case.name)_leaf", fill(1.0 / k, k), uniforms[2],
                            findfirst(==(d.node), before.leaves) - 1,
                        )
                    )
                    d.variable >= 0 && push!(
                        found, (
                            "$(case.name)_variable",
                            sweep.config[9:end], uniforms[3], d.variable,
                        )
                    )
                else
                    k = length(before.leaf_parents)
                    push!(
                        found, (
                            "$(case.name)_leaf_parent", fill(1.0 / k, k), uniforms[2],
                            findfirst(==(d.node), before.leaf_parents) - 1,
                        )
                    )
                end
            end
        end
        # One of every distinct weight vector first, then a thinned remainder.
        seen = Set{Vector{Float64}}()
        distinct = Any[]
        for item in found
            item[2] in seen && continue
            push!(seen, item[2])
            push!(distinct, item)
        end
        kept = vcat(distinct, thin(found, 16))
        list = Any[
            object(
                "name" => "$(name)_$(k)",
                "inputs" => object("weights" => encode_value(weights), "u" => encode_value(u)),
                "expected" => object("index" => encode_value(Int64(index)))
            )
                for (k, (name, weights, u, index)) in enumerate(kept)
        ]
        return fixture(
            "kernel", "stochtree-alias-draw",
            "Discrete draws by the engine's alias method: the weights it built the table " *
                "from, the uniform it drew, and the zero-based index it returned (grow or prune; " *
                "the position of the chosen leaf or leaf parent in the engine's list; the split " *
                "variable).",
            "function" => "stochtree_alias_draw", "cases" => list
        )
    end

    function kernel_variances(cases)
        globals = Any[]
        leaves = Any[]
        for case in cases
            for (k, sweep) in enumerate(case.sweeps)
                if sweep.sigma2_event !== nothing
                    d = sweep.sigma2_event
                    gamma = gamma_before(case.events, sweep, SIGMA2)
                    push!(globals, ("$(case.name)_sweep_$(k)", sweep.residual, d, gamma))
                end
                if sweep.tau_event !== nothing
                    d = sweep.tau_event
                    gamma = gamma_before(case.events, sweep, TAU)
                    values = Float64[]
                    counts = Int64[]
                    for t in sweep.trees
                        append!(values, [t.leaf_value[slot + 1] for slot in t.leaves])
                        push!(counts, length(t.leaves))
                    end
                    push!(leaves, ("$(case.name)_sweep_$(k)", values, counts, d, gamma))
                end
            end
        end
        global_cases = Any[
            object(
                "name" => name,
                "inputs" => object(
                    "residual" => encode_value(residual), "a" => encode_value(d[1]),
                    "b" => encode_value(d[2]), "gamma" => encode_value(gamma[3])
                ),
                "expected" => object(
                    "shape" => encode_value(d[4]), "scale" => encode_value(d[5]),
                    "gamma_scale" => encode_value(gamma[2]),
                    "value" => encode_value(d[6])
                )
            )
                for (name, residual, d, gamma) in thin(globals, 4)
        ]
        leaf_cases = Any[
            object(
                "name" => name,
                "inputs" => object(
                    "leaf_values" => encode_value(values),
                    "leaves_per_tree" => encode_value(counts), "a" => encode_value(d[1]),
                    "b" => encode_value(d[2]), "gamma" => encode_value(gamma[3])
                ),
                "expected" => object(
                    "num_leaves" => encode_value(Int64(d[3])),
                    "sum_squares" => encode_value(d[4]), "shape" => encode_value(d[5]),
                    "scale" => encode_value(d[6]), "gamma_scale" => encode_value(gamma[2]),
                    "value" => encode_value(d[7])
                )
            )
                for (name, values, counts, d, gamma) in thin(leaves, 4)
        ]
        return (
            fixture(
                "kernel", "stochtree-global-variance",
                "The inverse-gamma conditional of the error variance: the residual, the prior " *
                    "shape and scale, the shape and scale the engine computed, and the variance " *
                    "it made of its gamma variate. Arithmetic only.",
                "function" => "stochtree_global_variance", "cases" => global_cases,
                "tolerances" => object(
                    "shape" => EXACT, "scale" => EXACT, "gamma_scale" => EXACT,
                    "value" => EXACT
                )
            ),
            fixture(
                "kernel", "stochtree-leaf-scale",
                "The inverse-gamma conditional of the leaf scale: every tree's leaf values in " *
                    "the order of its leaf list, the prior shape and scale, what the engine " *
                    "computed, and the scale it made of its gamma variate. Arithmetic only.",
                "function" => "stochtree_leaf_scale", "cases" => leaf_cases,
                "tolerances" => object(
                    "sum_squares" => EXACT, "shape" => EXACT, "scale" => EXACT,
                    "gamma_scale" => EXACT, "value" => EXACT
                )
            ),
        )
    end

    # The gamma record of a variance update (shape, scale, value) is the last one
    # before the update's own record. Its scale is the one the engine passed to
    # its gamma sampler, the reciprocal of the inverse-gamma scale.
    function gamma_before(events, sweep::Sweep, tag)
        i = findfirst(k -> events[k].tag == tag, sweep.variance_first:sweep.variance_last)
        j = findprev(e -> e.tag == GAMMA, events, sweep.variance_first + i - 1)
        return events[j].data
    end

    # ─── Step fixtures ──────────────────────────────────────────────────────

    function step_object(case::Case, update::TreeUpdate, name)
        r = recorded(case.events, update.first:update.last)
        d = update.decision
        decisions = object(
            "step" => encode_value(d.step == 0 ? "grow" : "prune"),
            "outcome" => encode_value(OUTCOMES[d.outcome]), "node" => encode_value(Int64(d.node)),
            "depth" => encode_value(Int64(d.depth)), "variable" => encode_value(Int64(d.variable)),
            "left_n" => encode_value(Int64(d.left_n)), "right_n" => encode_value(Int64(d.right_n)),
            "accepted" => encode_value(d.accepted),
            "math_consumed" => encode_value(Int64(length(r.math_kind)))
        )
        quantities = object(
            "prob_grow" => encode_value(d.prob_grow),
            (name => encode_value(value) for (name, value) in d.quantities)...
        )
        return object(
            "name" => name,
            "note" => "Case $(case.name), sweep $(update.sweep), tree $(update.tree).",
            "state_before" => encode_state(state_of(update.before)),
            "variates" => encode_tape(step_tape(r)),
            "expected" => object(
                "state_after" => encode_state(state_of(update.after)),
                "variates_consumed" => length(r.kind), "decisions" => decisions,
                "quantities" => quantities
            )
        )
    end

    function select_updates(case::Case, mode)
        updates = [u for sweep in case.sweeps for u in sweep.updates]
        mode == "full" && return updates
        # The last update with each outcome, because by then the trees are
        # larger and node slots have been reused. The case with the fewest
        # observations shows every outcome; the others add the ones that are
        # specific to them and the accepted moves.
        wanted = case.name == "shallow" ? collect(eachindex(OUTCOMES)) :
            case.name == "signed" ? [2, 5, 7] : [4, 5, 7]
        chosen = TreeUpdate[]
        for outcome in wanted
            matching = [u for u in updates if u.decision.outcome == outcome]
            isempty(matching) || push!(chosen, matching[end])
        end
        return sort!(chosen; by = u -> (u.sweep, u.tree))
    end

    const STEP_QUANTITIES = [
        "prob_grow", "var_min", "var_max", "split_value", "split_log_ml",
        "no_split_log_ml", "log_mh", "log_u",
    ]

    function step_tree_updates(w::Writer, case::Case, mode)
        steps = Any[
            step_object(
                case, u,
                "sweep_$(u.sweep)_tree_$(u.tree)_$(OUTCOMES[u.decision.outcome])"
            )
                for u in select_updates(case, mode)
        ]
        return fixture(
            "step", "stochtree-$(case.name)-tree-updates",
            "Single tree updates of case `$(case.name)`: the engine's state before, the " *
                "variates it consumed and the values its log and pow calls returned, its " *
                "decision, and its state after. The state holds the one tree being updated; the " *
                "other trees enter only through the residual.",
            "transition" => "stochtree_tree_update", "steps" => steps,
            "tolerances" => object(
                STATE_TOLERANCES...,
                ("quantities.$name" => EXACT for name in STEP_QUANTITIES)...
            ),
            "extensions" => case_extension(w, case)
        )
    end

    function step_variances(w::Writer, case::Case, mode)
        n = length(case.sweeps)
        chosen = mode == "full" ? collect(1:n) : [n]
        steps = Any[]
        for k in chosen
            sweep = case.sweeps[k]
            (sweep.sigma2_event === nothing && sweep.tau_event === nothing) && continue
            r = recorded(case.events, sweep.variance_first:sweep.variance_last)
            before = state_of(
                sweep.trees, sweep.residual, sweep.prediction, sweep.config[5],
                sweep.config[6]
            )
            after = state_of(
                sweep.trees, sweep.residual, sweep.prediction, sweep.sigma2_after,
                sweep.tau_after
            )
            quantities = Pair{String, Any}[]
            if sweep.sigma2_event !== nothing
                push!(
                    quantities, "sigma2_shape" => encode_value(sweep.sigma2_event[4]),
                    "sigma2_scale" => encode_value(sweep.sigma2_event[5])
                )
            end
            if sweep.tau_event !== nothing
                push!(
                    quantities, "leaf_scale_shape" => encode_value(sweep.tau_event[5]),
                    "leaf_scale_scale" => encode_value(sweep.tau_event[6])
                )
            end
            push!(
                steps, object(
                    "name" => "sweep_$(k)",
                    "note" => "Case $(case.name), after the trees of sweep $k.",
                    "state_before" => encode_state(before), "variates" => encode_tape(step_tape(r)),
                    "expected" => object(
                        "state_after" => encode_state(after),
                        "variates_consumed" => length(r.kind), "decisions" => object(),
                        "quantities" => quantities
                    )
                )
            )
        end
        return fixture(
            "step", "stochtree-$(case.name)-variance-updates",
            "The two variance updates at the end of a sweep of case `$(case.name)`: the whole " *
                "forest and the residual before, the two gamma variates, the shapes and scales " *
                "of the two inverse-gamma conditionals, and the variances after.",
            "transition" => "stochtree_variance_updates", "steps" => steps,
            "tolerances" => object(
                STATE_TOLERANCES..., (
                    "quantities.$name" => EXACT
                        for name in (
                            "sigma2_shape", "sigma2_scale", "leaf_scale_shape",
                            "leaf_scale_scale",
                        )
                )...
            ),
            "extensions" => case_extension(w, case)
        )
    end

    # ─── Trajectory fixtures ────────────────────────────────────────────────

    function sweep_records(case::Case)
        m = length(case.sweeps[1].updates)
        ns = length(case.sweeps)
        scale = case.scalars[2]
        grid(f) = Int64[f(case.sweeps[s].updates[t].decision) for t in 1:m, s in 1:ns]
        discrete = object(
            "outcome" => encode_value(grid(d -> d.outcome)),
            "raw_uniforms" => encode_value(Int64[s.raw_uniforms for s in case.sweeps])
        )
        continuous = object(
            "sigma2" => encode_value([s.sigma2_after for s in case.sweeps]),
            "leaf_scale" => encode_value([s.tau_after for s in case.sweeps])
        )
        if !compact()
            push!(
                discrete, "node" => encode_value(grid(d -> d.node)),
                "variable" => encode_value(grid(d -> d.variable)),
                "left_n" => encode_value(grid(d -> d.left_n)),
                "right_n" => encode_value(grid(d -> d.right_n)),
                "num_leaves" => encode_value(
                    Int64[
                        length(case.sweeps[s].trees[t].leaves)
                            for t in 1:m, s in 1:ns
                    ]
                )
            )
            isempty(case.sigma2_global) || push!(
                continuous,
                "sigma2_returned" => encode_value(case.sigma2_global)
            )
            isempty(case.sigma2_leaf) || push!(
                continuous,
                "leaf_scale_returned" => encode_value(case.sigma2_leaf)
            )
        end
        # The compact sets keep three of the five hashes: the shape of the
        # forest, the residual, and the fitted values the engine returned.
        hashes(gate) = filter!(
            pair -> !compact() ||
                pair.first in ("structure", "residual", "y_hat_returned"),
            all_hashes(gate)
        )
        all_hashes(gate) = object(
            "structure" => object(
                "definition" =>
                    "structure_words of test/reference/stochtree/fixture_layout.jl over the " *
                    "forest after the sweep's tree updates: slot tables, leaf lists, free-slot " *
                    "stacks and observation order of every tree, as 64-bit integers.",
                "gate" => "always",
                "sha256" => Any[value_sha256(structure_words(s.trees)) for s in case.sweeps]
            ),
            "tree_values" => object(
                "definition" =>
                    "value_words of the same file: threshold and leaf value of every slot of " *
                    "every tree after the sweep's tree updates.",
                "gate" => gate,
                "sha256" => Any[value_sha256(value_words(s.trees)) for s in case.sweeps]
            ),
            "residual" => object(
                "definition" =>
                    "The residual after the sweep's tree updates.",
                "gate" => gate, "sha256" => Any[value_sha256(s.residual) for s in case.sweeps]
            ),
            "forest_prediction" => object(
                "definition" =>
                    "The engine's running forest prediction after the sweep's tree updates, " *
                    "on the standardized scale.",
                "gate" => gate, "sha256" => Any[value_sha256(s.prediction) for s in case.sweeps]
            ),
            "y_hat_returned" => object(
                "definition" =>
                    "The column of y_hat_train that bart() returned for the sweep.",
                "gate" => gate,
                "sha256" => Any[value_sha256(case.y_hat[:, s]) for s in 1:ns]
            )
        )
        return (;
            discrete, continuous, hashes,
            consumed = encode_value(Int64[s.variates_consumed for s in case.sweeps]),
        )
    end

    function initial_state(case::Case)
        n = length(case.y)
        m = length(case.sweeps[1].updates)
        trees = [root_tree(j - 1, n, case.leaf_init) for j in 1:m]
        return state_of(
            trees, case.residual0, case.prediction0, case.sweeps[1].config[5],
            case.sweeps[1].config[6]
        )
    end

    function final_state(case::Case)
        last = case.sweeps[end]
        return state_of(
            last.trees, last.residual, last.prediction, last.sigma2_after,
            last.tau_after
        )
    end

    function trajectory_tape(w::Writer, case::Case)
        r = recorded(case.events, 6:length(case.events))
        records = sweep_records(case)
        tape = object(
            "length" => length(r.kind), "vocabulary" => Any[v for v in TAPE_VOCABULARY],
            "kind" => encode_value(r.kind),
            "value" => blob!(w, "blobs/$(case.name)-tape-value.f64le", r.value)
        )
        continuous_names = [name for (name, _) in records.continuous]
        # Small forests get a full final state; a large one is covered by hashes.
        checkpoints = length(case.sweeps[1].updates) <= 8 ?
            Any[
                object(
                    "after_sweep" => length(case.sweeps),
                    "state" => encode_state(final_state(case))
                ),
            ] : Any[]
        return fixture(
            "trajectory", "stochtree-$(case.name)-tape",
            "A whole run of case `$(case.name)` from the engine's starting state, replaying " *
                "the variates the engine's sampler consumed: uniforms, standard normal variates " *
                "and gamma variates, in order. With the variates given, the state involves " *
                "arithmetic and square roots only, so every float is declared exact; log and pow " *
                "enter the accept or reject decisions alone.",
            "transition" => "stochtree_sweep", "n_sweeps" => length(case.sweeps),
            "initial_state" => encode_state(initial_state(case)), "variates" => tape,
            "sweeps" => object(
                "variates_consumed" => records.consumed,
                "discrete" => records.discrete, "continuous" => records.continuous,
                "hashes" => records.hashes("always")
            ),
            "checkpoints" => checkpoints,
            "tolerances" => object(
                STATE_TOLERANCES...,
                ("sweeps.$name" => EXACT for name in continuous_names)...
            ),
            "extensions" => case_extension(w, case; with_response = true)
        )
    end

    const SEED_BUDGET = 1024

    function trajectory_seed(w::Writer, case::Case)
        records = sweep_records(case)
        continuous_names = [name for (name, _) in records.continuous]
        budget = object(
            "class" => "ulp_budget", "budget" => SEED_BUDGET,
            "basis" => "With the generator reimplemented, normal and gamma variates are " *
                "computed by this port, and their log calls can differ from the " *
                "engine's library by 1 ULP. Such a difference enters a leaf value, " *
                "then the residual, and is carried from sweep to sweep. There is no a " *
                "priori bound; the budget is a relative error of about 2e-13 on a " *
                "variance, far above what was observed (see the parity report) and far " *
                "below what an error of logic produces. On the generating platform " *
                "with the system library the hashes require identical bits instead."
        )
        empty_state = State(
            Dict("mean" => Forest("le_left", 1, Tree[], Dict{String, Any}())),
            nothing, nothing, nothing, nothing, Dict{String, Any}()
        )
        tape = encode_tape(Tape(TAPE_VOCABULARY, Int64[], Float64[], Dict{String, Any}()))
        return fixture(
            "trajectory", "stochtree-$(case.name)-seed",
            "A whole run of case `$(case.name)` from the engine's seed alone: no variate is " *
                "recorded, and the port must reproduce the engine's generator, its transforms " *
                "and its order of consumption. The initial state is empty because the run " *
                "starts before the engine's own initialization, from the data and options in " *
                "the extension.",
            "transition" => "stochtree_bart", "n_sweeps" => length(case.sweeps),
            "initial_state" => encode_state(empty_state), "variates" => tape,
            # No variate comes from a tape here, so the tape count stays at zero;
            # what the generator must have handed out is a discrete record.
            "sweeps" => object(
                "variates_consumed" => encode_value(zeros(Int64, length(case.sweeps))),
                "discrete" => vcat(records.discrete, ["variates_drawn" => records.consumed]),
                "continuous" => records.continuous,
                "hashes" => records.hashes("reference_platform")
            ),
            "checkpoints" => Any[],
            "tolerances" => object(("sweeps.$name" => budget for name in continuous_names)...),
            "extensions" => case_extension(w, case; with_response = true)
        )
    end

    # ─── Replicates ─────────────────────────────────────────────────────────

    # What bart() returned for the same data under other seeds. These runs wrote
    # no event stream.
    function kernel_replicates(w::Writer, dir::AbstractString, case::Case)
        seeds = sort!([parse(Int64, chopprefix(name, "seed-")) for name in readdir(dir)])
        column(seed, file) = read_doubles(joinpath(dir, "seed-$seed", "instrumented", file))
        sigma2 = reduce(hcat, [column(seed, "sigma2_global.f64le") for seed in seeds])
        leaf = reduce(hcat, [column(seed, "sigma2_leaf.f64le") for seed in seeds])
        budget = object(
            "class" => "ulp_budget", "budget" => SEED_BUDGET,
            "basis" => "As for the seed trajectories of this set: the port computes the " *
                "normal and gamma variates, whose log calls can differ from the " *
                "engine's library by 1 ULP, and the difference is carried along the " *
                "chain. On the generating platform with the system library the test " *
                "requires identical bits."
        )
        return fixture(
            "kernel", "stochtree-$(case.name)-replicates",
            "What bart() returned for case `$(case.name)` under $(length(seeds)) other seeds, " *
                "$(size(sigma2, 1)) sweeps each: the error variance and the leaf scale per sweep, " *
                "one column per seed. A function of the seed for the reimplemented generator, " *
                "and a sample of the engine's chain for a statistical comparison.",
            "function" => "stochtree_bart_replicates",
            "cases" => Any[
                object(
                    "name" => case.name,
                    "inputs" => object(
                        "seeds" => encode_value(seeds),
                        "num_mcmc" => encode_value(Int64(size(sigma2, 1)))
                    ),
                    "expected" => object(
                        "sigma2_returned" => blob!(
                            w, "blobs/$(case.name)-replicates-sigma2.f64le",
                            sigma2
                        ),
                        "leaf_scale_returned" => blob!(
                            w,
                            "blobs/$(case.name)-replicates-leaf-scale.f64le", leaf
                        )
                    )
                ),
            ],
            "tolerances" => object("sigma2_returned" => budget, "leaf_scale_returned" => budget),
            "extensions" => case_extension(w, case; with_response = true)
        )
    end

    # ─── Manifests ──────────────────────────────────────────────────────────

    function read_platform(path)
        info = Dict{String, String}()
        for line in eachline(path)
            isempty(line) && continue
            key, value = split(line, "="; limit = 2)
            info[key] = value
        end
        return info
    end

    function manifest(
            w::Writer, set_id, description, source_kind, source_detail, platform,
            cases
        )
        stock = [c.stock_identical for c in cases if c.stock_identical !== nothing]
        extension = object(
            "commit" => COMMIT,
            "source_archive" => "https://cran.r-project.org/src/contrib/stochtree_0.4.5.tar.gz",
            "source_archive_sha256" => platform["archive_sha256"],
            "instrumentation_patch" => "test/reference/stochtree/instrumentation.patch",
            "instrumentation_patch_sha256" => platform["patch_sha256"],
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
            "format" => ParitySupport.FORMAT, "kind" => "manifest", "set_id" => set_id,
            "synthetic" => false, "description" => description,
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
            "variate_source" => object("kind" => source_kind, "detail" => source_detail),
            "fingerprints" => object(
                "model_fingerprint_sha256" => nothing,
                "transition_fingerprint_sha256" => nothing
            ),
            "tolerances" => object(),
            "files" => w.files,
            "extensions" => object(EXTENSION => extension)
        )
    end

    function finish(w::Writer, document)
        write(joinpath(w.root, "manifest.json"), to_json(document))
        return w.root
    end

    """
        generate(work_dir, out_dir, mode)

    Write the two StochTree fixture sets under `out_dir` from the engine runs in
    `work_dir/cases` and `work_dir/replicates`. `mode` is `"compact"` or `"full"`.
    """
    function generate(work_dir::AbstractString, out_dir::AbstractString, mode::AbstractString)
        cases_dir = joinpath(work_dir, "cases")
        mode in ("compact", "full") || error("mode must be compact or full, got $mode")
        MODE[] = mode
        platform = read_platform(joinpath(cases_dir, "platform.txt"))
        platform["mode"] = mode
        names = ["small", "shallow", "signed", "unstandardized", "fixed-variances", "moderate"]
        cases = Dict(name => load_case(joinpath(cases_dir, name)) for name in names)
        all_cases = [cases[name] for name in names]
        stepped = [c for c in all_cases if has_steps(c)]
        light = [c for c in all_cases if c.name != "moderate"]

        # The tape set.
        w = Writer(joinpath(out_dir, SET_TAPE))
        document!(
            w, "kernel/calibration.json", "kernel",
            kernel_calibration(compact() ? light : all_cases)
        )
        document!(
            w, "kernel/initial-state.json", "kernel", kernel_initial_state(
                compact() ?
                    [cases["small"], cases["unstandardized"], cases["fixed-variances"]] : light
            )
        )
        document!(w, "kernel/uniform53.json", "kernel", kernel_uniform(cases["small"]))
        normals, _ = transforms(cases["small"])
        document!(w, "kernel/polar-normal.json", "kernel", kernel_polar(cases["small"], normals))
        document!(
            w, "kernel/gamma.json", "kernel",
            kernel_gamma([(c, transforms(c)[2]) for c in stepped])
        )
        log_fixture, pow_fixture = kernel_libm(light)
        document!(w, "kernel/libm-log.json", "kernel", log_fixture)
        document!(w, "kernel/libm-pow.json", "kernel", pow_fixture)
        document!(w, "kernel/log-marginal.json", "kernel", kernel_log_marginal(stepped))
        document!(w, "kernel/leaf-draw.json", "kernel", kernel_leaf_draw(stepped))
        range_fixture, point_fixture = kernel_split(stepped)
        document!(w, "kernel/split-range.json", "kernel", range_fixture)
        document!(w, "kernel/split-point.json", "kernel", point_fixture)
        document!(w, "kernel/alias-draw.json", "kernel", kernel_alias(stepped))
        global_fixture, leaf_fixture = kernel_variances(stepped)
        document!(w, "kernel/global-variance.json", "kernel", global_fixture)
        document!(w, "kernel/leaf-scale.json", "kernel", leaf_fixture)
        for case in stepped
            document!(
                w, "step/$(case.name)-tree-updates.json", "step",
                step_tree_updates(w, case, mode)
            )
            (compact() && case.name != "shallow") || document!(
                w,
                "step/$(case.name)-variance-updates.json", "step", step_variances(w, case, mode)
            )
        end
        for case in (mode == "full" ? all_cases : [cases["small"]])
            document!(w, "trajectory/$(case.name).json", "trajectory", trajectory_tape(w, case))
        end
        finish(
            w, manifest(
                w, SET_TAPE,
                "Golden fixtures from StochTree 0.4.5 (R package, instrumented build), Gaussian " *
                    "BART by pure MCMC: kernels, single transitions and whole runs, with the " *
                    "engine's own random variates recorded. Mode: $mode.",
                "tape", "Every uniform, standard normal and gamma variate the engine's sampler " *
                    "consumed, logged where the engine produced it.", platform, all_cases
            )
        )

        # The seed set.
        w = Writer(joinpath(out_dir, SET_SEED))
        # The compact seed set leaves out the case whose run the tape set
        # already holds in full; the tests run the generator against that one too.
        for case in all_cases
            (compact() && case.name == "small") && continue
            document!(w, "trajectory/$(case.name).json", "trajectory", trajectory_seed(w, case))
        end
        document!(
            w, "kernel/replicates.json", "kernel",
            kernel_replicates(w, joinpath(work_dir, "replicates"), cases["small"])
        )
        finish(
            w, manifest(
                w, SET_SEED,
                "Golden trajectories from StochTree 0.4.5 (R package, instrumented build), " *
                    "Gaussian BART by pure MCMC, that carry the engine's seed and no variate.",
                "reimplemented_generator",
                "std::mt19937 seeded with random_seed, and the engine's own transforms to " *
                    "53-bit uniforms, polar-method normals and Marsaglia-Tsang gammas.", platform,
                all_cases
            )
        )
        return out_dir
    end

end # module

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 3 ||
        error("usage: julia make-fixtures.jl <work directory> <output directory> <compact|full>")
    StochTreeFixtures.generate(ARGS[1], ARGS[2], ARGS[3])
    println("wrote the StochTree fixture sets to ", ARGS[2])
end
