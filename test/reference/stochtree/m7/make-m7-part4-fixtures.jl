# Turn what StochTree 0.4.5 returned on the M7 (part 4) cases into golden
# parity fixtures in the format bart-parity-fixture/1
# (design note specs/parity-fixture-format).
#
#   julia --project=test/reference/stochtree \
#       test/reference/stochtree/m7/make-m7-part4-fixtures.jl <work directory> <output directory>
#
# The work directory is what generate-m7-part4-fixtures.sh prepared: `cases/`
# as make-m7-part4-cases.jl wrote it, each case with the engine's outputs in
# `stock/` (run-engine-m7-part4.R on the unpatched engine of the reference
# environment), and `platform.txt`. One set is written,
# stochtree-0.4.5-m7-part4, of whole runs from the seed alone (P1b):
#
#   trajectory/bcf-<case>-seed.json      Bayesian causal forests (bcf())
#   trajectory/cloglog-<case>-seed.json  complementary log-log outcomes (bart())
#
# Like the other generators this script transcribes: every expected value is
# a number the engine produced; it does not load BayesianAdditiveRegressionTrees.

module StochTreeM7Part4Fixtures

    isdefined(Main, :StochTreeFixtures) ||
        Base.include(Main, joinpath(@__DIR__, "..", "make-fixtures.jl"))
    isdefined(Main, :StochTreeM7Layout) || Base.include(Main, joinpath(@__DIR__, "m7_layout.jl"))

    using Main.ParitySupport: ParitySupport, State, Forest, Tree, Tape, object, encode_value,
        encode_state, encode_tape, value_sha256
    using Main.StochTreeFixtureLayout: StochTreeFixtureLayout, TAPE_VOCABULARY, EXTENSION
    using Main.StochTreeFixtures: StochTreeFixtures, Writer, blob!, document!, fixture,
        read_platform, finish, COMMIT
    using Main.StochTreeM7Layout: m7_tree_from_json, m7_structure_words, m7_value_words
    using JSON
    using SHA
    using Dates

    const SET_PART4 = "stochtree-0.4.5-m7-part4"
    const SCRIPT = "test/reference/stochtree/m7/make-m7-part4-fixtures.jl"
    const SEED_BUDGET = 1024

    read_doubles(path) = isfile(path) ? Vector{Float64}(reinterpret(Float64, read(path))) :
        Float64[]

    struct Part4Run
        name::String
        note::String
        config::Dict{String, String}
        X::Matrix{Float64}
        y::Vector{Float64}
        inputs::Vector{Pair{String, Vector{Float64}}}
        # Per-sweep vectors (continuous) and n x sweeps matrices (returned fits).
        continuous::Vector{Pair{String, Array{Float64}}}
        fits::Vector{Pair{String, Matrix{Float64}}}
        # Forest name => one vector of trees per sweep.
        forests::Vector{Pair{String, Vector{Vector{Any}}}}
    end

    function read_forests(path, trees, sweeps)
        json = JSON.parsefile(path)
        return [
            Any[m7_tree_from_json(json["forest_$(s - 1)"]["tree_$(t - 1)"], 1) for t in 1:trees]
                for s in 1:sweeps
        ]
    end

    function load_run(dir::AbstractString)
        config = Dict{String, String}()
        note = ""
        for line in eachline(joinpath(dir, "case.txt"))
            isempty(line) && continue
            if startswith(line, "#")
                note = strip(line[2:end])
                continue
            end
            key, value = split(line, "="; limit = 2)
            config[key] = value
        end
        n, p = parse.(Int, (config["n"], config["p"]))
        X = reshape(read_doubles(joinpath(dir, "X.f64le")), n, p)
        y = read_doubles(joinpath(dir, "y.f64le"))
        inputs = [
            name => read_doubles(joinpath(dir, name)) for name in ("z.f64le", "pi.f64le")
                if isfile(joinpath(dir, name))
        ]
        out = joinpath(dir, "stock")
        sweeps = parse(Int, config["num_gfr"]) + parse(Int, config["num_mcmc"])
        fit(name) = reshape(read_doubles(joinpath(out, name * ".f64le")), n, sweeps)
        if config["function"] == "bcf"
            continuous = Pair{String, Array{Float64}}[
                "sigma2_returned" => read_doubles(joinpath(out, "sigma2_global.f64le")),
                "leaf_scale_mu_returned" => read_doubles(joinpath(out, "sigma2_leaf_mu.f64le")),
                "leaf_scale_tau_returned" => read_doubles(joinpath(out, "sigma2_leaf_tau.f64le")),
            ]
            fits = [
                "mu_hat_returned" => fit("mu_hat_train"), "tau_hat_returned" => fit("tau_hat_train"),
                "y_hat_returned" => fit("y_hat_train"),
            ]
            forests = [
                "mu" => read_forests(
                    joinpath(out, "mu_forests.json"),
                    parse(Int, config["num_trees_mu"]), sweeps
                ),
                "tau" => read_forests(
                    joinpath(out, "tau_forests.json"),
                    parse(Int, config["num_trees_tau"]), sweeps
                ),
            ]
        else
            cutpoints = read_doubles(joinpath(out, "cutpoints.f64le"))
            continuous = Pair{String, Array{Float64}}[
                "cutpoints_returned" =>
                    (isempty(cutpoints) ? cutpoints : reshape(cutpoints, :, sweeps)),
            ]
            fits = ["y_hat_returned" => fit("y_hat_train")]
            forests = [
                "mean" => read_forests(
                    joinpath(out, "mean_forests.json"),
                    parse(Int, config["num_trees"]), sweeps
                ),
            ]
        end
        filter!(kv -> !isempty(last(kv)), continuous)
        return Part4Run(config["name"], note, config, X, y, inputs, continuous, fits, forests)
    end

    function run_extension(w::Writer, run::Part4Run)
        config = object()
        for key in sort!(collect(keys(run.config)))
            key in ("name", "n", "p") && continue
            value = run.config[key]
            encoded = value in ("true", "false") ? encode_value(value == "true") :
                occursin(r"^-?[0-9]+$", value) ? encode_value(parse(Int64, value)) :
                occursin(r"^-?[0-9.]+$", value) ? encode_value(parse(Float64, value)) :
                encode_value(String(value))
            push!(config, key => encoded)
        end
        out = object(
            "case" => run.name, "note" => run.note, "config" => config,
            "X" => blob!(w, "blobs/$(run.name)-X.f64le", run.X),
            "y" => blob!(w, "blobs/$(run.name)-y.f64le", run.y)
        )
        for (name, values) in run.inputs
            push!(out, replace(name, ".f64le" => "") => blob!(w, "blobs/$(run.name)-$name", values))
        end
        return object(EXTENSION => out)
    end

    function trajectory(w::Writer, run::Part4Run)
        sweeps = length(last(first(run.forests)))
        budget = object(
            "class" => "ulp_budget", "budget" => SEED_BUDGET,
            "basis" => "As for the other seed trajectories of the profile: the port computes " *
                "the normal and gamma variates and the model's exp, log, log1p and expm1, " *
                "which can differ from the engine's library by 1 ULP, and a difference is " *
                "carried along the chain. On the generating platform with the system " *
                "library the test requires identical bits."
        )
        continuous = object((key => encode_value(values) for (key, values) in run.continuous)...)
        discrete = object()
        hashes = object()
        for (forest, draws) in run.forests
            prefix = forest == "mean" ? "" : forest * "_"
            push!(
                discrete, prefix * "num_leaves" => encode_value(
                    Int64[
                        length(draws[s][t].leaves)
                            for t in eachindex(draws[1]), s in 1:sweeps
                    ]
                )
            )
            push!(
                hashes, prefix * "structure" => object(
                    "definition" =>
                        "m7_structure_words of test/reference/stochtree/m7/m7_layout.jl over the " *
                        "$(forest) forest the engine kept for the sweep.",
                    "gate" => "always",
                    "sha256" => Any[value_sha256(m7_structure_words(f)) for f in draws]
                ),
                prefix * "tree_values" => object(
                    "definition" =>
                        "m7_value_words of the same file over the $(forest) forest: thresholds " *
                        "and leaf values.",
                    "gate" => "reference_platform",
                    "sha256" => Any[value_sha256(m7_value_words(f)) for f in draws]
                )
            )
        end
        for (key, values) in run.fits
            push!(
                hashes, key => object(
                    "definition" =>
                        "The column of $(replace(key, "_returned" => "_train")) the engine returned " *
                        "for the sweep.",
                    "gate" => "reference_platform",
                    "sha256" => Any[value_sha256(values[:, s]) for s in 1:sweeps]
                )
            )
        end
        empty_state = State(
            Dict("mean" => Forest("le_left", 1, Tree[], Dict{String, Any}())),
            nothing, nothing, nothing, nothing, Dict{String, Any}()
        )
        tape = encode_tape(Tape(TAPE_VOCABULARY, Int64[], Float64[], Dict{String, Any}()))
        engine_function = run.config["function"] == "bcf" ? "bcf()" : "bart() with a cloglog link"
        return fixture(
            "trajectory", "stochtree-$(run.name)-seed",
            "A whole run of case `$(run.name)` from the engine's seed alone, read from the " *
                "public output of $engine_function on the unpatched engine: the forests it kept (its " *
                "own JSON), the returned fits and the sampled parameters, after every sweep. " *
                "$(run.note)",
            "transition" => run.config["function"] == "bcf" ? "stochtree_bcf" : "stochtree_cloglog",
            "n_sweeps" => sweeps,
            "initial_state" => encode_state(empty_state), "variates" => tape,
            "sweeps" => object(
                "variates_consumed" => encode_value(zeros(Int64, sweeps)),
                "discrete" => discrete, "continuous" => continuous, "hashes" => hashes
            ),
            "checkpoints" => Any[],
            "tolerances" => object(("sweeps.$key" => budget for (key, _) in run.continuous)...),
            "extensions" => run_extension(w, run)
        )
    end

    function manifest(w::Writer, platform, runs)
        extension = object(
            "commit" => COMMIT,
            "source_archive" => "https://cran.r-project.org/src/contrib/stochtree_0.4.5.tar.gz",
            "source_archive_sha256" => platform["archive_sha256"],
            "r_version" => platform["r_version"],
            "reference_manifest_lenient" => platform["reference_manifest_lenient"] == "true",
            "cases" => Any[r.name for r in runs]
        )
        return object(
            "format" => ParitySupport.FORMAT, "kind" => "manifest",
            "set_id" => SET_PART4, "synthetic" => false,
            "description" => "Golden fixtures from StochTree 0.4.5 (R package, the unpatched " *
                "build of the reference environment) for milestone M7, part 4: " *
                "Bayesian causal forests (bcf() with binary and continuous " *
                "treatment, a supplied propensity or none, no treatment intercept, " *
                "no adaptive coding) and complementary log-log binary and ordinal " *
                "outcomes (bart()), by MCMC and by grow-from-root followed by MCMC: " *
                "whole runs from the seed alone.",
            "generated_at" => Dates.format(Dates.now(Dates.UTC), "yyyy-mm-ddTHH:MM:SSZ"),
            "engine" => object(
                "id" => "stochtree", "version" => "0.4.5",
                "component" => "stochtree-r (unpatched build of the reference environment)",
                "commit" => COMMIT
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
                "kind" => "reimplemented_generator",
                "detail" => "No variate is recorded: the trajectories carry the seed, and the " *
                    "port must reproduce the engine's generator and transforms."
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
        generate(work_dir, out_dir)

    Write the set stochtree-0.4.5-m7-part4 under `out_dir`.
    """
    function generate(work_dir::AbstractString, out_dir::AbstractString)
        cases_dir = joinpath(work_dir, "cases")
        platform = read_platform(joinpath(cases_dir, "platform.txt"))
        names = sort!([name for name in readdir(cases_dir) if isdir(joinpath(cases_dir, name))])
        runs = [load_run(joinpath(cases_dir, name)) for name in names]
        w = Writer(joinpath(out_dir, SET_PART4))
        for run in runs
            document!(w, "trajectory/$(run.name)-seed.json", "trajectory", trajectory(w, run))
        end
        return finish(w, manifest(w, platform, runs))
    end

end # module

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 2 || error(
        "usage: julia make-m7-part4-fixtures.jl <work directory> <output directory>"
    )
    StochTreeM7Part4Fixtures.generate(ARGS[1], ARGS[2])
    println("wrote the StochTree M7 part 4 fixture set to ", ARGS[2])
end
