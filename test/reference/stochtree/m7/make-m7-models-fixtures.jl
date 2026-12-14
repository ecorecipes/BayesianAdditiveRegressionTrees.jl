# Turn what StochTree 0.4.5 returned on the M7 (part 3) model cases into golden
# parity fixtures in the format bart-parity-fixture/1
# (lab/wiki/specs/parity-fixture-format.md).
#
#   julia --project=test/reference/stochtree \
#       test/reference/stochtree/m7/make-m7-models-fixtures.jl <work directory> <output directory> <rfx harness>
#
# The work directory is what generate-m7-models-fixtures.sh prepared: `cases/`
# as make-m7-models-cases.jl wrote it, each case with the engine's outputs in
# `stock/` (run-engine-m7-models.R on the unpatched engine of the reference
# environment), and `platform.txt`. The harness is the binary
# build-m7-kernels.sh built from rfx-kernels.cpp. One set is written,
# stochtree-0.4.5-m7-models:
#
#   kernel/random-effects.json   P0: one random-effects update (group and
#       working-parameter posteriors and draws from given normals, variance
#       scales, residuals, predictions, the tracker reset and the stored
#       prediction) evaluated by the engine's own expressions and Eigen.
#   trajectory/<case>-seed.json  P1b: whole runs from the seed alone.
#
# Like the other generators this script transcribes: every expected value is
# a number the engine (or its code) produced; it does not load
# BayesianAdditiveRegressionTrees.

module StochTreeM7ModelFixtures

    isdefined(Main, :StochTreeFixtures) ||
        Base.include(Main, joinpath(@__DIR__, "..", "make-fixtures.jl"))
    isdefined(Main, :StochTreeM7Layout) || Base.include(Main, joinpath(@__DIR__, "m7_layout.jl"))
    isdefined(Main, :StochTreeCases) || Base.include(Main, joinpath(@__DIR__, "..", "make-cases.jl"))

    using Main.ParitySupport: ParitySupport, State, Forest, Tree, Tape, object, to_json,
        encode_value, encode_state, encode_tape, value_sha256
    using Main.StochTreeFixtureLayout: StochTreeFixtureLayout, TAPE_VOCABULARY, EXTENSION
    using Main.StochTreeFixtures: StochTreeFixtures, Writer, blob!, document!, fixture,
        read_platform, finish, COMMIT, EXACT, ULP1
    using Main.StochTreeM7Layout: m7_tree_from_json, m7_structure_words, m7_value_words
    using Main.StochTreeCases: LCG, next!, unit
    using JSON
    using SHA
    using Dates

    const SET_MODELS = "stochtree-0.4.5-m7-models"
    const SCRIPT = "test/reference/stochtree/m7/make-m7-models-fixtures.jl"
    const SEED_BUDGET = 1024

    read_doubles(path) = isfile(path) ? Vector{Float64}(reinterpret(Float64, read(path))) :
        Float64[]

    struct ModelRun
        name::String
        note::String
        config::Dict{String, String}
        X::Matrix{Float64}
        y::Vector{Float64}
        inputs::Vector{Pair{String, Vector{Float64}}}
        outputs::Dict{String, Vector{Float64}}
        y_hat::Matrix{Float64}
        forests::Vector{Vector{Any}}
        variance_forests::Vector{Vector{Any}}
        sigma2_x::Matrix{Float64}
    end

    const INPUT_FILES = ("rfx_group.f64le", "rfx_basis.f64le")
    const OUTPUT_FILES = (
        "sigma2_global", "sigma2_leaf", "rfx_beta", "rfx_xi", "rfx_alpha",
        "rfx_sigma",
    )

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
            name => read_doubles(joinpath(dir, name)) for name in INPUT_FILES
                if isfile(joinpath(dir, name))
        ]
        out = joinpath(dir, "stock")
        sweeps = parse(Int, config["num_gfr"]) + parse(Int, config["num_mcmc"])
        y_hat = reshape(read_doubles(joinpath(out, "y_hat_train.f64le")), n, sweeps)
        outputs = Dict(name => read_doubles(joinpath(out, name * ".f64le")) for name in OUTPUT_FILES)
        json = JSON.parsefile(joinpath(out, "mean_forests.json"))
        trees = parse(Int, config["num_trees"])
        forests = [
            Any[
                m7_tree_from_json(json["forest_$(s - 1)"]["tree_$(t - 1)"], 1)
                    for t in 1:trees
            ] for s in 1:sweeps
        ]
        variance_forests = Vector{Any}[]
        sigma2_x = zeros(n, 0)
        if haskey(config, "num_trees_variance")
            vjson = JSON.parsefile(joinpath(out, "variance_forests.json"))
            m = parse(Int, config["num_trees_variance"])
            variance_forests = [
                Any[
                    m7_tree_from_json(vjson["forest_$(s - 1)"]["tree_$(t - 1)"], 1)
                        for t in 1:m
                ] for s in 1:sweeps
            ]
            sigma2_x = reshape(read_doubles(joinpath(out, "sigma2_x_hat_train.f64le")), n, sweeps)
        end
        return ModelRun(
            config["name"], note, config, X, y, inputs, outputs, y_hat, forests,
            variance_forests, sigma2_x
        )
    end

    function run_extension(w::Writer, run::ModelRun)
        c = run.config
        int(key) = encode_value(parse(Int64, c[key]))
        bool(key) = encode_value(c[key] == "true")
        config = object(
            "function" => encode_value(String(c["function"])),
            "num_trees" => int("num_trees"), "num_gfr" => int("num_gfr"),
            "num_mcmc" => int("num_mcmc"), "seed" => int("seed"),
            "alpha" => encode_value(parse(Float64, c["alpha"])),
            "beta" => encode_value(parse(Float64, c["beta"])),
            "min_samples_leaf" => int("min_samples_leaf"), "max_depth" => int("max_depth"),
            "standardize" => bool("standardize"),
            "sample_sigma2_global" => bool("sample_sigma2_global"),
            "sample_sigma2_leaf" => bool("sample_sigma2_leaf"),
            "rfx_k" => encode_value(Int64(haskey(c, "rfx_k") ? parse(Int, c["rfx_k"]) : 0)),
            "num_trees_variance" => encode_value(
                Int64(
                    haskey(c, "num_trees_variance") ?
                        parse(Int, c["num_trees_variance"]) : 0
                )
            )
        )
        if haskey(c, "num_trees_variance")
            push!(
                config, "alpha_variance" => encode_value(parse(Float64, c["alpha_variance"])),
                "beta_variance" => encode_value(parse(Float64, c["beta_variance"])),
                "min_samples_leaf_variance" => int("min_samples_leaf_variance"),
                "max_depth_variance" => int("max_depth_variance")
            )
        end
        out = object(
            "case" => run.name, "note" => run.note, "config" => config,
            "X" => blob!(w, "blobs/$(run.name)-X.f64le", run.X),
            "y" => blob!(w, "blobs/$(run.name)-y.f64le", run.y)
        )
        for (name, values) in run.inputs
            key = replace(name, ".f64le" => "")
            push!(out, key => blob!(w, "blobs/$(run.name)-$name", values))
        end
        return object(EXTENSION => out)
    end

    function trajectory(w::Writer, run::ModelRun)
        sweeps = length(run.forests)
        budget = object(
            "class" => "ulp_budget", "budget" => SEED_BUDGET,
            "basis" => "As for the other seed trajectories of the profile: the port computes " *
                "the normal and gamma variates, whose log calls can differ from the " *
                "engine's library by 1 ULP, and a difference is carried along the " *
                "chain. On the generating platform with the system library the test " *
                "requires identical bits."
        )
        continuous = object()
        for (name, key) in (
                ("sigma2_global", "sigma2_returned"), ("sigma2_leaf", "leaf_scale_returned"),
                ("rfx_beta", "rfx_beta"), ("rfx_xi", "rfx_xi"), ("rfx_alpha", "rfx_alpha"),
                ("rfx_sigma", "rfx_sigma"),
            )
            values = run.outputs[name]
            isempty(values) && continue
            push!(
                continuous, key => encode_value(
                    startswith(name, "rfx") ?
                        reshape(values, :, sweeps) : values
                )
            )
        end
        m = length(run.forests[1])
        discrete = object(
            "num_leaves" => encode_value(
                Int64[
                    length(run.forests[s][t].leaves)
                        for t in 1:m, s in 1:sweeps
                ]
            )
        )
        hashes = object(
            "structure" => object(
                "definition" =>
                    "m7_structure_words of test/reference/stochtree/m7/m7_layout.jl over the " *
                    "mean forest bart() kept for the sweep.",
                "gate" => "always",
                "sha256" => Any[value_sha256(m7_structure_words(f)) for f in run.forests]
            ),
            "tree_values" => object(
                "definition" =>
                    "m7_value_words of the same file: thresholds and leaf values.",
                "gate" => "reference_platform",
                "sha256" => Any[value_sha256(m7_value_words(f)) for f in run.forests]
            ),
            "y_hat_returned" => object(
                "definition" =>
                    "The column of y_hat_train that bart() returned for the sweep (random " *
                    "effects included).",
                "gate" => "reference_platform",
                "sha256" => Any[value_sha256(run.y_hat[:, s]) for s in 1:sweeps]
            )
        )
        if !isempty(run.variance_forests)
            push!(
                hashes, "variance_structure" => object(
                    "definition" =>
                        "m7_structure_words over the variance forest bart() kept for the sweep.",
                    "gate" => "always",
                    "sha256" => Any[value_sha256(m7_structure_words(f)) for f in run.variance_forests]
                ),
                "variance_values" => object(
                    "definition" =>
                        "m7_value_words over the variance forest: thresholds and leaf values (log scale).",
                    "gate" => "reference_platform",
                    "sha256" => Any[value_sha256(m7_value_words(f)) for f in run.variance_forests]
                ),
                "sigma2_x_returned" => object(
                    "definition" =>
                        "The column of sigma2_x_hat_train that bart() returned for the sweep.",
                    "gate" => "reference_platform",
                    "sha256" => Any[value_sha256(run.sigma2_x[:, s]) for s in 1:sweeps]
                )
            )
            push!(
                discrete, "variance_num_leaves" => encode_value(
                    Int64[
                        length(run.variance_forests[s][t].leaves)
                            for t in eachindex(run.variance_forests[1]), s in 1:sweeps
                    ]
                )
            )
        end
        empty_state = State(
            Dict("mean" => Forest("le_left", 1, Tree[], Dict{String, Any}())),
            nothing, nothing, nothing, nothing, Dict{String, Any}()
        )
        tape = encode_tape(Tape(TAPE_VOCABULARY, Int64[], Float64[], Dict{String, Any}()))
        return fixture(
            "trajectory", "stochtree-$(run.name)-seed",
            "A whole run of case `$(run.name)` from the engine's seed alone, read from the " *
                "public output of bart() on the unpatched engine: the mean forests it kept (its own " *
                "JSON), the fitted values, the variances and the random-effect samples, after every " *
                "sweep. $(run.note)",
            "transition" => "stochtree_bart", "n_sweeps" => sweeps,
            "initial_state" => encode_state(empty_state), "variates" => tape,
            "sweeps" => object(
                "variates_consumed" => encode_value(zeros(Int64, sweeps)),
                "discrete" => discrete, "continuous" => continuous, "hashes" => hashes
            ),
            "checkpoints" => Any[],
            "tolerances" => object(("sweeps.$name" => budget for name in first.(continuous))...),
            "extensions" => run_extension(w, run)
        )
    end

    # ─── Kernels of the random-effects model ─────────────────────────────────

    # Inputs on dyadic grids from the integer generator of make-cases.jl, the
    # same on every platform: one or two basis columns, two to five groups of 1
    # to 47 observations in a scrambled order, residuals, current predictions,
    # parameters, prior variances, error variance, prior scale and normals.
    function kernel_inputs(count)
        g = LCG(0x0000000000000c0f)
        dyadic(bits) = (unit(g, bits) - 0.5) * 4.0
        cases = Any[]
        for c in 1:count
            k = 1 + c % 2
            G = 2 + next!(g) % 4
            sizes = [1 + next!(g) % (c % 3 == 0 ? 47 : 15) for _ in 1:G]
            group = reduce(vcat, [fill(j - 1, sizes[j]) for j in 1:G])
            for i in length(group):-1:2
                j = next!(g) % i + 1
                group[i], group[j] = group[j], group[i]
            end
            n = length(group)
            X = k == 1 ? (c % 4 == 1 ? ones(n, 1) : [dyadic(9) for _ in 1:n, _ in 1:1]) :
                hcat(ones(n), [dyadic(9) for _ in 1:n])
            y = [dyadic(12) * 2 for _ in 1:n]
            prev = [dyadic(10) / 2 for _ in 1:n]
            alpha = [dyadic(8) for _ in 1:k]
            xi = [dyadic(8) for _ in 1:k, _ in 1:G]
            sa = [i == j ? unit(g, 6) + 0.25 : 0.0 for i in 1:k, j in 1:k]
            sx = [i == j ? unit(g, 6) + 0.25 : 0.0 for i in 1:k, j in 1:k]
            sigma2 = unit(g, 7) + 0.0625
            scale = unit(g, 5) + 0.5
            z = [dyadic(10) for _ in 1:(k * (G + 1))]
            push!(cases, (; k, G, n, X, group, y, prev, alpha, xi, sa, sx, sigma2, scale, z))
        end
        return cases
    end

    kernel_output_length(c) = c.G * (2c.k + c.k^2) + 2c.k + c.k^2 + c.k + 4c.n

    # The harness's input record of one case: k, G, n, sigma2, X, group,
    # residual, prediction, alpha, xi, Sigma_alpha, Sigma_xi, prior scale, normals.
    kernel_record(c) = Float64[
        c.k, c.G, c.n, c.sigma2, vec(c.X)..., c.group..., c.y..., c.prev...,
        c.alpha..., vec(c.xi)..., vec(c.sa)..., vec(c.sx)..., c.scale, c.z...,
    ]

    function kernel_rfx(w::Writer, harness::AbstractString, platform)
        cases = kernel_inputs(96)
        records = [kernel_record(c) for c in cases]
        io = IOBuffer()
        write(io, htol(Int32(length(cases))))
        foreach(r -> write(io, htol.(r)), records)
        raw = read(pipeline(`$harness`; stdin = IOBuffer(take!(io))))
        values = Vector{Float64}(reinterpret(Float64, raw))
        length(values) == sum(kernel_output_length, cases) ||
            error("the kernel harness returned $(length(values)) values")
        fma = platform["eigen_fma"] == "true"
        out = Any[]
        input_offset = 0
        output_offset = 0
        for (j, c) in enumerate(cases)
            m = kernel_output_length(c)
            push!(
                out, object(
                    "name" => "case-$j",
                    "inputs" => object(
                        "eigen_fma" => encode_value(fma),
                        "input_offset" => encode_value(Int64(input_offset)),
                        "input_length" => encode_value(Int64(length(records[j])))
                    ),
                    "expected" => object(
                        "output_offset" => encode_value(Int64(output_offset)),
                        "output_length" => encode_value(Int64(m)),
                        "outputs_sha256" => encode_value(value_sha256(values[(output_offset + 1):(output_offset + m)]))
                    )
                )
            )
            input_offset += length(records[j])
            output_offset += m
        end
        return fixture(
            "kernel", "stochtree-random-effects-kernels",
            "One random-effects update of the engine (src/random_effects.cpp and " *
                "include/stochtree/random_effects.h) with the standard normals given, evaluated by " *
                "those expressions compiled against the Eigen the engine vendors with the engine's " *
                "compiler and flags (rfx-kernels.cpp). Every case is a slice of the two blobs: its " *
                "input record in the extension's `inputs` (k, G, n, sigma2, X, zero-based groups, residual, " *
                "prediction, alpha, xi, Sigma_alpha, Sigma_xi, prior scale, normals, as the harness " *
                "reads them) and the expected `outputs`, in order: for every group the posterior " *
                "mean, covariance and draw of its parameter; the working parameter's mean, " *
                "covariance and draw; the variance scales; the residual after the update; the new " *
                "predictions; the residual after the tracker's reset; the stored prediction. Groups " *
                "of 16 to 47 rows with two basis columns take Eigen's blocked matrix product.",
            "function" => "stochtree_random_effects",
            "cases" => out,
            "tolerances" => object("outputs_sha256" => EXACT),
            "extensions" => object(
                EXTENSION => object(
                    "inputs" => blob!(w, "blobs/rfx-kernel-inputs.f64le", reduce(vcat, records)),
                    "outputs" => blob!(w, "blobs/rfx-kernel-outputs.f64le", values)
                )
            )
        )
    end

    function manifest(w::Writer, platform, runs)
        extension = object(
            "commit" => COMMIT,
            "source_archive" => "https://cran.r-project.org/src/contrib/stochtree_0.4.5.tar.gz",
            "source_archive_sha256" => platform["archive_sha256"],
            "r_version" => platform["r_version"],
            "kernel_harness" => "test/reference/stochtree/m7/rfx-kernels.cpp",
            "kernel_harness_sha256" => platform["harness_sha256"],
            "kernel_harness_compile" => platform["harness_compile"],
            "eigen_fma" => platform["eigen_fma"] == "true",
            "reference_manifest_lenient" => platform["reference_manifest_lenient"] == "true",
            "cases" => Any[r.name for r in runs]
        )
        return object(
            "format" => ParitySupport.FORMAT, "kind" => "manifest",
            "set_id" => SET_MODELS, "synthetic" => false,
            "description" => "Golden fixtures from StochTree 0.4.5 (R package, the unpatched " *
                "build of the reference environment) for milestone M7, part 3: " *
                "additive random effects with one and two basis columns, by MCMC " *
                "and by grow-from-root followed by MCMC, and learned variance " *
                "forests by MCMC: whole runs from the seed alone, and the " *
                "random-effects kernels.",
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
        generate(work_dir, out_dir, harness)

    Write the set stochtree-0.4.5-m7-models under `out_dir`.
    """
    function generate(work_dir::AbstractString, out_dir::AbstractString, harness::AbstractString)
        cases_dir = joinpath(work_dir, "cases")
        platform = read_platform(joinpath(cases_dir, "platform.txt"))
        names = sort!([name for name in readdir(cases_dir) if isdir(joinpath(cases_dir, name))])
        runs = [load_run(joinpath(cases_dir, name)) for name in names]
        w = Writer(joinpath(out_dir, SET_MODELS))
        document!(w, "kernel/random-effects.json", "kernel", kernel_rfx(w, harness, platform))
        for run in runs
            document!(w, "trajectory/$(run.name)-seed.json", "trajectory", trajectory(w, run))
        end
        return finish(w, manifest(w, platform, runs))
    end

end # module

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 3 || error(
        "usage: julia make-m7-models-fixtures.jl <work directory> <output directory> <rfx harness>"
    )
    StochTreeM7ModelFixtures.generate(ARGS[1], ARGS[2], ARGS[3])
    println("wrote the StochTree M7 model fixture set to ", ARGS[2])
end
