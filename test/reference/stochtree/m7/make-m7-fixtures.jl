# Turn what StochTree 0.4.5 returned on the M7 (part 2) cases into golden
# parity fixtures in the format bart-parity-fixture/1
# (design note specs/parity-fixture-format).
#
#   julia --project=test/reference/stochtree \
#       test/reference/stochtree/m7/make-m7-fixtures.jl <work directory> <output directory> <kernel harness>
#
# The work directory is what generate-m7-fixtures.sh prepared: `cases/` as
# make-m7-cases.jl wrote it, each case with the engine's outputs in `stock/`
# (run-engine-m7.R on the unpatched engine of the reference environment), and
# `platform.txt`. The kernel harness is the binary build-m7-kernels.sh built
# from leaf-kernels.cpp. One set is written, stochtree-0.4.5-m7:
#
#   kernel/multivariate-leaf.json   P0: the multivariate leaf-regression
#       kernels (log marginal likelihood, posterior mean and covariance,
#       normal draw) evaluated by the engine's own expressions and Eigen.
#   trajectory/<case>.json          P1b: whole runs from the seed alone, with
#       the hash of the forest's shape (gate `always`), of its floats and of
#       the returned fitted values (gate `reference_platform`) after every
#       sweep, and the returned variances.
#
# Like the other generators this script transcribes: every expected value is
# a number the engine (or its kernel code) produced, and it does not load
# BayesianAdditiveRegressionTrees.

module StochTreeM7Fixtures

    isdefined(Main, :StochTreeFixtures) ||
        Base.include(Main, joinpath(@__DIR__, "..", "make-fixtures.jl"))
    isdefined(Main, :StochTreeM7Layout) || Base.include(Main, joinpath(@__DIR__, "m7_layout.jl"))
    isdefined(Main, :StochTreeCases) || Base.include(Main, joinpath(@__DIR__, "..", "make-cases.jl"))

    using Main.ParitySupport: ParitySupport, State, Forest, Tree, Tape, object, to_json,
        encode_value, encode_state, encode_tape, value_sha256
    using Main.StochTreeFixtureLayout: StochTreeFixtureLayout, TAPE_VOCABULARY, EXTENSION
    using Main.StochTreeFixtures: StochTreeFixtures, Writer, blob!, document!, fixture,
        read_platform, finish, COMMIT, EXACT, ULP1
    using Main.StochTreeM7Layout: SET_M7, m7_tree_from_json, m7_structure_words, m7_value_words
    using Main.StochTreeCases: LCG, next!, unit
    using JSON
    using SHA
    using Dates

    const SCRIPT = "test/reference/stochtree/m7/make-m7-fixtures.jl"
    const SEED_BUDGET = 1024

    read_doubles(path) = isfile(path) ? Vector{Float64}(reinterpret(Float64, read(path))) :
        Float64[]

    struct M7Run
        name::String
        note::String
        config::Dict{String, String}
        X::Matrix{Float64}
        y::Vector{Float64}
        basis::Union{Nothing, Matrix{Float64}}
        scalars::Vector{Float64}
        sigma2_global::Vector{Float64}
        sigma2_leaf::Vector{Float64}
        y_hat::Matrix{Float64}
        forests::Vector{Vector{Any}}    # per sweep, the M7Tree of every tree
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
        n, p, k = parse.(Int, (config["n"], config["p"], config["k"]))
        X = reshape(read_doubles(joinpath(dir, "X.f64le")), n, p)
        y = read_doubles(joinpath(dir, "y.f64le"))
        basis = k > 0 ? reshape(read_doubles(joinpath(dir, "basis.f64le")), n, k) : nothing
        out = joinpath(dir, "stock")
        sweeps = parse(Int, config["num_gfr"]) + parse(Int, config["num_mcmc"])
        y_hat = reshape(read_doubles(joinpath(out, "y_hat_train.f64le")), n, sweeps)
        json = JSON.parsefile(joinpath(out, "mean_forests.json"))
        trees = parse(Int, config["num_trees"])
        leaf_dimension = max(k, 1)
        forests = [
            Any[
                m7_tree_from_json(json["forest_$(s - 1)"]["tree_$(t - 1)"], leaf_dimension)
                    for t in 1:trees
            ] for s in 1:sweeps
        ]
        return M7Run(
            config["name"], note, config, X, y, basis,
            read_doubles(joinpath(out, "scalars.f64le")),
            read_doubles(joinpath(out, "sigma2_global.f64le")),
            read_doubles(joinpath(out, "sigma2_leaf.f64le")), y_hat, forests
        )
    end

    function run_extension(w::Writer, run::M7Run)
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
            "leaf_dimension" => encode_value(Int64(run.basis === nothing ? 0 : size(run.basis, 2)))
        )
        out = object(
            "case" => run.name, "note" => run.note, "config" => config,
            "X" => blob!(w, "blobs/$(run.name)-X.f64le", run.X),
            "y" => blob!(w, "blobs/$(run.name)-y.f64le", run.y)
        )
        run.basis === nothing ||
            push!(out, "basis" => blob!(w, "blobs/$(run.name)-basis.f64le", run.basis))
        return object(EXTENSION => out)
    end

    function trajectory(w::Writer, run::M7Run)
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
        isempty(run.sigma2_global) ||
            push!(continuous, "sigma2_returned" => encode_value(run.sigma2_global))
        isempty(run.sigma2_leaf) ||
            push!(continuous, "leaf_scale_returned" => encode_value(run.sigma2_leaf))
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
                    "forest bart() kept for the sweep: slot tables, leaf lists and free-slot " *
                    "stacks of every tree, as 64-bit integers.",
                "gate" => "always",
                "sha256" => Any[value_sha256(m7_structure_words(f)) for f in run.forests]
            ),
            "tree_values" => object(
                "definition" =>
                    "m7_value_words of the same file: the threshold of every internal node and " *
                    "the leaf values (every coefficient) of every leaf, slot by slot.",
                "gate" => "reference_platform",
                "sha256" => Any[value_sha256(m7_value_words(f)) for f in run.forests]
            ),
            "y_hat_returned" => object(
                "definition" =>
                    "The column of y_hat_train that bart() returned for the sweep.",
                "gate" => "reference_platform",
                "sha256" => Any[value_sha256(run.y_hat[:, s]) for s in 1:sweeps]
            )
        )
        empty_state = State(
            Dict("mean" => Forest("le_left", 1, Tree[], Dict{String, Any}())),
            nothing, nothing, nothing, nothing, Dict{String, Any}()
        )
        tape = encode_tape(Tape(TAPE_VOCABULARY, Int64[], Float64[], Dict{String, Any}()))
        return fixture(
            "trajectory", "stochtree-$(run.name)-seed",
            "A whole run of case `$(run.name)` from the engine's seed alone, read from the " *
                "public output of bart() on the unpatched engine: the forests it kept (its own " *
                "JSON), the fitted values and the variances, after every sweep. $(run.note)",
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

    # ─── Kernels of the multivariate leaf model ─────────────────────────────

    # Inputs on dyadic grids from the integer generator of make-cases.jl, so that
    # they are the same on every platform: a covariance with a random
    # off-diagonal entry (diagonal every third case, as bart() builds it), the
    # statistics of six basis rows, some with very different column scales and
    # some needing a row swap in the LU, a noise variance and two normals.
    function kernel_inputs(count)
        g = LCG(0x0000000000000b07)
        dyadic(bits) = (unit(g, bits) - 0.5) * 4.0
        cases = Any[]
        for c in 1:count
            a, b, d = unit(g, 6) + 0.25, unit(g, 6) + 0.25, c % 3 == 0 ? 0.0 : dyadic(6) / 8
            sigma0 = [a d; d b]
            rows = [dyadic(5) * (c % 5 == 0 ? 64.0 : 1.0) for _ in 1:6, _ in 1:2]
            c % 7 == 0 && (rows[:, 1] ./= 32.0)
            resid = [dyadic(7) for _ in 1:6]
            XtWX = zeros(2, 2)
            ytWX = zeros(2)
            for i in 1:6, s in 1:2
                ytWX[s] += resid[i] * rows[i, s]
                for t in 1:2
                    XtWX[s, t] += rows[i, s] * rows[i, t]
                end
            end
            sigma2 = unit(g, 6) + 0.125
            z = [dyadic(10), dyadic(10)]
            push!(cases, (; sigma0, XtWX, ytWX, sigma2, z))
        end
        return cases
    end

    function kernel_multivariate(harness::AbstractString, platform)
        cases = kernel_inputs(96)
        io = IOBuffer()
        write(io, htol(Int32(length(cases))))
        for c in cases
            write(io, htol.([2.0, c.sigma2, vec(c.sigma0)..., vec(c.XtWX)..., c.ytWX..., c.z...]))
        end
        raw = read(pipeline(`$harness`; stdin = IOBuffer(take!(io))))
        values = Vector{Float64}(reinterpret(Float64, raw))
        length(values) == 9 * length(cases) || error("the kernel harness returned $(length(values)) values")
        fma = platform["eigen_fma"] == "true"
        out = Any[]
        for (j, c) in enumerate(cases)
            v = values[(9 * (j - 1) + 1):(9 * j)]
            push!(
                out, object(
                    "name" => "case-$j",
                    "inputs" => object(
                        "eigen_fma" => encode_value(fma),
                        "sigma0" => encode_value(c.sigma0), "XtWX" => encode_value(c.XtWX),
                        "ytWX" => encode_value(c.ytWX), "sigma2" => encode_value(c.sigma2),
                        "z" => encode_value(c.z)
                    ),
                    "expected" => object(
                        "log_ml" => encode_value(v[1]),
                        "mean" => encode_value(v[2:3]),
                        "covariance" => encode_value(reshape(v[4:7], 2, 2)),
                        "draw" => encode_value(v[8:9])
                    )
                )
            )
        end
        return fixture(
            "kernel", "stochtree-multivariate-leaf-kernels",
            "The multivariate leaf-regression kernels of the engine (src/leaf_model.cpp and " *
                "include/stochtree/normal_sampler.h) on 2 x 2 problems, evaluated by those " *
                "expressions compiled against the Eigen the engine vendors with the engine's " *
                "compiler and flags (leaf-kernels.cpp). `eigen_fma` records whether Eigen's packet " *
                "multiply-add was fused on the generating platform.",
            "function" => "stochtree_multivariate_leaf",
            "cases" => out,
            "tolerances" => object(
                "log_ml" => ULP1, "mean" => EXACT, "covariance" => EXACT,
                "draw" => EXACT
            )
        )
    end

    function manifest(w::Writer, platform, runs)
        extension = object(
            "commit" => COMMIT,
            "source_archive" => "https://cran.r-project.org/src/contrib/stochtree_0.4.5.tar.gz",
            "source_archive_sha256" => platform["archive_sha256"],
            "r_version" => platform["r_version"],
            "kernel_harness" => "test/reference/stochtree/m7/leaf-kernels.cpp",
            "kernel_harness_sha256" => platform["harness_sha256"],
            "kernel_harness_compile" => platform["harness_compile"],
            "eigen_fma" => platform["eigen_fma"] == "true",
            "reference_manifest_lenient" => platform["reference_manifest_lenient"] == "true",
            "cases" => Any[r.name for r in runs]
        )
        return object(
            "format" => ParitySupport.FORMAT, "kind" => "manifest", "set_id" => SET_M7,
            "synthetic" => false,
            "description" => "Golden fixtures from StochTree 0.4.5 (R package, the unpatched " *
                "build of the reference environment) for milestone M7, part 2: " *
                "leaf regression on a basis with one and with two basis columns, " *
                "by MCMC and by grow-from-root followed by MCMC, whole runs from " *
                "the seed alone, and the multivariate leaf kernels.",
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

    Write the set stochtree-0.4.5-m7 under `out_dir`.
    """
    function generate(work_dir::AbstractString, out_dir::AbstractString, harness::AbstractString)
        cases_dir = joinpath(work_dir, "cases")
        platform = read_platform(joinpath(cases_dir, "platform.txt"))
        names = sort!([name for name in readdir(cases_dir) if isdir(joinpath(cases_dir, name))])
        runs = [load_run(joinpath(cases_dir, name)) for name in names]
        w = Writer(joinpath(out_dir, SET_M7))
        document!(w, "kernel/multivariate-leaf.json", "kernel", kernel_multivariate(harness, platform))
        for run in runs
            document!(w, "trajectory/$(run.name)-seed.json", "trajectory", trajectory(w, run))
        end
        return finish(w, manifest(w, platform, runs))
    end

end # module

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 3 || error(
        "usage: julia make-m7-fixtures.jl <work directory> <output directory> <kernel harness>"
    )
    StochTreeM7Fixtures.generate(ARGS[1], ARGS[2], ARGS[3])
    println("wrote the StochTree M7 fixture set to ", ARGS[2])
end
