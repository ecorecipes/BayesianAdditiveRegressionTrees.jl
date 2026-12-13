# The full plans of test/reference/equivalence-manifest.json: the classic
# engines against the exact posterior of the tiny problems, and against the
# package on the Friedman workload. Long chains; run outside `Pkg.test()`.
#
#     julia +1.13 --project=test/reference/runner -e 'using Pkg; Pkg.instantiate()'
#     julia +1.13 -t 8 --project=test/reference/runner test/reference/run_equivalence.jl
#
# Options:
#     --plan NAME           which plan of each workload to run: full (default),
#                           short or extended
#     --only a,b            workload ids to run (default: all)
#     --engines a,b         engines to run (default: all)
#     --tag NAME            write summary-<plan>-<NAME>.json, for a partial
#                           rerun that must not replace an earlier summary
#     --out DIR             output directory (default test/reference/results)
#     --jobs N              engine processes run at the same time (default 3)
#     --suite NAME          classic (default): the workloads above; kernels:
#                           section kernel_stationary, each engine against the
#                           stationary law of its specified kernel
#                           (summary-kernels-<plan>.json, records under
#                           DIR/records/kernels/)
#
# The engines must be installed by test/reference/setup.sh. Every record the
# adapters write goes to DIR/records/ (git-ignored); DIR/summary-<plan>.json
# holds every comparison with its per-functional differences, standard
# errors, margins and diagnostics, and is what the parity reports in the
# design notes quote. Nothing here chooses a threshold: the manifest
# does. A failed or inconclusive comparison is written like any other.

using BayesianAdditiveRegressionTrees
using Dates
using JSON
using SHA

const _TESTDIR = dirname(@__DIR__)
include(joinpath(_TESTDIR, "parity_support.jl"))
include(joinpath(_TESTDIR, "tree_reference.jl"))
include(joinpath(_TESTDIR, "ensemble_reference.jl"))
include(joinpath(_TESTDIR, "grid_tree_reference.jl"))
include(joinpath(_TESTDIR, "m4_tiny_problems.jl"))
include(joinpath(_TESTDIR, "m4_exact_support.jl"))
include(joinpath(@__DIR__, "oracle_runner.jl"))
include(joinpath(@__DIR__, "equivalence.jl"))
include(joinpath(@__DIR__, "engine_kernels.jl"))
include(joinpath(@__DIR__, "kernel_equivalence.jl"))

function option(name::AbstractString, default)
    index = findfirst(==(name), ARGS)
    return index === nothing ? default : ARGS[index + 1]
end

# Whether any functional of a run missed a readiness gate.
needs_extension(summary) = any(
    row["verdict"] == "diagnostics_failed"
        for comparison in summary["comparisons"]
        for row in comparison["functionals"]
)

function main()
    plan_name = option("--plan", "full")
    only_ids = option("--only", "")
    only_engines = option("--engines", "")
    tag = option("--tag", "")
    outdir = abspath(option("--out", joinpath(@__DIR__, "results")))
    jobs = parse(Int, option("--jobs", "3"))
    # The engines against the stationary laws of their specified kernels
    # (manifest section kernel_stationary): summary-kernels-<plan>.json.
    if option("--suite", "classic") == "kernels"
        m4k_main(plan_name; outdir = outdir, jobs = jobs, tag = tag, only_engines = only_engines)
        return nothing
    end
    records = joinpath(outdir, "records")
    mkpath(records)

    manifest = OracleRunner.manifest()
    policy = manifest["policy"]
    available = OracleRunner.available_engines()
    println("engines at their pinned release: ", available)
    entries = [
        entry for entry in manifest["workloads"]
            if haskey(entry, plan_name) && (isempty(only_ids) || entry["id"] in split(only_ids, ','))
    ]

    # The declared runs, longest first so that they overlap.
    runs = Any[]
    for entry in entries
        plan = entry[plan_name]
        by_engine = get(plan, "seed_labels_by_engine", Dict())
        for (engine, declared) in manifest["engines"]
            (isempty(only_engines) || engine in split(only_engines, ',')) || continue
            for seed_label in get(by_engine, engine, plan["seed_labels"])
                push!(
                    runs, (
                        entry = entry, plan = plan, engine = engine,
                        kernel = declared["kernel"], regime = declared["regime"],
                        label = declared["label"], seed_label = seed_label,
                    )
                )
            end
        end
        for secondary in manifest["secondary"]
            entry["id"] in secondary["workloads"] || continue
            (isempty(only_engines) || secondary["engine"] in split(only_engines, ',')) || continue
            push!(
                runs, (
                    entry = entry, plan = plan, engine = secondary["engine"],
                    kernel = secondary["kernel"], regime = secondary["regime"],
                    label = secondary["label"], seed_label = first(plan["seed_labels"]),
                )
            )
        end
    end
    cost(run) = (run.entry["kind"] == "engine_vs_julia" ? 100 : 1) *
        (run.engine == "bayestree" ? 4 : run.engine == "bart-r" ? 2 : 1)
    sort!(runs; by = cost, rev = true)

    summaries = Vector{Any}(undef, length(runs))
    extensions = Any[]
    asyncmap(eachindex(runs); ntasks = jobs) do index
        run = runs[index]
        name = join((run.entry["id"], run.engine, run.kernel, run.seed_label), " ")
        if !(run.engine in available)
            summaries[index] = Dict{String, Any}(
                "workload" => run.entry["id"],
                "engine" => run.engine, "kernel" => run.kernel, "seed_label" => run.seed_label,
                "status" => "not_run", "verdict" => "not_run",
                "reason" => "the engine is not installed at its pinned release"
            )
            return nothing
        end
        started = time()
        summary = m4_run(
            run.entry, run.plan, policy; engine = run.engine,
            kernel = run.kernel, regime = run.regime, label = run.label,
            seed_label = run.seed_label, outdir = records
        )
        summaries[index] = summary
        println(
            rpad(name, 64), " -> ", summary["verdict"], "  (",
            round(Int, time() - started), " s)"
        )
        # The manifest's one predeclared extension: when a readiness gate is
        # missed, run once more with twice the thinning and report both.
        if haskey(run.plan, "extension_on_diagnostic_failure") &&
                summary["status"] == "ok" && needs_extension(summary)
            longer = copy(run.plan)
            longer["thin"] = 2 * run.plan["thin"]
            extended = m4_run(
                run.entry, longer, policy; engine = run.engine,
                kernel = run.kernel, regime = run.regime, label = run.label,
                seed_label = run.seed_label, outdir = joinpath(records, "extended")
            )
            extended["extension_of"] = summary["record"]
            push!(extensions, extended)
            println(rpad(name * " (thin doubled)", 64), " -> ", extended["verdict"])
        end
        return nothing
    end

    # For the Friedman workload: the package under its own default prior next
    # to the package under each engine's policy. These are different targets
    # by construction; the comparison describes the size of the difference
    # and is not an equivalence claim.
    descriptive = Any[]
    for entry in entries
        # Made once, with the full plan of an unrestricted run.
        (plan_name == "full" && isempty(only_engines)) || continue
        entry["kind"] == "engine_vs_julia" || continue
        plan = entry[plan_name]
        problem = m4_problem(entry).problem
        names = OracleRunner.feature_names(problem)
        seed = parse(Int, first(plan["seed_labels"]))
        draw(policy_name) = OracleRunner.functionals(
            OracleRunner.julia_draws(
                problem,
                policy_name; chains = plan["chains"], burn = plan["burn"],
                nsave = plan["nsave"], thin = plan["thin"], seed = seed
            ).draws;
            feature_names = names
        )
        native = draw("native")
        for engine in sort!(collect(keys(OracleRunner.ENGINES)))
            comparison = OracleRunner.compare(
                native, draw(engine), plan["margins"], policy;
                label_a = "julia default prior", label_b = "julia $(engine) policy"
            )
            comparison["workload"] = entry["id"]
            comparison["note"] = "different targets by construction; descriptive only"
            push!(descriptive, comparison)
            println(
                rpad("$(entry["id"]) default prior vs $(engine) policy", 64), " -> ",
                comparison["verdict"]
            )
        end
    end

    environment = joinpath(@__DIR__, ".env", "manifest.json")
    reference = isfile(environment) ? JSON.parsefile(environment) : Dict()
    summary = Dict{String, Any}(
        "plan" => plan_name, "written_at" => string(now(UTC)) * "Z",
        "manifest_sha256" => OracleRunner.sha256_file(OracleRunner.MANIFEST_PATH),
        "policy" => policy, "julia_version" => string(VERSION),
        "julia_threads" => Threads.nthreads(), "platform" => string(Sys.MACHINE),
        "engine_versions" => OracleRunner.engine_versions(),
        "reference_environment" => Dict(
            "manifest_sha256" => isfile(environment) ? OracleRunner.sha256_file(environment) : nothing,
            "lenient" => get(reference, "lenient", nothing),
            "runner_label" => get(get(reference, "environment", Dict()), "runner_label", nothing)
        ),
        "runs" => summaries, "extensions" => extensions,
        "default_prior_against_engine_policies" => descriptive
    )
    path = joinpath(
        outdir, isempty(tag) ? "summary-$(plan_name).json" :
            "summary-$(plan_name)-$(tag).json"
    )
    write(path, JSON.json(summary, 1))
    println("summary written to ", path)
    return nothing
end

main()
