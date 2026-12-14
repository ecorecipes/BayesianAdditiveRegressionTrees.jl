# The plans of test/reference/m9-softbart-manifest.json: the package's
# bart_soft against SoftBart 1.0.3 and, on the one-tree workloads, both
# against the exact posterior. Long chains; run outside `Pkg.test()`.
#
#     julia +1.13 --project=test/reference/runner -e 'using Pkg; Pkg.instantiate()'
#     julia +1.13 -t 8 --project=test/reference/runner test/reference/run_m9_softbart_equivalence.jl
#
# Options:
#     --plan NAME    short, full, full_long or full_long2 (default full); only
#                    the workloads that declare the plan are run
#     --only a,b     workload ids (default all)
#     --out DIR      output directory (default test/reference/results)
#
# Writes DIR/summary-m9-softbart-<plan>.json with every comparison, its
# per-functional differences, standard errors, margins and diagnostics, and
# the predictions the manifest declared. The engine's working files go to
# DIR/records/m9-softbart/ (git-ignored). Nothing here chooses a threshold:
# the manifest does.

using BayesianAdditiveRegressionTrees
using Dates
using JSON
using SHA

const _TESTDIR = dirname(@__DIR__)
include(joinpath(_TESTDIR, "parity_support.jl"))
include(joinpath(@__DIR__, "oracle_runner.jl"))
include(joinpath(_TESTDIR, "m9_softbart_reference.jl"))
include(joinpath(@__DIR__, "m9_softbart_equivalence.jl"))

function main(args)
    plan = "full"
    selected = nothing
    out = joinpath(@__DIR__, "results")
    i = 1
    while i <= length(args)
        if args[i] == "--plan"
            plan = args[i + 1]
        elseif args[i] == "--only"
            selected = Set(split(args[i + 1], ','))
        elseif args[i] == "--out"
            out = args[i + 1]
        else
            error("unknown option $(args[i])")
        end
        i += 2
    end
    manifest = M9SoftEquivalence.manifest()
    M9SoftEquivalence.available() ||
        error("SoftBart 1.0.3 is not installed (test/reference/setup.sh, WITH_SOFTBART)")
    seed_label = parse(Int, only(manifest[plan]["seed_labels"]))
    results = Any[]
    for entry in manifest["workloads"]
        selected === nothing || entry["id"] in selected || continue
        # A workload runs only under the plans it declares (amendment 2): a
        # workload added for a lengthened plan has no prediction elsewhere.
        if !haskey(get(entry, "plans", Dict()), plan)
            println(
                stderr, "skipping ", entry["id"], ": the manifest declares no plan ", plan,
                " for it"
            )
            continue
        end
        started = now(UTC)
        println(stderr, "running ", entry["id"], " (", plan, ") at ", started)
        result = M9SoftEquivalence.compare_workload(
            entry, plan, seed_label,
            joinpath(out, "records", "m9-softbart"); manifest = manifest
        )
        result["seconds"] = round((now(UTC) - started).value / 1000; digits = 1)
        for (name, comparison) in result["comparisons"]
            println(stderr, "  ", name, ": ", comparison["verdict"], " ", comparison["counts"])
            for row in comparison["functionals"]
                println(
                    stderr, "    ", rpad(row["functional"], 26), rpad(row["verdict"], 20),
                    "delta ", row["delta"], " se ", row["combined_mcse"], " statistic ",
                    row["statistic"]
                )
            end
        end
        push!(results, result)
    end
    mkpath(out)
    path = joinpath(out, "summary-m9-softbart-$plan.json")
    open(path, "w") do io
        JSON.print(
            io, Dict(
                "manifest" => "test/reference/m9-softbart-manifest.json",
                "plan" => plan, "seed_label" => seed_label, "written" => string(now(UTC)),
                "julia" => string(VERSION), "threads" => Threads.nthreads(),
                "engine" => "SoftBart 1.0.3", "results" => results
            ), 1
        )
    end
    return println(stderr, "wrote ", path)
end

main(ARGS)
