# The plans of test/reference/m9-flexbart-manifest.json: the package's
# categorical-subset model against flexBART 2.0.6. Long chains; run outside
# `Pkg.test()`.
#
#     julia +1.13 --project=test/reference/runner -e 'using Pkg; Pkg.instantiate()'
#     julia +1.13 -t 8 --project=test/reference/runner test/reference/run_m9_flexbart.jl
#
# Options:
#     --plan NAME    short or full (default full)
#     --only a,b     workload ids (default all)
#     --out DIR      output directory (default test/reference/results)
#
# Writes DIR/summary-m9-flexbart-<plan>.json with every comparison, its
# per-functional differences, standard errors, margins and diagnostics, and
# the predictions the manifest declared. Engine records go to
# DIR/records/m9/ (git-ignored). Nothing here chooses a threshold: the
# manifest does.

using BayesianAdditiveRegressionTrees
using Dates
using JSON
using SHA

const _TESTDIR = dirname(@__DIR__)
include(joinpath(_TESTDIR, "parity_support.jl"))
include(joinpath(@__DIR__, "oracle_runner.jl"))
include(joinpath(@__DIR__, "m9_flexbart.jl"))

function main(args)
    plan = "full"
    selected = nothing
    out = joinpath(@__DIR__, "results")
    i = 1
    while i <= length(args)
        if args[i] == "--plan"
            plan = args[i+1]
        elseif args[i] == "--only"
            selected = Set(split(args[i+1], ','))
        elseif args[i] == "--out"
            out = args[i+1]
        else
            error("unknown option $(args[i])")
        end
        i += 2
    end
    manifest = M9FlexBART.manifest()
    M9FlexBART.available() ||
        error("flexBART 2.0.6 is not installed (test/reference/setup.sh)")
    seed_label = parse(Int, only(manifest[plan]["seed_labels"]))
    results = Any[]
    for entry in manifest["workloads"]
        selected === nothing || entry["id"] in selected || continue
        started = now(UTC)
        println(stderr, "running ", entry["id"], " (", plan, ") at ", started)
        result = M9FlexBART.compare_workload(entry, plan, seed_label,
            joinpath(out, "records", "m9"); manifest = manifest)
        result["seconds"] = round((now(UTC) - started).value / 1000; digits = 1)
        result["expected"] = entry["expected"][plan]
        comparison = result["comparison"]
        println(stderr, "  ", comparison["verdict"], " ", comparison["counts"])
        for row in comparison["functionals"]
            println(stderr, "    ", rpad(row["functional"], 26), rpad(row["verdict"], 20),
                "delta ", row["delta"], " se ", row["combined_mcse"], " statistic ",
                row["statistic"])
        end
        push!(results, result)
    end
    mkpath(out)
    path = joinpath(out, "summary-m9-flexbart-$plan.json")
    open(path, "w") do io
        JSON.print(io, Dict("manifest" => "test/reference/m9-flexbart-manifest.json",
            "plan" => plan, "seed_label" => seed_label, "written" => string(now(UTC)),
            "julia" => string(VERSION), "threads" => Threads.nthreads(),
            "engine" => "flexBART 2.0.6", "results" => results), 1)
    end
    println(stderr, "wrote ", path)
end

main(ARGS)
