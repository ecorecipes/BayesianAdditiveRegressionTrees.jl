# The plans of test/reference/m8-equivalence-manifest.json: the package
# against BART 2.9.10 on the M8 workloads. Long chains; run outside
# `Pkg.test()`.
#
#     julia +1.13 --project=test/reference/runner -e 'using Pkg; Pkg.instantiate()'
#     julia +1.13 -t 8 --project=test/reference/runner test/reference/run_m8_equivalence.jl
#
# Options:
#     --plan NAME    short or full (default full)
#     --only a,b     workload ids (default all)
#     --out DIR      output directory (default test/reference/results)
#
# Writes DIR/summary-m8-<plan>.json with every comparison, its per-functional
# differences, standard errors, margins and diagnostics, and the predictions
# the manifest declared. Records of the engine runs go to DIR/records/m8/
# (git-ignored). Nothing here chooses a threshold: the manifest does.

using BayesianAdditiveRegressionTrees
using Dates
using JSON
using SHA

const _TESTDIR = dirname(@__DIR__)
include(joinpath(_TESTDIR, "parity_support.jl"))
include(joinpath(@__DIR__, "oracle_runner.jl"))
include(joinpath(@__DIR__, "m8_equivalence.jl"))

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
    manifest = M8Equivalence.manifest()
    "bart-r" in OracleRunner.available_engines() ||
        error("BART 2.9.10 is not installed (test/reference/setup.sh)")
    seed_label = parse(Int, only(manifest[plan]["seed_labels"]))
    results = Any[]
    for entry in manifest["workloads"]
        selected === nothing || entry["id"] in selected || continue
        started = now(UTC)
        println(stderr, "running ", entry["id"], " (", plan, ") at ", started)
        result = M8Equivalence.compare_workload(
            entry, plan, seed_label,
            joinpath(out, "records", "m8"); manifest = manifest
        )
        result["seconds"] = round((now(UTC) - started).value / 1000; digits = 1)
        comparison = result["comparison"]
        println(stderr, "  ", comparison["verdict"], " ", comparison["counts"])
        for row in comparison["functionals"]
            println(
                stderr, "    ", rpad(row["functional"], 36), rpad(row["verdict"], 20),
                "delta ", row["delta"], " se ", row["combined_mcse"], " statistic ",
                row["statistic"]
            )
        end
        push!(results, result)
    end
    mkpath(out)
    path = joinpath(out, "summary-m8-$plan.json")
    open(path, "w") do io
        JSON.print(
            io, Dict(
                "manifest" => "test/reference/m8-equivalence-manifest.json",
                "plan" => plan, "seed_label" => seed_label, "written" => string(now(UTC)),
                "julia" => string(VERSION), "threads" => Threads.nthreads(),
                "engine" => "BART 2.9.10", "results" => results
            ), 1
        )
    end
    return println(stderr, "wrote ", path)
end

main(ARGS)
