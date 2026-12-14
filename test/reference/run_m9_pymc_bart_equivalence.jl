# The plans of test/reference/m9-pymc-bart-manifest.json: the package's
# particle Gibbs against PyMC-BART 0.13.1. Long chains; run outside
# `Pkg.test()`.
#
#     test/reference/setup_pymc_bart.sh
#     julia +1.13 --project=test/reference/runner -e 'using Pkg; Pkg.instantiate()'
#     julia +1.13 -t 4 --project=test/reference/runner test/reference/run_m9_pymc_bart_equivalence.jl
#
# Options:
#     --plan NAME    short or full (default full)
#     --only a,b     workload ids (default all)
#     --out DIR      output directory (default test/reference/results)
#
# Writes DIR/summary-m9-pymc-bart-<plan>.json with every comparison, its
# per-functional differences, standard errors, margins and diagnostics, and
# the predictions the manifest declared. The engine's working files go to
# DIR/records/m9-pymc-bart/ (git-ignored). Nothing here chooses a threshold:
# the manifest does.

using BayesianAdditiveRegressionTrees
using Dates
using JSON
using SHA

const _TESTDIR = dirname(@__DIR__)
include(joinpath(_TESTDIR, "parity_support.jl"))
include(joinpath(@__DIR__, "oracle_runner.jl"))
include(joinpath(@__DIR__, "m9_pymc_bart_equivalence.jl"))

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
    manifest = M9PyMCEquivalence.manifest()
    M9PyMCEquivalence.available() ||
        error("PyMC-BART 0.13.1 is not installed (test/reference/setup_pymc_bart.sh)")
    seed_label = parse(Int, only(manifest[plan]["seed_labels"]))
    results = Any[]
    for entry in manifest["workloads"]
        selected === nothing || entry["id"] in selected || continue
        haskey(entry["margins"], plan) || continue
        started = now(UTC)
        println(stderr, "running ", entry["id"], " (", plan, ") at ", started)
        result = M9PyMCEquivalence.compare_workload(
            entry, plan, seed_label,
            joinpath(out, "records", "m9-pymc-bart"); manifest = manifest
        )
        result["seconds"] = round((now(UTC) - started).value / 1000; digits = 1)
        for (name, comparison) in result["comparisons"]
            println(stderr, "  ", name, ": ", comparison["verdict"], " ", comparison["counts"])
            for row in comparison["functionals"]
                println(
                    stderr, "    ", rpad(row["functional"], 16), rpad(row["verdict"], 20),
                    "delta ", row["delta"], " se ", row["combined_mcse"], " statistic ",
                    row["statistic"]
                )
            end
        end
        push!(results, result)
    end
    mkpath(out)
    path = joinpath(out, "summary-m9-pymc-bart-$plan.json")
    open(path, "w") do io
        JSON.print(
            io, Dict(
                "manifest" => "test/reference/m9-pymc-bart-manifest.json",
                "plan" => plan, "seed_label" => seed_label, "written" => string(now(UTC)),
                "julia" => string(VERSION), "threads" => Threads.nthreads(),
                "engine" => "PyMC-BART 0.13.1", "results" => results
            ), 1
        )
    end
    return println(stderr, "wrote ", path)
end

main(ARGS)
