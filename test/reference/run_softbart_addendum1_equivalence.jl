# The equivalence screen of the SoftBart addendum-1 options
# (test/reference/softbart-addendum1-manifest.json): the package's bart_soft
# options, SoftSampler, bart_soft_varying and bart_soft_partial_linear
# against SoftBart 1.0.3. Long chains; run outside `Pkg.test()`.
#
#     julia +1.13 --project=test/reference/runner -e 'using Pkg; Pkg.instantiate()'
#     julia +1.13 -t 4 --project=test/reference/runner \
#         test/reference/run_softbart_addendum1_equivalence.jl
#
# Options:
#     --plan NAME      a plan of the manifest (default full); only the
#                      workloads that declare the plan are run
#     --only a,b       workload ids (default all)
#     --out DIR        output directory (default test/reference/results)
#     --processes K    engine R processes per workload (default 4)
#     --label NAME     suffix of the summary file (default the plan name)
#
# Writes DIR/summary-softbart-addendum1-<label>.json with every comparison,
# its per-functional differences, standard errors, margins and diagnostics,
# and the predictions the manifest declared. The engine's working files go to
# DIR/records/softbart-addendum1/ (git-ignored). Nothing here chooses a
# threshold: the manifest does.

using BayesianAdditiveRegressionTrees
using Dates
using JSON
using SHA

include(joinpath(dirname(@__DIR__), "parity_support.jl"))
include(joinpath(@__DIR__, "oracle_runner.jl"))
include(joinpath(@__DIR__, "softbart_addendum1_equivalence.jl"))

function main(args)
    plan = "full"
    selected = nothing
    out = joinpath(@__DIR__, "results")
    processes = 4
    label = nothing
    i = 1
    while i <= length(args)
        if args[i] == "--plan"
            plan = args[i + 1]
        elseif args[i] == "--only"
            selected = Set(split(args[i + 1], ','))
        elseif args[i] == "--out"
            out = args[i + 1]
        elseif args[i] == "--processes"
            processes = parse(Int, args[i + 1])
        elseif args[i] == "--label"
            label = args[i + 1]
        else
            error("unknown option $(args[i])")
        end
        i += 2
    end
    label === nothing && (label = plan)
    M = SoftAddendum1Equivalence
    manifest = M.manifest()
    M.available() ||
        error("SoftBart 1.0.3 is not installed (test/reference/setup.sh, WITH_SOFTBART)")
    seed_label = parse(Int, only(manifest[plan]["seed_labels"]))
    results = Any[]
    for entry in manifest["workloads"]
        selected === nothing || entry["id"] in selected || continue
        if !haskey(get(entry, "plans", Dict()), plan)
            println(
                stderr, "skipping ", entry["id"], ": the manifest declares no plan ", plan,
                " for it"
            )
            continue
        end
        println(stderr, "running ", entry["id"], " (", plan, ") at ", now(UTC))
        result = M.compare_workload(
            entry, plan, seed_label,
            joinpath(out, "records", "softbart-addendum1"); manifest = manifest, processes
        )
        for (name, comparison) in result["comparisons"]
            println(
                stderr, "  ", name, ": ", comparison["verdict"], " ", comparison["counts"],
                " (", result["seconds"], " s)"
            )
            for row in comparison["functionals"]
                println(
                    stderr, "    ", rpad(row["functional"], 26), rpad(row["verdict"], 20),
                    "package ", round(row["package"]["mean"]; sigdigits = 5), " engine ",
                    round(row["softbart"]["mean"]; sigdigits = 5), " delta ", row["delta"],
                    " se ", row["combined_mcse"], " bound ", row["bound"], " rhat ",
                    row["package"]["rhat_rank_split"], " / ", row["softbart"]["rhat_rank_split"]
                )
            end
        end
        push!(results, result)
        mkpath(out)
        path = joinpath(out, "summary-softbart-addendum1-$label.json")
        open(path, "w") do io
            JSON.print(
                io, Dict(
                    "manifest" => "test/reference/softbart-addendum1-manifest.json",
                    "plan" => plan, "seed_label" => seed_label, "written" => string(now(UTC)),
                    "julia" => string(VERSION), "threads" => Threads.nthreads(),
                    "engine_processes" => processes, "engine" => "SoftBart 1.0.3",
                    "results" => results
                ), 1
            )
        end
        println(stderr, "wrote ", path)
    end
    return
end

main(ARGS)
