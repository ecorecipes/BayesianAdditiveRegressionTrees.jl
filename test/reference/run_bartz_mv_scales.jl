# The P2 screen of the multivariate model's error scales against bartz 0.14.0
# (test/reference/bartz-mv-scales-manifest.json), outside Pkg.test:
#
#     test/reference/setup_bartz.sh
#     julia +1.13 --project=test/reference/runner \
#         test/reference/run_bartz_mv_scales.jl plan workload output
#     julia +1.13 --project=test/reference/runner \
#         test/reference/run_bartz_mv_scales.jl plan summary output
#
# The first form runs one workload of the manifest (its id, or "all") under
# `plan` (e.g. "full") and writes <output>/bartz-mv-scales-<plan>-<id>.json;
# workloads can run in separate processes. The second form collects those
# files into test/reference/results/summary-bartz-mv-scales-<plan>.json.

const _TESTDIR = dirname(@__DIR__)
using BayesianAdditiveRegressionTrees, JSON, SHA, StableRNGs
include(joinpath(_TESTDIR, "parity_support.jl"))
include(joinpath(_TESTDIR, "reference", "oracle_runner.jl"))
include(joinpath(_TESTDIR, "reference", "bartz_fixed_depth.jl"))
include(joinpath(_TESTDIR, "reference", "bartz_multivariate.jl"))
include(joinpath(_TESTDIR, "reference", "bartz_mv_scales.jl"))

length(ARGS) == 3 || error("usage: run_bartz_mv_scales.jl plan (workload id | all | summary) output")
plan, which, output = ARGS[1], ARGS[2], mkpath(ARGS[3])
manifest = BartzMVScales.manifest()
haskey(manifest, plan) || error("the manifest has no plan $(repr(plan))")
const MANIFEST_NAME = "test/reference/bartz-mv-scales-manifest.json"

if which == "summary"
    results = Any[]
    for entry in manifest["workloads"]
        local path = joinpath(output, "bartz-mv-scales-$plan-$(entry["id"]).json")
        isfile(path) || error("no result for workload $(entry["id"]) at $path")
        append!(results, JSON.parsefile(path)["results"])
    end
    summary = Dict(
        "manifest" => MANIFEST_NAME, "plan" => plan, "results" => results,
        "machine" => Sys.MACHINE, "cpu" => Sys.cpu_info()[1].model,
        "julia" => string(VERSION)
    )
    results_dir = mkpath(joinpath(_TESTDIR, "reference", "results"))
    path = joinpath(results_dir, "summary-bartz-mv-scales-$plan.json")
    open(io -> JSON.print(io, summary, 1), path, "w")
    println("written ", path)
else
    BartzMultivariate.available() ||
        error("bartz 0.14.0 is not installed (test/reference/setup_bartz.sh)")
    entries = which == "all" ? manifest["workloads"] :
        filter(e -> e["id"] == which, manifest["workloads"])
    isempty(entries) && error("no workload $(repr(which)) in the manifest")
    for entry in entries
        local results = Any[]
        for label in manifest[plan]["seed_labels"]
            result = BartzMVScales.compare_workload(
                entry, plan, parse(Int, label);
                dir = mkpath(joinpath(output, entry["id"])), manifest = manifest
            )
            result["data_sha256"] == entry["data_sha256"] ||
                error("the data of $(entry["id"]) do not match the declared digest")
            c = result["comparison"]
            println(
                entry["id"], " seed ", label, ": ", c["verdict"], " ", c["counts"],
                " (package ", round(result["package_seconds"]; digits = 1), " s, bartz ",
                round(result["bartz_seconds"]; digits = 1), " s)"
            )
            for row in c["functionals"]
                println(
                    "  ", rpad(row["functional"], 24), rpad(row["verdict"], 20), "delta ",
                    row["delta"], ", bound ", row["bound"], ", rhat ",
                    (row["package"]["rhat_rank_split"], row["bartz"]["rhat_rank_split"]),
                    ", ess ", (row["package"]["ess_bulk"], row["bartz"]["ess_bulk"])
                )
            end
            push!(results, result)
        end
        record = Dict("manifest" => MANIFEST_NAME, "plan" => plan, "results" => results)
        local path = joinpath(output, "bartz-mv-scales-$plan-$(entry["id"]).json")
        open(io -> JSON.print(io, record, 1), path, "w")
        println("written ", path)
    end
end
