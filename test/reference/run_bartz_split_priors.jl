# The P2 screen of the fixed-depth model's split priors and sampled leaf
# scale against bartz 0.14.0 (test/reference/bartz-split-priors-manifest.json),
# outside Pkg.test:
#
#     test/reference/setup_bartz.sh
#     julia +1.13 --project=<an environment with the package, JSON, SHA,
#         StableRNGs, MCMCDiagnosticTools and Statistics> \
#         test/reference/run_bartz_split_priors.jl [plan] [output directory] [workload]
#
# `plan` is "screen" (default) or a plan added by an amendment. Writes the
# comparison of every workload the plan runs to
# <output>/bartz-split-priors-<plan>.json and a summary to
# test/reference/results/summary-bartz-split-priors-<plan>.json. `workload`,
# if given, runs that workload alone and names both records with
# `-<workload>` after the plan; seeds, lengths and margins are the plan's and
# the seeds depend on the seed label alone, so a workload gives the same
# result alone as inside the whole plan.

const _TESTDIR = dirname(@__DIR__)
using BayesianAdditiveRegressionTrees, JSON, SHA, StableRNGs
include(joinpath(_TESTDIR, "parity_support.jl"))
include(joinpath(_TESTDIR, "reference", "oracle_runner.jl"))
include(joinpath(_TESTDIR, "reference", "bartz_fixed_depth.jl"))
include(joinpath(_TESTDIR, "reference", "bartz_split_priors.jl"))

plan = length(ARGS) >= 1 ? ARGS[1] : "screen"
output = length(ARGS) >= 2 ? mkpath(ARGS[2]) : mktempdir()
BartzFixedDepth.available() || error("bartz 0.14.0 is not installed (test/reference/setup_bartz.sh)")
manifest = BartzSplitPriors.manifest()
only = length(ARGS) >= 3 && !isempty(ARGS[3]) ? ARGS[3] : nothing
entries = BartzSplitPriors.workloads_for(manifest, plan)
if only !== nothing
    ids = [entry["id"] for entry in entries]
    only in ids || error("plan $plan has no workload $only; its workloads are $(join(ids, ", "))")
    entries = [entry for entry in entries if entry["id"] == only]
end
suffix = only === nothing ? plan : "$plan-$only"
results = Any[]
for label in manifest[plan]["seed_labels"], entry in entries
    result = BartzSplitPriors.compare_workload(
        entry, plan, parse(Int, label);
        dir = mkpath(joinpath(output, entry["id"])), manifest = manifest
    )
    result["data_sha256"] == entry["data_sha256"] ||
        error("data digest of $(entry["id"]) differs from the declared one")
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
            (row["package"]["rhat_rank_split"], row["bartz"]["rhat_rank_split"]), ", ess ",
            (row["package"]["ess_bulk"], row["bartz"]["ess_bulk"])
        )
    end
    flush(stdout)
    push!(results, result)
end
record = Dict(
    "manifest" => "test/reference/bartz-split-priors-manifest.json", "plan" => plan,
    "workload" => something(only, "all"), "results" => results
)
open(io -> JSON.print(io, record, 1), joinpath(output, "bartz-split-priors-$suffix.json"), "w")
summary = Dict(
    "manifest" => record["manifest"], "plan" => plan,
    "workload" => record["workload"], "results" => results,
    "machine" => Sys.MACHINE, "cpu" => Sys.cpu_info()[1].model,
    "julia" => string(VERSION), "threads" => Threads.nthreads()
)
results_dir = mkpath(joinpath(_TESTDIR, "reference", "results"))
open(
    io -> JSON.print(io, summary, 1),
    joinpath(results_dir, "summary-bartz-split-priors-$suffix.json"), "w"
)
println("written ", joinpath(results_dir, "summary-bartz-split-priors-$suffix.json"))
