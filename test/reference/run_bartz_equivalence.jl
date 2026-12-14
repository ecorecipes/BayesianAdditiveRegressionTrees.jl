# The full plan of the M9 equivalence screen against bartz 0.14.0
# (test/reference/bartz-equivalence-manifest.json), outside Pkg.test:
#
#     test/reference/setup_bartz.sh
#     julia +1.13 --project=<an environment with the package, JSON, SHA,
#         StableRNGs, MCMCDiagnosticTools and Statistics> \
#         test/reference/run_bartz_equivalence.jl [plan] [output directory] [workload]
#
# `plan` is "full" (default), "short", "long" or "long2" (amendments 1 and 2),
# or "amendment3" (the Friedman workload with noise sd 3 alone). Writes the
# comparison of every workload the plan runs
# (BartzFixedDepth.workloads_for) to <output>/bartz-p2-<plan>.json and a summary without draws to
# test/reference/results/summary-bartz-<plan>.json; also runs the P0 kernel
# comparison and writes it next to the summary.
#
# `workload`, if given, is the id of one of the plan's workloads; only that
# workload is run, and the two records are named with `-<workload>` after the
# plan. This only splits a plan into separately runnable pieces (a hosted CI
# job has a 6-hour limit): seeds, lengths and margins are the plan's, and the
# seeds depend on the seed label alone, so a workload gives the same result
# alone as inside the whole plan.

const _TESTDIR = dirname(@__DIR__)
using BayesianAdditiveRegressionTrees, JSON, SHA, StableRNGs
include(joinpath(_TESTDIR, "parity_support.jl"))
include(joinpath(_TESTDIR, "reference", "oracle_runner.jl"))
include(joinpath(_TESTDIR, "reference", "bartz_fixed_depth.jl"))

plan = length(ARGS) >= 1 ? ARGS[1] : "full"
output = length(ARGS) >= 2 ? mkpath(ARGS[2]) : mktempdir()
BartzFixedDepth.available() || error("bartz 0.14.0 is not installed (test/reference/setup_bartz.sh)")
manifest = BartzFixedDepth.manifest()
only = length(ARGS) >= 3 && !isempty(ARGS[3]) ? ARGS[3] : nothing
entries = BartzFixedDepth.workloads_for(manifest, plan)
if only !== nothing
    ids = [entry["id"] for entry in entries]
    only in ids || error("plan $plan has no workload $only; its workloads are $(join(ids, ", "))")
    entries = [entry for entry in entries if entry["id"] == only]
end
suffix = only === nothing ? plan : "$plan-$only"
results = Any[]
for label in manifest[plan]["seed_labels"], entry in entries
    result = BartzFixedDepth.compare_workload(
        entry, plan, parse(Int, label);
        dir = mkpath(joinpath(output, entry["id"])), manifest = manifest
    )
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
    push!(results, result)
end
record = Dict(
    "manifest" => "test/reference/bartz-equivalence-manifest.json", "plan" => plan,
    "workload" => something(only, "all"), "results" => results
)
open(io -> JSON.print(io, record, 1), joinpath(output, "bartz-p2-$suffix.json"), "w")
p0 = BartzFixedDepth.p0_run(; dir = mkpath(joinpath(output, "p0")))
summary = Dict(
    "manifest" => record["manifest"], "plan" => plan,
    "workload" => record["workload"], "results" => results,
    "p0" => p0, "machine" => Sys.MACHINE, "cpu" => Sys.cpu_info()[1].model,
    "julia" => string(VERSION)
)
results_dir = mkpath(joinpath(_TESTDIR, "reference", "results"))
open(io -> JSON.print(io, summary, 1), joinpath(results_dir, "summary-bartz-$suffix.json"), "w")
println("written ", joinpath(results_dir, "summary-bartz-$suffix.json"))
