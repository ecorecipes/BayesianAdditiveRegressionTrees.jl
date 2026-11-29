# The plans of test/reference/bartmachine-equivalence-manifest.json: the MIA
# model against bartMachine 1.4.2, outside Pkg.test().
#
#     julia +1.13 -t 8 --project=test/reference/runner \
#         test/reference/run_bartmachine_equivalence.jl [plan] [--checks]
#
# `plan` is "full" (default), "short", "long" or "long2"; `--checks` also runs the declared
# selection and interaction agreement checks. Writes
# test/reference/results/summary-bartmachine-<plan>.json; engine records go to
# test/reference/results/records/bartmachine/ (git-ignored).

using BayesianAdditiveRegressionTrees, Dates, JSON, SHA, StableRNGs
const _TESTDIR = dirname(@__DIR__)
include(joinpath(_TESTDIR, "parity_support.jl"))
include(joinpath(@__DIR__, "oracle_runner.jl"))
include(joinpath(@__DIR__, "bartmachine_equivalence.jl"))

positional = filter(a -> !startswith(a, "--"), ARGS)
plan = isempty(positional) ? "full" : positional[1]
checks = "--checks" in ARGS
BMEquivalence.available() || error("bartMachine 1.4.2 is not installed (test/reference/setup.sh)")
manifest = BMEquivalence.manifest()
seed_label = only(manifest["plans"][plan]["seed_labels"])
out = joinpath(@__DIR__, "results")
records = joinpath(out, "records", "bartmachine")
results = Any[]
for entry in manifest["workloads"]
    println(stderr, "running ", entry["id"], " (", plan, ") at ", now(UTC))
    result = BMEquivalence.compare_workload(entry, plan, seed_label, records; manifest = manifest)
    c = result["comparison"]
    println(stderr, "  ", c["verdict"], " ", c["counts"], " engine ",
        round(result["engine_seconds"]; digits = 1), " s, julia ",
        round(result["julia_seconds"]; digits = 1), " s")
    for row in c["functionals"]
        println(stderr, "    ", rpad(row["functional"], 30), rpad(row["verdict"], 20),
            "delta ", row["delta"], " se ", row["combined_mcse"], " statistic ", row["statistic"])
    end
    push!(results, result)
end
summary = Dict{String,Any}("manifest" => "test/reference/bartmachine-equivalence-manifest.json",
    "plan" => plan, "seed_label" => seed_label, "written" => string(now(UTC)),
    "julia" => string(VERSION), "threads" => Threads.nthreads(), "engine" => "bartMachine 1.4.2",
    "results" => results)
if checks
    byid = Dict(e["id"] => e for e in manifest["workloads"])
    sel = manifest["selection"]
    println(stderr, "selection check at ", now(UTC))
    summary["selection"] = BMEquivalence.selection_check(byid[sel["workload"]],
        sel["seed_label"], records; manifest = manifest)
    println(stderr, "  ", JSON.json(summary["selection"]["agree"]))
    inter = manifest["interaction"]
    println(stderr, "interaction check at ", now(UTC))
    summary["interaction"] = BMEquivalence.interaction_check(byid[inter["workload"]],
        inter["seed_label"], records; manifest = manifest)
    println(stderr, "  agree ", summary["interaction"]["agree"], " engine ",
        summary["interaction"]["engine_top"], " julia ", summary["interaction"]["julia_top"])
end
mkpath(out)
path = joinpath(out, "summary-bartmachine-$plan.json")
open(io -> JSON.print(io, summary, 1), path, "w")
println(stderr, "wrote ", path)
