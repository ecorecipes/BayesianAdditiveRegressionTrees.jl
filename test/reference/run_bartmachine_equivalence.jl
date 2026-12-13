# The plans of test/reference/bartmachine-equivalence-manifest.json: the MIA
# model against bartMachine 1.4.2, outside Pkg.test().
#
#     julia +1.13 -t 8 --project=test/reference/runner \
#         test/reference/run_bartmachine_equivalence.jl [plan] [--checks]
#
# `plan` is "full" (default), "short", "long", "long2" or "selection_frequency";
# `--checks` also runs the declared selection and interaction agreement checks.
# "selection_frequency" (amendment 3) runs only the repeated selection of the
# manifest's key `selection_frequency`, on both sides, and none of the screen.
# Writes test/reference/results/summary-bartmachine-<plan>.json; engine
# records go to test/reference/results/records/bartmachine/ (git-ignored).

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
out = joinpath(@__DIR__, "results")
records = joinpath(out, "records", "bartmachine")
if plan == "selection_frequency"
    spec = manifest["selection_frequency"]
    entry = only(e for e in manifest["workloads"] if e["id"] == spec["workload"])
    println(
        stderr, "selection frequency on ", entry["id"], ", ", spec["repetitions"],
        " repetitions a side, at ", now(UTC)
    )
    result = BMEquivalence.selection_frequency(entry, records; manifest = manifest)
    c = result["comparison"]
    for t in BMEquivalence.SELECTION_METHODS
        println(
            stderr, "  ", rpad(t, 12), c["methods"][t]["verdict"], " ",
            c["methods"][t]["counts"], " (expected ", c["methods"][t]["expected"], ")"
        )
    end
    for row in c["rows"]
        println(
            stderr, "    ", rpad(row["method"], 12), rpad(row["column"], 5),
            " julia ", row["julia"], " engine ", row["engine"], " interval (",
            round(row["lower"]; digits = 4), ", ", round(row["upper"]; digits = 4), ") ",
            row["verdict"]
        )
    end
    summary = Dict{String, Any}(
        "manifest" => "test/reference/bartmachine-equivalence-manifest.json",
        "plan" => plan, "declared_by" => spec["declared_by"], "written" => string(now(UTC)),
        "julia" => string(VERSION), "threads" => Threads.nthreads(),
        "engine" => "bartMachine 1.4.2", "selection_frequency" => result
    )
    mkpath(out)
    path = joinpath(out, "summary-bartmachine-$plan.json")
    open(io -> JSON.print(io, summary, 1), path, "w")
    println(stderr, "wrote ", path)
    exit(0)
end
seed_label = only(manifest["plans"][plan]["seed_labels"])
results = Any[]
for entry in manifest["workloads"]
    println(stderr, "running ", entry["id"], " (", plan, ") at ", now(UTC))
    result = BMEquivalence.compare_workload(entry, plan, seed_label, records; manifest = manifest)
    c = result["comparison"]
    println(
        stderr, "  ", c["verdict"], " ", c["counts"], " engine ",
        round(result["engine_seconds"]; digits = 1), " s, julia ",
        round(result["julia_seconds"]; digits = 1), " s"
    )
    for row in c["functionals"]
        println(
            stderr, "    ", rpad(row["functional"], 30), rpad(row["verdict"], 20),
            "delta ", row["delta"], " se ", row["combined_mcse"], " statistic ", row["statistic"]
        )
    end
    push!(results, result)
end
summary = Dict{String, Any}(
    "manifest" => "test/reference/bartmachine-equivalence-manifest.json",
    "plan" => plan, "seed_label" => seed_label, "written" => string(now(UTC)),
    "julia" => string(VERSION), "threads" => Threads.nthreads(), "engine" => "bartMachine 1.4.2",
    "results" => results
)
if checks
    byid = Dict(e["id"] => e for e in manifest["workloads"])
    sel = manifest["selection"]
    println(stderr, "selection check at ", now(UTC))
    summary["selection"] = BMEquivalence.selection_check(
        byid[sel["workload"]],
        sel["seed_label"], records; manifest = manifest
    )
    println(stderr, "  ", JSON.json(summary["selection"]["agree"]))
    inter = manifest["interaction"]
    println(stderr, "interaction check at ", now(UTC))
    summary["interaction"] = BMEquivalence.interaction_check(
        byid[inter["workload"]],
        inter["seed_label"], records; manifest = manifest
    )
    println(
        stderr, "  agree ", summary["interaction"]["agree"], " engine ",
        summary["interaction"]["engine_top"], " julia ", summary["interaction"]["julia_top"]
    )
end
mkpath(out)
path = joinpath(out, "summary-bartmachine-$plan.json")
open(io -> JSON.print(io, summary, 1), path, "w")
println(stderr, "wrote ", path)
