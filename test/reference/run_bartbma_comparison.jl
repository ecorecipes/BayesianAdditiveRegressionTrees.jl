# The M9 BART-BMA predictive comparison of
# test/reference/bartbma-comparison-manifest.json, outside Pkg.test():
#
#     julia +1.13 --project=test/reference/runner test/reference/run_bartbma_comparison.jl
#
# Writes test/reference/results/summary-bartbma.json; engine records go to
# test/reference/results/records/bartbma/ (git-ignored).

using BayesianAdditiveRegressionTrees, Dates, JSON, SHA, StableRNGs
const _TESTDIR = dirname(@__DIR__)
include(joinpath(_TESTDIR, "parity_support.jl"))
include(joinpath(@__DIR__, "oracle_runner.jl"))
include(joinpath(@__DIR__, "bartbma_comparison.jl"))

BMAComparison.available() || error("bartBMA 1.0 is not installed (test/reference/setup.sh)")
manifest = BMAComparison.manifest()
out = joinpath(@__DIR__, "results")
results = Any[]
for entry in manifest["workloads"]
    println(stderr, "running ", entry["id"], " at ", now(UTC))
    r = BMAComparison.compare_workload(
        entry, joinpath(out, "records", "bartbma");
        manifest = manifest
    )
    println(stderr, "  ", JSON.json(r))
    push!(results, r)
end
scores = Any[]
for entry in manifest["score_parity"]["workloads"]
    println(stderr, "running ", entry["id"], " at ", now(UTC))
    r = try
        BMAComparison.score_workload(
            entry, joinpath(out, "records", "bartbma");
            manifest = manifest
        )
    catch err
        Dict{String, Any}(
            "workload" => entry["id"],
            "engine_error" => first(split(sprint(showerror, err), "\n"; limit = 3), 3)
        )
    end
    println(stderr, "  ", JSON.json(r))
    push!(scores, r)
end
mkpath(out)
path = joinpath(out, "summary-bartbma.json")
open(
    io -> JSON.print(
        io, Dict(
            "manifest" => "test/reference/bartbma-comparison-manifest.json",
            "written" => string(now(UTC)), "engine" => "bartBMA 1.0", "results" => results,
            "score_parity" => scores
        ), 1
    ),
    path, "w"
)
println(stderr, "wrote ", path)
