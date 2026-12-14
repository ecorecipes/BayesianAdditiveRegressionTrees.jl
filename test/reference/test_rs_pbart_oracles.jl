# Reference suite for gap 31: `bart_sharded` against BART 2.9.10's `rs.pbart`
# on the workload of test/reference/rs-pbart-manifest.json, short plan. The
# engine runs first; the adapter reproduces its shard assignment and checks it
# against the engine's outputs; the package is fitted on that assignment and
# each shard's functionals are screened by the manifest's rule. The test
# checks the adapter's checks, the reported settings and that no functional
# with a predicted pass fails; every verdict is written to
# rs-pbart-oracles-short.json. The full plan is run by
# test/reference/run_rs_pbart_equivalence.jl. Without BART at its pinned
# release the suite is skipped (an error with BART_REQUIRE_REFERENCE=true).

include(joinpath(_TESTDIR, "reference", "rs_pbart_equivalence.jl"))

@testset "Gap 31 oracles: rs.pbart, BART 2.9.10 (short plan)" begin
    available = "bart-r" in OracleRunner.available_engines()
    if !available
        REFERENCE_MODE.required && error("BART 2.9.10 is required but not installed")
        @info "BART 2.9.10 is not installed; the rs.pbart comparison is skipped"
    else
        manifest = RsPbartEquivalence.manifest()
        seed_label = parse(Int, only(manifest["short"]["seed_labels"]))
        output = let dir = get(ENV, "BART_REFERENCE_OUTPUT", "")
            isempty(dir) ? mktempdir() : mkpath(dir)
        end
        results = Any[]
        for entry in manifest["workloads"]
            @testset "$(entry["id"])" begin
                result = RsPbartEquivalence.compare_workload(
                    entry, "short", seed_label,
                    joinpath(output, "rs-pbart"); manifest = manifest
                )
                realized = result["realized"]
                plan = manifest["short"]
                @test parse(Int, realized["ndraws"]) ==
                    Int(entry["shards"]) * plan["chains"] * plan["nsave"]
                @test parse(Float64, realized["offset"]) == 0.0
                @test realized["grids_equal"] == "true"
                @test parse(Float64, realized["check_prob"]) < 1.0e-12
                @test parse(Float64, realized["check_blocks"]) < 1.0e-12
                # stratrs balance: floor or ceiling of n / C per shard.
                n, C = Int(entry["n"]), Int(entry["shards"])
                @test all(s -> s in (fld(n, C), cld(n, C)), result["shard_sizes"])
                expected = entry["expected"]["short"]
                for row in result["comparison"]["functionals"]
                    group = startswith(row["functional"], "f(") ? "f" : "tree_size"
                    get(expected, group, "none") == "pass" && @test row["verdict"] != "fail"
                end
                worst = maximum(
                    row -> something(row["statistic"], 0.0),
                    result["comparison"]["functionals"]
                )
                println(
                    stderr, "  rs.pbart oracle ", entry["id"], ": ",
                    result["comparison"]["verdict"], " (worst statistic ",
                    round(worst; digits = 3), ", ", result["comparison"]["counts"], ")"
                )
                push!(results, result)
            end
        end
        open(joinpath(output, "rs-pbart-oracles-short.json"), "w") do io
            JSON.print(
                io, Dict(
                    "manifest" => "test/reference/rs-pbart-manifest.json",
                    "plan" => "short", "seed_label" => seed_label, "results" => results
                ), 1
            )
        end
    end
end
