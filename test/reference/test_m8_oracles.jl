# Reference suite for M8: the package against BART 2.9.10 on the workloads of
# test/reference/m8-equivalence-manifest.json, short plan. Each workload is
# run on both sides (the engine through test/reference/adapters/bart_r_m8.R,
# the package under the tree prior the approved wbart page states) and
# screened by the manifest's rule. The test checks that the engine reports
# the settings requested and that no functional with a predicted pass
# fails; every verdict is written to m8-oracles-short.json. The full plan is
# run by test/reference/run_m8_equivalence.jl. Without BART at its pinned
# release the suite is skipped (an error with BART_REQUIRE_REFERENCE=true).

include(joinpath(_TESTDIR, "reference", "m8_equivalence.jl"))

# The group of a functional name: "f", "sigma2" or "tree_size".
m8o_group(name) = startswith(name, "f(") ? "f" : name

@testset "M8 oracles: BART 2.9.10 (short plan)" begin
    available = "bart-r" in OracleRunner.available_engines()
    if !available
        REFERENCE_MODE.required && error("BART 2.9.10 is required but not installed")
        @info "BART 2.9.10 is not installed; the M8 comparisons are skipped"
    else
        manifest = M8Equivalence.manifest()
        seed_label = parse(Int, only(manifest["short"]["seed_labels"]))
        output = let dir = get(ENV, "BART_REFERENCE_OUTPUT", "")
            isempty(dir) ? mktempdir() : mkpath(dir)
        end
        results = Any[]
        for entry in manifest["workloads"]
            @testset "$(entry["id"])" begin
                result = M8Equivalence.compare_workload(
                    entry, "short", seed_label,
                    joinpath(output, "m8"); manifest = manifest
                )
                realized = result["realized"]
                data = M8Equivalence.workload(entry)
                # The engine reports what was requested.
                @test parse(Int, realized["ndraws"]) == result["nsave"]
                if haskey(data, :offset) && data.kind !== :aft
                    @test parse(Float64, realized["offset"]) == data.offset
                end
                data.kind === :aft && @test parse(Float64, realized["offset"]) ≈ data.offset
                if data.kind === :categorical
                    @test parse(Int, realized["K"]) == 3
                    reported = parse.(Float64, split(realized["offsets"], ','))
                    @test reported[1:length(data.offsets)] ≈ data.offsets
                end
                if data.kind in (:survival, :crisk, :recurrent)
                    @test parse.(Float64, split(realized["times"], ',')) ≈ data.grid_times
                end
                if data.kind === :crisk
                    @test parse(Float64, realized["offset"]) == data.offsets[1]
                    @test parse(Float64, realized["offset2"]) == data.offsets[2]
                    @test realized["grids_equal"] == "true"
                end
                data.kind === :recurrent && @test realized["tx_test_equal"] == "true"
                data.kind in (:aft, :weighted) &&
                    @test parse(Int, realized["nsigma"]) ==
                    result["burn"] + result["thin"] * result["nsave"]
                comparison = result["comparison"]
                expected = entry["expected"]["short"]
                for row in comparison["functionals"]
                    if get(expected, m8o_group(row["functional"]), "none") == "pass"
                        @test row["verdict"] != "fail"
                    end
                end
                worst = maximum(
                    row -> something(row["statistic"], 0.0),
                    comparison["functionals"]
                )
                println(
                    stderr, "  M8 oracle ", entry["id"], ": ", comparison["verdict"],
                    " (worst statistic ", round(worst; digits = 3), ", ",
                    comparison["counts"], ")"
                )
                push!(results, result)
            end
        end
        open(joinpath(output, "m8-oracles-short.json"), "w") do io
            JSON.print(
                io, Dict(
                    "manifest" => "test/reference/m8-equivalence-manifest.json",
                    "plan" => "short", "seed_label" => seed_label, "results" => results
                ), 1
            )
        end
    end
end
