# Reference suite for M9 (bartMachine features): the MIA model against
# bartMachine 1.4.2 on the workloads of
# test/reference/bartmachine-equivalence-manifest.json, short plan. The test
# checks that the engine reports the settings requested and that no
# functional with a predicted pass fails; the selection and interaction
# agreement checks are run by run_bartmachine_equivalence.jl only (they take
# minutes). Without bartMachine 1.4.2 (and a JDK) the suite is skipped, an
# error with BART_REQUIRE_REFERENCE=true.

include(joinpath(_TESTDIR, "reference", "bartmachine_equivalence.jl"))

bmo_group(name) = startswith(name, "f(") ? "f" :
    startswith(name, "variable_count") ? "variable_count" : name

# The interval and rule of amendment 3 (selection frequency), which need no
# engine: Newcombe's (1998, Table II, method 10) published 95% intervals, and
# the three verdicts.
@testset "bartMachine selection frequency: Newcombe interval and rule" begin
    z95 = 1.959963984540054
    for (xa, na, xb, nb, lo, hi) in (
            (56, 70, 48, 80, 0.0524, 0.3339),
            (9, 10, 3, 10, 0.1705, 0.809),
            (5, 56, 0, 29, -0.0381, 0.1926),
            (0, 10, 0, 20, -0.1611, 0.2775),
        )
        l, u = BMEquivalence.newcombe(xa, na, xb, nb, z95)
        @test round(l; digits = 4) == lo
        @test round(u; digits = 4) == hi
    end
    @test BMEquivalence.frequency_verdict(-0.1, 0.1, 0.15) == "pass"
    @test BMEquivalence.frequency_verdict(-0.1, 0.2, 0.15) == "inconclusive"
    @test BMEquivalence.frequency_verdict(0.16, 0.4, 0.15) == "fail"
    @test BMEquivalence.frequency_verdict(-0.4, -0.16, 0.15) == "fail"
    spec = BMEquivalence.manifest()["selection_frequency"]
    labels = BMEquivalence.frequency_seed_labels(spec)
    @test length(labels) == spec["repetitions"] && allunique(labels)
end

@testset "M9 oracles: bartMachine 1.4.2 (short plan)" begin
    if !BMEquivalence.available()
        REFERENCE_MODE.required && error("bartMachine 1.4.2 is required but not installed")
        @info "bartMachine 1.4.2 is not installed; the M9 bartMachine comparisons are skipped"
    else
        manifest = BMEquivalence.manifest()
        seed_label = only(manifest["plans"]["short"]["seed_labels"])
        output = let dir = get(ENV, "BART_REFERENCE_OUTPUT", "")
            isempty(dir) ? mktempdir() : mkpath(dir)
        end
        for entry in manifest["workloads"]
            @testset "$(entry["id"])" begin
                result = BMEquivalence.compare_workload(
                    entry, "short", seed_label,
                    joinpath(output, "bartmachine"); manifest = manifest
                )
                realized = result["realized"]
                @test realized["version"] == "1.4.2"
                @test parse(Int, realized["ndraws"]) == result["nsave"]
                @test parse(Int, realized["nsigsq"]) == result["nsave"]
                @test split(realized["columns"], ',') == result["julia_columns"]
                expected = entry["expected"]["short"]
                for row in result["comparison"]["functionals"]
                    if get(expected, bmo_group(row["functional"]), "none") == "pass"
                        @test row["verdict"] != "fail"
                    end
                end
                println(
                    stderr, "  bartMachine oracle ", entry["id"], ": ",
                    result["comparison"]["verdict"], " ", result["comparison"]["counts"]
                )
            end
        end
    end
end
