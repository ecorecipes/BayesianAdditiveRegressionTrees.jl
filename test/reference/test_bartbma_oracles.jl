# Reference suite for M9 (BART-BMA, approximate): bart_bma against bartBMA
# 1.0 on the workloads of test/reference/bartbma-comparison-manifest.json.
# The method is deterministic, so the whole declared comparison runs here; a
# criterion with a predicted pass must not fail. Without bartBMA 1.0 the
# suite is skipped (an error with BART_REQUIRE_REFERENCE=true).

include(joinpath(_TESTDIR, "reference", "bartbma_comparison.jl"))

@testset "M9 oracles: bartBMA 1.0 (predictive comparison)" begin
    if !BMAComparison.available()
        REFERENCE_MODE.required && error("bartBMA 1.0 is required but not installed")
        @info "bartBMA 1.0 is not installed; the M9 BART-BMA comparisons are skipped"
    else
        manifest = BMAComparison.manifest()
        output = let dir = get(ENV, "BART_REFERENCE_OUTPUT", "")
            isempty(dir) ? mktempdir() : mkpath(dir)
        end
        for entry in manifest["workloads"]
            @testset "$(entry["id"])" begin
                r = BMAComparison.compare_workload(entry, joinpath(output, "bartbma");
                    manifest = manifest)
                @test r["engine_version"] == "1.0"
                for (criterion, prediction) in entry["expected"]
                    prediction == "pass" && @test r["verdicts"][criterion] == "pass"
                end
                println(stderr, "  bartBMA oracle ", entry["id"], ": ", r["verdicts"])
            end
        end
    end
end
