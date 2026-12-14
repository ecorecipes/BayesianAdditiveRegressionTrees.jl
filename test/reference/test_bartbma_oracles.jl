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
                r = BMAComparison.compare_workload(
                    entry, joinpath(output, "bartbma");
                    manifest = manifest
                )
                @test r["engine_version"] == "1.0"
                for (criterion, prediction) in entry["expected"]
                    prediction == "pass" && @test r["verdicts"][criterion] == "pass"
                end
                println(stderr, "  bartBMA oracle ", entry["id"], ": ", r["verdicts"])
            end
        end
        # Score parity (gap 20): the engine's own models rescored by the
        # package. The manifest declares criteria but no predictions; the
        # verdicts below are those of the first run (2026-12-01,
        # design note parity/bartbma), asserted so that any change, in either
        # direction, is seen. Two are failures on record: the median of the
        # exact interval of a single model differs from the engine's by about
        # 1e-8 on the transformed scale (the lower and upper bounds agree to
        # 2e-10), and the scores of the engine's models on the probit
        # workload are not reproduced (relative 2.6e-3; the same on that
        # 0/1 response through bartBMA's Gaussian path). On sp_spike_beta_n60
        # the engine stops without a model.
        recorded = Dict(
            "sp_step_n60" => Dict("lambda" => "pass", "bic" => "pass", "interval" => "fail"),
            "sp_friedman_grid_n100" => Dict(
                "lambda" => "pass", "bic" => "pass",
                "interval" => "fail"
            ),
            "sp_probit_n80" => Dict("lambda" => "pass", "bic" => "fail"),
            "sp_spike_beta_n60" => nothing,
            "sp_spike_fixed_n60" => Dict(
                "lambda" => "pass", "bic" => "pass",
                "interval" => "pass"
            ),
            "sp_ite_n100" => Dict(
                "lambda" => "pass", "bic" => "pass",
                "treatment_effects" => "pass"
            ),
            "sp_spike_beta_grid_n60" => Dict(
                "lambda" => "pass", "bic" => "pass",
                "interval" => "pass"
            )
        )
        for entry in manifest["score_parity"]["workloads"]
            @testset "score parity $(entry["id"])" begin
                expected = recorded[entry["id"]]
                if expected === nothing
                    err = try
                        BMAComparison.score_workload(
                            entry, joinpath(output, "bartbma");
                            manifest = manifest
                        )
                        nothing
                    catch e
                        sprint(showerror, e)
                    end
                    @test err !== nothing && occursin("No trees can be grown", err)
                else
                    r = BMAComparison.score_workload(
                        entry, joinpath(output, "bartbma");
                        manifest = manifest
                    )
                    @test r["verdicts"] == expected
                    println(stderr, "  bartBMA score parity ", entry["id"], ": ", r["verdicts"])
                end
            end
        end
    end
end
