# Reference suite for M9 "Multivariate and mixed outcomes": the fixed-depth
# model with vector leaves against bartz 0.14.0, the engine it was ported from
# (test/reference/bartz_multivariate.jl).
#
# - P0 kernel parity, in Float32 on identical inputs. The stabilized Cholesky
#   factor (only + - * / sqrt) must be identical bits. bartz's triangular
#   solves and einsums run in XLA/BLAS kernels whose summation order and use
#   of fused multiply-adds the package does not reproduce, and several
#   results come from cancellation, so the other kernels are gated by the
#   scaled error |a - e| / (eps * scale), scale the magnitude the result is
#   computed from (design note parity/bartz-multivariate): at most 8, twice
#   the forward-error bound (K + 1) eps * scale of a sum of K + 1 <= 4 terms
#   (K <= 3). The default priors are summed over up to 400 Float32 rows by
#   bartz and in Float64 by the package: at most n = 400. These bounds were
#   set from those error bounds after the first comparison (observed at most
#   2.92 and 7.48), and are recorded as divergences, not as parity.
# - P2: the short plan of test/reference/bartz-multivariate-manifest.json;
#   no functional with a predicted pass may fail. The full plan is run by
#   test/reference/run_bartz_multivariate.jl.
#
# Needs the environment of test/reference/setup_bartz.sh (or
# BART_BARTZ_PYTHON); without it the suite is skipped, and with
# BART_REQUIRE_REFERENCE=true its absence is an error.

isdefined(Main, :BartzFixedDepth) ||
    include(joinpath(_TESTDIR, "reference", "bartz_fixed_depth.jl"))
include(joinpath(_TESTDIR, "reference", "bartz_multivariate.jl"))

@testset "M9 oracles: bartz 0.14.0, multivariate and mixed outcomes" begin
    if !BartzMultivariate.available()
        REFERENCE_MODE.required && error(
            "bartz 0.14.0 is required but not installed " *
                "(test/reference/setup_bartz.sh)"
        )
        @info "bartz 0.14.0 is not installed; the M9 multivariate comparisons are skipped"
    else
        output = let dir = get(ENV, "BART_REFERENCE_OUTPUT", "")
            isempty(dir) ? mktempdir() : mkpath(dir)
        end
        @testset "P0 kernel parity (Float32)" begin
            report = BartzMultivariate.p0_run(; dir = mkpath(joinpath(output, "bartz-mv-p0")))
            @test report["bartz_version"] == "0.14.0"
            kernels = report["kernels"]
            for (name, k) in kernels
                @test k["count"] > 0
            end
            @test kernels["chol"]["mismatches"] == 0
            @test kernels["wishart_replica_equal"]["mismatches"] == 0
            for name in (
                    "leaf_mean_factor", "leaf_logdet", "leaf_centered", "leaf_value",
                    "leaf_value_given_terms", "log_sqrt_term_given_logdets",
                    "log_likelihood_ratio", "log_likelihood_ratio_given_terms",
                    "wishart_given_bartlett",
                )
                @test kernels[name]["max_scaled"] <= 8
            end
            for name in (
                    "prior_offset", "prior_leaf_precision", "prior_leaf_rate",
                    "prior_error_rate", "prior_error_precision",
                )
                @test kernels[name]["max_scaled"] <= 400
            end
            for (name, k) in sort(collect(kernels); by = first)
                println(
                    stderr, "  bartz MV P0 ", rpad(name, 34), k["count"], " compared, ",
                    k["mismatches"], " differ, max ", k["max_ulp"], " ULP, scaled ",
                    round(k["max_scaled"]; sigdigits = 3)
                )
            end
            open(joinpath(output, "bartz-mv-p0.json"), "w") do io
                JSON.print(io, report, 1)
            end
        end
        @testset "P2 short plan" begin
            manifest = BartzMultivariate.manifest()
            seed_label = parse(Int, only(manifest["short"]["seed_labels"]))
            results = Any[]
            for entry in manifest["workloads"]
                @testset "$(entry["id"])" begin
                    result = BartzMultivariate.compare_workload(
                        entry, "short", seed_label;
                        dir = mkpath(joinpath(output, "bartz-mv-p2", entry["id"])),
                        manifest = manifest
                    )
                    @test result["data_sha256"] == entry["data_sha256"]
                    @test result["bartz_version"] == "0.14.0"
                    expected = entry["expected"]["short"]
                    for row in result["comparison"]["functionals"]
                        if get(expected, row["group"], "none") == "pass"
                            @test row["verdict"] != "fail"
                        end
                    end
                    println(
                        stderr, "  bartz MV P2 ", entry["id"], ": ",
                        result["comparison"]["verdict"], " ", result["comparison"]["counts"]
                    )
                    push!(results, result)
                end
            end
            open(joinpath(output, "bartz-mv-p2-short.json"), "w") do io
                JSON.print(
                    io, Dict(
                        "manifest" => "test/reference/bartz-multivariate-manifest.json",
                        "plan" => "short", "seed_label" => seed_label, "results" => results
                    ), 1
                )
            end
        end
    end
end
