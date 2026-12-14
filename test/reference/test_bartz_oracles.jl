# Reference suite for M9 "Fixed-depth and GPU": the fixed-depth model against
# bartz 0.14.0, the engine it was ported from (test/reference/bartz_fixed_depth.jl).
#
# - P0 kernel parity, in Float32 on identical inputs. The gates are those of
#   design note plan/parity-mode: identical bits where only + - * / sqrt are
#   involved, at most 1 ULP where one transcendental is. Two recorded
#   divergences (design note parity/bartz-fixed-depth) have their own bounds:
#   the normalizing sum of bartz's grow choice is XLA's `cumsum`, whose
#   summation order is not the package's sequential one (observed at most
#   2 ULP); and the likelihood ratio inherits the 1 ULP of its `log` through
#   cancellation, so it is checked whole (at most 2 ULP) and with bartz's log
#   term substituted (identical bits).
# - P2: the short plan of test/reference/bartz-equivalence-manifest.json; no
#   functional with a predicted pass may fail. The full plan is run by
#   test/reference/run_bartz_equivalence.jl.
#
# Needs the environment of test/reference/setup_bartz.sh (or
# BART_BARTZ_PYTHON); without it the suite is skipped, and with
# BART_REQUIRE_REFERENCE=true its absence is an error.

include(joinpath(_TESTDIR, "reference", "bartz_fixed_depth.jl"))

bartz_group(name) = startswith(name, "f(") ? "f" :
    startswith(name, "tree_size") ? "tree_size" : name

@testset "M9 oracles: bartz 0.14.0" begin
    if !BartzFixedDepth.available()
        REFERENCE_MODE.required && error(
            "bartz 0.14.0 is required but not installed " *
                "(test/reference/setup_bartz.sh)"
        )
        @info "bartz 0.14.0 is not installed; the M9 comparisons are skipped"
    else
        output = let dir = get(ENV, "BART_REFERENCE_OUTPUT", "")
            isempty(dir) ? mktempdir() : mkpath(dir)
        end
        @testset "P0 kernel parity (Float32)" begin
            report = BartzFixedDepth.p0_run(; dir = mkpath(joinpath(output, "bartz-p0")))
            @test report["bartz_version"] == "0.14.0"
            kernels = report["kernels"]
            exact = (
                "split_range", "num_available", "grow_choice", "grow_num_prunable",
                "prune_choice", "prune_prob_choose", "prune_partial_ratio",
                "grow_partial_ratio_given_prob", "likelihood_variance_terms",
                "likelihood_given_log_term", "leaf_value", "forest_value", "leaf_index",
            )
            one_log = ("complete_ratio", "log_trans_prior", "likelihood_log_term")
            for name in exact
                @test kernels[name]["count"] > 0
                @test kernels[name]["mismatches"] == 0
            end
            for name in one_log
                @test kernels[name]["count"] > 0
                @test kernels[name]["max_ulp"] <= 1
            end
            # Recorded divergences (see the header).
            @test kernels["grow_prob_choose"]["max_ulp"] <= 2
            @test kernels["grow_partial_ratio"]["max_ulp"] <= 1
            @test kernels["log_likelihood_ratio"]["max_ulp"] <= 2
            # Backlog gap 7: real precision totals (error scales) and the
            # blocked mass of the sparse prior's augmentation. bartz computes
            # the blocked mass in float32 with its top-k bookkeeping, the
            # package in Float64 directly: compared by relative difference.
            for name in (
                    "weighted_likelihood_variance_terms", "weighted_leaf_value",
                    "blocked_set",
                )
                @test kernels[name]["count"] > 0
                @test kernels[name]["mismatches"] == 0
            end
            @test kernels["weighted_log_likelihood_ratio"]["count"] > 0
            @test kernels["weighted_log_likelihood_ratio"]["max_ulp"] <= 2
            @test kernels["blocked_mass"]["count"] > 0
            @test kernels["blocked_mass"]["max_relative_difference"] <= 1.0e-5
            println(
                stderr, "  bartz P0 blocked mass: ", kernels["blocked_mass"]["count"],
                " compared, max relative difference ",
                kernels["blocked_mass"]["max_relative_difference"]
            )
            for (name, k) in sort(collect(kernels); by = first)
                println(
                    stderr, "  bartz P0 ", rpad(name, 30), k["count"], " compared, ",
                    k["mismatches"], " differ, max ", k["max_ulp"], " ULP"
                )
            end
            open(joinpath(output, "bartz-p0.json"), "w") do io
                JSON.print(io, report, 1)
            end
        end
        @testset "P2 short plan" begin
            manifest = BartzFixedDepth.manifest()
            seed_label = parse(Int, only(manifest["short"]["seed_labels"]))
            results = Any[]
            for entry in BartzFixedDepth.workloads_for(manifest, "short")
                @testset "$(entry["id"])" begin
                    result = BartzFixedDepth.compare_workload(
                        entry, "short", seed_label;
                        dir = mkpath(joinpath(output, "bartz-p2", entry["id"])),
                        manifest = manifest
                    )
                    @test result["data_sha256"] == entry["data_sha256"]
                    @test result["bartz_version"] == "0.14.0"
                    expected = entry["expected"]["short"]
                    for row in result["comparison"]["functionals"]
                        if get(expected, bartz_group(row["functional"]), "none") == "pass"
                            @test row["verdict"] != "fail"
                        end
                    end
                    println(
                        stderr, "  bartz P2 ", entry["id"], ": ",
                        result["comparison"]["verdict"], " ", result["comparison"]["counts"]
                    )
                    push!(results, result)
                end
            end
            open(joinpath(output, "bartz-p2-short.json"), "w") do io
                JSON.print(
                    io, Dict(
                        "manifest" => "test/reference/bartz-equivalence-manifest.json",
                        "plan" => "short", "seed_label" => seed_label, "results" => results
                    ), 1
                )
            end
        end
    end
end
