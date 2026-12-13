# Reference suite for M9 (soft trees): the package's bart_soft against
# SoftBart 1.0.3 on the workloads of test/reference/m9-softbart-manifest.json,
# short plan, and, for the one-tree workloads, both against the exact
# posterior. The test checks that the engine reports the settings requested
# and that no functional with a predicted pass fails; every verdict is
# written to m9-softbart-oracles-short.json. The full plan is run by
# test/reference/run_m9_softbart_equivalence.jl. Without SoftBart at its
# pinned release the suite is skipped (an error with
# BART_REQUIRE_REFERENCE=true).

include(joinpath(_TESTDIR, "reference", "m9_softbart_equivalence.jl"))

# The group of a functional name: "f", "sigma2", "tree_size" or "variable_count".
m9o_group(name) = startswith(name, "f(") ? "f" :
    startswith(name, "variable_count") ? "variable_count" : name

@testset "M9 oracles: SoftBart 1.0.3 (short plan)" begin
    if !M9SoftEquivalence.available()
        REFERENCE_MODE.required && error("SoftBart 1.0.3 is required but not installed")
        @info "SoftBart 1.0.3 is not installed; the M9 soft-tree comparisons are skipped"
    else
        manifest = M9SoftEquivalence.manifest()
        seed_label = parse(Int, only(manifest["short"]["seed_labels"]))
        output = let dir = get(ENV, "BART_REFERENCE_OUTPUT", "")
            isempty(dir) ? mktempdir() : mkpath(dir)
        end
        results = Any[]
        for entry in manifest["workloads"]
            # Workloads added by an amendment for the long plans only.
            haskey(get(entry, "plans", Dict()), "short") || continue
            @testset "$(entry["id"])" begin
                result = M9SoftEquivalence.compare_workload(
                    entry, "short", seed_label,
                    joinpath(output, "m9-softbart"); manifest = manifest
                )
                realized = result["realized"]
                model = entry["model"]
                @test realized["version"] == "1.0.3"
                @test parse(Int, realized["ndraws"]) == result["nsave"]
                if entry["kind"] == "probit"
                    y = M9SoftEquivalence.workload(entry).y
                    @test parse(Float64, realized["offset"]) ≈
                        BayesianAdditiveRegressionTrees._normal_quantile(sum(y) / length(y))
                    @test parse(Float64, realized["sigma_mu_first"]) > 0
                else
                    @test parse(Float64, realized["sigma"]) == model["sigma_hat"]
                    @test parse(Float64, realized["sigma_mu"]) == model["sigma_mu"]
                    @test parse(Float64, realized["gamma"]) == model["alpha"]
                    @test parse(Float64, realized["beta"]) == model["beta"]
                    @test parse(Float64, realized["width"]) == model["width"]
                    @test parse(Float64, realized["tau_rate"]) == model["tau_rate"]
                    @test parse(Int, realized["num_tree"]) == model["ntrees"]
                    @test parse(Float64, realized["temperature"]) == 1
                    @test parse(Int, realized["num_gibbs"]) ==
                        result["burn"] + result["thin"] * result["nsave"]
                end
                worst = 0.0
                for (name, comparison) in result["comparisons"]
                    expected = entry["expected"][name]["short"]
                    for row in comparison["functionals"]
                        if get(expected, m9o_group(row["functional"]), "none") == "pass"
                            @test row["verdict"] != "fail"
                        end
                        worst = max(worst, something(row["statistic"], 0.0))
                    end
                    println(
                        stderr, "  M9 oracle ", entry["id"], " ", name, ": ",
                        comparison["verdict"], " ", comparison["counts"]
                    )
                end
                push!(results, result)
            end
        end
        open(joinpath(output, "m9-softbart-oracles-short.json"), "w") do io
            JSON.print(
                io, Dict(
                    "manifest" => "test/reference/m9-softbart-manifest.json",
                    "plan" => "short", "seed_label" => seed_label, "results" => results
                ), 1
            )
        end
    end
end
