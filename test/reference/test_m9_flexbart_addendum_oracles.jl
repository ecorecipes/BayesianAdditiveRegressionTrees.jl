# Reference suite for backlog gap 5: bart_flex's sparse Dirichlet prior,
# probit and logit outcomes and variance ensemble against flexBART 2.0.6 on
# the workloads of test/reference/m9-flexbart-addendum1-manifest.json, short
# plan. Each workload is run on both sides (the engine through
# test/reference/adapters/flexbart_m9.R) and screened by the manifest's rule.
# The test checks that the engine reports the settings requested and that no
# functional with a predicted pass fails; every verdict is written to
# m9-flexbart-addendum1-short.json. The full plan is run by
# test/reference/run_m9_flexbart.jl --manifest addendum1. Without flexBART at
# its pinned release the suite is skipped (an error with
# BART_REQUIRE_REFERENCE=true).

isdefined(@__MODULE__, :M9FlexBART) ||
    include(joinpath(_TESTDIR, "reference", "m9_flexbart.jl"))

# The functional group of a series name: f(...), variable_count(...) or the name.
m9a_group(name) = startswith(name, "f(") ? "f" :
    startswith(name, "variable_count(") ? "variable_count" : name

@testset "Gap 5 oracles: flexBART 2.0.6 sparse, binary, heteroskedastic (short plan)" begin
    if !M9FlexBART.available()
        REFERENCE_MODE.required && error("flexBART 2.0.6 is required but not installed")
        @info "flexBART 2.0.6 is not installed; the gap 5 comparisons are skipped"
    else
        manifest = M9FlexBART.manifest(M9FlexBART.ADDENDUM_MANIFEST_PATH)
        seed_label = parse(Int, only(manifest["short"]["seed_labels"]))
        output = let dir = get(ENV, "BART_REFERENCE_OUTPUT", "")
            isempty(dir) ? mktempdir() : mkpath(dir)
        end
        results = Any[]
        for entry in manifest["workloads"]
            @testset "$(entry["id"])" begin
                result = M9FlexBART.compare_workload(
                    entry, "short", seed_label,
                    joinpath(output, "m9-addendum1"); manifest = manifest
                )
                realized = result["realized"]
                model = entry["model"]
                @test realized["version"] == "2.0.6"
                @test parse(Int, realized["ndraws"]) == result["nsave"]
                engine_trees = vcat(
                    Int.(model["ntrees"]),
                    haskey(model, "variance_ntrees") ? [Int(model["variance_ntrees"])] : Int[]
                )
                @test parse.(Int, split(realized["ntrees"], ',')) == engine_trees
                @test realized["family"] == get(model, "family", "gaussian")
                @test realized["sparse"] == (get(model, "sparse", false) ? "TRUE" : "FALSE")
                if get(model, "family", "gaussian") == "gaussian"
                    data = M9FlexBART.workload(entry)
                    @test parse(Float64, realized["y_mean"]) ≈ sum(data.y) / length(data.y)
                    @test parse(Float64, realized["y_sd"]) ≈ BART._flex_sd(data.y)
                end
                comparison = result["comparison"]
                expected = entry["expected"]["short"]
                for row in comparison["functionals"]
                    if get(expected, m9a_group(row["functional"]), "none") == "pass"
                        @test row["verdict"] != "fail"
                    end
                end
                worst = maximum(
                    row -> something(row["statistic"], 0.0),
                    comparison["functionals"]
                )
                println(
                    stderr, "  gap 5 oracle ", entry["id"], ": ", comparison["verdict"],
                    " (worst statistic ", round(worst; digits = 3), ", ",
                    comparison["counts"], ")"
                )
                push!(results, result)
            end
        end
        open(joinpath(output, "m9-flexbart-addendum1-short.json"), "w") do io
            JSON.print(
                io, Dict(
                    "manifest" => "test/reference/m9-flexbart-addendum1-manifest.json",
                    "plan" => "short", "seed_label" => seed_label, "results" => results
                ), 1
            )
        end
    end
end
