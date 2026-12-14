# Reference suite for M9 (particle Gibbs): the package's ParticleGibbsSampler
# against PyMC-BART 0.13.1 on the workloads of
# test/reference/m9-pymc-bart-manifest.json, short plan. The test checks that
# the engine reports the settings requested and that no functional with a
# predicted pass fails; every verdict is written to
# m9-pymc-bart-oracles-short.json. The full plan is run by
# test/reference/run_m9_pymc_bart_equivalence.jl. Without PyMC-BART at its
# pinned release (test/reference/setup_pymc_bart.sh) the suite is skipped (an
# error with BART_REQUIRE_REFERENCE=true).

include(joinpath(_TESTDIR, "reference", "m9_pymc_bart_equivalence.jl"))

m9p_group(name) = startswith(name, "f(") ? "f" : name

@testset "M9 oracles: PyMC-BART 0.13.1 (short plan)" begin
    if !M9PyMCEquivalence.available()
        REFERENCE_MODE.required && error(
            "PyMC-BART 0.13.1 is required but not installed " *
                "(test/reference/setup_pymc_bart.sh)"
        )
        @info "PyMC-BART 0.13.1 is not installed; the M9 particle-Gibbs comparisons are skipped"
    else
        manifest = M9PyMCEquivalence.manifest()
        seed_label = parse(Int, only(manifest["short"]["seed_labels"]))
        output = let dir = get(ENV, "BART_REFERENCE_OUTPUT", "")
            isempty(dir) ? mktempdir() : mkpath(dir)
        end
        results = Any[]
        for entry in manifest["workloads"]
            haskey(entry["margins"], "short") || continue
            @testset "$(entry["id"])" begin
                result = M9PyMCEquivalence.compare_workload(
                    entry, "short", seed_label,
                    joinpath(output, "m9-pymc-bart"); manifest = manifest
                )
                realized = result["realized"]
                model = entry["model"]
                @test realized["version"] == "0.13.1"
                @test realized["pymc"] == "6.4.0"
                @test realized["ntrees"] == model["ntrees"]
                @test realized["num_particles"] == model["nparticles"]
                @test realized["batch"] == [model["engine_batch"], model["engine_batch"]]
                @test realized["chains"] == result["chains"]
                @test realized["ndraws"] == result["nsave"]
                @test realized["tune"] == result["burn"]
                comparison = result["comparisons"]["package_vs_engine"]
                expected = entry["expected"]["package_vs_engine"]["short"]
                for row in comparison["functionals"]
                    if get(expected, m9p_group(row["functional"]), "none") == "pass"
                        @test row["verdict"] != "fail"
                    end
                end
                println(
                    stderr, "  M9 oracle ", entry["id"], " package_vs_engine: ",
                    comparison["verdict"], " ", comparison["counts"]
                )
                push!(results, result)
            end
        end
        open(joinpath(output, "m9-pymc-bart-oracles-short.json"), "w") do io
            JSON.print(
                io, Dict(
                    "manifest" => "test/reference/m9-pymc-bart-manifest.json",
                    "plan" => "short", "seed_label" => seed_label, "results" => results
                ), 1
            )
        end
    end
end
