# M9: a sum of trees inside a Turing model (test/turing/test_turing.jl), run
# in its own environment because Turing 0.49 cannot be resolved together with
# the main test environment (its DynamicPPL bounds KernelAbstractions below
# 0.10). BART_SKIP_TURING=true skips it; the skip is reported.

@testset "particle Gibbs inside Turing (test/turing)" begin
    if get(ENV, "BART_SKIP_TURING", "false") == "true"
        @info "Turing tests skipped: BART_SKIP_TURING=true"
    else
        project = joinpath(_TESTDIR, "turing")
        julia = Base.julia_cmd()
        environment = filter(kv -> !(first(kv) in ("JULIA_LOAD_PATH", "JULIA_PROJECT")), ENV)
        setup = setenv(
            `$julia --project=$project -e "using Pkg; Pkg.instantiate()"`,
            environment
        )
        run_tests = setenv(
            `$julia --project=$project $(joinpath(project, "test_turing.jl"))`,
            environment
        )
        @test success(pipeline(setup; stdout = stderr, stderr = stderr))
        @test success(pipeline(run_tests; stdout = stderr, stderr = stderr))
    end
end
