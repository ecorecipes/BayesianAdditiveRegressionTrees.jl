# Docstring-attachment guard for the public API.
#
# A docstring binds to the expression that immediately follows it. Insert
# anything between the two and it silently detaches: `?name` shows nothing and
# no test notices. The docs build catches this only for names an `.md` page
# lists; this checks every exported binding in the suite itself.

@testset "Public bindings have attached docstrings" begin
    exported = filter(n -> n !== :BayesianAdditiveRegressionTrees, names(BART))

    # Nothing is re-exported, so every export is the package's own. Pinning
    # the list makes an addition or removal a deliberate change here too, and
    # stops the loop below from passing vacuously.
    @test sort(exported) == [
        :GaussianModelConfig, :TransitionConfig, :model_fingerprint, :transition_fingerprint]

    undocumented = String[]
    without_example = String[]
    for n in exported
        doc = string(eval(:(@doc BART.$n)))
        occursin("No documentation found", doc) && push!(undocumented, String(n))
        occursin("# Example", doc) || occursin("Example\n", doc) ||
            push!(without_example, String(n))
    end

    isempty(undocumented) ||
        @info "Exported bindings with no attached docstring" undocumented
    @test undocumented == String[]
    @test without_example == String[]

    # Pin two by content: a stub would satisfy the presence check.
    @test occursin("cutpoints_sha256", string(@doc BART.GaussianModelConfig))
    @test occursin("initial_sigma2", string(@doc BART.TransitionConfig))
end
