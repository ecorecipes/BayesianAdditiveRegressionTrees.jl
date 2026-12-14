# Black-box observation behind design note parity/bart-r, "The divergence".
# Runs wbart_tree_frequencies.R and prints, for every tree structure of a
# one-predictor, one-tree problem, the frequency with which wbart visits it
# beside its exact posterior probability under the target the specification
# states for wbart.
#
#     julia +1.13 --project=test/reference/runner \
#         test/reference/investigations/wbart_tree_frequencies.jl
#
# This is an observation, not a test: it asserts nothing.

using BayesianAdditiveRegressionTrees
using JSON

const _TESTDIR = dirname(dirname(@__DIR__))
include(joinpath(_TESTDIR, "parity_support.jl"))
include(joinpath(_TESTDIR, "tree_reference.jl"))
include(joinpath(_TESTDIR, "ensemble_reference.jl"))
include(joinpath(_TESTDIR, "grid_tree_reference.jl"))
include(joinpath(_TESTDIR, "m4_tiny_problems.jl"))
include(joinpath(_TESTDIR, "m4_exact_support.jl"))
include(joinpath(_TESTDIR, "reference", "oracle_runner.jl"))

let problem = merge(M4Tiny.P1, (ntrees = 1,))
    lambda = OracleRunner.realize(problem, "bart-r").model.lambda
    reference = m4_tiny_exact(problem, :bart_r, lambda).reference
    output = tempname()
    script = joinpath(@__DIR__, "wbart_tree_frequencies.R")
    run(
        setenv(
            `$(OracleRunner.rscript()) --no-save --no-restore $script $output`,
            OracleRunner.adapter_environment()
        )
    )
    observed = Dict{String, Tuple{Float64, Float64}}()
    for line in readlines(output)
        key, frequency, se = split(line, '\t')
        observed[key] = (parse(Float64, frequency), parse(Float64, se))
    end
    println(rpad("structure", 30), "  exact     wbart     se       ratio")
    for i in sortperm(reference.probabilities; rev = true)
        key = TreeReference.key(reference.trees[reference.states[i][1]])
        frequency, se = get(observed, key, (0.0, 0.0))
        exact = reference.probabilities[i]
        println(
            rpad(key, 30), "  ", rpad(round(exact; digits = 5), 8), "  ",
            rpad(round(frequency; digits = 5), 8), "  ", rpad(round(se; digits = 5), 7), "  ",
            round(frequency / exact; digits = 3)
        )
    end
end
