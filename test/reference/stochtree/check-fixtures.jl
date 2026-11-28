# Run the StochTree parity tests against a directory of fixture sets and
# print the maximum ULP distance of every class of comparison.
#
#   julia test/reference/stochtree/check-fixtures.jl [<directory holding the two sets>]
#
# Without an argument the sets checked into test/fixtures/ are used. This is
# the part of the test suite that reads those sets (test/test_compat_*.jl),
# run on its own in a temporary environment; it is what the CI workflow
# parity-fixtures runs against the sets it has just generated, on the
# platform that generated them. It needs no engine.

using Pkg

const REPO = normpath(joinpath(@__DIR__, "..", "..", ".."))
length(ARGS) <= 1 || error("usage: julia check-fixtures.jl [<directory holding the two sets>]")
isempty(ARGS) || (ENV["BART_STOCHTREE_FIXTURES"] = abspath(ARGS[1]))

Pkg.activate(; temp = true)
Pkg.develop(; path = REPO)
Pkg.add(["JSON", "StableRNGs", "SHA"])

using Test, BayesianAdditiveRegressionTrees, JSON, SHA

const TEST_DIR = joinpath(REPO, "test")
# The switch the suite's own runner defines; here only its progress flag is read.
const REFERENCE_MODE = (; progress = true)
include(joinpath(TEST_DIR, "parity_support.jl"))
include(joinpath(TEST_DIR, "reference", "stochtree", "fixture_layout.jl"))
include(joinpath(TEST_DIR, "compat_stochtree_support.jl"))

println("fixtures: ", CompatStochTreeSupport.FIXTURES)
println("platform: ", StochTreeFixtureLayout.platform_os(), " ",
    StochTreeFixtureLayout.platform_arch(), ", ", StochTreeFixtureLayout.libm_description())

@testset "StochTree parity fixtures" begin
    for file in ("test_compat_harness.jl", "test_compat_stochtree_kernels.jl",
        "test_compat_stochtree_steps.jl", "test_compat_stochtree_trajectory.jl",
        "test_compat_stochtree_posterior.jl")
        include(joinpath(TEST_DIR, file))
    end
end
