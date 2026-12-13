# Run the StochTree parity tests against a directory of fixture sets and
# print the maximum ULP distance of every class of comparison.
#
#   julia test/reference/stochtree/check-fixtures.jl [<directory holding the two sets>]
#   julia test/reference/stochtree/check-fixtures.jl --m7 [<directory holding the M7 sets>]
#
# Without a directory the sets checked into test/fixtures/ are used. With
# `--m7` (M10) the tests of the four M7 sets (stochtree-0.4.5-gfr, -m7,
# -m7-models, -m7-part4) run instead of those of the two Gaussian sets. This is
# the part of the test suite that reads those sets (test/test_compat_*.jl),
# run on its own in a temporary environment; it is what the CI workflow
# parity-fixtures runs against the sets it has just generated, on the
# platform that generated them. It needs no engine.

using Pkg

const REPO = normpath(joinpath(@__DIR__, "..", "..", ".."))
const M7 = !isempty(ARGS) && ARGS[1] == "--m7"
const DIRS = M7 ? ARGS[2:end] : ARGS
length(DIRS) <= 1 ||
    error("usage: julia check-fixtures.jl [--m7] [<directory holding the sets>]")
isempty(DIRS) || (ENV["BART_STOCHTREE_FIXTURES"] = abspath(DIRS[1]))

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
println(
    "platform: ", StochTreeFixtureLayout.platform_os(), " ",
    StochTreeFixtureLayout.platform_arch(), ", ", StochTreeFixtureLayout.libm_description()
)

const FILES = M7 ?
    (
        "test_compat_stochtree_gfr.jl", "test_compat_stochtree_m7.jl",
        "test_compat_stochtree_m7_models.jl", "test_compat_stochtree_m7_part4.jl",
        # Backlog gap 11: the native grow-from-root leaf kernels against the
        # engine's multivariate leaf kernels and the profile's leaf models.
        "test_gfr_kernels.jl",
    ) :
    (
        "test_compat_harness.jl", "test_compat_stochtree_kernels.jl",
        "test_compat_stochtree_steps.jl", "test_compat_stochtree_trajectory.jl",
        "test_compat_stochtree_posterior.jl",
    )

@testset "StochTree parity fixtures$(M7 ? " (M7)" : "")" begin
    for file in FILES
        include(joinpath(TEST_DIR, file))
    end
end
