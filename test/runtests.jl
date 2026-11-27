using Test
include("reference_mode.jl")
include("parity_support.jl")
const REFERENCE_MODE = ReferenceMode.mode()

using BayesianAdditiveRegressionTrees
using JSON
using SHA

const BART = BayesianAdditiveRegressionTrees
const _TESTDIR = @__DIR__
const _REPO = dirname(_TESTDIR)

# Test files that need a live reference engine. None exists yet: the
# reference environment and its adapters are later M0 and M4 work. A file is
# added here only together with the suite it names.
const REFERENCE_FILES = String[]
const COMPLETED_REFERENCE = Set{String}()

# `Base.include(Main, abspath)` rather than bare `include`: this is called
# from inside a function, so a relative path would resolve against the
# caller's context rather than the test directory.
function _inc(f::AbstractString)
    is_reference = f in REFERENCE_FILES
    (REFERENCE_MODE.only && !is_reference) && return nothing
    (REFERENCE_MODE.skip && is_reference) && return nothing
    if REFERENCE_MODE.progress
        println(stderr, "> ", f)
        flush(stderr)
    end
    result = Base.include(Main, joinpath(_TESTDIR, f))
    is_reference && push!(COMPLETED_REFERENCE, f)
    return result
end

# Shared realization used wherever a test needs a valid model configuration.
# The numbers are arbitrary valid values, not a calibration of any dataset.
reference_model(; kwargs...) = GaussianModelConfig(;
    response_offset = 0.0, response_scale = 1.0, sigest_transformed = 0.25,
    lambda = 0.012, cutpoints_sha256 = "0"^64, features_sha256 = "f"^64, kwargs...)
reference_transition(; kwargs...) =
    TransitionConfig(; seed = 2026112701, initial_sigma2 = 0.0625, kwargs...)

# One outer testset: a bare top-level @testset throws at its `end` when it
# contains failures, which would abort the suite at the first failing section.
@testset "BayesianAdditiveRegressionTrees.jl test suite" begin

    # The switch logic runs in every mode, so that the strict reference job
    # also exercises it.
    include("test_reference_mode.jl")

    if !REFERENCE_MODE.only
        @eval using Aqua
        @testset "Aqua static checks" begin
            Aqua.test_all(BayesianAdditiveRegressionTrees)
        end
    end

    _inc("test_docstrings.jl")
    _inc("test_validation.jl")
    _inc("test_fingerprints.jl")
    # M1: data layer, prior calibration, Gaussian leaf kernels (layers T1,
    # T3 and T8 of lab/wiki/plan/testing-and-validation.md).
    _inc("test_data.jl")
    _inc("test_priors.jl")
    _inc("test_leafmodels.jl")
    _inc("test_conditional_draws.jl")
    _inc("test_benchmark_kit.jl")
    _inc("test_parity_support.jl")

    for f in REFERENCE_FILES
        _inc(f)
    end

    @testset "Reference coverage" begin
        @test ReferenceMode.check_coverage(
            REFERENCE_MODE, REFERENCE_FILES, COMPLETED_REFERENCE) isa Int
    end
end
