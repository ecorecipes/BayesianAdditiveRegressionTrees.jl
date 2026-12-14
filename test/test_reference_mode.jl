@testset "Reference-mode switches" begin
    off = ReferenceMode.mode(Dict{String, String}())
    @test off == (; skip = false, required = false, only = false, progress = false)

    @test ReferenceMode.mode(Dict("BART_SKIP_REFERENCE" => "true")).skip
    @test ReferenceMode.mode(Dict("BART_TEST_PROGRESS" => "true")).progress
    strict = ReferenceMode.mode(
        Dict("BART_REQUIRE_REFERENCE" => "true", "BART_REFERENCE_ONLY" => "true")
    )
    @test strict.required && strict.only

    @test_throws ArgumentError ReferenceMode.mode(
        Dict("BART_SKIP_REFERENCE" => "true", "BART_REQUIRE_REFERENCE" => "true")
    )
    @test_throws ArgumentError ReferenceMode.mode(
        Dict("BART_SKIP_REFERENCE" => "true", "BART_REFERENCE_ONLY" => "true")
    )
    @test_throws "must be \"true\" or \"false\", got \"1\"" ReferenceMode.mode(
        Dict("BART_SKIP_REFERENCE" => "1")
    )

    # Strict mode must not pass vacuously.
    @test ReferenceMode.check_coverage(off, String[], Set{String}()) == 0
    @test_throws "no reference suite is registered" ReferenceMode.check_coverage(
        strict, String[], Set{String}()
    )
    @test_throws "did not complete: b.jl" ReferenceMode.check_coverage(
        strict, ["a.jl", "b.jl"], Set(["a.jl"])
    )
    @test ReferenceMode.check_coverage(strict, ["a.jl"], Set(["a.jl"])) == 1
end
