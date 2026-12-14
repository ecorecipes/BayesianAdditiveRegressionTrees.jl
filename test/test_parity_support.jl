# Tests of the parity test support (test/parity_support.jl): bit-exact value
# encoding, the ULP distance, the tolerance classes, the JSON Schema checker,
# and the fixture-set reader, exercised on the synthetic example set in
# test/fixtures/parity-example/.
#
# The example set is produced by a toy, not by a BART engine. Passing here
# shows the format and its reader work; it is not a parity result.

include(joinpath(_TESTDIR, "fixtures", "parity_example_generator.jl"))

@testset "Parity test support" begin
    PS = ParitySupport
    Toy = ParityExampleToy
    bits64(x) = reinterpret(UInt64, x)
    bits32(x) = reinterpret(UInt32, x)
    same_bits(a::Float64, b::Float64) = bits64(a) == bits64(b)
    same_bits(a::Float32, b::Float32) = bits32(a) == bits32(b)
    same_bits(a::AbstractArray, b::AbstractArray) =
        eltype(a) == eltype(b) && size(a) == size(b) && all(same_bits.(a, b))

    quiet_nan = reinterpret(Float64, 0x7ff8000000000000)
    payload_nan = reinterpret(Float64, 0x7ff8000000000123)
    negative_nan = reinterpret(Float64, 0xfff8000000000000)
    signalling_nan = reinterpret(Float64, 0x7ff0000000000001)
    awkward64 = Float64[
        0.0, -0.0, 5.0e-324, -5.0e-324, 2.225073858507201e-308,
        2.2250738585072014e-308, floatmax(Float64), -floatmax(Float64), Inf, -Inf, quiet_nan,
        payload_nan, negative_nan, signalling_nan, 0.1, 0.1 + 0.2, 0.3, 1.0, prevfloat(1.0),
        nextfloat(1.0), 1 / 3, 1.0e22, 1.0e23, 9007199254740993.0, 4.35, 5.0e-310, pi, -exp(1.0),
    ]
    awkward32 = Float32[
        0.0f0, -0.0f0, 1.0f-45, -1.0f-45, floatmin(Float32),
        prevfloat(floatmin(Float32)), floatmax(Float32), Inf32, -Inf32,
        reinterpret(Float32, 0x7fc00000), reinterpret(Float32, 0xffc00001),
        reinterpret(Float32, 0x7f800001), 0.1f0, 1.0f0, nextfloat(1.0f0), 16777217.0f0,
    ]

    @testset "bit patterns" begin
        @test PS.float_bits_hex(1.0) == "3ff0000000000000"
        @test PS.float_bits_hex(-0.0) == "8000000000000000"
        @test PS.float_bits_hex(1.0f0) == "3f800000"
        @test PS.float_bits_hex(payload_nan) == "7ff8000000000123"
        for x in awkward64
            @test same_bits(PS.float_from_hex(Float64, PS.float_bits_hex(x)), x)
        end
        for x in awkward32
            @test same_bits(PS.float_from_hex(Float32, PS.float_bits_hex(x)), x)
        end
        @test_throws "expected 16 lowercase hexadecimal digits" PS.float_from_hex(
            Float64, "3FF0000000000000"
        )
        @test_throws ArgumentError PS.float_from_hex(Float64, "3ff00000")
        @test_throws ArgumentError PS.float_from_hex(Float32, "3ff0000000000000")
        @test_throws ArgumentError PS.float_from_hex(Float64, "0x3ff00000000000")
    end

    @testset "ulp_distance" begin
        d = PS.ulp_distance
        @test d(1.0, 1.0) === UInt64(0)
        @test d(1.0, nextfloat(1.0)) === UInt64(1)
        @test d(nextfloat(1.0), 1.0) === UInt64(1)
        @test d(1.0, prevfloat(1.0)) === UInt64(1)
        @test d(-1.0, prevfloat(-1.0)) === UInt64(1)
        @test d(1.0, 2.0) === UInt64(2)^52
        # Same sign: the difference of the bit patterns read as integers.
        for (a, b) in ((0.1, 0.1 + 0.2 - 0.2), (1.0e-310, 3.0e-310), (-7.5, -7.25), (3.0, 1.0e300))
            @test d(a, b) == abs(Int128(bits64(a)) - Int128(bits64(b)))
        end
        # Adjacent floats across a binade and across the subnormal boundary.
        @test d(prevfloat(2.0), 2.0) === UInt64(1)
        @test d(prevfloat(floatmin(Float64)), floatmin(Float64)) === UInt64(1)
        @test d(0.0, 5.0e-324) === UInt64(1)
        @test d(5.0e-324, 1.0e-323) === UInt64(1)
        @test d(0.0, floatmin(Float64)) === UInt64(2)^52
        # Zeros: one point of the line.
        @test d(0.0, -0.0) === UInt64(0)
        @test d(-0.0, 0.0) === UInt64(0)
        @test d(-0.0, 5.0e-324) === UInt64(1)
        @test d(0.0, -5.0e-324) === UInt64(1)
        # Opposite signs: through zero.
        @test d(5.0e-324, -5.0e-324) === UInt64(2)
        @test d(-1.0e-323, 5.0e-324) === UInt64(3)
        @test d(1.0, -1.0) == 2 * UInt64(bits64(1.0))
        @test d(floatmax(Float64), -floatmax(Float64)) == 2 * UInt64(bits64(floatmax(Float64)))
        # Infinities and NaNs.
        @test d(Inf, Inf) === UInt64(0)
        @test d(-Inf, -Inf) === UInt64(0)
        @test d(Inf, floatmax(Float64)) === nothing
        @test d(Inf, -Inf) === nothing
        @test d(quiet_nan, quiet_nan) === UInt64(0)
        @test d(payload_nan, payload_nan) === UInt64(0)
        @test d(quiet_nan, payload_nan) === nothing
        @test d(quiet_nan, negative_nan) === nothing
        @test d(quiet_nan, 1.0) === nothing
        @test d(1.0, quiet_nan) === nothing
        @test d(quiet_nan, Inf) === nothing
        # Symmetry, and agreement with stepping along the line.
        for a in awkward64, b in awkward64
            @test d(a, b) === d(b, a)
        end
        x = 0.1
        for steps in 1:5
            x = nextfloat(x)
            @test d(0.1, x) == steps
        end
        # Stepping through zero: -1e-323, -5e-324, -0.0, 5e-324, 1e-323.
        x = -1.0e-323
        for steps in 1:4
            x = nextfloat(x)
            @test d(-1.0e-323, x) == steps
        end
        # Float32.
        @test d(1.0f0, nextfloat(1.0f0)) === UInt64(1)
        @test d(0.0f0, -0.0f0) === UInt64(0)
        @test d(1.0f-45, -1.0f-45) === UInt64(2)
        @test d(1.0f0, 2.0f0) === UInt64(2)^23
        @test d(Inf32, floatmax(Float32)) === nothing
        @test d(floatmax(Float32), -floatmax(Float32)) == 2 * UInt64(bits32(floatmax(Float32)))
        # Nothing is promoted.
        @test_throws "two Float64 or two Float32" d(1.0, 1.0f0)
        @test_throws ArgumentError d(1.0, 1)
        @test_throws ArgumentError d(big(1.0), big(1.0))
    end

    @testset "compare_ulp" begin
        expected = [1.0 2.0 3.0; 4.0 5.0 6.0]
        actual = copy(expected)
        report = PS.compare_ulp(actual, expected)
        @test report.n == 6
        @test report.max_ulp == 0
        @test report.max_index == CartesianIndex(1, 1)
        @test report.n_bit_mismatch == 0 && report.n_undefined == 0
        @test report.first_bit_mismatch === nothing && report.first_undefined === nothing

        actual[2, 1] = nextfloat(4.0)
        actual[1, 3] = prevfloat(prevfloat(prevfloat(3.0)))
        actual[2, 3] = nextfloat(nextfloat(nextfloat(6.0)))
        report = PS.compare_ulp(actual, expected)
        @test report.max_ulp == 3
        # The first location attaining the maximum, in column-major order.
        @test report.max_index == CartesianIndex(1, 3)
        @test report.actual_at_max === actual[1, 3]
        @test report.expected_at_max === 3.0
        @test report.n_bit_mismatch == 3
        @test report.first_bit_mismatch == CartesianIndex(2, 1)

        # Signed zero and NaN payloads are bit mismatches at distance 0 or undefined.
        report = PS.compare_ulp([0.0, quiet_nan, Inf, 1.0], [-0.0, payload_nan, 1.0, 1.0])
        @test report.max_ulp == 0
        @test report.max_index == CartesianIndex(1)
        @test report.n_bit_mismatch == 3
        @test report.n_undefined == 2
        @test report.first_undefined == CartesianIndex(2)

        report = PS.compare_ulp([quiet_nan], [1.0])
        @test report.max_index === nothing && report.actual_at_max === nothing
        @test report.n_undefined == 1

        empty_report = PS.compare_ulp(Float64[], Float64[])
        @test empty_report.n == 0 && empty_report.max_index === nothing

        scalar = PS.compare_ulp(1.0, nextfloat(1.0))
        @test scalar.n == 1 && scalar.max_ulp == 1 && scalar.max_index == CartesianIndex()

        single = PS.compare_ulp(Float32[1, 2], Float32[1, nextfloat(2.0f0)])
        @test single.max_ulp == 1 && single.max_index == CartesianIndex(2)

        @test_throws "equal sizes" PS.compare_ulp([1.0, 2.0], [1.0])
        @test_throws "equal sizes" PS.compare_ulp([1.0 2.0], [1.0, 2.0])
        @test_throws ArgumentError PS.compare_ulp([1.0], Float32[1.0])
        @test_throws ArgumentError PS.compare_ulp([1], [1])
        @test_throws ArgumentError PS.compare_ulp(1.0, [1.0])
    end

    @testset "tolerance classes" begin
        exact, one = PS.exact_bits(), PS.ulp_1()
        four = PS.ulp_budget(4; basis = "test")
        check(t, a, e) = PS.check_tolerance(t, a, e).pass

        @test check(exact, 1.0, 1.0) && check(one, 1.0, 1.0) && check(four, 1.0, 1.0)
        @test !check(exact, 1.0, nextfloat(1.0))
        @test check(one, 1.0, nextfloat(1.0))
        @test !check(one, prevfloat(1.0), nextfloat(1.0))
        @test check(four, prevfloat(1.0), nextfloat(1.0))
        five_up = foldl((x, _) -> nextfloat(x), 1:5; init = 1.0)
        @test check(four, prevfloat(five_up), 1.0)
        @test !check(four, five_up, 1.0)

        # Signed zero: equal by distance, different by bits.
        @test !check(exact, 0.0, -0.0)
        @test check(one, 0.0, -0.0)
        # NaN: only the same payload passes, in every class.
        @test check(exact, payload_nan, payload_nan) && check(one, payload_nan, payload_nan)
        for tolerance in (exact, one, four)
            @test !check(tolerance, quiet_nan, payload_nan)
            @test !check(tolerance, quiet_nan, negative_nan)
            @test !check(tolerance, quiet_nan, 1.0)
            @test !check(tolerance, Inf, floatmax(Float64))
            @test !check(tolerance, Inf, -Inf)
            @test check(tolerance, Inf, Inf)
        end
        # One bad element fails an array.
        expected = collect(1.0:5.0)
        actual = copy(expected)
        @test check(exact, actual, expected)
        actual[4] = nextfloat(nextfloat(4.0))
        result = PS.check_tolerance(one, actual, expected)
        @test !result.pass
        @test result.report.max_index == CartesianIndex(4)
        @test occursin("FAIL", result.message) && occursin("max 2 ULP at (4,)", result.message)
        @test occursin("pass", PS.check_tolerance(four, actual, expected).message)

        @test PS.parse_tolerance(Dict("class" => "exact_bits")) == exact
        @test PS.parse_tolerance(Dict("class" => "ulp_1")) == one
        @test PS.parse_tolerance(Dict("class" => "ulp_budget", "budget" => 4, "basis" => "test")) ==
            four
        @test_throws "must be \"exact_bits\", \"ulp_1\" or \"ulp_budget\", got \"loose\"" PS.parse_tolerance(
            Dict("class" => "loose")
        )
        @test_throws "at least 2" PS.parse_tolerance(
            Dict("class" => "ulp_budget", "budget" => 1, "basis" => "x")
        )
        @test_throws "basis" PS.parse_tolerance(Dict("class" => "ulp_budget", "budget" => 8))
        @test_throws "integer budget" PS.parse_tolerance(
            Dict("class" => "ulp_budget", "budget" => 2.5, "basis" => "x")
        )
        @test_throws "unexpected members" PS.parse_tolerance(
            Dict("class" => "ulp_1", "budget" => 3)
        )
        @test_throws "nonempty basis" PS.ulp_budget(3; basis = "")
    end

    @testset "values round-trip through JSON bit for bit" begin
        roundtrip(x; kwargs...) = PS.decode_value(JSON.parse(PS.to_json(PS.encode_value(x))); kwargs...)

        for x in awkward64
            y = roundtrip(x)
            @test y isa Float64 && same_bits(y, x)
        end
        for x in awkward32
            y = roundtrip(x)
            @test y isa Float32 && same_bits(y, x)
        end
        @test same_bits(roundtrip(awkward64), awkward64)
        @test same_bits(roundtrip(awkward32), awkward32)
        matrix = reshape(awkward64[1:12], 3, 4)
        @test same_bits(roundtrip(matrix), matrix)
        cube = reshape(collect(1.0:24.0), 2, 3, 4)
        @test same_bits(roundtrip(cube), cube)
        @test size(roundtrip(zeros(0))) == (0,)
        @test size(roundtrip(zeros(2, 0))) == (2, 0)

        # The decimal mirror alone reads back to the same bits for finite values.
        for x in filter(isfinite, awkward64)
            @test same_bits(Float64(JSON.parse(PS.to_json(x))), x)
        end

        for x in (typemin(Int64), typemax(Int64), Int64(0), Int64(-1), Int64(2)^53 + 1)
            @test roundtrip(x) === x
        end
        @test PS.decode_value(Dict("type" => "i64", "value" => "9007199254740993")) ===
            9007199254740993
        @test PS.decode_value(Dict("type" => "i64", "value" => "-9223372036854775808")) ===
            typemin(Int64)
        for x in (typemin(UInt64), typemax(UInt64), 0x8000000000000001)
            @test roundtrip(x) === x
        end
        ints = Int64[typemin(Int64) 0; -1 typemax(Int64)]
        @test roundtrip(ints) == ints && roundtrip(ints) isa Matrix{Int64}
        words = UInt64[0, typemax(UInt64), 0x0123456789abcdef]
        @test roundtrip(words) == words && roundtrip(words) isa Vector{UInt64}
        @test roundtrip(true) === true && roundtrip(false) === false
        @test roundtrip("grow \"quoted\" \\ tab\t newline\n é") == "grow \"quoted\" \\ tab\t newline\n é"

        # Blobs.
        mktempdir() do dir
            for a in (awkward64, awkward32, matrix, ints, words)
                encoded = JSON.parse(PS.to_json(PS.encode_blob(dir, "blobs/a.bin", a)))
                decoded = PS.decode_value(encoded; root = dir)
                @test typeof(decoded) == typeof(a) && size(decoded) == size(a)
                @test a isa Array{<:AbstractFloat} ? same_bits(decoded, a) : decoded == a
                @test encoded["blob"]["sha256"] == PS.value_sha256(a)
                @test encoded["blob"]["sha256"] == bytes2hex(open(sha256, joinpath(dir, "blobs", "a.bin")))
                @test_throws "pass the fixture set directory" PS.decode_value(encoded)
            end
            encoded = JSON.parse(PS.to_json(PS.encode_blob(dir, "b.bin", [1.0, 2.0])))
            # Little-endian on disk whatever the host is.
            @test read(joinpath(dir, "b.bin")) ==
                UInt8[0, 0, 0, 0, 0, 0, 0xf0, 0x3f, 0, 0, 0, 0, 0, 0, 0, 0x40]
            write(joinpath(dir, "b.bin"), UInt8[0, 0, 0, 0, 0, 0, 0xf0, 0x3f, 0, 0, 0, 0, 0, 0, 0, 0x41])
            @test_throws "has SHA-256" PS.decode_value(encoded; root = dir)
            short = JSON.parse(PS.to_json(PS.encode_blob(dir, "c.bin", [1.0, 2.0])))
            short["shape"] = [3]
            @test_throws "the shape needs 24" PS.decode_value(short; root = dir)
            @test_throws "must be relative" PS.encode_blob(dir, "../escape.bin", [1.0])
            @test_throws "must be relative" PS.encode_blob(dir, "/abs.bin", [1.0])
        end

        # A value whose decimal disagrees with its bits is rejected.
        value(bits, decimal) = Dict("type" => "f64", "bits" => bits, "decimal" => decimal)
        @test PS.decode_value(value("3ff0000000000000", 1.0)) === 1.0
        @test PS.decode_value(value("3ff0000000000000", 1)) === 1.0
        @test_throws "does not read back" PS.decode_value(value("3ff0000000000001", 1.0))
        @test_throws "does not read back" PS.decode_value(value("8000000000000000", 0.0))
        @test_throws "does not read back" PS.decode_value(value("7ff8000000000000", "Infinity"))
        @test_throws "does not read back" PS.decode_value(value("7ff0000000000000", "NaN"))
        @test_throws "does not read back" PS.decode_value(value("fff0000000000000", "Infinity"))
        @test_throws "does not read back" PS.decode_value(value("3ff0000000000000", "1.0"))
        @test_throws "does not read back" PS.decode_value(value("3ff0000000000000", true))
        @test isnan(PS.decode_value(value("fff8000000000001", "NaN")))
        @test_throws "hexadecimal" PS.decode_value(value("3FF0000000000000", 1.0))
        @test_throws "2 elements, shape [3] needs 3" PS.decode_value(
            Dict(
                "type" => "i64[]",
                "shape" => [3], "values" => [1, 2]
            )
        )
        @test_throws "outside the Int64 range" PS.decode_value(
            Dict("type" => "i64", "value" => "9223372036854775808")
        )
        @test_throws "expected an integer" PS.decode_value(Dict("type" => "i64", "value" => 1.5))
        @test_throws "expected an integer" PS.decode_value(Dict("type" => "i64", "value" => true))
        @test_throws "unknown value type" PS.decode_value(Dict("type" => "f16", "bits" => "3c00"))
        @test_throws "no fixture encoding" PS.encode_value(Int32(1))
        @test_throws "no fixture encoding" PS.encode_value(big(1.0))
        @test_throws "JSON cannot hold" PS.to_json(NaN)

        # The writer is deterministic and keeps the order it is given.
        text = PS.to_json(PS.object("b" => 1, "a" => Any[1.5, nothing, true], "c" => PS.object()))
        @test text == "{\n  \"b\": 1,\n  \"a\": [1.5, null, true],\n  \"c\": {}\n}\n"
        @test JSON.parse(text)["a"] == Any[1.5, nothing, true]
    end

    schema = JSON.parsefile(PS.SCHEMA_PATH)

    @testset "JSON Schema checker" begin
        v(instance, s) = PS.validate_schema(instance, s)
        @test isempty(v(1, Dict("type" => "integer")))
        @test isempty(v(1.0, Dict("type" => "integer")))
        @test !isempty(v(1.5, Dict("type" => "integer")))
        @test !isempty(v(true, Dict("type" => "integer")))
        @test !isempty(v(true, Dict("type" => "number")))
        @test isempty(v(nothing, Dict("type" => ["string", "null"])))
        @test !isempty(v(1, Dict("const" => true)))
        @test isempty(v("a", Dict("enum" => ["a", "b"])))
        @test !isempty(v("c", Dict("enum" => ["a", "b"])))
        object_schema = Dict(
            "type" => "object", "required" => ["a"],
            "properties" => Dict("a" => Dict("type" => "string")), "additionalProperties" => false
        )
        @test isempty(v(Dict("a" => "x"), object_schema))
        @test v(Dict{String, Any}(), object_schema) == ["\$: missing required member \"a\""]
        @test v(Dict("a" => "x", "b" => 1), object_schema) == ["\$: unexpected member \"b\""]
        @test v(Dict("a" => 1), object_schema) == ["\$.a: expected type string"]
        @test !isempty(v([1, 1], Dict("uniqueItems" => true)))
        @test !isempty(v([1], Dict("minItems" => 2)))
        @test v([1, "x"], Dict("items" => Dict("type" => "integer"))) ==
            ["\$[1]: expected type integer"]
        @test !isempty(v(1, Dict("minimum" => 2)))
        @test !isempty(v("ab", Dict("pattern" => "^[0-9]+\$")))
        @test !isempty(v(1, Dict("oneOf" => [Dict("type" => "integer"), Dict("minimum" => 0)])))
        @test isempty(v(-1, Dict("oneOf" => [Dict("type" => "integer"), Dict("minimum" => 0)])))
        @test !isempty(v(1, Dict("not" => Dict("type" => "integer"))))
        conditional = Dict(
            "if" => Dict("type" => "integer"), "then" => Dict("minimum" => 0),
            "else" => Dict("type" => "string")
        )
        @test isempty(v(1, conditional)) && isempty(v("x", conditional))
        @test !isempty(v(-1, conditional)) && !isempty(v(1.5, conditional))
        @test !isempty(v(1, false)) && isempty(v(1, true))
        @test isempty(v(Dict("k" => 1), Dict("propertyNames" => Dict("pattern" => "^k\$"))))
        @test !isempty(v(Dict("q" => 1), Dict("propertyNames" => Dict("pattern" => "^k\$"))))
        # A keyword the checker does not implement is never skipped.
        @test_throws "unsupported JSON Schema keyword \"format\"" v("x", Dict("format" => "date-time"))
        @test_throws "unsupported JSON Schema keyword" v(1, Dict("multipleOf" => 2))
        @test_throws "only local references" v(1, Dict("\$ref" => "other.json"))
        @test_throws "unresolved schema reference" v(1, Dict("\$ref" => "#/\$defs/missing"))
    end

    @testset "parity-fixture.schema.json" begin
        @test schema["\$schema"] == "https://json-schema.org/draft/2020-12/schema"
        @test schema["properties"]["format"]["const"] == PS.FORMAT
        defs = schema["\$defs"]
        # Every reference resolves and every required name is declared.
        refs = String[]
        collect_refs!(node) =
        if node isa AbstractDict
            for (k, val) in node
                k == "\$ref" && val isa AbstractString ? push!(refs, val) : collect_refs!(val)
            end
        elseif node isa AbstractVector
            foreach(collect_refs!, node)
        end
        collect_refs!(schema)
        @test !isempty(refs)
        @test all(r -> startswith(r, "#/\$defs/") && haskey(defs, chopprefix(r, "#/\$defs/")), refs)
        for (_, def) in defs
            if def isa AbstractDict && haskey(def, "required") && haskey(def, "properties")
                @test issubset(def["required"], keys(def["properties"]))
            end
        end
        # The whole schema uses only keywords the checker implements: walking
        # it with a valid document of each kind is done below; here the value
        # definitions are exercised directly.
        value_schema = Dict("\$ref" => "#/\$defs/value", "\$defs" => defs)
        ok(instance) = isempty(PS.validate_schema(instance, value_schema))
        for x in (
                1.0, -0.0, NaN, Inf, 1.0f0, Int64(3), 0x0000000000000001, true, "s",
                [1.0, NaN], Float32[1], Int64[1, 2], UInt64[1],
            )
            @test ok(JSON.parse(PS.to_json(PS.encode_value(x))))
        end
        @test !ok(Dict("type" => "f64", "bits" => "3ff0000000000000"))
        @test !ok(Dict("type" => "f64", "bits" => "3FF0000000000000", "decimal" => 1.0))
        @test !ok(Dict("type" => "f64", "bits" => "3ff0000000000000", "decimal" => "nan"))
        @test !ok(Dict("type" => "f32", "bits" => "3ff0000000000000", "decimal" => 1.0))
        @test !ok(Dict("type" => "f64", "bits" => "3ff0000000000000", "decimal" => 1.0, "x" => 1))
        @test !ok(Dict("type" => "f64[]", "shape" => [1], "bits" => ["3ff0000000000000"]))
        @test !ok(
            Dict(
                "type" => "f64[]", "shape" => [1], "bits" => ["3ff0000000000000"],
                "decimal" => [1.0], "blob" => Dict("path" => "a", "sha256" => "0"^64)
            )
        )
        @test ok(
            Dict(
                "type" => "f64[]", "shape" => [1],
                "blob" => Dict("path" => "blobs/a.f64le", "sha256" => "0"^64)
            )
        )
        for path in ("../a", "/a", "a/../b", "a//b", "./a", "a\\b", "")
            @test !ok(
                Dict(
                    "type" => "f64[]", "shape" => [1],
                    "blob" => Dict("path" => path, "sha256" => "0"^64)
                )
            )
        end
        @test !ok(Dict("type" => "i64", "value" => 1.5))
        @test !ok(Dict("type" => "i64", "value" => "01"))
        @test !ok(Dict("type" => "complex"))

        tolerance_schema = Dict("\$ref" => "#/\$defs/tolerance", "\$defs" => defs)
        tolerance_ok(instance) = isempty(PS.validate_schema(instance, tolerance_schema))
        @test tolerance_ok(Dict("class" => "exact_bits"))
        @test tolerance_ok(Dict("class" => "ulp_1"))
        @test tolerance_ok(Dict("class" => "ulp_budget", "budget" => 2, "basis" => "why"))
        @test !tolerance_ok(Dict("class" => "ulp_budget", "budget" => 1, "basis" => "why"))
        @test !tolerance_ok(Dict("class" => "ulp_budget", "budget" => 8))
        @test !tolerance_ok(Dict("class" => "ulp_1", "budget" => 8))
        @test !tolerance_ok(Dict("class" => "atol", "value" => 1.0e-11))

        # The schema and the parser accept and reject the same tolerances.
        for candidate in (
                Dict("class" => "exact_bits"), Dict("class" => "ulp_1"),
                Dict("class" => "ulp_budget", "budget" => 2, "basis" => "why"),
                Dict("class" => "ulp_budget", "budget" => 1, "basis" => "why"),
                Dict("class" => "ulp_budget", "budget" => 8), Dict("class" => "ulp_1", "budget" => 8),
                Dict("class" => "atol"),
            )
            parses = try
                PS.parse_tolerance(candidate)
                true
            catch err
                err isa ArgumentError || rethrow()
                false
            end
            @test parses == tolerance_ok(candidate)
        end

        # The package's fingerprints fit the manifest's fingerprint fields.
        pattern = Regex(defs["sha256"]["pattern"])
        @test occursin(pattern, model_fingerprint(reference_model()))
        @test occursin(pattern, transition_fingerprint(reference_transition()))
        fingerprint_properties = defs["manifest"]["properties"]["fingerprints"]["properties"]
        @test Set(keys(fingerprint_properties)) ==
            Set(["model_fingerprint_sha256", "transition_fingerprint_sha256"])
        # Engine ids are the review's fourteen plus the synthetic label.
        spec = JSON.parsefile(
            joinpath(
                _REPO, "test", "fixtures", "bart-review",
                "benchmark-kit", "benchmark-spec.json"
            )
        )
        @test Set(defs["manifest"]["properties"]["engine"]["properties"]["id"]["enum"]) ==
            union(Set(a["id"] for a in spec["planned_adapters"]), Set(["synthetic"]))
    end

    example = joinpath(_TESTDIR, "fixtures", "parity-example")
    known = ["toy"]

    @testset "synthetic example set" begin
        @test PS.validate_fixture_set(example; known_extensions = known) == String[]
        set = PS.load_fixture_set(example; known_extensions = known)
        manifest = set.manifest
        @test manifest["synthetic"] === true
        @test manifest["engine"]["id"] == "synthetic"
        @test occursin("SYNTHETIC", manifest["description"])
        @test all(f -> occursin("SYNTHETIC", f["description"]), values(set.fixtures))
        @test Set(f["kind"] for f in values(set.fixtures)) == Set(["kernel", "step", "trajectory"])
        @test manifest["reference_environment"]["manifest_sha256"] === nothing

        # The checked-in files are exactly what the generator writes, and the
        # manifest names the generator as it is now.
        generator = joinpath(_REPO, split(manifest["generator"]["script"], '/')...)
        @test bytes2hex(open(sha256, generator)) == manifest["generator"]["sha256"]
        mktempdir() do dir
            regenerated = Toy.generate(joinpath(dir, "set"))
            names = PS._relative_files(example)
            @test PS._relative_files(regenerated) == names
            for name in names
                @test read(joinpath(regenerated, split(name, '/')...)) ==
                    read(joinpath(example, split(name, '/')...))
            end
        end

        # An extension this reader was not told about stops the load.
        @test_throws "extensions \"toy\" are not known" PS.load_fixture_set(example)

        @testset "kernel fixtures replay" begin
            functions = Dict(
                "toy_sequential_sum" => inputs -> Dict{String, Any}(
                    "sum" => Toy.toy_sequential_sum(inputs["x"]),
                    "n" => Int64(length(inputs["x"]))
                ),
                "toy_log" => inputs -> Dict{String, Any}("log" => Toy.toy_log(inputs["x"])),
                "toy_identity" => identity
            )
            n_cases = 0
            for (path, fixture) in set.fixtures
                fixture["kind"] == "kernel" || continue
                for case in fixture["cases"]
                    inputs = PS.decode_named(case["inputs"]; root = set.dir)
                    expected = PS.decode_named(case["expected"]; root = set.dir)
                    actual = functions[fixture["function"]](inputs)
                    @test keys(actual) == keys(expected)
                    for (name, want) in expected
                        got = actual[name]
                        @test typeof(got) == typeof(want)
                        if want isa Union{AbstractFloat, AbstractArray{<:AbstractFloat}}
                            result = PS.check_tolerance(PS.tolerance_for(set, path, name), got, want)
                            result.pass || @info "kernel mismatch" path case["name"] name result.message
                            @test result.pass
                        else
                            @test isequal(got, want)
                        end
                    end
                    n_cases += 1
                end
            end
            @test n_cases == 10
            sum_fixture = set.fixtures["kernel/toy-sequential-sum.json"]
            by_name = Dict(c["name"] => c for c in sum_fixture["cases"])
            # Awkward values survived storage.
            @test same_bits(PS.decode_value(by_name["negative_zero"]["inputs"]["x"]), [-0.0])
            @test same_bits(PS.decode_value(by_name["negative_zero"]["expected"]["sum"]), 0.0)
            @test PS.decode_value(by_name["blob_input"]["expected"]["sum"]) === 3.0
            specials = only(set.fixtures["kernel/toy-special-values.json"]["cases"])["expected"]
            x = PS.decode_value(specials["x"])
            @test bits64(x[4]) == 0xfff8000000000001 && bits64(x[5]) == 0x7ff0000000000001
            @test same_bits(x[6], -0.0)
            @test bits32(PS.decode_value(specials["single"])[5]) == 0x7fc00001
            @test PS.decode_value(specials["big"]) === 9007199254740993
            # The log kernel's class is 1 ULP, and exactness is not asserted.
            @test PS.tolerance_for(set, "kernel/toy-log.json", "log") == PS.ulp_1()
            @test_throws "no tolerance class is declared for \"nonesuch\"" PS.tolerance_for(
                set, "kernel/toy-log.json", "nonesuch"
            )
        end

        @testset "step fixture replays" begin
            path = "step/toy-sweep-steps.json"
            fixture = set.fixtures[path]
            tolerance(quantity) = PS.tolerance_for(set, path, quantity)
            decisions = Bool[]
            for step in fixture["steps"]
                before = PS.decode_state(step["state_before"]; root = set.dir)
                tape = PS.decode_tape(step["variates"]; root = set.dir)
                expected = step["expected"]
                after = PS.decode_state(expected["state_after"]; root = set.dir)
                result = Toy.toy_sweep(before, tape, 0)
                @test PS.compare_state(result.state, after, tolerance) == String[]
                @test result.position == expected["variates_consumed"]
                @test result.accepted === PS.decode_value(expected["decisions"]["accepted"])
                @test PS.check_tolerance(
                    tolerance("quantities.residual_sum"), result.residual_sum,
                    PS.decode_value(expected["quantities"]["residual_sum"])
                ).pass
                push!(decisions, result.accepted)

                # The comparison sees what it should.
                bumped = Toy.toy_sweep(before, tape, 0).state
                bumped.forests["toy"].trees[1].leaf_value[1, 2] =
                    nextfloat(bumped.forests["toy"].trees[1].leaf_value[1, 2])
                mismatches = PS.compare_state(bumped, after, tolerance)
                @test length(mismatches) == 1
                @test occursin("forests.toy.trees[0].leaf_value", only(mismatches))
                @test occursin("max 1 ULP at (1, 2)", only(mismatches))
                @test PS.compare_state(bumped, after, _ -> PS.ulp_1()) == String[]
                restructured = Toy.toy_sweep(before, tape, 0).state
                restructured.forests["toy"].trees[1].split_feature[1] = 1
                @test any(contains("split_feature"), PS.compare_state(restructured, after, tolerance))
                relabelled = Toy.toy_sweep(before, tape, 0).state
                relabelled.payload["leaf_of_observation"] = Int64[1, 2, 2, 2]
                @test any(
                    contains("payload.leaf_of_observation: discrete value differs"),
                    PS.compare_state(relabelled, after, tolerance)
                )
            end
            @test decisions == [true, false]
        end

        @testset "trajectory fixture replays" begin
            path = "trajectory/toy-sweep-trajectory.json"
            fixture = set.fixtures[path]
            tolerance(quantity) = PS.tolerance_for(set, path, quantity)
            state = PS.decode_state(fixture["initial_state"]; root = set.dir)
            tape = PS.decode_tape(fixture["variates"]; root = set.dir)
            sweeps = fixture["sweeps"]
            consumed = PS.decode_value(sweeps["variates_consumed"])
            accepted = PS.decode_value(sweeps["discrete"]["accepted"])
            sigma2 = PS.decode_value(sweeps["continuous"]["sigma2"])
            leaf_values = PS.decode_value(sweeps["continuous"]["leaf_values"])
            hashes = sweeps["hashes"]["residuals"]
            @test hashes["gate"] == "reference_platform"
            checkpoints = Dict(c["after_sweep"] => c["state"] for c in fixture["checkpoints"])
            @test tolerance("sweeps.sigma2") == PS.ulp_budget(4; basis = tolerance("sweeps.sigma2").basis)
            position = 0
            for sweep in 1:fixture["n_sweeps"]
                result = Toy.toy_sweep(state, tape, position)
                state, position = result.state, result.position
                @test position == consumed[sweep]
                @test Int64(result.accepted) == accepted[sweep]
                @test PS.check_tolerance(tolerance("sweeps.sigma2"), state.noise, sigma2[sweep]).pass
                @test PS.check_tolerance(
                    tolerance("sweeps.leaf_values"),
                    state.forests["toy"].trees[1].leaf_value[1, 2:3], leaf_values[:, sweep]
                ).pass
                # The toy is exact everywhere, so the hash gate holds here too.
                @test PS.value_sha256(state.residuals) == hashes["sha256"][sweep]
                if haskey(checkpoints, sweep)
                    expected = PS.decode_state(checkpoints[sweep]; root = set.dir)
                    @test PS.compare_state(state, expected, tolerance) == String[]
                end
            end
            @test position == length(tape.kind)
            @test accepted == [1, 0, 1]
        end
    end

    @testset "validator rejects damaged sets" begin
        # Rewrite one document of a copy of the example and bring the
        # manifest's size and hash for it up to date, so that only the
        # intended defect remains.
        function damaged(edit!, path)
            dir = mktempdir()
            target = joinpath(dir, "set")
            cp(example, target)
            file = joinpath(target, split(path, '/')...)
            document = JSON.parsefile(file)
            edit!(document)
            write(file, JSON.json(document))
            if path != "manifest.json"
                manifest_file = joinpath(target, "manifest.json")
                manifest = JSON.parsefile(manifest_file)
                entry = only(filter(e -> e["path"] == path, manifest["files"]))
                entry["bytes"] = filesize(file)
                entry["sha256"] = bytes2hex(open(sha256, file))
                write(manifest_file, JSON.json(manifest))
            end
            return PS.validate_fixture_set(target; known_extensions = known)
        end
        has(errors, text) = any(contains(text), errors)
        step_path = "step/toy-sweep-steps.json"
        trajectory_path = "trajectory/toy-sweep-trajectory.json"

        # The helper itself leaves a valid set valid.
        @test damaged(identity, step_path) == String[]
        @test damaged(identity, "manifest.json") == String[]

        @test PS.validate_fixture_set(mktempdir()) |> only |> startswith("manifest.json is missing")
        @test_throws "invalid parity fixture set" PS.load_fixture_set(mktempdir())

        # File integrity.
        mktempdir() do dir
            target = joinpath(dir, "set")
            cp(example, target)
            file = joinpath(target, "kernel", "toy-log.json")
            write(file, replace(read(file, String), "\"x1\"" => "\"y1\""))
            @test has(PS.validate_fixture_set(target; known_extensions = known), "kernel/toy-log.json: SHA-256")
            cp(joinpath(example, "kernel", "toy-log.json"), file; force = true)
            write(joinpath(target, "stray.txt"), "x")
            @test has(
                PS.validate_fixture_set(target; known_extensions = known),
                "stray.txt: present in the set but not listed"
            )
            rm(joinpath(target, "stray.txt"))
            rm(joinpath(target, "blobs", "sum-input.f64le"))
            errors = PS.validate_fixture_set(target; known_extensions = known)
            @test has(errors, "blobs/sum-input.f64le: listed in the manifest but missing")
            @test has(errors, "blob blobs/sum-input.f64le does not exist")
            write(joinpath(target, "blobs", "sum-input.f64le"), zeros(UInt8, 32))
            @test has(
                PS.validate_fixture_set(target; known_extensions = known),
                "blobs/sum-input.f64le: SHA-256"
            )
        end

        # Manifest content.
        @test has(damaged(m -> m["format"] = "bart-parity-fixture/2", "manifest.json"), "\$.format")
        @test has(
            damaged(m -> delete!(m, "platform"), "manifest.json"),
            "missing required member \"platform\""
        )
        @test has(
            damaged(m -> m["checksum"] = "sha256:" * "0"^64, "manifest.json"),
            "unexpected member \"checksum\""
        )
        @test has(
            damaged(m -> m["variate_source"]["kind"] = "guess", "manifest.json"),
            "\$.variate_source.kind"
        )
        @test has(
            damaged(m -> m["platform"]["fp_contract"] = "maybe", "manifest.json"),
            "\$.platform.fp_contract"
        )
        @test has(
            damaged(m -> m["synthetic"] = false, "manifest.json"),
            "\$.reference_environment.manifest_sha256"
        )
        @test has(
            damaged(m -> m["engine"]["id"] = "stochtree", "manifest.json"),
            "`synthetic` must be true exactly when"
        )
        @test has(
            damaged(m -> delete!(m["tolerances"], "residuals"), "manifest.json"),
            "no tolerance class is declared for \"residuals\""
        )
        @test has(
            damaged(
                m -> m["tolerances"]["sum"] = Dict("class" => "ulp_budget", "budget" => 9),
                "manifest.json"
            ), "missing required member \"basis\""
        )
        @test has(
            damaged(m -> m["files"][1]["role"] = "step", "manifest.json"),
            "kind is \"kernel\" but the manifest lists role \"step\""
        )
        @test has(
            damaged(m -> m["files"][1]["path"] = "../outside.json", "manifest.json"),
            "\$.files[0].path"
        )
        @test has(
            damaged(m -> m["fingerprints"]["model_fingerprint_sha256"] = "abc", "manifest.json"),
            "\$.fingerprints.model_fingerprint_sha256"
        )
        @test damaged(
            m -> m["fingerprints"]["model_fingerprint_sha256"] =
                model_fingerprint(reference_model()), "manifest.json"
        ) == String[]

        # Values.
        first_step(d) = d["steps"][1]
        @test has(
            damaged(
                d -> first_step(d)["state_before"]["noise"]["value"]["decimal"] = 0.26,
                step_path
            ), "does not read back to bits"
        )
        @test has(
            damaged(
                d -> first_step(d)["state_before"]["noise"]["value"]["bits"] = "3fd0",
                step_path
            ), "noise.value.bits"
        )
        @test has(
            damaged(
                d -> first_step(d)["expected"]["decisions"]["accepted"] =
                    Dict("type" => "f64", "bits" => "3ff0000000000000", "decimal" => 1.0), step_path
            ),
            "decisions are discrete"
        )
        @test has(
            damaged(d -> first_step(d)["expected"]["variates_consumed"] = 4, step_path),
            "variates_consumed is 4 but the tape holds 3"
        )
        @test has(
            damaged(d -> d["extensions"]["stochtree"] = Dict("x" => 1), step_path),
            "extensions \"stochtree\" are not known"
        )
        @test has(damaged(d -> d["surprise"] = 1, step_path), "unexpected member \"surprise\"")

        # Trees.
        tree(d) = first_step(d)["state_before"]["forests"]["toy"]["trees"][1]
        @test has(
            damaged(d -> tree(d)["parent"]["values"] = [-1, 0, 1], step_path),
            "node 2 does not name 0 as its parent"
        )
        @test has(damaged(d -> tree(d)["left"]["values"] = [1, -1, 0], step_path), "invalid tree")
        @test has(damaged(d -> tree(d)["right"]["values"] = [1, -1, -1], step_path), "invalid tree")
        @test has(
            damaged(d -> tree(d)["split_feature"]["values"] = [0, 0, -1], step_path),
            "leaf 1 must have split_feature -1"
        )
        @test has(
            damaged(d -> tree(d)["split_feature"]["values"] = [-1, -1, -1], step_path),
            "internal node 0 needs a split_feature"
        )
        @test has(damaged(d -> tree(d)["n_nodes"] = 4, step_path), "n_nodes is 4")
        @test has(
            damaged(step_path) do d
                tree(d)["leaf_value"]["bits"][1] = "3ff0000000000000"
                tree(d)["leaf_value"]["decimal"][1] = 1.0
            end, "internal node 0 must have leaf_value +0.0"
        )
        @test has(
            damaged(step_path) do d
                tree(d)["split_value"]["bits"][2] = "8000000000000000"
                tree(d)["split_value"]["decimal"][2] = -0.0
            end, "leaf 1 must have split_value +0.0"
        )
        @test has(
            damaged(d -> tree(d)["leaf_value"]["shape"] = [3, 1], step_path),
            "leaf_value has shape [3, 1], expected [1, 3]"
        )
        @test has(
            damaged(
                d -> first_step(d)["state_before"]["forests"]["toy"]["rule"] = "ge_left",
                step_path
            ), "forests.toy.rule"
        )

        # Tapes and trajectories.
        @test has(
            damaged(d -> first_step(d)["variates"]["kind"]["values"] = [0, 0, 2], step_path),
            "tape kind must index the vocabulary"
        )
        @test has(
            damaged(d -> first_step(d)["variates"]["length"] = 5, step_path),
            "tape length is 5"
        )
        @test has(
            damaged(d -> d["n_sweeps"] = 4, trajectory_path),
            "sweeps.variates_consumed must have shape [4]"
        )
        @test has(
            damaged(
                d -> d["sweeps"]["variates_consumed"]["values"] = [3, 6, 12],
                trajectory_path
            ), "ends at 12 but the tape holds 9"
        )
        @test has(
            damaged(
                d -> d["sweeps"]["variates_consumed"]["values"] = [6, 3, 9],
                trajectory_path
            ), "nondecreasing"
        )
        @test has(
            damaged(d -> pop!(d["sweeps"]["hashes"]["residuals"]["sha256"]), trajectory_path),
            "needs one hash per sweep (3)"
        )
        @test has(
            damaged(d -> d["checkpoints"][1]["after_sweep"] = 7, trajectory_path),
            "checkpoints must be in increasing order"
        )
        @test has(
            damaged(d -> delete!(d["tolerances"], "sweeps.sigma2"), trajectory_path),
            "no tolerance class is declared for \"sweeps.sigma2\""
        )
        @test has(
            damaged(
                d -> d["sweeps"]["hashes"]["residuals"]["gate"] = "sometimes",
                trajectory_path
            ), "sweeps.hashes.residuals.gate"
        )
    end
end
