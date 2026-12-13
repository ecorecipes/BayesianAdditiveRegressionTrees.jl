# Test support for golden parity fixtures: lossless value encoding, the ULP
# distance and tolerance classes, a JSON Schema checker for the subset of
# keywords test/reference/parity-fixture.schema.json uses, and the reader and
# validator for a fixture set.
#
# The format is specified in design note specs/parity-fixture-format; the
# parity levels it serves are in design note plan/parity-mode. This file is
# test support only. Nothing here is part of the package or exported from it.
#
# No engine is involved: the code reads and checks files. Engine-specific
# state (StochTree's in particular) arrives at milestone M4 through the
# `payload` and `extensions` members, which this reader carries but does not
# interpret.

module ParitySupport

using JSON
using SHA

const FORMAT = "bart-parity-fixture/1"

const ParityFloat = Union{Float64, Float32}

_uint(::Type{Float64}) = UInt64
_uint(::Type{Float32}) = UInt32

# ---------------------------------------------------------------------------
# Bit patterns
# ---------------------------------------------------------------------------

"""
    float_bits_hex(x)

The IEEE-754 bit pattern of a `Float64` (16 digits) or `Float32` (8 digits)
as lowercase hexadecimal, most significant digit first. This is the
authoritative encoding of a float in a fixture: it keeps the sign of zero and
the payload of a NaN.
"""
float_bits_hex(x::T) where {T <: ParityFloat} =
    string(reinterpret(_uint(T), x); base = 16, pad = 2 * sizeof(T))

"""
    float_from_hex(T, s)

Inverse of [`float_bits_hex`](@ref). Throws `ArgumentError` unless `s` is
exactly `2 * sizeof(T)` lowercase hexadecimal digits.
"""
function float_from_hex(::Type{T}, s::AbstractString) where {T <: ParityFloat}
    return reinterpret(T, _uint_from_hex(_uint(T), s))
end

function _uint_from_hex(::Type{U}, s::AbstractString) where {U <: Unsigned}
    n = 2 * sizeof(U)
    (ncodeunits(s) == n && all(c -> c in '0':'9' || c in 'a':'f', s)) || throw(
        ArgumentError("expected $n lowercase hexadecimal digits, got $(repr(s))")
    )
    return parse(U, s; base = 16)
end

# ---------------------------------------------------------------------------
# ULP distance
# ---------------------------------------------------------------------------

# Position of a finite float on the line of representable values, with the
# two zeros at the same point. For one sign, consecutive floats have
# consecutive bit patterns, so the magnitude bits count steps from zero.
function _ordinal(x::T) where {T <: ParityFloat}
    U = _uint(T)
    magnitude = Int128(reinterpret(U, x) & (typemax(U) >> 1))
    return signbit(x) ? -magnitude : magnitude
end

"""
    ulp_distance(a, b)

Number of representable values between two floats of the same type, as a
`UInt64`, or `nothing` where the distance is undefined.

- Identical bit patterns: `0`, whatever the values are (the same infinity,
  the same NaN payload).
- Both finite, same sign: the absolute difference of the bit patterns read
  as integers. This is the definition on the compatibility-mode page.
- `+0.0` and `-0.0`: `0`. The two zeros are one point of the number line, so
  this distance does not see the sign of a zero. The exact-bits tolerance
  class does.
- Both finite, opposite signs: the steps from each value to zero, added. So
  `ulp_distance(nextfloat(0.0), -nextfloat(0.0)) == 2`.
- An infinity against anything but the same infinity: `nothing`. The bit
  pattern of `Inf` follows that of `floatmax`, but an overflow is not a
  one-step rounding difference.
- A NaN against anything but the same bit pattern: `nothing`.

Arguments of different types are an error; nothing is promoted.
"""
function ulp_distance(a::T, b::T) where {T <: ParityFloat}
    U = _uint(T)
    reinterpret(U, a) == reinterpret(U, b) && return UInt64(0)
    (isfinite(a) && isfinite(b)) || return nothing
    return UInt64(abs(_ordinal(a) - _ordinal(b)))
end

ulp_distance(a, b) = throw(
    ArgumentError(
        "ulp_distance needs two Float64 or two Float32 values, got $(typeof(a)) and $(typeof(b))"
    )
)

"""
    UlpReport

Result of [`compare_ulp`](@ref).

- `n`: number of elements compared.
- `max_ulp`: largest defined distance (`0` if no pair has a defined one).
- `max_index`: `CartesianIndex` of the first element attaining `max_ulp`, or
  `nothing` if no pair has a defined distance.
- `actual_at_max`, `expected_at_max`: the two values there, or `nothing`.
- `n_bit_mismatch`, `first_bit_mismatch`: elements whose bit patterns differ.
  This counts `+0.0` against `-0.0` and differing NaN payloads.
- `n_undefined`, `first_undefined`: elements whose distance is undefined.
"""
struct UlpReport
    n::Int
    max_ulp::UInt64
    max_index::Union{Nothing, CartesianIndex}
    actual_at_max::Union{Nothing, Float64, Float32}
    expected_at_max::Union{Nothing, Float64, Float32}
    n_bit_mismatch::Int
    first_bit_mismatch::Union{Nothing, CartesianIndex}
    n_undefined::Int
    first_undefined::Union{Nothing, CartesianIndex}
end

"""
    compare_ulp(actual, expected)

Compare two arrays of the same float type and size element by element and
return an [`UlpReport`](@ref) with the maximum distance and where it occurs.
Two scalars are compared as zero-dimensional arrays. A difference of element
type or of size is an `ArgumentError`, not a failed comparison.
"""
function compare_ulp(actual::AbstractArray{T}, expected::AbstractArray{T}) where {T <: ParityFloat}
    size(actual) == size(expected) || throw(
        ArgumentError(
            "compare_ulp needs equal sizes, got $(size(actual)) and $(size(expected))"
        )
    )
    max_ulp = UInt64(0)
    max_index = nothing
    n_bit = 0
    first_bit = nothing
    n_undefined = 0
    first_undefined = nothing
    for index in CartesianIndices(expected)
        a = actual[index]
        e = expected[index]
        distance = ulp_distance(a, e)
        if reinterpret(_uint(T), a) != reinterpret(_uint(T), e)
            n_bit += 1
            first_bit === nothing && (first_bit = index)
        end
        if distance === nothing
            n_undefined += 1
            first_undefined === nothing && (first_undefined = index)
        elseif max_index === nothing || distance > max_ulp
            max_ulp = distance
            max_index = index
        end
    end
    at(x) = max_index === nothing ? nothing : x[max_index]
    return UlpReport(
        length(expected), max_ulp, max_index, at(actual), at(expected),
        n_bit, first_bit, n_undefined, first_undefined
    )
end

compare_ulp(actual::T, expected::T) where {T <: ParityFloat} =
    compare_ulp(fill(actual), fill(expected))

compare_ulp(actual, expected) = throw(
    ArgumentError(
        "compare_ulp needs two Float64 or two Float32 values or arrays of one element type, " *
            "got $(typeof(actual)) and $(typeof(expected))"
    )
)

# ---------------------------------------------------------------------------
# Tolerance classes
# ---------------------------------------------------------------------------

"""
    Tolerance

One of the three tolerance classes a fixture may declare for a continuous
quantity. Build one with [`exact_bits`](@ref), [`ulp_1`](@ref),
[`ulp_budget`](@ref) or [`parse_tolerance`](@ref).
"""
struct Tolerance
    class::Symbol
    budget::UInt64
    basis::String
end

"Identical bit patterns, including the sign of zero and NaN payloads."
exact_bits() = Tolerance(:exact_bits, 0, "")

"At most 1 ULP by [`ulp_distance`](@ref); an undefined distance fails."
ulp_1() = Tolerance(:ulp_1, 1, "")

"""
    ulp_budget(budget; basis)

At most `budget` ULP, with `budget >= 2` and a nonempty statement of where
the budget comes from. An undefined distance fails.
"""
function ulp_budget(budget::Integer; basis::AbstractString)
    budget >= 2 || throw(
        ArgumentError(
            "an ULP budget must be at least 2 (use ulp_1 or exact_bits below that), got $budget"
        )
    )
    isempty(basis) && throw(ArgumentError("an ULP budget needs a nonempty basis"))
    return Tolerance(:ulp_budget, UInt64(budget), String(basis))
end

"""
    parse_tolerance(obj)

Build a [`Tolerance`](@ref) from its JSON form: `{"class": "exact_bits"}`,
`{"class": "ulp_1"}` or `{"class": "ulp_budget", "budget": n, "basis": "..."}`.
"""
function parse_tolerance(obj::AbstractDict)
    class = get(obj, "class", nothing)
    extra = setdiff(keys(obj), class == "ulp_budget" ? ("class", "budget", "basis") : ("class",))
    isempty(extra) || throw(
        ArgumentError(
            "tolerance of class $(repr(class)) has unexpected members $(sort!(collect(extra)))"
        )
    )
    class == "exact_bits" && return exact_bits()
    class == "ulp_1" && return ulp_1()
    if class == "ulp_budget"
        budget = get(obj, "budget", nothing)
        (budget isa Integer && !(budget isa Bool)) || throw(
            ArgumentError(
                "ulp_budget needs an integer budget, got $(repr(budget))"
            )
        )
        basis = get(obj, "basis", nothing)
        basis isa AbstractString || throw(
            ArgumentError(
                "ulp_budget needs a basis string, got $(repr(basis))"
            )
        )
        return ulp_budget(budget; basis)
    end
    throw(
        ArgumentError(
            "tolerance class must be \"exact_bits\", \"ulp_1\" or \"ulp_budget\", got $(repr(class))"
        )
    )
end

"""
    passes(tolerance, report)

Whether an [`UlpReport`](@ref) satisfies a tolerance class.
"""
function passes(tolerance::Tolerance, report::UlpReport)
    tolerance.class === :exact_bits && return report.n_bit_mismatch == 0
    return report.n_undefined == 0 && report.max_ulp <= tolerance.budget
end

"""
    check_tolerance(tolerance, actual, expected)

Compare with [`compare_ulp`](@ref) and return `(; pass, report, message)`.
`message` states the class, the maximum distance and its location, whether
or not the comparison passes.
"""
function check_tolerance(tolerance::Tolerance, actual, expected)
    report = compare_ulp(actual, expected)
    pass = passes(tolerance, report)
    limit = tolerance.class === :exact_bits ? "exact bits" : "<= $(Int(tolerance.budget)) ULP"
    where_max = report.max_index === nothing ? "" :
        " at $(Tuple(report.max_index)) (actual $(report.actual_at_max), " *
        "expected $(report.expected_at_max))"
    message = string(
        pass ? "pass" : "FAIL", " [", limit, "]: max ", Int128(report.max_ulp),
        " ULP", where_max, "; ", report.n_bit_mismatch, " of ", report.n,
        " bit patterns differ",
        report.first_bit_mismatch === nothing ? "" :
            " (first at $(Tuple(report.first_bit_mismatch)))",
        report.n_undefined == 0 ? "" :
            "; $(report.n_undefined) undefined distances (first at $(Tuple(report.first_undefined)))"
    )
    return (; pass, report, message)
end

# ---------------------------------------------------------------------------
# Ordered JSON writer
# ---------------------------------------------------------------------------
#
# Fixture files are hashed, so the bytes a generator writes must not depend on
# a JSON library's key order or number formatting. An object is a vector of
# pairs, written in the order given.

const JSONObject = Vector{Pair{String, Any}}

"Build an ordered JSON object from pairs."
object(pairs::Pair...) = Pair{String, Any}[String(k) => v for (k, v) in pairs]

_is_scalar(x) = x === nothing || x isa Union{Bool, Real, AbstractString}

function _write_string(io::IO, s::AbstractString)
    print(io, '"')
    for c in s
        if c == '"'
            print(io, "\\\"")
        elseif c == '\\'
            print(io, "\\\\")
        elseif c == '\n'
            print(io, "\\n")
        elseif c == '\t'
            print(io, "\\t")
        elseif c == '\r'
            print(io, "\\r")
        elseif c < ' '
            print(io, "\\u", string(UInt16(c); base = 16, pad = 4))
        else
            print(io, c)
        end
    end
    print(io, '"')
    return nothing
end

function _write_json(io::IO, x, depth::Int)
    pad = "  "^(depth + 1)
    if x === nothing
        print(io, "null")
    elseif x isa Bool
        print(io, x ? "true" : "false")
    elseif x isa Integer
        print(io, x)
    elseif x isa AbstractFloat
        isfinite(x) || throw(
            ArgumentError(
                "JSON cannot hold $x; encode floats with encode_value"
            )
        )
        # Shortest decimal that reads back to the same bits.
        print(io, string(x))
    elseif x isa AbstractString
        _write_string(io, x)
    elseif x isa JSONObject
        if isempty(x)
            print(io, "{}")
        else
            print(io, "{\n")
            for (i, (key, value)) in enumerate(x)
                print(io, pad)
                _write_string(io, key)
                print(io, ": ")
                _write_json(io, value, depth + 1)
                print(io, i == length(x) ? "\n" : ",\n")
            end
            print(io, "  "^depth, "}")
        end
    elseif x isa AbstractVector
        if all(_is_scalar, x)
            print(io, "[")
            for (i, value) in enumerate(x)
                i > 1 && print(io, ", ")
                _write_json(io, value, depth + 1)
            end
            print(io, "]")
        else
            print(io, "[\n")
            for (i, value) in enumerate(x)
                print(io, pad)
                _write_json(io, value, depth + 1)
                print(io, i == length(x) ? "\n" : ",\n")
            end
            print(io, "  "^depth, "]")
        end
    else
        throw(ArgumentError("cannot write a $(typeof(x)) as JSON"))
    end
    return nothing
end

"""
    to_json(x)

Deterministic JSON text for `nothing`, booleans, integers, finite floats,
strings, vectors and ordered objects built with [`object`](@ref). Ends with a
newline.
"""
function to_json(x)
    io = IOBuffer()
    _write_json(io, x, 0)
    print(io, '\n')
    return String(take!(io))
end

# ---------------------------------------------------------------------------
# Typed values
# ---------------------------------------------------------------------------

const _FLOAT_TAGS = Dict("f64" => Float64, "f32" => Float32)
const _VALUE_TAGS =
    ("f64", "f32", "i64", "u64", "bool", "str", "f64[]", "f32[]", "i64[]", "u64[]")

_tag(::Type{Float64}) = "f64"
_tag(::Type{Float32}) = "f32"
_tag(::Type{Int64}) = "i64"
_tag(::Type{UInt64}) = "u64"

# The readable mirror of a float: a JSON number that reads back to the same
# bits, or one of three strings for the values JSON has no number for.
function _decimal(x::ParityFloat)
    isnan(x) && return "NaN"
    isinf(x) && return x > 0 ? "Infinity" : "-Infinity"
    return x
end

# Little-endian bytes of an array in column-major order: the content of a
# blob, and the input of value_sha256.
function _le_bytes(a::AbstractArray{T}) where {T <: Union{ParityFloat, Int64, UInt64}}
    U = T <: ParityFloat ? _uint(T) : T
    words = htol.(reinterpret(U, collect(vec(a))))
    return collect(reinterpret(UInt8, words))
end

"""
    value_sha256(a)

SHA-256, as lowercase hexadecimal, of the little-endian bytes of an array of
`Float64`, `Float32`, `Int64` or `UInt64` in column-major order. This is the
hash a blob carries and the hash a trajectory's `hashes` entries use.
"""
value_sha256(a::AbstractArray) = bytes2hex(sha256(_le_bytes(a)))

"""
    encode_value(x)

The ordered JSON object for a typed value: a `Float64`, `Float32`, `Int64`,
`UInt64`, `Bool` or string, or an array of one of the four numeric types.
Floats carry `bits` (authoritative) and `decimal` (readable).
"""
encode_value(x::T) where {T <: ParityFloat} =
    object("type" => _tag(T), "bits" => float_bits_hex(x), "decimal" => _decimal(x))
encode_value(x::Int64) = object("type" => "i64", "value" => x)
encode_value(x::UInt64) =
    object("type" => "u64", "bits" => string(x; base = 16, pad = 16))
encode_value(x::Bool) = object("type" => "bool", "value" => x)
encode_value(x::AbstractString) = object("type" => "str", "value" => String(x))

function encode_value(a::AbstractArray{T}) where {T <: ParityFloat}
    return object(
        "type" => _tag(T) * "[]", "shape" => collect(size(a)),
        "bits" => Any[float_bits_hex(x) for x in vec(a)],
        "decimal" => Any[_decimal(x) for x in vec(a)]
    )
end
encode_value(a::AbstractArray{Int64}) =
    object("type" => "i64[]", "shape" => collect(size(a)), "values" => Any[x for x in vec(a)])
encode_value(a::AbstractArray{UInt64}) = object(
    "type" => "u64[]", "shape" => collect(size(a)),
    "bits" => Any[string(x; base = 16, pad = 16) for x in vec(a)]
)

encode_value(x) = throw(
    ArgumentError(
        "no fixture encoding for a $(typeof(x)); integers must be Int64 or UInt64"
    )
)

"""
    encode_blob(root, path, a)

Write the array `a` as a raw little-endian blob at `joinpath(root, path)` and
return the typed value that refers to it. `path` uses forward slashes.
"""
function encode_blob(
        root::AbstractString, path::AbstractString,
        a::AbstractArray{T}
    ) where {T <: Union{ParityFloat, Int64, UInt64}}
    _check_relative(path)
    target = joinpath(root, split(path, '/')...)
    mkpath(dirname(target))
    bytes = _le_bytes(a)
    write(target, bytes)
    return object(
        "type" => _tag(T) * "[]", "shape" => collect(size(a)),
        "blob" => object("path" => String(path), "sha256" => bytes2hex(sha256(bytes)))
    )
end

function _check_relative(path::AbstractString)
    ok = !isempty(path) && !startswith(path, '/') && !occursin('\\', path) &&
        all(part -> !(part in ("", ".", "..")), split(path, '/'))
    ok || throw(
        ArgumentError(
            "a fixture path must be relative, use forward slashes and stay inside the set, " *
                "got $(repr(path))"
        )
    )
    return path
end

function _decode_float(::Type{T}, bits, decimal) where {T <: ParityFloat}
    bits isa AbstractString || throw(ArgumentError("bits must be a string, got $(repr(bits))"))
    x = float_from_hex(T, bits)
    ok = if decimal isa AbstractString
        (decimal == "NaN" && isnan(x)) || (decimal == "Infinity" && x == T(Inf)) ||
            (decimal == "-Infinity" && x == T(-Inf))
    elseif decimal isa Real && !(decimal isa Bool)
        isfinite(x) && reinterpret(_uint(T), T(decimal)) == reinterpret(_uint(T), x)
    else
        false
    end
    ok || throw(
        ArgumentError(
            "decimal $(repr(decimal)) does not read back to bits $bits ($(repr(x)))"
        )
    )
    return x
end

function _decode_int(value)
    if value isa Integer && !(value isa Bool)
        typemin(Int64) <= value <= typemax(Int64) || throw(
            ArgumentError(
                "integer $value is outside the Int64 range"
            )
        )
        return Int64(value)
    elseif value isa AbstractString && occursin(r"^-?(0|[1-9][0-9]*)$", value)
        parsed = tryparse(Int64, value)
        parsed === nothing && throw(ArgumentError("integer $value is outside the Int64 range"))
        return parsed
    end
    throw(ArgumentError("expected an integer or a decimal integer string, got $(repr(value))"))
end

function _shape(obj)
    shape = get(obj, "shape", nothing)
    (
        shape isa AbstractVector && !isempty(shape) &&
            all(d -> d isa Integer && !(d isa Bool) && d >= 0, shape)
    ) || throw(
        ArgumentError(
            "shape must be a nonempty array of nonnegative integers, got $(repr(shape))"
        )
    )
    return Tuple(Int(d) for d in shape)
end

function _blob_words(::Type{U}, blob, count::Int, root) where {U <: Unsigned}
    root === nothing && throw(
        ArgumentError(
            "the value is stored in a blob; pass the fixture set directory as `root`"
        )
    )
    path = _check_relative(String(get(blob, "path", "")))
    file = joinpath(root, split(path, '/')...)
    isfile(file) || throw(ArgumentError("blob $path does not exist"))
    bytes = read(file)
    digest = bytes2hex(sha256(bytes))
    digest == get(blob, "sha256", nothing) || throw(
        ArgumentError(
            "blob $path has SHA-256 $digest, the value records $(repr(get(blob, "sha256", nothing)))"
        )
    )
    length(bytes) == count * sizeof(U) || throw(
        ArgumentError(
            "blob $path holds $(length(bytes)) bytes, the shape needs $(count * sizeof(U))"
        )
    )
    return ltoh.(collect(reinterpret(U, bytes)))
end

"""
    decode_value(obj; root = nothing)

Decode a typed value from its parsed JSON form. Floats come from `bits`; the
`decimal` mirror must read back to the same bits or the value is rejected.
Arrays are returned with their recorded shape (column-major). `root` is the
fixture set directory, needed only for values stored in a blob, whose hash
and length are checked.
"""
function decode_value(obj; root = nothing)
    obj isa AbstractDict || throw(ArgumentError("a typed value must be an object, got $(typeof(obj))"))
    tag = get(obj, "type", nothing)
    if tag == "f64" || tag == "f32"
        return _decode_float(_FLOAT_TAGS[tag], get(obj, "bits", nothing), get(obj, "decimal", nothing))
    elseif tag == "i64"
        return _decode_int(get(obj, "value", nothing))
    elseif tag == "u64"
        return _uint_from_hex(UInt64, String(get(obj, "bits", "")))
    elseif tag == "bool"
        value = get(obj, "value", nothing)
        value isa Bool || throw(ArgumentError("bool value must be true or false, got $(repr(value))"))
        return value
    elseif tag == "str"
        value = get(obj, "value", nothing)
        value isa AbstractString || throw(ArgumentError("str value must be a string, got $(repr(value))"))
        return String(value)
    elseif tag in ("f64[]", "f32[]", "i64[]", "u64[]")
        shape = _shape(obj)
        count = prod(shape)
        blob = get(obj, "blob", nothing)
        flat = if tag == "i64[]"
            if blob !== nothing
                reinterpret(Int64, _blob_words(UInt64, blob, count, root))
            else
                values = get(obj, "values", nothing)
                values isa AbstractVector || throw(ArgumentError("i64[] needs values or a blob"))
                Int64[_decode_int(v) for v in values]
            end
        elseif tag == "u64[]"
            if blob !== nothing
                _blob_words(UInt64, blob, count, root)
            else
                bits = get(obj, "bits", nothing)
                bits isa AbstractVector || throw(ArgumentError("u64[] needs bits or a blob"))
                UInt64[_uint_from_hex(UInt64, String(b)) for b in bits]
            end
        else
            T = _FLOAT_TAGS[chopsuffix(tag, "[]")]
            if blob !== nothing
                reinterpret(T, _blob_words(_uint(T), blob, count, root))
            else
                bits = get(obj, "bits", nothing)
                decimal = get(obj, "decimal", nothing)
                (
                    bits isa AbstractVector && decimal isa AbstractVector &&
                        length(bits) == length(decimal)
                ) || throw(
                    ArgumentError(
                        "$tag needs bits and decimal arrays of one length, or a blob"
                    )
                )
                T[_decode_float(T, b, d) for (b, d) in zip(bits, decimal)]
            end
        end
        length(flat) == count || throw(
            ArgumentError(
                "$tag has $(length(flat)) elements, shape $(collect(shape)) needs $count"
            )
        )
        return reshape(collect(flat), shape)
    end
    throw(ArgumentError("unknown value type $(repr(tag)); known types are $(join(_VALUE_TAGS, ", "))"))
end

_is_float_tag(tag) = tag in ("f64", "f32", "f64[]", "f32[]")

function decode_named(obj; root = nothing)
    obj isa AbstractDict || throw(ArgumentError("expected an object of named values"))
    return Dict{String, Any}(String(k) => decode_value(v; root) for (k, v) in obj)
end

encode_named(values::AbstractDict) =
    Pair{String, Any}[k => encode_value(values[k]) for k in sort!(collect(keys(values)))]

# ---------------------------------------------------------------------------
# Generic sampler state
# ---------------------------------------------------------------------------

"""
    Tree

One tree as arrays indexed by node. Node ids are zero-based positions; node 0
is the root and `-1` means "none". `leaf_value` has one column per node and
`leaf_dimension` rows. Slots that do not apply (the split of a leaf, the
value of an internal node) hold `+0.0`, and a leaf's `split_feature` is `-1`.
`payload` holds further per-node or per-tree values whose meaning the
profile defines.
"""
struct Tree
    parent::Vector{Int64}
    left::Vector{Int64}
    right::Vector{Int64}
    split_feature::Vector{Int64}
    split_value::Vector{<:ParityFloat}
    leaf_value::Matrix{<:ParityFloat}
    payload::Dict{String, Any}
end

struct Forest
    rule::String
    leaf_dimension::Int
    trees::Vector{Tree}
    payload::Dict{String, Any}
end

struct State
    forests::Dict{String, Forest}
    residuals::Union{Nothing, Vector{<:ParityFloat}}
    residual_convention::Union{Nothing, String}
    noise_parameter::Union{Nothing, String}
    noise::Union{Nothing, ParityFloat}
    payload::Dict{String, Any}
end

"""
    Tape

A recorded sequence of random variates. Draw `i` (one-based here) has kind
`vocabulary[kind[i] + 1]` and value `value[i]`.
"""
struct Tape
    vocabulary::Vector{String}
    kind::Vector{Int64}
    value::Vector{<:ParityFloat}
    payload::Dict{String, Any}
end

n_nodes(tree::Tree) = length(tree.parent)
is_leaf(tree::Tree, node::Integer) = tree.left[node + 1] == -1

function _tree_problems(tree::Tree, leaf_dimension::Int)
    problems = String[]
    n = n_nodes(tree)
    n >= 1 || return ["a tree needs at least one node"]
    for (name, a) in (
            ("left", tree.left), ("right", tree.right),
            ("split_feature", tree.split_feature), ("split_value", tree.split_value),
        )
        length(a) == n || push!(problems, "$name has $(length(a)) entries for $n nodes")
    end
    size(tree.leaf_value) == (leaf_dimension, n) || push!(
        problems,
        "leaf_value has shape $(collect(size(tree.leaf_value))), expected [$leaf_dimension, $n]"
    )
    isempty(problems) || return problems
    tree.parent[1] == -1 || push!(problems, "node 0 must be the root with parent -1")
    reached = 0
    stack = [0]
    seen = falses(n)
    while !isempty(stack)
        node = pop!(stack)
        if seen[node + 1]
            push!(problems, "node $node is reached twice")
            continue
        end
        seen[node + 1] = true
        reached += 1
        l, r = tree.left[node + 1], tree.right[node + 1]
        if l == -1 && r == -1
            tree.split_feature[node + 1] == -1 ||
                push!(problems, "leaf $node must have split_feature -1")
            reinterpret(UInt64, Float64(tree.split_value[node + 1])) == 0 ||
                push!(problems, "leaf $node must have split_value +0.0")
        elseif 0 <= l < n && 0 <= r < n && l != r
            tree.split_feature[node + 1] >= 0 ||
                push!(problems, "internal node $node needs a split_feature >= 0")
            all(v -> reinterpret(UInt64, Float64(v)) == 0, view(tree.leaf_value, :, node + 1)) ||
                push!(problems, "internal node $node must have leaf_value +0.0")
            for child in (l, r)
                tree.parent[child + 1] == node ||
                    push!(problems, "node $child does not name $node as its parent")
                push!(stack, child)
            end
        else
            push!(problems, "node $node has children ($l, $r); need both -1 or two distinct ids below $n")
        end
    end
    reached == n || push!(problems, "$reached of $n nodes are reachable from the root")
    return problems
end

_float_vector(x, what) = x isa Vector{<:ParityFloat} ? x :
    throw(ArgumentError("$what must be a one-dimensional f64[] or f32[]"))
_int_vector(x, what) = x isa Vector{Int64} ? x :
    throw(ArgumentError("$what must be a one-dimensional i64[]"))

function decode_tree(obj, leaf_dimension::Int; root = nothing)
    field(name) = decode_value(obj[name]; root)
    leaf_value = field("leaf_value")
    leaf_value isa Matrix{<:ParityFloat} || throw(
        ArgumentError(
            "leaf_value must be a two-dimensional f64[] or f32[] of shape [leaf_dimension, n_nodes]"
        )
    )
    tree = Tree(
        _int_vector(field("parent"), "parent"), _int_vector(field("left"), "left"),
        _int_vector(field("right"), "right"),
        _int_vector(field("split_feature"), "split_feature"),
        _float_vector(field("split_value"), "split_value"), leaf_value,
        decode_named(get(obj, "payload", Dict{String, Any}()); root)
    )
    declared = get(obj, "n_nodes", nothing)
    declared == n_nodes(tree) || throw(
        ArgumentError(
            "n_nodes is $(repr(declared)) but parent has $(n_nodes(tree)) entries"
        )
    )
    problems = _tree_problems(tree, leaf_dimension)
    isempty(problems) || throw(ArgumentError("invalid tree: " * join(problems, "; ")))
    return tree
end

function decode_forest(obj; root = nothing)
    leaf_dimension = Int(obj["leaf_dimension"])
    trees = Tree[]
    for (i, tree) in enumerate(obj["trees"])
        try
            push!(trees, decode_tree(tree, leaf_dimension; root))
        catch err
            err isa ArgumentError || rethrow()
            throw(ArgumentError("trees[$(i - 1)]: " * err.msg))
        end
    end
    return Forest(
        String(obj["rule"]), leaf_dimension, trees,
        decode_named(get(obj, "payload", Dict{String, Any}()); root)
    )
end

function decode_state(obj; root = nothing)
    forests = Dict{String, Forest}()
    for (name, forest) in obj["forests"]
        try
            forests[String(name)] = decode_forest(forest; root)
        catch err
            err isa ArgumentError || rethrow()
            throw(ArgumentError("forests.$name: " * err.msg))
        end
    end
    residuals = obj["residuals"]
    noise = obj["noise"]
    noise_value = noise === nothing ? nothing : decode_value(noise["value"]; root)
    noise_value isa Union{Nothing, ParityFloat} ||
        throw(ArgumentError("noise.value must be an f64 or f32 scalar"))
    return State(
        forests,
        residuals === nothing ? nothing :
            _float_vector(decode_value(residuals["value"]; root), "residuals.value"),
        residuals === nothing ? nothing : String(residuals["convention"]),
        noise === nothing ? nothing : String(noise["parameter"]),
        noise_value,
        decode_named(obj["payload"]; root)
    )
end

function decode_tape(obj; root = nothing)
    vocabulary = String[String(v) for v in obj["vocabulary"]]
    kind = _int_vector(decode_value(obj["kind"]; root), "tape kind")
    value = _float_vector(decode_value(obj["value"]; root), "tape value")
    declared = obj["length"]
    (length(kind) == declared && length(value) == declared) || throw(
        ArgumentError(
            "tape length is $declared but kind has $(length(kind)) and value has $(length(value)) entries"
        )
    )
    allunique(vocabulary) || throw(ArgumentError("tape vocabulary has repeated names"))
    all(k -> 0 <= k < length(vocabulary), kind) || throw(
        ArgumentError(
            "tape kind must index the vocabulary (0 to $(length(vocabulary) - 1))"
        )
    )
    return Tape(
        vocabulary, kind, value,
        decode_named(get(obj, "payload", Dict{String, Any}()); root)
    )
end

function encode_tree(tree::Tree)
    out = object(
        "n_nodes" => n_nodes(tree), "parent" => encode_value(tree.parent),
        "left" => encode_value(tree.left), "right" => encode_value(tree.right),
        "split_feature" => encode_value(tree.split_feature),
        "split_value" => encode_value(tree.split_value),
        "leaf_value" => encode_value(tree.leaf_value)
    )
    isempty(tree.payload) || push!(out, "payload" => encode_named(tree.payload))
    return out
end

function encode_forest(forest::Forest)
    out = object(
        "rule" => forest.rule, "leaf_dimension" => forest.leaf_dimension,
        "trees" => Any[encode_tree(t) for t in forest.trees]
    )
    isempty(forest.payload) || push!(out, "payload" => encode_named(forest.payload))
    return out
end

function encode_state(state::State)
    forests = Pair{String, Any}[
        name => encode_forest(state.forests[name]) for name in sort!(collect(keys(state.forests)))
    ]
    residuals = state.residuals === nothing ? nothing :
        object(
            "convention" => state.residual_convention,
            "value" => encode_value(state.residuals)
        )
    noise = state.noise === nothing ? nothing :
        object("parameter" => state.noise_parameter, "value" => encode_value(state.noise))
    return object(
        "forests" => forests, "residuals" => residuals, "noise" => noise,
        "payload" => encode_named(state.payload)
    )
end

function encode_tape(tape::Tape)
    out = object(
        "length" => length(tape.kind), "vocabulary" => Any[v for v in tape.vocabulary],
        "kind" => encode_value(tape.kind), "value" => encode_value(tape.value)
    )
    isempty(tape.payload) || push!(out, "payload" => encode_named(tape.payload))
    return out
end

# ---------------------------------------------------------------------------
# Comparing states
# ---------------------------------------------------------------------------

function _compare_value!(out, quantity, label, tolerance, actual, expected)
    if typeof(actual) != typeof(expected)
        push!(out, "$label: type $(typeof(actual)), expected $(typeof(expected))")
    elseif expected isa ParityFloat || expected isa AbstractArray{<:ParityFloat}
        if expected isa AbstractArray && size(actual) != size(expected)
            push!(out, "$label: size $(size(actual)), expected $(size(expected))")
        else
            result = check_tolerance(tolerance(quantity), actual, expected)
            result.pass || push!(out, "$label ($quantity): $(result.message)")
        end
    elseif !isequal(actual, expected)
        push!(out, "$label: discrete value differs")
    end
    return out
end

function _compare_named!(out, prefix, label, tolerance, actual, expected)
    if Set(keys(actual)) != Set(keys(expected))
        push!(
            out, "$label: names $(sort!(collect(keys(actual)))), " *
                "expected $(sort!(collect(keys(expected))))"
        )
        return out
    end
    for name in sort!(collect(keys(expected)))
        _compare_value!(out, "$prefix.$name", "$label.$name", tolerance, actual[name], expected[name])
    end
    return out
end

"""
    compare_state(actual, expected, tolerance)

Compare two [`State`](@ref)s and return a vector of mismatch descriptions,
empty when they agree. Structure, rules and every integer, boolean and
string must be identical. Each float quantity is checked against
`tolerance(quantity)`, a [`Tolerance`](@ref), where `quantity` is one of
`residuals`, `noise`, `payload.<name>`, `forests.<forest>.split_value`,
`forests.<forest>.leaf_value` and `forests.<forest>.payload.<name>` (forest
and tree payloads share that last form).
"""
function compare_state(actual::State, expected::State, tolerance)
    out = String[]
    if Set(keys(actual.forests)) != Set(keys(expected.forests))
        push!(
            out, "forests: names $(sort!(collect(keys(actual.forests)))), " *
                "expected $(sort!(collect(keys(expected.forests))))"
        )
        return out
    end
    for name in sort!(collect(keys(expected.forests)))
        a, e = actual.forests[name], expected.forests[name]
        prefix = "forests.$name"
        a.rule == e.rule || push!(out, "$prefix.rule: $(a.rule), expected $(e.rule)")
        a.leaf_dimension == e.leaf_dimension || push!(
            out,
            "$prefix.leaf_dimension: $(a.leaf_dimension), expected $(e.leaf_dimension)"
        )
        _compare_named!(out, "$prefix.payload", "$prefix.payload", tolerance, a.payload, e.payload)
        if length(a.trees) != length(e.trees)
            push!(out, "$prefix: $(length(a.trees)) trees, expected $(length(e.trees))")
            continue
        end
        for (i, (ta, te)) in enumerate(zip(a.trees, e.trees))
            label = "$prefix.trees[$(i - 1)]"
            for field in (:parent, :left, :right, :split_feature)
                getfield(ta, field) == getfield(te, field) ||
                    push!(out, "$label.$field: tree structure or rule differs")
            end
            _compare_value!(
                out, "$prefix.split_value", "$label.split_value", tolerance,
                ta.split_value, te.split_value
            )
            _compare_value!(
                out, "$prefix.leaf_value", "$label.leaf_value", tolerance,
                ta.leaf_value, te.leaf_value
            )
            _compare_named!(
                out, "$prefix.payload", "$label.payload", tolerance,
                ta.payload, te.payload
            )
        end
    end
    actual.residual_convention == expected.residual_convention || push!(
        out,
        "residuals.convention: $(repr(actual.residual_convention)), " *
            "expected $(repr(expected.residual_convention))"
    )
    _compare_value!(out, "residuals", "residuals", tolerance, actual.residuals, expected.residuals)
    actual.noise_parameter == expected.noise_parameter || push!(
        out,
        "noise.parameter: $(repr(actual.noise_parameter)), expected $(repr(expected.noise_parameter))"
    )
    _compare_value!(out, "noise", "noise", tolerance, actual.noise, expected.noise)
    _compare_named!(out, "payload", "payload", tolerance, actual.payload, expected.payload)
    return out
end

# ---------------------------------------------------------------------------
# JSON Schema checker
# ---------------------------------------------------------------------------
#
# Covers the draft 2020-12 keywords the fixture schema uses. A keyword it does
# not know is an error, not something to skip: a schema this checker cannot
# fully enforce must not be reported as satisfied.

const _ANNOTATIONS = ("\$schema", "\$id", "\$defs", "\$comment", "title", "description")
const _ASSERTIONS = (
    "\$ref", "type", "const", "enum", "required", "properties",
    "additionalProperties", "propertyNames", "items", "minItems", "maxItems", "uniqueItems",
    "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "minLength", "pattern",
    "allOf", "anyOf", "oneOf", "not", "if", "then", "else",
)

_is_number(x) = x isa Real && !(x isa Bool)

function _has_type(x, t)
    t == "object" && return x isa AbstractDict
    t == "array" && return x isa AbstractVector
    t == "string" && return x isa AbstractString
    t == "boolean" && return x isa Bool
    t == "null" && return x === nothing
    t == "number" && return _is_number(x)
    t == "integer" && return _is_number(x) &&
        (x isa Integer || (isfinite(x) && x == trunc(x)))
    throw(ArgumentError("unsupported JSON Schema type $(repr(t))"))
end

function _json_equal(a, b)
    if a isa Bool || b isa Bool
        return a isa Bool && b isa Bool && a == b
    elseif _is_number(a) && _is_number(b)
        return a == b
    elseif a isa AbstractString && b isa AbstractString
        return a == b
    elseif a isa AbstractVector && b isa AbstractVector
        return length(a) == length(b) && all(_json_equal(x, y) for (x, y) in zip(a, b))
    elseif a isa AbstractDict && b isa AbstractDict
        return length(a) == length(b) &&
            all(haskey(b, k) && _json_equal(v, b[k]) for (k, v) in a)
    end
    return a === nothing && b === nothing
end

function _resolve(ref, root)
    prefix = "#/\$defs/"
    (ref isa AbstractString && startswith(ref, prefix)) || throw(
        ArgumentError(
            "only local references of the form #/\$defs/<name> are supported, got $(repr(ref))"
        )
    )
    name = chopprefix(ref, prefix)
    defs = get(root, "\$defs", nothing)
    (defs isa AbstractDict && haskey(defs, name)) || throw(
        ArgumentError(
            "unresolved schema reference $(repr(ref))"
        )
    )
    return defs[name]
end

_schema_errors(x, schema, root, path) = _check_schema!(String[], x, schema, root, path)

function _check_schema!(errors, x, schema, root, path)
    schema === true && return errors
    if schema === false
        push!(errors, "$path: not allowed here")
        return errors
    end
    schema isa AbstractDict || throw(
        ArgumentError(
            "a schema must be an object or a boolean, got $(typeof(schema))"
        )
    )
    for key in keys(schema)
        (key in _ANNOTATIONS || key in _ASSERTIONS) || throw(
            ArgumentError(
                "unsupported JSON Schema keyword $(repr(key)) (schema reached at $path)"
            )
        )
    end
    haskey(schema, "\$ref") && _check_schema!(errors, x, _resolve(schema["\$ref"], root), root, path)
    if haskey(schema, "type")
        types = schema["type"] isa AbstractVector ? schema["type"] : [schema["type"]]
        any(t -> _has_type(x, t), types) ||
            push!(errors, "$path: expected type $(join(types, " or "))")
    end
    haskey(schema, "const") && !_json_equal(x, schema["const"]) &&
        push!(errors, "$path: expected $(repr(schema["const"])), got $(repr(x))")
    haskey(schema, "enum") && !any(v -> _json_equal(x, v), schema["enum"]) &&
        push!(errors, "$path: $(repr(x)) is not one of the allowed values")
    if x isa AbstractDict
        for name in get(schema, "required", ())
            haskey(x, name) || push!(errors, "$path: missing required member $(repr(name))")
        end
        properties = get(schema, "properties", Dict{String, Any}())
        for (name, subschema) in properties
            haskey(x, name) && _check_schema!(errors, x[name], subschema, root, "$path.$name")
        end
        if haskey(schema, "additionalProperties")
            for (name, value) in x
                haskey(properties, name) && continue
                if schema["additionalProperties"] === false
                    push!(errors, "$path: unexpected member $(repr(name))")
                else
                    _check_schema!(errors, value, schema["additionalProperties"], root, "$path.$name")
                end
            end
        end
        if haskey(schema, "propertyNames")
            for name in keys(x)
                _check_schema!(errors, String(name), schema["propertyNames"], root, "$path.<name $name>")
            end
        end
    end
    if x isa AbstractVector
        if haskey(schema, "items")
            for (i, value) in enumerate(x)
                _check_schema!(errors, value, schema["items"], root, "$path[$(i - 1)]")
            end
        end
        haskey(schema, "minItems") && length(x) < schema["minItems"] &&
            push!(errors, "$path: needs at least $(schema["minItems"]) items, has $(length(x))")
        haskey(schema, "maxItems") && length(x) > schema["maxItems"] &&
            push!(errors, "$path: allows at most $(schema["maxItems"]) items, has $(length(x))")
        if get(schema, "uniqueItems", false) === true
            for i in eachindex(x), j in (i + 1):lastindex(x)
                if _json_equal(x[i], x[j])
                    push!(errors, "$path: items must be unique")
                    break
                end
            end
        end
    end
    if _is_number(x)
        haskey(schema, "minimum") && x < schema["minimum"] &&
            push!(errors, "$path: $x is below the minimum $(schema["minimum"])")
        haskey(schema, "maximum") && x > schema["maximum"] &&
            push!(errors, "$path: $x is above the maximum $(schema["maximum"])")
        haskey(schema, "exclusiveMinimum") && !(x > schema["exclusiveMinimum"]) &&
            push!(
            errors, "$path: $x is not above the exclusive minimum " *
                "$(schema["exclusiveMinimum"])"
        )
        haskey(schema, "exclusiveMaximum") && !(x < schema["exclusiveMaximum"]) &&
            push!(
            errors, "$path: $x is not below the exclusive maximum " *
                "$(schema["exclusiveMaximum"])"
        )
    end
    if x isa AbstractString
        haskey(schema, "minLength") && length(x) < schema["minLength"] &&
            push!(errors, "$path: string is shorter than $(schema["minLength"])")
        haskey(schema, "pattern") && !occursin(Regex(schema["pattern"]), x) &&
            push!(errors, "$path: $(repr(x)) does not match $(schema["pattern"])")
    end
    for subschema in get(schema, "allOf", ())
        _check_schema!(errors, x, subschema, root, path)
    end
    if haskey(schema, "anyOf")
        attempts = [_schema_errors(x, s, root, path) for s in schema["anyOf"]]
        if !any(isempty, attempts)
            push!(errors, "$path: matches none of the anyOf alternatives")
            for (i, attempt) in enumerate(attempts), message in attempt
                push!(errors, "  alternative $i: $message")
            end
        end
    end
    if haskey(schema, "oneOf")
        matched = count(s -> isempty(_schema_errors(x, s, root, path)), schema["oneOf"])
        matched == 1 ||
            push!(errors, "$path: matches $matched of the oneOf alternatives, expected exactly 1")
    end
    haskey(schema, "not") && isempty(_schema_errors(x, schema["not"], root, path)) &&
        push!(errors, "$path: matches a schema it must not match")
    if haskey(schema, "if")
        branch = isempty(_schema_errors(x, schema["if"], root, path)) ? "then" : "else"
        haskey(schema, branch) && _check_schema!(errors, x, schema[branch], root, path)
    end
    return errors
end

"""
    validate_schema(instance, schema)

Check a parsed JSON value against a parsed JSON Schema and return a vector of
error strings, empty when the instance is valid. Supports the draft 2020-12
keywords `\$ref` (to `#/\$defs/...`), `type`, `const`, `enum`, `required`,
`properties`, `additionalProperties`, `propertyNames`, `items`, `minItems`,
`maxItems`, `uniqueItems`, `minimum`, `maximum`, `exclusiveMinimum`,
`exclusiveMaximum`, `minLength`, `pattern`,
`allOf`, `anyOf`, `oneOf`, `not` and `if`/`then`/`else`. Any other assertion
keyword throws `ArgumentError`.
"""
validate_schema(instance, schema) = _check_schema!(String[], instance, schema, schema, "\$")

# ---------------------------------------------------------------------------
# Fixture sets
# ---------------------------------------------------------------------------

const SCHEMA_PATH = joinpath(@__DIR__, "reference", "parity-fixture.schema.json")

"""
    FixtureSet

A validated fixture set: its directory, the parsed manifest, and the parsed
fixture files keyed by their path in the manifest.
"""
struct FixtureSet
    dir::String
    manifest::Any
    fixtures::Dict{String, Any}
end

_file_sha256(path) = bytes2hex(open(sha256, path))

function _relative_files(dir)
    found = String[]
    for (root, _, files) in walkdir(dir)
        for file in files
            push!(found, join(splitpath(relpath(joinpath(root, file), dir)), '/'))
        end
    end
    return sort!(found)
end

# Every typed value in a document, with its JSON path.
function _walk_values(visit, node, path)
    if node isa AbstractDict
        if get(node, "type", nothing) in _VALUE_TAGS
            visit(node, path)
        else
            for (key, value) in node
                _walk_values(visit, value, "$path.$key")
            end
        end
    elseif node isa AbstractVector
        for (i, value) in enumerate(node)
            _walk_values(visit, value, "$path[$(i - 1)]")
        end
    end
    return nothing
end

function _walk_extensions(visit, node)
    if node isa AbstractDict
        get(node, "type", nothing) in _VALUE_TAGS && return nothing
        for (key, value) in node
            if key == "extensions" && value isa AbstractDict
                foreach(visit, keys(value))
            else
                _walk_extensions(visit, value)
            end
        end
    elseif node isa AbstractVector
        foreach(v -> _walk_extensions(visit, v), node)
    end
    return nothing
end

# Names of the float quantities a state carries, in the form compare_state
# asks a tolerance for.
function _state_float_quantities(state)
    names = String[]
    for (forest_name, forest) in state["forests"]
        prefix = "forests.$forest_name"
        push!(names, "$prefix.split_value", "$prefix.leaf_value")
        payloads = Any[get(forest, "payload", Dict{String, Any}())]
        append!(payloads, [get(t, "payload", Dict{String, Any}()) for t in forest["trees"]])
        for payload in payloads, (name, value) in payload
            _is_float_tag(value["type"]) && push!(names, "$prefix.payload.$name")
        end
    end
    state["residuals"] === nothing || push!(names, "residuals")
    state["noise"] === nothing || push!(names, "noise")
    for (name, value) in state["payload"]
        _is_float_tag(value["type"]) && push!(names, "payload.$name")
    end
    return unique!(names)
end

function _named_float_quantities(prefix, values)
    return String[
        isempty(prefix) ? String(name) : "$prefix.$name"
            for (name, value) in values if _is_float_tag(value["type"])
    ]
end

"""
    expected_float_quantities(fixture)

The names of every continuous quantity a fixture file states an expected
value for. Each needs a tolerance class.
"""
function expected_float_quantities(fixture)
    names = String[]
    kind = fixture["kind"]
    if kind == "kernel"
        for case in fixture["cases"]
            append!(names, _named_float_quantities("", case["expected"]))
        end
    elseif kind == "step"
        for step in fixture["steps"]
            expected = step["expected"]
            append!(names, _state_float_quantities(expected["state_after"]))
            append!(names, _named_float_quantities("quantities", expected["quantities"]))
        end
    elseif kind == "trajectory"
        append!(names, String["sweeps.$name" for name in keys(fixture["sweeps"]["continuous"])])
        for checkpoint in fixture["checkpoints"]
            append!(names, _state_float_quantities(checkpoint["state"]))
        end
    end
    return unique!(names)
end

"""
    tolerance_for(manifest, fixture, quantity)

The [`Tolerance`](@ref) declared for a quantity: the fixture file's own
`tolerances` entry if it has one, otherwise the manifest's. A quantity with
no entry is an `ArgumentError`; there is no default class.
"""
function tolerance_for(manifest, fixture, quantity::AbstractString)
    for source in (get(fixture, "tolerances", nothing), manifest["tolerances"])
        source !== nothing && haskey(source, quantity) && return parse_tolerance(source[quantity])
    end
    throw(
        ArgumentError(
            "no tolerance class is declared for $(repr(quantity)) in fixture $(repr(fixture["id"]))"
        )
    )
end

function _check_fixture!(errors, where_, fixture, manifest, dir)
    problem(message) = push!(errors, "$where_: $message")
    guarded(f, label) =
    try
        f()
    catch err
        err isa Union{ArgumentError, KeyError} || rethrow()
        problem("$label: $(sprint(showerror, err))")
        nothing
    end

    blobs = Dict(
        entry["path"] => entry["sha256"]
            for entry in manifest["files"] if entry["role"] == "blob"
    )
    _walk_values(fixture, "\$") do value, path
        blob = get(value, "blob", nothing)
        if blob !== nothing
            recorded = get(blobs, blob["path"], nothing)
            recorded === nothing ? problem("$path: blob $(blob["path"]) is not listed in the manifest") :
                recorded == blob["sha256"] ||
                problem("$path: blob $(blob["path"]) hash differs from the manifest's")
        end
        guarded(() -> decode_value(value; root = dir), path)
    end

    for quantity in expected_float_quantities(fixture)
        guarded(() -> tolerance_for(manifest, fixture, quantity), "tolerance")
    end
    for quantity in keys(get(fixture, "tolerances", Dict{String, Any}()))
        guarded(() -> parse_tolerance(fixture["tolerances"][quantity]), "tolerances.$quantity")
    end

    kind = fixture["kind"]
    if kind == "kernel"
        allunique(c["name"] for c in fixture["cases"]) || problem("case names repeat")
    elseif kind == "step"
        allunique(s["name"] for s in fixture["steps"]) || problem("step names repeat")
        for step in fixture["steps"]
            label = "step $(repr(step["name"]))"
            guarded(() -> decode_state(step["state_before"]; root = dir), "$label state_before")
            guarded(
                () -> decode_state(step["expected"]["state_after"]; root = dir),
                "$label state_after"
            )
            tape = guarded(() -> decode_tape(step["variates"]; root = dir), "$label variates")
            consumed = step["expected"]["variates_consumed"]
            tape === nothing || consumed <= length(tape.kind) || problem(
                "$label: variates_consumed is $consumed but the tape holds $(length(tape.kind))"
            )
            for (name, value) in step["expected"]["decisions"]
                _is_float_tag(value["type"]) &&
                    problem("$label: decision $(repr(name)) is a float; decisions are discrete")
            end
        end
    elseif kind == "trajectory"
        n = fixture["n_sweeps"]
        guarded(() -> decode_state(fixture["initial_state"]; root = dir), "initial_state")
        tape = guarded(() -> decode_tape(fixture["variates"]; root = dir), "variates")
        sweeps = fixture["sweeps"]
        consumed = guarded(
            () -> decode_value(sweeps["variates_consumed"]; root = dir),
            "sweeps.variates_consumed"
        )
        if consumed !== nothing
            size(consumed) == (n,) || problem("sweeps.variates_consumed must have shape [$n]")
            issorted(consumed) && all(>=(0), consumed) ||
                problem("sweeps.variates_consumed must be nonnegative and nondecreasing")
            tape === nothing || isempty(consumed) || last(consumed) <= length(tape.kind) ||
                problem(
                "sweeps.variates_consumed ends at $(last(consumed)) but the tape holds " *
                    "$(length(tape.kind))"
            )
        end
        for group in ("discrete", "continuous"), (name, value) in sweeps[group]
            shape = get(value, "shape", Any[])
            (!isempty(shape) && last(shape) == n) ||
                problem("sweeps.$group.$name: the last dimension must be n_sweeps = $n")
        end
        for (name, entry) in sweeps["hashes"]
            length(entry["sha256"]) == n ||
                problem("sweeps.hashes.$name: needs one hash per sweep ($n)")
        end
        after = [c["after_sweep"] for c in fixture["checkpoints"]]
        (allunique(after) && issorted(after) && all(s -> 1 <= s <= n, after)) ||
            problem("checkpoints must be in increasing order of after_sweep within 1 to $n")
        for checkpoint in fixture["checkpoints"]
            guarded(
                () -> decode_state(checkpoint["state"]; root = dir),
                "checkpoint after sweep $(checkpoint["after_sweep"])"
            )
        end
    end
    return errors
end

"""
    validate_fixture_set(dir; schema_path = SCHEMA_PATH, known_extensions = String[])

Check a fixture set directory and return a vector of problems, empty when the
set is valid. The checks are: `manifest.json` and every fixture file satisfy
the schema; the directory holds exactly the files the manifest lists, each
with the recorded size and SHA-256; every typed value decodes and every
`decimal` reads back to its `bits`; every blob is listed and intact; trees,
tapes and per-sweep arrays are internally consistent; every expected
continuous quantity has a tolerance class; and every key under an
`extensions` member is named in `known_extensions`.
"""
function validate_fixture_set(
        dir::AbstractString;
        schema_path::AbstractString = SCHEMA_PATH, known_extensions = String[]
    )
    errors = String[]
    manifest_path = joinpath(dir, "manifest.json")
    isfile(manifest_path) || return ["manifest.json is missing from $dir"]
    schema = JSON.parsefile(schema_path)
    manifest = try
        JSON.parsefile(manifest_path)
    catch err
        return ["manifest.json does not parse: $(sprint(showerror, err))"]
    end
    schema_errors = validate_schema(manifest, schema)
    if manifest isa AbstractDict && get(manifest, "kind", nothing) != "manifest"
        push!(schema_errors, "\$.kind: manifest.json must have kind \"manifest\"")
    end
    isempty(schema_errors) || return ["manifest.json: $e" for e in schema_errors]

    (manifest["synthetic"] == (manifest["engine"]["id"] == "synthetic")) || push!(
        errors,
        "manifest.json: `synthetic` must be true exactly when engine.id is \"synthetic\""
    )
    for quantity in keys(manifest["tolerances"])
        try
            parse_tolerance(manifest["tolerances"][quantity])
        catch err
            err isa ArgumentError || rethrow()
            push!(errors, "manifest.json: tolerances.$quantity: $(err.msg)")
        end
    end

    listed = [entry["path"] for entry in manifest["files"]]
    allunique(listed) || push!(errors, "manifest.json: a file is listed more than once")
    "manifest.json" in listed && push!(errors, "manifest.json: the manifest cannot list itself")
    present = setdiff(_relative_files(dir), ["manifest.json"])
    for path in setdiff(present, listed)
        push!(errors, "$path: present in the set but not listed in the manifest")
    end

    fixtures = Dict{String, Any}()
    ids = String[]
    for entry in manifest["files"]
        path = entry["path"]
        file = joinpath(dir, split(path, '/')...)
        if !isfile(file)
            push!(errors, "$path: listed in the manifest but missing")
            continue
        end
        filesize(file) == entry["bytes"] ||
            push!(errors, "$path: $(filesize(file)) bytes, the manifest records $(entry["bytes"])")
        digest = _file_sha256(file)
        if digest != entry["sha256"]
            push!(errors, "$path: SHA-256 $digest, the manifest records $(entry["sha256"])")
            continue
        end
        entry["role"] == "blob" && continue
        fixture = try
            JSON.parsefile(file)
        catch err
            push!(errors, "$path: does not parse: $(sprint(showerror, err))")
            continue
        end
        file_errors = validate_schema(fixture, schema)
        if !isempty(file_errors)
            append!(errors, ["$path: $e" for e in file_errors])
            continue
        end
        fixture["kind"] == entry["role"] || push!(
            errors,
            "$path: kind is $(repr(fixture["kind"])) but the manifest lists role $(repr(entry["role"]))"
        )
        push!(ids, fixture["id"])
        _check_fixture!(errors, path, fixture, manifest, dir)
        fixtures[path] = fixture
    end
    allunique(ids) || push!(errors, "fixture ids repeat across files")

    used = Set{String}()
    _walk_extensions(key -> push!(used, String(key)), manifest)
    foreach(f -> _walk_extensions(key -> push!(used, String(key)), f), values(fixtures))
    unknown = sort!(collect(setdiff(used, known_extensions)))
    isempty(unknown) || push!(
        errors,
        "extensions $(join(repr.(unknown), ", ")) are not known to this reader; " *
            "it will not compare a fixture while ignoring part of it"
    )
    return errors
end

"""
    load_fixture_set(dir; schema_path = SCHEMA_PATH, known_extensions = String[])

Validate a fixture set with [`validate_fixture_set`](@ref) and return a
[`FixtureSet`](@ref). Any problem is an `ArgumentError` listing all of them.
"""
function load_fixture_set(
        dir::AbstractString;
        schema_path::AbstractString = SCHEMA_PATH, known_extensions = String[]
    )
    errors = validate_fixture_set(dir; schema_path, known_extensions)
    isempty(errors) || throw(
        ArgumentError(
            "invalid parity fixture set at $dir:\n  " * join(errors, "\n  ")
        )
    )
    manifest = JSON.parsefile(joinpath(dir, "manifest.json"))
    fixtures = Dict{String, Any}(
        entry["path"] => JSON.parsefile(joinpath(dir, split(entry["path"], '/')...))
            for entry in manifest["files"] if entry["role"] != "blob"
    )
    return FixtureSet(String(dir), manifest, fixtures)
end

tolerance_for(set::FixtureSet, path::AbstractString, quantity::AbstractString) =
    tolerance_for(set.manifest, set.fixtures[path], quantity)

end # module
