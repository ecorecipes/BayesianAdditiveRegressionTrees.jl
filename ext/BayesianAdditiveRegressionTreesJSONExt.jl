# The JSON text codec of the fit format (src/serialization.jl). Floating-point
# values and 64-bit unsigned integers are written as strings, so that a
# reader in any language recovers them exactly: a float as its shortest
# round-trip decimal (or its bits, for a NaN with a payload), an unsigned
# integer in decimal.
module BayesianAdditiveRegressionTreesJSONExt

using BayesianAdditiveRegressionTrees: BayesianAdditiveRegressionTrees
using JSON: JSON

const BART = BayesianAdditiveRegressionTrees

_jsonable(x::AbstractDict) = Dict{String, Any}(String(k) => _jsonable(v) for (k, v) in x)
_jsonable(x::Vector{Any}) = Any[_jsonable(item) for item in x]
_jsonable(x::Union{Float64, Float32}) = BART._json_float_string(x)
_jsonable(x::UInt64) = string(x)
_jsonable(x::Vector{<:Union{Float64, Float32}}) = String[BART._json_float_string(v) for v in x]
_jsonable(x::Vector{UInt64}) = String[string(v) for v in x]
_jsonable(x) = x

function BART._write_json_document(io::IO, document::Dict{String, Any})
    write(io, JSON.json(_jsonable(document)))
    return nothing
end

BART._read_json_document(text::AbstractString) = JSON.parse(text)

end # module
