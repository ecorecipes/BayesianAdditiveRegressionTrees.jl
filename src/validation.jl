# Argument checking shared by the configuration types.
#
# Conventions (CONTRIBUTING.md): a value that can never be valid raises
# `ArgumentError` and states what was received. A value that names a model or
# sampler option the roadmap plans but the package does not implement raises
# `NotImplementedError`, so that nothing is silently substituted.

"""
    NotImplementedError(option, received, supported)

Thrown when a configuration names an option that is recognised as part of the
roadmap but is not implemented. It is not exported; refer to it as
`BayesianAdditiveRegressionTrees.NotImplementedError`.

The message states the option, the value received and the values that are
supported. A value that is not recognised at all raises `ArgumentError`
instead.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> err = BayesianAdditiveRegressionTrees.NotImplementedError("routing", ":soft", ":hard_le_left_gt_right");

julia> sprint(showerror, err)
"NotImplementedError: routing = :soft is not implemented; supported: :hard_le_left_gt_right"
```
"""
struct NotImplementedError <: Exception
    option::String
    received::String
    supported::String
end

function Base.showerror(io::IO, err::NotImplementedError)
    print(
        io, "NotImplementedError: ", err.option, " = ", err.received,
        " is not implemented; supported: ", err.supported
    )
    return nothing
end

_list_options(options) = join((repr(o) for o in options), ", ")

# Refuse known observation weights in a model that does not take them
# (design note specs/observation-weights-models, "Models that do not take
# weights"). `nothing` means no weights. Where a weighted version of the model
# is an open item (`planned = true`) the error is a `NotImplementedError`, as
# for the probit and logit outcomes; where the keyword can never apply, an
# `ArgumentError` saying it is not an option of the model, as for
# `bart_multinomial`. Either way the message names the keyword, the value
# received and the model.
function _refuse_observation_weights(
        model::AbstractString, weights, weight_convention;
        planned::Bool, reason::AbstractString
    )
    for (key, value) in ((:weights, weights), (:weight_convention, weight_convention))
        value === nothing && continue
        received = value isa AbstractArray ? summary(value) : repr(value)
        planned && throw(
            NotImplementedError(
                String(key), "$received with $model",
                "$key = nothing ($reason)"
            )
        )
        throw(ArgumentError("$key is not an option of $model, got $key = $received ($reason)"))
    end
    return nothing
end

# An entry point that forwards its remaining keywords to a sampler constructor
# checks them first, so that an unknown keyword is refused by name rather than
# by a `MethodError` from an internal function.
function _check_forwarded_keywords(kwargs, allowed, caller::AbstractString)
    # A caller that takes the sparse prior states why R BART's `omega` is refused.
    :split_prior in allowed && _refuse_dart_omega(kwargs, caller)
    for key in keys(kwargs)
        key in allowed || throw(
            ArgumentError(
                "unsupported keyword $key = $(repr(kwargs[key])) for $caller; the keywords " *
                    "it passes to its sampler are: " * join(allowed, ", ")
            )
        )
    end
    return nothing
end

# `supported` are the values the package implements; `planned` are values that
# belong to a later milestone. Anything else is a caller error.
function _check_option(name::AbstractString, value, supported, planned = ())
    value isa Symbol ||
        throw(ArgumentError("$name must be a Symbol, got $(repr(value)) of type $(typeof(value))"))
    value in supported && return value
    if value in planned
        throw(NotImplementedError(String(name), repr(value), _list_options(supported)))
    end
    throw(ArgumentError("$name must be one of $(_list_options(supported)), got $(repr(value))"))
end

# `Bool <: Real`, so `alpha = true` would otherwise be accepted as 1.0.
function _check_finite(name::AbstractString, value)
    (value isa Real && !(value isa Bool)) ||
        throw(ArgumentError("$name must be a real number, got $(repr(value)) of type $(typeof(value))"))
    x = Float64(value)
    isfinite(x) || throw(ArgumentError("$name must be finite, got $(repr(value))"))
    # `-0.0 + 0.0 === 0.0`: one representation of zero, so that the canonical
    # serialization does not distinguish values that compare equal.
    return x + 0.0
end

function _check_positive(name::AbstractString, value)
    x = _check_finite(name, value)
    x > 0 || throw(ArgumentError("$name must be positive, got $(repr(value))"))
    return x
end

function _check_nonnegative(name::AbstractString, value)
    x = _check_finite(name, value)
    x >= 0 || throw(ArgumentError("$name must be nonnegative, got $(repr(value))"))
    return x
end

function _check_open_unit(name::AbstractString, value)
    x = _check_finite(name, value)
    0 < x < 1 || throw(ArgumentError("$name must satisfy 0 < $name < 1, got $(repr(value))"))
    return x
end

function _check_integer(name::AbstractString, value; min::Integer)
    (value isa Integer && !(value isa Bool)) ||
        throw(ArgumentError("$name must be an integer, got $(repr(value)) of type $(typeof(value))"))
    (value >= min && value <= typemax(Int)) ||
        throw(ArgumentError("$name must be an integer >= $min, got $(repr(value))"))
    return Int(value)
end

function _check_seed(name::AbstractString, value)
    (value isa Integer && !(value isa Bool)) ||
        throw(ArgumentError("$name must be an integer, got $(repr(value)) of type $(typeof(value))"))
    (value >= 0 && value <= typemax(UInt64)) ||
        throw(ArgumentError("$name must satisfy 0 <= $name <= $(typemax(UInt64)), got $(repr(value))"))
    return UInt64(value)
end

function _check_sha256_hex(name::AbstractString, value)
    value isa AbstractString ||
        throw(ArgumentError("$name must be a string, got $(repr(value)) of type $(typeof(value))"))
    s = String(value)
    (ncodeunits(s) == 64 && all(c -> c in '0':'9' || c in 'a':'f', s)) ||
        throw(ArgumentError("$name must be 64 lowercase hexadecimal characters, got $(repr(s))"))
    return s
end

function _check_label(name::AbstractString, value)
    value isa AbstractString ||
        throw(ArgumentError("$name must be a string, got $(repr(value)) of type $(typeof(value))"))
    s = String(value)
    (!isempty(s) && isvalid(s)) ||
        throw(ArgumentError("$name must be a nonempty valid UTF-8 string, got $(repr(s))"))
    return s
end
