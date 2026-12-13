# Variate sources for compatibility mode.
#
# Written for this package from design note plan/parity-mode ("Variate
# sources"); nothing here is ported from an engine.
#
# Every kernel of a reference profile takes its random numbers from a variate
# source through three verbs. What stands behind the verbs decides what a run
# can claim: a Julia generator (the profile's sampler as an ordinary Markov
# chain), a tape (the reference's own variates, replayed), or a
# reimplementation of the reference's generator (a seed alone reproduces the
# reference's run).

"""
    VariateSource

Supertype of the sources a reference profile draws random variates from. A
source implements [`draw_uniform`](@ref), [`draw_standard_normal`](@ref) and
[`draw_gamma`](@ref), and may implement [`begin_block!`](@ref). The sources
are [`RNGSource`](@ref), [`TapeSource`](@ref), [`RecordingSource`](@ref) and,
for the StochTree profile, [`StochTreeGenerator`](@ref).
"""
abstract type VariateSource end

"""
    draw_uniform(source)

One uniform variate on `[0, 1)` as a `Float64`.
"""
function draw_uniform end

"""
    draw_standard_normal(source)

One standard normal variate as a `Float64`.
"""
function draw_standard_normal end

"""
    draw_gamma(source, shape, scale)

One gamma variate with the given shape and **scale** as a `Float64`.
"""
function draw_gamma end

"""
    begin_block!(source)

Tell the source that the profile has reached a point where the reference
discards generator state it would otherwise carry over (for StochTree, the
unused half of a pair of normal variates at the start of each sweep). The
default does nothing.
"""
begin_block!(::VariateSource) = nothing

const VARIATE_KINDS = ("uniform", "standard_normal", "gamma")
const _KIND_UNIFORM = UInt8(1)
const _KIND_NORMAL = UInt8(2)
const _KIND_GAMMA = UInt8(3)

# ─── A Julia generator ──────────────────────────────────────────────────────

"""
    RNGSource(rng)

A [`VariateSource`](@ref) backed by a Julia `AbstractRNG`: `rand`, `randn`
and the package's own gamma sampler. A profile driven by it is an ordinary
Markov chain with the reference's transition; it reproduces no reference
run. `consumed(source)` counts the variates drawn.
"""
mutable struct RNGSource{R <: AbstractRNG} <: VariateSource
    const rng::R
    count::Int
    RNGSource(rng::R) where {R <: AbstractRNG} = new{R}(rng, 0)
end

consumed(source::RNGSource) = source.count

@inline function draw_uniform(source::RNGSource)
    source.count += 1
    return rand(source.rng, Float64)
end

@inline function draw_standard_normal(source::RNGSource)
    source.count += 1
    return randn(source.rng, Float64)
end

@inline function draw_gamma(source::RNGSource, shape::Float64, scale::Float64)
    source.count += 1
    return _rand_gamma(source.rng, shape) * scale
end

# ─── A tape ────────────────────────────────────────────────────────────────

"""
    TapeError(message)

Thrown by a [`TapeSource`](@ref) when a kernel asks for a variate the tape
does not hold next (a different kind, or none left), and by
[`finish!`](@ref) when variates are left over.
"""
struct TapeError <: Exception
    message::String
end
Base.showerror(io::IO, err::TapeError) = print(io, "TapeError: ", err.message)

"""
    TapeSource(vocabulary, kind, value)

A [`VariateSource`](@ref) that replays recorded variates. Draw `i` has kind
`vocabulary[kind[i] + 1]`, one of `"uniform"`, `"standard_normal"` and
`"gamma"`, and value `value[i]`; this is the tape of the parity fixture
format, with its zero-based kind index.

A request for a kind other than the next recorded one, or past the end,
throws [`TapeError`](@ref): a port that consumes its variates in another
order has diverged even where its results happen to agree.
[`consumed`](@ref) is the number of variates used so far and
[`finish!`](@ref) requires that all were.

A recorded gamma variate is the reference's draw for the shape and scale it
used; `draw_gamma` returns it whatever shape and scale it is asked for. The
profile's tests compare those two parameters separately.
"""
mutable struct TapeSource <: VariateSource
    const kind::Vector{UInt8}
    const value::Vector{Float64}
    position::Int
    function TapeSource(
            vocabulary::AbstractVector{<:AbstractString},
            kind::AbstractVector{<:Integer}, value::AbstractVector{<:Real}
        )
        length(kind) == length(value) || throw(
            ArgumentError(
                "kind and value must have one length, got $(length(kind)) and $(length(value))"
            )
        )
        codes = Vector{UInt8}(undef, length(vocabulary))
        for (i, name) in enumerate(vocabulary)
            code = findfirst(==(name), VARIATE_KINDS)
            code === nothing && throw(
                ArgumentError(
                    "tape vocabulary entry $(repr(name)) is not one of " *
                        join(repr.(VARIATE_KINDS), ", ")
                )
            )
            codes[i] = UInt8(code)
        end
        all(k -> 0 <= k < length(vocabulary), kind) || throw(
            ArgumentError(
                "tape kind must index the vocabulary (0 to $(length(vocabulary) - 1))"
            )
        )
        return new(UInt8[codes[k + 1] for k in kind], collect(Float64, value), 0)
    end
end

"""
    consumed(source)

Number of variates a source has handed out.
"""
consumed(tape::TapeSource) = tape.position

Base.length(tape::TapeSource) = length(tape.kind)

@noinline function _tape_fail(tape::TapeSource, wanted::UInt8)
    position = tape.position + 1
    position > length(tape.kind) && throw(
        TapeError(
            "a $(VARIATE_KINDS[wanted]) variate was requested after all " *
                "$(length(tape.kind)) recorded variates were consumed"
        )
    )
    throw(
        TapeError(
            "draw $position: a $(VARIATE_KINDS[wanted]) variate was requested, " *
                "the tape holds a $(VARIATE_KINDS[tape.kind[position]]) variate there"
        )
    )
end

@inline function _tape_next(tape::TapeSource, wanted::UInt8)
    position = tape.position + 1
    (position <= length(tape.kind) && tape.kind[position] == wanted) ||
        _tape_fail(tape, wanted)
    tape.position = position
    return tape.value[position]
end

@inline draw_uniform(tape::TapeSource) = _tape_next(tape, _KIND_UNIFORM)
@inline draw_standard_normal(tape::TapeSource) = _tape_next(tape, _KIND_NORMAL)
@inline draw_gamma(tape::TapeSource, ::Float64, ::Float64) = _tape_next(tape, _KIND_GAMMA)

"""
    finish!(source::TapeSource)

Throw [`TapeError`](@ref) unless every recorded variate was consumed. Returns
the number consumed.
"""
function finish!(tape::TapeSource)
    tape.position == length(tape.kind) || throw(
        TapeError(
            "$(tape.position) of the $(length(tape.kind)) recorded variates were consumed"
        )
    )
    return tape.position
end

# ─── Recording ─────────────────────────────────────────────────────────────

"""
    RecordingSource(source)

A [`VariateSource`](@ref) that passes every request to `source` and keeps
what came back: `kind` (zero-based indices into
`("uniform", "standard_normal", "gamma")`) and `value`, the two columns of a
tape. Used to compare the variates of a reimplemented generator with a
reference tape, and to write a tape from a Julia run.
"""
struct RecordingSource{S <: VariateSource} <: VariateSource
    source::S
    kind::Vector{Int64}
    value::Vector{Float64}
    RecordingSource(source::S) where {S <: VariateSource} = new{S}(source, Int64[], Float64[])
end

consumed(recording::RecordingSource) = length(recording.kind)
begin_block!(recording::RecordingSource) = begin_block!(recording.source)

@inline function _record(recording::RecordingSource, kind::UInt8, value::Float64)
    push!(recording.kind, Int64(kind) - 1)
    push!(recording.value, value)
    return value
end

@inline draw_uniform(recording::RecordingSource) =
    _record(recording, _KIND_UNIFORM, draw_uniform(recording.source))
@inline draw_standard_normal(recording::RecordingSource) =
    _record(recording, _KIND_NORMAL, draw_standard_normal(recording.source))
@inline draw_gamma(recording::RecordingSource, shape::Float64, scale::Float64) =
    _record(recording, _KIND_GAMMA, draw_gamma(recording.source, shape, scale))
