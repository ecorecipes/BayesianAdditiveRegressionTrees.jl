# Strict arithmetic for compatibility mode.
#
# Written for this package from design note plan/parity-mode ("What controls
# the last bit"); nothing here is ported from an engine.
#
# A reference profile must compute with the reference's operation order and,
# where the last bit matters, the reference's elementary functions. Two things
# live here:
#
# - sequential reductions with a fixed order and no `@simd` or `@fastmath`, so
#   the compiler may not reassociate them;
# - a math provider, chosen by type, through which a profile calls `log` and
#   `pow`. `+ - * /` and `sqrt` are correctly rounded by IEEE 754 and need no
#   provider.

"""
    MathProvider

Supertype of the providers a reference profile calls its transcendental
functions through: [`JuliaMath`](@ref), [`SystemLibm`](@ref) and
[`ReplayMath`](@ref). The provider is a type parameter of the profile, so the
choice is made by dispatch and costs nothing in a kernel.
"""
abstract type MathProvider end

"""
    JuliaMath()

Functions that do not depend on the system: Julia's own `log`, and a power
computed in extended precision and rounded once. Both are within 1 ULP of
any C library whose functions are, so a result can differ from a C++
engine's in the last bit and no more.

The power is not Julia's `^`. For an exponent that is a whole number, such
as the `-2` of BART's default depth prior, `^` multiplies and divides, and
the result was observed up to 2 ULP from the C library's.
"""
struct JuliaMath <: MathProvider end

"""
    SystemLibm()

The `log` and `pow` of the C mathematics library of the running system,
called through `ccall`: `libSystem` on macOS and `libm.so.6` (glibc) on
Linux. An engine built on the same system calls the same functions, so
results match in every bit there. [`system_libm_name`](@ref) says which
library is used and [`system_libm_available`](@ref) whether it can be. On
other systems no library is named, it is not available, and calling through
it is an error; none has been examined.
"""
struct SystemLibm <: MathProvider end

@static if Sys.isapple()
    const _SYSTEM_LIBM = "libSystem.B.dylib"
elseif Sys.islinux()
    const _SYSTEM_LIBM = "libm.so.6"
else
    const _SYSTEM_LIBM = ""
end

"""
    system_libm_name()

The library [`SystemLibm`](@ref) calls on this system, or an empty string
where none is named.
"""
system_libm_name() = _SYSTEM_LIBM

"""
    system_libm_available()

Whether the library named by [`system_libm_name`](@ref) can be loaded here.
"""
system_libm_available() = !isempty(_SYSTEM_LIBM) &&
    Base.Libc.Libdl.dlopen(_SYSTEM_LIBM; throw_error = false) !== nothing

@noinline _no_system_libm() = throw(
    ArgumentError(
        "SystemLibm is not available on this system; use JuliaMath"
    )
)

"""
    ReplayMismatch(message)

Thrown by [`ReplayMath`](@ref) when a kernel asks for a function value the
recorded tape does not hold: the port has computed a different argument from
the reference, or called a different function.
"""
struct ReplayMismatch <: Exception
    message::String
end
Base.showerror(io::IO, err::ReplayMismatch) = print(io, "ReplayMismatch: ", err.message)

const MATH_LOG = Int64(0)
const MATH_POW = Int64(1)
const MATH_EXP = Int64(2)

# How far past the first unconsumed record a request may match. C++ leaves the
# order in which the operands of one expression are evaluated to the compiler,
# so the calls of one expression can be recorded in any order; one
# Metropolis-Hastings ratio makes fewer than sixteen.
const _REPLAY_WINDOW = 16

"""
    ReplayMath(kind, x, y, value)

A provider that returns recorded function values instead of computing them.
Record `i` says that the reference called `log(x[i])` (`kind[i] == 0`) or
`pow(x[i], y[i])` (`kind[i] == 1`) or `exp(x[i])` (`kind[i] == 2`) and got
`value[i]`. A request is served
by the first unconsumed record, within a short window, whose function and
argument **bit patterns** equal the request's; if there is none,
[`ReplayMismatch`](@ref) is thrown. So a kernel that runs to the end under
replay has reproduced the argument of every transcendental call exactly, on
any platform, whatever its own `log` would have returned.

The window exists because C++ does not fix the order in which the operands of
one expression are evaluated. [`finish!`](@ref) checks that every record was
consumed.
"""
mutable struct ReplayMath <: MathProvider
    const kind::Vector{Int64}
    const x::Vector{Float64}
    const y::Vector{Float64}
    const value::Vector{Float64}
    const used::BitVector
    first_unused::Int
    function ReplayMath(
            kind::AbstractVector{<:Integer}, x::AbstractVector{<:Real},
            y::AbstractVector{<:Real}, value::AbstractVector{<:Real}
        )
        (length(kind) == length(x) == length(y) == length(value)) || throw(
            ArgumentError(
                "kind, x, y and value must have one length, got $(length(kind)), $(length(x)), " *
                    "$(length(y)) and $(length(value))"
            )
        )
        all(k -> k == MATH_LOG || k == MATH_POW || k == MATH_EXP, kind) || throw(
            ArgumentError(
                "kind must hold 0 (log), 1 (pow) or 2 (exp) only"
            )
        )
        return new(
            collect(Int64, kind), collect(Float64, x), collect(Float64, y),
            collect(Float64, value), falses(length(kind)), 1
        )
    end
end

"""
    consumed(provider::ReplayMath)

Number of recorded function values served so far.
"""
consumed(math::ReplayMath) = count(math.used)

function _replay(math::ReplayMath, kind::Int64, x::Float64, y::Float64)
    n = length(math.kind)
    first = math.first_unused
    for i in first:min(n, first + _REPLAY_WINDOW - 1)
        if !math.used[i] && math.kind[i] == kind &&
                reinterpret(UInt64, math.x[i]) == reinterpret(UInt64, x) &&
                reinterpret(UInt64, math.y[i]) == reinterpret(UInt64, y)
            math.used[i] = true
            while math.first_unused <= n && math.used[math.first_unused]
                math.first_unused += 1
            end
            return math.value[i]
        end
    end
    name = _replay_name(kind, x, y)
    next = first > n ? "the tape is exhausted" :
        "the next unconsumed record (number $first of $n) is " *
        _replay_name(math.kind[first], math.x[first], math.y[first])
    throw(ReplayMismatch("the kernel asked for $name, which is not recorded here; $next"))
end

_replay_name(kind::Int64, x::Float64, y::Float64) =
    kind == MATH_LOG ? "log($(repr(x)))" : kind == MATH_EXP ? "exp($(repr(x)))" :
    "pow($(repr(x)), $(repr(y)))"

"""
    finish!(provider::ReplayMath)

Throw [`ReplayMismatch`](@ref) unless every recorded function value was
consumed. Returns the number consumed.
"""
function finish!(math::ReplayMath)
    n = length(math.kind)
    math.first_unused > n || throw(
        ReplayMismatch(
            "the kernel made $(consumed(math)) of the $n recorded function calls"
        )
    )
    return n
end

"""
    strict_log(provider, x)

Natural logarithm of a `Float64` through a [`MathProvider`](@ref). A negative
argument gives `NaN`, as in C, with every provider.
"""
@inline strict_log(::JuliaMath, x::Float64) = x < 0 ? NaN : log(x)
@inline strict_log(::SystemLibm, x::Float64) =
    @static isempty(_SYSTEM_LIBM) ? _no_system_libm() :
    ccall((:log, _SYSTEM_LIBM), Float64, (Float64,), x)
@inline strict_log(math::ReplayMath, x::Float64) = _replay(math, MATH_LOG, x, 0.0)

"""
    strict_pow(provider, x, y)

`x` raised to the power `y`, both `Float64`, through a
[`MathProvider`](@ref). A negative base with a non-integer exponent gives
`NaN`, as in C, with every provider.
"""
@inline strict_pow(::JuliaMath, x::Float64, y::Float64) = _rounded_pow(x, y)

# x^y at 256 bits, rounded to nearest once. Outside the ordinary case (a
# positive finite base and a finite exponent) the IEEE special values of
# Julia's `^` are the C library's too.
@noinline function _rounded_pow(x::Float64, y::Float64)
    (x < 0 && !isinteger(y)) && return NaN
    (isfinite(x) && isfinite(y) && x > 0) || return x^y
    return setprecision(BigFloat, 256) do
        Float64(BigFloat(x)^BigFloat(y))
    end
end
@inline strict_pow(::SystemLibm, x::Float64, y::Float64) =
    @static isempty(_SYSTEM_LIBM) ? _no_system_libm() :
    ccall((:pow, _SYSTEM_LIBM), Float64, (Float64, Float64), x, y)
@inline strict_pow(math::ReplayMath, x::Float64, y::Float64) = _replay(math, MATH_POW, x, y)

"""
    strict_exp(provider, x)

The exponential of a `Float64` through a [`MathProvider`](@ref). Added for
the grow-from-root sampler of the StochTree profile, which exponentiates
log weights; [`ReplayMath`](@ref) serves records of kind 2.
"""
@inline strict_exp(::JuliaMath, x::Float64) = exp(x)
@inline strict_exp(::SystemLibm, x::Float64) =
    @static isempty(_SYSTEM_LIBM) ? _no_system_libm() :
    ccall((:exp, _SYSTEM_LIBM), Float64, (Float64,), x)
@inline strict_exp(math::ReplayMath, x::Float64) = _replay(math, MATH_EXP, x, 0.0)

"""
    strict_sum(x)

Left-to-right sum of a vector of `Float64`, starting from `+0.0`. The loop
carries no `@simd` and no `@fastmath`, so the additions happen in index
order.
"""
function strict_sum(x::AbstractVector{Float64})
    total = 0.0
    for i in eachindex(x)
        total += x[i]
    end
    return total
end

"""
    strict_sum_squares(x)

Left-to-right sum of `x[i] * x[i]`, starting from `+0.0`, in index order.
"""
function strict_sum_squares(x::AbstractVector{Float64})
    total = 0.0
    for i in eachindex(x)
        total += x[i] * x[i]
    end
    return total
end
