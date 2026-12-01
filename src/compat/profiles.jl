# Reference profiles and their divergence registers.
#
# Written for this package from design note plan/parity-mode ("Reference
# profiles"); nothing here is ported from an engine.

"""
    AbstractProfile

Supertype of reference profiles. A profile is a small immutable value that
names one release of one engine and fixes four things: the model
conventions, the transition schedule, the arithmetic (through its
[`MathProvider`](@ref) type parameter) and, together with the
[`VariateSource`](@ref) it is run with, where the random variates come from.
Kernels take the profile as an argument and dispatch on its type.

Every profile answers [`profile_id`](@ref), [`engine_version`](@ref),
[`math_provider`](@ref) and [`divergences`](@ref).
"""
abstract type AbstractProfile end

"""
    profile_id(profile)

The identifier a parity fixture set records for the profile.
"""
function profile_id end

"""
    engine_version(profile)

The release of the reference engine the profile reproduces.
"""
function engine_version end

"""
    math_provider(profile)

The [`MathProvider`](@ref) the profile's kernels call `log` and `pow`
through.
"""
function math_provider end

"""
    Divergence

One entry of a profile's divergence register: a place where the reference
engine is odd or wrong.

- `id`: a short name.
- `location`: where in the reference's source the behaviour is.
- `reference`: what the reference does.
- `profile`: what the profile does about it. Unless this says otherwise the
  profile reproduces the behaviour, because a parity claim covers the
  reference's defects too.
- `native`: what the package's native sampler does instead.
"""
struct Divergence
    id::Symbol
    location::String
    reference::String
    profile::String
    native::String
end

"""
    divergences(profile)

The divergence register of a profile, a vector of [`Divergence`](@ref).
"""
function divergences end
