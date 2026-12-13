# StochTree 0.4.5's variate transforms, and the generator that reproduces a
# run from its seed.
#
# PORTED FILE. Translated from
#
#   StochTree, https://github.com/StochasticTree/stochtree
#   tag v0.4.5, commit 1c289728d3410b6c97f2991a9c8e3a4b6ae3325b
#   file include/stochtree/distributions.h (`standard_uniform_draw_53bit`,
#   `standard_normal`, `sample_gamma`, `walker_vose`)
#   Copyright (c) 2023-2025 stochtree authors, MIT License
#
# The upstream file says of itself that the 53-bit uniform and the two gamma
# algorithms follow numpy's and that the alias table is "simplified from"
# Boost.Random's discrete_distribution; see the provenance record,
# design note provenance/stochtree-gaussian-mcmc-port, for what that means
# for this file. The upstream notice is reproduced in THIRD_PARTY_NOTICES.md.
#
# The engine draws everything from one `std::mt19937`, whose output ISO C++
# fixes, through transforms of its own; it uses no `std::` distribution on
# this path. So the stream can be reproduced exactly, up to the `log` and
# `pow` calls inside the transforms.

"""
    StochTreeGenerator(seed; math = JuliaMath())

The [`VariateSource`](@ref) that reproduces StochTree 0.4.5's random stream
from its `random_seed`: an [`MT19937`](@ref) seeded as `std::mt19937(seed)`,
and the engine's own transforms.

- A uniform takes two generator outputs and has 53 random bits.
- A standard normal comes from Marsaglia's polar method, which makes two at
  a time; the second is kept for the next request. The engine builds a new
  leaf model, and with it an empty cache, at the start of every sweep, so
  [`begin_block!`](@ref) empties the cache.
- A gamma variate uses the Marsaglia-Tsang method above shape 1, an
  exponential at shape 1 and a modified Ahrens-Dieter method below it, with
  polar normals of its own that are never cached.

The transforms call `log` and `pow` through `math`. Uniforms are identical to
the engine's on any platform; a normal or gamma variate can differ from the
engine's in the last bit unless `math` is the library the engine was built
against. `raw_draws(source)` counts the 53-bit uniforms taken from the
generator, whoever asked.
"""
mutable struct StochTreeGenerator{M <: MathProvider} <: VariateSource
    const generator::MT19937
    const math::M
    has_cached::Bool
    cached::Float64
    raw::Int
    count::Int
    function StochTreeGenerator(seed::Integer; math::MathProvider = JuliaMath())
        math isa ReplayMath && throw(
            ArgumentError(
                "a StochTreeGenerator computes its transforms; it cannot use a ReplayMath"
            )
        )
        return new{typeof(math)}(MT19937(seed), math, false, 0.0, 0, 0)
    end
end

consumed(source::StochTreeGenerator) = source.count

"""
    raw_draws(source::StochTreeGenerator)

Number of 53-bit uniforms taken from the generator so far, including those
used inside the normal and gamma transforms.
"""
raw_draws(source::StochTreeGenerator) = source.raw

function begin_block!(source::StochTreeGenerator)
    source.has_cached = false
    source.cached = 0.0
    return nothing
end

"""
    stochtree_uniform53(high, low)

The engine's 53-bit uniform, `(high * 2^26 + low) / 2^53`, from the top 27
bits of one 32-bit generator output (`high`) and the top 26 bits of the next
(`low`). Every operation is exact, so the result has the engine's bits on
any platform.
"""
@inline stochtree_uniform53(high::Integer, low::Integer) =
    (Int32(high) * 67108864.0 + Int32(low)) / 9007199254740992.0

@inline function _raw_uniform(source::StochTreeGenerator)
    a = next_u32!(source.generator)
    b = next_u32!(source.generator)
    source.raw += 1
    return stochtree_uniform53(a >> 5, b >> 6)
end

"""
    stochtree_polar_pair(math, next_uniform)

One round of Marsaglia's polar method as the engine writes it: uniforms are
taken in pairs from `next_uniform()` until a point falls strictly inside the
unit disc and off its centre; the result is the pair `(u * r, v * r)` with
`r = sqrt(-2 log(s) / s)`. The engine returns the first and keeps the second.
"""
@inline function stochtree_polar_pair(math::MathProvider, next_uniform::F) where {F}
    while true
        u = next_uniform() * 2.0 - 1.0
        v = next_uniform() * 2.0 - 1.0
        s = u * u + v * v
        (s >= 1.0 || s == 0.0) && continue
        r = sqrt(-2.0 * strict_log(math, s) / s)
        return (u * r, v * r)
    end
    return
end

@inline function draw_uniform(source::StochTreeGenerator)
    source.count += 1
    return _raw_uniform(source)
end

@inline function draw_standard_normal(source::StochTreeGenerator)
    source.count += 1
    if source.has_cached
        source.has_cached = false
        return source.cached
    end
    first, second = stochtree_polar_pair(source.math, () -> _raw_uniform(source))
    source.has_cached = true
    source.cached = second
    return first
end

"""
    stochtree_gamma(math, next_uniform, shape, scale)

The engine's stateless gamma sampler, drawing its uniforms from
`next_uniform()`. Shape 0 gives 0.
"""
function stochtree_gamma(
        math::MathProvider, next_uniform::F, shape::Float64,
        scale::Float64
    ) where {F}
    if shape == 1.0
        return -strict_log(math, next_uniform()) * scale
    elseif shape < 1.0
        while true
            u = next_uniform()
            v0 = next_uniform()
            v = -strict_log(math, v0)
            if u <= 1.0 - shape
                x = strict_pow(math, u, 1.0 / shape)
                x <= v && return x * scale
            else
                y = -strict_log(math, (1 - u) / shape)
                x = strict_pow(math, 1.0 - shape + shape * y, 1.0 / shape)
                x <= v + y && return x * scale
            end
        end
    elseif shape > 1.0
        b = shape - 1.0 / 3.0
        c = 1.0 / sqrt(9.0 * b)
        while true
            x = 0.0
            v = 0.0
            while true
                # The engine writes the polar method out again here and
                # discards the second variate of each pair.
                x = first(stochtree_polar_pair(math, next_uniform))
                v = 1.0 + c * x
                v <= 0.0 || break
            end
            v = v * v * v
            u = next_uniform()
            u < 1.0 - 0.0331 * (x * x) * (x * x) && return b * v * scale
            strict_log(math, u) < 0.5 * x * x + b * (1.0 - v + strict_log(math, v)) &&
                return b * v * scale
        end
    else
        return 0.0
    end
end

@inline function draw_gamma(source::StochTreeGenerator, shape::Float64, scale::Float64)
    source.count += 1
    return stochtree_gamma(source.math, () -> _raw_uniform(source), shape, scale)
end

"""
    stochtree_alias_table(weights)

The alias table the engine builds for a discrete draw, as
`(probability, alias)` with zero-based aliases. The weights are scaled by
`n / sum(weights)`, with the sum taken left to right; indices whose scaled
weight is below 1 and the others go onto two stacks, which are paired off
from their tops. An index never paired gets probability 1.
"""
function stochtree_alias_table(weights::AbstractVector{Float64})
    n = length(weights)
    total = strict_sum(weights)
    scaled = Vector{Float64}(undef, n)
    probability = zeros(Float64, n)
    alias = zeros(Int, n)
    below = Int[]
    above = Int[]
    for i in 1:n
        scaled[i] = weights[i] * n / total
        push!(scaled[i] < 1.0 ? below : above, i)
    end
    while !isempty(below) && !isempty(above)
        j = pop!(below)
        i = pop!(above)
        probability[j] = scaled[j]
        alias[j] = i - 1
        scaled[i] = (scaled[i] + scaled[j]) - 1.0
        push!(scaled[i] < 1.0 ? below : above, i)
    end
    for i in above
        probability[i] = 1.0
    end
    for i in below
        probability[i] = 1.0
    end
    return (probability, alias)
end

"""
    stochtree_alias_index(probability, alias, u)

The zero-based index the engine's alias method returns for the uniform `u`.
"""
@inline function stochtree_alias_index(
        probability::Vector{Float64}, alias::Vector{Int},
        u::Float64
    )
    n = length(probability)
    i = unsafe_trunc(Int, u * n)
    y = u * n - i
    return y < probability[i + 1] ? i : alias[i + 1]
end

# One discrete draw as the engine makes it: a new table every time, then one
# uniform.
@inline function _stochtree_discrete(source::VariateSource, weights::AbstractVector{Float64})
    probability, alias = stochtree_alias_table(weights)
    return stochtree_alias_index(probability, alias, draw_uniform(source))
end
