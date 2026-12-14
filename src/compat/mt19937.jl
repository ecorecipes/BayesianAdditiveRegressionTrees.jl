# The 32-bit Mersenne Twister MT19937.
#
# Written for this package from the published algorithm: M. Matsumoto and
# T. Nishimura, "Mersenne Twister: a 623-dimensionally equidistributed uniform
# pseudo-random number generator", ACM Transactions on Modeling and Computer
# Simulation 8(1), 1998, with the 2002 initialisation by a 32-bit seed that
# ISO C++ fixes for `std::mt19937` ([rand.eng.mers], [rand.predef]). No
# engine's source was used. Julia's own `MersenneTwister` is a different
# generator (dSFMT) and cannot stand in for it.
#
# The C++ standard fixes this generator's output completely: the 10000th
# value of a default-constructed `std::mt19937` (seed 5489) is 4123659995.
# test/test_compat_harness.jl checks that.

const _MT_N = 624
const _MT_M = 397

"""
    MT19937(seed)

The 32-bit Mersenne Twister with the standard initialisation from one 32-bit
seed, as `std::mt19937(seed)` in C++. `next_u32!(generator)` returns the next
output. A signed seed is taken modulo 2^32, as C++ converts it.
"""
mutable struct MT19937
    const state::Vector{UInt32}
    index::Int
    function MT19937(seed::Integer)
        state = Vector{UInt32}(undef, _MT_N)
        state[1] = seed % UInt32
        for i in 2:_MT_N
            previous = state[i - 1]
            state[i] = UInt32(1812433253) * (previous ⊻ (previous >> 30)) + UInt32(i - 1)
        end
        return new(state, _MT_N)
    end
end

function _mt_twist!(generator::MT19937)
    state = generator.state
    @inbounds for i in 1:_MT_N
        y = (state[i] & 0x80000000) | (state[mod1(i + 1, _MT_N)] & 0x7fffffff)
        next = state[mod1(i + _MT_M, _MT_N)] ⊻ (y >> 1)
        isodd(y) && (next ⊻= 0x9908b0df)
        state[i] = next
    end
    generator.index = 0
    return generator
end

"""
    next_u32!(generator::MT19937)

The next 32-bit output of the generator.
"""
function next_u32!(generator::MT19937)
    generator.index >= _MT_N && _mt_twist!(generator)
    generator.index += 1
    y = @inbounds generator.state[generator.index]
    y ⊻= y >> 11
    y ⊻= (y << 7) & 0x9d2c5680
    y ⊻= (y << 15) & 0xefc60000
    y ⊻= y >> 18
    return y
end
