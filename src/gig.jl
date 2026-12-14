# Exact draws from the generalized inverse Gaussian (GIG) distribution on the
# log scale, shared by the models that need them.
#
# This package's own sampler, written for the log-linear multinomial model
# (src/loglinear_multinomial.jl, design note provenance/loglinear-multinomial)
# and moved here unchanged under a neutral name when the coding scale move of
# `bcf` (src/bcf.jl, design note specs/bcf-level-and-scale-moves, section
# 3.1.3) came to use it too. In the parametrization
#
#     GIG(x | eta, chi, psi) ∝ x^(eta - 1) exp(-(chi / x + psi x) / 2),   x > 0,
#
# u = log x has the density proportional to exp(eta u - a e^(-u) - b e^u),
# a = chi / 2, b = psi / 2, which is strictly log-concave for a, b > 0. It is
# sampled by rejection from the envelope of three tangents to the log
# density, at the mode and at the mode +- sqrt(2) times the curvature scale;
# the envelope bounds a concave function from above, so every accepted draw
# is exact. The number of variates a draw takes from `rng` is random; a seed
# still reproduces it.

# A draw of `u = log(x)` for `x ~ GIG(eta, 2a, 2b)`, `a, b > 0`: `u` has the
# strictly log-concave density proportional to `exp(eta u - a e^(-u) - b e^u)`,
# sampled by rejection from a three-tangent envelope (file header).
function _rand_log_gig(rng::AbstractRNG, eta::Float64, a::Float64, b::Float64)
    (a > 0 && b > 0 && isfinite(a) && isfinite(b) && isfinite(eta)) || throw(
        NumericalStateError("a GIG draw needs a, b > 0, got eta = $eta, a = $a, b = $b")
    )
    h(u) = eta * u - a * exp(-u) - b * exp(u)
    dh(u) = eta + a * exp(-u) - b * exp(u)
    root = sqrt(eta * eta + 4 * a * b)
    m = eta >= 0 ? log((eta + root) / (2 * b)) : log(2 * a / (root - eta))
    sigma = 1 / sqrt(a * exp(-m) + b * exp(m))
    delta = sqrt(2.0) * sigma
    u1, u3 = m - delta, m + delta
    g1, g3 = dh(u1), dh(u3)
    (g1 > 0 && g3 < 0) || throw(
        NumericalStateError(
            "the GIG envelope is degenerate (eta = $eta, a = $a, b = $b)"
        )
    )
    hm = h(m)
    z1 = u1 + (hm - h(u1)) / g1
    z2 = u3 + (hm - h(u3)) / g3
    mass_left = 1 / g1
    mass_mid = z2 - z1
    mass_right = -1 / g3
    total = mass_left + mass_mid + mass_right
    while true
        p = rand(rng) * total
        if p < mass_left
            u = z1 - randexp(rng) / g1
            envelope = hm + g1 * (u - z1)
        elseif p < mass_left + mass_mid
            u = z1 + rand(rng) * mass_mid
            envelope = hm
        else
            u = z2 + randexp(rng) / (-g3)
            envelope = hm + g3 * (u - z2)
        end
        -randexp(rng) <= h(u) - envelope && return u
    end
    return
end
