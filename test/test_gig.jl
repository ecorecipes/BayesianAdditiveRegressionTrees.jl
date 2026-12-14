# The exact GIG sampler on the log scale (src/gig.jl), shared by the
# log-linear multinomial model and bcf's coding scale move (design note
# specs/bcf-level-and-scale-moves, section 3.1.3). The draws of u = log x,
# x ~ GIG(eta, 2a, 2b), against the mean and five quantiles of the density
# exp(eta u - a e^(-u) - b e^u) on a fine grid, with a negative control (the
# density with eta + 1) that must fail. The first five parameter sets are the
# test that came with the sampler from test/test_loglinear_multinomial.jl
# (same seed, same order); the last five are in the regime of the coding scale
# move: eta about -r/2 with r up to a few hundred, a about r/2 and b about 1
# (the projected form), and the V-S1 form's eta = a_s + 1/2 with a small a;
# the last three are in the regime of the random effects' scale move R-1
# (design note specs/rfx-scale-move): eta = (1 - G)/2 for G = 50 and 500,
# a about G/2 and b from 0.005 to 50.
# Seeds are fixed and were not selected; thresholds 5 standard errors.

using Statistics: mean
using StableRNGs: StableRNG

const GIG_Z = 5.0

function gig_logsumexp(x)
    m = maximum(x)
    return m + log(sum(exp.(x .- m)))
end

@testset "GIG draws on the log scale" begin
    rng = StableRNG(22)
    N = 40_000
    for (eta, a, b) in (
            (-3.2, 1.5, 0.7), (0.0, 2.0, 2.0), (25.0, 16.0, 30.0),
            (-16.8, 16.8, 0.05), (0.4, 1.0e-3, 5.0),
            # The coding scale move: eta = 1 - r/2, a = chi/2 about r/2, b = Bs.
            (-1.5, 2.3, 0.8), (-24.5, 26.0, 1.1), (-149.5, 152.0, 0.9), (-299.0, 290.0, 1.3),
            # V-S1 with the intercept: eta = a_s + 1/2, a = tau_0^2/(2 V0).
            (2.0, 0.05, 1.7),
            # R-1 of the random effects' scale move (design note
            # specs/rfx-scale-move): eta = (1 - G)/2, a = S/(2s) about G/2 and
            # b = alpha^2/(2v), small in the posterior.
            (-24.5, 25.0, 0.005), (-24.5, 25.0, 50.0), (-249.5, 250.0, 0.01),
        )
        draws = [BART._rand_log_gig(rng, eta, a, b) for _ in 1:N]
        logp(u) = eta * u - a * exp(-u) - b * exp(u)
        centre = log((eta + sqrt(eta^2 + 4a * b)) / (2b))
        grid = range(centre - 40, centre + 40; step = 1.0e-3)
        lp = logp.(grid)
        w = exp.(lp .- gig_logsumexp(lp))
        mu = sum(w .* grid)
        sd = sqrt(sum(w .* (grid .- mu) .^ 2))
        @test abs(mean(draws) - mu) / (sd / sqrt(N)) < GIG_Z
        cdf = cumsum(w)
        for p in (0.05, 0.25, 0.5, 0.75, 0.95)
            k = searchsortedfirst(cdf, p)
            @test abs(mean(draws .<= grid[k]) - cdf[k]) / sqrt(cdf[k] * (1 - cdf[k]) / N) <
                GIG_Z
        end
        # Negative control: the density with eta + 1.
        lw = [(eta + 1) * u - a * exp(-u) - b * exp(u) for u in grid]
        ww = exp.(lw .- gig_logsumexp(lw))
        @test abs(mean(draws) - sum(ww .* grid)) / (sd / sqrt(N)) > GIG_Z
    end
    # a or b not positive is refused, loudly.
    @test_throws BART.NumericalStateError BART._rand_log_gig(rng, -1.0, 0.0, 1.0)
    @test_throws BART.NumericalStateError BART._rand_log_gig(rng, -1.0, 1.0, 0.0)
end
