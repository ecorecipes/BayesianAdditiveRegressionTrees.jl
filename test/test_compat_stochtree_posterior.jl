# A statistical check of the StochTree profile's sampler as an ordinary
# Markov chain (level P2 of design note plan/parity-mode, on one small
# problem).
#
# The profile's target cannot be enumerated with the package's exact
# machinery: thresholds are real numbers drawn from an interval that depends
# on the order of the observations, and the engine's forward and reverse
# proposal probabilities are not those of one kernel (see the divergence
# register), so there is no closed-form stationary distribution to compare
# with. The check is therefore against the engine itself: thirty-two runs of
# the real engine under different seeds, stored with the fixtures, against
# runs of the profile driven by a Julia generator. Agreement here says that
# the transition the parity tests pin down bit by bit is also the chain the
# engine runs when nothing is replayed.
#
# Functionals: the chain means of log(sigma^2) and of the log leaf scale
# after a burn-in. Margin: 4.5 standard errors of the difference of the two
# group means, the convention of the sampler tests, with a separate bound on
# that standard error in units of the within-chain standard deviation so
# that the comparison cannot pass by being uninformative.

using StableRNGs: StableRNG

@testset "StochTree 0.4.5 profile as a Markov chain (P2)" begin
    S = CompatStochTreeSupport
    C = S.C
    set = S.load_set(S.SET_SEED)
    path = "kernel/replicates.json"
    fixture = set.fixtures[path]
    case = S.case_of(set, fixture)
    entry = only(fixture["cases"])
    num_mcmc = Int(S.values_of(entry["inputs"], set.dir)["num_mcmc"])
    engine = S.values_of(entry["expected"], set.dir)
    burn = 50
    keep = (burn + 1):num_mcmc
    engine_runs = size(engine["sigma2_returned"], 2)
    @test size(engine["sigma2_returned"], 1) == num_mcmc && engine_runs >= 16

    profile = C.StochTree(v"0.4.5")
    julia_chains = [
        C.sample(
            profile, case.X, case.y; num_mcmc, config = case.config,
            source = C.RNGSource(StableRNG(20261127 + k))
        ) for k in 1:64
    ]
    julia = Dict(
        "sigma2_returned" => reduce(hcat, [c.sigma2 for c in julia_chains]),
        "leaf_scale_returned" => reduce(hcat, [c.sigma2_leaf for c in julia_chains])
    )

    mean_of(x) = sum(x) / length(x)
    var_of(x) = sum(abs2, x .- mean_of(x)) / (length(x) - 1)
    worst = 0.0
    for quantity in ("sigma2_returned", "leaf_scale_returned")
        a = [mean_of(log.(engine[quantity][keep, k])) for k in axes(engine[quantity], 2)]
        b = [mean_of(log.(julia[quantity][keep, k])) for k in axes(julia[quantity], 2)]
        se = sqrt(var_of(a) / length(a) + var_of(b) / length(b))
        z = (mean_of(a) - mean_of(b)) / se
        within = sqrt(
            mean_of(
                [
                    var_of(log.(julia[quantity][keep, k]))
                        for k in axes(julia[quantity], 2)
                ]
            )
        )
        worst = max(worst, abs(z))
        REFERENCE_MODE.progress && println(
            stderr, "    stochtree P2 $quantity: engine ",
            round(mean_of(a); digits = 4), ", profile ", round(mean_of(b); digits = 4),
            ", se ", round(se; digits = 4), ", z ", round(z; digits = 2),
            ", within-chain sd ", round(within; digits = 4)
        )
        @test abs(z) <= 4.5
        # The difference is resolved to well under one posterior standard
        # deviation of the functional.
        @test se <= 0.25 * within
    end
    push!(
        S.IDENTITY_NOTES, "P2 profile under a Julia generator vs $engine_runs engine runs: " *
            "worst |z| = $(round(worst; digits = 2))"
    )
end

# The last of the StochTree parity files: print what the others measured.
CompatStochTreeSupport.print_report()
