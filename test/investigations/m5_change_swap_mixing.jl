# Mixing of the tree kernel with and without change and swap moves (M5).
# Not part of `Pkg.test()`; the numbers it prints are recorded on the M5
# milestone page.
#
#     julia +1.13 --project=ENV test/investigations/m5_change_swap_mixing.jl
#
# with ENV an environment holding the package (developed from this checkout)
# and MCMCDiagnosticTools.
#
# Friedman's function (n = 300, p = 10, unit noise; test/sampler_test_support.jl
# draws the data the same way), 50 trees, 1000 burn-in sweeps and 20000 kept
# sweeps per chain, four seeds. Two kernels: grow and prune with weights
# 0.5 / 0.5, and grow, prune, change, swap with weights 0.25 / 0.25 / 0.4 / 0.1.
# For each chain: the bulk effective sample size per sweep of the noise
# variance and of the regression function at the centre of the cube, and the
# wall time per sweep (one thread, after compilation). ESS is the
# rank-normalized bulk ESS of MCMCDiagnosticTools on the single chain.

using BayesianAdditiveRegressionTrees
using MCMCDiagnosticTools: ess
using Random: Xoshiro
using Statistics: mean

friedman(x) = 10 * sin(pi * x[1] * x[2]) + 20 * (x[3] - 0.5)^2 + 10 * x[4] + 5 * x[5]

function run_chain(X, y, probe, seed; nburn, nkeep, kernel...)
    sampler = BARTSampler(X, y; ntrees = 50, seed = seed, kernel...)
    sample!(sampler, nburn)
    sigma2 = zeros(nkeep)
    f = zeros(nkeep)
    elapsed = @elapsed for t in 1:nkeep
        sample!(sampler, 1)
        sigma2[t] = sampler.sigma2
        f[t] = predict(sampler, probe)[1]
    end
    return (
        sigma2 = ess(reshape(sigma2, :, 1, 1))[1] / nkeep,
        probe = ess(reshape(f, :, 1, 1))[1] / nkeep, seconds = elapsed / nkeep,
        counts = move_counts(sampler),
    )
end

function main(; seeds = 1:4, nburn = 1_000, nkeep = 20_000)
    kernels = (
        grow_prune = (;),
        change_swap = (
            grow_weight = 0.25, prune_weight = 0.25, change_weight = 0.4,
            swap_weight = 0.1,
        ),
    )
    probe = fill(0.5, 1, 10)
    # Compile both kernels first.
    X0 = rand(Xoshiro(0), 50, 10)
    for kernel in kernels
        run_chain(
            X0, [friedman(view(X0, i, :)) for i in 1:50], probe, 0; nburn = 5,
            nkeep = 50, kernel...
        )
    end
    results = Dict(name => [] for name in keys(kernels))
    for seed in seeds
        rng = Xoshiro(1000 + seed)
        X = rand(rng, 300, 10)
        y = [friedman(view(X, i, :)) for i in 1:300] .+ randn(rng, 300)
        for (name, kernel) in pairs(kernels)
            r = run_chain(X, y, probe, seed; nburn = nburn, nkeep = nkeep, kernel...)
            push!(results[name], r)
            println(
                rpad(string(name), 12), " seed ", seed, ": ESS/sweep sigma2 ",
                round(r.sigma2; digits = 4), ", f(centre) ", round(r.probe; digits = 4),
                ", ms/sweep ", round(1000 * r.seconds; digits = 2)
            )
        end
    end
    for name in keys(kernels)
        rs = results[name]
        println(
            rpad(string(name), 12), " mean over seeds: ESS/sweep sigma2 ",
            round(mean(r.sigma2 for r in rs); digits = 4), ", f(centre) ",
            round(mean(r.probe for r in rs); digits = 4), ", ms/sweep ",
            round(1000 * mean(r.seconds for r in rs); digits = 2), ", ESS/s sigma2 ",
            round(mean(r.sigma2 / r.seconds for r in rs); digits = 1), ", f(centre) ",
            round(mean(r.probe / r.seconds for r in rs); digits = 1)
        )
    end
    return results
end

main()
