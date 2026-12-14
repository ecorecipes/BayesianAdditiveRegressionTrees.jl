# The mixing run of the bcf ratio direction (report
# benchmark/reports/bcf-ratio-direction-2026-12-09.md; an observation, not a
# test): mixing of bcf's functionals on simulated data (n = 1000, five
# uniform covariates, mu(x) = 1 + 2 sin(pi x1) + x2^2, tau(x) = 1 + x3,
# propensity 0.3 + 0.4 x1, random intercepts N(0, 0.5^2) in G groups, noise
# sd 1; default trees 200/50, propensity in the prognostic forest, adaptive
# coding, fixed scales) with B2 (the explicit
# switch `_coding_update = :scale_shift`, the package's path before B3) and
# with B3 (`_coding_update = :scale_subspace`, the implemented kernel: k = 8,
# the normative directions). 4 chains x 20,000 kept after 1,000, two threads
# (two chains at a time); the sweeps are `_bcf_sweep!` as `_bcf_run_chain`
# runs them (no grow-from-root, nthin 1), with the functionals recorded from
# the chain state at each kept sweep.
#
# Per functional: bulk ESS per 1,000 draws of a chain (MCMCDiagnosticTools,
# rank-normalised, split), mean and minimum over chains; the 4-chain rank
# R-hat; the lag-1 autocorrelation (mean over chains); the chain means; and
# ESS per second = the sum over chains of the per-chain bulk ESS divided by
# the arm's wall time (both arms run the same way on the same threads).
#
# Usage: julia +1.13 -t 2 --project=benchmark benchmark/bcf_ratio_direction_mixing.jl G [smoke]
# (writes mixing_G<G>.json beside the printed output, in $MIXING_OUT or the
# working directory).
using BayesianAdditiveRegressionTrees
using MCMCDiagnosticTools
using Random
using Statistics
using Printf
using JSON
const B = BayesianAdditiveRegressionTrees

const G = parse(Int, ARGS[1])
const SMOKE = "smoke" in ARGS
const NBURN = SMOKE ? 50 : 1_000
const NSAVE = SMOKE ? 200 : 20_000
const NCH = 4
const OUT = get(ENV, "MIXING_OUT", pwd())

function simulate(n, G; seed = 20261205)
    rng = Xoshiro(seed)
    X = rand(rng, n, 5)
    pihat = 0.3 .+ 0.4 .* X[:, 1]
    z = Float64.(rand(rng, n) .< pihat)
    mu = 1 .+ 2 .* sin.(pi .* X[:, 1]) .+ X[:, 2] .^ 2
    tau = 1 .+ X[:, 3]
    u = 0.5 .* randn(rng, G)
    g = rand(rng, 1:G, n)
    y = mu .+ tau .* z .+ u[g] .+ randn(rng, n)
    return (; X, z, pihat, g, u, y)
end

function unit(ch)
    T = zeros(length(ch.offset))
    B._bcf_unit_fit!(T, ch.tau, ch.tau0)
    return T
end

function record(ch)
    s = ch.scale
    off = Float64(ch.mu.data.transform.offset)
    T = unit(ch)
    b0, b1 = ch.coding
    effect = (b1 - b0) .* T
    mufit = [Float64(ch.mu.target[i] - ch.mu.residual[i]) for i in eachindex(T)]
    level = off + s * mean(mufit)
    st = ch.rfx
    u = s .* st.alpha[1] .* vec(st.xi[1, :])
    cl = level + s * b0 * mean(T)
    return Dict{String, Float64}(
        "ATE" => s * mean(effect),
        "sigma" => s * sqrt(Float64(ch.mu.sigma2)), "u mean" => mean(u),
        "forest level" => level, "forest level + u mean" => level + mean(u),
        "b0" => b0, "b1" => b1, "b1 - b0" => b1 - b0, "ratio b0/(b1-b0)" => b0 / (b1 - b0),
        "control level" => cl, "control level + u mean" => cl + mean(u)
    )
end

function run_arm(data, rule; seed)
    prep = B._bcf_prepare(
        data.X, data.z, data.y; propensity = data.pihat, groups = data.g,
        adaptive_coding = true, nchains = NCH, nburn = NBURN, nsave = NSAVE, seed,
        _coding_update = rule
    )
    prep.coding_update === rule || error("coding_update $(prep.coding_update)")
    tasks = map(1:NCH) do c
        Threads.@spawn begin
            ch = B._bcf_new_chain(prep, c)
            for _ in 1:NBURN
                B._bcf_sweep!(ch)
            end
            [
                begin
                    B._bcf_sweep!(ch)
                    record(ch)
                end for _ in 1:NSAVE
            ]
        end
    end
    return prep, fetch.(tasks)
end

const ORDER = [
    "b0", "b1", "forest level", "b1 - b0", "ATE", "sigma", "ratio b0/(b1-b0)",
    "forest level + u mean", "control level", "control level + u mean", "u mean",
]

lag1(x) = cor(view(x, 1:(length(x) - 1)), view(x, 2:length(x)))

function report(label, prep, res, secs)
    println(
        "\n=== ", label, "  (coding_update = ", prep.coding_update, ", level_translation = ",
        prep.level_translation, "; ", round(secs; digits = 1), " s wall, ",
        @sprintf("%.3f", 1000 * secs / (NCH * (NBURN + NSAVE)) * Threads.nthreads()),
        " ms per sweep per thread)"
    )
    @printf(
        "%-24s %8s %8s %8s %7s %9s %9s %8s\n", "functional", "ESS/1k", "min/1k", "R-hat",
        "lag1", "ESS/s", "mean", "sd"
    )
    rows = Dict{String, Any}[]
    for name in ORDER
        x = reduce(hcat, [[d[name] for d in chain] for chain in res])
        per = [ess(reshape(x[:, c], :, 1, 1); kind = :bulk)[1] for c in 1:NCH]
        r = rhat(reshape(x, NSAVE, NCH, 1); kind = :rank)[1]
        l1 = mean(lag1(x[:, c]) for c in 1:NCH)
        cm = vec(mean(x; dims = 1))
        eps_ = sum(per) / secs
        per1k = per .* (1000 / NSAVE)
        @printf(
            "%-24s %8.1f %8.1f %8.4f %7.3f %9.2f %9.4f %8.4f\n", name, mean(per1k),
            minimum(per1k), r, l1, eps_, mean(x), std(x)
        )
        push!(
            rows, Dict{String, Any}(
                "functional" => name, "ess_per_1k_mean" => mean(per1k),
                "ess_per_1k_min" => minimum(per1k), "rhat" => r, "lag1" => l1,
                "ess_per_second" => eps_, "mean" => mean(x), "sd" => std(x),
                "chain_means" => cm
            )
        )
    end
    flush(stdout)
    return Dict{String, Any}(
        "arm" => label, "seconds" => secs, "rows" => rows,
        "coding_update" => string(prep.coding_update), "threads" => Threads.nthreads()
    )
end

println(
    "G = ", G, "; julia threads: ", Threads.nthreads(), "; ", NCH, " chains x ", NSAVE,
    " kept after ", NBURN
)
flush(stdout)
data = simulate(1000, G)
results = Any[]
for (label, rule) in (("B2", :scale_shift), ("B3", :scale_subspace))
    GC.gc()
    t = @elapsed prep, res = run_arm(data, rule; seed = 1000 * G + 1)
    push!(results, report("G = $G, $label", prep, res, t))
end
open(joinpath(OUT, SMOKE ? "mixing_G$(G)_smoke.json" : "mixing_G$(G).json"), "w") do io
    JSON.print(io, results, 1)
end
