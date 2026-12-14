# The mixing run of the scale move of the random effects' working parameter
# (report benchmark/reports/rfx-scale-move-2026-12-11.md; an observation, not
# a test): mixing of the random effects' functionals on simulated data
# (n = 1000, five uniform covariates, mu(x) = 1 + 2 sin(pi x1) + x2^2,
# tau(x) = 1 + x3, propensity 0.3 + 0.4 x1, random intercepts N(0, 0.5^2) in
# G groups, noise sd 1) under each value of the internal switch
# `_rfx_scale_move` (`:none`, the kernel before the move; `:held`, R-1;
# `:with_variance`, R-2; `:composed`, R-1 then R-2, the default).
#
# - `bart_random_effects` (model `rfx`): the covariates and the treatment as
#   predictors, the default 200 trees and random intercepts (the level
#   translation runs);
# - `bcf` (model `bcf`): the propensity, groups, fixed coding, default trees
#   200/50 and scales.
#
# 4 chains x NSAVE kept after NBURN, two threads (two chains at a time); the
# sweeps are `_rfx_sweep!` and `_bcf_sweep!` as the fits run them (no
# grow-from-root, nthin 1), with the functionals recorded from the chain
# state at each kept sweep: log|alpha| (no move changes alpha's sign, so the
# chains cannot see it), log s, log(alpha^2 s) (the log of the recorded
# group variance up to the constant log scale^2), the intercepts of groups 1
# and 2 and their mean over groups (original units), sigma, and the mean
# (forest plus random effect, original units) at training rows 1 and 2.
#
# Per functional: bulk and tail ESS per 1,000 draws of a chain
# (MCMCDiagnosticTools, rank-normalised, split), mean and minimum over
# chains; the 4-chain rank R-hat; the posterior mean and sd over all draws.
#
# Usage: julia +1.13 -t 2 --project=benchmark benchmark/rfx_scale_move_mixing.jl MODEL G [ARMS...] [smoke]
# MODEL is rfx or bcf; ARMS default to none held with_variance composed.
# Writes mixing_<MODEL>_G<G>.json in $MIXING_OUT or the working directory.
using BayesianAdditiveRegressionTrees
using MCMCDiagnosticTools
using Random
using Statistics
using Printf
using JSON
const B = BayesianAdditiveRegressionTrees

const MODEL = ARGS[1]
const G = parse(Int, ARGS[2])
const SMOKE = "smoke" in ARGS
const ARMS = let a = [Symbol(x) for x in ARGS[3:end] if x != "smoke"]
    isempty(a) ? [:none, :held, :with_variance, :composed] : a
end
const NBURN = SMOKE ? 50 : 2_000
const NSAVE = SMOKE ? 200 : parse(Int, get(ENV, "MIXING_NSAVE", "10000"))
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

# The functionals of a random-effects state (random intercepts) on the
# original scale, with sigma and the means at rows 1 and 2 given.
function rfx_record(st, scale, sigma, means)
    a, s = st.alpha[1], st.s[1]
    u = scale .* a .* vec(st.xi[1, :])
    return Dict{String, Float64}(
        "log|alpha|" => log(abs(a)), "log s" => log(s),
        "log(alpha^2 s)" => log(a^2 * s), "intercept 1" => u[1], "intercept 2" => u[2],
        "intercepts' mean" => mean(u), "sigma" => sigma, "mean, row 1" => means[1],
        "mean, row 2" => means[2]
    )
end

function forest_at(trees, bins, i)
    f = 0.0
    for state in trees
        f += Float64(state.tree.value[B.leaf_node(state.tree, bins, i)])
    end
    return f
end

function run_arm(data, arm; seed)
    if MODEL == "rfx"
        prep = B._rfx_prepare(
            hcat(data.X, data.z), data.y, data.g; nchains = NCH,
            nburn = NBURN, nsave = NSAVE, seed, _rfx_scale_move = arm
        )
        prep.scale_move === arm || error("scale_move $(prep.scale_move)")
        res = B._run_chains(NCH) do c
            ch = B._rfx_new_chain(prep, c)
            for _ in 1:NBURN
                B._rfx_sweep!(ch)
            end
            s = ch.sampler
            tr = s.data.transform
            [
                begin
                    B._rfx_sweep!(ch)
                    means = [
                        Float64(tr.offset) + ch.scale * (
                            forest_at(s.trees, s.data.bins, i) +
                                ch.effects[i]
                        ) for i in 1:2
                    ]
                    rfx_record(ch.st, ch.scale, ch.scale * sqrt(Float64(s.sigma2)), means)
                end for _ in 1:NSAVE
            ]
        end
        return prep.scale_move, res
    else
        prep = B._bcf_prepare(
            data.X, data.z, data.y; propensity = data.pihat,
            groups = data.g, nchains = NCH, nburn = NBURN, nsave = NSAVE, seed,
            _rfx_scale_move = arm
        )
        prep.rfx_scale_move === arm || error("rfx_scale_move $(prep.rfx_scale_move)")
        res = B._run_chains(NCH) do c
            ch = B._bcf_new_chain(prep, c)
            for _ in 1:NBURN
                B._bcf_sweep!(ch)
            end
            off = Float64(ch.mu.data.transform.offset)
            [
                begin
                    B._bcf_sweep!(ch)
                    # The mean at a row: mu(x) + b'(tau_0 + tau(x)) + random effect.
                    means = [
                        off + ch.scale * (
                            Float64(ch.mu.target[i] - ch.mu.residual[i]) +
                                ch.tau_fit[i] + ch.rfx_fit[i]
                        ) for i in 1:2
                    ]
                    rfx_record(ch.rfx, ch.scale, ch.scale * sqrt(Float64(ch.mu.sigma2)), means)
                end for _ in 1:NSAVE
            ]
        end
        return prep.rfx_scale_move, res
    end
end

const ORDER = [
    "log|alpha|", "log s", "log(alpha^2 s)", "intercept 1", "intercept 2",
    "intercepts' mean", "sigma", "mean, row 1", "mean, row 2",
]

function report(label, res, secs)
    println("\n=== ", label, "  (", round(secs; digits = 1), " s wall)")
    @printf(
        "%-18s %8s %8s %8s %8s %8s %9s %8s\n", "functional", "bulk/1k", "min/1k",
        "tail/1k", "min/1k", "R-hat", "mean", "sd"
    )
    rows = Dict{String, Any}[]
    for name in ORDER
        x = reduce(hcat, [[d[name] for d in chain] for chain in res])
        bulk = [ess(reshape(x[:, c], :, 1, 1); kind = :bulk)[1] for c in 1:NCH] .*
            (1000 / NSAVE)
        tail = [ess(reshape(x[:, c], :, 1, 1); kind = :tail)[1] for c in 1:NCH] .*
            (1000 / NSAVE)
        r = rhat(reshape(x, NSAVE, NCH, 1); kind = :rank)[1]
        @printf(
            "%-18s %8.1f %8.1f %8.1f %8.1f %8.4f %9.4f %8.4f\n", name, mean(bulk),
            minimum(bulk), mean(tail), minimum(tail), r, mean(x), std(x)
        )
        push!(
            rows, Dict{String, Any}(
                "functional" => name, "bulk_per_1k_mean" => mean(bulk),
                "bulk_per_1k_min" => minimum(bulk), "tail_per_1k_mean" => mean(tail),
                "tail_per_1k_min" => minimum(tail), "rhat" => r, "mean" => mean(x),
                "sd" => std(x), "chain_means" => vec(mean(x; dims = 1))
            )
        )
    end
    flush(stdout)
    return Dict{String, Any}(
        "arm" => label, "seconds" => secs, "rows" => rows,
        "threads" => Threads.nthreads()
    )
end

println(
    "model ", MODEL, ", G = ", G, "; julia threads: ", Threads.nthreads(), "; ", NCH,
    " chains x ", NSAVE, " kept after ", NBURN
)
flush(stdout)
data = simulate(1000, G)
results = Any[]
for arm in ARMS
    GC.gc()
    t = @elapsed recorded, res = run_arm(data, arm; seed = 1000 * G + 5)
    push!(results, report("$MODEL, G = $G, _rfx_scale_move = $(repr(recorded))", res, t))
end
open(
    joinpath(
        OUT, SMOKE ? "mixing_$(MODEL)_G$(G)_smoke.json" :
            "mixing_$(MODEL)_G$(G).json"
    ), "w"
) do io
    JSON.print(io, results, 1)
end
