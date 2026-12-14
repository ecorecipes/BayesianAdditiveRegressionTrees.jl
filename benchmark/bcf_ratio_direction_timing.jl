# The cost of the bcf ratio direction (report
# benchmark/reports/bcf-ratio-direction-2026-12-09.md): median milliseconds per sweep with B3 (`:scale_subspace`) and with
# B2 (`:scale_shift`) on the data of benchmark/bcf_ratio_direction_mixing.jl
# (n = 1000, G = 5, default trees 200/50, adaptive coding, fixed scales), one thread, and the B3 and B2
# moves alone at the same states. Each repeat: a fresh chain per arm, 300
# sweeps of warm-up, then 1,000 timed sweeps; the arms alternate within a
# repeat, and the move alone is timed at 200 states of the B3 chain (the move
# applied, so the state advances). Five repeats; the spread over repeats is
# reported.
#
# Usage: julia +1.13 -t 1 --project=benchmark benchmark/bcf_ratio_direction_timing.jl
using BayesianAdditiveRegressionTrees
using Random, Statistics, Printf
const B = BayesianAdditiveRegressionTrees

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

data = simulate(1000, 5)
chain(rule, seed) = B._bcf_new_chain(
    B._bcf_prepare(
        data.X, data.z, data.y;
        propensity = data.pihat, groups = data.g, adaptive_coding = true, nchains = 1,
        nburn = 1, nsave = 1, seed = seed, _coding_update = rule
    ), 1
)

function sweeps_ms(ch, nsweeps)
    t = zeros(nsweeps)
    for s in 1:nsweeps
        t[s] = @elapsed B._bcf_sweep!(ch)
    end
    return 1000 .* t
end

function move_ms(ch, nstates)
    table = ch.opts.subspace_table
    tb3 = zeros(nstates)
    tb2 = zeros(nstates)
    for s in 1:nstates
        B._bcf_sweep!(
            ch; recode! = c -> begin
                B._bcf_coding_scale!(c)
                # B2 and B3 timed at the same site, applied in turn (each exact).
                tb2[s] = @elapsed B._bcf_coding_shift!(c)
                tb3[s] = @elapsed B._bcf_coding_subspace!(c; table = table)
            end
        )
    end
    return 1000 .* tb3, 1000 .* tb2
end

println("threads: ", Threads.nthreads(), "; n = 1000, G = 5, 200/50 trees")
# Compile.
let a = chain(:scale_shift, 1), b = chain(:scale_subspace, 1)
    sweeps_ms(a, 5); sweeps_ms(b, 5); move_ms(b, 5)
end
rows = []
for rep in 1:5
    a = chain(:scale_shift, 100 + rep)
    b = chain(:scale_subspace, 100 + rep)
    sweeps_ms(a, 300); sweeps_ms(b, 300)
    ta = sweeps_ms(a, 1000)
    tb = sweeps_ms(b, 1000)
    m3, m2 = move_ms(b, 200)
    push!(rows, (median(ta), median(tb), median(m3), median(m2)))
    @printf(
        "repeat %d: sweep B2 %.3f ms, sweep B3 %.3f ms (ratio %.3f); move B3 %.3f ms, move B2 %.3f ms; B3 move / B2 sweep %.3f\n",
        rep, median(ta), median(tb), median(tb) / median(ta), median(m3), median(m2),
        median(m3) / median(ta)
    )
    flush(stdout)
end
col(j) = [r[j] for r in rows]
@printf(
    "over repeats (median [min, max]): sweep B2 %.3f [%.3f, %.3f]; sweep B3 %.3f [%.3f, %.3f]; move B3 %.3f [%.3f, %.3f]; move B2 %.4f [%.4f, %.4f]\n",
    median(col(1)), extrema(col(1))..., median(col(2)), extrema(col(2))...,
    median(col(3)), extrema(col(3))..., median(col(4)), extrema(col(4))...
)
@printf(
    "B3 move / B2 sweep: %.3f [%.3f, %.3f]; B3 sweep / B2 sweep: %.3f [%.3f, %.3f]\n",
    median(col(3) ./ col(1)), extrema(col(3) ./ col(1))...,
    median(col(2) ./ col(1)), extrema(col(2) ./ col(1))...
)
