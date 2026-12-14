# Where a sweep spends its time (milestone M6).
#
#     julia +1.13 --project=benchmark benchmark/profile.jl [outdir]
#
# For each workload (Friedman 1 at n = 1,000 and 10,000, Concrete; 200 trees)
# and each tree-prior policy (`native`, and `dbarts`, the globally conditioned
# policy under which the package is compared with dbarts), after 200 warm-up
# sweeps from seed 2026112801:
#
#   1. a phase breakdown of 300 sweeps, timing each step of the sweep with
#      `time_ns` in a copy of the sweep loop that calls the package's own
#      step functions in the same order (residual add-back and leaf
#      statistics, structure step, leaf draws and residual subtraction, noise
#      variance, split-prior update, periodic residual check);
#   2. a flat statistical profile (`Profile`, 1 ms sampling interval) of
#      `sample!` over enough sweeps to give a few thousand samples, written as
#      text sorted by count, with the C frames left out.
#
# The breakdown calls internal functions (`_restore_fit!` and so on): it is a
# diagnostic of this package version, not an API. The timers add about 0.1 us
# per tree; the total is compared with an untimed run of the same sweeps.
# Output: <outdir>/<workload>-<policy>.txt and <outdir>/breakdown.md.

using BayesianAdditiveRegressionTrees
using Dates
using LinearAlgebra
using Printf
using Profile

include(joinpath(@__DIR__, "src", "BARTBench.jl"))
using .BARTBench: OR

const BART = BayesianAdditiveRegressionTrees
BLAS.set_num_threads(1)

const PHASES = (:restore, :structure, :leaves, :sigma2, :split, :check)

function timed_sweep!(sampler, acc)
    BART._draw_latents!(sampler)
    r = sampler.residual
    v = sampler.sigma2
    tau2 = sampler.tau2
    rng = sampler.rng
    weights = sampler.workspace.weights
    for state in sampler.trees
        t0 = time_ns()
        BART._restore_fit!(r, state, weights)
        t1 = time_ns()
        trace, accepted = BART._structure_update!(
            rng, state, sampler.workspace, sampler.data,
            sampler.prior, sampler.proposal, r, v, tau2, sampler.prior_only
        )
        BART._record!(sampler.counters, trace, accepted)
        t2 = time_ns()
        BART._draw_leaves!(rng, r, state, v, tau2, sampler.prior_only)
        t3 = time_ns()
        acc[:restore] += t1 - t0
        acc[:structure] += t2 - t1
        acc[:leaves] += t3 - t2
    end
    t0 = time_ns()
    BART._draw_sigma2!(sampler)
    t1 = time_ns()
    workspace = sampler.workspace
    BART._update_split_state!(
        rng, sampler.split, sampler.trees, sampler.data.bins,
        sampler.prior, workspace.legal_first, workspace.legal_count, workspace.hist
    )
    t2 = time_ns()
    sampler.nsweeps += 1
    sampler.sweeps_since_check += 1
    if sampler.check_every > 0 && sampler.sweeps_since_check >= sampler.check_every
        BART._check_residual!(sampler, true)
    end
    t3 = time_ns()
    acc[:sigma2] += t1 - t0
    acc[:split] += t2 - t1
    acc[:check] += t3 - t2
    return sampler
end

function make_sampler(problem, policy)
    data = BARTData(problem.X, problem.y)
    return BARTSampler(data; seed = 2026112801, OR.model_keywords(problem, policy)...)
end

function breakdown(problem, policy; warm = 200, nsweeps = 300)
    a = make_sampler(problem, policy)
    sample!(a, warm)
    acc = Dict(p => UInt64(0) for p in PHASES)
    t0 = time_ns()
    for _ in 1:nsweeps
        timed_sweep!(a, acc)
    end
    timed_total = (time_ns() - t0) / 1.0e9
    b = make_sampler(problem, policy)
    sample!(b, warm)
    t0 = time_ns()
    sample!(b, nsweeps)
    untimed = (time_ns() - t0) / 1.0e9
    a.sigma2 == b.sigma2 || error("the timed sweep diverged from sample!")
    leaves = sum(s.tree.nleaves for s in b.trees) / length(b.trees)
    return (
        acc = acc, timed = timed_total, untimed = untimed, nsweeps = nsweeps,
        mean_leaves = leaves, counts = move_counts(b),
    )
end

function flat_profile(problem, policy, path; warm = 200, seconds = 8.0)
    s = make_sampler(problem, policy)
    sample!(s, warm)
    t0 = time_ns()
    sample!(s, 20)
    per = (time_ns() - t0) / 1.0e9 / 20
    nsweeps = max(20, round(Int, seconds / per))
    Profile.clear()
    Profile.init(; n = 10^7, delay = 0.001)
    @profile sample!(s, nsweeps)
    open(path, "w") do io
        println(
            io, "Flat profile of sample! ($nsweeps sweeps after $warm; ",
            @sprintf("%.3f", per * 1.0e3), " ms per sweep untimed), policy $policy"
        )
        println(io, "Julia ", VERSION, ", ", Sys.cpu_info()[1].model, ", ", Dates.now(UTC), "Z")
        println(io)
        Profile.print(
            IOContext(io, :displaysize => (1000, 250)); format = :flat,
            sortedby = :count, C = false, mincount = 5
        )
    end
    return per
end

function main(outdir)
    mkpath(outdir)
    lines = String[]
    push!(lines, "| Workload | Policy | ms/sweep (untimed) | restore | structure | leaves | sigma2 | split | check | mean leaves/tree | grow acc. | prune acc. |")
    push!(lines, "| :-- | :-- | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: |")
    for id in ("friedman1_n1000", "friedman1_n10000", "concrete_canonical")
        problem = BARTBench.load_problem(id).problem
        for policy in ("native", "dbarts")
            # Compile first.
            breakdown(problem, policy; warm = 2, nsweeps = 2)
            b = breakdown(problem, policy)
            total = sum(values(b.acc))
            share(p) = @sprintf("%.1f%%", 100 * b.acc[p] / total)
            c = b.counts
            push!(
                lines, @sprintf(
                    "| %s | %s | %.3f | %s | %s | %s | %s | %s | %s | %.2f | %.3f | %.3f |",
                    id, policy, 1.0e3 * b.untimed / b.nsweeps, share(:restore), share(:structure),
                    share(:leaves), share(:sigma2), share(:split), share(:check), b.mean_leaves,
                    c.grow_accepted / max(c.grow_proposed, 1),
                    c.prune_accepted / max(c.prune_proposed, 1)
                )
            )
            println(lines[end])
            flat_profile(problem, policy, joinpath(outdir, "$id-$policy.txt"))
        end
    end
    return open(joinpath(outdir, "breakdown.md"), "w") do io
        println(io, "Phase breakdown of the sweep (benchmark/profile.jl), ", Dates.now(UTC), "Z")
        println(
            io, "Julia ", VERSION, ", ", Sys.cpu_info()[1].model, ", threads ",
            Threads.nthreads(), "; load average ", join(round.(Sys.loadavg(); digits = 2), " ")
        )
        println(io)
        foreach(l -> println(io, l), lines)
    end
end

if abspath(PROGRAM_FILE) == abspath(@__FILE__())
    main(
        isempty(ARGS) ? joinpath(
                @__DIR__, "results",
                "profile-" * Dates.format(now(UTC), "yyyy-mm-dd")
            ) : ARGS[1]
    )
end
