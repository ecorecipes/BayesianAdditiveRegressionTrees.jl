# Where a sweep spends its time at large n (backlog gap 9, within-chain
# threading).
#
#     julia +1.13 --project=benchmark benchmark/profile_large.jl [outdir]
#
# Friedman 1 generated here (`StableRNG(2026113001)`, x ~ U(0,1)^p, noise
# sd 1), 200 trees, the package's default model, one chain on one thread.
# For each (n, p) and tree-prior policy (`native`; `grid`, the globally
# conditioned policy that reads the cutpoint grid instead of the rows):
#
#   1. a phase breakdown of a few sweeps after a short warm-up, timing each
#      step of the sweep in a copy of the sweep loop (as benchmark/profile.jl
#      does): residual add-back and leaf statistics, structure step, leaf
#      draws and residual subtraction, noise variance, split update, check;
#   2. a flat statistical profile of `sample!`, of which the samples whose
#      stack contains each kernel are counted (the "kernel shares" table):
#      leaf statistics, the stable partition of a grow, the merge of a
#      prune, the legal-rule enumeration and "has any legal rule".
#
# The warm-up is short at large n (trees are still small after it, as they
# are early in any long chain at that size); the shares are of the sweeps
# that were profiled. Output: <outdir>/breakdown.md and one flat profile per
# configuration.

using BayesianAdditiveRegressionTrees
using Dates
using LinearAlgebra
using Printf
using Profile
using StableRNGs

const BART = BayesianAdditiveRegressionTrees
BLAS.set_num_threads(1)

friedman1(x) = 10sin(pi * x[1] * x[2]) + 20(x[3] - 0.5)^2 + 10x[4] + 5x[5]

function friedman(n, p; seed = 2026113001)
    rng = StableRNG(seed)
    X = rand(rng, n, p)
    y = [friedman1(view(X, i, :)) for i in 1:n] .+ randn(rng, n)
    return X, y
end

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

policy_keywords(policy) = policy == "native" ? (;) :
    (; constraint_policy = :globally_conditioned_prior)

make_sampler(X, y, policy) = BARTSampler(
    X, y; ntrees = 200, seed = 2026113001,
    policy_keywords(policy)...
)

# Kernels counted in the flat profile: a sample counts for a kernel when a
# frame of that function is on its stack.
const KERNELS = (
    "leaf statistics" => ("_leaf_sufficient_stats",),
    "stable partition (grow)" => ("_split_into!",),
    "merge (prune)" => ("_merge_into!",),
    "legal-rule enumeration" => (
        "_enumerate_node_lazy!", "_enumerate_legal_lazy!",
        "_resolve_legal!", "_legal_cut_range", "_two_distinct", "_enumerate_legal!",
    ),
    "has any legal rule" => ("_has_legal_rule",),
    "leaf draws + subtraction" => ("_draw_leaves!",),
    "noise variance" => ("_draw_sigma2!",),
)

function kernel_shares()
    data, lidict = Profile.retrieve()
    # Split the raw buffer into one stack per sample (Profile's block
    # layout: frames, then metadata, then two zeros).
    names = Dict{UInt64, Vector{String}}()
    for (ip, frames) in lidict
        names[ip] = [String(f.func) for f in frames]
    end
    counts = Dict(k => 0 for (k, _) in KERNELS)
    total = 0
    stack = UInt64[]
    i = 1
    while i <= length(data)
        if data[i] == 0 && i < length(data) && data[i + 1] == 0
            # End of a block: the last 4 entries before the zeros were
            # metadata (thread, task, cpu cycle clock, thread sleep state).
            frames = length(stack) > 4 ? stack[1:(end - 4)] : UInt64[]
            funcs = Set{String}()
            for ip in frames
                haskey(names, ip) && union!(funcs, names[ip])
            end
            # Samples of other threads (idle, GC) have no `sample!` frame.
            if "sample!" in funcs
                total += 1
                for (k, fs) in KERNELS
                    any(f -> f in funcs, fs) && (counts[k] += 1)
                end
            end
            empty!(stack)
            i += 2
        else
            push!(stack, data[i])
            i += 1
        end
    end
    return counts, total
end

function run_config(n, p, policy, outdir; warm, nsweeps, profile_sweeps)
    X, y = friedman(n, p)
    # Compile on a small problem first.
    let (Xs, ys) = friedman(500, p)
        s = make_sampler(Xs, ys, policy)
        sample!(s, 3)
        timed_sweep!(s, Dict(q => UInt64(0) for q in PHASES))
    end
    a = make_sampler(X, y, policy)
    sample!(a, warm)
    load = Sys.loadavg()[1]
    acc = Dict(q => UInt64(0) for q in PHASES)
    t0 = time_ns()
    for _ in 1:nsweeps
        timed_sweep!(a, acc)
    end
    timed = (time_ns() - t0) / 1.0e9
    b = make_sampler(X, y, policy)
    sample!(b, warm)
    t0 = time_ns()
    sample!(b, nsweeps)
    untimed = (time_ns() - t0) / 1.0e9
    a.sigma2 == b.sigma2 || error("the timed sweep diverged from sample!")
    leaves = sum(s.tree.nleaves for s in b.trees) / length(b.trees)
    Profile.clear()
    Profile.init(; n = 10^7, delay = 0.001)
    @profile sample!(b, profile_sweeps)
    counts, total = kernel_shares()
    open(joinpath(outdir, "n$(n)-p$(p)-$(policy).txt"), "w") do io
        println(
            io, "Flat profile of sample! ($profile_sweeps sweeps after ",
            warm + nsweeps, "), n = $n, p = $p, policy $policy"
        )
        println(io, "Julia ", VERSION, ", ", Sys.cpu_info()[1].model, ", ", Dates.now(UTC), "Z")
        println(io)
        Profile.print(
            IOContext(io, :displaysize => (1000, 250)); format = :flat,
            sortedby = :count, C = false, mincount = 5
        )
    end
    return (
        acc = acc, timed = timed, untimed = untimed, leaves = leaves, counts = counts,
        total = total, load = load,
    )
end

function main(outdir)
    mkpath(outdir)
    configs = (
        (100_000, 10, "native", 30, 10, 20),
        (100_000, 10, "grid", 30, 10, 20),
        (100_000, 50, "native", 30, 10, 20),
        (1_000_000, 10, "native", 10, 4, 6),
        (1_000_000, 10, "grid", 10, 4, 6),
    )
    phase_lines = String[
        "| n | p | policy | load | ms/sweep (untimed) | restore | structure | leaves | sigma2 | split | check | mean leaves/tree |",
        "| --: | --: | :-- | --: | --: | --: | --: | --: | --: | --: | --: | --: |",
    ]
    kernel_lines = String[
        "| n | p | policy | samples | " * join(first.(KERNELS), " | ") * " |",
        "| --: | --: | :-- | --: |" * repeat(" --: |", length(KERNELS)),
    ]
    for (n, p, policy, warm, nsweeps, profile_sweeps) in configs
        b = run_config(n, p, policy, outdir; warm, nsweeps, profile_sweeps)
        total = sum(values(b.acc))
        share(q) = @sprintf("%.1f%%", 100 * b.acc[q] / total)
        push!(
            phase_lines, @sprintf(
                "| %d | %d | %s | %.2f | %.1f | %s | %s | %s | %s | %s | %s | %.2f |",
                n, p, policy, b.load, 1.0e3 * b.untimed / nsweeps, share(:restore),
                share(:structure), share(:leaves), share(:sigma2), share(:split), share(:check),
                b.leaves
            )
        )
        push!(
            kernel_lines, @sprintf("| %d | %d | %s | %d | ", n, p, policy, b.total) *
                join(
                [
                    @sprintf("%.1f%%", 100 * b.counts[k] / max(b.total, 1))
                        for (k, _) in KERNELS
                ], " | "
            ) * " |"
        )
        println(phase_lines[end])
        println(kernel_lines[end])
    end
    return open(joinpath(outdir, "breakdown.md"), "w") do io
        println(
            io, "Phase breakdown of the sweep at large n (benchmark/profile_large.jl), ",
            Dates.now(UTC), "Z"
        )
        println(
            io, "Julia ", VERSION, ", ", Sys.cpu_info()[1].model, ", threads ",
            Threads.nthreads(), "; load average at the end ",
            join(round.(Sys.loadavg(); digits = 2), " ")
        )
        println(io)
        foreach(l -> println(io, l), phase_lines)
        println(io)
        println(io, "Share of flat-profile samples with each kernel on the stack:")
        println(io)
        foreach(l -> println(io, l), kernel_lines)
    end
end

if abspath(PROGRAM_FILE) == abspath(@__FILE__())
    main(
        isempty(ARGS) ? joinpath(
                @__DIR__, "results",
                "profile-large-" * Dates.format(now(UTC), "yyyy-mm-dd")
            ) : ARGS[1]
    )
end
