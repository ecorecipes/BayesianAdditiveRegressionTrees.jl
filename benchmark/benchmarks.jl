# BenchmarkTools micro-suite over the package's kernels (milestone M6).
#
#     julia +1.13 --project=benchmark benchmark/benchmarks.jl [output.txt]
#
# Defines `SUITE` (a BenchmarkGroup, as PkgBenchmark and AirspeedVelocity
# expect) and, when run as a script, tunes and runs it and writes a plain-text
# report with the machine and package state to
# benchmark/results/micro-<date>.txt (or the path given). The text results
# are checked in so that a regression can be seen in review; timing is only
# comparable on the same machine.
#
# Kernels, each on the Friedman 1 workloads prepared by
# benchmark/data/prepare.jl (n = 1,000 and 10,000, p = 10, 200 trees):
#   leaf/stats            leaf_sufficient_stats over all n rows
#   leaf/marginal         leaf_log_marginal from those statistics
#   partition/grow_root   propose_grow! at the root (a stable partition of all
#                         n rows into the scratch buffer) then rollback!
#   structure/step        structure_step! on tree 1 of a sampler after 200
#                         sweeps (the tree drifts between samples: a steady
#                         state, not one fixed tree)
#   sweep/full            sample!(sampler, 1): every tree and the variance
#
# Only public, documented functions are called. A kernel whose function is
# missing or has changed is reported as an error line in the output, not
# dropped silently.

using BenchmarkTools
using BayesianAdditiveRegressionTrees
using Dates
using LinearAlgebra
using Random

include(joinpath(@__DIR__, "src", "BARTBench.jl"))
using .BARTBench: OR

BLAS.set_num_threads(1)

const SUITE = BenchmarkGroup()
const SETUP_ERRORS = String[]

function friedman_data(id)
    loaded = BARTBench.load_problem(id)
    p = loaded.problem
    return (X = p.X, y = p.y, sigest = p.sigest, ntrees = p.ntrees)
end

function add_kernels!(suite, label, d)
    data = BARTData(d.X, d.y)
    n = size(d.X, 1)
    sampler = BARTSampler(data; sigest = d.sigest, seed = 2026112801, ntrees = d.ntrees)
    sample!(sampler, 200)
    r = copy(sampler.residual)
    v = sampler.sigma2
    tau2 = sampler.tau2
    indices = collect(1:n)

    g = suite[label] = BenchmarkGroup()
    g["leaf/stats"] = @benchmarkable leaf_sufficient_stats($r, $indices)
    stats = leaf_sufficient_stats(r, indices)
    g["leaf/marginal"] = @benchmarkable leaf_log_marginal($stats, $v, $tau2)

    prior = sampler.prior
    proposal = sampler.proposal
    root_state = TreeState(data, prior)
    refresh_leaf_stats!(root_state, r)
    workspace = ProposalWorkspace(data)
    ncut = length(data.cutpoints[1])
    mid = max(1, ncut ÷ 2)
    g["partition/grow_root"] = @benchmarkable begin
        propose_grow!($root_state, $workspace, $data, $prior, $proposal, $r, $v, $tau2, 1, 1, $mid)
        rollback!($root_state, $workspace)
    end

    state = sampler.trees[1]
    rng = Xoshiro(1)
    # A stand-in for tree 1's partial residual: the cached residual, with the
    # tree's statistics refreshed for it. The cost of a step does not depend
    # on the values.
    partial = copy(sampler.residual)
    refresh_leaf_stats!(state, partial)
    g["structure/step"] = @benchmarkable structure_step!(
        $rng, $state, $workspace, $data, $prior,
        $proposal, $partial, $v, $tau2
    )

    sweeper = BARTSampler(data; sigest = d.sigest, seed = 2026112802, ntrees = d.ntrees)
    sample!(sweeper, 200)
    g["sweep/full"] = @benchmarkable sample!($sweeper, 1)
    return g
end

for (label, id) in (("n1000", "friedman1_n1000"), ("n10000", "friedman1_n10000"))
    try
        add_kernels!(SUITE, label, friedman_data(id))
    catch err
        push!(SETUP_ERRORS, "$label: " * first(sprint(showerror, err), 500))
    end
end

function report(results, path)
    io = IOBuffer()
    println(io, "BayesianAdditiveRegressionTrees.jl micro-benchmarks (benchmark/benchmarks.jl)")
    println(io, "date (UTC): ", Dates.format(now(UTC), "yyyy-mm-ddTHH:MM:SS"), "Z")
    hw = BARTBench.hardware_manifest()
    sw = BARTBench.software_manifest()
    println(
        io, "machine: ", hw["cpu_model"], ", ", hw["physical_cores"], " cores (",
        sw["cpu_performance_cores"], " performance + ", sw["cpu_efficiency_cores"], " efficiency), ",
        round(hw["ram_bytes"] / 2^30; digits = 1), " GiB, ", hw["os"]
    )
    println(
        io, "julia: ", VERSION, ", threads ", Threads.nthreads(), ", BLAS threads ",
        BLAS.get_num_threads()
    )
    println(
        io, "package: ", sw["package_version"], " at commit ", sw["package_commit"],
        sw["package_src_dirty"] ? " with uncommitted changes in src/" : "",
        "; src tree sha256 ", sw["package_src_tree_sha256"]
    )
    println(io, "data: friedman1_n1000 and friedman1_n10000 (benchmark/data/manifests), 200 trees, sampler state after 200 sweeps")
    println(io, "BenchmarkTools: minimum and median time, memory and allocations per evaluation")
    println(io)
    for e in SETUP_ERRORS
        println(io, "SETUP ERROR ", e)
    end
    println(
        io, rpad("benchmark", 34), lpad("min", 12), lpad("median", 12), lpad("memory", 12),
        lpad("allocs", 8), lpad("samples", 9)
    )
    for (label, group) in sort!(collect(results); by = first)
        for (name, trial) in sort!(collect(group); by = first)
            println(
                io, rpad("$label/$name", 34),
                lpad(BenchmarkTools.prettytime(minimum(trial).time), 12),
                lpad(BenchmarkTools.prettytime(median(trial).time), 12),
                lpad(BenchmarkTools.prettymemory(minimum(trial).memory), 12),
                lpad(string(minimum(trial).allocs), 8), lpad(string(length(trial)), 9)
            )
        end
    end
    text = String(take!(io))
    mkpath(dirname(path))
    write(path, text)
    return print(text)
end

if abspath(PROGRAM_FILE) == abspath(@__FILE__())
    path = isempty(ARGS) ?
        joinpath(@__DIR__, "results", "micro-" * Dates.format(now(UTC), "yyyy-mm-dd") * ".txt") :
        ARGS[1]
    tune!(SUITE)
    results = run(SUITE; verbose = false, seconds = 3)
    report(results, path)
end
