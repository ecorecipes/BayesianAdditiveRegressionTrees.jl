# Within-chain threading (`row_block`, backlog gap 9): time per sweep by
# number of threads and row block, at large n.
#
#     julia +1.13 --project=benchmark benchmark/row_threads.jl [output.md]
#
# The driver starts one worker process per (round, number of threads), with
# `--threads=t` and one BLAS thread; rounds alternate the order of the thread
# counts (1, 2, 4, 6 and then 6, 4, 2, 1) so that a drift in the machine's
# load does not fall on one thread count. Each worker runs every
# configuration below that lists its thread count: Friedman 1 generated with
# `StableRNG(2026113001)` (x ~ U(0,1)^p, noise sd 1), 200 trees, the
# package's default model (or the globally conditioned tree-prior policy,
# "grid"), seed 2026113002; `warm` sweeps untimed, then `reps` timed calls of
# `sample!(s, k)`. It reports the time per sweep of each call, the one-minute
# load average before and after, and a digest of the final state (residual,
# noise variance, leaf values) so that the driver can check that the chain
# is the same bits for every number of threads and compare it with the run
# without the option. `bart` with two chains is timed as a whole call.
#
# Output: a Markdown report with the hardware and software manifest, the
# median, minimum and maximum time per sweep of every configuration, the
# speedup of each median against the same configuration without the option
# on one thread, and the digests.

using BayesianAdditiveRegressionTrees
using Dates
using LinearAlgebra
using Printf
using SHA
using StableRNGs
using Statistics

BLAS.set_num_threads(1)

friedman1(x) = 10sin(pi * x[1] * x[2]) + 20(x[3] - 0.5)^2 + 10x[4] + 5x[5]

function friedman(n, p; seed = 2026113001)
    rng = StableRNG(seed)
    X = rand(rng, n, p)
    y = [friedman1(view(X, i, :)) for i in 1:n] .+ randn(rng, n)
    return X, y
end

const THREADS = (1, 2, 4, 6)

# (label, n, p, policy, row blocks, thread counts, warm, k, reps)
const CONFIGS = [
    ("n=1e4 p=10", 10_000, 10, :native, (nothing, 1024), (1, 6), 50, 20, 5),
    ("n=1e5 p=10", 100_000, 10, :native, (nothing, 1024, 4096, 16384), THREADS, 20, 5, 5),
    ("n=1e5 p=10 grid", 100_000, 10, :grid, (nothing, 4096), (1, 6), 20, 5, 5),
    ("n=1e5 p=50", 100_000, 50, :native, (nothing, 4096), (1, 6), 20, 5, 5),
    ("n=1e6 p=10", 1_000_000, 10, :native, (nothing, 4096, 16384), THREADS, 6, 2, 4),
]

policy_keywords(policy) = policy === :grid ?
    (; constraint_policy = :globally_conditioned_prior) : (;)

function state_digest(s)
    io = IOBuffer()
    write(io, s.residual)
    write(io, [s.sigma2])
    for state in s.trees
        write(io, state.tree.value)
    end
    return bytes2hex(sha256(take!(io)))[1:16]
end

function worker()
    t = Threads.nthreads()
    for (label, n, p, policy, blocks, threads, warm, k, reps) in CONFIGS
        t in threads || continue
        X, y = friedman(n, p)
        # Compile on a small problem first.
        for block in blocks
            sample!(
                BARTSampler(
                    X[1:500, :], y[1:500]; ntrees = 5, seed = 1,
                    row_block = block === nothing ? nothing : 16, policy_keywords(policy)...
                ), 3
            )
        end
        for block in blocks
            s = BARTSampler(
                X, y; ntrees = 200, seed = 2026113002, row_block = block,
                policy_keywords(policy)...
            )
            sample!(s, warm)
            load0 = Sys.loadavg()[1]
            times = Float64[]
            for _ in 1:reps
                t0 = time_ns()
                sample!(s, k)
                push!(times, (time_ns() - t0) / 1.0e6 / k)
            end
            load1 = Sys.loadavg()[1]
            println(
                "RESULT\t", label, "\t", something(block, 0), "\t", t, "\t",
                join(times, ","), "\t", load0, "\t", load1, "\t", state_digest(s)
            )
            flush(stdout)
        end
    end
    # Two chains of `bart` at n = 1e5: each chain gets fld(threads, 2) tasks.
    return if t in (1, 6)
        X, y = friedman(100_000, 10)
        for block in (nothing, 4096)
            bart(
                X[1:500, :], y[1:500]; ntrees = 5, nburn = 2, nsave = 2, nchains = 2,
                seed = 1, row_block = block === nothing ? nothing : 16
            )
            load0 = Sys.loadavg()[1]
            t0 = time_ns()
            fit = bart(
                X, y; ntrees = 200, nburn = 10, nsave = 10, nchains = 2,
                seed = 2026113003, row_block = block
            )
            ms = (time_ns() - t0) / 1.0e6 / 20
            load1 = Sys.loadavg()[1]
            digest = bytes2hex(sha256(reinterpret(UInt8, vec(fit.sigma))))[1:16]
            println(
                "RESULT\tbart n=1e5 p=10 2 chains\t", something(block, 0), "\t", t, "\t",
                ms, "\t", load0, "\t", load1, "\t", digest
            )
            flush(stdout)
        end
    end
end

function driver(output)
    hardware = BARTBench.hardware_manifest()
    software = BARTBench.software_manifest()
    project = dirname(Base.active_project())
    rows = Dict{Tuple{String, Int, Int}, Vector{Any}}()
    order = Tuple{String, Int}[]
    log = String[]
    started = now(UTC)
    for (round, counts) in enumerate((THREADS, reverse(THREADS)))
        for t in counts
            push!(log, "round $round, $t threads: start " * readchomp(`uptime`))
            cmd = `$(Base.julia_cmd()) --project=$project --threads=$t --startup-file=no $(@__FILE__) --worker`
            for line in eachline(cmd)
                startswith(line, "RESULT\t") || continue
                _, label, block, threads, times, load0, load1, digest = split(line, '\t')
                key = (String(label), parse(Int, block), parse(Int, threads))
                (String(label), parse(Int, block)) in order ||
                    push!(order, (String(label), parse(Int, block)))
                entry = get!(rows, key, Any[Float64[], Float64[], String[]])
                append!(entry[1], parse.(Float64, split(times, ',')))
                append!(entry[2], parse.(Float64, (load0, load1)))
                push!(entry[3], String(digest))
                println(line)
            end
            push!(log, "round $round, $t threads: end   " * readchomp(`uptime`))
        end
    end
    open(output, "w") do io
        println(io, "# Within-chain threading: time per sweep (benchmark/row_threads.jl)")
        println(io)
        println(
            io, "Started ", Dates.format(started, "yyyy-mm-ddTHH:MM"), "Z, finished ",
            Dates.format(now(UTC), "yyyy-mm-ddTHH:MM"), "Z."
        )
        println(io)
        println(io, "## Manifest")
        println(io)
        for (k, v) in sort(collect(hardware); by = first)
            println(io, "- ", k, ": ", v)
        end
        for (k, v) in sort(collect(software); by = first)
            k == "julia_threads" && continue
            println(io, "- ", k, ": ", v)
        end
        println(io)
        println(io, "## Load (`uptime`) around each worker process")
        println(io)
        foreach(l -> println(io, "    ", l), log)
        println(io)
        println(io, "## Time per sweep")
        println(io)
        println(
            io, "Median, minimum and maximum over all timed calls of both rounds; ",
            "speedup = median of the same configuration without the option on one ",
            "thread / this median. Load: range of the one-minute load average ",
            "before and after the timed calls. Digest: the final state, one per round."
        )
        println(io)
        println(io, "| configuration | row_block | threads | ms/sweep median | min | max | speedup | load | digests |")
        println(io, "| :-- | --: | --: | --: | --: | --: | --: | :-- | :-- |")
        for (label, block) in order
            base = get(rows, (label, 0, 1), nothing)
            for t in THREADS
                entry = get(rows, (label, block, t), nothing)
                entry === nothing && continue
                times, loads, digests = entry
                m = median(times)
                speed = base === nothing ? "" : @sprintf("%.2f", median(base[1]) / m)
                println(
                    io, @sprintf(
                        "| %s | %s | %d | %.1f | %.1f | %.1f | %s | %.1f-%.1f | %s |",
                        label, block == 0 ? "nothing" : string(block), t, m, minimum(times),
                        maximum(times), speed, minimum(loads), maximum(loads),
                        join(unique(digests), ", ")
                    )
                )
            end
        end
    end
    return output
end

# The manifests (the driver only; a worker needs nothing but the package).
"--worker" in ARGS || include(joinpath(@__DIR__, "src", "BARTBench.jl"))

if abspath(PROGRAM_FILE) == abspath(@__FILE__())
    if "--worker" in ARGS
        worker()
    else
        driver(
            isempty(ARGS) ? joinpath(
                    @__DIR__, "results",
                    "row-threads-" * Dates.format(now(UTC), "yyyy-mm-dd") * ".md"
                ) : ARGS[1]
        )
    end
end
