# Cost of the Dirichlet split prior against the uniform one: time and
# allocations per sweep, and the share of the per-sweep update of the split
# probabilities (its Metropolis-Hastings ratio over every internal node).
#
#     julia +1.13 --project=benchmark benchmark/split_prior.jl [output.md]
#
# One thread. Workloads: a Friedman-type response with 5 relevant predictors
# among p = 10, 100 and 500 at n = 1,000, 200 trees (sampler sweeps); and the
# data of vignette 05 (n = 500, p = 100), timed as the vignette times it, one
# chain of `bart(...; nburn = 200, nsave = 200)`. Each sampler is burned in
# for 200 sweeps, then timed in 7 blocks of 50 sweeps; the tables give the
# median block and the minimum. Each `bart` call is timed 5 times after a
# warm-up call. The load average is printed before and after each workload.

using BayesianAdditiveRegressionTrees, Random, StableRNGs, Statistics, Printf, Dates
const BART = BayesianAdditiveRegressionTrees

const NBURN = 200
const NBLOCKS = 7
const BLOCK = 50
const NFIT = 5

function friedman_sparse(n, p; seed = 2026113001)
    rng = StableRNG(seed)
    X = rand(rng, n, p)
    f = 10 .* sin.(pi .* X[:, 1] .* X[:, 2]) .+ 20 .* (X[:, 3] .- 0.5) .^ 2 .+
        10 .* X[:, 4] .+ 5 .* X[:, 5]
    return X, f .+ randn(rng, n)
end

function read_vignette05()
    path = joinpath(@__DIR__, "..", "vignettes", "05_sparse_prior", "data.csv")
    lines = readlines(path)
    header = split(lines[1], ',')
    cols = [findfirst(==("x$j"), header) for j in 1:100]
    ycol = findfirst(==("y"), header)
    rows = [parse.(Float64, split(l, ',')) for l in lines[2:end]]
    X = [r[c] for r in rows, c in cols]
    y = [r[ycol] for r in rows]
    return X, y
end

load() = join((@sprintf("%.2f", x) for x in Sys.loadavg()), " ")

function internal_nodes(s)
    total = 0
    for t in s.trees
        tree = t.tree
        total += count(i -> tree.used[i] && !BART._is_leaf(tree, i), BART._node_ids(tree))
    end
    return total
end

# Time per sweep, allocations per sweep, and the time of the ratio of the
# split update evaluated on its own (it draws nothing, so the chain is not
# disturbed), all in blocks.
function sweeps(X, y, prior)
    s = BARTSampler(X, y; ntrees = 200, seed = 1, split_prior = prior)
    sample!(s, NBURN)
    sweep_ms = Float64[]
    ratio_ms = Float64[]
    bytes = Int[]
    ws = s.workspace
    for _ in 1:NBLOCKS
        t0 = time_ns()
        a = @allocated sample!(s, BLOCK)
        push!(sweep_ms, (time_ns() - t0) / BLOCK / 1.0e6)
        push!(bytes, a ÷ BLOCK)
        t1 = time_ns()
        if s.split.dirichlet
            for _ in 1:BLOCK
                BART._log_normalizer_ratio(
                    s.split, s.trees, s.data.bins, s.prior,
                    ws.legal_first, ws.legal_count, ws.hist
                )
            end
        end
        push!(ratio_ms, (time_ns() - t1) / BLOCK / 1.0e6)
    end
    return (
        median(sweep_ms), minimum(sweep_ms), median(bytes), median(ratio_ms),
        internal_nodes(s),
    )
end

function fits(X, y, prior)
    bart(X, y; nburn = 20, nsave = 20, seed = 5, split_prior = prior)  # warm-up
    times = [
        @elapsed(bart(X, y; nburn = 200, nsave = 200, seed = 5, split_prior = prior))
            for _ in 1:NFIT
    ]
    return median(times), minimum(times)
end

function main(out)
    commit = try
        readchomp(`git -C $(@__DIR__) rev-parse --short HEAD`)
    catch
        "unknown"
    end
    dirty = try
        isempty(readchomp(`git -C $(@__DIR__) status --porcelain -- ../src`)) ? "" :
            " (src/ modified)"
    catch
        ""
    end
    io = IOBuffer()
    println(io, "# Split-prior cost, ", Dates.format(now(UTC), "yyyy-mm-dd HH:MM"), "Z\n")
    println(
        io, "Commit ", commit, dirty, "; Julia ", VERSION, "; ",
        Sys.cpu_info()[1].model, ", ", Sys.CPU_THREADS, " logical CPUs, ",
        round(Sys.total_memory() / 2^30; digits = 1), " GiB; ", Sys.KERNEL, " ",
        Sys.MACHINE, "; Julia threads ", Threads.nthreads(), "\n"
    )
    println(io, "## Sampler sweeps (n = 1,000, 200 trees, 5 relevant predictors)\n")
    println(
        io, "| p | prior | ms/sweep (median) | ms/sweep (min) | bytes/sweep | ",
        "split-update ratio ms | internal nodes | load before | load after |"
    )
    println(io, "| ---: | :---- | ---: | ---: | ---: | ---: | ---: | :---- | :---- |")
    X, y = friedman_sparse(50, 6)
    sweeps(X, y, UniformSplitPrior()); sweeps(X, y, DirichletSplitPrior())  # compile
    for p in (10, 100, 500)
        X, y = friedman_sparse(1000, p)
        for (label, prior) in (
                "uniform" => UniformSplitPrior(),
                "Dirichlet" => DirichletSplitPrior(),
            )
            before = load()
            med, lo, b, r, nint = sweeps(X, y, prior)
            line = @sprintf(
                "| %d | %s | %.3f | %.3f | %d | %.3f | %d | %s | %s |", p, label,
                med, lo, b, r, nint, before, load()
            )
            println(io, line)
            println(line)
        end
    end
    println(io, "\n## Vignette 05 data (n = 500, p = 100), one chain of 400 sweeps\n")
    println(io, "| prior | seconds (median of $NFIT) | seconds (min) | load before | load after |")
    println(io, "| :---- | ---: | ---: | :---- | :---- |")
    X, y = read_vignette05()
    for (label, prior) in (
            "uniform" => UniformSplitPrior(),
            "Dirichlet" => DirichletSplitPrior(),
        )
        before = load()
        med, lo = fits(X, y, prior)
        line = @sprintf("| %s | %.3f | %.3f | %s | %s |", label, med, lo, before, load())
        println(io, line)
        println(line)
    end
    text = String(take!(io))
    out === nothing || write(out, text)
    return print(text)
end

main(isempty(ARGS) ? nothing : ARGS[1])
