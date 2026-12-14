# The M9 GPU benchmark declared in benchmark/workloads.json (key "m9_gpu"):
# the fixed-depth model's sweep and prediction on the Apple GPU (Metal,
# Float32) against its host loops, by number of rows, on this machine.
#
#     julia +1.13 --project=benchmark/gpu -e 'using Pkg; Pkg.instantiate()'
#     julia +1.13 --project=benchmark/gpu benchmark/gpu/run_gpu.jl [output directory]
#
# Writes summary.json and summary.md to the output directory (default
# benchmark/results/<date>-m9-gpu).

using BayesianAdditiveRegressionTrees
using Dates: today
using JSON
using KernelAbstractions
using Metal
using StableRNGs: StableRNG
using Statistics: median

const BART = BayesianAdditiveRegressionTrees
const KA = KernelAbstractions
const REPO = dirname(dirname(@__DIR__))

plan = JSON.parsefile(joinpath(REPO, "benchmark", "workloads.json"))["m9_gpu"]
output = length(ARGS) >= 1 ? mkpath(ARGS[1]) :
    mkpath(joinpath(REPO, "benchmark", "results", "$(today())-m9-gpu"))
model = plan["model"]
keywords = (
    max_depth = model["max_depth"], ntrees = model["ntrees"],
    min_leaf_n = model["min_leaf_n"], k = model["k"], nu = model["nu"],
    calibration_q = model["calibration_q"], alpha = model["alpha"], beta = model["beta"],
    refresh_every = model["refresh_every"], cutpoints = QuantileGrid(255), seed = plan["seed"],
)

friedman(x) = 10 * sin(pi * x[1] * x[2]) + 20 * (x[3] - 0.5)^2 + 10 * x[4] + 5 * x[5]

function friedman_data(seed, n)
    rng = StableRNG(seed)
    X = rand(rng, n, 10)
    y = [friedman(view(X, i, :)) for i in 1:n] .+ randn(rng, n)
    return X, y
end

device_of(id) = id == "metal_f32" ? MetalBackend() : id == "ka_cpu_f32" ? KA.CPU() : nothing
float_of(id) = endswith(id, "f64") ? Float64 : Float32

function measure_sampler(X, y, id, n)
    device = device_of(id)
    T = float_of(id)
    GC.gc()
    construct = @elapsed s = FixedDepthSampler(
        X, y; float_type = T, device = device,
        keywords...
    )
    m = size(s.cut, 2)
    I = BART._fd_index_type(s.max_depth)
    GC.gc()
    transfer = @elapsed begin
        engine = BART._fd_engine(device, T, I, s.data, m, 1 << s.max_depth)
        device === nothing || KA.synchronize(device)
    end
    engine = nothing
    GC.gc()
    first_sweep = @elapsed sample!(s, 1)
    sample!(s, 10)
    K = n <= 100_000 ? 20 : 5
    blocks = [(@elapsed sample!(s, K)) / K for _ in 1:3]
    sweep = median(blocks)
    return Dict(
        "configuration" => id, "n" => n, "setup_s" => construct - transfer,
        "transfer_s" => transfer, "first_sweep_s" => first_sweep,
        "compilation_s" => first_sweep - sweep, "sweep_s" => sweep, "sweep_blocks_s" => blocks,
        "sweeps_per_block" => K, "grow_acceptance" => s.grow_accepted / max(s.grow_proposed, 1),
        "mean_depth" => sum(tree_depths(s)) / m
    )
end

function upload_time(device, arrays)
    return @elapsed begin
        for a in arrays
            d = KA.allocate(device, eltype(a), size(a))
            copyto!(d, a)
        end
        KA.synchronize(device)
    end
end

function measure_predict(fit, Xnew, id)
    device = device_of(id)
    reference = predict(fit, Xnew; draws = true)
    first = @elapsed result = predict(fit, Xnew; draws = true, device = device)
    calls = [(@elapsed predict(fit, Xnew; draws = true, device = device)) for _ in 1:3]
    transfer = device === nothing ? 0.0 :
        upload_time(device, (bin_predictors(fit.data, Xnew), fit.var, fit.cut, fit.leaf))
    return Dict(
        "configuration" => id, "rows" => size(Xnew, 1), "draws" => size(fit.leaf, 3),
        "transfer_s" => transfer, "first_call_s" => first, "call_s" => median(calls),
        "call_s_all" => calls, "equal_to_host" => result == reference
    )
end

results = Any[]
predictions = Any[]
for (i, n) in enumerate(plan["sizes"])
    X, y = friedman_data(2026112960 + i, n)
    for config in plan["configurations"]
        id = config["id"]
        haskey(config, "sizes") && !(n in config["sizes"]) && continue
        row = measure_sampler(X, y, id, n)
        println(row)
        flush(stdout)
        push!(results, row)
    end
    if n == first(plan["sizes"])
        Xnew = rand(StableRNG(2026112969), 10_000, 10)
        for T in (Float32, Float64)
            fit = bart_fixed_depth(X, y; nburn = 50, nsave = 100, float_type = T, keywords...)
            for config in plan["configurations"]
                id = config["id"]
                float_of(id) === T || continue
                row = measure_predict(fit, Xnew, id)
                println(row)
                push!(predictions, row)
            end
        end
    end
end

commit = try
    readchomp(`git -C $REPO rev-parse HEAD`)
catch
    "unknown"
end
summary = Dict(
    "plan" => "benchmark/workloads.json m9_gpu", "date" => string(today()),
    "commit" => commit, "julia" => string(VERSION), "cpu" => Sys.cpu_info()[1].model,
    "threads" => Threads.nthreads(), "gpu" => String(Metal.device().name),
    "metal_jl" => string(pkgversion(Metal)),
    "kernelabstractions" => string(pkgversion(KernelAbstractions)),
    "sampler" => results, "predict" => predictions
)
open(io -> JSON.print(io, summary, 1), joinpath(output, "summary.json"), "w")

open(joinpath(output, "summary.md"), "w") do io
    println(io, "# M9 GPU benchmark, ", today(), "\n")
    println(
        io, "Plan: `benchmark/workloads.json`, key `m9_gpu`. Commit `", commit, "`, Julia ",
        VERSION, ", ", Sys.cpu_info()[1].model, ", GPU ", summary["gpu"], ", Metal.jl ",
        summary["metal_jl"], ", KernelAbstractions ", summary["kernelabstractions"], ".\n"
    )
    println(io, "| n | configuration | setup s | transfer s | first sweep s | compilation s | sweep s |")
    println(io, "| ---: | :---- | ---: | ---: | ---: | ---: | ---: |")
    for r in results
        println(
            io, "| ", r["n"], " | ", r["configuration"], " | ",
            round(r["setup_s"]; sigdigits = 3), " | ", round(r["transfer_s"]; sigdigits = 3),
            " | ", round(r["first_sweep_s"]; sigdigits = 3), " | ",
            round(r["compilation_s"]; sigdigits = 3), " | ", round(r["sweep_s"]; sigdigits = 3),
            " |"
        )
    end
    println(io, "\nPrediction of 100 draws at 10,000 rows (200 trees):\n")
    println(io, "| configuration | transfer s | first call s | call s | equal to host |")
    println(io, "| :---- | ---: | ---: | ---: | :---- |")
    for r in predictions
        println(
            io, "| ", r["configuration"], " | ", round(r["transfer_s"]; sigdigits = 3), " | ",
            round(r["first_call_s"]; sigdigits = 3), " | ", round(r["call_s"]; sigdigits = 3),
            " | ", r["equal_to_host"], " |"
        )
    end
end
println("written ", output)
