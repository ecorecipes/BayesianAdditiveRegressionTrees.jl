# GPU sampling with the fixed-depth model
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [One model, three backends](#one-model-three-backends)
- [Where the GPU helps](#where-the-gpu-helps)
- [Notes](#notes)

## Overview

`bart_fixed_depth` fits BART with a hard maximum tree depth and stores
every tree in a fixed-size array, as bartz does. Because every tree has
a known maximum size, the leaf of each training row in each tree can be
cached as a small integer, and the work on the rows becomes a few
uniform loops. With KernelAbstractions.jl loaded those loops run as
kernels on any KernelAbstractions backend, including an Apple GPU
through Metal.jl.

This vignette fits the same model on the host and on the GPU, checks
that the GPU chain is the same chain, bit for bit, as the same kernels
run on the CPU, and measures where the GPU saves time and where it does
not. It was rendered on an Apple M3 Pro (18-core GPU) with Metal; on a
machine without a working Metal device (including any machine other than
a Mac, where Metal.jl is not loaded) the GPU cells say so and are
skipped.

The maximum depth is part of the model, not a speed setting: nodes at
depth `max_depth` are always leaves, so the posterior differs from that
of unbounded BART (see the documentation page “Fixed-Depth Trees and GPU
Sampling”).

## Setup

This vignette has its own Julia environment (`Project.toml` in its
directory), because Metal.jl cannot be installed alongside the versions
of the other vignettes’ packages.

``` julia
using BayesianAdditiveRegressionTrees
using CSV
using DataFrames
using KernelAbstractions
using Plots
using Printf
using Statistics
Sys.isapple() && @eval using Metal   # Metal.jl loads only on macOS

gpu = Sys.isapple() && Metal.functional() ? MetalBackend() : nothing
gpu === nothing ? println("No working Metal device: the GPU cells are skipped.") :
    println("Metal device: ", Metal.device().name)
```

    Metal device: Apple M3 Pro

## Data

Friedman’s test function on ten independent uniform predictors, of which
the first five matter, with unit Gaussian noise and 10,000 rows:

$$f(x) = 10 \sin(\pi x_1 x_2) + 20 (x_3 - 0.5)^2 + 10 x_4 + 5 x_5, \qquad
y = f(x) + \varepsilon, \quad \varepsilon \sim \mathcal{N}(0, 1).$$

Metal supports only 32-bit floating point, so the data are read as
`Float32`.

``` julia
df = CSV.read("data.csv", DataFrame)
names_x = ["x$j" for j in 1:10]
X = Matrix{Float32}(df[:, names_x])
y = Float32.(df.y)
size(X)
```

    (10000, 10)

## One model, three backends

The same call, with 200 trees of maximum depth 5, 200 burn-in sweeps and
200 saved draws, on the host loops (`device = nothing`), on the GPU, and
on the KernelAbstractions CPU backend, which runs the GPU’s kernels on
the CPU:

``` julia
settings = (; ntrees = 200, max_depth = 5, nburn = 200, nsave = 200, seed = 15,
    float_type = Float32)
host = bart_fixed_depth(X, y; settings...)
```

    FixedDepthFit(200 draws x 1 chains, 200 trees of maximum depth 5, Float32)

``` julia
kacpu = bart_fixed_depth(X, y; settings..., device = KernelAbstractions.CPU())
metal = gpu === nothing ? nothing : bart_fixed_depth(X, y; settings..., device = gpu)
```

    FixedDepthFit(200 draws x 1 chains, 200 trees of maximum depth 5, Float32)

Every reduction over rows in the kernels has a fixed order that depends
only on the number of rows, and the per-tree decisions (the acceptance
ratio, the acceptance and the leaf draws) are made on the host from the
reduced sums. The GPU chain is therefore the CPU-backend chain, bit for
bit:

``` julia
if metal === nothing
    println("skipped: no Metal device")
else
    (trees = metal.var == kacpu.var && metal.cut == kacpu.cut,
        leaves = metal.leaf == kacpu.leaf, sigma = metal.sigma == kacpu.sigma)
end
```

    (trees = true, leaves = true, sigma = true)

The host loops sum the rows in another order, so for the same seed their
sums differ from the kernels’ in the last bits. The two chains use the
same random numbers and make the same decisions until a rounding
difference turns one of them, after which they part; they are then
different chains of the same model. The package promises bit identity
only across the KernelAbstractions backends. In this run of 400 sweeps
the host chain kept the same trees and differed in rounding only:

``` julia
(same_trees = host.var == kacpu.var && host.cut == kacpu.cut,
    identical_sigma_draws = count(host.sigma .== kacpu.sigma),
    largest_sigma_difference = maximum(abs.(host.sigma .- kacpu.sigma)),
    largest_leaf_difference = maximum(abs.(host.leaf .- kacpu.leaf)))
```

    (same_trees = true, identical_sigma_draws = 120, largest_sigma_difference = 2.3841858f-7, largest_leaf_difference = 1.4342368f-7)

``` julia
rmse(fit) = sqrt(mean(abs2, fitted(fit) .- df.f))
@printf("RMSE of the posterior mean against f: host %.4f, CPU backend %.4f\n",
    rmse(host), rmse(kacpu))
@printf("posterior mean of sigma: host %.4f, CPU backend %.4f (truth 1)\n",
    mean(sigma(host)), mean(sigma(kacpu)))
```

    RMSE of the posterior mean against f: host 0.3270, CPU backend 0.3270
    posterior mean of sigma: host 1.0154, CPU backend 1.0154 (truth 1)

Prediction sums over trees in tree order on every backend, so it gives
the host’s numbers exactly:

``` julia
Xnew = X[1:2000, :]
p_host = predict(kacpu, Xnew; draws = true)
p_gpu = gpu === nothing ? nothing : predict(kacpu, Xnew; draws = true, device = gpu)
p_gpu === nothing ? "skipped: no Metal device" : (size(p_host), p_host == p_gpu)
```

    ((200, 1, 2000), true)

## Where the GPU helps

A sweep updates the 200 trees one at a time. On the GPU each tree costs
one kernel launch and one wait for its sums, whatever the number of
rows, so there is a floor on the time of a sweep; the rows themselves
are cheap. On the host the time grows in proportion to the rows. The
time per sweep of the sampler at 10,000, 100,000 and 1,000,000 rows (the
rows of `data.csv` repeated 1, 10 and 100 times), after one sweep that
includes compilation and five more of warm-up, as the median of three
blocks:

``` julia
function sweep_time(X, y, device)
    s = FixedDepthSampler(X, y; ntrees = 200, max_depth = 5, float_type = Float32,
        device = device, seed = 1)
    sample!(s, 6)
    K = size(X, 1) <= 100_000 ? 20 : 5
    return median([(@elapsed sample!(s, K)) / K for _ in 1:3])
end
timings = DataFrame(n = Int[], host_s = Float64[], gpu_s = Union{Missing,Float64}[])
for r in (1, 10, 100)
    Xr, yr = repeat(X, r), repeat(y, r)
    push!(timings, (size(Xr, 1), sweep_time(Xr, yr, nothing),
        gpu === nothing ? missing : sweep_time(Xr, yr, gpu)))
end
timings.host_over_gpu = timings.host_s ./ timings.gpu_s
@printf("load average at the time: %.1f (12 CPU cores)\n", Sys.loadavg()[1])
timings
```

    load average at the time: 2.1 (12 CPU cores)

<div><div style = "float: left;"><span>3×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row |       n |     host_s |     gpu_s | host_over_gpu |
|----:|--------:|-----------:|----------:|--------------:|
|     |   Int64 |    Float64 |  Float64? |       Float64 |
|   1 |   10000 | 0.00584624 | 0.0279466 |      0.209193 |
|   2 |  100000 |  0.0439578 |  0.034105 |        1.2889 |
|   3 | 1000000 |   0.405456 | 0.0661845 |       6.12615 |

</div>

``` julia
p = plot(timings.n, timings.host_s; marker = :circle, label = "host (Float32)",
    xscale = :log10, yscale = :log10, xlabel = "rows", ylabel = "seconds per sweep",
    legend = :topleft, title = "Time per sweep, 200 trees of depth at most 5")
gpu === nothing || plot!(p, timings.n, timings.gpu_s; marker = :square, label = "Metal (Float32)")
p
```

![](15_gpu_sampling_files/figure-commonmark/cell-11-output-1.svg)

At 10,000 rows the host is faster: the GPU’s time is the floor of one
round trip per tree. At 100,000 rows the two are within a small factor
of each other, and at a million rows the GPU is clearly faster; how much
faster depends on the load at the time (compare the recorded benchmark
below). The repeated rows do not change the cost of a pass over the
rows; they make the posterior more concentrated than that of a million
independent rows would be, which only matters for the trees the chain
visits.

Prediction has no per-tree synchronization, so the GPU is faster for it
even at moderate sizes. The time of one call for the 200 draws at the
10,000 rows, after a first call that compiles:

``` julia
predict(kacpu, X; draws = true)
t_host = @elapsed predict(kacpu, X; draws = true)
if gpu === nothing
    @printf("host %.3f s; GPU skipped\n", t_host)
else
    predict(kacpu, X; draws = true, device = gpu)
    t_gpu = @elapsed predict(kacpu, X; draws = true, device = gpu)
    @printf("host %.3f s, GPU %.3f s\n", t_host, t_gpu)
end
```

    host 1.103 s, GPU 0.039 s

These are single runs on one machine, shared with other work when the
page was rendered (the load average printed above); they show the shape
of the trade-off, not a benchmark. The project’s recorded benchmark of
the same configuration (report `benchmark/reports/m9-gpu-2026-11-28.md`
of 2026-11-28, the same model on fresh Friedman data, Apple M3 Pro, one
Julia thread) measured a host sweep 8 times faster than the GPU at
10,000 rows, the two equal at 100,000, and the GPU 4.9 times faster at
1,000,000; prediction of 100 draws at 10,000 rows was 29 times faster on
the GPU. It also recorded that kernel compilation costs about a second,
once per process, and that moving the training data to the GPU takes a
few milliseconds even at a million rows.

## Notes

- Metal.jl supports `Float32` only; `float_type = Float64` with a Metal
  device raises an error rather than converting. The host loops and the
  KernelAbstractions CPU backend accept both.
- With a device the chains of `nchains` run one after another; with
  `device = nothing` and more than one Julia thread they run in
  parallel.
- Only Apple GPUs through Metal have been tested. Other
  KernelAbstractions backends may work but are untested.
- The Python companion fits the same model with bartz on the CPU (JAX
  has no Metal backend in the pinned environment); it is not a timing
  comparison of the two engines.
