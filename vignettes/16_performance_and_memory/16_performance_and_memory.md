# Performance and memory
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [Retention policies](#retention-policies)
- [Float32](#float32)
- [Where the time goes](#where-the-time-goes)
- [Threads and chains](#threads-and-chains)
- [The recorded benchmark](#the-recorded-benchmark)
- [Notes](#notes)

## Overview

This vignette shows the settings that change how much time and memory a
fit takes without changing the model: what is kept of each draw (the
retention policy), the floating-point type, and running chains on
several threads. It measures each on the machine that rendered it, with
problems small enough to render in a few minutes, and then summarizes
the repository’s recorded benchmark against other engines. Every number
below is a single measurement on one machine; none is a benchmark. The
setup cell prints the machine and its load average (over 1, 5 and 15
minutes) when the page was rendered; a load above the number of cores
means that other work competed for the processors and that the times
below are longer than on an idle machine.

## Setup

``` julia
using BayesianAdditiveRegressionTrees
using CSV
using DataFrames
using Plots
using Printf
using Statistics

(cpu = Sys.cpu_info()[1].model, cores = Sys.CPU_THREADS,
    memory_GiB = round(Sys.total_memory() / 2^30; digits = 1),
    julia = VERSION, threads = Threads.nthreads(),
    load_average = round.(Sys.loadavg(); digits = 1))
```

    (cpu = "Apple M5 Max", cores = 18, memory_GiB = 128.0, julia = v"1.13.4", threads = 1, load_average = [13.1, 11.3, 8.4])

## Data

Friedman’s test function on ten independent uniform predictors, of which
the first five matter, with unit Gaussian noise and 2,000 rows:

$$
f(x) = 10 \sin(\pi x_1 x_2) + 20 (x_3 - 0.5)^2 + 10 x_4 + 5 x_5, \qquad
y = f(x) + \varepsilon, \quad \varepsilon \sim \mathcal{N}(0, 1).
$$

``` julia
df = CSV.read("data.csv", DataFrame)
names_x = ["x$j" for j in 1:10]
X = Matrix(df[:, names_x]); y = df.y
size(X)
```

    (2000, 10)

## Retention policies

`retain` says what a fit keeps of each saved draw. `:trees` (the
default) keeps every tree in a compact form and can predict at new
points; `:fitted` keeps the draws of the regression function at the
training rows; `:probes` keeps them at a few fixed points; `:summary`
keeps none of these. Every fit keeps the draws of the noise standard
deviation, the posterior mean and standard deviation at the training
rows, the split counts and the tree sizes.

The same run (200 trees, 500 burn-in sweeps, 1000 saved draws, one
chain) under each policy, after a short run of each that compiles the
code. Time is the wall time of the call; size is `Base.summarysize` of
the fit, the memory the fit object holds after the run, not the peak of
the process:

``` julia
probes = X[1:5, :]
policies = [:trees, :fitted, (:trees, :fitted), :probes, :summary]
fit_with(policy; nburn = 500, nsave = 1000) = bart(X, y; nburn, nsave, seed = 16,
    retain = policy, probes = policy == :probes ? probes : nothing)
foreach(p -> fit_with(p; nburn = 5, nsave = 5), policies)
fits = Dict{Any,BARTFit}()
retention = DataFrame(policy = String[], seconds = Float64[], MiB = Float64[])
for p in policies
    seconds = @elapsed fits[p] = fit_with(p)
    push!(retention, (string(p), seconds, Base.summarysize(fits[p]) / 2^20))
end
retention.seconds = round.(retention.seconds; digits = 2)
retention.MiB = round.(retention.MiB; digits = 2)
retention
```

<div><div style = "float: left;"><span>5×3 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | policy            | seconds |     MiB |
|----:|:------------------|--------:|--------:|
|     | String            | Float64 | Float64 |
|   1 | trees             |    3.57 |   16.04 |
|   2 | fitted            |    3.58 |   15.72 |
|   3 | (:trees, :fitted) |     3.0 |   31.29 |
|   4 | probes            |    3.12 |     0.5 |
|   5 | summary           |    2.86 |    0.46 |

</div>

The policy changes what is stored, not the chain: the draws of `sigma`
and the posterior mean at the training rows are identical under every
policy.

``` julia
(same_sigma = all(sigma(fits[p]) == sigma(fits[:trees]) for p in policies),
    same_fitted_mean = all(fits[p].fitted_mean == fits[:trees].fitted_mean for p in policies))
```

    (same_sigma = true, same_fitted_mean = true)

The trees take most of the memory of a default fit, and the draws at the
training rows grow with the number of rows times the number of draws;
with `:probes` or `:summary` the fit holds well under a mebibyte here. A
fit without trees cannot predict at new points, and says so:

``` julia
try
    predict(fits[:summary], probes)
catch err
    sprint(showerror, err)
end
```

    "ArgumentError: prediction at new points needs retained trees, but this fit retained (:summary,); refit with retain = :trees (or a tuple that contains :trees)"

## Float32

`float_type = Float32` stores the data, residuals and draws in single
precision. The same run in both types:

``` julia
bart(X, y; nburn = 5, nsave = 5, seed = 16, float_type = Float32)
t32 = @elapsed fit32 = bart(X, y; nburn = 500, nsave = 1000, seed = 16, float_type = Float32)
t64 = @elapsed fit64 = bart(X, y; nburn = 500, nsave = 1000, seed = 16)
rmse(fit) = sqrt(mean(abs2, fitted(fit) .- df.f))
DataFrame(float_type = ["Float32", "Float64"], seconds = round.([t32, t64]; digits = 2),
    MiB = round.(Base.summarysize.([fit32, fit64]) ./ 2^20; digits = 2),
    rmse_against_f = round.(rmse.([fit32, fit64]); digits = 4),
    mean_sigma = round.(Float64.(mean.(sigma.([fit32, fit64]))); digits = 4))
```

<div><div style = "float: left;"><span>2×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | float_type | seconds |     MiB | rmse_against_f | mean_sigma |
|----:|:-----------|--------:|--------:|---------------:|-----------:|
|     | String     | Float64 | Float64 |        Float64 |    Float64 |
|   1 | Float32    |    4.04 |   13.06 |         0.4804 |      0.954 |
|   2 | Float64    |    2.74 |   16.04 |         0.4654 |     0.9496 |

</div>

The single-precision fit holds somewhat less memory: the compact trees
store their predictor and cutpoint indices as integers whatever the
type, so only the leaf values and the per-draw values shrink. It was not
faster here. The two fits are different chains (the arithmetic differs),
and their errors against $f$ differ by about what two chains of the same
model differ by.

## Where the time goes

A sweep visits every tree, and each visit works on the rows of the node
it changes, so the time of a sweep grows with the number of trees and
with the number of rows. Time per sweep of 500 sweeps with
`retain = :summary`, first for subsets of the rows with 200 trees, then
for numbers of trees with all 2,000 rows:

``` julia
per_sweep(Xs, ys; ntrees = 200) =
    1000 * (@elapsed bart(Xs, ys; ntrees, nburn = 0, nsave = 500, seed = 1,
        retain = :summary)) / 500
rows = [250, 500, 1000, 2000]
by_rows = [per_sweep(X[1:n, :], y[1:n]) for n in rows]
trees = [50, 100, 200, 400]
by_trees = [per_sweep(X, y; ntrees = m) for m in trees]
p1 = plot(rows, by_rows; marker = :circle, label = nothing, xlabel = "rows",
    ylabel = "ms per sweep", title = "200 trees")
p2 = plot(trees, by_trees; marker = :circle, label = nothing, xlabel = "trees",
    ylabel = "ms per sweep", title = "2,000 rows")
plot(p1, p2; layout = (1, 2), size = (800, 320))
```

![](16_performance_and_memory_files/figure-commonmark/cell-8-output-1.svg)

Both grow about linearly over most of these ranges.

## Threads and chains

`nchains` runs independent chains. With more than one Julia thread they
run in parallel, and the result does not depend on the number of
threads: each chain has its own random stream, derived from the seed and
the chain number. Julia’s number of threads is fixed when it starts, so
the same script runs in a fresh process with 1 and with 4 threads; it
prints the wall time of four chains (after a short compiling run) and a
hash of the draws of `sigma`:

``` julia
script = """
using BayesianAdditiveRegressionTrees, CSV, DataFrames
df = CSV.read("data.csv", DataFrame)
X = Matrix(df[:, ["x\$j" for j in 1:10]]); y = df.y
bart(X, y; nburn = 5, nsave = 5, nchains = 4, seed = 1, retain = :summary)
t = @elapsed fit = bart(X, y; nburn = 500, nsave = 1000, nchains = 4, seed = 16,
    retain = :summary)
print(Threads.nthreads(), " ", t, " ", repr(hash(sigma(fit))))
"""
julia = `$(Base.julia_cmd()) --project=$(Base.active_project())`
threads = DataFrame(threads = Int[], seconds = Float64[], hash_of_sigma = String[])
for k in (1, 4)
    n, t, h = split(read(`$julia --threads=$k -e $script`, String))
    push!(threads, (parse(Int, n), round(parse(Float64, t); digits = 2), h))
end
threads
```

<div><div style = "float: left;"><span>2×3 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | threads | seconds | hash_of_sigma      |
|----:|--------:|--------:|:-------------------|
|     |   Int64 | Float64 | String             |
|   1 |       1 |   10.98 | 0x9ee41b674094dfd6 |
|   2 |       4 |    3.01 | 0x9ee41b674094dfd6 |

</div>

The draws are the same; the four-thread run took less time. By default
each chain runs on one thread; for large datasets where tree nodes hold
many thousands of rows, passing `row_block = B` shares each tree’s row
passes across threads in blocks of `B` rows while remaining
deterministic for a given `B` regardless of thread count — see [Threads
Within a Chain](../../docs/src/threading.md).

## The recorded benchmark

The project’s M6 benchmark report of 2026-11-28
(`benchmark/reports/m6-2026-11-28.md`) compared the package with dbarts
and StochTree on Friedman data with 1,000 and 10,000 rows and on the
Concrete data, four chains per run, on an Apple M3 Pro with one thread
per engine. Its conclusions, which this vignette does not re-measure:

- On the matched model (the package under the policy that reproduces
  dbarts’ target, and dbarts restricted to grow and prune moves), the
  package’s sampling took 1.9 to 2.0 times as long as dbarts’ at 1,000
  rows and on Concrete, and 1.6 times as long at 10,000 rows, with
  effective sample sizes per draw of about the same size. **dbarts was
  faster.**
- No engine passed the report’s convergence gates (R-hat at most 1.01,
  bulk and tail ESS at least 400) in any run, so its ESS-per-second
  figures describe unconverged runs.
- Peak memory was not compared like for like, because each engine kept
  its own default outputs. The package’s process peaked at 0.64 to 0.79
  GB, about 0.39 GB of which is the Julia runtime.

## Notes

- The fixed-depth model (`bart_fixed_depth`) has a different cost
  profile and can run on a GPU; vignette 15 measures it.
- Timings in a rendered notebook include whatever else the machine was
  doing. Repeat a measurement before relying on it.
- There is no companion: this vignette is about the package’s own
  settings, and the comparison with other engines is the recorded
  benchmark above.
