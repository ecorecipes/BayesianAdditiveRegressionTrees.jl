# Threads Within a Chain

With more than one Julia thread, [`bart`](@ref) runs its chains in
parallel. One chain's sweep is serial unless it is given `row_block`: then
the row work of each tree's update is shared among the threads. This pays
only on large data sets, where a node of a tree holds many thousands of
rows.

```jldoctest threads
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.0:0.01:3.99), 400, 1); y = sin.(3 .* vec(X));

julia> a = bart(X, y; ntrees = 10, nburn = 20, nsave = 20, seed = 1, row_block = 64);

julia> b = bart(X, y; ntrees = 10, nburn = 20, nsave = 20, seed = 1, row_block = 64);

julia> a == b, a.transition.row_block
(true, 64)
```

Start Julia with several threads (`julia --threads=6`, or
`JULIA_NUM_THREADS=6`) for the option to do anything; with one thread the
sweep runs on one task and gives the same draws.

## What is shared, and what it changes

A sweep updates the trees one after another; that order is part of the
algorithm and stays sequential. Inside one tree's update most of the time
goes into passes over the rows of a node: the leaf statistics after the
tree's fit is added back to the residual, the partition of a node's rows by
a proposed split, the merge of two leaves' rows when a split is removed,
the range of the proposed variable over the node's rows and the
subtraction of the new fit. With `row_block = B` each of these passes is cut
into blocks of `B` consecutive rows of the node, and the blocks are shared
among the chain's threads.

The partition, the merge, the range and the subtraction give exactly the
results of the serial code. The leaf statistics of a node of more than `B`
rows are summed block by block, and the block sums are added in block
order. The draws therefore depend on `B` but not on the number of threads:
a seed reproduces a run with the same `B` on any machine with any number of
threads. Because the sums are compensated, the blocked and serial sums
usually round to the same number, but not always, so a run with `row_block`
is recorded as a different transition: `fit.transition.row_block` and
[`transition_fingerprint`](@ref) state it. With `B` at least the number of
rows no node is cut and the run is the run without the option.

The leaf values and the tree moves are drawn by the chain's own task in the
same order as without the option. The grow-from-root sweeps of `ngfr` are
not threaded.

## Measured speedups

On one Apple M3 Pro (6 performance and 6 efficiency cores) shared with other
work (load average 4 to 9), Friedman 1 with 200 trees, the time per sweep
was:

| rows | `row_block` | 1 thread | 6 threads |
| ---: | ---: | ---: | ---: |
| 10,000 | 1,024 | 9.6 ms | 5.7 ms |
| 100,000 | 1,024 | 86.7 ms | 28.6 ms |
| 100,000 | 4,096 | 85.2 ms | 31.2 ms |
| 1,000,000 | 4,096 | 838.6 ms | 229.6 ms |

Without the option a sweep took 9.5, 84.4 and 833.4 ms. Blocks of 16,384
rows were slower at 100,000 rows. Other machines, other loads and long
chains with large trees will differ. These figures are from the
within-chain threading benchmark report of 2026-11-30
(`benchmark/reports/row-threads-2026-11-30.md`), which gives the protocol,
the manifest and the other configurations measured.

## Choosing the block and the threads

Each chain of `bart` uses `fld(nthreads, nchains)` threads for its rows, so
with as many chains as threads the option changes nothing but the
arithmetic. While a chain samples, its helper tasks wait for work by
spinning, so they keep their cores busy for the whole run; on a machine
shared with other work, fewer threads may be faster.

The option is available in [`bart`](@ref) and [`BARTSampler`](@ref); the
models built on the sampler (heteroskedastic, survival and the rest) do not
take it. [`resume`](@ref) continues a run with its parent's block.
