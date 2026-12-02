# Within-chain threading, 30 November 2026

Time per sweep of the classic sampler with and without row_block (backlog gap 9) at n = 10,000 to 1,000,000 on 1, 2, 4 and 6 threads of one Apple M3 Pro shared with other work, with the load at each measurement and a digest of every final state.

*Copied on 1 December 2026 from the project's development notes, where it was written on the date in its title (decision 0020). The numbers and the text are as recorded; links to notes that are not in the repository were replaced by plain text or by repository paths. Commit identifiers in the text are those of the development history before `lab/` was removed from it on 1 December 2026; outside `lab/` the trees are identical: `31eb064` is public commit `b47bbca`.*

## What was run

`julia +1.13 --project=benchmark benchmark/row_threads.jl` at commit
`31eb064` (source tree clean), 30 November 2026, 23:43 to 23:52 local time.
Raw output with the full manifest and the `uptime` before and after every
worker process: `benchmark/results/row-threads-2026-11-30.md`.[^raw]

- Machine: Apple M3 Pro (6 performance and 6 efficiency cores), 18 GiB,
  macOS 27.2.1, Julia 1.13.4 (LLVM 20.1.8), OpenBLAS 0.3.30 with one BLAS
  thread. (The manifest's `threads_per_chain` and `concurrency_policy`
  entries are the benchmark kit's defaults and do not describe this run:
  here each worker process has `--threads=t`.)
- Shared with other agents' work: the one-minute load average was **3.8 to
  9.4** during the measurements (12 cores). No core pinning on macOS.
- Data: Friedman 1, `StableRNG(2026113001)`, x ~ U(0,1)^p, noise sd 1;
  200 trees, the default model (one configuration with the globally
  conditioned "grid" policy), seed 2026113002.
- Protocol: one worker process per (round, thread count), rounds in the
  order 1, 2, 4, 6 threads and then 6, 4, 2, 1; per configuration a warm-up
  (20 sweeps at n = 1e5, 6 at 1e6, 50 at 1e4, untimed) and then 5 timed
  calls of `sample!(s, 5)` (1e5), 4 of `sample!(s, 2)` (1e6) or 5 of
  `sample!(s, 20)` (1e4) per round. Reported: the median, minimum and
  maximum time per sweep over both rounds. Speedup is the median of the same
  configuration without the option on one thread divided by this median.
  Trees are small after these warm-ups (about 3 to 4 leaves per tree), as
  early in a chain at this size.
- `bart` with two chains: one call of `bart(...; nburn = 10, nsave = 10,
  nchains = 2)` per round, time divided by the 20 sweeps of each chain.

## Results

| configuration | row_block | 1 thread | 2 | 4 | 6 | speedup at 6 |
| :-- | --: | --: | --: | --: | --: | --: |
| n = 1e4, p = 10 | nothing | 9.5 | | | 9.4 | 1.01 |
| n = 1e4, p = 10 | 1,024 | 9.6 | | | 5.7 | 1.67 |
| n = 1e5, p = 10 | nothing | 84.4 | 84.8 | 85.0 | 85.3 | 0.99 |
| n = 1e5, p = 10 | 1,024 | 86.7 | 55.9 | 29.9 | 28.6 | 2.95 |
| n = 1e5, p = 10 | 4,096 | 85.2 | 54.0 | 31.1 | 31.2 | 2.70 |
| n = 1e5, p = 10 | 16,384 | 86.8 | 56.4 | 42.4 | 52.0 | 1.62 |
| n = 1e5, p = 10, grid | nothing | 78.0 | | | 77.8 | 1.00 |
| n = 1e5, p = 10, grid | 4,096 | 78.6 | | | 28.3 | 2.76 |
| n = 1e5, p = 50 | nothing | 99.7 | | | 97.8 | 1.02 |
| n = 1e5, p = 50 | 4,096 | 100.0 | | | 35.8 | 2.78 |
| n = 1e6, p = 10 | nothing | 833.4 | 836.1 | 836.0 | 849.8 | 0.98 |
| n = 1e6, p = 10 | 4,096 | 838.6 | 531.8 | 272.8 | 229.6 | 3.63 |
| n = 1e6, p = 10 | 16,384 | 841.5 | 508.1 | 272.8 | 233.2 | 3.57 |
| `bart`, 2 chains, n = 1e5 | nothing | 244.3 | | | 144.8 | 1.69 |
| `bart`, 2 chains, n = 1e5 | 4,096 | 210.4 | | | 68.3 | 3.58 |

Milliseconds per sweep, medians. Ranges and load per row are in the raw
output; the widest range is n = 1e5, p = 50 at 6 threads (33.3 to 85.4 ms,
one slow call).

**Bit identity.** In every configuration the digest of the final state
(residual, noise variance, every leaf value; for `bart` the noise draws) is
the same for every thread count in both rounds, and the same with the
option as without it. On these data the blocked leaf statistics rounded to
the serial ones in every case; that is observed here, not guaranteed (the
design note gives inputs where they differ).

## What the numbers support

- With the option and 4 to 6 threads, a sweep at n = 100,000 took about a
  third of the serial time (2.7 to 3.0 times faster with blocks of 1,024
  or 4,096 rows), and at n = 1,000,000 a bit over a quarter (3.6 times
  faster), on this machine under load 4 to 9. At n = 10,000 it was 1.7
  times faster with blocks of 1,024.
- Blocks of 16,384 rows were slower at n = 100,000 (too few blocks per node
  to share among six tasks).
- Going from 4 to 6 threads gained little at n = 100,000. The machine was
  shared and has only 6 performance cores, so this run cannot separate the
  scaling limit from contention.
- The option costs nothing measurable on one thread (0.97 to 1.00).
- Two chains of `bart` on 6 threads: 1.69 times faster than serial from
  chain-level parallelism alone, 3.58 with the option (each chain gets 3
  tasks). The one-thread `bart` rows differ by 16% between the two settings,
  from single calls under changing load; the sampler rows, with repeated
  calls, show no one-thread difference.
- Not measured: efficiency per effective sample (the chain is the same, so
  ESS per draw is unchanged), long chains with large trees, Linux or x86,
  and the cost to other processes of the spinning workers.

[^raw]: Raw output of benchmark/row_threads.jl with manifest and load log: [`benchmark/results/row-threads-2026-11-30.md`](../results/row-threads-2026-11-30.md).
[^profile]: Large-n profile before the change: [`benchmark/results/profile-large-2026-11-30-before/breakdown.md`](../results/profile-large-2026-11-30-before/breakdown.md).
[^design]: Design note on within-chain threading, in the project's development notes (not in the repository); the docs page `docs/src/threading.md` describes the option.
