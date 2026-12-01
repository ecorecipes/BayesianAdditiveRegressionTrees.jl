# Within-chain threading: time per sweep (benchmark/row_threads.jl)

Started 2026-12-01T07:43Z, finished 2026-12-01T07:52Z.

## Manifest

- blas_threads: 1
- blas_vendor: libopenblas64_.0.3.30.dylib
- compiler: Julia 1.13.4, LLVM 20.1.8
- concurrency_policy: one worker process per record; chains run one after another on one Julia thread; one BLAS thread
- cpu_model: Apple M3 Pro
- device_kind: cpu
- devices: Any[]
- logical_cores: 12
- os: Darwin 27.2.0 aarch64
- physical_cores: 12
- precision: float64
- processes: 1
- ram_bytes: 19327352832
- threads_per_chain: 1
- R: Rscript (R) version 4.6.0 (2026-04-24)
- blas_threads: 1
- cpu_efficiency_cores: 6
- cpu_performance_cores: 6
- hostname_recorded: false
- julia: 1.13.4
- macos_product_version: 27.2.1
- package_commit: 31eb064b39d563f9ecfac61d109192690ed7aba9
- package_src_dirty: false
- package_src_tree_sha256: a0c4d74d932b9fc0a1a1266c854fcf17d856ac7985d1c5a1bd2e1fec84ce8c40
- package_version: 0.1.0-DEV

## Load (`uptime`) around each worker process

    round 1, 1 threads: start 23:43  up 15:44, 4 users, load averages: 8.86 12.88 11.23
    round 1, 1 threads: end   23:45  up 15:46, 4 users, load averages: 7.56 11.17 10.74
    round 1, 2 threads: start 23:45  up 15:46, 4 users, load averages: 7.56 11.17 10.74
    round 1, 2 threads: end   23:46  up 15:46, 4 users, load averages: 8.62 10.88 10.66
    round 1, 4 threads: start 23:46  up 15:46, 4 users, load averages: 8.62 10.88 10.66
    round 1, 4 threads: end   23:47  up 15:47, 4 users, load averages: 7.89 10.38 10.48
    round 1, 6 threads: start 23:47  up 15:47, 4 users, load averages: 7.89 10.38 10.48
    round 1, 6 threads: end   23:48  up 15:48, 4 users, load averages: 8.78 10.23 10.43
    round 2, 6 threads: start 23:48  up 15:48, 4 users, load averages: 8.78 10.23 10.43
    round 2, 6 threads: end   23:49  up 15:49, 4 users, load averages: 6.77 9.27 10.04
    round 2, 4 threads: start 23:49  up 15:49, 4 users, load averages: 6.77 9.27 10.04
    round 2, 4 threads: end   23:49  up 15:50, 4 users, load averages: 6.08 8.75 9.82
    round 2, 2 threads: start 23:49  up 15:50, 4 users, load averages: 6.08 8.75 9.82
    round 2, 2 threads: end   23:50  up 15:51, 4 users, load averages: 4.85 8.00 9.48
    round 2, 1 threads: start 23:50  up 15:51, 4 users, load averages: 5.66 8.12 9.51
    round 2, 1 threads: end   23:52  up 15:53, 4 users, load averages: 4.10 6.86 8.87

## Time per sweep

Median, minimum and maximum over all timed calls of both rounds; speedup = median of the same configuration without the option on one thread / this median. Load: range of the one-minute load average before and after the timed calls. Digest: the final state, one per round.

| configuration | row_block | threads | ms/sweep median | min | max | speedup | load | digests |
| :-- | --: | --: | --: | --: | --: | --: | :-- | :-- |
| n=1e4 p=10 | nothing | 1 | 9.5 | 9.4 | 9.7 | 1.00 | 5.7-8.9 | 8e0eeb07e39535f8 |
| n=1e4 p=10 | nothing | 6 | 9.4 | 9.3 | 9.5 | 1.01 | 7.9-8.6 | 8e0eeb07e39535f8 |
| n=1e4 p=10 | 1024 | 1 | 9.6 | 9.5 | 9.7 | 0.99 | 5.7-8.9 | 8e0eeb07e39535f8 |
| n=1e4 p=10 | 1024 | 6 | 5.7 | 5.3 | 5.9 | 1.67 | 7.9-8.6 | 8e0eeb07e39535f8 |
| n=1e5 p=10 | nothing | 1 | 84.4 | 83.7 | 86.8 | 1.00 | 5.3-8.6 | 16e6b1059bd58f4a |
| n=1e5 p=10 | nothing | 2 | 84.8 | 84.1 | 86.9 | 0.99 | 5.9-8.3 | 16e6b1059bd58f4a |
| n=1e5 p=10 | nothing | 4 | 85.0 | 83.2 | 87.0 | 0.99 | 6.5-8.7 | 16e6b1059bd58f4a |
| n=1e5 p=10 | nothing | 6 | 85.3 | 83.8 | 99.9 | 0.99 | 7.8-8.1 | 16e6b1059bd58f4a |
| n=1e5 p=10 | 1024 | 1 | 86.7 | 84.7 | 92.4 | 0.97 | 5.3-8.3 | 16e6b1059bd58f4a |
| n=1e5 p=10 | 1024 | 2 | 55.9 | 54.5 | 58.0 | 1.51 | 5.8-8.2 | 16e6b1059bd58f4a |
| n=1e5 p=10 | 1024 | 4 | 29.9 | 29.5 | 33.5 | 2.82 | 6.5-8.6 | 16e6b1059bd58f4a |
| n=1e5 p=10 | 1024 | 6 | 28.6 | 28.1 | 31.4 | 2.95 | 7.8-8.1 | 16e6b1059bd58f4a |
| n=1e5 p=10 | 4096 | 1 | 85.2 | 84.4 | 87.5 | 0.99 | 5.1-8.0 | 16e6b1059bd58f4a |
| n=1e5 p=10 | 4096 | 2 | 54.0 | 53.1 | 55.9 | 1.56 | 5.7-8.3 | 16e6b1059bd58f4a |
| n=1e5 p=10 | 4096 | 4 | 31.1 | 29.7 | 33.7 | 2.71 | 6.5-8.6 | 16e6b1059bd58f4a |
| n=1e5 p=10 | 4096 | 6 | 31.2 | 29.1 | 33.5 | 2.70 | 7.7-7.8 | 16e6b1059bd58f4a |
| n=1e5 p=10 | 16384 | 1 | 86.8 | 84.4 | 107.2 | 0.97 | 4.9-7.8 | 16e6b1059bd58f4a |
| n=1e5 p=10 | 16384 | 2 | 56.4 | 56.0 | 57.9 | 1.50 | 5.7-8.3 | 16e6b1059bd58f4a |
| n=1e5 p=10 | 16384 | 4 | 42.4 | 40.5 | 44.6 | 1.99 | 6.5-8.6 | 16e6b1059bd58f4a |
| n=1e5 p=10 | 16384 | 6 | 52.0 | 43.2 | 56.1 | 1.62 | 7.7-9.0 | 16e6b1059bd58f4a |
| n=1e5 p=10 grid | nothing | 1 | 78.0 | 76.7 | 79.2 | 1.00 | 4.8-7.7 | 04202efa417bd85c |
| n=1e5 p=10 grid | nothing | 6 | 77.8 | 74.9 | 80.8 | 1.00 | 7.3-9.0 | 04202efa417bd85c |
| n=1e5 p=10 grid | 4096 | 1 | 78.6 | 77.3 | 79.9 | 0.99 | 4.8-7.5 | 04202efa417bd85c |
| n=1e5 p=10 grid | 4096 | 6 | 28.3 | 25.4 | 31.0 | 2.76 | 7.3-8.7 | 04202efa417bd85c |
| n=1e5 p=50 | nothing | 1 | 99.7 | 97.4 | 109.7 | 1.00 | 4.6-7.3 | a7e0b755b5e4a209 |
| n=1e5 p=50 | nothing | 6 | 97.8 | 95.5 | 100.4 | 1.02 | 6.7-8.4 | a7e0b755b5e4a209 |
| n=1e5 p=50 | 4096 | 1 | 100.0 | 98.3 | 101.4 | 1.00 | 4.5-7.4 | a7e0b755b5e4a209 |
| n=1e5 p=50 | 4096 | 6 | 35.8 | 33.3 | 85.4 | 2.78 | 6.7-8.8 | a7e0b755b5e4a209 |
| n=1e6 p=10 | nothing | 1 | 833.4 | 788.4 | 903.5 | 1.00 | 4.2-7.2 | 8d2f374e3129a0ea |
| n=1e6 p=10 | nothing | 2 | 836.1 | 790.3 | 918.7 | 1.00 | 5.2-8.1 | 8d2f374e3129a0ea |
| n=1e6 p=10 | nothing | 4 | 836.0 | 790.2 | 904.0 | 1.00 | 5.8-8.4 | 8d2f374e3129a0ea |
| n=1e6 p=10 | nothing | 6 | 849.8 | 791.5 | 902.8 | 0.98 | 6.2-9.4 | 8d2f374e3129a0ea |
| n=1e6 p=10 | 4096 | 1 | 838.6 | 800.4 | 910.2 | 0.99 | 3.9-7.5 | 8d2f374e3129a0ea |
| n=1e6 p=10 | 4096 | 2 | 531.8 | 478.2 | 602.6 | 1.57 | 4.9-8.7 | 8d2f374e3129a0ea |
| n=1e6 p=10 | 4096 | 4 | 272.8 | 246.9 | 350.1 | 3.06 | 5.9-8.0 | 8d2f374e3129a0ea |
| n=1e6 p=10 | 4096 | 6 | 229.6 | 204.8 | 297.6 | 3.63 | 6.3-9.3 | 8d2f374e3129a0ea |
| n=1e6 p=10 | 16384 | 1 | 841.5 | 799.9 | 908.9 | 0.99 | 3.8-7.4 | 8d2f374e3129a0ea |
| n=1e6 p=10 | 16384 | 2 | 508.1 | 480.8 | 551.6 | 1.64 | 4.9-8.8 | 8d2f374e3129a0ea |
| n=1e6 p=10 | 16384 | 4 | 272.8 | 250.2 | 373.7 | 3.06 | 6.1-7.9 | 8d2f374e3129a0ea |
| n=1e6 p=10 | 16384 | 6 | 233.2 | 217.3 | 384.5 | 3.57 | 6.5-9.3 | 8d2f374e3129a0ea |
| bart n=1e5 p=10 2 chains | nothing | 1 | 244.3 | 243.4 | 245.1 | 1.00 | 3.9-7.4 | 03c9395b5ac47656 |
| bart n=1e5 p=10 2 chains | nothing | 6 | 144.8 | 144.1 | 145.5 | 1.69 | 6.8-9.3 | 03c9395b5ac47656 |
| bart n=1e5 p=10 2 chains | 4096 | 1 | 210.4 | 209.9 | 210.8 | 1.16 | 4.1-7.6 | 03c9395b5ac47656 |
| bart n=1e5 p=10 2 chains | 4096 | 6 | 68.3 | 67.3 | 69.3 | 3.58 | 6.8-8.8 | 03c9395b5ac47656 |
