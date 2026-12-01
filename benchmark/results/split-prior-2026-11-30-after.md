# Split-prior cost, 2026-11-30 23:53Z

Commit 5d5723f; Julia 1.13.4; Apple M3 Pro, 12 logical CPUs, 18.0 GiB; Darwin arm64-apple-darwin27.2.0; Julia threads 1

## Sampler sweeps (n = 1,000, 200 trees, 5 relevant predictors)

| p | prior | ms/sweep (median) | ms/sweep (min) | bytes/sweep | split-update ratio ms | internal nodes | load before | load after |
| ---: | :---- | ---: | ---: | ---: | ---: | ---: | :---- | :---- |
| 10 | uniform | 1.052 | 1.011 | 0 | 0.000 | 286 | 9.29 6.64 6.43 | 9.82 6.80 6.49 |
| 10 | Dirichlet | 1.058 | 1.050 | 0 | 0.031 | 291 | 9.82 6.80 6.49 | 9.82 6.80 6.49 |
| 100 | uniform | 1.077 | 1.055 | 0 | 0.000 | 266 | 9.82 6.80 6.49 | 9.82 6.80 6.49 |
| 100 | Dirichlet | 1.310 | 1.304 | 0 | 0.171 | 282 | 9.82 6.80 6.49 | 9.82 6.80 6.49 |
| 500 | uniform | 1.213 | 1.195 | 0 | 0.000 | 256 | 9.82 6.80 6.49 | 9.82 6.80 6.49 |
| 500 | Dirichlet | 2.462 | 2.359 | 0 | 0.822 | 287 | 9.82 6.80 6.49 | 9.76 6.83 6.50 |

## Vignette 05 data (n = 500, p = 100), one chain of 400 sweeps

| prior | seconds (median of 5) | seconds (min) | load before | load after |
| :---- | ---: | ---: | :---- | :---- |
| uniform | 0.321 | 0.289 | 9.76 6.83 6.50 | 9.76 6.83 6.50 |
| Dirichlet | 0.395 | 0.388 | 9.76 6.83 6.50 | 9.86 6.90 6.53 |
