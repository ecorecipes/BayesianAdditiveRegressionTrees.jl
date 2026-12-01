# Split-prior cost, 2026-11-30 23:54Z

Commit 5d5723f (src/ modified); Julia 1.13.4; Apple M3 Pro, 12 logical CPUs, 18.0 GiB; Darwin arm64-apple-darwin27.2.0; Julia threads 1

## Sampler sweeps (n = 1,000, 200 trees, 5 relevant predictors)

| p | prior | ms/sweep (median) | ms/sweep (min) | bytes/sweep | split-update ratio ms | internal nodes | load before | load after |
| ---: | :---- | ---: | ---: | ---: | ---: | ---: | :---- | :---- |
| 10 | uniform | 0.997 | 0.968 | 0 | 0.000 | 286 | 10.87 7.28 6.67 | 10.32 7.23 6.65 |
| 10 | Dirichlet | 2.441 | 2.376 | 0 | 1.453 | 291 | 10.32 7.23 6.65 | 10.32 7.23 6.65 |
| 100 | uniform | 1.203 | 1.117 | 0 | 0.000 | 266 | 10.32 7.23 6.65 | 10.32 7.23 6.65 |
| 100 | Dirichlet | 16.298 | 15.397 | 0 | 15.891 | 282 | 10.32 7.23 6.65 | 9.72 7.23 6.67 |
| 500 | uniform | 1.186 | 1.167 | 0 | 0.000 | 256 | 9.72 7.23 6.67 | 9.72 7.23 6.67 |
| 500 | Dirichlet | 76.766 | 75.014 | 0 | 74.901 | 287 | 9.72 7.23 6.67 | 8.28 7.40 6.78 |

## Vignette 05 data (n = 500, p = 100), one chain of 400 sweeps

| prior | seconds (median of 5) | seconds (min) | load before | load after |
| :---- | ---: | ---: | :---- | :---- |
| uniform | 0.312 | 0.306 | 8.28 7.40 6.78 | 8.65 7.49 6.81 |
| Dirichlet | 3.492 | 3.396 | 8.65 7.49 6.81 | 9.12 7.67 6.89 |
