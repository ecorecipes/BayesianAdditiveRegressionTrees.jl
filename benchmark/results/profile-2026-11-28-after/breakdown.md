Phase breakdown of the sweep (benchmark/profile.jl), 2026-11-28T17:39:43.113Z
Julia 1.13.4, Apple M3 Pro, threads 1; load average 1.9 2.45 2.69

| Workload | Policy | ms/sweep (untimed) | restore | structure | leaves | sigma2 | split | check | mean leaves/tree | grow acc. | prune acc. |
| :-- | :-- | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| friedman1_n1000 | native | 0.955 | 40.8% | 51.3% | 7.8% | 0.1% | 0.0% | 0.1% | 2.48 | 0.276 | 0.308 |
| friedman1_n1000 | dbarts | 0.845 | 43.0% | 48.3% | 8.5% | 0.1% | 0.0% | 0.1% | 2.34 | 0.266 | 0.297 |
| friedman1_n10000 | native | 8.949 | 38.5% | 54.4% | 6.9% | 0.1% | 0.0% | 0.1% | 2.36 | 0.161 | 0.185 |
| friedman1_n10000 | dbarts | 8.376 | 42.1% | 50.2% | 7.5% | 0.1% | 0.0% | 0.1% | 2.39 | 0.155 | 0.177 |
| concrete_canonical | native | 0.758 | 42.3% | 49.2% | 8.3% | 0.1% | 0.0% | 0.1% | 2.79 | 0.272 | 0.287 |
| concrete_canonical | dbarts | 0.705 | 47.8% | 42.8% | 9.2% | 0.1% | 0.0% | 0.1% | 2.71 | 0.253 | 0.269 |
