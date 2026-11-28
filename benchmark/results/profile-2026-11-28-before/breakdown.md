Phase breakdown of the sweep (benchmark/profile.jl), 2026-11-28T17:04:58.681Z
Julia 1.13.4, Apple M3 Pro, threads 1; load average 4.03 3.89 4.27

| Workload | Policy | ms/sweep (untimed) | restore | structure | leaves | sigma2 | split | check | mean leaves/tree | grow acc. | prune acc. |
| :-- | :-- | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| friedman1_n1000 | native | 2.140 | 25.0% | 71.3% | 3.6% | 0.0% | 0.0% | 0.1% | 2.48 | 0.276 | 0.308 |
| friedman1_n1000 | dbarts | 1.301 | 38.2% | 56.1% | 5.6% | 0.1% | 0.0% | 0.1% | 2.34 | 0.266 | 0.297 |
| friedman1_n10000 | native | 20.596 | 24.3% | 72.5% | 3.2% | 0.0% | 0.0% | 0.0% | 2.36 | 0.161 | 0.185 |
| friedman1_n10000 | dbarts | 12.698 | 39.3% | 55.5% | 5.1% | 0.1% | 0.0% | 0.1% | 2.39 | 0.155 | 0.177 |
| concrete_canonical | native | 1.399 | 30.5% | 64.7% | 4.7% | 0.0% | 0.0% | 0.1% | 2.79 | 0.272 | 0.287 |
| concrete_canonical | dbarts | 0.931 | 45.6% | 47.2% | 7.0% | 0.1% | 0.0% | 0.1% | 2.71 | 0.253 | 0.269 |
