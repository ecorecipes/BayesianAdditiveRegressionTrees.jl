Phase breakdown of the sweep at large n (benchmark/profile_large.jl), 2026-12-01T06:49:00.911Z
Julia 1.13.4, Apple M3 Pro, threads 1; load average at the end 5.4 4.64 3.89

| n | p | policy | load | ms/sweep (untimed) | restore | structure | leaves | sigma2 | split | check | mean leaves/tree |
| --: | --: | :-- | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| 100000 | 10 | native | 4.72 | 83.7 | 44.1% | 46.1% | 9.7% | 0.1% | 0.0% | 0.0% | 3.47 |
| 100000 | 10 | grid | 4.70 | 78.7 | 45.8% | 44.3% | 9.8% | 0.1% | 0.0% | 0.0% | 3.28 |
| 100000 | 50 | native | 4.95 | 93.9 | 37.4% | 55.0% | 7.5% | 0.1% | 0.0% | 0.0% | 2.31 |
| 1000000 | 10 | native | 5.52 | 786.7 | 45.3% | 44.2% | 10.5% | 0.1% | 0.0% | 0.0% | 3.98 |
| 1000000 | 10 | grid | 5.79 | 749.1 | 48.3% | 40.4% | 11.2% | 0.1% | 0.0% | 0.0% | 3.98 |

Share of flat-profile samples with each kernel on the stack:

| n | p | policy | samples | leaf statistics | stable partition (grow) | merge (prune) | legal-rule enumeration | has any legal rule | leaf draws + subtraction | noise variance |
| --: | --: | :-- | --: | --: | --: | --: | --: | --: | --: | --: |
| 100000 | 10 | native | 1082 | 67.7% | 3.9% | 13.6% | 6.1% | 0.0% | 8.6% | 0.1% |
| 100000 | 10 | grid | 1024 | 66.5% | 5.8% | 18.6% | 0.0% | 0.0% | 9.0% | 0.1% |
| 100000 | 50 | native | 1280 | 62.4% | 6.5% | 14.5% | 8.6% | 0.0% | 8.0% | 0.1% |
| 1000000 | 10 | native | 2860 | 67.6% | 3.5% | 10.9% | 6.3% | 0.0% | 11.6% | 0.2% |
| 1000000 | 10 | grid | 2658 | 71.4% | 4.3% | 11.8% | 0.0% | 0.0% | 12.5% | 0.1% |
