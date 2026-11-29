# M9 GPU benchmark, 2026-11-28

Plan: `benchmark/workloads.json`, key `m9_gpu`. Commit `5c2e74673103ee01605721e4ac31e6754627f9e3`, Julia 1.13.4, Apple M3 Pro, GPU Apple M3 Pro, Metal.jl 1.12.1, KernelAbstractions 0.10.9.

| n | configuration | setup s | transfer s | first sweep s | compilation s | sweep s |
| ---: | :---- | ---: | ---: | ---: | ---: | ---: |
| 10000 | host_f64 | 0.375 | 0.000126 | 0.411 | 0.405 | 0.00599 |
| 10000 | host_f32 | 0.908 | 0.000138 | 0.307 | 0.301 | 0.00602 |
| 10000 | metal_f32 | 0.604 | 0.000987 | 0.956 | 0.906 | 0.0503 |
| 10000 | ka_cpu_f32 | 0.585 | 0.000263 | 1.61 | 1.6 | 0.0107 |
| 100000 | host_f64 | 0.0725 | 0.00134 | 0.062 | 0.00763 | 0.0544 |
| 100000 | host_f32 | 0.0675 | 0.000931 | 0.0772 | 0.0224 | 0.0548 |
| 100000 | metal_f32 | 0.0688 | 0.00201 | 0.0618 | 0.00836 | 0.0535 |
| 1000000 | host_f64 | 1.14 | 0.0326 | 0.627 | 0.0987 | 0.528 |
| 1000000 | host_f32 | 0.859 | 0.0115 | 0.609 | 0.0982 | 0.511 |
| 1000000 | metal_f32 | 0.866 | 0.0291 | 0.122 | 0.0179 | 0.105 |

Prediction of 100 draws at 10,000 rows (200 trees):

| configuration | transfer s | first call s | call s | equal to host |
| :---- | ---: | ---: | ---: | :---- |
| host_f32 | 0.0 | 0.609 | 0.574 | true |
| metal_f32 | 0.00484 | 0.106 | 0.0199 | true |
| ka_cpu_f32 | 0.0113 | 0.659 | 0.554 | true |
| host_f64 | 0.0 | 0.605 | 0.598 | true |
