# Compatibility Mode: the StochTree 0.4.5 profile

The one reference profile, `Compat.StochTree(v"0.4.5")`, and the functions
it is run with, for Gaussian BART by MCMC; grow-from-root, random effects and
the variance forest are on
[the next page](compat_stochtree_models.md). Its scope and divergence register are described on
[Compatibility Mode](compat.md).

```@autodocs
Modules = [BayesianAdditiveRegressionTrees.Compat]
Pages = ["stochtree/profile.jl", "stochtree/transforms.jl", "stochtree/structures.jl", "stochtree/kernels.jl", "stochtree/leaf_models.jl", "stochtree/moves.jl", "stochtree/sampler.jl"]
```
