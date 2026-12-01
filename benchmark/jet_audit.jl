# Type-stability audit of the sweep and of prediction with JET (milestone M6).
#
#     julia +1.13 -e 'using Pkg; Pkg.activate(; temp = true); Pkg.develop(path = "."); Pkg.add("JET")' \
#         -i benchmark/jet_audit.jl
#
# or any environment with the package and JET. JET is not a dependency of the
# package or of its tests: JET's releases follow Julia's minor versions, and
# a test dependency that cannot be resolved on a new Julia release would stop
# the whole test suite there. The suite instead checks the two consequences
# that matter for speed: the inferred return type of a sweep is concrete and
# a sweep allocates nothing (test/test_performance_kernels.jl). The output of
# this script at M6 is recorded in lab/wiki/milestones/m6-performance.md.
#
# `@report_opt` reports runtime dispatch and captured variables in code of
# this package reached from the call; error paths (string building in a
# `throw`) are reported too and are harmless.

using JET, BayesianAdditiveRegressionTrees, Random
const BART = BayesianAdditiveRegressionTrees
X = [sin(i * j) for i in 1:200, j in 1:5]; y = X[:, 1] .+ X[:, 2] .^ 2
for (label, s) in (
    "native" => BARTSampler(X, y; ntrees = 20, seed = 1),
    "grid" => BARTSampler(X, y; ntrees = 20, seed = 1, constraint_policy = :globally_conditioned_prior),
    "weights+change" => BARTSampler(X, y; ntrees = 20, seed = 1, weights = fill(2.0, 200), change_weight = 0.2, swap_weight = 0.1),
    "probit" => BARTSampler(X, y .> 0.5; ntrees = 20, seed = 1, outcome = ProbitOutcome()),
    "Float32" => BARTSampler(X, y; ntrees = 20, seed = 1, float_type = Float32),
    "Dirichlet" => BARTSampler(X, y; ntrees = 20, seed = 1, split_prior = DirichletSplitPrior()))
    sample!(s, 5)
    println("== ", label)
    r = @report_opt target_modules = (BART,) BART._sweep!(s)
    println(r)
end
fit = bart(X, y; ntrees = 10, nburn = 2, nsave = 5, seed = 1)
println("== predict")
println(@report_opt target_modules = (BART,) BART._predict!(zeros(200), fit, X))
