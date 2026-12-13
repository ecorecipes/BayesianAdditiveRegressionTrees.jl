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
# this script at M6 is recorded in design note milestones/m6-performance.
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
        "Dirichlet" => BARTSampler(X, y; ntrees = 20, seed = 1, split_prior = DirichletSplitPrior()),
        # Backlog gap 9: within-chain threading, blocks of 16 rows.
        "row_block" => BARTSampler(X, y; ntrees = 20, seed = 1, row_block = 16),
        "row_block+weights+change" => BARTSampler(
            X, y; ntrees = 20, seed = 1, row_block = 16,
            weights = fill(2.0, 200), change_weight = 0.2, swap_weight = 0.1
        ),
    )
    sample!(s, 5)
    println("== ", label)
    r = @report_opt target_modules = (BART,) BART._sweep!(s)
    println(r)
end
# The sweep with a running pool of workers (the region code that hands
# kernels to them), and a worker's share of a region.
let s = BARTSampler(X, y; ntrees = 20, seed = 1, row_block = 16)
    sample!(s, 5)
    par = s.workspace.rowpar
    BART._with_row_pool(par, 2) do
        println("== row_block with a pool")
        println(@report_opt target_modules = (BART,) BART._sweep!(s))
    end
    F = BART._StatsPass1{Float64, true, Vector{Float64}}
    println("== a worker's share of a region")
    println(
        @report_opt target_modules = (BART,) BART._drain_generation!(
            Base.RefValue{F}(), par.pool, Ref(0)
        )
    )
end
fit = bart(X, y; ntrees = 10, nburn = 2, nsave = 5, seed = 1)
println("== predict")
println(@report_opt target_modules = (BART,) BART._predict!(zeros(200), fit, X))
