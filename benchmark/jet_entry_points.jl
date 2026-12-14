# JET error analysis of the public entry points (milestone M10).
#
#     julia +1.13 -e 'using Pkg; Pkg.activate(; temp = true); Pkg.develop(path = "."); Pkg.add("JET")' \
#         -i benchmark/jet_entry_points.jl
#
# JET is not a dependency of the package or of its tests, for the reason given
# in benchmark/jet_audit.jl. `@report_call` reports, for each call, the errors
# that inference finds possible in this package's code reached from it
# (a method that does not exist for an inferred argument type, an undefined
# name, a field that does not exist). Each entry point is called once on a
# small problem first, so the call is known to run. The output at M10 is
# recorded in design note milestones/m10-completion.

using JET, BayesianAdditiveRegressionTrees
const BART = BayesianAdditiveRegressionTrees

X = [sin(i * j) for i in 1:60, j in 1:3]
y = X[:, 1] .+ X[:, 2] .^ 2
binary = Int.(y .> sort(y)[30])
groups = repeat(1:4, 15)
treat = repeat([0, 1], 30)
times = 1.0 .+ round.(3 .* abs.(X[:, 1]); digits = 1)
status = repeat([1, 1, 0], 20)
cause = repeat([1, 2, 0], 20)
short = (; nburn = 2, nsave = 2)

calls = [
    "bart" => () -> bart(X, y; ntrees = 5, seed = 1, short...),
    "bart ngfr" => () -> bart(X, y; ntrees = 5, ngfr = 2, seed = 1, short...),
    "bart probit" => () -> bart(
        X, binary; outcome = ProbitOutcome(), ntrees = 5, seed = 1,
        short...
    ),
    "bart_basis" => () -> bart_basis(X, y, ones(60, 1); ntrees = 5, seed = 1, short...),
    "bart_random_effects" => () -> bart_random_effects(
        X, y, groups; ntrees = 5, seed = 1,
        short...
    ),
    "bart_heteroskedastic" => () -> bart_heteroskedastic(
        X, y; ntrees = 5,
        ntrees_variance = 3, seed = 1, short...
    ),
    "bcf" => () -> bcf(
        X, treat, y; propensity = fill(0.5, 60), ntrees_mu = 5,
        ntrees_tau = 3, seed = 1, short...
    ),
    "bart_cloglog" => () -> bart_cloglog(X, binary; ntrees = 5, seed = 1, short...),
    "bart_multinomial" => () -> bart_multinomial(
        X, repeat([1, 2, 3], 20); ntrees = 5,
        seed = 1, short...
    ),
    "bart_survival" => () -> bart_survival(times, status, X; ntrees = 5, seed = 1, short...),
    "bart_competing_risks" => () -> bart_competing_risks(
        times, cause, X; ntrees = 5,
        seed = 1, short...
    ),
    "bart_aft" => () -> bart_aft(times, status, X; ntrees = 5, seed = 1, short...),
    "bart_fixed_depth" => () -> bart_fixed_depth(X, y; ntrees = 5, seed = 1, short...),
    "bart_multivariate" => () -> bart_multivariate(
        X, [y X[:, 3]]; ntrees = 5, seed = 1,
        short...
    ),
    "bart_soft" => () -> bart_soft(X, y; ntrees = 3, seed = 1, short...),
    "bart_flex" => () -> bart_flex(X, y; ntrees = 3, seed = 1, short...),
    "bart_mia" => () -> bart_mia(X, y; ntrees = 3, seed = 1, short...),
    "bart_bma" => () -> bart_bma(X, y; ntrees = 1),
    "bart_particle_gibbs" => () -> bart_particle_gibbs(
        X, mu -> -sum(abs2, y .- mu) / 2;
        leaf_sd = 0.5, ntrees = 3, seed = 1, short...
    ),
]

for (label, f) in calls
    fit = f()
    println("== ", label, " -> ", typeof(fit).name.name)
    println(@report_call target_modules = (BART,) f())
end
