# Regenerate test/fixtures/survreg-survival-3.8.6/fixture.json, the survival
# regressions of survival::survreg on generated data that
# test/test_survreg.jl compares `survival_regression` against without R
# (backlog gap 31). Needs R with survival 3.8.6 (test/reference/setup.sh).
# Run from the repository root:
#
#     julia +1.13 --project=test/reference/runner test/reference/make_survreg_fixture.jl
#
# The data are generated here from StableRNG seeds and stored in the fixture
# with survreg's results (coefficients, scale, log-likelihood, standard
# errors), each written with 17 significant digits; survreg is run with
# rel.tolerance = 1e-15.

using JSON
using StableRNGs: StableRNG

include(joinpath(dirname(@__DIR__), "parity_support.jl"))
include(joinpath(@__DIR__, "oracle_runner.jl"))

const CASES = [
    # id, distribution, number of covariates, rows, censoring rate, seed
    ("lognormal_p3", "lognormal", 3, 80, 0.3, 2026120131),
    ("weibull_p3", "weibull", 3, 80, 0.3, 2026120132),
    ("loglogistic_p3", "loglogistic", 3, 80, 0.3, 2026120133),
    ("exponential_p2", "exponential", 2, 60, 0.3, 2026120134),
    ("rayleigh_p1", "rayleigh", 1, 60, 0.2, 2026120135),
    ("gaussian_p2", "gaussian", 2, 60, 0.3, 2026120136),
    ("logistic_p2", "logistic", 2, 60, 0.3, 2026120137),
    ("extreme_p2", "extreme", 2, 60, 0.3, 2026120138),
    ("weibull_p0", "weibull", 0, 40, 0.25, 2026120139),
    ("lognormal_p2_heavy", "lognormal", 2, 70, 0.6, 2026120140),
]

function case_data(distribution, p, n, rate, seed)
    rng = StableRNG(seed)
    X = randn(rng, n, p)
    beta = [0.8, -0.5, 0.3][1:p]
    # Log event times from the error law of the distribution, scale 0.6.
    w = map(1:n) do _
        u = rand(rng)
        distribution in ("weibull", "exponential", "rayleigh", "extreme") ? log(-log(u)) :
            distribution in ("loglogistic", "logistic") ? log(u / (1 - u)) : randn(rng)
    end
    logt = 1.0 .+ (p == 0 ? zeros(n) : X * beta) .+ 0.6 .* w
    # Independent censoring: a log censoring time placed so that about `rate`
    # of the rows are censored.
    shift = sort(logt)[max(1, round(Int, (1 - rate) * n))]
    logc = shift .+ 0.5 .* randn(rng, n)
    logtime = min.(logt, logc)
    status = Int.(logt .<= logc)
    time = distribution in ("gaussian", "logistic", "extreme") ? logtime : exp.(logtime)
    return X, time, status
end

let dir = mktempdir(), target = joinpath(
        dirname(@__DIR__), "fixtures",
        "survreg-survival-3.8.6"
    )
    data = Dict{String, Any}()
    open(joinpath(dir, "cases.tsv"), "w") do io
        println(io, "id\tdistribution\tp\tfile")
        for (id, distribution, p, n, rate, seed) in CASES
            X, time, status = case_data(distribution, p, n, rate, seed)
            file = "$id.tsv"
            open(joinpath(dir, file), "w") do f
                println(f, join(vcat(["time", "status"], ["x$j" for j in 1:p]), '\t'))
                for i in 1:n
                    println(
                        f, join(
                            vcat(
                                repr(time[i]), string(status[i]),
                                [repr(X[i, j]) for j in 1:p]
                            ), '\t'
                        )
                    )
                end
            end
            println(io, join((id, distribution, p, file), '\t'))
            data[id] = Dict(
                "distribution" => distribution, "seed" => seed,
                "X" => [X[:, j] for j in 1:p], "time" => time, "status" => status
            )
        end
    end
    script = joinpath(@__DIR__, "adapters", "survreg_fixture.R")
    command = setenv(
        `$(OracleRunner.rscript()) --no-save --no-restore $script $dir`,
        OracleRunner.adapter_environment()
    )
    versions = readchomp(command)
    lines = readlines(joinpath(dir, "results.tsv"))
    for line in lines[2:end]
        fields = split(line, '\t')
        values(s) = parse.(Float64, split(s, ','))
        entry = data[fields[1]]
        entry["coef"] = values(fields[2])
        entry["scale"] = only(values(fields[3]))
        entry["loglik"] = only(values(fields[4]))
        entry["stderror"] = values(fields[5])
        entry["iterations"] = parse(Int, fields[6])
    end
    mkpath(target)
    open(joinpath(target, "fixture.json"), "w") do io
        JSON.print(
            io, Dict(
                "generator" => "test/reference/make_survreg_fixture.jl",
                "engine" => versions, "control" => "survreg.control(rel.tolerance = 1e-15, " *
                    "maxiter = 500)", "cases" => data
            ), 1
        )
    end
    println("wrote ", joinpath(target, "fixture.json"), " (", versions, ")")
end
