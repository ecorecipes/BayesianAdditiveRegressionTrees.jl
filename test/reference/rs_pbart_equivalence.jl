# The gap-31 equivalence screen of `bart_sharded` against BART 2.9.10's
# `rs.pbart` (test/reference/rs-pbart-manifest.json): the workload generator,
# the package's side and the engine's side. Used by the short plan in
# test/reference/test_rs_pbart_oracles.jl and by the long run of
# test/reference/run_rs_pbart_equivalence.jl.
#
# The engine is run first. Its shard assignment is reproduced in the adapter
# with `stratrs` under the same seeding and checked against the engine's own
# outputs; the package is then given that assignment (`shards`), so that each
# shard's posterior is the same target on both sides, and the functionals are
# per shard (each shard's chains are chains of one posterior; the pooled mean
# is their average). Both sides use the full-data midpoint grid (the
# predictors take 20 values, fewer than numcut = 100, so rs.pbart's grid is
# the midpoints), offset 0 (rs.pbart's binaryOffset), and the tree prior the
# approved wbart page states (as in the M8 screen).

module RsPbartEquivalence

using BayesianAdditiveRegressionTrees
using JSON
using SHA
using StableRNGs: StableRNG
using ..OracleRunner

const BART = BayesianAdditiveRegressionTrees
const MANIFEST_PATH = joinpath(@__DIR__, "rs-pbart-manifest.json")
const SCRIPT = joinpath(@__DIR__, "adapters", "bart_r_rs_pbart.R")
const R_POLICY = (
    constraint_policy = :globally_conditioned_prior, min_leaf_n = 5,
    variable_mass = :uniform_all_variables,
)

manifest() = JSON.parsefile(MANIFEST_PATH)

digest(values...) = bytes2hex(sha256(join((join(string.(vec(v)), ',') for v in values), ';')))

# n rows, two predictors on the 20 values (k - 1/2)/20, probit labels.
function generate(seed, n)
    rng = StableRNG(seed)
    levels = [(k - 0.5) / 20 for k in 1:20]
    X = [levels[rand(rng, 1:20)] for _ in 1:n, _ in 1:2]
    latent(x) = 1.5 * sin(pi * x[1]) + (x[2] - 0.5) - 0.8
    y = [Int(rand(rng) < BART._normal_cdf(latent(view(X, i, :)))) for i in 1:n]
    probes = [0.125 0.475; 0.325 0.225; 0.475 0.525; 0.725 0.775; 0.925 0.475]
    return X, y, probes
end

function workload(entry)
    X, y, probes = generate(Int(entry["generator_seed"]), Int(entry["n"]))
    d = digest(X, y)
    d == entry["data_sha256"] || error(
        "the generated data of $(entry["id"]) have digest " *
            "$d, the manifest declares $(entry["data_sha256"])"
    )
    grid = BARTData(X, zeros(size(X, 1))).cutpoints
    for (j, cuts) in enumerate(grid)
        set = Set(cuts)
        (any(in(set), view(X, :, j)) || any(in(set), view(probes, :, j))) &&
            error("a value of $(entry["id"]) equals a cutpoint")
    end
    model = entry["model"]
    return (
        X = X, y = y, probes = probes, grid = grid, C = Int(entry["shards"]),
        m = Int(model["ntrees"]), k = Float64(model["k"]), alpha = Float64(model["alpha"]),
        beta = Float64(model["beta"]),
    )
end

chains_by_draws(a::AbstractMatrix) = permutedims(a)   # nsave × nchains -> chains × draws

function _tsv(path, A)
    return open(path, "w") do io
        for row in eachrow(A)
            println(io, join((repr(Float64(x)) for x in row), '\t'))
        end
    end
end

"""
Run rs.pbart; return its series by functional name, the shard assignment it
used and what it reports.
"""
function run_engine(data, plan, seed_label, dir)
    mkpath(dir)
    _tsv(joinpath(dir, "X.tsv"), data.X)
    _tsv(joinpath(dir, "y.tsv"), reshape(Float64.(data.y), :, 1))
    _tsv(joinpath(dir, "probes.tsv"), data.probes)
    settings = [
        "chains" => plan["chains"], "burn" => plan["burn"], "thin" => plan["thin"],
        "nsave" => plan["nsave"], "seed" => seed_label % 2_000_000, "shards" => data.C,
        "ntrees" => data.m, "k" => data.k, "alpha" => data.alpha, "beta" => data.beta,
    ]
    open(joinpath(dir, "settings.tsv"), "w") do io
        for (key, value) in settings
            println(io, key, '\t', value)
        end
    end
    log = IOBuffer()
    command = setenv(
        `$(OracleRunner.rscript()) --no-save --no-restore $SCRIPT $dir`,
        OracleRunner.adapter_environment()
    )
    process = Base.run(pipeline(ignorestatus(command); stdout = log, stderr = log))
    success(process) || error("bart_r_rs_pbart.R failed:\n" * String(take!(log)))
    realized = Dict(
        String(split(line, '\t')[1]) => String(strip(split(line, '\t')[2]))
            for line in readlines(joinpath(dir, "realized.tsv"))
    )
    shards = parse.(Int, readlines(joinpath(dir, "shards.txt")))
    lines = readlines(joinpath(dir, "draws.tsv"))
    values = [parse.(Float64, split(line, '\t')) for line in lines[2:end]]
    chains, nsave, C = Int(plan["chains"]), Int(plan["nsave"]), data.C
    length(values) == C * chains * nsave || error("the engine returned $(length(values)) draws")
    grids = [parse.(Float64, split(line, ',')) for line in readlines(joinpath(dir, "grid.txt"))]
    realized["grids_equal"] = string(
        length.(grids) == length.(data.grid) &&
            all(isapprox.(grids, data.grid; rtol = 1.0e-14))
    )
    series = Dict{String, Matrix{Float64}}()
    for h in 1:C
        block = values[((h - 1) * chains * nsave + 1):(h * chains * nsave)]
        all(row -> row[1] == h, block) || error("the engine's draws are not in shard order")
        column(c) = permutedims(reshape([row[c] for row in block], nsave, chains))
        for q in axes(data.probes, 1)
            series["f(P(y=1), shard $h, probe $q)"] = column(3 + q)
        end
        series["tree_size_shard_$h"] = (column(length(block[1])) .+ data.m) ./ data.m
    end
    return series, shards, realized
end

function run_package(data, plan, seed_label, shards)
    fit = bart_sharded(
        data.X, data.y; shards = shards,
        outcome = ProbitOutcome(; offset = 0.0), cutpoints = data.grid, ntrees = data.m,
        k = data.k, alpha = data.alpha, beta = data.beta, R_POLICY...,
        nburn = Int(plan["burn"]), nthin = Int(plan["thin"]), nsave = Int(plan["nsave"]),
        nchains = Int(plan["chains"]), seed = seed_label
    )
    series = Dict{String, Matrix{Float64}}()
    for (h, f) in enumerate(fit.fits)
        draws = predict(f, data.probes; draws = true)
        for q in axes(data.probes, 1)
            series["f(P(y=1), shard $h, probe $q)"] = chains_by_draws(draws[:, :, q])
        end
        series["tree_size_shard_$h"] = chains_by_draws(f.nleaves ./ data.m)
    end
    return series, fit
end

"""
Run one workload with one plan: the engine, then the package on the engine's
shards, and the screen. Returns a Dict ready for a summary file.
"""
function compare_workload(entry, plan_name, seed_label, dir; manifest = manifest())
    plan = manifest[plan_name]
    margins = Dict{String, Any}(plan["margins"])
    data = workload(entry)
    engine, shards, realized = run_engine(data, plan, seed_label, joinpath(dir, entry["id"]))
    package, fit = run_package(data, plan, seed_label, shards)
    policy = Dict{String, Any}(manifest["policy"])
    comparison = OracleRunner.compare(
        package, collect(engine), margins, policy;
        label_a = "package", label_b = "bart-r"
    )
    return Dict{String, Any}(
        "workload" => entry["id"], "plan" => plan_name,
        "seed_label" => seed_label, "chains" => plan["chains"], "burn" => plan["burn"],
        "thin" => plan["thin"], "nsave" => plan["nsave"], "realized" => realized,
        "shard_sizes" => [count(==(h), shards) for h in 1:data.C],
        "comparison" => comparison, "expected" => entry["expected"]
    )
end

end # module
