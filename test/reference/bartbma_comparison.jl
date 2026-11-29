# The M9 BART-BMA predictive comparison, as declared in
# test/reference/bartbma-comparison-manifest.json: bart_bma against bartBMA
# 1.0 on the declared workloads. BART-BMA is approximate and deterministic;
# the comparison is predictive (test error, agreement of predictions,
# coverage of the exact intervals), not posterior equivalence. Nothing here
# decides a threshold: the manifest does. Included after oracle_runner.jl.

module BMAComparison

using BayesianAdditiveRegressionTrees
using JSON
using StableRNGs: StableRNG
using ..OracleRunner

const MANIFEST_PATH = joinpath(OracleRunner.REFERENCE_DIR, "bartbma-comparison-manifest.json")
const ADAPTER = joinpath(OracleRunner.ADAPTER_DIR, "bartbma.R")
const PINNED = "1.0"

manifest() = JSON.parsefile(MANIFEST_PATH)

friedman(X) = 10 .* sin.(pi .* X[:, 1] .* X[:, 2]) .+ 20 .* (X[:, 3] .- 0.5) .^ 2 .+
              10 .* X[:, 4] .+ 5 .* X[:, 5]
stepf(X) = 2 .* (X[:, 1] .> 0.5) .+ X[:, 2]

"The data of a workload: training X, y and test X, f (truth) and y (noisy)."
function workload(entry)
    rng = StableRNG(Int(entry["generator_seed"]))
    n, p, nt = Int(entry["n"]), Int(entry["p"]), Int(entry["ntest"])
    id = entry["generator_id"]
    f, sd = id == "friedman" ? (friedman, 1.0) : id == "step" ? (stepf, 0.5) :
            error("unknown generator $id")
    X = rand(rng, n, p)
    y = f(X) .+ sd .* randn(rng, n)
    Xt = rand(rng, nt, p)
    ft = f(Xt)
    yt = ft .+ sd .* randn(rng, nt)
    return (X = X, y = y, Xt = Xt, ft = ft, yt = yt)
end

function _write(path, header, M)
    open(path, "w") do io
        println(io, join(header, '\t'))
        for i in axes(M, 1)
            println(io, join((repr(M[i, j]) for j in axes(M, 2)), '\t'))
        end
    end
    return OracleRunner.sha256_file(path)
end

function write_workload(dir, entry, d; check = true)
    mkpath(dir)
    names = ["x$j" for j in axes(d.X, 2)]
    hashes = Dict("X" => _write(joinpath(dir, "X.tsv"), names, d.X),
        "y" => _write(joinpath(dir, "y.tsv"), ["y"], reshape(d.y, :, 1)),
        "Xtest" => _write(joinpath(dir, "Xtest.tsv"), names, d.Xt))
    if check
        for (k, v) in hashes
            v == entry["data_sha256"][k] ||
                error("$k of $(entry["id"]) does not have the declared SHA-256 ($v)")
        end
    end
    return hashes
end

function engine_version()
    exe = OracleRunner.rscript()
    exe === nothing && return nothing
    script = "cat(tryCatch(as.character(utils::packageVersion('bartBMA')), error = function(e) 'NA'))"
    out = try
        read(setenv(`$exe --no-save --no-restore -e $script`,
            OracleRunner.adapter_environment()), String)
    catch
        return nothing
    end
    return out == "NA" ? nothing : String(strip(out))
end
available() = engine_version() == PINNED

rmse(a, b) = sqrt(sum(abs2, a .- b) / length(a))

function compare_workload(entry, outdir; manifest = manifest())
    d = workload(entry)
    dir = joinpath(outdir, entry["id"])
    write_workload(dir, entry, d)
    open(joinpath(dir, "settings.tsv"), "w") do io
        println(io, "rules\t", entry["rules"])
        println(io, "ntrees\t", entry["ntrees"])
    end
    exe = OracleRunner.rscript()
    log = IOBuffer()
    t0 = time()
    proc = run(pipeline(ignorestatus(setenv(`$exe --no-save --no-restore $ADAPTER $dir`,
            OracleRunner.adapter_environment())); stdout = log, stderr = log))
    engine_seconds = time() - t0
    success(proc) || error("the bartBMA adapter failed:\n" * String(take!(log)))
    lines = readlines(joinpath(dir, "preds.tsv"))
    E = reduce(vcat, [permutedims(parse.(Float64, split(l, '\t'))) for l in lines[2:end]])
    realized = Dict{String,String}()
    for l in readlines(joinpath(dir, "realized.tsv"))
        k, v = split(l, '\t'; limit = 2)
        realized[k] = v
    end
    t0 = time()
    fit = bart_bma(d.X, d.y; ntrees = Int(entry["ntrees"]), rules = Symbol(entry["rules"]))
    jpred = predict(fit, d.Xt)
    ci = predictive_interval(fit, d.Xt; level = 0.95)
    julia_seconds = time() - t0
    c = manifest["criteria"]
    nt = length(d.ft)
    sdf = sqrt(sum(abs2, d.ft .- sum(d.ft) / nt) / (nt - 1))
    m = Dict{String,Any}("workload" => entry["id"], "engine_version" => realized["version"],
        "rmse_julia" => rmse(jpred, d.ft), "rmse_engine" => rmse(E[:, 1], d.ft),
        "agreement" => rmse(jpred, E[:, 1]) / sdf,
        "coverage_julia" => count((ci.lower .<= d.yt) .& (d.yt .<= ci.upper)) / nt,
        "coverage_engine" => count((E[:, 2] .<= d.yt) .& (d.yt .<= E[:, 4])) / nt,
        "nmodels_julia" => length(fit.bic), "nmodels_engine" => parse(Int, realized["nmodels"]),
        "best_bic_julia" => minimum(fit.bic),
        "best_bic_engine" => minimum(parse.(Float64, split(realized["bic"], ','))),
        "rounds_julia" => fit.rounds,
        "engine_seconds" => engine_seconds, "julia_seconds" => julia_seconds)
    ratio = m["rmse_julia"] / m["rmse_engine"]
    m["rmse_ratio"] = ratio
    lo, hi = c["coverage_range"]
    m["verdicts"] = Dict(
        "rmse_ratio" => c["rmse_ratio_range"][1] <= ratio <= c["rmse_ratio_range"][2] ?
                        "pass" : "fail",
        "agreement" => m["agreement"] <= c["agreement_max"] ? "pass" : "fail",
        "coverage" => (lo <= m["coverage_julia"] <= hi && lo <= m["coverage_engine"] <= hi) ?
                      "pass" : "fail")
    return m
end

end # module BMAComparison
