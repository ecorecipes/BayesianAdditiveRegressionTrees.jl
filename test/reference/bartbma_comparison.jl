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
    hashes = Dict(
        "X" => _write(joinpath(dir, "X.tsv"), names, d.X),
        "y" => _write(joinpath(dir, "y.tsv"), ["y"], reshape(d.y, :, 1)),
        "Xtest" => _write(joinpath(dir, "Xtest.tsv"), names, d.Xt)
    )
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
        read(
            setenv(
                `$exe --no-save --no-restore -e $script`,
                OracleRunner.adapter_environment()
            ), String
        )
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
    proc = run(
        pipeline(
            ignorestatus(
                setenv(
                    `$exe --no-save --no-restore $ADAPTER $dir`,
                    OracleRunner.adapter_environment()
                )
            ); stdout = log, stderr = log
        )
    )
    engine_seconds = time() - t0
    success(proc) || error("the bartBMA adapter failed:\n" * String(take!(log)))
    lines = readlines(joinpath(dir, "preds.tsv"))
    E = reduce(vcat, [permutedims(parse.(Float64, split(l, '\t'))) for l in lines[2:end]])
    realized = Dict{String, String}()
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
    m = Dict{String, Any}(
        "workload" => entry["id"], "engine_version" => realized["version"],
        "rmse_julia" => rmse(jpred, d.ft), "rmse_engine" => rmse(E[:, 1], d.ft),
        "agreement" => rmse(jpred, E[:, 1]) / sdf,
        "coverage_julia" => count((ci.lower .<= d.yt) .& (d.yt .<= ci.upper)) / nt,
        "coverage_engine" => count((E[:, 2] .<= d.yt) .& (d.yt .<= E[:, 4])) / nt,
        "nmodels_julia" => length(fit.bic), "nmodels_engine" => parse(Int, realized["nmodels"]),
        "best_bic_julia" => minimum(fit.bic),
        "best_bic_engine" => minimum(parse.(Float64, split(realized["bic"], ','))),
        "rounds_julia" => fit.rounds,
        "engine_seconds" => engine_seconds, "julia_seconds" => julia_seconds
    )
    ratio = m["rmse_julia"] / m["rmse_engine"]
    m["rmse_ratio"] = ratio
    lo, hi = c["coverage_range"]
    m["verdicts"] = Dict(
        "rmse_ratio" => c["rmse_ratio_range"][1] <= ratio <= c["rmse_ratio_range"][2] ?
            "pass" : "fail",
        "agreement" => m["agreement"] <= c["agreement_max"] ? "pass" : "fail",
        "coverage" => (lo <= m["coverage_julia"] <= hi && lo <= m["coverage_engine"] <= hi) ?
            "pass" : "fail"
    )
    return m
end

# ─── Score parity (backlog gap 20) ──────────────────────────────────────────
#
# The engine's own retained models, read from its `sumoftrees`, rescored by
# the package: lambda, the score of every model, and (on those models) the
# exact prediction intervals and treatment effects. Declared in the
# manifest's "score_parity" section before any run.

const TREE_ADAPTER = joinpath(OracleRunner.ADAPTER_DIR, "bartbma_trees.R")
const BART = BayesianAdditiveRegressionTrees

"The data of a score-parity workload: X (with the treatment first for `ite`), y, Xtest, z."
function score_data(entry)
    rng = StableRNG(Int(entry["generator_seed"]))
    n, p, nt = Int(entry["n"]), Int(entry["p"]), Int(entry["ntest"])
    id = entry["generator_id"]
    z = nothing
    if id == "step03"
        X = rand(rng, n, p)
        y = stepf(X) .+ 0.3 .* randn(rng, n)
    elseif id == "friedman"
        X = rand(rng, n, p)
        y = friedman(X) .+ randn(rng, n)
    elseif id == "probit"
        X = rand(rng, n, p)
        y = Float64.(rand(rng, n) .< BART._normal_cdf.(6 .* (X[:, 1] .- 0.5)))
    elseif id == "ite"
        Xc = rand(rng, n, p)
        z = Float64.(rand(rng, n) .< 0.5)
        y = 2 .* Xc[:, 1] .+ (1 .+ 2 .* (Xc[:, 2] .> 0.5)) .* z .+ 0.3 .* randn(rng, n)
        X = hcat(z, Xc)
    else
        error("unknown generator $id")
    end
    Xt = nt > 0 ? rand(rng, nt, size(X, 2)) : nothing
    return (X = X, y = y, Xt = Xt, z = z)
end

function write_score_data(dir, entry, d; check = true)
    mkpath(dir)
    names = ["x$j" for j in axes(d.X, 2)]
    hashes = Dict(
        "X" => _write(joinpath(dir, "X.tsv"), names, d.X),
        "y" => _write(joinpath(dir, "y.tsv"), ["y"], reshape(d.y, :, 1))
    )
    d.Xt === nothing || (hashes["Xtest"] = _write(joinpath(dir, "Xtest.tsv"), names, d.Xt))
    d.z === nothing || (hashes["z"] = _write(joinpath(dir, "z.tsv"), ["z"], reshape(d.z, :, 1)))
    if check
        for (k, v) in hashes
            v == entry["data_sha256"][k] ||
                error("$k of $(entry["id"]) does not have the declared SHA-256 ($v)")
        end
    end
    return hashes
end

_tsv(path) = (
    lines = readlines(path);
    (split(lines[1], '\t'), [split(l, '\t') for l in lines[2:end]])
)

"The engine's models as package trees, built by routing the training rows."
function engine_models(path, X)
    _, rows = _tsv(path)
    n = size(X, 1)
    models = Vector{Vector{BART._BMATree}}()
    groups = Dict{Tuple{Int, Int}, Vector{Any}}()
    for r in rows
        key = (parse(Int, r[1]), parse(Int, r[2]))
        push!(get!(groups, key, Any[]), r)
    end
    nmodels = maximum(first, keys(groups))
    for m in 1:nmodels
        trees = BART._BMATree[]
        ntrees = maximum(k[2] for k in keys(groups) if k[1] == m)
        for t in 1:ntrees
            table = groups[(m, t)]
            node = Dict(1 => Int32(1))
            tree = BART._bma_stump(n)
            queue = [1]
            while !isempty(queue)
                r = popfirst!(queue)
                row = table[r]
                parse(Int, row[8]) == 1 || continue
                v = parse(Int, row[6])
                s = parse(Float64, row[7])
                id = node[r]
                tree = BART._bma_grow(tree, id, v, s, X)
                node[parse(Int, row[4])] = tree.left[id]
                node[parse(Int, row[5])] = tree.right[id]
                push!(queue, parse(Int, row[4]), parse(Int, row[5]))
            end
            push!(trees, tree)
        end
        push!(models, trees)
    end
    return models
end

# bartBMA 1.0's spike-and-tree log prior as the specification states it
# (design note specs/bartbma, "Spike-and-tree prior"; confirmed by addendum
# 1): a binomial coefficient, the beta-binomial without 1/B(a, b), D
# subtracted on the log scale and the two inclusion priors exchanged for a
# stump. Written here, from the specification, to rescore the engine's
# models; the package's prior (src/bartbma.jl) does not have these terms.
function engine_spike_logprior(t, n, p, hyper; ps = 0.5, as = 1.0, bs = 3.0, lam = 10.0)
    k = count(==(0), t.left)
    q = length(Set(t.var[v] for v in eachindex(t.var) if t.left[v] != 0))
    beta_form = BART.loggamma(q + as) + BART.loggamma(p - q + bs) - BART.loggamma(p + as + bs)
    fixed_form = q * log(ps) + (p - q) * log1p(-ps)
    use_beta = q == 0 ? hyper == 0 : hyper == 1
    lpi = use_beta ? beta_form : fixed_form
    D = BART.gamma_inc(q + 1, lam)[1] - BART.gamma_inc(n + 1, lam)[1]
    lbinom = BART.loggamma(p + 1) - BART.loggamma(q + 1) - BART.loggamma(p - q + 1)
    lcount = q == 0 ? 0.0 : BART.loggamma(n) + BART._bma_log_stirling2(k - 1, q) +
        BART.loggamma(q + 1) - BART.loggamma(n - k + 1)
    return lbinom + lpi + k * log(lam) - lam - BART.loggamma(k + 1) - D - lcount
end

function score_workload(entry, outdir; manifest = manifest())
    c = manifest["score_parity"]["criteria"]
    d = score_data(entry)
    dir = joinpath(outdir, entry["id"])
    write_score_data(dir, entry, d)
    open(joinpath(dir, "settings.tsv"), "w") do io
        for key in ("ntrees", "rules", "outcome", "spike_tree", "s_t_hyperprior")
            println(io, key, '\t', entry[key])
        end
    end
    exe = OracleRunner.rscript()
    log = IOBuffer()
    proc = run(
        pipeline(
            ignorestatus(
                setenv(
                    `$exe --no-save --no-restore $TREE_ADAPTER $dir`,
                    OracleRunner.adapter_environment()
                )
            ); stdout = log, stderr = log
        )
    )
    success(proc) || error("the bartBMA tree adapter failed:\n" * String(take!(log)))
    realized = Dict{String, String}()
    for l in readlines(joinpath(dir, "realized.tsv"))
        k, v = split(l, '\t'; limit = 2)
        realized[k] = v
    end
    lambda_engine = parse(Float64, realized["lambda"])
    bic_engine = parse.(Float64, split(realized["bic"], ','))
    probit = entry["outcome"] == "probit"
    spike = entry["spike_tree"] == 1
    hyper = entry["s_t_hyperprior"]
    # The package's own fit with the same settings (its search, its models).
    kw = (
        ntrees = Int(entry["ntrees"]), rules = Symbol(entry["rules"]),
        outcome = probit ? ProbitOutcome() : GaussianOutcome(),
    )
    kw = spike ? (;
            kw..., tree_prior = :spike_and_tree,
            spike_hyperprior = hyper == 1 ? :beta : :fixed,
        ) : kw
    own = bart_bma(d.X, d.y; kw...)
    ystar = own.ystar
    n, p = size(d.X)
    models = engine_models(joinpath(dir, "trees.tsv"), d.X)
    h = BART._BMAHyper(own.a, own.nu, own.lambda, 0.95, 2.0)
    loglik = [BART._bma_loglik(trees, ystar, h) for trees in models]
    bic_package = if spike
        [
            -2 * (loglik[k] + sum(t -> engine_spike_logprior(t, n, p, hyper), models[k]))
                for k in eachindex(models)
        ]
    else
        [BART._bma_bic(trees, ystar, h) for trees in models]
    end
    m = Dict{String, Any}(
        "workload" => entry["id"], "engine_version" => realized["version"],
        "lambda_engine" => lambda_engine, "lambda_package" => own.lambda,
        "lambda_rel" => abs(own.lambda - lambda_engine) / lambda_engine,
        "sigma_rel" => abs(own.sigma_hat - parse(Float64, realized["sigma"])) / own.sigma_hat,
        "nmodels_engine" => length(models), "nmodels_package" => length(own.bic),
        "best_bic_engine" => minimum(bic_engine), "best_bic_package" => minimum(own.bic),
        "bic_rel" => maximum(abs.(bic_package .- bic_engine) ./ abs.(bic_engine))
    )
    verdicts = Dict(
        "lambda" => m["lambda_rel"] <= c["lambda_rtol"] ? "pass" : "fail",
        "bic" => m["bic_rel"] <= c["bic_rtol"] ? "pass" : "fail"
    )
    if spike
        # The package's proper prior on the engine's models: the size of the
        # recorded divergence on the score scale.
        hs = BART._BMAHyper(
            own.a, own.nu, own.lambda, NaN, NaN, :spike_and_tree, own.spike,
            n, p
        )
        m["bic_package_prior_minus_engine"] =
            [BART._bma_bic(trees, ystar, hs) for trees in models] .- bic_engine
    end
    # A fit holding the engine's models, weighted by the engine's scores.
    hfit = spike ? BART._BMAHyper(
            own.a, own.nu, own.lambda, NaN, NaN, :spike_and_tree,
            own.spike, n, p
        ) : h
    efit = BART._bma_fit(
        models, bic_engine, Int(entry["ntrees"]), copy(own.names), hfit,
        own.sigma_hat, own.y_min, own.y_range, ystar, :noncentral,
        probit ? :probit : :gaussian
    )
    tol = c["interval_atol_transformed"]
    if isfile(joinpath(dir, "pi.tsv"))
        _, rows = _tsv(joinpath(dir, "pi.tsv"))
        E = [parse(Float64, r[j]) for r in rows, j in 1:3]
        ci = predictive_interval(efit, d.Xt; level = 0.95, precision = 1.0e-9)
        J = hcat(ci.lower, ci.median, ci.upper)
        m["interval_diff_transformed"] = maximum(abs.(J .- E)) / own.y_range
        verdicts["interval"] = m["interval_diff_transformed"] <= tol ? "pass" : "fail"
    end
    if d.z !== nothing
        Xc = d.X[:, 2:end]
        _, rows = _tsv(joinpath(dir, "ite.tsv"))
        E = [parse(Float64, r[j]) for r in rows, j in 1:4]
        ite = cate(efit, Xc; level = 0.95, precision = 1.0e-9)
        m["ite_estimate_diff_transformed"] =
            maximum(abs.(ite.estimate .- E[:, 1])) / own.y_range
        m["ite_interval_diff_transformed"] =
            maximum(abs.(hcat(ite.lower, ite.median, ite.upper) .- E[:, 2:4])) / own.y_range
        _, rows = _tsv(joinpath(dir, "cate.tsv"))
        avg = Dict(r[1] => parse.(Float64, r[2:5]) for r in rows)
        diffs = Float64[]
        idiffs = Float64[]
        for (name, sel) in (
                ("all", Colon()), ("treated", findall(==(1), d.z)),
                ("control", findall(==(0), d.z)),
            )
            a = ate(efit, Xc; rows = sel, level = 0.95, precision = 1.0e-9)
            push!(diffs, abs(a.estimate - avg[name][1]) / own.y_range)
            push!(
                idiffs, maximum(abs.([a.lower, a.median, a.upper] .- avg[name][2:4])) /
                    own.y_range
            )
        end
        m["average_estimate_diff_transformed"] = maximum(diffs)
        m["average_interval_diff_transformed"] = maximum(idiffs)
        verdicts["treatment_effects"] =
            (
                max(m["ite_estimate_diff_transformed"], m["average_estimate_diff_transformed"]) <=
                c["estimate_atol_transformed"] &&
                max(m["ite_interval_diff_transformed"], m["average_interval_diff_transformed"]) <=
                tol
            ) ? "pass" : "fail"
    end
    m["verdicts"] = verdicts
    return m
end

end # module BMAComparison
