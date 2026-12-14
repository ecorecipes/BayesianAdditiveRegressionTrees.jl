# The equivalence screen of the SoftBart addendum-1 options (backlog gap 8)
# against SoftBart 1.0.3 (test/reference/softbart-addendum1-manifest.json):
# workload generators, both sides of each comparison, and the screen. Used by
# test/reference/run_softbart_addendum1_equivalence.jl; not part of
# `Pkg.test()`.
#
# Every workload is generated here from a declared StableRNG seed and its
# digest checked against the manifest. Functionals and the margin key each
# uses:
#   "f(...)"                -> mean_function_probe (response-sd units)
#   "sigma2"                -> sigma2 (response-variance units)
#   "tree_size"             -> tree_size
#   "variable_count[...]"   -> variable_counts
#   "tree_alpha"            -> tree_alpha (the engine's gamma)
#   "tree_beta"             -> tree_beta
#   "bandwidth_rate"        -> bandwidth_rate (the engine's tau_rate)
#   "ntrees"                -> ntrees
#   "coefficient[...]"      -> coefficient (original units)

module SoftAddendum1Equivalence

using BayesianAdditiveRegressionTrees
using JSON
using SHA
using StableRNGs: StableRNG
using ..OracleRunner

const MANIFEST_PATH = joinpath(@__DIR__, "softbart-addendum1-manifest.json")
const SCRIPT = joinpath(@__DIR__, "adapters", "softbart_addendum1.R")
const PINNED = "1.0.3"

manifest() = JSON.parsefile(MANIFEST_PATH)

function engine_version()
    executable = OracleRunner.rscript()
    executable === nothing && return nothing
    script = "cat(tryCatch(as.character(utils::packageVersion('SoftBart')), " *
        "error = function(e) 'NA'))"
    out = try
        read(
            setenv(
                `$executable --no-save --no-restore -e $script`,
                OracleRunner.adapter_environment()
            ), String
        )
    catch
        return nothing
    end
    v = strip(out)
    return v == "NA" || isempty(v) ? nothing : String(v)
end

available() = engine_version() == PINNED

digest(values...) = bytes2hex(sha256(join((join(string.(vec(v)), ',') for v in values), ';')))

# ─── Workloads ──────────────────────────────────────────────────────────────

friedman(x) = 10 * sin(pi * x[1] * x[2]) + 20 * (x[3] - 0.5)^2 + 10 * x[4] + 5 * x[5]

_sd(v) = (m = sum(v) / length(v); sqrt(sum(abs2, v .- m) / (length(v) - 1)))

# Friedman data on a grid: every column a permutation of (0:199)/199 and every
# probe value on the same grid, so softbart()'s rank map of the stacked
# training and probe rows, (r - 1)/(U - 1), is the identity. The response is
# mapped to span [-0.5, 0.5] exactly, so softbart()'s response map is the
# identity up to rounding; the package receives the engine's mapped values.
function _grid_friedman(seed; weighted::Bool)
    rng = StableRNG(seed)
    n, p = 200, 10
    X = Matrix{Float64}(undef, n, p)
    for j in 1:p
        X[:, j] = (sortperm(rand(rng, n)) .- 1) ./ (n - 1)
    end
    w = weighted ? [(0.25, 1.0, 4.0)[1 + floor(Int, 3 * rand(rng))] for _ in 1:n] : ones(n)
    raw = [friedman(view(X, i, :)) + randn(rng) / sqrt(w[i]) for i in 1:n]
    lo, hi = minimum(raw), maximum(raw)
    y = (raw .- lo) ./ (hi - lo) .- 0.5
    g(k) = k / (n - 1)
    probes = fill(g(100), 5, p)
    probes[2, 1:2] .= (g(40), g(159))
    probes[3, 3] = g(179)
    probes[4, 4] = g(30)
    probes[5, 1:5] .= (g(159), g(139), g(60), g(119), g(169))
    return X, y, probes, w
end

function _vc_data(seed)
    rng = StableRNG(seed)
    n = 300
    X = rand(rng, n, 3)
    z = randn(rng, n)
    y = [sin(2pi * X[i, 1]) + 2 * X[i, 2] * z[i] + 0.3 * randn(rng) for i in 1:n]
    probes = [0.25 0.5 0.5; 0.75 0.25 0.5; 0.5 0.8 0.5; 0.1 0.9 0.3]
    return X, y, probes, reshape(z, :, 1), ones(size(probes, 1), 1)
end

function _gs_data(seed)
    rng = StableRNG(seed)
    n = 300
    X = rand(rng, n, 3)
    Z = randn(rng, n, 2)
    y = [sin(2pi * X[i, 1]) + 1.5 * Z[i, 1] - 0.7 * Z[i, 2] + 0.3 * randn(rng) for i in 1:n]
    probes = [0.25 0.5 0.5; 0.75 0.25 0.5; 0.5 0.8 0.5; 0.1 0.9 0.3]
    Zp = [1.0 -0.5; -1.0 0.5; 0.5 1.0; 0.0 0.0]
    return X, y, probes, Z, Zp
end

"""
The data of a workload entry, with the digest of the generated data checked
against the manifest (`check = false` only to compute it for a declaration).
"""
function workload(entry; check::Bool = true)
    seed = Int(entry["generator_seed"])
    gen = entry["generator_id"]
    if gen == "grid_friedman" || gen == "grid_friedman_weighted"
        X, y, probes, w = _grid_friedman(seed; weighted = gen == "grid_friedman_weighted")
        d = digest(X, y, probes, w)
        Z, Zp = zeros(0, 0), zeros(0, 0)
    elseif gen == "vc"
        X, y, probes, Z, Zp = _vc_data(seed)
        w = ones(length(y))
        d = digest(X, y, probes, Z, Zp)
    elseif gen == "gs"
        X, y, probes, Z, Zp = _gs_data(seed)
        w = ones(length(y))
        d = digest(X, y, probes, Z, Zp)
    else
        error("unknown generator $gen")
    end
    check && d != entry["data_sha256"] && error(
        "the generated data of $(entry["id"]) have " *
            "digest $d, the manifest declares $(entry["data_sha256"])"
    )
    return (
        X = X, y = y, probes = probes, w = w, Z = Z, Zp = Zp, digest = d,
        model = entry["model"], mode = entry["mode"],
    )
end

# The response the engine's softbart() samples on (its min/max map), which the
# package receives in the grid workloads.
engine_scaled(y) = (y .- minimum(y)) ./ (maximum(y) - minimum(y)) .- 0.5

# The noise-scale guess both sides receive: the package's least-squares
# estimate on the response each side samples on.
function sigma_hat(data)
    if data.mode in ("softbart", "forest_ntrees", "forest_weighted", "embedded_weighted")
        return noise_scale_estimate(data.X, engine_scaled(data.y)).sigest
    end
    ys = (data.y .- sum(data.y) / length(data.y)) ./ _sd(data.y)
    design = data.mode == "gs" ? hcat(data.X, data.Z) : data.X
    return noise_scale_estimate(design, ys).sigest
end

# The unit of the f and sigma2 functionals: the standard deviation of the
# response each side samples on (common to both sides).
unit(data) = data.mode in ("vc", "gs") ? _sd(data.y) : _sd(engine_scaled(data.y))

# ─── The package's side ─────────────────────────────────────────────────────

chains_by_draws(a::AbstractMatrix) = permutedims(a)

# The package's side: `(series, acceptance, cap events)`, the cap events
# (`proposal_cap_events`) as a dictionary of one count per chain, by kind.
function run_package(data, plan, seed_label; proposal_max_leaves = 256)
    m = data.model
    nburn, nthin, nsave, nchains = Int(plan["burn"]), Int(plan["thin"]), Int(plan["nsave"]),
        Int(plan["chains"])
    run = (nburn = nburn, nthin = nthin, nsave = nsave, nchains = nchains, seed = seed_label)
    T = Int(m["ntrees"])
    u = unit(data)
    sh = sigma_hat(data)
    tree = (
        ntrees = T, alpha = Float64(m["gamma"]), beta = Float64(m["beta"]),
        width = Float64(m["width"]), bandwidth_rate = Float64(m["tau_rate"]),
        update_bandwidth = m["update_tau"], sparse = true, sigma_hat = sh, proposal_max_leaves,
    )
    series = Dict{String, Matrix{Float64}}()
    nq = size(data.probes, 1)
    if data.mode in ("softbart", "forest_ntrees")
        ys = engine_scaled(data.y)
        extra = data.mode == "softbart" ?
            (
                weights = m["weighted"] ? data.w : nothing, temperature = Float64(m["temperature"]),
                update_alpha = m["update_gamma"], update_beta = m["update_beta"],
                update_bandwidth_rate = m["update_tau_mean"], update_sigma_mu = true,
            ) :
            (
                update_ntrees = true, ntrees_probability = Float64(m["num_tree_prob"]),
                update_sigma_mu = false,
            )
        fit = bart_soft(
            data.X, ys; tree..., sigma_mu = Float64(m["sigma_mu"]),
            predictors = :identity, standardize = false, extra..., run...
        )
        f = predict(fit, data.probes; draws = true)
        for q in 1:nq
            series["f(probe $q)"] = chains_by_draws(f[:, :, q]) ./ u
        end
        series["sigma2"] = chains_by_draws(fit.sigma .^ 2) ./ u^2
        if data.mode == "softbart"
            series["tree_size"] = chains_by_draws(fit.nleaves ./ T)
            for j in axes(data.X, 2)
                series["variable_count[x$j]"] = chains_by_draws(Float64.(fit.varcounts[:, :, j]))
            end
            m["update_gamma"] && (series["tree_alpha"] = chains_by_draws(fit.tree_alpha))
            m["update_beta"] && (series["tree_beta"] = chains_by_draws(fit.tree_beta))
            m["update_tau_mean"] &&
                (series["bandwidth_rate"] = chains_by_draws(fit.bandwidth_rate))
        else
            series["ntrees"] = chains_by_draws(Float64.(fit.ntrees))
        end
        return series, Dict{String, Any}(String(k) => v for (k, v) in fit.acceptance),
            _caps(proposal_cap_events(fit))
    elseif data.mode == "embedded_weighted"
        # The embeddable forest: a SoftSampler driven one sweep per call, its
        # response and weights set before every sweep, as a forest object is
        # driven by do_gibbs_weighted.
        ys = engine_scaled(data.y)
        F = zeros(nchains, nsave, nq)
        S = zeros(nchains, nsave)
        caps = Vector{Dict{Symbol, Int}}(undef, nchains)
        Threads.@threads for c in 1:nchains
            s = SoftSampler(
                data.X, ys; tree..., sigma_mu = Float64(m["sigma_mu"]),
                predictors = :identity, standardize = false, seed = seed_label, chain = c,
                sparse_start = nburn ÷ 2 + 1
            )
            for it in 1:(nburn + nthin * nsave)
                set_response!(s, ys)
                set_weights!(s, data.w; weight_convention = :precision)
                sample!(s, 1)
                if it > nburn && (it - nburn) % nthin == 0
                    d = (it - nburn) ÷ nthin
                    F[c, d, :] = predict(s, data.probes)
                    S[c, d] = BayesianAdditiveRegressionTrees.sigma(s)^2
                end
            end
            caps[c] = proposal_cap_events(s)
        end
        for q in 1:nq
            series["f(probe $q)"] = F[:, :, q] ./ u
        end
        series["sigma2"] = S ./ u^2
        return series, Dict{String, Any}(),
            Dict{String, Any}(String(k) => [caps[c][k] for c in 1:nchains] for k in keys(caps[1]))
    elseif data.mode == "vc"
        fit = bart_soft_varying(data.X, vec(data.Z), data.y; tree..., k = Float64(m["k"]), run...)
        V = varying_coefficients(fit, data.probes)
        for q in 1:nq
            series["f(alpha, probe $q)"] = permutedims(reshape(V[:, q, 1], nsave, nchains)) ./ u
            series["f(beta, probe $q)"] = permutedims(reshape(V[:, q, 2], nsave, nchains)) ./ u
        end
        series["sigma2"] = chains_by_draws(fit.sigma .^ 2) ./ u^2
        return series, Dict{String, Any}(
                "intercept" => Dict(
                    String(k) => v
                    for (k, v) in fit.intercept.acceptance
                )
            ), _caps(proposal_cap_events(fit))
    elseif data.mode == "gs"
        fit = bart_soft_partial_linear(data.X, data.Z, data.y; tree..., k = Float64(m["k"]), run...)
        mu = predict(fit, data.probes, data.Zp; draws = true)
        for q in 1:nq
            series["f(mu, probe $q)"] = chains_by_draws(mu[:, :, q]) ./ u
        end
        series["sigma2"] = chains_by_draws(fit.sigma .^ 2) ./ u^2
        for j in axes(data.Z, 2)
            series["coefficient[z$j]"] = chains_by_draws(fit.coefficients[:, :, j])
        end
        return series, Dict{String, Any}(String(k) => v for (k, v) in fit.forest.acceptance),
            _caps(proposal_cap_events(fit))
    end
    error("unknown mode $(data.mode)")
end

# Cap events as JSON: by kind, one count per chain (and by ensemble for the
# varying-coefficient model).
_caps(e::AbstractDict) = Dict{String, Any}(String(k) => v for (k, v) in e)
_caps(e::NamedTuple) = Dict{String, Any}(String(k) => _caps(v) for (k, v) in pairs(e))

# ─── The engine's side ──────────────────────────────────────────────────────

function _tsv(path, A)
    return open(path, "w") do io
        for row in eachrow(A)
            println(io, join((repr(Float64(x)) for x in row), '\t'))
        end
    end
end

"""
Start the engine's chains as at most `processes` R processes (chains split
into contiguous blocks; each chain's seed depends on its index only). Returns
the processes and their logs; `collect_engine` waits for them and reads the
draws.
"""
function start_engine(data, plan, seed_label, dir; processes::Int = 4)
    prepare_engine(data, plan, seed_label, dir)
    chains = Int(plan["chains"])
    k = min(processes, chains)
    blocks = [((i - 1) * chains ÷ k + 1, i * chains ÷ k) for i in 1:k]
    return [launch_engine(dir, a, b) for (a, b) in blocks]
end

"""
Write the inputs of the engine's adapter (data, probes, settings) to `dir`.
"""
function prepare_engine(data, plan, seed_label, dir)
    mkpath(dir)
    m = data.model
    _tsv(joinpath(dir, "X.tsv"), data.X)
    _tsv(joinpath(dir, "y.tsv"), reshape(Float64.(data.y), :, 1))
    _tsv(joinpath(dir, "probes.tsv"), data.probes)
    _tsv(joinpath(dir, "w.tsv"), reshape(data.w, :, 1))
    if data.mode in ("vc", "gs")
        _tsv(joinpath(dir, "z.tsv"), data.Z)
        _tsv(joinpath(dir, "zprobes.tsv"), data.Zp)
    end
    mode = data.mode == "embedded_weighted" ? "forest_weighted" : data.mode
    settings = Pair{String, Any}[
        "mode" => mode, "burn" => plan["burn"],
        "thin" => plan["thin"], "nsave" => plan["nsave"], "seed_label" => seed_label,
        "ntrees" => m["ntrees"], "sigma_hat" => repr(sigma_hat(data)),
    ]
    for key in (
            "gamma", "beta", "width", "tau_rate", "sigma_mu", "temperature", "k",
            "num_tree_prob",
        )
        haskey(m, key) && push!(settings, key => repr(Float64(m[key])))
    end
    for key in ("update_tau", "update_tau_mean", "update_beta", "update_gamma", "weighted")
        push!(settings, key => string(get(m, key, false)))
    end
    push!(settings, "update_sigma_mu" => string(get(m, "update_sigma_mu", true)))
    open(joinpath(dir, "settings.tsv"), "w") do io
        for (key, value) in settings
            println(io, key, '\t', value)
        end
    end
    return dir
end

"""
Start one R process for the engine's chains `a..b` on the inputs in `dir`;
it writes `draws_<a>.tsv` and `realized_<a>.tsv` there.
"""
function launch_engine(dir, a::Int, b::Int)
    executable = OracleRunner.rscript()
    log = joinpath(dir, "log_$a.txt")
    command = setenv(
        `$executable --no-save --no-restore $SCRIPT $dir $a $b`,
        OracleRunner.adapter_environment()
    )
    process = Base.run(
        pipeline(ignorestatus(command); stdout = log, stderr = log);
        wait = false
    )
    return (process = process, first = a, log = log)
end

function collect_engine(data, plan, dir, jobs)
    for job in jobs
        wait(job.process)
        success(job.process) || error("softbart_addendum1.R failed:\n" * read(job.log, String))
    end
    return read_engine(data, plan, dir, [job.first for job in jobs], Int(plan["chains"]))
end

"""
Read the engine's draws from the files `draws_<f>.tsv` for `f` in `firsts`,
which together hold `chains` chains (rows of the series in file order).
"""
function read_engine(data, plan, dir, firsts, chains::Int)
    header = nothing
    values = Vector{Vector{Float64}}()
    realized = Dict{String, String}()
    for first in sort(firsts)
        lines = readlines(joinpath(dir, "draws_$first.tsv"))
        header = split(lines[1], '\t')
        for line in lines[2:end]
            push!(values, parse.(Float64, replace.(split(line, '\t'), "NA" => "NaN")))
        end
        for line in readlines(joinpath(dir, "realized_$first.tsv"))
            parts = split(line, '\t')
            realized[String(parts[1])] = String(strip(parts[2]))
        end
    end
    nsave = Int(plan["nsave"])
    length(values) == chains * nsave || error("the engine returned $(length(values)) draws")
    col(name) = (
        c = findfirst(==(name), header); c === nothing && error("no column $name");
        permutedims(reshape([row[c] for row in values], nsave, chains))
    )
    m = data.model
    u = unit(data)
    nq = size(data.probes, 1)
    series = Dict{String, Matrix{Float64}}()
    if data.mode in ("softbart", "forest_ntrees", "embedded_weighted")
        for q in 1:nq
            series["f(probe $q)"] = col("probe_$q") ./ u
        end
        series["sigma2"] = col("sigma") .^ 2 ./ u^2
        if data.mode == "softbart"
            T = Int(m["ntrees"])
            G = size(data.X, 2)
            total = zeros(chains, nsave)
            for j in 1:G
                cj = col("count_$j")
                series["variable_count[x$j]"] = cj
                total .+= cj
            end
            series["tree_size"] = 1 .+ total ./ T
            m["update_gamma"] && (series["tree_alpha"] = col("gamma"))
            m["update_beta"] && (series["tree_beta"] = col("beta"))
            m["update_tau_mean"] && (series["bandwidth_rate"] = col("tau_rate"))
        elseif data.mode == "forest_ntrees"
            series["ntrees"] = round.(col("num_tree"))
            realized["ntrees_recovery_max_offset"] =
                string(maximum(abs, col("num_tree") .- round.(col("num_tree"))))
        end
    elseif data.mode == "vc"
        for q in 1:nq
            series["f(alpha, probe $q)"] = col("alpha_$q") ./ u
            series["f(beta, probe $q)"] = col("beta_$q") ./ u
        end
        series["sigma2"] = col("sigma") .^ 2 ./ u^2
    elseif data.mode == "gs"
        for q in 1:nq
            series["f(mu, probe $q)"] = col("mu_$q") ./ u
        end
        series["sigma2"] = col("sigma") .^ 2 ./ u^2
        for j in axes(data.Z, 2)
            series["coefficient[z$j]"] = col("b_$j")
        end
    end
    return series, realized
end

# ─── The screen ─────────────────────────────────────────────────────────────

function margin_for(name::AbstractString, margins::AbstractDict)
    for (prefix, key) in (
            ("sigma2", "sigma2"), ("f(", "mean_function_probe"),
            ("tree_size", "tree_size"), ("variable_count", "variable_counts"),
            ("tree_alpha", "tree_alpha"), ("tree_beta", "tree_beta"),
            ("bandwidth_rate", "bandwidth_rate"), ("ntrees", "ntrees"),
            ("coefficient", "coefficient"),
        )
        startswith(name, prefix) && return Float64(margins[key])
    end
    error("no margin is declared for the functional $name")
end

function compare(a, b, margins, policy)
    rows = Any[]
    for name in sort(collect(keys(a)))
        haskey(b, name) || continue
        sa = OracleRunner.summarize(a[name])
        sb = OracleRunner.summarize(b[name])
        r = OracleRunner.screen(sa, sb, margin_for(name, margins), policy)
        push!(
            rows, Dict{String, Any}(
                "functional" => name,
                "delta" => OracleRunner._json_number(r.delta),
                "combined_mcse" => OracleRunner._json_number(r.se), "margin" => r.margin,
                "bound" => OracleRunner._json_number(r.bound),
                "statistic" => OracleRunner._json_number(r.statistic), "verdict" => r.verdict,
                "package" => OracleRunner._summary_dict(sa),
                "softbart" => OracleRunner._summary_dict(sb)
            )
        )
    end
    verdicts = [row["verdict"] for row in rows]
    overall = isempty(rows) ? "inconclusive" : "fail" in verdicts ? "fail" :
        all(==("pass"), verdicts) ? "pass" : "inconclusive"
    return Dict{String, Any}(
        "a" => "package", "b" => "softbart", "verdict" => overall,
        "functionals" => rows,
        "counts" => Dict(v => count(==(v), verdicts) for v in unique(verdicts))
    )
end

"""
Run one workload with one plan: both sides (the engine's R processes run
while the package samples), the screen and the realized settings.
"""
function compare_workload(
        entry, plan_name, seed_label, dir; manifest = manifest(),
        processes::Int = 4
    )
    plan = merge(manifest[plan_name], get(get(entry, "plans", Dict()), plan_name, Dict()))
    margins = Dict{String, Any}(manifest["margins"])
    haskey(entry, "margins") && merge!(margins, entry["margins"])
    data = workload(entry)
    policy = Dict{String, Any}(manifest["policy"])
    wdir = joinpath(dir, entry["id"])
    t0 = time()
    jobs = start_engine(data, plan, seed_label, wdir; processes)
    package, accept, caps = run_package(data, plan, seed_label)
    t_package = time() - t0
    engine, realized = collect_engine(data, plan, wdir, jobs)
    t_all = time() - t0
    return Dict{String, Any}(
        "workload" => entry["id"], "plan" => plan_name,
        "seed_label" => seed_label, "chains" => plan["chains"], "burn" => plan["burn"],
        "thin" => plan["thin"], "nsave" => plan["nsave"], "data_sha256" => data.digest,
        "sigma_hat" => sigma_hat(data), "unit" => unit(data), "realized" => realized,
        "package_acceptance" => accept, "package_proposal_cap_events" => caps,
        "comparisons" => Dict("package_vs_engine" => compare(package, engine, margins, policy)),
        "expected" => entry["expected"], "package_seconds" => round(t_package; digits = 1),
        "seconds" => round(t_all; digits = 1)
    )
end

end # module
