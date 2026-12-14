# The black-box screen of test/reference/bcf-stochtree-manifest.json: the
# completed bcf (treatment intercept, probit, treatment matrix, random
# effects, variance forest; decision 0021 item 3) against StochTree 0.4.5's
# R bcf(). Run outside `Pkg.test()`:
#
#     julia +1.13 --project=test/reference/runner -e 'using Pkg; Pkg.instantiate()'
#     julia +1.13 -t 8 --project=test/reference/runner test/reference/run_bcf_stochtree_screen.jl [label]
#
# The engine is looked for in $BART_REFERENCE_DIR/r-lib (default
# test/reference/.env/r-lib). Writes
# test/reference/results/summary-bcf-stochtree-<label>.json (label "original"
# by default). The work directories with the data and the engine's output go
# to test/reference/results/records/bcf-stochtree/ (git-ignored). Every
# margin, length, seed and rule is the manifest's; nothing here chooses one.
#
# Labels: "original" (the declared run, every workload, nsave = 1000) and
# "amendment1" (the manifest's amendment 1: the workloads treatment_matrix
# and variance_forest with nsave = 8000). The environment variable
# BCF_SCREEN_WORKLOADS (comma-separated ids) limits a run further.

using BayesianAdditiveRegressionTrees
using JSON
using StableRNGs
using Statistics

const BART = BayesianAdditiveRegressionTrees
const HERE = @__DIR__
const MANIFEST = JSON.parsefile(joinpath(HERE, "bcf-stochtree-manifest.json"))
const LABEL = isempty(ARGS) ? "original" : ARGS[1]
LABEL in ("original", "amendment1") || error("unknown label $LABEL")
const SEEDS = 1:8
# Amendment 1 of the manifest: nsave 1000 -> 8000 for two workloads.
const NBURN, NSAVE, NCHAINS = 500, LABEL == "amendment1" ? 8000 : 1000, 8
const LABEL_WORKLOADS = LABEL == "amendment1" ? ["treatment_matrix", "variance_forest"] :
    nothing
const NTREES_MU, NTREES_TAU, NTREES_VARIANCE = 50, 20, 20

reference_library() = joinpath(get(ENV, "BART_REFERENCE_DIR", joinpath(HERE, ".env")), "r-lib")

# --- Data (the manifest's generators) ---------------------------------------

propensity_of(x1) = 0.2 .+ 0.6 .* x1

function workload_data(id, seed)
    rng = StableRNG(seed)
    if id == "intercept"
        n = 400
        x1, x2, u, e = rand(rng, n), rand(rng, n), rand(rng, n), randn(rng, n)
        ps = propensity_of(x1)
        z = Float64.(u .< ps)
        y = 2 .* sin.(2pi .* x1) .+ x2 .+ (1 .+ x2) .* z .+ 0.5 .* e
        return (; x1, x2, z1 = z, z2 = zeros(n), y, pi = ps, g = zeros(Int, n))
    elseif id in ("probit", "probit_intercept")
        n = 500
        x1, x2, u, e = rand(rng, n), rand(rng, n), rand(rng, n), randn(rng, n)
        ps = propensity_of(x1)
        z = Float64.(u .< ps)
        latent = sin.(2pi .* x1) .- 0.25 .+ (0.5 .+ 0.5 .* x2) .* z .+ e
        y = Float64.(latent .> 0)
        return (; x1, x2, z1 = z, z2 = zeros(n), y, pi = ps, g = zeros(Int, n))
    elseif id in ("treatment_matrix", "treatment_matrix_intercept")
        n = 400
        x1, x2, z1, z2, e = rand(rng, n), rand(rng, n), rand(rng, n), randn(rng, n),
            randn(rng, n)
        y = 2 .* sin.(2pi .* x1) .+ (1 .+ x1) .* z1 .+ (x2 .- 1) .* z2 .+ 0.5 .* e
        return (; x1, x2, z1, z2, y, pi = fill(NaN, n), g = zeros(Int, n))
    elseif id == "random_effects"
        n = 400
        x1, x2, u, e = rand(rng, n), rand(rng, n), rand(rng, n), randn(rng, n)
        g = mod1.(1:n, 5)
        effect = [-1.0, -0.5, 0.0, 0.5, 1.0]
        ps = propensity_of(x1)
        z = Float64.(u .< ps)
        y = sin.(2pi .* x1) .+ effect[g] .+ (1 .+ x2) .* z .+ 0.5 .* e
        return (; x1, x2, z1 = z, z2 = zeros(n), y, pi = ps, g)
    elseif id == "variance_forest"
        n = 500
        x1, x2, u, e = rand(rng, n), rand(rng, n), rand(rng, n), randn(rng, n)
        z = Float64.(u .< 0.5)
        y = sin.(2pi .* x1) .+ (1 .+ x2) .* z .+ (0.25 .+ 0.75 .* x1) .* e
        return (; x1, x2, z1 = z, z2 = zeros(n), y, pi = fill(NaN, n), g = zeros(Int, n))
    end
    error("unknown workload $id")
end

# --- Probes --------------------------------------------------------------------

# (id, kind, treatment column, x1, x2) for every functional at a probe.
function workload_probes(workload)
    ids = [f["id"] for f in workload["functionals"]]
    probes = Tuple{String, String, Int, Float64, Float64}[]
    for id in ids
        m = match(r"^(mu|cate|cate1|cate2|p0|p1|csd)_x([0-9.]+)$", id)
        m === nothing && continue
        kind, v = m.captures[1], parse(Float64, m.captures[2])
        if kind == "mu" || kind == "p0" || kind == "p1" || kind == "csd"
            push!(probes, (id, kind, 1, v, 0.5))
        elseif kind == "cate" || kind == "cate2"
            push!(probes, (id, "cate", kind == "cate2" ? 2 : 1, 0.5, v))
        else # cate1: the first column's effect varies with x1
            push!(probes, (id, "cate", 1, v, 0.5))
        end
    end
    return probes
end

# --- Settings -------------------------------------------------------------------

settings_of(w) = w["settings"]
has_pi(w) = settings_of(w)["propensity"] == "prognostic"
is_probit(w) = settings_of(w)["outcome"] == "probit"
has_tau0(w) = settings_of(w)["tau0"]
ncols(w) = get(settings_of(w), "treatment_columns", 1)
has_rfx(w) = haskey(settings_of(w), "groups")
has_variance(w) = haskey(settings_of(w), "ntrees_variance")

treatment(w, data) = ncols(w) == 1 ? data.z1 : hcat(data.z1, data.z2)
covariates(data) = hcat(data.x1, data.x2)
prognostic_covariates(w, data) = has_pi(w) ? hcat(data.x1, data.x2, data.pi) : covariates(data)

# The package's noise prior for the variance-forest workload: nu = 1e6 and
# sigest chosen so that lambda s^2 / var(y) = 1 (manifest, conversion).
function variance_noise(w, data)
    X = prognostic_covariates(w, data)
    nu = 1.0e6
    first = BARTSampler(
        X, data.y; ntrees = NTREES_MU, k = 2.0, nu = nu, sigest = std(data.y),
        seed = 1
    )
    r = first.model.lambda * Float64(first.data.transform.scale)^2 / var(data.y)
    sigest = std(data.y) / sqrt(r)
    second = BARTSampler(
        X, data.y; ntrees = NTREES_MU, k = 2.0, nu = nu, sigest = sigest,
        seed = 1
    )
    r2 = second.model.lambda * Float64(second.data.transform.scale)^2 / var(data.y)
    abs(r2 - 1) < 1.0e-8 || error("variance-forest noise calibration: lambda s^2 / var(y) = $r2")
    return (; nu, sigest, sigma2_init = r2)
end

function package_fit(w, data)
    kw = Dict{Symbol, Any}(
        :ntrees_mu => NTREES_MU, :ntrees_tau => NTREES_TAU, :nburn => NBURN,
        :nsave => NSAVE, :nchains => NCHAINS, :seed => w["package_seed"]
    )
    is_probit(w) && (kw[:outcome] = ProbitOutcome())
    has_tau0(w) && (kw[:treatment_intercept] = true)
    has_rfx(w) && (kw[:groups] = data.g)
    if has_variance(w)
        noise = variance_noise(w, data)
        kw[:ntrees_variance] = NTREES_VARIANCE
        kw[:nu] = noise.nu
        kw[:sigest] = noise.sigest
    end
    return bcf(
        covariates(data), treatment(w, data), data.y;
        propensity = has_pi(w) ? data.pi : nothing, kw...
    )
end

# The engine's matched settings (manifest, conversion), from the package's
# own samplers and fit.
function engine_settings(w, data, fit)
    X = prognostic_covariates(w, data)
    vy = var(data.y)
    S = Pair{String, Any}[
        "outcome" => settings_of(w)["outcome"],
        "propensity" => settings_of(w)["propensity"], "treatment_columns" => ncols(w),
        "ntrees_mu" => NTREES_MU, "ntrees_tau" => NTREES_TAU,
        "tau0" => has_tau0(w) ? "true" : "false", "rfx" => has_rfx(w) ? "true" : "false",
        "ntrees_variance" => has_variance(w) ? NTREES_VARIANCE : 0,
    ]
    if is_probit(w)
        mu = BARTSampler(
            X, data.y; ntrees = NTREES_MU, k = 2.0, outcome = ProbitOutcome(),
            seed = 1
        )
        Float64(mu.data.transform.scale) == 1.0 || error("probit transform scale is not one")
        push!(
            S, "leaf_mu" => Float64(mu.tau2), "leaf_tau" => "delta_max_default",
            "package_leaf_tau" => BART._bcf_delta_max_leaf_variance(0.9, NTREES_TAU)
        )
        if has_tau0(w)
            V0 = BART._bcf_tau0_default_variance(data.y)
            isapprox(fit.tau0_prior_variance, V0; rtol = 1.0e-12) ||
                error("tau0 prior variance $(fit.tau0_prior_variance) != $V0")
            push!(S, "tau0_prior_var" => V0)
        end
        return S
    end
    kwnoise = (;)
    if has_variance(w)
        noise = variance_noise(w, data)
        kwnoise = (; nu = noise.nu, sigest = noise.sigest)
    end
    mu = BARTSampler(X, data.y; ntrees = NTREES_MU, k = 2.0, seed = 1, kwnoise...)
    s = Float64(mu.data.transform.scale)
    s == Float64(fit.mu_data.transform.scale) || error("the fit's response scale differs")
    conv = s^2 / vy
    tau = BasisSampler(
        covariates(data), data.y, treatment(w, data); ntrees = NTREES_TAU,
        k = 2.0, alpha = 0.25, beta = 3.0, sigest = mu.sigest, seed = 1
    )
    L = tau.leaf_covariance
    all(L[i, j] == (i == j ? L[1, 1] : 0.0) for i in axes(L, 1), j in axes(L, 2)) ||
        error("the treatment leaf covariance is not a multiple of the identity")
    push!(S, "leaf_mu" => Float64(mu.tau2) * conv, "leaf_tau" => L[1, 1] * conv)
    nu, lambda = mu.model.nu, mu.model.lambda
    if has_variance(w)
        push!(
            S, "sigma2_init" => lambda * conv, "variance_shape" => fit.variance_prior[1],
            "variance_scale" => fit.variance_prior[2]
        )
    else
        push!(S, "sigma2_shape" => nu / 2, "sigma2_scale" => nu * lambda * conv / 2)
    end
    if has_tau0(w)
        V0 = BART._bcf_tau0_default_variance(data.y)
        isapprox(fit.tau0_prior_variance * s^2, V0; rtol = 1.0e-12) ||
            error("tau0 prior variance $(fit.tau0_prior_variance * s^2) != $V0")
        push!(S, "tau0_prior_var" => V0 / vy)
    end
    has_rfx(w) && push!(S, "rfx_shape" => 1.0, "rfx_scale" => 1.0 * conv)
    return S
end

# --- The package's functionals -------------------------------------------------------

chain_means(draws::AbstractVector) = vec(mean(reshape(draws, NSAVE, NCHAINS); dims = 1))
chain_means(draws::AbstractMatrix) = vec(mean(draws; dims = 1))   # nsave x nchains

function package_values(w, data, fit)
    V = Dict{String, Vector{Float64}}()
    q = ncols(w)
    probes = workload_probes(w)
    for (id, kind, col, x1, x2) in probes
        P = [x1 x2]
        pr = has_pi(w) ? propensity_of([x1]) : nothing
        if kind == "mu" || kind == "p0" || kind == "p1"
            zval = kind == "p1" ? 1.0 : 0.0
            Z = q == 1 ? [zval] : fill(zval, 1, q)
            d = predict(fit, P, Z; propensity = pr, draws = true)   # nsave x nchains x 1
            V[id] = chain_means(d[:, :, 1])
        elseif kind == "cate"
            c = cate(fit, P)
            V[id] = chain_means(q == 1 ? c[1, :] : c[1, col, :])
        elseif kind == "csd"
            v = conditional_variance(fit, P; propensity = nothing)
            V[id] = chain_means(sqrt.(v[1, :]))
        end
    end
    a = ate(fit)
    if q == 1
        V[is_probit(w) ? "ate_latent" : "ate"] = chain_means(a)
    else
        for j in 1:q
            V["ate$j"] = chain_means(a[:, j])
        end
    end
    if is_probit(w)
        n = length(data.y)
        X = covariates(data)
        p1 = predict(fit, X, ones(n); propensity = data.pi, draws = true)
        p0 = predict(fit, X, zeros(n); propensity = data.pi, draws = true)
        V["ate_prob"] = chain_means(dropdims(mean(p1 .- p0; dims = 3); dims = 3))
    end
    if has_tau0(w)
        s = Float64(fit.mu_data.transform.scale)
        if q == 1
            V["tau0"] = chain_means(fit.tau0[1, :] .* s)
        else
            for j in 1:q
                V["tau0_$j"] = chain_means(fit.tau0[j, :] .* s)
            end
        end
    end
    if !is_probit(w) && !has_variance(w)
        V["sigma"] = chain_means(fit.sigma)
    end
    if has_rfx(w)
        b = random_effects(fit)   # 1 x G x ndraws, groups in sorted label order
        G = size(b, 2)
        centered = b[1, :, :] .- mean(b[1, :, :]; dims = 1)
        for k in 1:G
            V["rfx_c$(fit.rfx_labels[k])"] = chain_means(centered[k, :])
        end
    end
    return V
end

# --- The engine ----------------------------------------------------------------------

function run_engine(work, w, data, settings)
    mkpath(work)
    open(joinpath(work, "settings.tsv"), "w") do io
        for (k, v) in settings
            println(io, k, '\t', v)
        end
        println(io, "seeds\t", join(SEEDS, ","))
        println(io, "nburn\t", NBURN)
        println(io, "nsave\t", NSAVE)
    end
    open(joinpath(work, "data.tsv"), "w") do io
        println(io, "x1\tx2\tz1\tz2\ty\tpi\tg")
        for i in eachindex(data.y)
            println(
                io, join(
                    (
                        repr(data.x1[i]), repr(data.x2[i]), repr(data.z1[i]),
                        repr(data.z2[i]), repr(data.y[i]), isnan(data.pi[i]) ? "NA" : repr(data.pi[i]),
                        data.g[i],
                    ), '\t'
                )
            )
        end
    end
    open(joinpath(work, "probes.tsv"), "w") do io
        println(io, "id\tkind\tcol\tx1\tx2\tpi")
        for (id, kind, col, x1, x2) in workload_probes(w)
            println(
                io, join(
                    (
                        id, kind, col, repr(x1), repr(x2),
                        has_pi(w) ? repr(only(propensity_of([x1]))) : "NA",
                    ), '\t'
                )
            )
        end
    end
    out = joinpath(work, "engine.tsv")
    env = copy(ENV)
    env["R_LIBS_USER"] = reference_library()
    env["R_LIBS_SITE"] = reference_library()
    delete!(env, "R_LIBS")
    env["OMP_NUM_THREADS"] = "1"
    run(setenv(`Rscript $(joinpath(HERE, "adapters", "stochtree_bcf.R")) $work $out`, env))
    values = Dict{String, Vector{Float64}}()
    for line in readlines(out)[2:end]
        _, f, v = split(line, '\t')
        push!(get!(values, String(f), Float64[]), parse(Float64, v))
    end
    return values
end

# --- Decision ------------------------------------------------------------------------

function margin(spec, package_value)
    spec isa Number && return Float64(spec)
    m = match(r"^(\d+) percent", spec)
    m === nothing && error("unknown margin $spec")
    return parse(Int, m.captures[1]) / 100 * abs(package_value)
end

function compare(p::Vector{Float64}, e::Vector{Float64}, m::Float64)
    length(p) == NCHAINS && length(e) == length(SEEDS) || error("wrong number of chains")
    d = mean(p) - mean(e)
    se = sqrt(var(p) / length(p) + var(e) / length(e))
    verdict = (abs(d) + 2se <= m && se <= m / 4) ? "pass" :
        (abs(d) - 2se > m ? "fail" : "inconclusive")
    return Dict(
        "package" => mean(p), "engine" => mean(e), "difference" => d, "se" => se,
        "margin" => m, "verdict" => verdict
    )
end

function main()
    isdir(reference_library()) || error("no reference R library at $(reference_library())")
    label = LABEL
    only_ids = haskey(ENV, "BCF_SCREEN_WORKLOADS") ?
        split(ENV["BCF_SCREEN_WORKLOADS"], ",") : LABEL_WORKLOADS
    records = joinpath(HERE, "results", "records", "bcf-stochtree", label)
    summary = Dict{String, Any}(
        "manifest" => "test/reference/bcf-stochtree-manifest.json",
        "label" => label, "engine" => "stochtree 0.4.5", "julia" => string(VERSION),
        "threads" => Threads.nthreads(), "nburn" => NBURN, "nsave" => NSAVE,
        "nchains" => NCHAINS, "engine_seeds" => collect(SEEDS), "workloads" => Any[]
    )
    byid = Dict(c["workload"] => c for c in MANIFEST["comparisons"])
    for w in MANIFEST["workloads"]
        id = w["id"]
        only_ids === nothing || id in only_ids || continue
        t0 = time()
        data = workload_data(id, w["data_seed"])
        fit = package_fit(w, data)
        P = package_values(w, data, fit)
        tp = time() - t0
        settings = engine_settings(w, data, fit)
        t1 = time()
        E = run_engine(joinpath(records, id), w, data, settings)
        te = time() - t1
        rows = Any[]
        println(
            stderr, id, " (package ", round(tp; digits = 1), " s, engine ",
            round(te; digits = 1), " s)"
        )
        for f in w["functionals"]
            fid = f["id"]
            (haskey(P, fid) && haskey(E, fid)) || error("functional $fid missing in an arm")
            r = compare(P[fid], E[fid], margin(f["margin"], mean(P[fid])))
            r["functional"] = fid
            push!(rows, r)
            println(
                stderr, "    ", rpad(fid, 12), " package ", round(r["package"]; digits = 4),
                " engine ", round(r["engine"]; digits = 4), " D ",
                round(r["difference"]; digits = 4), " SE ", round(r["se"]; digits = 4),
                " margin ", round(r["margin"]; digits = 4), " ", r["verdict"]
            )
        end
        verdicts = [r["verdict"] for r in rows]
        verdict = any(==("fail"), verdicts) ? "fail" :
            all(==("pass"), verdicts) ? "pass" : "inconclusive"
        c = byid[id]
        println(stderr, id, ": ", verdict, " (predicted ", c["predicted"], ")")
        push!(
            summary["workloads"], Dict(
                "id" => id, "predicted" => c["predicted"],
                "verdict" => verdict, "engine_settings" => Dict(settings),
                "package_seconds" => tp, "engine_seconds" => te,
                "arms" => Dict("P" => P, "E" => E), "functionals" => rows
            )
        )
    end
    path = joinpath(HERE, "results", "summary-bcf-stochtree-$label.json")
    open(io -> JSON.print(io, summary, 2), path, "w")
    return println(stderr, "wrote ", path)
end

main()
