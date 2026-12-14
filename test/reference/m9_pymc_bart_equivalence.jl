# The M9 equivalence screen of the package's particle Gibbs (src/pgbart.jl)
# against PyMC-BART 0.13.1 (test/reference/m9-pymc-bart-manifest.json):
# workload generators, both sides of each comparison and the screen. Used by
# the short plan in test/reference/test_m9_pymc_bart_oracles.jl and by the
# long runs of test/reference/run_m9_pymc_bart_equivalence.jl.
#
# PyMC-BART is run as a black box through its public interface
# (adapters/pymc_bart.py, in the virtual environment of
# setup_pymc_bart.sh); its source is not read (clean room, licensing page).
# The functionals are named so that OracleRunner.margin_for finds their
# margins: "f(...)" and "sigma2".

module M9PyMCEquivalence

using BayesianAdditiveRegressionTrees
using JSON
using SHA
using StableRNGs: StableRNG
using ..OracleRunner

const BART = BayesianAdditiveRegressionTrees
const HERE = @__DIR__
const MANIFEST_PATH = joinpath(HERE, "m9-pymc-bart-manifest.json")
const ADAPTER = joinpath(HERE, "adapters", "pymc_bart.py")
const PINNED = "0.13.1"

manifest() = JSON.parsefile(MANIFEST_PATH)

"The Python of the PyMC-BART environment: `BART_PYMC_BART_PYTHON`, else the venv of setup_pymc_bart.sh."
function python()
    configured = get(ENV, "BART_PYMC_BART_PYTHON", "")
    isempty(configured) || return configured
    return joinpath(HERE, ".env", "pymc-bart-venv", "bin", "python")
end

"The installed PyMC-BART version, or `nothing`."
function engine_version()
    executable = python()
    isfile(executable) || return nothing
    try
        return readchomp(
            pipeline(
                `$executable -I -c "import pymc_bart; print(pymc_bart.__version__)"`;
                stderr = devnull
            )
        )
    catch
        return nothing
    end
end

available() = engine_version() == PINNED

digest(values...) = bytes2hex(sha256(join((join(string.(vec(v)), ',') for v in values), ';')))

# ─── Workloads ──────────────────────────────────────────────────────────────

const PROBES = [0.1 0.5; 0.3 0.2; 0.5 0.5; 0.7 0.8; 0.9 0.5]

latent(kind, x) = kind == "gaussian" ? 2 * sin(pi * x[1]) + (x[2] - 0.5) :
    kind == "poisson" ? 1 + 0.8 * sin(2pi * x[1]) + 0.5 * x[2] :
    kind == "bernoulli" ? 1.5 * sin(2pi * x[1]) + (x[2] - 0.5) :
    error("unknown kind $kind")

function _poisson(rng, rate)
    # Inversion; rates here are below 20.
    u = rand(rng)
    k = 0
    p = exp(-rate)
    c = p
    while u > c
        k += 1
        p *= rate / k
        c += p
    end
    return k
end

function _data(kind, seed, n)
    rng = StableRNG(seed)
    X = rand(rng, n, 2)
    f = [latent(kind, view(X, i, :)) for i in 1:n]
    y = kind == "gaussian" ? f .+ 0.5 .* randn(rng, n) :
        kind == "poisson" ? Float64[_poisson(rng, exp(v)) for v in f] :
        Float64[rand(rng) < 1 / (1 + exp(-v)) for v in f]
    return X, y, copy(PROBES)
end

"""
The data of a workload entry, with the digest of the generated data checked
against the manifest (`check = false` only to compute it for a declaration).
"""
function workload(entry; check::Bool = true)
    kind = entry["kind"]
    X, y, probes = _data(kind, Int(entry["generator_seed"]), Int(entry["n"]))
    d = digest(X, y, probes)
    check && d != entry["data_sha256"] && error(
        "the generated data of $(entry["id"]) have " *
            "digest $d, the manifest declares $(entry["data_sha256"])"
    )
    return (kind = kind, X = X, y = y, probes = probes, digest = d, model = entry["model"])
end

# The leaf scale of the package's prior, by the manifest's formula.
function leaf_sd(data)
    model = data.model
    m = Int(model["ntrees"])
    k = Float64(model["k"])
    if data.kind == "gaussian"
        return (maximum(data.y) - minimum(data.y)) / (2k * sqrt(m))
    elseif data.kind == "poisson"
        z = log.(data.y .+ 1)
        return (maximum(z) - minimum(z)) / (2k * sqrt(m))
    else
        return 3 / (k * sqrt(m))
    end
end

# The offset of the package's model, by the manifest: the latent function is
# offset + sum of trees, the trees' prior centred at zero.
function offset(data)
    ybar = sum(data.y) / length(data.y)
    return data.kind == "gaussian" ? ybar :
        data.kind == "poisson" ? log(ybar) : log(ybar / (1 - ybar))
end

function loglikelihood(data, sigma2)
    y = data.y
    c = offset(data)
    if data.kind == "gaussian"
        return mu -> -sum(abs2, y .- c .- mu) / (2 * sigma2)
    elseif data.kind == "poisson"
        return mu -> sum(y[i] * (c + mu[i]) - exp(c + mu[i]) for i in eachindex(y))
    else
        # Bernoulli with a logit link: y eta - log(1 + exp(eta)), stably.
        return mu -> sum(
            begin
                eta = c + mu[i]
                y[i] * eta - (eta > 0 ? eta + log1p(exp(-eta)) : log1p(exp(eta)))
            end for i in eachindex(y)
        )
    end
end

# ─── The package's side ─────────────────────────────────────────────────────

function run_package(data, plan, seed_label)
    model = data.model
    chains, burn = Int(plan["chains"]), Int(plan["burn"])
    thin, nsave = Int(plan["thin"]), Int(plan["nsave"])
    m = Int(model["ntrees"])
    sd = leaf_sd(data)
    nq = size(data.probes, 1)
    f = zeros(chains, nsave, nq)
    sigma2 = zeros(chains, nsave)
    kept = zeros(chains)
    gaussian = data.kind == "gaussian"
    a, b = gaussian ? (Float64(model["sigma2_shape"]), Float64(model["sigma2_scale"])) :
        (NaN, NaN)
    n = length(data.y)
    Threads.@threads for c in 1:chains
        rng = BART._chain_rng(UInt64(seed_label), c)
        outer = BART._chain_rng(UInt64(seed_label) + UInt64(1_000_003), c)
        v = gaussian ? b / (a + 1) : NaN       # the prior mode
        s = ParticleGibbsSampler(
            data.X, loglikelihood(data, v); leaf_sd = sd, ntrees = m,
            alpha = Float64(model["alpha"]), beta = Float64(model["beta"]),
            nparticles = Int(model["nparticles"]), rng = rng
        )
        function step!()
            sample!(s, 1)
            if gaussian
                # Inverse-gamma prior InverseGamma(a, b) on sigma2: conjugate.
                ssr = sum(abs2, data.y .- offset(data) .- s.mu)
                v = (b + ssr / 2) / BART._rand_gamma(outer, a + n / 2)
                set_loglikelihood!(s, loglikelihood(data, v))
            end
        end
        for _ in 1:burn
            step!()
        end
        for d in 1:nsave
            for _ in 1:thin
                step!()
            end
            f[c, d, :] = offset(data) .+ predict(s, data.probes)
            sigma2[c, d] = v
        end
        kept[c] = s.nkept / s.nupdates
    end
    series = Dict{String, Matrix{Float64}}()
    for q in 1:nq
        series["f(probe $q)"] = f[:, :, q]
    end
    gaussian && (series["sigma2"] = sigma2)
    return series, (leaf_sd = sd, kept_fraction = sum(kept) / chains)
end

# ─── The engine's side ──────────────────────────────────────────────────────

function run_engine(data, plan, seed_label, dir)
    mkpath(dir)
    model = data.model
    chains = Int(plan["chains"])
    seeds = [(seed_label % 2_000_000) * 1000 + c for c in 1:chains]
    request = Dict{String, Any}(
        "kind" => data.kind, "X" => [collect(r) for r in eachrow(data.X)],
        "y" => data.y, "probes" => [collect(r) for r in eachrow(data.probes)],
        "ntrees" => model["ntrees"], "alpha" => model["alpha"], "beta" => model["beta"],
        "nparticles" => model["nparticles"], "batch" => model["engine_batch"],
        "chains" => chains, "burn" => plan["burn"], "thin" => plan["thin"],
        "nsave" => plan["nsave"], "seeds" => seeds
    )
    if data.kind == "gaussian"
        request["sigma2_shape"] = model["sigma2_shape"]
        request["sigma2_scale"] = model["sigma2_scale"]
    end
    request_path = joinpath(dir, "request.json")
    result_path = joinpath(dir, "result.json")
    open(io -> JSON.print(io, request), request_path, "w")
    executable = python()
    log = IOBuffer()
    process = Base.run(
        pipeline(
            ignorestatus(`$executable -I $ADAPTER $request_path $result_path`);
            stdout = log, stderr = log
        )
    )
    success(process) || error("pymc_bart.py failed:\n" * String(take!(log)))
    result = JSON.parsefile(result_path)
    nq = size(data.probes, 1)
    nsave = Int(plan["nsave"])
    draws = result["f"]            # chains x draws x probes
    series = Dict{String, Matrix{Float64}}()
    for q in 1:nq
        series["f(probe $q)"] = [Float64(draws[c][d][q]) for c in 1:chains, d in 1:nsave]
    end
    if data.kind == "gaussian"
        series["sigma2"] = [Float64(result["sigma2"][c][d]) for c in 1:chains, d in 1:nsave]
    end
    return series, result["realized"]
end

"""
Run one workload with one plan: both sides, the screen and the realized
settings. Returns a Dict for a summary.
"""
function compare_workload(entry, plan_name, seed_label, dir; manifest = manifest())
    plan = merge(manifest[plan_name], get(get(entry, "plans", Dict()), plan_name, Dict()))
    margins = Dict{String, Any}(plan["margins"])
    haskey(entry, "margins") && haskey(entry["margins"], plan_name) &&
        merge!(margins, entry["margins"][plan_name])
    data = workload(entry)
    policy = Dict{String, Any}(manifest["policy"])
    package, info = run_package(data, plan, seed_label)
    engine, realized = run_engine(data, plan, seed_label, joinpath(dir, entry["id"]))
    comparison = OracleRunner.compare(
        package, collect(engine), margins, policy;
        label_a = "package", label_b = "pymc_bart"
    )
    return Dict{String, Any}(
        "workload" => entry["id"], "plan" => plan_name,
        "seed_label" => seed_label, "chains" => plan["chains"], "burn" => plan["burn"],
        "thin" => plan["thin"], "nsave" => plan["nsave"], "realized" => realized,
        "package_leaf_sd" => info.leaf_sd, "package_kept_fraction" => info.kept_fraction,
        "comparisons" => Dict("package_vs_engine" => comparison),
        "expected" => entry["expected"]
    )
end

end # module
