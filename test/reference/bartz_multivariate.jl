# The M9 comparisons of the fixed-depth model with vector leaves
# (src/fixeddepth_mv.jl) with bartz 0.14.0, the engine it was ported from
# (design note parity/bartz-multivariate):
#
# - P0 kernel parity: bartz's deterministic multivariate functions (the
#   stabilized Cholesky factor, the leaf terms, the likelihood terms and
#   ratio, the leaf draw given its normal variates, the Wishart draw given its
#   Bartlett factor, the default priors of its interface) against the
#   package's, in Float32 on identical inputs, compared by ULP distance.
# - P2 statistical equivalence: independent chains of both on the workloads of
#   test/reference/bartz-multivariate-manifest.json, screened by its rule.
#
# bartz runs through test/reference/adapters/bartz_multivariate.py in the
# virtual environment of test/reference/setup_bartz.sh. Loading this file
# needs no engine. Requires the package, JSON, SHA, StableRNGs, LinearAlgebra
# and the OracleRunner and ParitySupport modules to be loaded, and the
# BartzFixedDepth module (bartz_fixed_depth.jl) for the engine location.

module BartzMultivariate

using BayesianAdditiveRegressionTrees
using JSON
using LinearAlgebra: cholesky, Symmetric, Diagonal
using SHA: sha256
using StableRNGs: StableRNG
using ..OracleRunner
using ..ParitySupport
using ..BartzFixedDepth: BartzFixedDepth

const BART = BayesianAdditiveRegressionTrees
const HERE = @__DIR__
const ADAPTER = joinpath(HERE, "adapters", "bartz_multivariate.py")
const MANIFEST_PATH = joinpath(HERE, "bartz-multivariate-manifest.json")

available() = BartzFixedDepth.available()

function run_adapter(command::AbstractString, request; dir = mktempdir())
    request_path = joinpath(dir, "$command-request.json")
    result_path = joinpath(dir, "$command-result.json")
    open(io -> JSON.print(io, request), request_path, "w")
    executable = BartzFixedDepth.python()
    run(
        pipeline(
            `$executable -I $ADAPTER $command $request_path $result_path`;
            stderr = stderr
        )
    )
    return JSON.parsefile(result_path)
end

f32bits(x::Float32) = Int(reinterpret(UInt32, x))
bitsf32(b) = reinterpret(Float32, UInt32(b))
f32matrix(bits) = Float32[bitsf32(bits[i][j]) for i in eachindex(bits), j in eachindex(bits[1])]
matrixbits(M::AbstractMatrix{Float32}) = [[f32bits(M[i, j]) for j in axes(M, 2)] for i in axes(M, 1)]

# ─── Workloads ──────────────────────────────────────────────────────────────

manifest() = JSON.parsefile(MANIFEST_PATH)

"""
    workload(entry) -> NamedTuple

The data of a manifest workload, from its generator: `X` (`n x p`), `Y`
(`n x K`), `kinds`, `probes` and the SHA-256 of the bytes of `X`, `Y` and
`probes` (to compare with the manifest's `data_sha256`).
"""
function workload(entry::AbstractDict)
    rng = StableRNG(entry["generator_seed"])
    id = entry["id"]
    if startswith(id, "mv_continuous")
        n, p = 300, 3
        X = rand(rng, n, p)
        f1 = 2 .* sin.(pi .* X[:, 1])
        f2 = X[:, 2] .+ (X[:, 1] .> 0.5)
        L = cholesky(Symmetric([0.25 0.1; 0.1 0.16])).L
        E = permutedims(L * randn(rng, 2, n))
        Y = hcat(f1, f2) .+ E
        kinds = [:continuous, :continuous]
        probes = [0.25 0.5 0.5; 0.75 0.2 0.5; 0.5 0.9 0.1]
    elseif startswith(id, "mixed")
        n, p = 400, 3
        X = rand(rng, n, p)
        f1 = 2 .* X[:, 1] .- 1 .+ X[:, 3]
        f2 = 1.5 .* (X[:, 2] .> 0.5) .- 0.75
        y1 = f1 .+ 0.3 .* randn(rng, n)
        y2 = Float64.(f2 .+ randn(rng, n) .> 0)
        Y = hcat(y1, y2)
        kinds = [:continuous, :binary]
        probes = [0.2 0.25 0.5; 0.8 0.75 0.5; 0.5 0.5 0.9]
    else
        error("unknown workload $id")
    end
    digest = bytes2hex(
        sha256(
            vcat(
                reinterpret(UInt8, vec(X)), reinterpret(UInt8, vec(Y)),
                reinterpret(UInt8, vec(probes))
            )
        )
    )
    return (X = X, Y = Y, kinds = kinds, probes = probes, data_sha256 = digest)
end

# ─── P0 kernel parity ───────────────────────────────────────────────────────

function rand_spd32(rng, K; scales = ones(K))
    A = randn(rng, K, K)
    M = A * A' + 0.3 * Diagonal(ones(K))
    D = Diagonal(scales)
    return Float32.(Symmetric(D * M * D))
end

"""
    p0_request(; seed = 1) -> Dict

Inputs for the P0 comparison, in Float32: random positive definite matrices
for the Cholesky factor (some with components on scales six orders apart,
some singular), random leaf problems (precisions, counts, residual sums and
normal variates), Wishart cases (degrees of freedom, scale and bartz key),
and the responses of the two manifest workloads for the default priors.
"""
function p0_request(; seed = 1)
    rng = StableRNG(seed)
    chol = Any[]
    for i in 1:80
        K = rand(rng, 2:4)
        scales = i % 4 == 0 ? exp.(7 .* randn(rng, K)) : ones(K)
        M = rand_spd32(rng, K; scales = scales)
        push!(chol, Dict("M" => matrixbits(M), "absolute_eps" => isodd(i)))
    end
    for K in 2:4
        v = randn(rng, K)
        M = Float32.(v * v')    # rank one: the shifted factor
        push!(chol, Dict("M" => matrixbits(M), "absolute_eps" => false))
    end
    leaf = Any[]
    for _ in 1:200
        K = rand(rng, 2:3)
        P = rand_spd32(rng, K) .* Float32(0.5 + 20rand(rng))
        Lambda = rand_spd32(rng, K) .* Float32(50 + 2000rand(rng))
        nl, nr = rand(rng, 0:60), rand(rng, 0:60)
        sl = Float32.(randn(rng, K) .* 3)
        sr = Float32.(randn(rng, K) .* 3)
        z = [Float32.(randn(rng, K)) for _ in 1:3]
        push!(
            leaf, Dict(
                "P" => matrixbits(P), "Lambda" => matrixbits(Lambda),
                "counts" => [nl, nr], "sl" => f32bits.(sl), "sr" => f32bits.(sr),
                "z" => [f32bits.(zq) for zq in z]
            )
        )
    end
    wishart = Any[]
    for i in 1:40
        K = rand(rng, 2:3)
        S = rand_spd32(rng, K) .* Float32(0.1 + 10rand(rng))
        df = Float32(K + 1 + 30rand(rng))
        push!(
            wishart, Dict(
                "scale_inv" => matrixbits(S), "df" => f32bits(df),
                "seed" => 1000 + i
            )
        )
    end
    priors = Any[]
    m = manifest()
    for entry in m["workloads"]
        w = workload(entry)
        model = entry["model"]
        Y32 = Float32.(w.Y)
        push!(
            priors, Dict(
                "y" => [Y32[:, j] for j in axes(Y32, 2)],
                "outcome_types" => String.(w.kinds), "k" => model["k"],
                "ntrees" => model["ntrees"], "sigma_df" => model["sigma_df"],
                "sigma_mu_df" => model["sigma_mu_df"]
            )
        )
        if any(==(:binary), w.kinds)
            b = Y32[:, findall(==(:binary), w.kinds)]
            b = hcat(b, b)
            push!(
                priors, Dict(
                    "y" => [b[:, j] for j in axes(b, 2)],
                    "outcome_types" => ["binary", "binary"], "k" => model["k"],
                    "ntrees" => model["ntrees"], "sigma_df" => model["sigma_df"],
                    "sigma_mu_df" => nothing
                )
            )
        end
    end
    return Dict("chol" => chol, "leaf" => leaf, "wishart" => wishart, "priors" => priors)
end

# Per kernel: comparisons, results that differ, the largest ULP distance, the
# largest relative difference, and the largest scaled error `|a - e| / (eps
# scale)`, where `scale` is the magnitude the result is computed from: the
# sum of the absolute values of the terms it adds (the forward-error bound of
# a sum, which a ULP count of a result near zero by cancellation ignores), or
# the largest entry of the matrix or vector it belongs to (normwise, for the
# outputs of triangular solves).
mutable struct Tally
    count::Int
    mismatches::Int
    max_ulp::Int
    max_rel::Float64
    max_scaled::Float64
end
Tally() = Tally(0, 0, 0, 0.0, 0.0)
function record!(
        tally::Tally, actual::Float32, expected::Float32;
        scale::Real = abs(expected)
    )
    tally.count += 1
    d = Int(ParitySupport.ulp_distance(actual, expected))
    tally.max_ulp = max(tally.max_ulp, d)
    tally.mismatches += d != 0
    err = abs(Float64(actual) - Float64(expected))
    rel = err / max(abs(Float64(expected)), floatmin(Float32))
    tally.max_rel = max(tally.max_rel, rel)
    tally.max_scaled = max(
        tally.max_scaled,
        err / (eps(Float32) * max(Float64(scale), floatmin(Float32)))
    )
    return d
end
# A yes/no check: a mismatch is a `false`.
function record_count!(tally::Tally, ok::Bool)
    tally.count += 1
    tally.mismatches += !ok
    return ok
end
summary(t::Tally) = Dict(
    "count" => t.count, "mismatches" => t.mismatches,
    "max_ulp" => t.max_ulp, "max_rel" => t.max_rel, "max_scaled" => t.max_scaled
)

const P0_KERNELS = (
    "chol", "leaf_mean_factor", "leaf_logdet", "leaf_centered", "leaf_value",
    "leaf_value_given_terms", "log_sqrt_term_given_logdets", "log_likelihood_ratio",
    "log_likelihood_ratio_given_terms", "wishart_given_bartlett", "wishart_replica_equal",
    "prior_offset",
    "prior_leaf_precision", "prior_leaf_rate", "prior_error_rate", "prior_error_precision",
)

"""
    p0_compare(request, result) -> Dict

The package's value of every kernel against bartz's, kernel by kernel: the
number of comparisons, of results that differ, the largest ULP distance and
the largest relative difference. The `_given_` kernels substitute bartz's
intermediate terms (Cholesky factors, mean factors, log-determinants) to
isolate the arithmetic that follows them.
"""
function p0_compare(request, result)
    tallies = Dict(name => Tally() for name in P0_KERNELS)
    for (case, res) in zip(request["chol"], result["chol"])
        M = f32matrix(case["M"])
        K = size(M, 1)
        L = zeros(Float32, K, K)
        BART._mv_chol_gersh!(
            L, M, zeros(Float32, 3K + 2K * K);
            absolute_eps = case["absolute_eps"]
        )
        E = f32matrix(res["L"])
        for j in 1:K, i in j:K
            record!(tallies["chol"], L[i, j], E[i, j])
        end
    end
    for (case, res) in zip(request["leaf"], result["leaf"])
        P = f32matrix(case["P"])
        Lambda = f32matrix(case["Lambda"])
        K = size(P, 1)
        nl, nr = case["counts"]
        sl = bitsf32.(case["sl"])
        sr = bitsf32.(case["sr"])
        st = sl .+ sr
        scratch = BART._MVScratch{Float32}(K)
        # bartz order: parent, left, right.
        counts = (nl + nr, nl, nr)
        sums = (st, sl, sr)
        mfs = [zeros(Float32, K, K) for _ in 1:3]
        Ls = [zeros(Float32, K, K) for _ in 1:3]
        lds = zeros(Float32, 3)
        for q in 1:3
            lds[q] = BART._mv_leaf_terms!(mfs[q], Ls[q], counts[q], P, Lambda, scratch)
            Emf = f32matrix(res["mean_factor"][q])
            for j in 1:K, i in 1:K
                record!(
                    tallies["leaf_mean_factor"], mfs[q][i, j], Emf[i, j];
                    scale = maximum(abs, Emf)
                )
            end
            record!(
                tallies["leaf_logdet"], lds[q], bitsf32(res["logdet"][q]);
                scale = 2 * sum(i -> abs(log(Ls[q][i, i])), 1:K)
            )
            z = bitsf32.(case["z"][q])
            centered = BART._mv_backward_t!(copy(z), Ls[q])
            Ec = bitsf32.(res["centered"][q])
            for i in 1:K
                record!(tallies["leaf_centered"], centered[i], Ec[i]; scale = maximum(abs, Ec))
            end
            leaf = zeros(Float32, K)
            BART._mv_leaf_value!(leaf, mfs[q], Ls[q], sums[q], copy(z))
            El = bitsf32.(res["leaves"][q])
            terms = [sum(kk -> abs(Emf[kk, i] * sums[q][kk]), 1:K) + abs(Ec[i]) for i in 1:K]
            for i in 1:K
                record!(tallies["leaf_value"], leaf[i], El[i]; scale = terms[i])
            end
            # With bartz's mean factor and centered values.
            for i in 1:K
                m = zero(Float32)
                for kk in 1:K
                    m = kk == 1 ? Emf[kk, i] * sums[q][kk] : m + Emf[kk, i] * sums[q][kk]
                end
                record!(tallies["leaf_value_given_terms"], m + Ec[i], El[i]; scale = terms[i])
            end
        end
        Lp = zeros(Float32, K, K)
        BART._mv_chol_gersh!(Lp, Lambda, zeros(Float32, 3K + 2K * K))
        logdet_prior = BART._mv_logdet_from_chol(Lp)
        Eld = bitsf32.(res["logdet"])
        Emfs = [f32matrix(res["mean_factor"][q]) for q in 1:3]
        # Magnitude of the terms of the ratio: the log-determinants and the
        # quadratic forms with absolute values (bartz's terms).
        qabs = sum(1:3) do q
            r = (st, sl, sr)[q]
            lrt = Float64.(Emfs[q]) * Float64.(P)
            sum(abs(r[i] * lrt[i, j] * r[j]) for i in 1:K, j in 1:K)
        end
        log_scale = (abs(logdet_prior) + sum(abs, Eld)) / 2
        llk = BART._mv_log_likelihood_ratio(
            (sl, sr, st), (lds[2], lds[3], lds[1]),
            (mfs[2], mfs[3], mfs[1]), P, logdet_prior
        )
        record!(
            tallies["log_likelihood_ratio"], llk, bitsf32(res["log_ratio"]);
            scale = log_scale + qabs / 2
        )
        log_sqrt = (logdet_prior + ((-Eld[2] - Eld[3]) + Eld[1])) / 2
        record!(
            tallies["log_sqrt_term_given_logdets"], log_sqrt, bitsf32(res["log_sqrt_term"]);
            scale = log_scale
        )
        given = BART._mv_log_likelihood_ratio(
            (sl, sr, st), (Eld[2], Eld[3], Eld[1]),
            (Emfs[2], Emfs[3], Emfs[1]), P, logdet_prior
        )
        # bartz's log term in place of the package's.
        given = given - log_sqrt + bitsf32(res["log_sqrt_term"])
        record!(
            tallies["log_likelihood_ratio_given_terms"], given, bitsf32(res["log_ratio"]);
            scale = log_scale + qabs / 2
        )
    end
    for (case, res) in zip(request["wishart"], result["wishart"])
        S = f32matrix(case["scale_inv"])
        A = f32matrix(res["A"])
        K = size(S, 1)
        W = zeros(Float32, K, K)
        BART._mv_wishart_from_bartlett!(
            W, A, S, zeros(Float32, K, K),
            zeros(Float32, 3K + 2K * K)
        )
        E = f32matrix(res["W"])
        record_count!(tallies["wishart_replica_equal"], res["replica_equal"])
        for j in 1:K, i in 1:K
            record!(tallies["wishart_given_bartlett"], W[i, j], E[i, j]; scale = maximum(abs, E))
        end
    end
    for (case, res) in zip(request["priors"], result["priors"])
        Yt = permutedims(hcat([Float64.(Float32.(col)) for col in case["y"]]...))
        kinds = Symbol.(case["outcome_types"])
        pr = BART._mv_priors(
            Yt, kinds; ntrees = case["ntrees"], k = case["k"],
            tau_num = nothing, sigma_mu_df = case["sigma_mu_df"], offset = nothing,
            sigma_df = case["sigma_df"], sigma_scale = nothing, sigma_init = nothing,
            leaf_precision = nothing, error_precision = nothing
        )
        for (j, b) in enumerate(res["offset"])
            record!(tallies["prior_offset"], Float32(pr.offset[j]), bitsf32(b))
        end
        E = f32matrix(res["leaf_value"])
        for j in axes(E, 2), i in axes(E, 1)
            record!(tallies["prior_leaf_precision"], Float32(pr.leaf_precision[i, j]), E[i, j])
        end
        if res["leaf_rate"] !== nothing
            E = f32matrix(res["leaf_rate"])
            for j in axes(E, 2), i in axes(E, 1)
                record!(tallies["prior_leaf_rate"], Float32(pr.leaf_rate[i, j]), E[i, j])
            end
            record!(tallies["prior_leaf_rate"], Float32(pr.leaf_df), bitsf32(res["leaf_nu"]))
        end
        if res["error"] !== nothing
            err = res["error"]
            @assert err["diagonal"] == (pr.error_mode === :diagonal)
            E = f32matrix(err["rate"])
            for j in axes(E, 2), i in axes(E, 1)
                record!(tallies["prior_error_rate"], Float32(pr.error_rate[i, j]), E[i, j])
            end
            record!(tallies["prior_error_rate"], Float32(pr.error_df), bitsf32(err["nu"]))
            E = f32matrix(err["value"])
            for j in axes(E, 2), i in axes(E, 1)
                record!(
                    tallies["prior_error_precision"], Float32(pr.error_precision[i, j]),
                    E[i, j]
                )
            end
        else
            @assert pr.error_mode === :fixed
        end
    end
    return Dict(name => summary(tally) for (name, tally) in tallies)
end

"Run the whole P0 comparison against the live engine."
function p0_run(; seed = 1, dir = mktempdir())
    request = p0_request(; seed = seed)
    result = run_adapter("kernels", request; dir = dir)
    return Dict(
        "bartz_version" => result["bartz_version"],
        "jax_version" => result["jax_version"], "kernels" => p0_compare(request, result)
    )
end

# ─── P2 statistical equivalence ─────────────────────────────────────────────

function functional_group(name::AbstractString, kinds)
    startswith(name, "sigma(") && return "sigma"
    startswith(name, "leafcov(") && return "leaf_covariance"
    startswith(name, "tree_size") && return "tree_size"
    if startswith(name, "f(")
        j = parse(Int, split(name[3:end], ",")[1])
        return kinds[j] === :binary ? "f_latent" : "f_continuous"
    end
    error("no group for the functional $name")
end

# The screen of OracleRunner.compare with the margins of the manifest's
# functional groups.
function screen(a, b, margins, policy, kinds; label_a, label_b)
    rows = Any[]
    for name in sort(collect(keys(a)))
        haskey(b, name) || continue
        sa = OracleRunner.summarize(a[name])
        sb = OracleRunner.summarize(b[name])
        group = functional_group(name, kinds)
        result = OracleRunner.screen(sa, sb, Float64(margins[group]), policy)
        push!(
            rows, Dict{String, Any}(
                "functional" => name, "group" => group,
                "delta" => OracleRunner._json_number(result.delta),
                "combined_mcse" => OracleRunner._json_number(result.se),
                "margin" => result.margin, "bound" => OracleRunner._json_number(result.bound),
                "statistic" => OracleRunner._json_number(result.statistic),
                "verdict" => result.verdict, label_a => OracleRunner._summary_dict(sa),
                label_b => OracleRunner._summary_dict(sb)
            )
        )
    end
    verdicts = [row["verdict"] for row in rows]
    overall = isempty(rows) ? "inconclusive" :
        "fail" in verdicts ? "fail" :
        all(==("pass"), verdicts) ? "pass" : "inconclusive"
    return Dict{String, Any}(
        "a" => label_a, "b" => label_b, "verdict" => overall,
        "functionals" => rows,
        "counts" => Dict(v => count(==(v), verdicts) for v in unique(verdicts))
    )
end

matrix_list(M) = [Float64.(M[:, j]) for j in axes(M, 2)]   # columns, for numpy

function prior_spec(df, rate, value; diagonal = false)
    df === nothing && return Dict("nu" => nothing, "value" => matrix_list(value))
    return Dict(
        "nu" => df, "rate" => matrix_list(rate), "value" => matrix_list(value),
        "diagonal" => diagonal
    )
end

"""
    compare_workload(entry, plan_name, seed_label; dir) -> Dict

Both sides of one workload under one plan: the package's multivariate
fixed-depth sampler (Float64, host loops) and bartz, with the same binned
design, response, offset and priors; then the screen of the manifest.
"""
function compare_workload(
        entry::AbstractDict, plan_name::AbstractString,
        seed_label::Integer; dir = mktempdir(), manifest = manifest()
    )
    plan = manifest[plan_name]
    data = workload(entry)
    model = entry["model"]
    kinds = data.kinds
    K = length(kinds)
    D = model["max_depth"]
    nchains, nburn, nsave = plan["chains"], plan["burn"], plan["nsave"]
    nthin = get(plan, "thin", 1)
    start = time()
    fit = bart_multivariate(
        data.X, data.Y; outcome_types = kinds, nchains = nchains,
        nburn = nburn, nsave = nsave, nthin = nthin, seed = seed_label, max_depth = D,
        ntrees = model["ntrees"], min_leaf_n = model["min_leaf_n"], alpha = model["alpha"],
        beta = model["beta"], k = model["k"], sigma_df = model["sigma_df"],
        sigma_mu_df = model["sigma_mu_df"]
    )
    package_seconds = time() - start
    pr = fit.priors
    probe_bins = bin_predictors(fit.data, data.probes)
    Y32 = Float32.(data.Y)
    request = Dict(
        "X" => [Int.(fit.data.bins[:, v]) for v in axes(fit.data.bins, 2)],
        "y" => [Y32[:, j] for j in 1:K], "outcome_types" => String.(kinds),
        "offset" => Float64.(pr.offset), "max_split" => [length(c) for c in fit.data.cutpoints],
        "probes" => [Int.(probe_bins[:, v]) for v in axes(probe_bins, 2)],
        "levels" => D + 1, "alpha" => model["alpha"], "beta" => model["beta"],
        "leaf_prior" => prior_spec(pr.leaf_df, pr.leaf_rate, pr.leaf_precision),
        "error_prior" => pr.error_mode === :fixed ? nothing :
            prior_spec(
                pr.error_df, pr.error_rate, pr.error_precision;
                diagonal = pr.error_mode === :diagonal
            ),
        "min_leaf_n" => model["min_leaf_n"], "ntrees" => model["ntrees"], "nburn" => nburn,
        "nsave" => nsave, "thin" => nthin,
        "seeds" => [mod(seed_label, 1_000_000) * 10 + c for c in 1:nchains]
    )
    engine = run_adapter("chains", request; dir = dir)
    names = String.(entry["functional_list"])
    nprobes = size(data.probes, 1)
    # Functionals, `chains x draws`.
    package = Dict{String, Matrix{Float64}}()
    bartz = Dict{String, Matrix{Float64}}()
    C = error_covariance(fit)
    Lc = leaf_covariance(fit)
    F = predict(fit, data.probes; draws = true, scale = :latent)
    chains = engine["chains"]
    for name in names
        if startswith(name, "sigma(") || startswith(name, "leafcov(")
            i, j = parse.(Int, split(name[(findfirst('(', name) + 1):(end - 1)], ","))
            source = startswith(name, "sigma(") ? C : Lc
            key = startswith(name, "sigma(") ? "sigma" : "leafcov"
            package[name] = permutedims(Float64.(source[i, j, :, :]))
            # numpy rows are matrix rows
            bartz[name] = permutedims(
                hcat(
                    [
                        [Float64(d[i][j]) for d in ch[key]]
                            for ch in chains
                    ]...
                )
            )
        elseif startswith(name, "f(")
            j, q = parse.(Int, split(name[3:(end - 1)], ","))
            package[name] = permutedims(Float64.(F[:, :, q, j]))
            bartz[name] = permutedims(
                hcat(
                    [
                        [Float64(d[j][q]) for d in ch["f"]]
                            for ch in chains
                    ]...
                )
            )
        elseif name == "tree_size_mean_leaves"
            leaves = zeros(nchains, nsave)
            for c in 1:nchains, d in 1:nsave
                slot = (c - 1) * nsave + d
                leaves[c, d] = 1 + count(!=(0), view(fit.cut, :, :, slot)) / size(fit.cut, 2)
            end
            package[name] = leaves
            bartz[name] = permutedims(hcat([Float64.(ch["mean_leaves"]) for ch in chains]...))
        else
            error("unknown functional $name")
        end
    end
    comparison = screen(
        package, bartz, entry["margins"], manifest["policy"], kinds;
        label_a = "package", label_b = "bartz"
    )
    return Dict{String, Any}(
        "workload" => entry["id"], "plan" => plan_name,
        "seed_label" => seed_label, "data_sha256" => data.data_sha256,
        "data_sha256_declared" => entry["data_sha256"], "chains" => nchains,
        "burn" => nburn, "thin" => nthin, "nsave" => nsave,
        "package_seconds" => package_seconds,
        "bartz_seconds" => sum(ch["wall_seconds"] for ch in chains),
        "bartz_version" => engine["bartz_version"], "jax_version" => engine["jax_version"],
        "comparison" => comparison
    )
end

end # module
