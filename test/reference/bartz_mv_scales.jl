# The P2 statistical-equivalence screen of the multivariate model's error
# scales (decision 0021 item 5a: `bart_multivariate` with `weights` and
# `weight_convention = :sd_multiplier`) against bartz 0.14.0, the engine they
# were ported from (design note parity/bartz-multivariate, section "Error
# scales"). Declared in test/reference/bartz-mv-scales-manifest.json.
#
# bartz's `error_scale` of shape `(n,)` is the package's vector of weights;
# shape `(k, n)` is the package's `n x K` matrix of weights, transposed.
# Both sides get the same binned design, response, error scales, offset and
# priors (the package's realized priors, passed to `bartz.mcmcstep.init`).
# bartz runs through test/reference/adapters/bartz_multivariate.py (command
# `chains`, with the request's `error_scale`). Requires the modules of
# bartz_multivariate.jl to be loaded (BartzMultivariate and its dependencies).

module BartzMVScales

using BayesianAdditiveRegressionTrees
using JSON
using LinearAlgebra: cholesky, Symmetric
using SHA: sha256
using StableRNGs: StableRNG
using ..OracleRunner
using ..BartzMultivariate: BartzMultivariate

const HERE = @__DIR__
const MANIFEST_PATH = joinpath(HERE, "bartz-mv-scales-manifest.json")

manifest() = JSON.parsefile(MANIFEST_PATH)

# Error scales exp(U(-0.7, 0.7)): a ratio of at most e^1.4 (about 4) between
# the largest and the smallest.
draw_scales(rng, dims...) = exp.(1.4 .* rand(rng, dims...) .- 0.7)

"""
    workload(entry) -> NamedTuple

The data of a manifest workload, from its generator: `X` (`n x p`), `Y`
(`n x K`), `scales` (a vector of `n`, one per row, or an `n x K` matrix, one
per entry: the standard-deviation multipliers, bartz's `error_scale`),
`kinds`, `probes` and the SHA-256 of the bytes of `X`, `Y`, `scales` and
`probes`.
"""
function workload(entry::AbstractDict)
    rng = StableRNG(entry["generator_seed"])
    id = entry["id"]
    if startswith(id, "mv_rows") || startswith(id, "mv_entries")
        n, p = 300, 3
        X = rand(rng, n, p)
        f1 = 2 .* sin.(pi .* X[:, 1])
        f2 = X[:, 2] .+ cos.(pi .* X[:, 1])
        L = cholesky(Symmetric([0.25 0.1; 0.1 0.16])).L
        E = permutedims(L * randn(rng, 2, n))
        scales = startswith(id, "mv_rows") ? draw_scales(rng, n) : draw_scales(rng, n, 2)
        Y = hcat(f1, f2) .+ scales .* E
        kinds = [:continuous, :continuous]
        probes = [0.25 0.5 0.5; 0.75 0.2 0.5; 0.4 0.8 0.1]
    elseif startswith(id, "mixed_rows") || startswith(id, "mixed_entries")
        n, p = 400, 3
        X = rand(rng, n, p)
        f1 = 2 .* X[:, 1] .- 1 .+ X[:, 3]
        f2 = 2 .* X[:, 2] .- 1 .+ 0.5 .* X[:, 3]
        E = randn(rng, n, 2)
        scales = startswith(id, "mixed_rows") ? draw_scales(rng, n) : draw_scales(rng, n, 2)
        S = scales isa AbstractVector ? hcat(scales, scales) : scales
        y1 = f1 .+ 0.3 .* S[:, 1] .* E[:, 1]
        y2 = Float64.(f2 .+ S[:, 2] .* E[:, 2] .> 0)
        Y = hcat(y1, y2)
        kinds = [:continuous, :binary]
        probes = [0.2 0.25 0.5; 0.8 0.75 0.5; 0.5 0.4 0.9]
    else
        error("unknown workload $id")
    end
    digest = bytes2hex(
        sha256(
            vcat(
                reinterpret(UInt8, vec(X)), reinterpret(UInt8, vec(Y)),
                reinterpret(UInt8, vec(scales)), reinterpret(UInt8, vec(probes))
            )
        )
    )
    return (
        X = X, Y = Y, scales = scales, kinds = kinds, probes = probes,
        data_sha256 = digest,
    )
end

"""
    compare_workload(entry, plan_name, seed_label; dir) -> Dict

Both sides of one workload under one plan: `bart_multivariate` (Float64, host
loops) with `weights = scales, weight_convention = :sd_multiplier`, and bartz
with `error_scale` (float32; the scales transposed to `K x n` when there is
one per entry), with the same binned design, response, offset and priors;
then the screen of the manifest.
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
        sigma_mu_df = model["sigma_mu_df"], weights = data.scales,
        weight_convention = :sd_multiplier
    )
    package_seconds = time() - start
    pr = fit.priors
    probe_bins = bin_predictors(fit.data, data.probes)
    Y32 = Float32.(data.Y)
    S32 = Float32.(data.scales)
    error_scale = S32 isa AbstractVector ? S32 : [S32[:, j] for j in 1:K]
    request = Dict(
        "X" => [Int.(fit.data.bins[:, v]) for v in axes(fit.data.bins, 2)],
        "y" => [Y32[:, j] for j in 1:K], "outcome_types" => String.(kinds),
        "offset" => Float64.(pr.offset), "max_split" => [length(c) for c in fit.data.cutpoints],
        "probes" => [Int.(probe_bins[:, v]) for v in axes(probe_bins, 2)],
        "levels" => D + 1, "alpha" => model["alpha"], "beta" => model["beta"],
        "leaf_prior" => BartzMultivariate.prior_spec(
            pr.leaf_df, pr.leaf_rate,
            pr.leaf_precision
        ),
        "error_prior" => pr.error_mode === :fixed ? nothing :
            BartzMultivariate.prior_spec(
                pr.error_df, pr.error_rate,
                pr.error_precision; diagonal = pr.error_mode === :diagonal
            ),
        "error_scale" => error_scale,
        "min_leaf_n" => model["min_leaf_n"], "ntrees" => model["ntrees"], "nburn" => nburn,
        "nsave" => nsave, "thin" => nthin,
        "seeds" => [mod(seed_label, 1_000_000) * 10 + c for c in 1:nchains]
    )
    engine = BartzMultivariate.run_adapter("chains", request; dir = dir)
    names = String.(entry["functional_list"])
    package = Dict{String, Matrix{Float64}}()
    bartz = Dict{String, Matrix{Float64}}()
    C = error_covariance(fit)
    F = predict(fit, data.probes; draws = true, scale = :latent)
    chains = engine["chains"]
    for name in names
        if startswith(name, "sigma(")
            i, j = parse.(Int, split(name[7:(end - 1)], ","))
            package[name] = permutedims(Float64.(C[i, j, :, :]))
            bartz[name] = permutedims(
                hcat(
                    [
                        [Float64(d[i][j]) for d in ch["sigma"]]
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
    comparison = BartzMultivariate.screen(
        package, bartz, entry["margins"],
        manifest["policy"], kinds; label_a = "package", label_b = "bartz"
    )
    return Dict{String, Any}(
        "workload" => entry["id"], "plan" => plan_name,
        "seed_label" => seed_label, "data_sha256" => data.data_sha256,
        "data_sha256_declared" => entry["data_sha256"], "chains" => nchains,
        "burn" => nburn, "thin" => nthin, "nsave" => nsave,
        "package_seconds" => package_seconds,
        "bartz_seconds" => sum(ch["wall_seconds"] for ch in chains),
        "bartz_version" => engine["bartz_version"], "jax_version" => engine["jax_version"],
        "weights_mode_expected" => String(first_mode(fit, data)),
        "comparison" => comparison
    )
end

# The package's weighting mode for the record (:rows, :het or :entries).
function first_mode(fit, data)
    return data.scales isa AbstractVector ? :rows :
        fit.priors.error_mode === :dense ? :het : :entries
end

end # module
