# The P2 screen of the fixed-depth model's split priors and sampled leaf
# scale (backlog gap 7) against bartz 0.14.0
# (test/reference/bartz-split-priors-manifest.json): `FixedSplitPrior`
# against bartz's `varprob` (`log_s` with no sparsity), `DirichletSplitPrior`
# with `min_leaf_n = 0` against bartz's sparse prior (`theta`, or `a`, `b`,
# `rho`; the exact augmentation), and `sample_leaf_scale` against bartz's
# `sigma_mu_df`. bartz runs through test/reference/adapters/bartz_fixed_depth.py
# (command `chains` with the screen's options). Loading this file needs no
# engine. Requires the package, JSON, SHA, StableRNGs, OracleRunner
# (oracle_runner.jl), ParitySupport and BartzFixedDepth (bartz_fixed_depth.jl)
# to be loaded.

module BartzSplitPriors

using BayesianAdditiveRegressionTrees
using JSON
using ..OracleRunner
using ..BartzFixedDepth

const HERE = @__DIR__
const MANIFEST_PATH = joinpath(HERE, "bartz-split-priors-manifest.json")

manifest() = JSON.parsefile(MANIFEST_PATH)

"The workloads a plan runs (as `BartzFixedDepth.workloads_for`)."
workloads_for(manifest::AbstractDict, plan_name::AbstractString) =
    BartzFixedDepth.workloads_for(manifest, plan_name)

"The package's split prior of a workload's `split_prior` entry."
function package_split_prior(spec::AbstractDict)
    kind = spec["kind"]
    kind == "uniform" && return UniformSplitPrior()
    kind == "fixed" && return FixedSplitPrior(Float64.(spec["weights"]))
    if kind == "dirichlet"
        haskey(spec, "concentration") &&
            return DirichletSplitPrior(; concentration = Float64(spec["concentration"]))
        return DirichletSplitPrior(;
            a = Float64(spec["a"]), b = Float64(spec["b"]),
            rho = Float64(spec["rho"])
        )
    end
    error("unknown split prior kind $kind")
end

"The package's `sample_leaf_scale` of a workload (`sigma_mu_df = d` is shape `d / 2`)."
function package_leaf_scale(model::AbstractDict)
    d = get(model, "sigma_mu_df", nothing)
    d === nothing && return false
    return InverseGammaLeafScale(; shape = Float64(d) / 2)
end

"bartz's options of a workload, added to the `chains` request."
function bartz_options(spec::AbstractDict, model::AbstractDict, tau2::Real)
    options = Dict{String, Any}("extra" => true)
    kind = spec["kind"]
    if kind == "fixed"
        options["log_s"] = log.(Float64.(spec["weights"]))
    elseif kind == "dirichlet"
        sparse = Dict{String, Any}("sparse_on_at" => 0, "augment" => true)
        if haskey(spec, "concentration")
            sparse["theta"] = Float64(spec["concentration"])
        else
            for key in ("a", "b", "rho")
                sparse[key] = Float64(spec[key])
            end
        end
        options["sparse"] = sparse
    end
    d = get(model, "sigma_mu_df", nothing)
    if d !== nothing
        # Gamma prior on the leaf precision with `d` degrees of freedom and
        # rate `d tau2` (bartz `_process_leaf_variance_settings`): the inverse
        # gamma of shape d / 2 and scale d tau2 / 2 on the leaf variance.
        options["leaf_nu"] = Float64(d)
        options["leaf_rate"] = Float64(d) * tau2
    end
    return options
end

# The declared margin of a functional, by name prefix.
function margin_for(name::AbstractString, margins::AbstractDict)
    for (prefix, key) in (
            ("sigma2", "sigma2"), ("f(", "mean_function_probe"),
            ("tree_size", "tree_size"), ("variable_count", "variable_count"),
            ("split_probability", "split_probability"),
            ("log_concentration", "log_concentration"),
            ("log_leaf_variance", "log_leaf_variance"),
        )
        startswith(name, prefix) && return Float64(margins[key])
    end
    error("no margin is declared for the functional $name")
end

function screen_all(a::AbstractDict, b::AbstractDict, margins, policy)
    rows = Any[]
    for name in sort(collect(keys(a)))
        haskey(b, name) || error("bartz has no draws of $name")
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
                "bartz" => OracleRunner._summary_dict(sb)
            )
        )
    end
    verdicts = [row["verdict"] for row in rows]
    overall = "fail" in verdicts ? "fail" : all(==("pass"), verdicts) ? "pass" : "inconclusive"
    return Dict{String, Any}(
        "a" => "package", "b" => "bartz", "verdict" => overall,
        "functionals" => rows,
        "counts" => Dict(v => count(==(v), verdicts) for v in unique(verdicts))
    )
end

"""
    package_functionals(fit, data, entry) -> Dict{String,Matrix{Float64}}

The declared functionals of a package fit, `chains x draws`, in original
units (the leaf variance on the transformed scale, as bartz's).
"""
function package_functionals(fit, data, entry::AbstractDict)
    nsave, nchains = size(fit.sigma)
    out = Dict{String, Matrix{Float64}}()
    out["sigma2"] = permutedims(Float64.(fit.sigma) .^ 2)
    draws = predict(fit, data.probes; draws = true)
    for q in 1:size(data.probes, 1)
        out["f($q)"] = permutedims(Float64.(draws[:, :, q]))
    end
    m = size(fit.cut, 2)
    p = size(data.X, 2)
    leaves = zeros(nchains, nsave)
    counts = zeros(p, nchains, nsave)
    for c in 1:nchains, d in 1:nsave
        slot = (c - 1) * nsave + d
        cut = view(fit.cut, :, :, slot)
        var = view(fit.var, :, :, slot)
        leaves[c, d] = 1 + count(!=(0), cut) / m
        for j in eachindex(cut)
            cut[j] == 0 || (counts[var[j], c, d] += 1)
        end
    end
    out["tree_size_mean_leaves"] = leaves
    for v in entry["functionals"]["variable_count"]
        out["variable_count($v)"] = counts[v, :, :] ./ m
    end
    if haskey(entry["functionals"], "split_probability")
        for v in entry["functionals"]["split_probability"]
            out["split_probability($v)"] = permutedims(Float64.(fit.split_probabilities[:, :, v]))
        end
    end
    if get(entry["functionals"], "log_concentration", false)
        out["log_concentration"] = permutedims(log.(Float64.(fit.concentration)))
    end
    if get(entry["functionals"], "log_leaf_variance", false)
        out["log_leaf_variance"] = permutedims(log.(Float64.(fit.leaf_variance)))
    end
    return out
end

"bartz's functionals from the adapter's chains, as `package_functionals`."
function bartz_functionals(chains, center, scale, nprobes, entry::AbstractDict, ntrees)
    rows(f) = permutedims(hcat([Float64.(f(ch)) for ch in chains]...))
    out = Dict{String, Matrix{Float64}}()
    out["sigma2"] = rows(ch -> scale^2 .* Float64.(ch["sigma2"]))
    for q in 1:nprobes
        out["f($q)"] = rows(ch -> center .+ scale .* [Float64(f[q]) for f in ch["f"]])
    end
    out["tree_size_mean_leaves"] = rows(ch -> ch["mean_leaves"])
    for v in entry["functionals"]["variable_count"]
        out["variable_count($v)"] = rows(ch -> [c[v] / ntrees for c in ch["varcount"]])
    end
    if haskey(entry["functionals"], "split_probability")
        for v in entry["functionals"]["split_probability"]
            out["split_probability($v)"] = rows(ch -> [s[v] for s in ch["split_probabilities"]])
        end
    end
    if get(entry["functionals"], "log_concentration", false)
        out["log_concentration"] = rows(ch -> log.(Float64.(ch["theta"])))
    end
    if get(entry["functionals"], "log_leaf_variance", false)
        out["log_leaf_variance"] = rows(ch -> log.(Float64.(ch["leaf_variance"])))
    end
    return out
end

"""
    package_fit(entry, plan, seed_label) -> (fit, data, seconds)

The package's chains of a workload under a plan (or under explicit lengths,
for the package-only mixing pilot).
"""
function package_fit(entry::AbstractDict, nchains, nburn, nsave, nthin, seed)
    data = BartzFixedDepth.workload(entry)
    model = entry["model"]
    start = time()
    fit = bart_fixed_depth(
        data.X, data.y; nchains = nchains, nburn = nburn, nsave = nsave,
        nthin = nthin, seed = seed, max_depth = model["max_depth"],
        ntrees = model["ntrees"], min_leaf_n = model["min_leaf_n"], alpha = model["alpha"],
        beta = model["beta"], k = model["k"], nu = model["nu"],
        calibration_q = model["calibration_q"],
        split_prior = package_split_prior(entry["split_prior"]),
        sample_leaf_scale = package_leaf_scale(model)
    )
    return fit, data, time() - start
end

"""
    compare_workload(entry, plan_name, seed_label; dir, manifest) -> Dict

Both sides of one workload under one plan, then the screen of the manifest.
"""
function compare_workload(
        entry::AbstractDict, plan_name::AbstractString,
        seed_label::Integer; dir = mktempdir(), manifest = manifest()
    )
    plan = manifest[plan_name]
    model = entry["model"]
    D = model["max_depth"]
    nchains, nburn, nsave = plan["chains"], plan["burn"], plan["nsave"]
    nthin = get(plan, "thin", 1)
    fit, data, package_seconds = package_fit(entry, nchains, nburn, nsave, nthin, seed_label)
    transform = fit.data.transform
    center, scale = Float64(transform.offset), Float64(transform.scale)
    ystar = (data.y .- center) ./ scale
    tau2 = 0.25 / (model["k"]^2 * model["ntrees"])
    probe_bins = bin_predictors(fit.data, data.probes)
    request = Dict{String, Any}(
        "X" => [Int.(fit.data.bins[:, v]) for v in axes(fit.data.bins, 2)],
        "y" => Float32.(ystar), "max_split" => [length(c) for c in fit.data.cutpoints],
        "probes" => [Int.(probe_bins[:, v]) for v in axes(probe_bins, 2)],
        "levels" => D + 1, "alpha" => model["alpha"], "beta" => model["beta"],
        "tau2" => tau2, "nu" => model["nu"], "lambda" => fit.model.lambda,
        "sigma2_init" => fit.model.sigest_transformed^2, "min_leaf_n" => model["min_leaf_n"],
        "ntrees" => model["ntrees"], "nburn" => nburn, "nsave" => nsave, "thin" => nthin,
        "seeds" => [mod(seed_label, 1_000_000) * 10 + c for c in 1:nchains]
    )
    merge!(request, bartz_options(entry["split_prior"], model, tau2))
    engine = BartzFixedDepth.run_adapter("chains", request; dir = dir)
    package = package_functionals(fit, data, entry)
    bartz = bartz_functionals(
        engine["chains"], center, scale, size(data.probes, 1), entry,
        model["ntrees"]
    )
    comparison = screen_all(package, bartz, entry["margins"], manifest["policy"])
    return Dict{String, Any}(
        "workload" => entry["id"], "plan" => plan_name,
        "seed_label" => seed_label, "data_sha256" => data.data_sha256,
        "data_sha256_declared" => entry["data_sha256"], "chains" => nchains,
        "burn" => nburn, "thin" => nthin, "nsave" => nsave,
        "package_seconds" => package_seconds,
        "bartz_seconds" => sum(ch["wall_seconds"] for ch in engine["chains"]),
        "bartz_version" => engine["bartz_version"], "jax_version" => engine["jax_version"],
        "comparison" => comparison
    )
end

end # module
