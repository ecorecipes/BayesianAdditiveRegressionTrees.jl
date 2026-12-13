# The M9 comparisons of the fixed-depth model with bartz 0.14.0, the engine
# it was ported from (design note parity/bartz-fixed-depth):
#
# - P0 kernel parity: bartz's deterministic functions (eligible ranges, the
#   leaf choices of the proposal and their probabilities, the partial and
#   complete Metropolis-Hastings ratio, the likelihood ratio and leaf draw
#   given the normal variate, forest evaluation) against the package's, in
#   Float32 on identical inputs, compared by ULP distance.
# - P2 statistical equivalence: independent chains of both on the workloads of
#   test/reference/bartz-equivalence-manifest.json, screened by its rule.
#
# bartz runs through test/reference/adapters/bartz_fixed_depth.py in the
# virtual environment of test/reference/setup_bartz.sh. Loading this file
# needs no engine. Requires the package, JSON, SHA, StableRNGs and the
# OracleRunner module (oracle_runner.jl) to be loaded.

module BartzFixedDepth

using BayesianAdditiveRegressionTrees
using JSON
using SHA: sha256
using StableRNGs: StableRNG
using ..OracleRunner
using ..ParitySupport

const BART = BayesianAdditiveRegressionTrees
const HERE = @__DIR__
const ADAPTER = joinpath(HERE, "adapters", "bartz_fixed_depth.py")
const MANIFEST_PATH = joinpath(HERE, "bartz-equivalence-manifest.json")
const BARTZ_VERSION = "0.14.0"

# ─── The engine ─────────────────────────────────────────────────────────────

"The Python of the bartz environment: `BART_BARTZ_PYTHON`, else the venv of setup_bartz.sh."
function python()
    configured = get(ENV, "BART_BARTZ_PYTHON", "")
    isempty(configured) || return configured
    return joinpath(HERE, ".env", "bartz-venv", "bin", "python")
end

"Whether bartz $BARTZ_VERSION can be run."
function available()
    executable = python()
    isfile(executable) || return false
    version = try
        readchomp(`$executable -I -c "import bartz; print(bartz.__version__)"`)
    catch
        return false
    end
    return version == BARTZ_VERSION
end

function run_adapter(command::AbstractString, request; dir = mktempdir())
    request_path = joinpath(dir, "$command-request.json")
    result_path = joinpath(dir, "$command-result.json")
    open(io -> JSON.print(io, request), request_path, "w")
    executable = python()
    run(
        pipeline(
            `$executable -I $ADAPTER $command $request_path $result_path`;
            stderr = stderr
        )
    )
    return JSON.parsefile(result_path)
end

# ─── P0 kernel parity ───────────────────────────────────────────────────────

f32bits(x::Float32) = Int(reinterpret(UInt32, x))
bitsf32(b) = reinterpret(Float32, UInt32(b))

# The heap arrays of tree `t` of a sampler in bartz's layout (index 0 unused,
# 0-based variables).
function bartz_tree(s::FixedDepthSampler{Float32}, t::Int)
    D = s.max_depth
    half = 1 << D
    var = zeros(Int, half)
    split = zeros(Int, half)
    affluence = falses(half)
    for node in 1:(half - 1)
        if s.cut[node, t] != 0
            var[node + 1] = s.var[node, t] - 1
            split[node + 1] = s.cut[node, t]
        end
        affluence[node + 1] = s.growable[node, t]
    end
    depth(i) = i == 0 ? 0 : BART._fd_depth(i)
    ppg = [f32bits(s.p_split[depth(i) + 1]) for i in 0:(half - 1)]
    pnt = [f32bits(s.p_split[depth(i) + 1]) for i in 0:(2half - 1)]
    return Dict(
        "var" => var, "split" => split, "affluence" => collect(affluence),
        "max_split" => Int.(s.ncuts), "p_propose_grow" => ppg, "p_nonterminal" => pnt
    )
end

# A heap tree in bartz's layout from the package's arrays, for kernels that
# read only the rules (the proposal fields are placeholders).
function bartz_heap(var::AbstractVector, cut::AbstractVector, ncuts::AbstractVector, D::Int)
    half = 1 << D
    bvar = zeros(Int, half)
    bsplit = zeros(Int, half)
    for node in 1:(half - 1)
        if cut[node] != 0
            bvar[node + 1] = var[node] - 1
            bsplit[node + 1] = cut[node]
        end
    end
    return Dict(
        "var" => bvar, "split" => bsplit, "affluence" => falses(half),
        "max_split" => Int.(ncuts), "p_propose_grow" => fill(f32bits(0.5f0), half),
        "p_nonterminal" => fill(f32bits(0.5f0), 2half)
    )
end

# A random tree of depth at most `D` whose rules are eligible: each node with
# an eligible rule splits with probability 0.85 on a uniformly chosen one.
function random_heap_tree(rng, ncuts::Vector{Int32}, D::Int)
    ninternal = (1 << D) - 1
    var = zeros(Int32, ninternal)
    cut = zeros(Int32, ninternal)
    function grow(node)
        node > ninternal && return
        rand(rng) < 0.85 || return
        eligible = [
            v for v in eachindex(ncuts)
                if (lr = BART._fd_split_range(var, cut, ncuts, node, v); lr[1] < lr[2])
        ]
        isempty(eligible) && return
        v = rand(rng, eligible)
        l, r = BART._fd_split_range(var, cut, ncuts, node, v)
        var[node] = v
        cut[node] = rand(rng, l:(r - Int32(1)))
        grow(2node)
        return grow(2node + 1)
    end
    grow(1)
    return var, cut
end

function leaf_nodes(s::FixedDepthSampler, t::Int)
    ninternal = size(s.cut, 1)
    nodes = Int[]
    for node in 1:ninternal
        parent_ok = node == 1 || s.cut[node >> 1, t] != 0
        parent_ok && s.cut[node, t] == 0 && push!(nodes, node)
    end
    return nodes
end

"""
    p0_request(; seed = 1) -> (request, samplers)

Inputs for the P0 comparison: Float32 samplers run for a few sweeps on
random data, whose trees give the proposal queries, and random likelihood
and forest cases.
"""
function p0_request(; seed = 1)
    rng = StableRNG(seed)
    trees = Any[]
    samplers = FixedDepthSampler{Float32}[]
    for (n, p, D, sweeps) in ((200, 3, 3, 15), (300, 4, 5, 30), (150, 2, 6, 40))
        X = rand(rng, n, p)
        y = sin.(4 .* X[:, 1]) .+ X[:, 2] .^ 2 .+ 0.2 .* randn(rng, n)
        s = FixedDepthSampler(
            X, y; max_depth = D, ntrees = 6, float_type = Float32,
            min_leaf_n = 2, seed = n
        )
        sample!(s, sweeps)
        push!(samplers, s)
        for t in 1:size(s.cut, 2)
            tree = bartz_tree(s, t)
            leaves = [node for node in leaf_nodes(s, t) if BART._fd_depth(node) < D]
            tree["range_queries"] = [[node, v - 1] for node in leaves for v in 1:p]
            internal = [node for node in 1:size(s.cut, 1) if s.cut[node, t] != 0]
            tree["available_queries"] = vcat(leaves, internal)
            tree["choice_seeds"] = collect(1:8) .+ 100t
            tree["complete_queries"] = Any[]
            push!(trees, tree)
        end
    end
    likelihood = Any[]
    for _ in 1:200
        nl, nr = rand(rng, 0:60), rand(rng, 0:60)
        sl, sr = Float32(randn(rng) * 3), Float32(randn(rng) * 3)
        push!(
            likelihood, Dict(
                "counts" => [nl, nr], "sums" => [f32bits(sl), f32bits(sr)],
                "error_cov_inv" => f32bits(Float32(0.5 + 40rand(rng))),
                "leaf_prior_cov_inv" => f32bits(Float32(50 + 2000rand(rng))),
                "z" => [f32bits(Float32(randn(rng))) for _ in 1:3]
            )
        )
    end
    forests = Any[]
    for s in samplers
        n = length(s.data.y)
        rows = rand(rng, 1:n, 40)
        D = s.max_depth
        half = 1 << D
        trees_var = [
            let b = bartz_tree(s, t)
                b["var"]
            end for t in 1:size(s.cut, 2)
        ]
        trees_split = [bartz_tree(s, t)["split"] for t in 1:size(s.cut, 2)]
        leaf = [
            [f32bits(i == 0 ? 0.0f0 : s.leaf[i, t]) for i in 0:(2half - 1)]
                for t in 1:size(s.cut, 2)
        ]
        X = [Int(s.data.bins[i, v]) for v in axes(s.data.bins, 2), i in rows]
        push!(
            forests, Dict(
                "X" => [X[v, :] for v in axes(X, 1)], "var" => trees_var,
                "split" => trees_split, "leaf" => leaf, "rows" => rows
            )
        )
    end
    # Backlog gap 7: likelihood terms with real precision totals, and the
    # blocked mass of the sparse prior's augmentation on every tree.
    weighted = Any[]
    for _ in 1:200
        wl, wr = Float32(rand(rng) * 40), Float32(rand(rng) * 40)
        rand(rng) < 0.1 && (wl = 0.0f0)
        sl, sr = Float32(randn(rng) * 3), Float32(randn(rng) * 3)
        push!(
            weighted, Dict(
                "precisions" => [f32bits(wl), f32bits(wr)],
                "sums" => [f32bits(sl), f32bits(sr)],
                "error_cov_inv" => f32bits(Float32(0.5 + 40rand(rng))),
                "leaf_prior_cov_inv" => f32bits(Float32(50 + 2000rand(rng))),
                "z" => [f32bits(Float32(randn(rng))) for _ in 1:3]
            )
        )
    end
    blocked = Any[]
    # Random deep trees on coarse grids (one to three cutpoints a predictor),
    # so that predictors run out of cutpoints along a branch; the trees of
    # the samplers above are included too.
    cases = Any[]
    for s in samplers, t in 1:size(s.cut, 2)
        push!(cases, (s.var[:, t], s.cut[:, t], s.ncuts, s.max_depth))
    end
    for k in 1:60
        D = rand(rng, 3:7)
        ncuts = Int32.(rand(rng, 1:3, rand(rng, 2:6)))
        var, cut = random_heap_tree(rng, ncuts, D)
        push!(cases, (var, cut, ncuts, D))
    end
    for (k, (var, cut, ncuts, D)) in enumerate(cases)
        p = length(ncuts)
        # Split probabilities from sparse to flat, as float32 logarithms.
        spread = (0.5, 3.0, 12.0)[mod1(k, 3)]
        log_s = [Float32(spread * randn(rng)) for _ in 1:p]
        push!(
            blocked, Dict(
                "tree" => bartz_heap(var, cut, ncuts, D),
                "log_s" => f32bits.(log_s), "seed" => 1000 + k, "heap_var" => Int.(var),
                "heap_cut" => Int.(cut), "ncuts" => Int.(ncuts)
            )
        )
    end
    return Dict(
            "trees" => trees, "likelihood" => likelihood, "forests" => forests,
            "weighted_likelihood" => weighted, "blocked" => blocked
        ), samplers
end

# Add the complete-ratio queries, which take bartz's partial ratios as input.
function p0_complete_queries!(request, samplers, first_result)
    index = 0
    for s in samplers, t in 1:size(s.cut, 2)
        index += 1
        tree = request["trees"][index]
        result = first_result["trees"][index]
        queries = Any[]
        for (grow, key) in ((true, "grow"), (false, "prune"))
            for choice in result[key]
                node = choice["node"]
                node >= 1 << s.max_depth && continue    # no move of this kind
                v = grow ? 1 : Int(s.var[node, t])
                c = grow ? Int32(1) : s.cut[node, t]
                if grow
                    # Any eligible rule of the leaf: the flags depend on it.
                    navail = BART._fd_num_available(
                        view(s.var, :, t), view(s.cut, :, t),
                        s.ncuts, node
                    )
                    v, l, _ = BART._fd_nth_available(
                        view(s.var, :, t), view(s.cut, :, t),
                        s.ncuts, node, 1
                    )
                    c = l
                end
                move = BART._fd_move(s, t, grow, node, v, c, 0.0f0)
                push!(
                    queries, Dict(
                        "node" => node, "grow" => grow,
                        "num_growable" => move.num_growable,
                        "partial_ratio" => choice["partial_ratio"],
                        "rule_left" => move.rule_left, "rule_right" => move.rule_right,
                        "affluent_left" => move.affluent_left,
                        "affluent_right" => move.affluent_right,
                        "expected_move" => f32bits(move.log_trans_prior)
                    )
                )
            end
        end
        tree["complete_queries"] = queries
    end
    return request
end

mutable struct Tally
    count::Int
    mismatches::Int
    max_ulp::Int
end
Tally() = Tally(0, 0, 0)
function record!(tally::Tally, actual::Float32, expected::Float32)
    tally.count += 1
    d = Int(ParitySupport.ulp_distance(actual, expected))
    tally.max_ulp = max(tally.max_ulp, d)
    tally.mismatches += d != 0
    return d
end
function record!(tally::Tally, actual::Integer, expected::Integer)
    tally.count += 1
    tally.mismatches += actual != expected
    return actual == expected ? 0 : 1
end
summary(t::Tally) = Dict(
    "count" => t.count, "mismatches" => t.mismatches,
    "max_ulp" => t.max_ulp
)

"""
    p0_compare(request, samplers, result) -> Dict

The package's value of every kernel against bartz's, kernel by kernel: the
number of comparisons, of results that differ, and the largest ULP distance.
"""
function p0_compare(request, samplers, result)
    tallies = Dict(
        name => Tally() for name in (
                "split_range", "num_available",
                "grow_choice", "grow_prob_choose", "grow_num_prunable", "grow_partial_ratio",
                "prune_choice", "prune_prob_choose", "prune_partial_ratio", "complete_ratio",
                "log_trans_prior", "log_likelihood_ratio", "leaf_value", "forest_value",
                "leaf_index", "likelihood_variance_terms", "likelihood_log_term",
                "likelihood_given_log_term", "grow_partial_ratio_given_prob",
                "weighted_likelihood_variance_terms", "weighted_log_likelihood_ratio",
                "weighted_leaf_value", "blocked_set",
            )
    )
    blocked_rel = 0.0
    blocked_count = 0
    index = 0
    for s in samplers, t in 1:size(s.cut, 2)
        index += 1
        tree = request["trees"][index]
        res = result["trees"][index]
        var = view(s.var, :, t)
        cut = view(s.cut, :, t)
        for ((node, v), lr) in zip(tree["range_queries"], res["split_range"])
            l, r = BART._fd_split_range(var, cut, s.ncuts, node, v + 1)
            record!(tallies["split_range"], Int(l), lr[1])
            record!(tallies["split_range"], Int(r), lr[2])
        end
        for (node, count) in zip(tree["available_queries"], res["num_available"])
            record!(
                tallies["num_available"],
                BART._fd_num_available(var, cut, s.ncuts, node), count
            )
        end
        _, num_growable, num_prunable = BART._fd_tree_counts(s, t)
        for choice in res["grow"]
            node = choice["node"]
            record!(tallies["grow_choice"], num_growable, choice["num_growable"])
            node >= 1 << s.max_depth && continue
            record!(tallies["grow_choice"], Int(s.growable[node, t]), 1)
            prob, after = BART._fd_grow_choice(s, t, node)
            record!(tallies["grow_prob_choose"], prob, bitsf32(choice["prob_choose"]))
            record!(tallies["grow_num_prunable"], after, choice["num_prunable"])
            record!(
                tallies["grow_partial_ratio"], BART._fd_partial_ratio(prob, after, node),
                bitsf32(choice["partial_ratio"])
            )
            record!(
                tallies["grow_partial_ratio_given_prob"],
                BART._fd_partial_ratio(bitsf32(choice["prob_choose"]), after, node),
                bitsf32(choice["partial_ratio"])
            )
        end
        for choice in res["prune"]
            node = choice["node"]
            record!(tallies["prune_choice"], num_prunable, choice["num_prunable"])
            node >= 1 << s.max_depth && continue
            record!(
                tallies["prune_choice"],
                Int(BART._fd_leaf_parent(cut, size(s.cut, 1), node)), 1
            )
            prob, before = BART._fd_prune_choice(s, t, node)
            record!(tallies["prune_prob_choose"], prob, bitsf32(choice["prob_choose"]))
            record!(
                tallies["prune_partial_ratio"],
                BART._fd_partial_ratio(prob, before, node), bitsf32(choice["partial_ratio"])
            )
        end
        for (query, value) in zip(tree["complete_queries"], res["complete"])
            node = query["node"]
            depth = BART._fd_depth(node)
            expected = BART._fd_log_trans_prior(
                bitsf32(query["partial_ratio"]),
                query["grow"], query["num_growable"], query["affluent_left"],
                query["affluent_right"], query["rule_left"], query["rule_right"],
                s.p_split[depth + 1], s.p_split[depth + 2], s.p_split[depth + 2]
            )
            record!(tallies["complete_ratio"], expected, bitsf32(value))
            record!(
                tallies["log_trans_prior"], bitsf32(query["expected_move"]),
                bitsf32(value)
            )
        end
    end
    for (case, res) in zip(request["likelihood"], result["likelihood"])
        nl, nr = case["counts"]
        sl, sr = bitsf32.(case["sums"])
        eci = bitsf32(case["error_cov_inv"])
        lpci = bitsf32(case["leaf_prior_cov_inv"])
        value = BART._fd_log_likelihood_ratio((sl, sr, sl + sr), (nl, nr, nl + nr), eci, lpci)
        record!(tallies["log_likelihood_ratio"], value, bitsf32(res["log_ratio"]))
        # Its parts: the three variance terms (no transcendental), the log
        # term (one `log`), and the whole with bartz's log term substituted.
        lrt = ntuple(j -> eci * BART._fd_leaf_terms((nl, nr, nl + nr)[j], eci, lpci)[2], 3)
        for j in 1:3
            record!(tallies["likelihood_variance_terms"], lrt[j], bitsf32(res["lrt"][j]))
        end
        prior_lrt = eci * (inv(lpci) * eci)
        log_term = log(lrt[1] * lrt[2] / (prior_lrt * lrt[3])) / 2
        record!(tallies["likelihood_log_term"], log_term, bitsf32(res["log_sqrt_term"]))
        st = sl + sr
        quadratic = 0.5f0 * (sl * sl * lrt[1] + sr * sr * lrt[2] - st * st * lrt[3])
        record!(
            tallies["likelihood_given_log_term"],
            bitsf32(res["log_sqrt_term"]) + quadratic, bitsf32(res["log_ratio"])
        )
        z = bitsf32.(case["z"])
        sums = (sl + sr, sl, sr)
        counts = (nl + nr, nl, nr)
        for j in 1:3
            leaf = BART._fd_leaf_value(sums[j], counts[j], eci, lpci, z[j])
            record!(tallies["leaf_value"], leaf, bitsf32(res["leaves"][j]))
        end
    end
    for (case, res) in zip(request["weighted_likelihood"], result["weighted_likelihood"])
        wl, wr = bitsf32.(case["precisions"])
        sl, sr = bitsf32.(case["sums"])
        eci = bitsf32(case["error_cov_inv"])
        lpci = bitsf32(case["leaf_prior_cov_inv"])
        precisions = (wl, wr, wl + wr)
        value = BART._fd_log_likelihood_ratio((sl, sr, sl + sr), precisions, eci, lpci)
        record!(tallies["weighted_log_likelihood_ratio"], value, bitsf32(res["log_ratio"]))
        for j in 1:3
            lrt = eci * BART._fd_leaf_terms(precisions[j], eci, lpci)[2]
            record!(tallies["weighted_likelihood_variance_terms"], lrt, bitsf32(res["lrt"][j]))
        end
        z = bitsf32.(case["z"])
        sums = (sl + sr, sl, sr)
        totals = (wl + wr, wl, wr)
        for j in 1:3
            leaf = BART._fd_leaf_value(sums[j], totals[j], eci, lpci, z[j])
            record!(tallies["weighted_leaf_value"], leaf, bitsf32(res["leaves"][j]))
        end
    end
    # The blocked mass: per predictor, the log of the sum over the internal
    # nodes where it has no cutpoint left of lambda_u / e_u, with bartz's
    # lambda_u, computed by the package in Float64 (`_fd_log_eligible!`) and
    # compared by relative difference; which predictors are blocked at all
    # must agree exactly.
    for (case, res) in zip(request["blocked"], result["blocked"])
        var = Int32.(case["heap_var"])
        cut = Int32.(case["heap_cut"])
        ncuts = Int32.(case["ncuts"])
        p = length(ncuts)
        raw = Float64.(bitsf32.(case["log_s"]))
        top = maximum(raw)
        lw = raw .- (top + log(sum(exp.(raw .- top))))
        eligible = zeros(Bool, p)
        mine = fill(-Inf, p)
        for u in eachindex(cut)
            cut[u] == 0 && continue
            log_e, all_eligible = BART._fd_log_eligible!(eligible, lw, var, cut, ncuts, u)
            all_eligible && continue
            weight = log(Float64(bitsf32(res["lambda"][u + 1]))) - log_e
            for v in 1:p
                eligible[v] || (mine[v] = BART._fd_logaddexp(mine[v], weight))
            end
        end
        theirs = Float64.(bitsf32.(res["log_blocked"]))
        for v in 1:p
            record!(tallies["blocked_set"], Int(isfinite(mine[v])), Int(isfinite(theirs[v])))
            if isfinite(mine[v]) && isfinite(theirs[v])
                blocked_count += 1
                blocked_rel = max(blocked_rel, abs(expm1(theirs[v] - mine[v])))
            end
        end
    end
    for (s, case, res) in zip(samplers, request["forests"], result["forests"])
        D = s.max_depth
        ninternal = size(s.cut, 1)
        var3 = reshape(s.var, size(s.var)..., 1)
        cut3 = reshape(s.cut, size(s.cut)..., 1)
        leaf3 = reshape(s.leaf, size(s.leaf)..., 1)
        for (j, i) in enumerate(case["rows"])
            value = BART._fd_forest_value(s.data.bins, i, var3, cut3, leaf3, 1, ninternal)
            record!(tallies["forest_value"], value, bitsf32(res["values"][j]))
            for t in 1:size(s.cut, 2)
                node = 1
                while node <= ninternal && s.cut[node, t] != 0
                    node = 2node + (s.data.bins[i, s.var[node, t]] >= s.cut[node, t])
                end
                record!(tallies["leaf_index"], node, res["indices"][t][j])
            end
        end
    end
    report = Dict{String, Any}(name => summary(tally) for (name, tally) in tallies)
    report["blocked_mass"] = Dict(
        "count" => blocked_count, "mismatches" => 0,
        "max_ulp" => 0, "max_relative_difference" => blocked_rel
    )
    return report
end

"Run the whole P0 comparison against the live engine."
function p0_run(; seed = 1, dir = mktempdir())
    request, samplers = p0_request(; seed = seed)
    first = run_adapter("kernels", request; dir = dir)
    p0_complete_queries!(request, samplers, first)
    result = run_adapter("kernels", request; dir = dir)
    report = p0_compare(request, samplers, result)
    return Dict(
        "bartz_version" => result["bartz_version"],
        "jax_version" => result["jax_version"], "kernels" => report
    )
end

# ─── P2 statistical equivalence ─────────────────────────────────────────────

manifest() = JSON.parsefile(MANIFEST_PATH)

"""
    workloads_for(manifest, plan_name) -> Vector

The workloads a plan runs. A plan that lists `workloads` runs only those; a
workload that lists `plans` runs only under those (amendment 3 added a
workload for one plan of its own). Without either list, every workload runs
under every plan, as before amendment 3.
"""
function workloads_for(manifest::AbstractDict, plan_name::AbstractString)
    plan = manifest[plan_name]
    return [
        entry for entry in manifest["workloads"]
            if (!haskey(plan, "workloads") || entry["id"] in plan["workloads"]) &&
            (!haskey(entry, "plans") || plan_name in entry["plans"])
    ]
end

friedman(x) = 10 * sin(pi * x[1] * x[2]) + 20 * (x[3] - 0.5)^2 + 10 * x[4] + 5 * x[5]

"""
    workload(entry) -> NamedTuple

The data of a manifest workload, from its generator: `X`, `y`, `probes` and
the SHA-256 of their bytes (to compare with the manifest's `data_sha256`).
"""
function workload(entry::AbstractDict)
    rng = StableRNG(entry["generator_seed"])
    id = entry["id"]
    if startswith(id, "friedman")
        # `n` and `noise_sd` are declared by the workload of amendment 3; the
        # first Friedman workload declares neither (400 rows, unit noise).
        n, p = get(entry, "n", 400), 10
        noise_sd = get(entry, "noise_sd", nothing)
        X = rand(rng, n, p)
        noise = randn(rng, n)
        noise_sd === nothing || (noise .*= noise_sd)
        y = [friedman(view(X, i, :)) for i in 1:n] .+ noise
        probes = [
            0.5 0.5 0.5 0.5 0.5 fill(0.5, 1, 5);
            0.2 0.8 0.3 0.6 0.4 fill(0.5, 1, 5);
            0.9 0.9 0.5 0.1 0.9 fill(0.5, 1, 5);
            0.1 0.3 0.8 0.9 0.2 fill(0.5, 1, 5);
            0.7 0.2 0.1 0.4 0.6 fill(0.5, 1, 5)
        ]
    elseif startswith(id, "step")
        n, p = 300, 4
        X = rand(rng, n, p)
        y = 2.0 .* (X[:, 1] .> 0.5) .- 1.0 .* (X[:, 2] .> 0.3) .+ X[:, 3] .+
            0.5 .* randn(rng, n)
        probes = [
            0.25 0.2 0.5 0.5; 0.75 0.2 0.5 0.5; 0.25 0.8 0.5 0.5; 0.75 0.8 0.5 0.5;
            0.5 0.5 0.1 0.9
        ]
    else
        error("unknown workload $id")
    end
    digest = bytes2hex(
        sha256(
            vcat(
                reinterpret(UInt8, vec(X)), reinterpret(UInt8, y),
                reinterpret(UInt8, vec(probes))
            )
        )
    )
    return (X = X, y = y, probes = probes, data_sha256 = digest)
end

"""
    compare_workload(entry, plan_name, seed_label; dir) -> Dict

Both sides of one workload under one plan: the package's fixed-depth sampler
(Float64, host loops) and bartz, with the same binned design, transformed
response, priors and calibration; then the screen of the manifest.
"""
function compare_workload(
        entry::AbstractDict, plan_name::AbstractString,
        seed_label::Integer; dir = mktempdir(), manifest = manifest()
    )
    plan = manifest[plan_name]
    data = workload(entry)
    model = entry["model"]
    D = model["max_depth"]
    nchains, nburn, nsave = plan["chains"], plan["burn"], plan["nsave"]
    nthin = get(plan, "thin", 1)
    keywords = (
        max_depth = D, ntrees = model["ntrees"], min_leaf_n = model["min_leaf_n"],
        alpha = model["alpha"], beta = model["beta"], k = model["k"], nu = model["nu"],
        calibration_q = model["calibration_q"],
    )
    start = time()
    fit = bart_fixed_depth(
        data.X, data.y; nchains = nchains, nburn = nburn, nsave = nsave,
        nthin = nthin, seed = seed_label, keywords...
    )
    package_seconds = time() - start
    transform = fit.data.transform
    center, scale = Float64(transform.offset), Float64(transform.scale)
    ystar = (data.y .- center) ./ scale
    tau2 = 0.25 / (model["k"]^2 * model["ntrees"])
    sigma2_init = fit.model.sigest_transformed^2
    probe_bins = bin_predictors(fit.data, data.probes)
    request = Dict(
        "X" => [Int.(fit.data.bins[:, v]) for v in axes(fit.data.bins, 2)],
        "y" => Float32.(ystar), "max_split" => [length(c) for c in fit.data.cutpoints],
        "probes" => [Int.(probe_bins[:, v]) for v in axes(probe_bins, 2)],
        "levels" => D + 1, "alpha" => model["alpha"], "beta" => model["beta"],
        "tau2" => tau2, "nu" => model["nu"], "lambda" => fit.model.lambda,
        "sigma2_init" => sigma2_init, "min_leaf_n" => model["min_leaf_n"],
        "ntrees" => model["ntrees"], "nburn" => nburn, "nsave" => nsave, "thin" => nthin,
        "seeds" => [mod(seed_label, 1_000_000) * 10 + c for c in 1:nchains]
    )
    engine = run_adapter("chains", request; dir = dir)
    nprobes = size(data.probes, 1)
    # Functionals in original units, `chains x draws`.
    package = Dict{String, Matrix{Float64}}()
    package["sigma2"] = permutedims(Float64.(fit.sigma) .^ 2)
    draws = predict(fit, data.probes; draws = true)
    for q in 1:nprobes
        package["f($q)"] = permutedims(Float64.(draws[:, :, q]))
    end
    leaves = zeros(nchains, nsave)
    for c in 1:nchains, d in 1:nsave
        slot = (c - 1) * nsave + d
        leaves[c, d] = 1 + count(!=(0), view(fit.cut, :, :, slot)) / size(fit.cut, 2)
    end
    package["tree_size_mean_leaves"] = leaves
    bartz = Dict{String, Matrix{Float64}}()
    chains = engine["chains"]
    bartz["sigma2"] = permutedims(hcat([scale^2 .* Float64.(ch["sigma2"]) for ch in chains]...))
    for q in 1:nprobes
        bartz["f($q)"] = permutedims(
            hcat(
                [
                    center .+ scale .* [Float64(f[q]) for f in ch["f"]]
                        for ch in chains
                ]...
            )
        )
    end
    bartz["tree_size_mean_leaves"] = permutedims(
        hcat(
            [
                Float64.(ch["mean_leaves"])
                    for ch in chains
            ]...
        )
    )
    comparison = OracleRunner.compare(
        package, collect(bartz), entry["margins"], manifest["policy"];
        label_a = "package", label_b = "bartz"
    )
    return Dict{String, Any}(
        "workload" => entry["id"], "plan" => plan_name,
        "seed_label" => seed_label, "data_sha256" => data.data_sha256,
        "data_sha256_declared" => entry["data_sha256"], "chains" => nchains,
        "burn" => nburn, "thin" => nthin, "nsave" => nsave, "package_seconds" => package_seconds,
        "bartz_seconds" => sum(ch["wall_seconds"] for ch in chains),
        "bartz_version" => engine["bartz_version"], "jax_version" => engine["jax_version"],
        "comparison" => comparison
    )
end

end # module
