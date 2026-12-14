# M9, "Fixed-depth and GPU": the fixed-depth (heap-layout) model ported from
# bartz 0.14.0 (src/fixeddepth.jl), on the host. Layers T2 to T4 and T8 of
# design note plan/testing-and-validation, against the independent references
# of tree_reference.jl, grid_tree_reference.jl and ensemble_reference.jl
# (none of which uses the package):
#
# - eligible cutpoint ranges and the integrated-likelihood ratio equal the
#   references;
# - the transition and prior term of every grow and prune move on every tree
#   of an enumerated support equals the ratio of proposal probabilities and
#   prior masses computed independently (bartz's proposal: a growable leaf
#   with probability proportional to the split probability of its depth);
# - the sampler, run as a chain, reproduces the exact posterior of small
#   problems: tree structures, the regression function at probes and the
#   noise variance, under depth limits that bind and a minimum leaf size;
# - against the package's pointer-based sampler, which targets the same model
#   (`constraint_policy = :globally_conditioned_prior` with the same
#   `max_depth` and `min_leaf_n`), the posterior means of the noise variance
#   and of the regression function agree.
#
# Tolerances: 1e-11 for deterministic quantities; for chains the batch means
# of test_sampler_exact.jl with its thresholds (5 standard errors, a separate
# bound on each standard error). Seeds are fixed and were not selected.

using StableRNGs: StableRNG

# Heap index of a reference path of :l and :r steps.
fd_node(lr) = foldl((node, step) -> 2node + (step === :r), lr; init = 1)

# Load a reference tree (nested tuples) into tree `t` of a sampler: rules,
# and the growable flags from the reference's eligibility.
function fd_load!(s, t, tree, support)
    s.var[:, t] .= 0
    s.cut[:, t] .= 0
    s.growable[:, t] .= false
    ninternal = size(s.cut, 1)
    function walk(subtree, node, path)
        if subtree === nothing
            node <= ninternal &&
                (s.growable[node, t] = !isempty(GridTreeReference.eligible(support, path)))
            return
        end
        v, k, left, right = subtree
        s.var[node, t] = v
        s.cut[node, t] = k
        walk(left, 2node, vcat(path, [(v, k, true)]))
        return walk(right, 2node + 1, vcat(path, [(v, k, false)]))
    end
    walk(tree, 1, [])
    return s
end

# The canonical heap encoding of tree `t`: cutpoints, and variables where a
# cutpoint is set.
function fd_key!(key::Vector{Int32}, s, t)
    ninternal = size(s.cut, 1)
    for node in 1:ninternal
        c = s.cut[node, t]
        key[node] = c
        key[ninternal + node] = c == 0 ? 0 : s.var[node, t]
    end
    return key
end

function fd_reference_key(tree, ninternal)
    key = zeros(Int32, 2 * ninternal)
    function walk(subtree, node)
        subtree === nothing && return
        v, k, left, right = subtree
        key[node] = k
        key[ninternal + node] = v
        walk(left, 2node)
        return walk(right, 2node + 1)
    end
    walk(tree, 1)
    return key
end

# The independent proposal of the fixed-depth sampler on an enumerated
# support: the probability of proposing the grow of leaf `lr` with rule
# `(v, k)` from `tree`, and of proposing the prune that undoes it.
function fd_grow_probability(support, tree, lr, path, v, k)
    sites = GridTreeReference.grow_sites(support, tree)
    cherries = TreeReference.cherry_paths(tree)
    p_grow = isempty(sites) ? 0.0 : isempty(cherries) ? 1.0 : 0.5
    weight(depth) = support.alpha / (1 + depth)^support.beta
    total = sum(weight(length(site[1])) for site in sites)
    return p_grow * weight(length(lr)) / total *
        GridTreeReference.rule_proposal(support, path, v, k)
end

function fd_prune_probability(support, tree)
    sites = GridTreeReference.grow_sites(support, tree)
    cherries = TreeReference.cherry_paths(tree)
    p_prune = isempty(cherries) ? 0.0 : isempty(sites) ? 1.0 : 0.5
    return p_prune / length(cherries)
end

# An exact case: a small problem, a fixed-depth support, and its exact
# posterior with the noise variance integrated.
function fd_exact_case(
        name, X, y, probes; m, k, sigest, max_depth, min_leaf_n,
        joint_states, alpha = 0.5, beta = 2.0, nu = 3.0
    )
    sampler = FixedDepthSampler(
        X, y; ntrees = m, k = k, sigest = sigest, alpha = alpha,
        beta = beta, nu = nu, max_depth = max_depth, min_leaf_n = min_leaf_n, seed = 0
    )
    cuts = deepcopy(sampler.data.cutpoints)
    weights = ones(size(X, 2))
    grid = GridTreeReference.Support(
        Matrix{Float64}(X), cuts, alpha, beta, max_depth,
        min_leaf_n, weights, false, 0, 1.0
    )
    routing = TreeReference.Support(
        Matrix{Float64}(X), cuts, alpha, beta, max_depth,
        min_leaf_n, weights
    )
    enumerated = GridTreeReference.enumerate_trees(grid)
    tau2 = 0.25 / (k^2 * m)
    ystar = M4Tiny.transformed(y).ystar
    reference = EnsembleReference.posterior(
        routing, ystar, m, tau2, nu,
        sampler.model.lambda, Matrix{Float64}(probes); enumerated = enumerated
    )
    return (
        name = name, X = X, y = y, probes = probes, m = m, k = k, sigest = sigest,
        alpha = alpha, beta = beta, nu = nu, max_depth = max_depth, min_leaf_n = min_leaf_n,
        joint_states = joint_states, reference = reference, tau2 = tau2,
        nenumerated = length(enumerated),
    )
end

const FD_BATCHES = 60
const FD_BATCH_LENGTH = 20_000
const FD_Z = 5.0

function fd_exact_chain(case, seed)
    sampler = FixedDepthSampler(
        case.X, case.y; ntrees = case.m, k = case.k,
        sigest = case.sigest, alpha = case.alpha, beta = case.beta, nu = case.nu,
        max_depth = case.max_depth, min_leaf_n = case.min_leaf_n, seed = seed
    )
    reference = case.reference
    ninternal = size(sampler.cut, 1)
    tree_index = Dict(
        fd_reference_key(tree, ninternal) => i
            for (i, tree) in enumerate(reference.trees)
    )
    ntrees_enumerated = length(reference.trees)
    joint = zeros(Int, ntuple(_ -> ntrees_enumerated, case.m))
    for (i, state) in enumerate(reference.states)
        joint[state...] = i
    end
    nstates = case.joint_states ? length(reference.states) : ntrees_enumerated
    probe_bins = bin_predictors(sampler.data, case.probes)
    sample!(sampler, 2_000)
    return fd_exact_loop!(
            sampler, tree_index, joint, case.joint_states, nstates,
            probe_bins
        ), sampler
end

function fd_exact_loop!(
        sampler::FixedDepthSampler, tree_index::Dict{Vector{Int32}, Int},
        joint::Array{Int}, joint_states::Bool, nstates::Int, probe_bins::Matrix
    )
    m = size(sampler.cut, 2)
    ninternal = size(sampler.cut, 1)
    nprobes = size(probe_bins, 1)
    columns = nstates + 2 * nprobes + 2
    batch_means = zeros(FD_BATCHES, columns)
    key = zeros(Int32, 2 * ninternal)
    keys = zeros(Int, m)
    for batch in 1:FD_BATCHES, _ in 1:FD_BATCH_LENGTH
        sample!(sampler, 1)
        for t in 1:m
            keys[t] = tree_index[fd_key!(key, sampler, t)]
        end
        state = joint_states ? joint[keys...] : keys[1]
        batch_means[batch, state] += 1
        for q in 1:nprobes
            f = 0.0
            for t in 1:m
                node = 1
                while node <= ninternal && sampler.cut[node, t] != 0
                    node = 2node + (probe_bins[q, sampler.var[node, t]] >= sampler.cut[node, t])
                end
                f += sampler.leaf[node, t]
            end
            batch_means[batch, nstates + q] += f
            batch_means[batch, nstates + nprobes + q] += f^2
        end
        batch_means[batch, columns - 1] += sampler.sigma2
        batch_means[batch, columns] += 1 / sampler.sigma2
    end
    batch_means ./= FD_BATCH_LENGTH
    return batch_means
end

function fd_exact_targets(case)
    reference = case.reference
    states = if case.joint_states
        reference.probabilities
    else
        marginal = zeros(length(reference.trees))
        for (state, probability) in zip(reference.states, reference.probabilities)
            marginal[state[1]] += probability
        end
        marginal
    end
    return vcat(
        states, reference.probe_mean, reference.probe_second, reference.mean_v,
        reference.mean_precision
    )
end

@testset "Fixed-depth model (M9)" begin
    @testset "options, model and validation" begin
        X = reshape(collect(0.0:0.05:1.95), 40, 1)
        y = sin.(3 .* vec(X))
        s = FixedDepthSampler(X, y; max_depth = 3, ntrees = 4, min_leaf_n = 2, seed = 1)
        @test s.model.max_depth == 3
        @test s.model.min_leaf_n == 2
        @test s.model.constraint_policy === :globally_conditioned_prior
        @test s.model.forced_terminal_policy === :no_grid_rule_or_max_depth
        @test s.model.model_id == "fixed_depth_heap_grid_conditioned"
        @test size(s.cut) == (7, 4) && size(s.leaf) == (15, 4)
        @test eltype(BART._fd_leaf_index(s.engine)) == UInt8
        @test eltype(
            BART._fd_leaf_index(
                FixedDepthSampler(
                    X, y; max_depth = 8, ntrees = 1,
                    seed = 1
                ).engine
            )
        ) == UInt16
        # The same model as the pointer sampler's matched prior, so the same
        # fingerprint apart from the label.
        pointer = BARTSampler(
            X, y; ntrees = 4, max_depth = 3, min_leaf_n = 2, seed = 1,
            constraint_policy = :globally_conditioned_prior
        )
        @test model_fingerprint(s.model) != model_fingerprint(pointer.model)
        @test_throws "max_depth must be at most 15" FixedDepthSampler(X, y; max_depth = 16)
        @test_throws ArgumentError FixedDepthSampler(X, y; max_depth = -1)
        @test_throws "device = :gpu is not supported" FixedDepthSampler(X, y; device = :gpu)
        @test_throws "unsupported keyword swap_weight" bart_fixed_depth(X, y; swap_weight = 0.1)
        @test_throws "chain is an option of FixedDepthSampler" bart_fixed_depth(X, y; chain = 2)
        @test_throws ArgumentError FixedDepthSampler(X, y; sample_sigma2 = 1)
        @test_throws ArgumentError FixedDepthSampler(X, y; refresh_every = 0)
        fit = bart_fixed_depth(
            X, y; max_depth = 2, ntrees = 3, nburn = 2, nsave = 3,
            seed = 1
        )
        @test_throws "device = :gpu is not supported" predict(fit, X; device = :gpu)
        @test_throws "Xnew must have the 1 columns of X" predict(fit, zeros(2, 2))
        @test occursin("maximum depth 2", sprint(show, fit))
    end

    @testset "eligible ranges and the Gaussian kernels against the references" begin
        X = M4Tiny.P2.X
        cuts = M4Tiny.midpoints(Matrix{Float64}(X))
        for D in (1, 2, 3)
            support = GridTreeReference.Support(
                Matrix{Float64}(X), cuts, 0.5, 2.0, D, 1,
                ones(2), false, 0, 1.0
            )
            s = FixedDepthSampler(X, M4Tiny.P2.y; max_depth = D, ntrees = 1, seed = 1)
            @test s.data.cutpoints == cuts
            checked = 0
            for tree in GridTreeReference.all_grid_trees(support)
                fd_load!(s, 1, tree, support)
                sites = GridTreeReference.grow_sites(support, tree)
                for (lr, path) in sites
                    node = fd_node(lr)
                    for v in 1:2
                        l, r = BART._fd_split_range(
                            view(s.var, :, 1), view(s.cut, :, 1),
                            s.ncuts, node, v
                        )
                        expected = [
                            k for (w, k) in GridTreeReference.eligible(support, path)
                                if w == v
                        ]
                        @test collect(l:(r - 1)) == expected
                        checked += 1
                    end
                end
            end
            @test checked > 0
        end
        rng = StableRNG(9)
        for _ in 1:50
            nl, nr = rand(rng, 0:6), rand(rng, 0:6)
            rl, rr = randn(rng, nl), randn(rng, nr)
            v, tau2 = 0.2 + rand(rng), 0.05 + rand(rng)
            value = BART._fd_log_likelihood_ratio(
                (
                    sum(rl; init = 0.0), sum(rr; init = 0.0),
                    sum(rl; init = 0.0) + sum(rr; init = 0.0),
                ), (nl, nr, nl + nr), 1 / v,
                1 / tau2
            )
            expected = TreeReference.leaf_loglik(rl, v, tau2) +
                TreeReference.leaf_loglik(rr, v, tau2) -
                TreeReference.leaf_loglik(vcat(rl, rr), v, tau2)
            @test m2_close(value, expected)
            var_post, mean_factor = BART._fd_leaf_terms(nl, 1 / v, 1 / tau2)
            @test m2_close(var_post, 1 / (nl / v + 1 / tau2))
            @test m2_close(
                mean_factor * sum(rl; init = 0.0),
                (sum(rl; init = 0.0) / v) / (nl / v + 1 / tau2)
            )
        end
    end

    @testset "transition and prior terms of every move on enumerated supports" begin
        cases = [
            (M4Tiny.P2.X, 1), (M4Tiny.P2.X, 2), (M4Tiny.P2.X, 3), (M4Tiny.P1.X, 2),
            (M4Tiny.P1.X, 3),
        ]
        for (X, D) in cases
            p = size(X, 2)
            cuts = M4Tiny.midpoints(Matrix{Float64}(X))
            support = GridTreeReference.Support(
                Matrix{Float64}(X), cuts, 0.8, 1.5, D, 1,
                ones(p), false, 0, 1.0
            )
            s = FixedDepthSampler(
                X, collect(1.0:size(X, 1)); max_depth = D, ntrees = 1,
                alpha = 0.8, beta = 1.5, seed = 1
            )
            nmoves = 0
            for tree in GridTreeReference.all_grid_trees(support)
                fd_load!(s, 1, tree, support)
                for (lr, path) in GridTreeReference.grow_sites(support, tree)
                    node = fd_node(lr)
                    for (v, k) in GridTreeReference.eligible(support, path)
                        grown = TreeReference.replace_at(tree, lr, (v, k, nothing, nothing))
                        expected = log(
                            fd_prune_probability(support, grown) *
                                GridTreeReference.product_mass(support, grown)
                        ) -
                            log(
                            fd_grow_probability(support, tree, lr, path, v, k) *
                                GridTreeReference.product_mass(support, tree)
                        )
                        move = BART._fd_move(s, 1, true, node, v, Int32(k), 0.0)
                        @test m2_close(move.log_trans_prior, expected)
                        # The same quantity from the grown tree, for its prune.
                        fd_load!(s, 1, grown, support)
                        prune = BART._fd_move(s, 1, false, node, v, Int32(k), 0.0)
                        @test m2_close(prune.log_trans_prior, expected)
                        fd_load!(s, 1, tree, support)
                        nmoves += 1
                    end
                end
            end
            @test nmoves > 0
        end
    end

    @testset "the chain against exact posteriors" begin
        P1, P2 = M4Tiny.P1, M4Tiny.P2
        cases = [
            fd_exact_case(
                "tiny_p2, stumps (max_depth = 1)", P2.X, P2.y, P2.probes; m = 1,
                k = P2.k, sigest = P2.sigest, max_depth = 1, min_leaf_n = 1,
                joint_states = true
            ),
            fd_exact_case(
                "tiny_p2, max_depth = 2, min_leaf_n = 4", P2.X, P2.y, P2.probes;
                m = 1, k = P2.k, sigest = P2.sigest, max_depth = 2, min_leaf_n = 4,
                joint_states = true
            ),
            fd_exact_case(
                "tiny_p2, max_depth = 3 (does not bind)", P2.X, P2.y, P2.probes;
                m = 1, k = P2.k, sigest = P2.sigest, max_depth = 3, min_leaf_n = 1,
                joint_states = true
            ),
            fd_exact_case(
                "tiny_p1, two trees, max_depth = 2", P1.X, P1.y, P1.probes; m = 2,
                k = P1.k, sigest = P1.sigest, max_depth = 2, min_leaf_n = 1,
                joint_states = true
            ),
        ]
        worst_z = 0.0
        for case in cases
            @testset "$(case.name)" begin
                targets = fd_exact_targets(case)
                nstates = length(targets) - 2 * size(case.probes, 1) - 2
                @test isapprox(sum(targets[1:nstates]), 1.0; atol = 1.0e-12)
                for seed in 1:2
                    batch_means, sampler = fd_exact_chain(case, seed)
                    @test BART._fd_check(sampler) < 1.0e-12
                    estimate, mcse = m3_batch_summary(batch_means)
                    @test isapprox(sum(estimate[1:nstates]), 1.0; atol = 1.0e-12)
                    for j in eachindex(targets)
                        scale = j <= nstates ? 0.2 :
                            max(abs(targets[j]), sqrt(case.tau2 * case.m))
                        @test mcse[j] < 0.05 * scale
                        if mcse[j] == 0
                            @test j <= nstates
                            @test targets[j] < 10 / (FD_BATCHES * FD_BATCH_LENGTH)
                            continue
                        end
                        z = abs(estimate[j] - targets[j]) / mcse[j]
                        worst_z = max(worst_z, z)
                        @test z <= FD_Z
                    end
                end
            end
        end
        REFERENCE_MODE.progress &&
            println(stderr, "  fixed-depth exact posteriors: worst |z| = ", worst_z)
    end

    @testset "cached state, Float32 and the residual refresh" begin
        rng = StableRNG(31)
        n = 300
        X = hcat(rand(rng, n, 3), round.(rand(rng, n); digits = 1))
        y = 3 .* X[:, 1] .+ sin.(5 .* X[:, 2]) .+ 0.3 .* randn(rng, n)
        for (D, minleaf, T) in (
                (0, 1, Float64), (1, 1, Float64), (4, 5, Float64),
                (6, 1, Float32), (8, 3, Float32),
            )
            s = FixedDepthSampler(
                X, y; max_depth = D, ntrees = 20, min_leaf_n = minleaf,
                float_type = T, refresh_every = 7, seed = 4
            )
            sample!(s, 40)
            drift = BART._fd_check(s)
            @test drift < (T === Float64 ? 1.0e-12 : 1.0e-5)
            @test maximum(tree_depths(s)) <= D
            @test all(isfinite, s.leaf) && s.sigma2 > 0
            if D == 0
                @test s.grow_proposed == 0 && all(==(0), s.cut)
            end
        end
    end

    @testset "against the pointer sampler on the same model" begin
        rng = StableRNG(57)
        n = 120
        X = rand(rng, n, 3)
        y = ifelse.(X[:, 1] .< 0.5, -0.5, 0.5) .+ X[:, 2] .+ randn(rng, n)
        probes = [0.25 0.5 0.5; 0.75 0.2 0.5; 0.4 0.9 0.1]
        keywords = (ntrees = 20, max_depth = 3, min_leaf_n = 3)
        nchains, nburn, nsave = 4, 500, 10_000
        fd = bart_fixed_depth(
            X, y; nchains = nchains, nburn = nburn, nsave = nsave,
            seed = 101, keywords...
        )
        pointer = bart(
            X, y; nchains = nchains, nburn = nburn, nsave = nsave, seed = 202,
            constraint_policy = :globally_conditioned_prior, keywords...
        )
        series_fd = Dict("sigma2" => permutedims(sigma(fd) .^ 2))
        series_pt = Dict("sigma2" => permutedims(sigma(pointer) .^ 2))
        draws_fd = predict(fd, probes; draws = true)
        draws_pt = predict(pointer, probes; draws = true)
        for q in axes(probes, 1)
            series_fd["f($q)"] = permutedims(draws_fd[:, :, q])
            series_pt["f($q)"] = permutedims(draws_pt[:, :, q])
        end
        for name in keys(series_fd)
            a = OracleRunner.summarize(series_fd[name])
            b = OracleRunner.summarize(series_pt[name])
            @test a.rhat < 1.01 && b.rhat < 1.01
            # Informative on each side: the standard error is a small fraction
            # of the posterior spread.
            @test a.mcse < 0.05 * a.sd && b.mcse < 0.05 * b.sd
            z = abs(a.mean - b.mean) / sqrt(a.mcse^2 + b.mcse^2)
            REFERENCE_MODE.progress &&
                println(
                stderr, "  fixed-depth vs pointer sampler, $name: z = ", z,
                ", rhat ", (a.rhat, b.rhat), ", ess ", (a.ess_bulk, b.ess_bulk),
                ", mcse ", (a.mcse, b.mcse), ", sd ", (a.sd, b.sd)
            )
            @test z <= FD_Z
        end
    end

    @testset "fits, prediction and reproducibility" begin
        X = reshape(collect(0.0:0.025:1.975), 80, 1)
        y = ifelse.(vec(X) .< 1, -1.0, 1.0)
        fit = bart_fixed_depth(
            X, y; max_depth = 2, ntrees = 6, nburn = 20, nsave = 15,
            nchains = 3, seed = 8
        )
        again = bart_fixed_depth(
            X, y; max_depth = 2, ntrees = 6, nburn = 20, nsave = 15,
            nchains = 3, seed = 8
        )
        @test fit.leaf == again.leaf && fit.cut == again.cut && fit.sigma == again.sigma
        # Chain c is the c-th stream of the seed, whatever the number of chains.
        single = bart_fixed_depth(
            X, y; max_depth = 2, ntrees = 6, nburn = 20, nsave = 15,
            nchains = 1, seed = 8
        )
        @test single.leaf == fit.leaf[:, :, 1:15]
        draws = predict(fit, X; draws = true)
        @test size(draws) == (15, 3, 80)
        @test predict(fit, X) ≈ vec(sum(draws; dims = (1, 2))) ./ 45
        @test fitted(fit) ≈ predict(fit, X)
        # Each draw by hand: the sum over trees of the leaf each row reaches.
        bins = bin_predictors(fit.data, X)
        for d in (1, 17, 45), i in (1, 40, 80)
            f = 0.0
            for t in 1:6
                node = 1
                while node <= 3 && fit.cut[node, t, d] != 0
                    node = 2node + (bins[i, fit.var[node, t, d]] >= fit.cut[node, t, d])
                end
                f += fit.leaf[node, t, d]
            end
            c, k = divrem(d - 1, 15)
            @test draws[k + 1, c + 1, i] ≈ mean_to_original(fit.data.transform, f)
        end
        s = FixedDepthSampler(X, y; max_depth = 2, ntrees = 6, seed = 8, chain = 2)
        sample!(s, 35)
        @test s.leaf == fit.leaf[:, :, 30]
        @test size(sigma(fit)) == (15, 3)
        @test length(fitted(s)) == 80
    end
end
