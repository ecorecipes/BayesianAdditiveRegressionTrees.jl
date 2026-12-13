# M3 gate, prior-only run: with the likelihood switched off
# (`BARTSampler(...; prior_only = true)`) the sampler targets the prior, and
# its long-run frequencies must match the tree prior, the leaf prior and the
# noise prior.
#
# References.
# - Analytic. The root of this design has legal rules on two of its three
#   predictors (the third is constant), so a tree is root-only with
#   probability 1 - alpha, its root splits on predictor v with probability
#   alpha / 2, and on the labelled rule (v, c) with probability
#   alpha / 2 / K_v. At any fixed x the ensemble is a sum of m independent
#   N(0, tau2) leaf values whatever the structures, so f(x) has mean 0 and
#   variance m tau2 = (0.5 / k)^2. The precision 1 / v is
#   Gamma(nu / 2, rate = nu lambda / 2), and P(sigma < sigest) is the
#   calibration probability q.
# - `draw_tree`. Depth and size frequencies have no closed form here; they
#   are compared with independent draws from `draw_tree`, whose distribution
#   the M2 suite checks against complete enumeration.
#
# Chain quantities use batch means (M3P_BATCHES batches); the comparisons
# with `draw_tree` combine the chain's standard error with the binomial
# standard error of the independent draws. The threshold is 5 standard
# errors, the seeds are fixed and were not selected, and each standard error
# must be small in absolute terms. With batches of 2,000 sweeps the z-scores
# were as good, but two standard errors of root-variable frequencies were
# 0.0102 against the bound of 0.01, so the batches are 4,000 sweeps.

using SpecialFunctions: gamma_inc

const M3P_BATCHES = 60
const M3P_BATCH_LENGTH = 4_000
const M3P_Z = 5.0
const M3P_DEPTH_CAP = 4
const M3P_PER_TREE = 12

# The depth of a tree: the largest depth of a leaf.
function m3_tree_depth(tree::Tree)
    depth = 0
    for node in leaves(tree)
        depth = max(depth, Int(tree.depth[node]))
    end
    return depth
end

# Run the prior-only chain and return the batch means. Column layout, with
# trees 1 and m both recorded (the first and the last tree of the sweep):
#   per tree (2 trees): depth 0..4+ (5), root variable 1, 2, 3 (3),
#   three labelled root rules (3), number of leaves (1)  -> 12
#   per probe: f, f^2
#   noise: 1 / v, (1 / v)^2, indicator of sigma < sigest
function m3_prior_chain!(
        sampler::BARTSampler, probe_bins::Matrix, rules::NTuple{3, Tuple{Int, Int}},
        sigest_transformed::Float64
    )
    m = length(sampler.trees)
    nprobes = size(probe_bins, 1)
    columns = 2 * M3P_PER_TREE + 2 * nprobes + 3
    batch_means = zeros(M3P_BATCHES, columns)
    for batch in 1:M3P_BATCHES, _ in 1:M3P_BATCH_LENGTH
        sample!(sampler, 1)
        for (slot, j) in enumerate((1, m))
            tree = sampler.trees[j].tree
            base = (slot - 1) * M3P_PER_TREE
            depth = m3_tree_depth(tree)
            batch_means[batch, base + min(depth, M3P_DEPTH_CAP) + 1] += 1
            if tree.nleaves > 1
                variable, cutpoint = Int(tree.variable[1]), Int(tree.cutpoint[1])
                batch_means[batch, base + 5 + variable] += 1
                for (r, rule) in enumerate(rules)
                    batch_means[batch, base + 8 + r] += (variable, cutpoint) == rule
                end
            end
            batch_means[batch, base + 12] += tree.nleaves
        end
        for probe in 1:nprobes
            f = 0.0
            for state in sampler.trees
                f += state.tree.value[leaf_node(state.tree, probe_bins, probe)]
            end
            batch_means[batch, 2 * M3P_PER_TREE + 2 * probe - 1] += f
            batch_means[batch, 2 * M3P_PER_TREE + 2 * probe] += f^2
        end
        precision = 1 / sampler.sigma2
        batch_means[batch, columns - 2] += precision
        batch_means[batch, columns - 1] += precision^2
        batch_means[batch, columns] += sqrt(sampler.sigma2) < sigest_transformed
    end
    batch_means ./= M3P_BATCH_LENGTH
    return batch_means
end

@testset "Prior-only run" begin
    n = 12
    x1 = collect(1.0:n)                       # 11 cutpoints
    x2 = repeat([0.0, 1.0, 2.0], 4)           # 2 cutpoints, ties
    x3 = fill(7.0, n)                         # constant: no rule
    X = hcat(x1, x2, x3)
    y = sin.(x1) .+ 0.1 .* x2
    m = 4
    k = 2.0
    alpha, beta = 0.95, 2.0
    nu, q = 3.0, 0.9
    probes = [1.0 0.0 7.0; 6.5 1.0 7.0; 100.0 2.0 -3.0]

    make(seed) = BARTSampler(
        X, y; ntrees = m, k = k, sigest = 0.4, alpha = alpha, beta = beta,
        nu = nu, calibration_q = q, seed = seed, prior_only = true
    )
    reference = make(0)
    data, prior = reference.data, reference.prior
    @test length.(data.cutpoints) == [11, 2, 0]
    tau2 = 0.25 / (k^2 * m)
    lambda = reference.model.lambda
    probe_bins = bin_predictors(data, probes)

    # Independent draws from the tree prior.
    ndraws = 200_000
    rng = StableRNG(20261127)
    depth_counts = zeros(Int, M3P_DEPTH_CAP + 1)
    leaves_total = 0.0
    leaves_sq = 0.0
    for _ in 1:ndraws
        tree = draw_tree(rng, data, prior).tree
        depth_counts[min(m3_tree_depth(tree), M3P_DEPTH_CAP) + 1] += 1
        leaves_total += tree.nleaves
        leaves_sq += tree.nleaves^2
    end
    depth_frequency = depth_counts ./ ndraws
    depth_se = sqrt.(depth_frequency .* (1 .- depth_frequency) ./ ndraws)
    leaves_mean = leaves_total / ndraws
    leaves_se = sqrt((leaves_sq / ndraws - leaves_mean^2) / ndraws)
    # The draws themselves agree with the analytic root probability.
    @test abs(depth_frequency[1] - (1 - alpha)) <= M3P_Z * depth_se[1]

    rules = ((1, 4), (1, 11), (2, 1))
    columns = 2 * M3P_PER_TREE + 2 * 3 + 3
    worst_z = 0.0
    for seed in 1:3
        sampler = make(seed)
        sample!(sampler, 2_000)
        batch_means = m3_prior_chain!(
            sampler, probe_bins, rules,
            reference.model.sigest_transformed
        )
        estimate, mcse = m3_batch_summary(batch_means)
        @test validate_sampler(sampler)
        # Nothing is conditioned on the data: no step was a self-loop, and
        # both move types were proposed and accepted.
        counts = move_counts(sampler)
        @test counts.no_move == 0
        @test counts.grow_accepted > 10_000 && counts.prune_accepted > 10_000

        function check(column, target, target_se, max_se)
            @test mcse[column] > 0
            @test mcse[column] < max_se
            z = abs(estimate[column] - target) / sqrt(mcse[column]^2 + target_se^2)
            worst_z = max(worst_z, z)
            @test z <= M3P_Z
        end
        for slot in 1:2
            base = (slot - 1) * M3P_PER_TREE
            # Split-depth frequencies against `draw_tree`, and depth 0
            # against 1 - alpha.
            for d in 0:M3P_DEPTH_CAP
                check(base + d + 1, depth_frequency[d + 1], depth_se[d + 1], 0.01)
            end
            check(base + 1, 1 - alpha, 0.0, 0.01)
            # Root variable: alpha / 2 for the two predictors with a rule;
            # the constant predictor is never used.
            check(base + 6, alpha / 2, 0.0, 0.01)
            check(base + 7, alpha / 2, 0.0, 0.01)
            @test estimate[base + 8] == 0
            # Labelled root rules: alpha / 2 / K_v.
            check(base + 9, alpha / 2 / 11, 0.0, 0.005)
            check(base + 10, alpha / 2 / 11, 0.0, 0.005)
            check(base + 11, alpha / 2 / 2, 0.0, 0.01)
            check(base + 12, leaves_mean, leaves_se, 0.05)
        end
        for probe in 1:3
            # Mean 0 and variance m tau2 = (0.5 / k)^2 on the transformed scale.
            check(2 * M3P_PER_TREE + 2 * probe - 1, 0.0, 0.0, 0.005)
            check(2 * M3P_PER_TREE + 2 * probe, (0.5 / k)^2, 0.0, 0.002)
        end
        @test m * tau2 == (0.5 / k)^2
        # Precision: mean 1 / lambda, second moment (1 + 2 / nu) / lambda^2.
        check(columns - 2, 1 / lambda, 0.0, 0.01 / lambda)
        check(columns - 1, (1 + 2 / nu) / lambda^2, 0.0, 0.05 / lambda^2)
        check(columns, q, 0.0, 0.005)
    end
    REFERENCE_MODE.progress && println(stderr, "  prior-only run: worst |z| = ", worst_z)

    # The direction of the calibration, independently: P(v < sigest^2) from
    # the gamma distribution function of the precision.
    shape, rate = nu / 2, nu * lambda / 2
    @test isapprox(
        gamma_inc(shape, rate / reference.model.sigest_transformed^2)[2], q;
        atol = 1.0e-10
    )

    @testset "prior-only options" begin
        @test_throws ArgumentError BARTSampler(X, y; prior_only = 1)
        @test_throws ArgumentError bart(X, y; prior_only = true)
        @test occursin("prior only", sprint(show, reference))
    end
end
