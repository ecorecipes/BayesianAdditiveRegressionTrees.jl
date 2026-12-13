# M3 gate, exact bounded posterior: the full sampler (structure step, leaf
# draws inside the sweep, noise-variance draw, several trees) is run on
# supports small enough to enumerate, and its long-run frequencies and
# moments are compared with the exact posterior from ensemble_reference.jl.
#
# What is exact. The reference enumerates every tuple of tree structures,
# integrates the leaf values analytically and the noise variance by Simpson's
# rule in log v on 1000 intervals. The same quantities on 500 intervals must
# agree to M3_REFERENCE_TOL = 1e-10 (asserted below; the observed difference
# is of order 1e-16, and 8000 intervals give the same again), so the
# reference is exact for the purpose of a Monte Carlo comparison.
#
# Method. As in test_structure_chain.jl: the chain is cut into M3_BATCHES
# consecutive batches, and the Monte Carlo standard error of a mean is the
# standard deviation of the batch means over sqrt(M3_BATCHES), which accounts
# for autocorrelation when a batch is much longer than the correlation time.
# With four training rows the posterior of a tree is strongly bimodal (root
# against the split trees); the integrated autocorrelation time of the state
# indicators, estimated from batch variances while this file was written, is
# about 250 sweeps, so a batch is 20,000 sweeps (about 80 times that). With
# batches of 5,000 the z-scores were as good but the standard errors of the
# two dominant states exceeded the bound of 0.01 asserted below.
# A comparison passes within M3_Z = 5 standard errors (two-sided Student-t
# tail with 59 degrees of freedom of about 6e-6 per comparison; there are
# about 310 comparisons in this file). Seeds are fixed and were not
# selected. Each standard error must also be small relative to the quantity,
# so that a comparison cannot pass by being uninformative.
#
# Functionals: the frequency of every joint structure state (or of the first
# tree's structure where the joint space has 225 states), the posterior mean
# of f(x) and f(x)^2 at three probes (one below the training range, one
# exactly on a cutpoint, one inside), of the noise variance v and of the
# precision 1 / v. The precision has all moments; v has a finite variance
# here (posterior shape (nu + n) / 2 = 3.5 > 2) but no fourth moment, so its
# standard error is itself noisy and the precision is the sharper check.

const M3_BATCHES = 60
const M3_BATCH_LENGTH = 20_000
const M3_Z = 5.0
const M3_REFERENCE_TOL = 1.0e-10
const M3_EXACT_SEEDS = 1:4

# The transformed response, computed without the package.
function m3_transformed(y)
    lo, hi = extrema(y)
    return (y .- (lo + hi) / 2) ./ (hi - lo)
end

function m3_exact_case(name, X, y, probes; m, k, sigest, joint_states, prior_kwargs...)
    sampler = BARTSampler(X, y; ntrees = m, k = k, sigest = sigest, seed = 0, prior_kwargs...)
    prior = sampler.prior
    support = TreeReference.Support(
        Matrix{Float64}(X), deepcopy(sampler.data.cutpoints),
        prior.alpha, prior.beta, prior.max_depth, prior.min_leaf_n, ones(size(X, 2))
    )
    tau2 = 0.25 / (k^2 * m)
    ystar = m3_transformed(y)
    reference = EnsembleReference.posterior(
        support, ystar, m, tau2, sampler.model.nu,
        sampler.model.lambda, Matrix{Float64}(probes)
    )
    coarse = EnsembleReference.posterior(
        support, ystar, m, tau2, sampler.model.nu,
        sampler.model.lambda, Matrix{Float64}(probes); intervals = 500
    )
    return (
        name = name, X = X, y = y, probes = probes, m = m, k = k, sigest = sigest,
        prior_kwargs = prior_kwargs, joint_states = joint_states, reference = reference,
        coarse = coarse, tau2 = tau2, ystar = ystar, support = support,
    )
end

# Run the sampler and return batch means of: the indicator of every state
# (joint, or of tree 1), f and f^2 at each probe, v and 1 / v; all on the
# transformed scale.
function m3_exact_chain(case, seed)
    sampler = BARTSampler(
        case.X, case.y; ntrees = case.m, k = case.k,
        sigest = case.sigest, seed = seed, case.prior_kwargs...
    )
    reference = case.reference
    ntrees_enumerated = length(reference.trees)
    tree_index = Dict(TreeReference.key(tree) => i for (i, tree) in enumerate(reference.trees))
    state_index = Dict(state => i for (i, state) in enumerate(reference.states))
    nstates = case.joint_states ? length(reference.states) : ntrees_enumerated
    probe_bins = bin_predictors(sampler.data, case.probes)
    sample!(sampler, 2_000)     # burn-in from the root-only start
    # The joint state as an array index: a mixed-radix number over the
    # enumerated trees, mapped to the reference's ordering of the states.
    joint = zeros(Int, ntuple(_ -> ntrees_enumerated, case.m))
    for (state, i) in state_index
        joint[state...] = i
    end
    batch_means = m3_exact_loop!(
        sampler, tree_index, joint, case.joint_states, nstates,
        probe_bins
    )
    return batch_means, sampler
end

# The loop itself, behind a function barrier so that it is compiled for the
# concrete sampler type.
function m3_exact_loop!(
        sampler::BARTSampler, tree_index::Dict{String, Int},
        joint::Array{Int}, joint_states::Bool, nstates::Int, probe_bins::Matrix
    )
    m = length(sampler.trees)
    nprobes = size(probe_bins, 1)
    columns = nstates + 2 * nprobes + 2
    batch_means = zeros(M3_BATCHES, columns)
    keys = [tree_index[tree_key(state.tree)] for state in sampler.trees]
    accepted_before = -1
    for batch in 1:M3_BATCHES, _ in 1:M3_BATCH_LENGTH
        sample!(sampler, 1)
        # Structures change only through an accepted move, so the keys are
        # recomputed only then.
        counts = move_counts(sampler)
        accepted = counts.grow_accepted + counts.prune_accepted
        if accepted != accepted_before
            for j in 1:m
                keys[j] = tree_index[tree_key(sampler.trees[j].tree)]
            end
            accepted_before = accepted
        end
        state = joint_states ? joint[keys...] : keys[1]
        batch_means[batch, state] += 1
        for q in 1:nprobes
            f = 0.0
            for tree_state in sampler.trees
                tree = tree_state.tree
                f += tree.value[leaf_node(tree, probe_bins, q)]
            end
            batch_means[batch, nstates + q] += f
            batch_means[batch, nstates + nprobes + q] += f^2
        end
        batch_means[batch, columns - 1] += sampler.sigma2
        batch_means[batch, columns] += 1 / sampler.sigma2
    end
    batch_means ./= M3_BATCH_LENGTH
    return batch_means
end

function m3_exact_targets(case)
    reference = case.reference
    states = if case.joint_states
        reference.probabilities
    else
        # Marginal of the first tree's structure.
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

@testset "Full sampler against the exact posterior" begin
    x4 = reshape([0.0, 1.0, 2.0, 3.0], 4, 1)
    y4 = [1.0, 2.6, 3.1, 5.0]
    # One probe below the training range, one equal to the cutpoint 1.5 (it
    # goes left), one inside the last interval.
    probes = reshape([-1.0, 1.5, 2.9], 3, 1)
    cases = [
        m3_exact_case(
            "one tree, 15 structures", x4, y4, probes; m = 1, k = 1.0,
            sigest = 0.8, joint_states = true
        ),
        m3_exact_case(
            "two trees, root or stump: 16 joint states", x4, y4, probes; m = 2,
            k = 1.0, sigest = 0.8, joint_states = true, max_depth = 1, alpha = 0.8
        ),
        m3_exact_case(
            "two trees, no depth limit: 225 joint states", x4, y4, probes; m = 2,
            k = 1.0, sigest = 0.8, joint_states = false
        ),
        m3_exact_case(
            "three trees, no predictor: intercept only", zeros(4, 0),
            [1.0, 1.2, 2.0, 5.0], zeros(2, 0); m = 3, k = 1.0, sigest = 0.8,
            joint_states = true
        ),
    ]
    worst_z = 0.0
    for case in cases
        @testset "$(case.name)" begin
            reference = case.reference
            coarse = case.coarse
            # Accuracy of the reference itself.
            @test isapprox(sum(reference.probabilities), 1.0; atol = 1.0e-12)
            @test maximum(abs, reference.probabilities .- coarse.probabilities) <=
                M3_REFERENCE_TOL
            @test isapprox(reference.mean_v, coarse.mean_v; rtol = M3_REFERENCE_TOL)
            @test isapprox(
                reference.mean_precision, coarse.mean_precision;
                rtol = M3_REFERENCE_TOL
            )
            @test maximum(abs, reference.probe_mean .- coarse.probe_mean) <= M3_REFERENCE_TOL
            @test maximum(abs, reference.probe_second .- coarse.probe_second) <=
                M3_REFERENCE_TOL
            # The multivariate-normal likelihood of the reference equals the
            # per-leaf formula of the M2 reference for every single tree.
            for tree in reference.trees
                @test isapprox(
                    EnsembleReference.single_tree_loglik(
                        case.support, tree, case.ystar,
                        0.07, case.tau2
                    ),
                    TreeReference.loglik(case.support, tree, case.ystar, 0.07, case.tau2);
                    atol = 1.0e-11, rtol = 1.0e-11
                )
            end

            targets = m3_exact_targets(case)
            nstates = length(targets) - 2 * size(case.probes, 1) - 2
            for seed in M3_EXACT_SEEDS
                batch_means, sampler = m3_exact_chain(case, seed)
                @test validate_sampler(sampler)
                estimate, mcse = m3_batch_summary(batch_means)
                @test isapprox(sum(estimate[1:nstates]), 1.0; atol = 1.0e-12)
                for j in eachindex(targets)
                    if j <= nstates && nstates == 1
                        # A single state: the indicator is constant.
                        @test estimate[j] == 1.0
                        continue
                    end
                    @test mcse[j] > 0
                    # State frequencies: absolute error below 0.01. Moments:
                    # below 5 % of the spread scale of the quantity.
                    scale = j <= nstates ? 0.2 : max(abs(targets[j]), sqrt(case.tau2 * case.m))
                    @test mcse[j] < 0.05 * scale
                    z = abs(estimate[j] - targets[j]) / mcse[j]
                    worst_z = max(worst_z, z)
                    @test z <= M3_Z
                end
            end
        end
    end
    REFERENCE_MODE.progress && println(stderr, "  exact posterior: worst |z| = ", worst_z)

    @testset "through bart: probe and sigma draws in original units" begin
        case = cases[2]
        lo, hi = extrema(case.y)
        offset, scale = (lo + hi) / 2, hi - lo
        nsave = 150_000
        fit = bart(
            case.X, case.y; ntrees = case.m, k = case.k, sigest = case.sigest,
            nburn = 2_000, nsave = nsave, nthin = 2, nchains = 2, seed = 11,
            retain = :probes, probes = case.probes, case.prior_kwargs...
        )
        @test size(fit.probe_draws) == (nsave, 2, 3)
        nbatches = 50
        per_batch = nsave ÷ nbatches
        for chain in 1:2
            for q in 1:3
                batch = [
                    sum(view(fit.probe_draws, ((b - 1) * per_batch + 1):(b * per_batch), chain, q)) /
                        per_batch for b in 1:nbatches
                ]
                estimate, mcse = m3_batch_summary(reshape(batch, :, 1))
                @test abs(estimate[1] - (offset + scale * case.reference.probe_mean[q])) <=
                    M3_Z * mcse[1]
                @test mcse[1] < 0.01 * scale
            end
            # sigma^2 in original units is s^2 v; its precision is 1 / (s^2 v).
            batch = [
                sum(x -> 1 / x^2, view(fit.sigma, ((b - 1) * per_batch + 1):(b * per_batch), chain)) /
                    per_batch for b in 1:nbatches
            ]
            estimate, mcse = m3_batch_summary(reshape(batch, :, 1))
            @test abs(estimate[1] - case.reference.mean_precision / scale^2) <= M3_Z * mcse[1]
        end
        # The pooled summaries are the means of the draws.
        @test isapprox(
            fit.probe_mean, vec(sum(fit.probe_draws; dims = (1, 2))) ./ (2 * nsave);
            rtol = 1.0e-9
        )
    end
end
