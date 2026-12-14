# M2 statistical smoke test: the one-tree structure kernel, run as a Markov
# chain at fixed variances and fixed residuals, visits the trees of an
# enumerated support with their exact posterior frequencies.
#
# The exhaustive tests of test_proposals.jl already show that the kernel
# built from the proposal traces has the posterior as its stationary
# distribution. What they cannot show is that `structure_step!` draws what
# its traces state and accepts with the stated probability. This test does.
#
# Method. For each state the chain's indicator series is cut into M2_BATCHES
# consecutive batches; the Monte Carlo standard error of the frequency is the
# standard deviation of the batch means over sqrt(M2_BATCHES) (batch means,
# which accounts for autocorrelation as long as a batch is much longer than
# the chain's correlation time). A batch has 5000 steps, and the test asserts
# on the exact kernel that this is long enough: the second-largest eigenvalue
# modulus is at most 0.99, a relaxation time of at most 100 steps, so
# correlations decay by at least exp(-50) across a batch.
#
# Threshold. A comparison passes when the frequency is within M2_CHAIN_Z = 5
# standard errors of the exact probability. With 60 batches the statistic is
# close to a Student t with 59 degrees of freedom, whose two-sided tail
# beyond 5 is about 6e-6; there are 172 comparisons in the file, so a correct
# kernel fails with probability of about 1e-3 for a random seed.
# The seeds are fixed (StableRNGs), which makes the run deterministic, and
# they were not selected. A standard error that is large would make the
# comparison vacuous, so each one must also be below M2_CHAIN_MAX_SE.

using LinearAlgebra: eigvals
using StableRNGs: StableRNG

const M2_BATCHES = 60
const M2_BATCH_LENGTH = 5_000
const M2_CHAIN_Z = 5.0
const M2_CHAIN_MAX_SE = 0.01

# Run the structure kernel from the root and return, per state, the batch
# means of its indicator.
function m2_chain_batch_means(support, index, seed)
    rng = StableRNG(seed)
    state = TreeState(support.data, support.prior)
    refresh_leaf_stats!(state, support.r)
    workspace = ProposalWorkspace(support.data)
    batch_means = zeros(M2_BATCHES, length(index))
    naccepted = 0
    # Node ids depend on the history of the pool, so states are identified by
    # their canonical key.
    current = index[tree_key(state.tree)]
    for batch in 1:M2_BATCHES
        for _ in 1:M2_BATCH_LENGTH
            _, accepted = structure_step!(
                rng, state, workspace, support.data, support.prior,
                support.proposal, support.r, support.v, support.tau2
            )
            if accepted
                naccepted += 1
                current = index[tree_key(state.tree)]
            end
            batch_means[batch, current] += 1
        end
    end
    batch_means ./= M2_BATCH_LENGTH
    return batch_means, naccepted, state
end

@testset "Structure kernel as a chain: state frequencies" begin
    supports = vcat([m2_fixture_support()], m2_own_supports()[2:4])
    for support in supports
        @testset "$(support.name)" begin
            trees = first.(TreeReference.enumerate_trees(support.reference))
            kernel = TreeReference.kernel(
                support.reference, trees, support.r, support.v,
                support.tau2; grow_weight = support.grow_weight,
                prune_weight = support.prune_weight
            )
            exact = TreeReference.posterior(kernel.logprior, kernel.loglik).probabilities
            # The batch length is far beyond the correlation time.
            moduli = sort(abs.(eigvals(kernel.P)); rev = true)
            @test isapprox(moduli[1], 1.0; atol = 1.0e-12)
            @test moduli[2] <= 0.99

            for seed in 1:4
                batch_means, naccepted, state = m2_chain_batch_means(support, kernel.index, seed)
                @test validate_state(state, support.data, support.prior, support.r)
                @test naccepted > 1000
                frequencies = vec(sum(batch_means; dims = 1)) ./ M2_BATCHES
                @test isapprox(sum(frequencies), 1.0; atol = 1.0e-12)
                for i in eachindex(exact)
                    deviations = batch_means[:, i] .- frequencies[i]
                    mcse = sqrt(sum(abs2, deviations) / (M2_BATCHES - 1) / M2_BATCHES)
                    @test mcse < M2_CHAIN_MAX_SE
                    # Every state of these supports has posterior mass well
                    # above 1 / (chain length), so a zero standard error
                    # would itself be a failure.
                    @test mcse > 0
                    @test abs(frequencies[i] - exact[i]) <= M2_CHAIN_Z * mcse
                end
            end
        end
    end
end
