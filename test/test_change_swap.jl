# M5: change and swap moves (src/proposals.jl), against the independent
# four-move reference of m5_move_reference.jl. Layers T2 to T4 and T8 of
# design note plan/testing-and-validation, as for grow and prune in
# test_proposals.jl and test_grid_policy.jl:
#
# - on every enumerated support (the M2 supports under the default prior and
#   the M4 supports under the globally conditioned prior, which include
#   rules that the grid allows and that leave a leaf empty or below
#   `min_leaf_n`), the transition matrix built from the package's proposal
#   traces equals the reference matrix entry by entry; every move's forward
#   and reverse probability, prior ratio, likelihood ratio and acceptance
#   ratio agree with the reference, which derives them from full-tree priors
#   and enumerates the reverse moves itself; rows sum to one, detailed
#   balance holds for every pair, the posterior is stationary and the kernel
#   is irreducible;
# - `structure_step!` with all four moves, run as a chain, visits the trees
#   with their exact posterior frequencies (batch means, 5 standard errors
#   with a bound on each standard error, as test_structure_chain.jl);
# - a rejected change or swap leaves the state bit-identical, and a step
#   allocates nothing.
#
# Tolerances are those of test_proposals.jl (M2_ROW_ATOL, M2_FLOW_RTOL,
# M2_STATIONARY_ATOL) and 1e-11 for deterministic quantities. Seeds are fixed
# and were not selected.

using LinearAlgebra: eigvals
using StableRNGs: StableRNG

const M5_WEIGHTS = (0.3, 0.2, 0.3, 0.2)

m5_proposal(w = M5_WEIGHTS) = MoveProposal(;
    grow_weight = w[1], prune_weight = w[2],
    change_weight = w[3], swap_weight = w[4]
)

# Every move available from `state` with a four-move proposal, as
# (kind, node, variable, cutpoint): the grow and prune moves of
# `m2_available_moves`, a change for every internal node and every rule of
# its rule measure, and a swap for every internal node but the root.
function m5_available_moves(state::TreeState, data, prior, proposal)
    moves = m2_available_moves(state, data, prior)
    for node in collect(internal_nodes(state.tree))
        if proposal.change_weight > 0
            for rule in legal_rules(state, data, prior, node), k in rule.cutpoints
                push!(moves, (:change, node, rule.variable, k))
            end
        end
        (node == 1 || proposal.swap_weight == 0) || push!(moves, (:swap, node, 0, 0))
    end
    return moves
end

function m5_propose(support, state, workspace, proposal, move)
    kind, node, variable, cutpoint = move
    args = (
        state, workspace, support.data, support.prior, proposal, support.r, support.v,
        support.tau2,
    )
    kind === :grow && return propose_grow!(args..., node, variable, cutpoint)
    kind === :prune && return propose_prune!(args..., node)
    kind === :change && return propose_change!(args..., node, variable, cutpoint)
    return propose_swap!(args..., node)
end

# The package's four-move kernel from its traces. Swap candidates that lead
# to the same tree are one move: their traces must agree, and the move is
# counted once.
function m5_package_kernel(support, trees, proposal)
    count = length(trees)
    index = Dict(TreeReference.key(tree) => i for (i, tree) in enumerate(trees))
    workspace = ProposalWorkspace(support.data)
    P = zeros(count, count)
    proposed = zeros(count)
    outside = zeros(count)
    traces = Dict{Tuple{Int, Int, Symbol}, ProposalTrace}()
    identity_changes = 0
    for (i, reference_tree) in enumerate(trees)
        state = m2_state(support, reference_tree)
        moves = m5_available_moves(state, support.data, support.prior, proposal)
        if isempty(moves)
            P[i, i] = 1.0
            proposed[i] = 1.0
            continue
        end
        seen_swaps = Dict{String, ProposalTrace}()
        for move in moves
            copy_state = deepcopy(state)
            trace = m5_propose(support, copy_state, workspace, proposal, move)
            @test trace.move === move[1]
            if trace.log_accept == -Inf
                rollback!(copy_state, workspace)
                @test m2_identical_states(copy_state, state)
                q = exp(trace.log_q_forward)
                if move[1] === :swap
                    # The result of a swap outside the support has no key
                    # in the support; count it once per distinct result,
                    # found by applying the proposal to another copy.
                    result = deepcopy(state)
                    m5_propose(support, result, workspace, proposal, move)
                    commit!(result, workspace)
                    key = "outside " * tree_key(result.tree)
                    haskey(seen_swaps, key) && continue
                    seen_swaps[key] = trace
                end
                proposed[i] += q
                outside[i] += q
                P[i, i] += q
                continue
            end
            commit!(copy_state, workspace)
            validate_state(copy_state, support.data, support.prior, support.r)
            key = tree_key(copy_state.tree)
            if move[1] === :swap
                if haskey(seen_swaps, key)
                    @test seen_swaps[key].log_q_forward == trace.log_q_forward
                    @test seen_swaps[key].log_accept == trace.log_accept
                    continue
                end
                seen_swaps[key] = trace
            end
            q = exp(trace.log_q_forward)
            proposed[i] += q
            j = index[key]
            if j == i
                # A change to the node's own rule proposes the current tree.
                @test move[1] === :change && trace.log_accept == 0.0
                @test m2_identical_states(copy_state, state)
                identity_changes += 1
                P[i, i] += q
                continue
            end
            haskey(traces, (i, j, move[1])) && error("two proposals lead from $i to $j")
            traces[(i, j, move[1])] = trace
            accept = min(1.0, exp(trace.log_accept))
            P[i, j] += q * accept
            P[i, i] += q * (1 - accept)
        end
    end
    return (
        P = P, traces = traces, proposed = proposed, outside = outside, index = index,
        identity_changes = identity_changes,
    )
end

function m5_check_kernel(support, policy, w = M5_WEIGHTS)
    proposal = m5_proposal(w)
    enumerated = MoveReference.enumerate_support(policy)
    trees = first.(enumerated)
    count = length(trees)
    expected = MoveReference.kernel(policy, trees, support.r, support.v, support.tau2, w)
    weights = expected.logprior .+ expected.loglik
    posterior = exp.(weights .- maximum(weights))
    posterior ./= sum(posterior)

    kernel = m5_package_kernel(support, trees, proposal)
    P = kernel.P
    @test all(>=(0), P)
    row = maximum(abs.(sum(P; dims = 2) .- 1))
    @test row <= M2_ROW_ATOL
    @test maximum(abs.(kernel.proposed .- 1)) <= M2_ROW_ATOL
    @test maximum(abs.(expected.proposed .- 1)) <= M2_ROW_ATOL
    @test isapprox(P, expected.P; atol = 1.0e-13, rtol = 0)
    @test isapprox(kernel.outside, expected.outside; atol = 1.0e-13, rtol = 0)

    # Every move, term by term, against the reference.
    @test Set(keys(kernel.traces)) == Set(keys(expected.moves))
    for ((i, j, kind), trace) in kernel.traces
        move = expected.moves[(i, j, kind)]
        @test m2_close(trace.log_q_forward, log(move.q_forward))
        @test m2_close(trace.log_q_reverse, log(move.q_reverse))
        @test m2_close(trace.log_prior_ratio, move.log_prior_ratio)
        @test m2_close(trace.loglik_delta, move.loglik_delta)
        @test m2_close(trace.log_accept, move.log_accept)
        @test trace.log_q_forward ==
            trace.log_move_forward + trace.log_node_forward + trace.log_rule_forward
        @test trace.log_q_reverse ==
            trace.log_move_reverse + trace.log_node_reverse + trace.log_rule_reverse
        @test trace.log_accept == trace.loglik_delta + trace.log_prior_ratio +
            trace.log_q_reverse - trace.log_q_forward
        @test m2_close(
            trace.log_prior_ratio,
            trace.log_subtree_prior_to - trace.log_subtree_prior_from
        )
        # The reverse move exists in the package's kernel, and its forward
        # probability is this move's reverse probability.
        back = kernel.traces[(j, i, kind === :grow ? :prune : kind === :prune ? :grow : kind)]
        @test m2_close(back.log_q_forward, trace.log_q_reverse)
        @test m2_close(back.log_accept, -trace.log_accept)
    end

    flow = m2_flow_residual(posterior, P)
    @test flow <= M2_FLOW_RTOL
    stationary = maximum(abs.(vec(posterior' * P) .- posterior))
    @test stationary <= M2_STATIONARY_ATOL
    @test m2_flow_residual(posterior, expected.P) <= M2_FLOW_RTOL
    @test TreeReference.irreducible(P)
    kinds = Set(last.(collect(keys(kernel.traces))))
    REFERENCE_MODE.progress && println(
        stderr, "  ", support.name, ": ", count, " states, ",
        length(kernel.traces), " moves (", join(sort([string(k) for k in kinds]), ", "),
        "), outside mass ", round(sum(kernel.outside); sigdigits = 3), "; residuals: row ",
        row, ", flow (relative) ", flow, ", stationary ", stationary
    )
    return (
        states = count, kinds = kinds, outside = sum(kernel.outside), P = P,
        posterior = posterior, index = kernel.index, row = row, flow = flow,
        stationary = stationary, identity_changes = kernel.identity_changes,
    )
end

# A full 3-by-2 lattice with one row per cell and a depth limit of 2, under
# the globally conditioned prior: every rule leaves rows on both sides at the
# root, and swaps of a split on x1 and one on x2 stay inside the support.
m5_lattice_support() = m4_grid_support(
    "full 3-by-2 lattice, max_depth = 2",
    hcat([0.0, 1.0, 2.0, 0.0, 1.0, 2.0], [0.0, 0.0, 0.0, 1.0, 1.0, 1.0]),
    [0.5, -0.4, 0.9, -0.2, 0.3, -0.7]; v = 0.3, tau2 = 0.5, alpha = 0.95, beta = 1.0,
    max_depth = 2
)

native_move_policy(support) = MoveReference.native_policy(support.reference)
grid_move_policy(support) = MoveReference.grid_policy(support.reference)

# Run `structure_step!` with four moves from the root and return per-state
# batch means of the indicator, as `m2_chain_batch_means`.
function m5_chain_batch_means(support, index, proposal, seed)
    rng = StableRNG(seed)
    state = TreeState(support.data, support.prior)
    refresh_leaf_stats!(state, support.r)
    workspace = ProposalWorkspace(support.data)
    batch_means = zeros(M2_BATCHES, length(index))
    accepted_by_kind = Dict(:grow => 0, :prune => 0, :change => 0, :swap => 0)
    current = index[tree_key(state.tree)]
    for batch in 1:M2_BATCHES
        for _ in 1:M2_BATCH_LENGTH
            trace, accepted = structure_step!(
                rng, state, workspace, support.data,
                support.prior, proposal, support.r, support.v, support.tau2
            )
            if accepted
                accepted_by_kind[trace.move] += 1
                current = index[tree_key(state.tree)]
            end
            batch_means[batch, current] += 1
        end
    end
    batch_means ./= M2_BATCH_LENGTH
    return batch_means, accepted_by_kind, state
end

@testset "Change and swap moves" begin

    @testset "move weights, availability and configuration" begin
        proposal = MoveProposal(; change_weight = 0.2, swap_weight = 0.1)
        @test (
            proposal.grow_weight, proposal.prune_weight, proposal.change_weight,
            proposal.swap_weight,
        ) == (0.5, 0.5, 0.2, 0.1)
        @test_throws ArgumentError MoveProposal(; grow_weight = 0.0)
        @test_throws ArgumentError MoveProposal(; swap_weight = -0.1)
        @test_throws ArgumentError MoveProposal(; change_weight = Inf)
        t = reference_transition(; change_weight = 0.25, swap_weight = 0.125)
        @test MoveProposal(t).change_weight == 0.25 && MoveProposal(t).swap_weight == 0.125
        @test MoveProposal(GrowPruneProposal(; grow_weight = 0.7)).grow_weight == 0.7
        # Renormalization over the available types, with change available at
        # one internal node and swap at two.
        @test BART._move_probabilities4(1, 0, 0, proposal) == (1.0, 0.0, 0.0, 0.0)
        @test all(BART._move_probabilities4(2, 1, 1, proposal) .≈ (0.5, 0.5, 0.2, 0.0) ./ 1.2)
        @test all(BART._move_probabilities4(0, 1, 2, proposal) .≈ (0.0, 0.5, 0.2, 0.1) ./ 0.8)
        @test BART._move_probabilities4(0, 0, 0, proposal) == (0.0, 0.0, 0.0, 0.0)
        # Zero change and swap weights give the grow and prune probabilities
        # bit for bit.
        gp = GrowPruneProposal(; grow_weight = 0.3, prune_weight = 0.7)
        for (g, p) in ((1, 1), (3, 2), (0, 2), (2, 0))
            @test BART._move_probabilities4(g, p, 3, gp)[1:2] == BART._move_probabilities(g, p, gp)
            @test BART._move_probabilities4(g, p, 3, MoveProposal(gp))[1:2] ==
                BART._move_probabilities(g, p, gp)
        end
        # A proposal without the weight cannot propose the move.
        data = BARTData(reshape([0.0, 1.0, 2.0, 3.0], 4, 1), collect(1.0:4.0))
        state = m2_state(
            (data = data, prior = TreePrior(), r = zeros(4)),
            (1, 2, nothing, nothing)
        )
        @test_throws ArgumentError propose_change!(
            state, ProposalWorkspace(data), data,
            TreePrior(), MoveProposal(), zeros(4), 1.0, 1.0, 1, 1, 1
        )
        @test_throws ArgumentError propose_swap!(
            state, ProposalWorkspace(data), data,
            TreePrior(), MoveProposal(; swap_weight = 1.0), zeros(4), 1.0, 1.0, 1
        )
        @test_throws ArgumentError propose_change!(
            state, ProposalWorkspace(data), data,
            TreePrior(), MoveProposal(; change_weight = 1.0), zeros(4), 1.0, 1.0, 2, 1, 1
        )
    end

    @testset "exhaustive kernel, default prior: $(support.name)" for support in
        vcat([m2_fixture_support()], m2_own_supports())
        result = m5_check_kernel(support, native_move_policy(support))
        @test result.states == length(TreeReference.enumerate_trees(support.reference))
    end

    @testset "exhaustive kernel, globally conditioned prior: $(support.name)" for support in
        m4_grid_supports()
        result = m5_check_kernel(support, grid_move_policy(support))
        # On these small grids every swap leaves a leaf empty or a rule
        # ineligible, so it is proposed and rejected; the lattice support
        # below has swaps inside the support.
        @test issubset(Set([:grow, :prune, :change]), result.kinds)
    end

    @testset "exhaustive kernel, globally conditioned prior: full lattice with accepted swaps" begin
        support = m5_lattice_support()
        result = m5_check_kernel(support, grid_move_policy(support))
        @test result.kinds == Set([:grow, :prune, :change, :swap])
    end

    @testset "the grid case with empty-leaf rules: proposals leave the support" begin
        # The first M4 grid support offers rules that leave a child empty.
        # Changes and swaps are proposed into trees outside the support, are
        # rejected, and the kernel still satisfies detailed balance (above).
        support = m4_grid_supports()[1]
        result = m5_check_kernel(support, grid_move_policy(support))
        @test result.outside > 0
        # Change weights only, then swap weights only: each move type alone
        # with grow and prune is exact as well.
        for w in ((0.4, 0.4, 0.2, 0.0), (0.4, 0.4, 0.0, 0.2))
            m5_check_kernel(support, grid_move_policy(support), w)
        end
    end

    @testset "structure chain with four moves visits the exact posterior" begin
        # Only the first and the last support have swaps inside the
        # support; on the other two every swap is proposed and rejected.
        cases = [
            (m2_own_supports()[1], native_move_policy, true),
            (m2_own_supports()[2], native_move_policy, false),
            (m4_grid_supports()[1], grid_move_policy, false),
            (m5_lattice_support(), grid_move_policy, true),
        ]
        proposal = m5_proposal()
        for (support, policy, swaps_expected) in cases
            @testset "$(support.name)" begin
                trees = first.(MoveReference.enumerate_support(policy(support)))
                kernel = MoveReference.kernel(
                    policy(support), trees, support.r, support.v,
                    support.tau2, M5_WEIGHTS
                )
                weights = kernel.logprior .+ kernel.loglik
                exact = exp.(weights .- maximum(weights))
                exact ./= sum(exact)
                moduli = sort(abs.(eigvals(kernel.P)); rev = true)
                @test isapprox(moduli[1], 1.0; atol = 1.0e-12)
                @test moduli[2] <= 0.99
                for seed in 1:2
                    batch_means, accepted, state = m5_chain_batch_means(
                        support,
                        kernel.index, proposal, seed
                    )
                    @test validate_state(state, support.data, support.prior, support.r)
                    @test accepted[:change] > 100
                    swaps_expected && @test accepted[:swap] > 10
                    frequencies = vec(sum(batch_means; dims = 1)) ./ M2_BATCHES
                    for i in eachindex(exact)
                        deviations = batch_means[:, i] .- frequencies[i]
                        mcse = sqrt(sum(abs2, deviations) / (M2_BATCHES - 1) / M2_BATCHES)
                        @test mcse < M2_CHAIN_MAX_SE
                        @test abs(frequencies[i] - exact[i]) <= M2_CHAIN_Z * mcse
                    end
                end
            end
        end
    end

    @testset "rollback is bit-identical and a step allocates nothing" begin
        rng = StableRNG(11)
        n = 40
        X = hcat(rand(rng, n), rand(rng, n), round.(3 .* rand(rng, n)))
        r = sin.(3 .* X[:, 1]) .+ 0.2 .* randn(rng, n)
        data = BARTData(X, collect(1.0:n))
        proposal = m5_proposal()
        for prior in (
                TreePrior(), TreePrior(; min_leaf_n = 3),
                TreePrior(; constraint_policy = :globally_conditioned_prior, min_leaf_n = 2),
                TreePrior(; variable_weights = [1.0, 0.25, 2.0]),
            )
            state = refresh_leaf_stats!(TreeState(data, prior), r)
            workspace = ProposalWorkspace(data)
            for _ in 1:300
                structure_step!(rng, state, workspace, data, prior, proposal, r, 0.05, 0.1)
            end
            nchecked = 0
            for _ in 1:400
                before = deepcopy(state)
                trace = propose!(rng, state, workspace, data, prior, proposal, r, 0.05, 0.1)
                trace.move in (:change, :swap) || (rollback!(state, workspace); continue)
                rollback!(state, workspace)
                @test m2_identical_states(state, before)
                nchecked += 1
            end
            @test nchecked > 50
            @test validate_state(state, data, prior, r)
            step!(k) = for _ in 1:k
                structure_step!(rng, state, workspace, data, prior, proposal, r, 0.05, 0.1)
            end
            step!(200)
            @test (@allocated step!(500)) == 0
        end
    end
end
