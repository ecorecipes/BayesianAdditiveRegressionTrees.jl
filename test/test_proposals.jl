# M2: grow and prune proposals (src/proposals.jl). This file holds the M2
# gate of design note plan/roadmap: complete enumeration of bounded one-tree
# supports, with the prior, the posterior, every transition probability and
# detailed balance checked against the independent reference of
# tree_reference.jl (layer T2), then the invariants of the cached state along
# random move sequences (T4) and type stability and allocations (T8).

using Random: Xoshiro
using StableRNGs: StableRNG

# Tolerances of the exhaustive checks, on quantities of size at most one:
#  - a row of a transition matrix sums to one within M2_ROW_ATOL;
#  - the two flows of a pair of states agree within M2_FLOW_RTOL relative to
#    the larger flow;
#  - the posterior is stationary within M2_STATIONARY_ATOL per state.
# The observed residuals are recorded in
# design note milestones/m2-trees-and-moves (largest: row 2.2e-16, flow
# 1.9e-15 relative, stationarity 1.4e-16, on one machine). Each bound is
# between 45 and 75 times the largest observed, to allow for the exponential
# and logarithm of another platform's mathematical library.
const M2_ROW_ATOL = 1.0e-14
const M2_FLOW_RTOL = 1.0e-13
const M2_STATIONARY_ATOL = 1.0e-14

# Every tree reachable from the root by committing grow proposals: the
# support as the package's own code enumerates it.
function m2_package_enumeration(support)
    workspace = ProposalWorkspace(support.data)
    root = TreeState(support.data, support.prior)
    refresh_leaf_stats!(root, support.r)
    found = Dict(tree_key(root.tree) => root)
    frontier = [root]
    while !isempty(frontier)
        state = pop!(frontier)
        for move in m2_available_moves(state, support.data, support.prior)
            move[1] === :grow || continue
            _, result = m2_trace_and_result(support, state, workspace, move)
            key = tree_key(result.tree)
            haskey(found, key) && continue
            found[key] = result
            push!(frontier, result)
        end
    end
    return found
end

# Integrated log likelihood of a whole tree from the cached leaf statistics.
m2_loglik(state::TreeState, v, tau2) =
    sum(leaf_log_marginal(state.stats[node], v, tau2) for node in leaves(state.tree))

# Largest relative difference between the two flows of any pair of states.
function m2_flow_residual(posterior, P)
    worst = 0.0
    for i in axes(P, 1), j in axes(P, 2)
        i < j || continue
        forward, backward = posterior[i] * P[i, j], posterior[j] * P[j, i]
        (forward == 0 && backward == 0) && continue
        worst = max(worst, abs(forward - backward) / max(forward, backward))
    end
    return worst
end

# Every quantitative check of one enumerated support. Returns the observed
# residuals so that they can be reported.
function m2_check_support(support)
    reference = support.reference
    trees = first.(TreeReference.enumerate_trees(reference))
    count = length(trees)
    expected = TreeReference.kernel(
        reference, trees, support.r, support.v, support.tau2;
        grow_weight = support.grow_weight, prune_weight = support.prune_weight
    )
    exact = TreeReference.posterior(expected.logprior, expected.loglik)

    # The package enumerates the same set of trees.
    found = m2_package_enumeration(support)
    @test Set(keys(found)) == Set(TreeReference.key.(trees))
    @test length(found) == count

    # Prior and likelihood of every state, and (b) the posterior normalizes.
    logp = [logprior(found[TreeReference.key(tree)], support.data, support.prior) for tree in trees]
    ll = [m2_loglik(found[TreeReference.key(tree)], support.v, support.tau2) for tree in trees]
    @test all(m2_close.(logp, expected.logprior))
    @test all(m2_close.(ll, expected.loglik))
    package = TreeReference.posterior(logp, ll)
    @test m2_close(package.log_evidence, exact.log_evidence)
    @test all(m2_close.(package.probabilities, exact.probabilities))
    @test isapprox(sum(package.probabilities), 1.0; atol = 1.0e-14)
    @test isapprox(sum(exp.(logp)), 1.0; atol = 1.0e-13)
    posterior = package.probabilities

    # (c) the transition matrix from the package's traces.
    kernel = m2_package_kernel(support, trees)
    P = kernel.P
    @test all(>=(0), P)
    row_residual = maximum(abs.(sum(P; dims = 2) .- 1))
    @test row_residual <= M2_ROW_ATOL
    # The proposal probabilities out of a state sum to one: this is the part
    # of the row sum that the construction of the diagonal does not force.
    proposal_residual = maximum(abs.(kernel.proposed .- 1))
    @test proposal_residual <= M2_ROW_ATOL
    @test isapprox(P, expected.P; atol = 1.0e-13, rtol = 0)

    # Every proposed move, term by term, against values the reference derived
    # from full-tree priors and likelihoods, with its prune side written
    # separately. The same moves exist on both sides.
    @test Set(keys(kernel.traces)) == Set(keys(expected.moves))
    for ((i, j), trace) in kernel.traces
        move = expected.moves[(i, j)]
        @test trace.move === move.move
        @test (trace.variable, trace.cutpoint) == (move.variable, move.cutpoint)
        @test m2_close(trace.log_q_forward, log(move.q_forward))
        @test m2_close(trace.log_q_reverse, log(move.q_reverse))
        @test m2_close(trace.log_prior_ratio, move.log_prior_ratio)
        @test m2_close(trace.loglik_delta, move.loglik_delta)
        @test m2_close(trace.log_accept, move.log_accept)
        # The local prior ratio equals the difference of the full log priors.
        @test m2_close(trace.log_prior_ratio, logp[j] - logp[i])
        # Counts, each in its own tree.
        reverse_move = expected.moves[(j, i)]
        @test (trace.n_grow_from, trace.n_prune_from) == (move.ngrow_from, move.nprune_from)
        @test (trace.n_grow_to, trace.n_prune_to) ==
            (reverse_move.ngrow_from, reverse_move.nprune_from)

        # The trace is the sum of its own terms.
        @test trace.log_q_forward ==
            trace.log_move_forward + trace.log_node_forward + trace.log_rule_forward
        @test trace.log_q_reverse ==
            trace.log_move_reverse + trace.log_node_reverse + trace.log_rule_reverse
        sign = trace.move === :grow ? 1 : -1
        @test trace.log_prior_ratio == sign * (
            trace.log_split + trace.log_rule_prior +
                trace.log_left_terminal + trace.log_right_terminal - trace.log_node_terminal
        )
        @test trace.loglik_delta == trace.loglik_to - trace.loglik_from
        @test trace.log_accept == trace.loglik_delta + trace.log_prior_ratio +
            trace.log_q_reverse - trace.log_q_forward
        # Target mass and proposal mass of the rule are separate fields that
        # agree while the rule is proposed from the prior.
        rule_proposal = trace.move === :grow ? trace.log_rule_forward : trace.log_rule_reverse
        @test m2_close(rule_proposal, trace.log_rule_prior)
        @test (trace.move === :grow ? trace.log_rule_reverse : trace.log_rule_forward) == 0.0

        # The reverse move exists, and its forward probability is this
        # move's reverse probability, computed from the other tree.
        back = kernel.traces[(j, i)]
        @test back.move === (trace.move === :grow ? :prune : :grow)
        @test m2_close(back.log_q_forward, trace.log_q_reverse)
        @test m2_close(back.log_q_reverse, trace.log_q_forward)
        @test m2_close(back.log_accept, -trace.log_accept)
        @test m2_close(back.loglik_from, trace.loglik_to)
    end

    # Detailed balance for every pair, and (d) stationarity.
    flow_residual = m2_flow_residual(posterior, P)
    @test flow_residual <= M2_FLOW_RTOL
    stationary_residual = maximum(abs.(vec(posterior' * P) .- posterior))
    @test stationary_residual <= M2_STATIONARY_ATOL
    # The reference kernel satisfies the same identities by itself.
    @test m2_flow_residual(exact.probabilities, expected.P) <= M2_FLOW_RTOL

    # (e) irreducibility on the enumerated support.
    @test TreeReference.irreducible(P)
    # Self-loops exist wherever a proposal can be rejected.
    @test all(P[i, i] >= 0 for i in 1:count)

    # With BART_TEST_PROGRESS=true the observed residuals are printed, which is
    # how the numbers on the milestone page were obtained.
    REFERENCE_MODE.progress && println(
        stderr, "  ", support.name, ": ", count, " states, ",
        length(kernel.traces), " moves; residuals: row ", row_residual, ", proposal ",
        proposal_residual, ", flow (relative) ", flow_residual, ", flow (absolute) ",
        maximum(abs.(posterior .* P .- (posterior .* P)')), ", stationary ",
        stationary_residual
    )

    return (
        states = count, moves = length(kernel.traces), row = row_residual,
        proposal = proposal_residual, flow = flow_residual, stationary = stationary_residual,
        posterior = posterior, trees = trees, P = P,
    )
end

@testset "Grow and prune proposals" begin

    @testset "move weights and probabilities" begin
        proposal = GrowPruneProposal()
        @test (proposal.grow_weight, proposal.prune_weight) == (0.5, 0.5)
        @test_throws ArgumentError("grow_weight must be positive, got 0") GrowPruneProposal(; grow_weight = 0)
        @test_throws ArgumentError("prune_weight must be positive, got -1.0") GrowPruneProposal(; prune_weight = -1.0)
        @test_throws ArgumentError GrowPruneProposal(; grow_weight = Inf)
        from_config = GrowPruneProposal(reference_transition(; grow_weight = 2.0, prune_weight = 6.0))
        @test (from_config.grow_weight, from_config.prune_weight) == (2.0, 6.0)

        unequal = GrowPruneProposal(; grow_weight = 2.0, prune_weight = 6.0)
        @test BART._move_probabilities(3, 2, unequal) == (0.25, 0.75)
        @test BART._move_probabilities(3, 0, unequal) == (1.0, 0.0)      # no division by zero
        @test BART._move_probabilities(0, 2, unequal) == (0.0, 1.0)
        @test BART._move_probabilities(0, 0, unequal) == (0.0, 0.0)
        @test (@inferred BART._move_probabilities(1, 1, unequal)) isa Tuple{Float64, Float64}

        data = BARTData(reshape([0.0, 1.0, 2.0, 3.0], 4, 1), collect(1.0:4.0))
        prior = TreePrior()
        # A root with legal rules has m_g = 1.
        @test move_probabilities(TreeState(data, prior), unequal) == (grow = 1.0, prune = 0.0)
        stump = m2_to_tree((1, 2, nothing, nothing))
        @test move_probabilities(TreeState(stump, data, prior), unequal) == (grow = 0.25, prune = 0.75)
        # A tree with only prune available: both children are forced terminal.
        capped = TreePrior(; max_depth = 1)
        @test move_probabilities(TreeState(stump, data, capped), unequal) == (grow = 0.0, prune = 1.0)
        # Neither available.
        @test move_probabilities(TreeState(data, TreePrior(; max_depth = 0)), unequal) ==
            (grow = 0.0, prune = 0.0)
    end

    @testset "the supplied bounded one-tree fixture" begin
        fixture = M2_FIXTURE
        support = m2_fixture_support()
        result = m2_check_support(support)
        @test result.states == 4 == length(fixture["states"])

        found = m2_package_enumeration(support)
        cuts = support.data.cutpoints[1]
        @test cuts == [0.5, 1.5, 2.5]
        key_of(state) = state["cutpoint"] === nothing ? "." :
            "(1:$(only(findall(==(state["cutpoint"]), cuts))) . .)"
        index = Dict(TreeReference.key(tree) => i for (i, tree) in enumerate(result.trees))
        @test Set(key_of.(fixture["states"])) == Set(keys(found))

        # States: prior mass, log likelihood and posterior probability.
        logp = Float64[]
        ll = Float64[]
        for state in fixture["states"]
            mine = found[key_of(state)]
            push!(logp, logprior(mine, support.data, support.prior))
            push!(ll, m2_loglik(mine, support.v, support.tau2))
            @test m2_close(exp(logp[end]), state["prior_probability"])
            @test m2_close(ll[end], state["log_likelihood"])
            @test m2_close(result.posterior[index[key_of(state)]], state["posterior_probability"])
        end
        @test m2_close(TreeReference.posterior(logp, ll).log_evidence, fixture["log_evidence"])
        @test m2_close(sum(s["posterior_probability"] for s in fixture["states"]), 1.0)

        # Transitions: every listed quantity, the reverse acceptance from the
        # prune trace, and the two flows of each pair.
        workspace = ProposalWorkspace(support.data)
        posterior_of = Dict(s["name"] => Float64(s["posterior_probability"]) for s in fixture["states"])
        by_name = Dict(s["name"] => s for s in fixture["states"])
        @test length(fixture["transitions"]) == 3
        for transition in fixture["transitions"]
            @test transition["from"] == "root"
            from = found["."]
            to = found[key_of(by_name[transition["to"]])]
            k = Int(to.tree.cutpoint[1])
            grow = propose_grow!(
                deepcopy(from), workspace, support.data, support.prior,
                support.proposal, support.r, support.v, support.tau2, 1, 1, k
            )
            prune = propose_prune!(
                deepcopy(to), workspace, support.data, support.prior,
                support.proposal, support.r, support.v, support.tau2, 1
            )
            @test m2_close(exp(grow.log_q_forward), transition["q_forward"])
            @test m2_close(exp(grow.log_q_reverse), transition["q_reverse"])
            @test m2_close(grow.log_prior_ratio, transition["log_prior_ratio"])
            @test m2_close(grow.loglik_delta, transition["log_likelihood_ratio"])
            @test m2_close(grow.log_accept, transition["log_mh_ratio"])
            @test m2_close(exp(min(0.0, grow.log_accept)), transition["acceptance_probability"])
            @test m2_close(exp(prune.log_q_forward), transition["q_reverse"])
            @test m2_close(exp(prune.log_q_reverse), transition["q_forward"])
            @test m2_close(prune.log_accept, -transition["log_mh_ratio"])
            @test m2_close(
                exp(min(0.0, prune.log_accept)),
                transition["reverse_acceptance_probability"]
            )
            # Root always attempts grow; a stump always attempts prune.
            @test grow.log_move_forward == 0.0 && prune.log_move_forward == 0.0
            # The children are forced terminal by max_depth = 1.
            @test grow.log_left_terminal == 0.0 && grow.log_right_terminal == 0.0

            fixture_forward = posterior_of["root"] * transition["q_forward"] *
                transition["acceptance_probability"]
            fixture_reverse = posterior_of[transition["to"]] * transition["q_reverse"] *
                transition["reverse_acceptance_probability"]
            i, j = index["."], index[tree_key(to.tree)]
            @test m2_close(result.posterior[i] * result.P[i, j], fixture_forward)
            @test m2_close(result.posterior[j] * result.P[j, i], fixture_reverse)
            @test m2_close(result.posterior[i] * result.P[i, j], result.posterior[j] * result.P[j, i])
        end
        # The root always moves (every grow is accepted); a stump stays with
        # the probability it rejects its prune.
        @test isapprox(result.P[index["."], index["."]], 0.0; atol = 1.0e-15)
    end

    @testset "own bounded supports, enumerated completely" begin
        sizes = Int[]
        for support in m2_own_supports()
            @testset "$(support.name)" begin
                result = m2_check_support(support)
                push!(sizes, result.states)
                # A support worth enumerating: several states, and both
                # accepted and rejected proposals.
                @test result.states >= 8
                @test any(result.P[i, i] > 1.0e-3 for i in 1:result.states)
            end
        end
        # The sizes are pinned so that a change of the support is noticed.
        @test sizes == [81, 16, 15, 8]
    end

    @testset "boundary cases" begin
        r4 = [-1.0, -0.5, 0.5, 1.0]
        v, tau2 = 0.5, 0.25
        proposal = GrowPruneProposal()

        @testset "no move available: a self-loop that uses no random number" begin
            for (X, n) in ((zeros(3, 0), 3), (ones(4, 2), 4), (reshape([7.0], 1, 1), 1))
                data = BARTData(X, n == 1 ? [1.0] : collect(1.0:n))
                prior = TreePrior()
                state = TreeState(data, prior)
                r = [0.25 * i - 0.4 for i in 1:n]
                refresh_leaf_stats!(state, r)
                workspace = ProposalWorkspace(data)
                before = deepcopy(state)
                rng = Xoshiro(1)
                trace = propose!(rng, state, workspace, data, prior, proposal, r, v, tau2)
                @test trace.move === :none
                @test trace.log_q_forward == 0.0 && trace.log_accept == 0.0
                @test (trace.n_grow_from, trace.n_prune_from) == (0, 0)
                step_trace, accepted = structure_step!(
                    rng, state, workspace, data, prior,
                    proposal, r, v, tau2
                )
                @test step_trace.move === :none && !accepted
                @test rng == Xoshiro(1)
                @test m2_identical_states(state, before)
                @test workspace.pending == 0x00
                @test_throws ArgumentError commit!(state, workspace)
            end
            # max_depth = 0 on data that do have rules.
            data = BARTData(reshape([0.0, 1.0, 2.0, 3.0], 4, 1), collect(1.0:4.0))
            prior = TreePrior(; max_depth = 0)
            state = refresh_leaf_stats!(TreeState(data, prior), r4)
            @test propose!(
                Xoshiro(1), state, ProposalWorkspace(data), data, prior, proposal,
                r4, v, tau2
            ).move === :none
        end

        @testset "exactly one rule" begin
            data = BARTData(reshape([4.0, 9.0], 2, 1), [1.0, 2.0])
            prior = TreePrior(; alpha = 0.6)
            r = [0.3, -0.4]
            state = refresh_leaf_stats!(TreeState(data, prior), r)
            workspace = ProposalWorkspace(data)
            grow = propose!(Xoshiro(3), state, workspace, data, prior, proposal, r, v, tau2)
            @test (grow.move, grow.node, grow.variable, grow.cutpoint) == (:grow, 1, 1, 1)
            # One leaf, one variable, one cutpoint: the proposal is certain,
            # and so is the reverse prune.
            @test grow.log_q_forward == 0.0 && grow.log_q_reverse == 0.0
            @test grow.log_rule_prior == 0.0
            # Both children hold one row and are forced terminal.
            @test grow.log_left_terminal == 0.0 && grow.log_right_terminal == 0.0
            @test m2_close(grow.log_prior_ratio, log(0.6 / 0.4))
            @test (grow.n_grow_to, grow.n_prune_to) == (0, 1)
            commit!(state, workspace)
            prune = propose!(Xoshiro(3), state, workspace, data, prior, proposal, r, v, tau2)
            @test prune.move === :prune && prune.log_q_forward == 0.0 && prune.log_q_reverse == 0.0
            @test m2_close(prune.log_accept, -grow.log_accept)
        end

        @testset "children at the maximum depth contribute one" begin
            data = BARTData(reshape(collect(0.0:7.0), :, 1), collect(1.0:8.0))
            r = [0.2, -0.1, 0.4, 0.3, -0.6, 0.1, 0.0, -0.3]
            nominal = log1p(-0.95 / 4)
            for (max_depth, expected) in ((nothing, nominal), (2, nominal), (1, 0.0))
                prior = TreePrior(; max_depth = max_depth)
                state = refresh_leaf_stats!(TreeState(data, prior), r)
                trace = propose_grow!(
                    state, ProposalWorkspace(data), data, prior, proposal, r,
                    v, tau2, 1, 1, 4
                )
                @test trace.log_left_terminal == expected
                @test trace.log_right_terminal == expected
                @test trace.log_split == log(0.95)
                @test m2_close(trace.log_node_terminal, log(0.05))
                @test m2_close(trace.log_rule_prior, -log(7))
                @test trace.n_grow_to == (max_depth == 1 ? 0 : 2)
            end
            # One child forced (a single row), the other not.
            prior = TreePrior()
            state = refresh_leaf_stats!(TreeState(data, prior), r)
            trace = propose_grow!(
                state, ProposalWorkspace(data), data, prior, proposal, r,
                v, tau2, 1, 1, 1
            )
            @test trace.log_left_terminal == 0.0 && trace.log_right_terminal == nominal
            @test trace.n_grow_to == 1
        end

        @testset "min_leaf_n decides which children can grow again" begin
            data = BARTData(reshape(collect(0.0:7.0), :, 1), collect(1.0:8.0))
            r = [0.2, -0.1, 0.4, 0.3, -0.6, 0.1, 0.0, -0.3]
            prior = TreePrior(; min_leaf_n = 2)
            state = refresh_leaf_stats!(TreeState(data, prior), r)
            workspace = ProposalWorkspace(data)
            # Legal root cuts are 2:6. A child with 4 rows can split again, one
            # with 3 or 2 cannot.
            for (k, growable) in ((2, 1), (3, 1), (4, 2), (5, 1), (6, 1))
                trace = propose_grow!(state, workspace, data, prior, proposal, r, v, tau2, 1, 1, k)
                @test trace.n_grow_to == growable
                @test m2_close(trace.log_rule_prior, -log(5))
            end
            @test_throws ArgumentError(
                "the rule must be legal at node 1, got variable = 1 and cutpoint = 1"
            ) propose_grow!(state, workspace, data, prior, proposal, r, v, tau2, 1, 1, 1)
            @test_throws ArgumentError propose_grow!(
                state, workspace, data, prior, proposal, r,
                v, tau2, 1, 1, 7
            )
        end

        @testset "duplicate partitions are proposed as distinct rules" begin
            data = BARTData(
                reshape([0.0, 1.0, 2.0], 3, 1), collect(1.0:3.0);
                cutpoints = [[-1.0, 0.5, 0.7, 1.5, 9.0]]
            )
            prior = TreePrior()
            r = [0.6, -0.2, -0.5]
            state = refresh_leaf_stats!(TreeState(data, prior), r)
            workspace = ProposalWorkspace(data)
            a = propose_grow!(state, workspace, data, prior, proposal, r, v, tau2, 1, 1, 2)
            b = propose_grow!(state, workspace, data, prior, proposal, r, v, tau2, 1, 1, 3)
            # Cutpoints 2 and 3 give the same children, hence the same
            # likelihood, and each has mass 1/3, not 1/2.
            @test a.loglik_to == b.loglik_to
            @test m2_close(a.log_rule_prior, -log(3)) && m2_close(b.log_rule_prior, -log(3))
            @test m2_close(a.log_q_forward, -log(3))
            for k in (1, 5)
                @test_throws ArgumentError propose_grow!(
                    state, workspace, data, prior, proposal,
                    r, v, tau2, 1, 1, k
                )
            end
        end

        @testset "zero-weight variables are never proposed" begin
            X = hcat([0.0, 1.0, 2.0, 3.0], [1.0, 1.0, 3.0, 3.0])
            data = BARTData(X, collect(1.0:4.0))
            prior = TreePrior(; variable_weights = [0.0, 2.0])
            state = refresh_leaf_stats!(TreeState(data, prior), r4)
            workspace = ProposalWorkspace(data)
            rng = StableRNG(1)
            for _ in 1:200
                trace = propose!(rng, state, workspace, data, prior, proposal, r4, v, tau2)
                @test (trace.variable, trace.cutpoint) == (2, 1)
                @test trace.log_q_forward == 0.0
            end
            @test_throws ArgumentError propose_grow!(
                state, workspace, data, prior, proposal, r4,
                v, tau2, 1, 1, 2
            )
        end

        @testset "only prune available" begin
            data = BARTData(reshape([0.0, 1.0, 2.0, 3.0], 4, 1), collect(1.0:4.0))
            prior = TreePrior(; max_depth = 1)
            state = refresh_leaf_stats!(TreeState(m2_to_tree((1, 2, nothing, nothing)), data, prior), r4)
            workspace = ProposalWorkspace(data)
            unequal = GrowPruneProposal(; grow_weight = 0.9, prune_weight = 0.1)
            rng = StableRNG(2)
            for _ in 1:50
                trace = propose!(rng, state, workspace, data, prior, unequal, r4, v, tau2)
                @test trace.move === :prune
                @test trace.log_move_forward == 0.0          # m_p = 1 whatever the weights
                @test trace.log_move_reverse == 0.0          # and m_g = 1 at the root
                @test m2_close(trace.log_q_reverse, -log(3))
            end
        end
    end

    @testset "argument errors and pending proposals" begin
        data = BARTData(reshape([0.0, 1.0, 2.0, 3.0], 4, 1), collect(1.0:4.0))
        prior = TreePrior()
        proposal = GrowPruneProposal()
        r = [-1.0, -0.5, 0.5, 1.0]
        state = refresh_leaf_stats!(TreeState(data, prior), r)
        workspace = ProposalWorkspace(data)
        args = (data, prior, proposal, r, 0.5, 0.25)

        @test_throws ArgumentError("node must be a leaf that has a legal rule, got 2") propose_grow!(state, workspace, args..., 2, 1, 1)
        @test_throws ArgumentError propose_grow!(state, workspace, args..., 1, 2, 1)
        @test_throws ArgumentError propose_grow!(state, workspace, args..., 1, 0, 1)
        @test_throws ArgumentError(
            "node must be an internal node whose two children are leaves, got 1"
        ) propose_prune!(state, workspace, args..., 1)
        @test_throws ArgumentError(
            "the residual vector must have one element per training row (4), got length 3"
        ) propose!(Xoshiro(1), state, workspace, data, prior, proposal, zeros(3), 0.5, 0.25)
        @test_throws ArgumentError propose!(
            Xoshiro(1), state, workspace, data, prior, proposal,
            r, 0.0, 0.25
        )
        @test_throws ArgumentError propose!(
            Xoshiro(1), state, workspace, data, prior, proposal,
            r, 0.5, -1.0
        )
        other = BARTData(reshape(collect(0.0:4.0), 5, 1), collect(1.0:5.0))
        @test_throws ArgumentError(
            "the workspace was created for 5 observations and 1 predictors, but the data have 4 and 1"
        ) propose!(Xoshiro(1), state, ProposalWorkspace(other), data, prior, proposal, r, 0.5, 0.25)

        # A leaf with no legal rule cannot be grown.
        propose_grow!(state, workspace, args..., 1, 1, 1)
        commit!(state, workspace)
        @test_throws ArgumentError("node must be a leaf that has a legal rule, got 2") propose_grow!(state, workspace, args..., 2, 1, 1)

        # Nothing pending after a commit or a failed proposal.
        @test_throws ArgumentError(
            "a proposal must be pending in the workspace, got a workspace with none"
        ) commit!(state, workspace)
        @test rollback!(state, workspace) === state          # allowed with nothing pending

        # A proposal belongs to the state it was made for.
        twin = deepcopy(state)
        propose_prune!(state, workspace, args..., 1)
        @test sprint(show, workspace) ==
            "ProposalWorkspace{Float64}(4 observations, 1 predictors, a prune pending)"
        @test_throws ArgumentError commit!(twin, workspace)
        @test_throws ArgumentError rollback!(twin, workspace)
        @test m2_identical_states(twin, state)
        # A new proposal replaces the pending one.
        propose_grow!(state, workspace, args..., 3, 1, 2)
        commit!(state, workspace)
        @test tree_key(state.tree) == "(1:1 . (1:2 . .))"
        @test validate_state(state, data, prior, r)

        # A NaN acceptance ratio is reported, not treated as a rejection.
        @test_throws BART.NumericalStateError propose!(
            Xoshiro(1), state, workspace, data, prior,
            proposal, fill(NaN, 4), 0.5, 0.25
        )
    end

    @testset "propose! draws each move with its stated probability" begin
        # A state where both move types are available, with unequal move
        # weights and unequal variable weights. The frequency of each move
        # over independent proposals is binomial with probability
        # exp(log_q_forward), so the standard error is exact. Threshold 4.5
        # standard errors over fewer than 40 moves: a correct sampler fails
        # with probability below 3e-4 for a random seed.
        X = hcat([0.0, 0.0, 1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 1.0, 2.0, 3.0, 3.0])
        data = BARTData(X, collect(1.0:6.0))
        prior = TreePrior(; variable_weights = [1.0, 3.0])
        proposal = GrowPruneProposal(; grow_weight = 0.7, prune_weight = 0.3)
        r = [0.4, -0.3, 0.9, -0.6, 0.1, 0.5]
        tree = m2_to_tree((1, 2, (2, 1, nothing, nothing), nothing))
        state = refresh_leaf_stats!(TreeState(tree, data, prior), r)
        workspace = ProposalWorkspace(data)
        @test state.ngrowable >= 1 && state.tree.ncherries == 1

        stated = Dict{Any, Float64}()
        for move in m2_available_moves(state, data, prior)
            kind, node, variable, cutpoint = move
            trace = kind === :grow ?
                propose_grow!(state, workspace, data, prior, proposal, r, 0.3, 0.5, node, variable, cutpoint) :
                propose_prune!(state, workspace, data, prior, proposal, r, 0.3, 0.5, node)
            stated[(kind, Int(node), variable, cutpoint)] = exp(trace.log_q_forward)
        end
        rollback!(state, workspace)
        @test isapprox(sum(values(stated)), 1.0; atol = 1.0e-14)
        @test length(stated) == 5

        ndraws = 120_000
        counts = Dict(move => 0 for move in keys(stated))
        rng = StableRNG(99)
        for _ in 1:ndraws
            trace = propose!(rng, state, workspace, data, prior, proposal, r, 0.3, 0.5)
            move = (trace.move, Int(trace.node), Int(trace.variable), Int(trace.cutpoint))
            @test haskey(stated, move)
            # The random and the deterministic entry points give one trace.
            haskey(stated, move) && @test exp(trace.log_q_forward) == stated[move]
            haskey(counts, move) && (counts[move] += 1)
        end
        for (move, probability) in stated
            se = sqrt(probability * (1 - probability) / ndraws)
            @test abs(counts[move] / ndraws - probability) <= 4.5 * se
        end
    end

    @testset "invariants along random sequences of accepted and rejected moves" begin
        rng = StableRNG(424242)
        n = 60
        # Ties, a constant column, a column that duplicates another column's
        # partitions, and a continuous column.
        base = Float64.(rand(rng, 0:7, n))
        X = hcat(base, 2 .* base .- 1, fill(4.0, n), Float64.(rand(rng, 0:2, n)), randn(rng, n))
        data = BARTData(X, randn(rng, n))
        proposal = GrowPruneProposal(; grow_weight = 0.6, prune_weight = 0.4)
        for prior in (
                TreePrior(), TreePrior(; min_leaf_n = 4), TreePrior(; max_depth = 3),
                TreePrior(;
                    alpha = 0.5, beta = 0.5, min_leaf_n = 2,
                    variable_weights = [1.0, 0.5, 2.0, 0.0, 3.0]
                ),
            )
            state = TreeState(data, prior; capacity = 2n - 1)
            workspace = ProposalWorkspace(data)
            r = randn(rng, n)
            refresh_leaf_stats!(state, r)
            naccepted = 0
            nrejected = 0
            for step in 1:1500
                # The residuals change between sweeps in a sampler.
                if step % 100 == 0
                    r = randn(rng, n)
                    refresh_leaf_stats!(state, r)
                end
                before = deepcopy(state)
                trace, accepted = structure_step!(
                    rng, state, workspace, data, prior, proposal,
                    r, 0.4, 0.3
                )
                @test trace.move in (:grow, :prune)
                @test workspace.pending == 0x00
                if accepted
                    naccepted += 1
                    @test tree_key(state.tree) != tree_key(before.tree)
                    @test state.tree.nleaves == before.tree.nleaves + (trace.move === :grow ? 1 : -1)
                    @test (state.ngrowable, state.tree.ncherries) == (trace.n_grow_to, trace.n_prune_to)
                    # Undoing the move by its reverse restores every bit of
                    # the state: tree arrays, free list, indices, statistics.
                    undone = deepcopy(state)
                    reverse_trace = trace.move === :grow ?
                        propose_prune!(undone, workspace, data, prior, proposal, r, 0.4, 0.3, trace.node) :
                        propose_grow!(
                            undone, workspace, data, prior, proposal, r, 0.4, 0.3,
                            trace.node, trace.variable, trace.cutpoint
                        )
                    commit!(undone, workspace)
                    @test m2_identical_states(undone, before)
                    @test isapprox(reverse_trace.log_accept, -trace.log_accept; atol = 1.0e-9, rtol = 1.0e-9)
                else
                    nrejected += 1
                    # Rollback: bit-identical, with nothing to undo.
                    @test m2_identical_states(state, before)
                end
                # Counts and statistics against a slow full routing: exact for
                # the integers, bit-identical for the floats.
                if step % 10 == 0 || accepted
                    @test validate_state(state, data, prior, r)
                    @test isfinite(logprior(state, data, prior))
                end
                # The efficient enumeration equals the slow one at every node.
                if step % 50 == 0
                    for node in vcat(collect(leaves(state.tree)), collect(internal_nodes(state.tree)))
                        @test [
                            (rule.variable, collect(rule.cutpoints))
                                for rule in legal_rules(state, data, prior, node)
                        ] ==
                            [
                            (rule.variable, rule.cutpoints)
                                for rule in legal_rules_reference(state.tree, data, prior, node)
                        ]
                    end
                    # Statistics to a float tolerance against sums taken in
                    # another order by another routine.
                    routed = leaf_nodes(state.tree, data)
                    for node in leaves(state.tree)
                        rows = reverse(findall(==(node), routed))
                        @test state.stats[node].n == length(rows)
                        @test isapprox(state.stats[node].sum, sum(r[rows]); atol = 1.0e-12)
                        @test isapprox(state.stats[node].sumsq, sum(abs2, r[rows]); atol = 1.0e-12)
                    end
                end
            end
            # The sequence exercised both outcomes.
            @test naccepted >= 100 && nrejected >= 100
            @test length(state.tree.parent) == 2n - 1        # the reserved capacity sufficed
        end
    end

    @testset "type stability and zero allocations per step" begin
        rng = StableRNG(8)
        n = 80
        X = hcat(Float64.(rand(rng, 0:9, n)), randn(rng, n), Float64.(rand(rng, 0:3, n)))
        for (float_type, prior) in (
                (Float64, TreePrior()), (
                    Float64, TreePrior(;
                        min_leaf_n = 3,
                        variable_weights = [1.0, 2.0, 0.5]
                    ),
                ), (Float32, TreePrior(; max_depth = 4)),
            )
            data = BARTData(X, randn(rng, n); float_type = float_type)
            proposal = GrowPruneProposal()
            state = TreeState(data, prior; capacity = 2n - 1)
            workspace = ProposalWorkspace(data)
            r = randn(rng, float_type, n)
            refresh_leaf_stats!(state, r)
            step_rng = StableRNG(1)

            trace = @inferred propose!(step_rng, state, workspace, data, prior, proposal, r, 0.4, 0.3)
            @test trace isa ProposalTrace
            @test (@inferred rollback!(state, workspace)) === state
            @test (
                @inferred propose_grow!(
                    state, workspace, data, prior, proposal, r, 0.4, 0.3,
                    trace.node, trace.variable, trace.cutpoint
                )
            ) isa ProposalTrace
            @test (@inferred commit!(state, workspace)) === state
            @test (
                @inferred propose_prune!(
                    state, workspace, data, prior, proposal, r, 0.4, 0.3,
                    1
                )
            ) isa ProposalTrace
            rollback!(state, workspace)
            @test (
                @inferred structure_step!(
                    step_rng, state, workspace, data, prior, proposal, r,
                    0.4, 0.3
                )
            ) isa Tuple{ProposalTrace, Bool}
            @test (@inferred move_probabilities(state, proposal)) isa NamedTuple

            # After warm-up, with capacity reserved, a step allocates nothing,
            # whether it grows, prunes, is accepted or is rejected.
            function step_allocations(rng, state, workspace, data, prior, proposal, r)
                return @allocated structure_step!(
                    rng, state, workspace, data, prior, proposal,
                    r, 0.4, 0.3
                )
            end
            for _ in 1:200
                step_allocations(step_rng, state, workspace, data, prior, proposal, r)
            end
            outcomes = Set{Tuple{Symbol, Bool}}()
            worst = 0
            for _ in 1:3000
                before_leaves = state.tree.nleaves
                worst = max(worst, step_allocations(step_rng, state, workspace, data, prior, proposal, r))
                after_leaves = state.tree.nleaves
                push!(
                    outcomes, (
                        after_leaves > before_leaves ? :grow :
                            after_leaves < before_leaves ? :prune : :none, after_leaves != before_leaves,
                    )
                )
            end
            @test worst == 0
            @test (:grow, true) in outcomes && (:prune, true) in outcomes && (:none, false) in outcomes
            @test validate_state(state, data, prior, r)
            @test length(state.tree.parent) == 2n - 1
        end
    end
end
