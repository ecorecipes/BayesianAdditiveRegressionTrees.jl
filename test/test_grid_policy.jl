# M4, layers T2 to T4 and T8 for the alternative tree-prior policies:
# `constraint_policy = :globally_conditioned_prior`, with
# `variable_mass = :uniform_all_variables` and the small-node split factor.
# They exist so that the tree priors of the classic reference engines can be
# stated (the parity design notes). No engine is run here.
#
# The checks follow the M2 and M3 suites, against the independent reference
# of grid_tree_reference.jl:
#
# - every tree that the grid allows is enumerated, and the package's log
#   prior equals the reference mass, with -Inf outside the support;
# - eligible rules, split probabilities and rule masses agree node by node;
# - the kernel assembled from the package's proposal traces equals the
#   reference kernel entry by entry, and that kernel satisfies detailed
#   balance with respect to mass times likelihood, leaves it stationary and
#   is irreducible on the support;
# - `structure_step!` run as a chain visits the trees with their exact
#   posterior frequencies;
# - the full sampler (several sweeps, leaf draws, noise variance) reproduces
#   the exact posterior of the tiny problems of m4_tiny_problems.jl under
#   each engine policy.
#
# Tolerances: 1e-11 for deterministic quantities (CLAUDE.md), and the batch
# means method of test_structure_chain.jl and test_sampler_exact.jl with
# their thresholds (5 standard errors, a separate bound on each standard
# error) for the chains. Seeds are fixed and were not selected.

using LinearAlgebra: eigvals

# One enumerable problem under the globally conditioned prior: the package
# objects and the same thing as a `GridTreeReference.Support`.
function m4_grid_support(
        name, X, r; cutpoints = nothing, v, tau2, grow_weight = 0.5,
        prune_weight = 0.5, prior_kwargs...
    )
    n, p = size(X)
    data = BARTData(X, collect(1.0:n); cutpoints = cutpoints)
    prior = TreePrior(; constraint_policy = :globally_conditioned_prior, prior_kwargs...)
    weights = prior.variable_weights === nothing ? ones(p) : copy(prior.variable_weights)
    reference = GridTreeReference.Support(
        Matrix{Float64}(X), deepcopy(data.cutpoints),
        prior.alpha, prior.beta, prior.max_depth, prior.min_leaf_n, weights,
        prior.variable_mass === :uniform_all_variables, prior.small_node_n,
        prior.small_node_split_factor
    )
    return (
        name = name, X = Matrix{Float64}(X), data = data, prior = prior,
        proposal = GrowPruneProposal(; grow_weight = grow_weight, prune_weight = prune_weight),
        grow_weight = grow_weight, prune_weight = prune_weight, reference = reference,
        r = Float64.(r), v = v, tau2 = tau2,
    )
end

# Supports written for this suite. Together they cover: rules that the grid
# allows and that leave a child empty; a minimum leaf size enforced as a
# support restriction; the all-variables mass with unequal weights and a
# variable of weight zero; the small-node factor; a depth limit; a supplied
# grid with cutpoints outside the data, two cutpoints between the same pair
# of values, and a constant column that has a cutpoint (always eligible,
# never in the support); and move weights other than one half.
function m4_grid_supports()
    x1 = [0.0, 0.0, 1.0, 1.0, 2.0, 2.0]
    x2 = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0]
    r6 = [0.4, -0.3, 0.9, -0.6, 0.1, 0.7]
    plain = m4_grid_support(
        "grid-normalized, leaves non-empty, no depth limit",
        hcat(x1, x2), r6; v = 0.3, tau2 = 0.5, alpha = 0.95, beta = 2.0
    )
    X8 = hcat(
        [0.0, 0.0, 0.0, 1.0, 1.0, 2.0, 2.0, 2.0], [0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0],
        [5.0, 6.0, 7.0, 8.0, 5.0, 6.0, 7.0, 8.0]
    )
    all_variables = m4_grid_support(
        "all-variables mass, min_leaf_n = 2, unequal and zero weights",
        X8, [-0.7, 0.2, 0.5, -0.1, 0.8, -0.4, 0.3, 0.6]; v = 0.25, tau2 = 0.4, alpha = 0.9,
        beta = 1.0, min_leaf_n = 2, variable_mass = :uniform_all_variables,
        variable_weights = [1.0, 2.5, 0.0], grow_weight = 0.3, prune_weight = 0.7
    )
    small_node = m4_grid_support(
        "small-node factor 0.001 below 3 rows, max_depth = 2",
        hcat(x1, x2), r6; v = 0.3, tau2 = 0.5, alpha = 0.95, beta = 0.5, max_depth = 2,
        small_node_n = 3, small_node_split_factor = 0.001
    )
    supplied = m4_grid_support(
        "supplied grid, constant column with a cutpoint",
        hcat([0.0, 1.0, 2.0, 3.0], fill(3.0, 4)), [0.6, -0.2, -0.5, 0.3];
        cutpoints = [[-1.0, 0.5, 0.7, 2.5], [3.0]], v = 0.4, tau2 = 0.3, alpha = 0.7,
        beta = 0.5, variable_weights = [2.0, 1.0], grow_weight = 0.8, prune_weight = 0.2
    )
    return [plain, all_variables, small_node, supplied]
end

# Every node of a reference tree as (path of :l and :r, path of rule steps).
function m4_nodes(@nospecialize(tree), lr = (), steps = [])
    tree === nothing && return Any[(lr, steps)]
    v, k, left, right = tree
    return vcat(
        Any[(lr, steps)], m4_nodes(left, (lr..., :l), vcat(steps, [(v, k, true)])),
        m4_nodes(right, (lr..., :r), vcat(steps, [(v, k, false)]))
    )
end

# The transition matrix of the package's kernel on the enumerated support,
# from its proposal traces, as `m2_package_kernel` builds it for the default
# policy. A proposal whose log acceptance ratio is -Inf leaves the support:
# its mass stays on the diagonal and is also returned in `outside`.
function m4_package_kernel(support, trees)
    count = length(trees)
    index = Dict(TreeReference.key(tree) => i for (i, tree) in enumerate(trees))
    workspace = ProposalWorkspace(support.data)
    P = zeros(count, count)
    proposed = zeros(count)
    outside = zeros(count)
    traces = Dict{Tuple{Int, Int}, ProposalTrace}()
    for (i, reference_tree) in enumerate(trees)
        state = m2_state(support, reference_tree)
        moves = m2_available_moves(state, support.data, support.prior)
        if isempty(moves)
            P[i, i] = 1.0
            proposed[i] = 1.0
            continue
        end
        for (kind, node, variable, cutpoint) in moves
            copy_state = deepcopy(state)
            trace = if kind === :grow
                propose_grow!(
                    copy_state, workspace, support.data, support.prior,
                    support.proposal, support.r, support.v, support.tau2, node, variable,
                    cutpoint
                )
            else
                propose_prune!(
                    copy_state, workspace, support.data, support.prior,
                    support.proposal, support.r, support.v, support.tau2, node
                )
            end
            q = exp(trace.log_q_forward)
            proposed[i] += q
            if trace.log_accept == -Inf
                rollback!(copy_state, workspace)
                m2_identical_states(copy_state, state) ||
                    error("a rolled-back proposal changed the state")
                outside[i] += q
                P[i, i] += q
                continue
            end
            commit!(copy_state, workspace)
            validate_state(copy_state, support.data, support.prior, support.r)
            j = index[tree_key(copy_state.tree)]
            haskey(traces, (i, j)) && error("two proposals lead from $i to $j")
            traces[(i, j)] = trace
            accept = min(1.0, exp(trace.log_accept))
            P[i, j] += q * accept
            P[i, i] += q * (1 - accept)
        end
    end
    return (P = P, traces = traces, proposed = proposed, outside = outside, index = index)
end

# A tiny problem under an engine policy, in the form `m3_exact_chain` and
# `m3_exact_targets` of test_sampler_exact.jl take.
function m4_exact_case(problem, policy::Symbol; joint_states::Bool)
    keywords = merge(
        (
            nu = problem.nu, calibration_q = problem.calibration_q,
            alpha = problem.alpha, beta = problem.beta,
        ),
        getfield(M4Tiny.POLICIES, policy).keywords
    )
    sampler = BARTSampler(
        problem.X, problem.y; ntrees = problem.ntrees, k = problem.k,
        sigest = problem.sigest, seed = 0, keywords...
    )
    lambda = sampler.model.lambda
    exact = m4_tiny_exact(problem, policy, lambda)
    coarse = m4_tiny_exact(problem, policy, lambda; intervals = 500)
    return (
        name = "$(problem.id) under the $(policy) policy", X = problem.X, y = problem.y,
        probes = problem.probes, m = problem.ntrees, k = problem.k, sigest = problem.sigest,
        prior_kwargs = keywords, joint_states = joint_states, reference = exact.reference,
        coarse = coarse.reference, tau2 = exact.tau2, ystar = exact.ystar, exact = exact,
        model = sampler.model,
    )
end

@testset "Alternative tree-prior policies (M4)" begin
    @testset "options and validation" begin
        prior = TreePrior(; constraint_policy = :globally_conditioned_prior)
        @test prior.grid && !prior.all_variables
        @test prior.small_node_n == 0 && prior.small_node_split_factor == 1.0
        default = TreePrior()
        @test !default.grid && default.constraint_policy === :local_legal_rule_prior
        @test default.variable_mass === :uniform_eligible_variables
        @test sprint(show, default) ==
            "TreePrior(alpha = 0.95, beta = 2.0, max_depth = nothing, min_leaf_n = 1, " *
            "variable_weights = nothing)"
        @test occursin("constraint_policy = :globally_conditioned_prior", sprint(show, prior))
        @test occursin(
            "small_node_n = 5", sprint(
                show, TreePrior(;
                    constraint_policy = :globally_conditioned_prior, small_node_n = 5,
                    small_node_split_factor = 0.001
                )
            )
        )

        @test_throws ArgumentError TreePrior(; constraint_policy = :nonsense)
        @test_throws BART.NotImplementedError TreePrior(;
            constraint_policy = :proposal_only_constraints
        )
        @test_throws "variable_mass = :uniform_all_variables requires constraint_policy = :globally_conditioned_prior" TreePrior(;
            variable_mass = :uniform_all_variables
        )
        @test_throws "small_node_n > 0 requires constraint_policy = :globally_conditioned_prior" TreePrior(;
            small_node_n = 5, small_node_split_factor = 0.5
        )
        for bad in (
                (; small_node_n = 5), (; small_node_split_factor = 0.5),
                (; small_node_n = 5, small_node_split_factor = 1.5),
                (; small_node_n = 5, small_node_split_factor = 0.0),
                (; small_node_n = -1, small_node_split_factor = 0.5),
            )
            @test_throws ArgumentError TreePrior(;
                constraint_policy = :globally_conditioned_prior, bad...
            )
        end

        # The configuration states the forced-terminal convention as well,
        # and the pair must agree.
        @test_throws "forced_terminal_policy must be :no_grid_rule_or_max_depth" reference_model(;
            constraint_policy = :globally_conditioned_prior
        )
        @test_throws "forced_terminal_policy must be :no_legal_rule_or_max_depth" reference_model(;
            forced_terminal_policy = :no_grid_rule_or_max_depth
        )
        conditioned = (
            constraint_policy = :globally_conditioned_prior,
            forced_terminal_policy = :no_grid_rule_or_max_depth,
        )
        config = reference_model(; conditioned...)
        @test TreePrior(config).grid
        @test_throws ArgumentError reference_model(; variable_mass = :uniform_all_variables)
        @test_throws ArgumentError reference_model(;
            small_node_n = 5,
            small_node_split_factor = 0.001
        )

        # Each policy is part of the posterior target.
        digests = [
            model_fingerprint(reference_model()),
            model_fingerprint(config),
            model_fingerprint(
                reference_model(;
                    conditioned...,
                    variable_mass = :uniform_all_variables
                )
            ),
            model_fingerprint(
                reference_model(;
                    conditioned..., small_node_n = 5,
                    small_node_split_factor = 0.001
                )
            ),
            model_fingerprint(
                reference_model(;
                    conditioned..., small_node_n = 4,
                    small_node_split_factor = 0.001
                )
            ),
            model_fingerprint(
                reference_model(;
                    conditioned..., small_node_n = 5,
                    small_node_split_factor = 0.01
                )
            ),
        ]
        @test allunique(digests)

        # Prior simulation is defined for the default policy only.
        data = BARTData(reshape([0.0, 1.0, 2.0, 3.0], 4, 1), [1.0, 2.0, 4.0, 5.0])
        @test_throws BART.NotImplementedError draw_tree(Xoshiro(1), data, prior)

        # Through the fitting functions: the keywords reach the realized
        # configuration, the forced-terminal convention follows, and the
        # fingerprint differs from the default model's.
        X = reshape(collect(0.0:0.05:1.95), 40, 1)
        y = sin.(3 .* vec(X))
        native = bart(X, y; ntrees = 5, nburn = 20, nsave = 20, seed = 3)
        matched = bart(
            X, y; ntrees = 5, nburn = 20, nsave = 20, seed = 3,
            constraint_policy = :globally_conditioned_prior, min_leaf_n = 5,
            variable_mass = :uniform_all_variables, model_id = "wbart_target"
        )
        @test matched.model.constraint_policy === :globally_conditioned_prior
        @test matched.model.forced_terminal_policy === :no_grid_rule_or_max_depth
        @test matched.model.variable_mass === :uniform_all_variables
        @test matched.model.model_id == "wbart_target"
        @test matched.model_fingerprint != native.model_fingerprint
        @test native.model.constraint_policy === :local_legal_rule_prior
        @test_throws ArgumentError bart(
            X, y; ntrees = 5, nburn = 5, nsave = 5, seed = 3,
            constraint_policy = :globally_conditioned_prior,
            forced_terminal_policy = :no_legal_rule_or_max_depth
        )
    end

    @testset "one predictor, full midpoint grid: the conditioned prior is the default prior" begin
        # design note specs/dbarts-gaussian, differences table, row 7: with
        # one predictor and every adjacent midpoint, each remaining cutpoint
        # separates rows of the node, so the two rule sets coincide.
        X = reshape([0.0, 1.0, 2.0, 3.0], 4, 1)
        data = BARTData(X, [1.0, 2.0, 4.0, 5.0])
        native = TreePrior(; alpha = 0.8, beta = 1.5)
        conditioned = TreePrior(;
            alpha = 0.8, beta = 1.5,
            constraint_policy = :globally_conditioned_prior
        )
        support = TreeReference.Support(X, deepcopy(data.cutpoints), 0.8, 1.5, nothing, 1, [1.0])
        enumerated = TreeReference.enumerate_trees(support)
        @test length(enumerated) == 15
        for (tree, mass) in enumerated
            package_tree = m2_to_tree(tree)
            @test m2_close(logprior(package_tree, data, native), log(mass))
            @test m2_close(logprior(package_tree, data, conditioned), log(mass))
        end
    end

    supports = m4_grid_supports()
    for support in supports
        @testset "$(support.name)" begin
            reference = support.reference
            data, prior = support.data, support.prior
            every_tree = GridTreeReference.all_grid_trees(reference)
            enumerated = GridTreeReference.enumerate_trees(reference)
            trees = first.(enumerated)
            @test allunique(TreeReference.key.(every_tree))
            @test 1 < length(trees) < length(every_tree)

            @testset "log prior on every tree the grid allows" begin
                for tree in every_tree
                    mass = GridTreeReference.tree_mass(reference, tree)
                    value = logprior(m2_to_tree(tree), data, prior)
                    if mass == 0
                        @test value == -Inf
                    else
                        @test m2_close(value, log(mass))
                    end
                end
                # The masses are those of a prior restricted to a support,
                # not a normalized prior: some mass lies outside.
                @test sum(last.(enumerated)) < 1 - 1.0e-6
            end

            @testset "eligible rules, split probabilities and rule masses" begin
                for tree in trees
                    state = m2_state(support, tree)
                    @test validate_state(state, data, prior, support.r)
                    for (lr, steps) in m4_nodes(tree)
                        node = m2_node_at(state.tree, lr)
                        expected = GridTreeReference.eligible(reference, steps)
                        fast = [
                            (rule.variable, k)
                                for rule in legal_rules(state, data, prior, node)
                                for k in rule.cutpoints
                        ]
                        slow = [
                            (rule.variable, k)
                                for rule in legal_rules_reference(state.tree, data, prior, node)
                                for k in rule.cutpoints
                        ]
                        @test fast == expected
                        @test slow == expected
                        @test state.splittable[node] == !isempty(expected)
                        @test m2_close(
                            node_split_probability(state, prior, node),
                            GridTreeReference.node_split(reference, steps, state.count[node])
                        )
                        for (v, k) in expected
                            @test m2_close(
                                rule_log_prior(state, data, prior, node, v, k),
                                log(GridTreeReference.rule_mass(reference, steps, v, k))
                            )
                        end
                    end
                    @test state.ngrowable == length(GridTreeReference.grow_sites(reference, tree))
                end
            end

            exact = GridTreeReference.kernel(
                reference, trees, support.r, support.v,
                support.tau2; grow_weight = support.grow_weight,
                prune_weight = support.prune_weight
            )
            package = m4_package_kernel(support, trees)
            posterior = TreeReference.posterior(exact.logprior, exact.loglik).probabilities

            @testset "kernel from the proposal traces equals the reference kernel" begin
                @test all(m2_close.(package.P, exact.P))
                @test all(m2_close.(package.outside, exact.outside))
                @test all(q -> isapprox(q, 1.0; atol = 1.0e-12), package.proposed)
                @test all(s -> isapprox(s, 1.0; atol = 1.0e-12), sum(package.P; dims = 2))
                # Some proposals leave the support, and are rejected.
                @test sum(exact.outside) > 0
                @test Set(keys(package.traces)) == Set(keys(exact.moves))
                for (key, trace) in package.traces
                    move = exact.moves[key]
                    @test trace.move === move.move
                    @test m2_close(exp(trace.log_q_forward), move.q_forward)
                    @test m2_close(exp(trace.log_q_reverse), move.q_reverse)
                    @test m2_close(trace.log_prior_ratio, move.log_prior_ratio)
                    @test m2_close(trace.loglik_delta, move.loglik_delta)
                    @test m2_close(trace.log_accept, move.log_accept)
                end
            end

            @testset "detailed balance, stationarity, irreducibility" begin
                for kernel in (exact.P, package.P)
                    for i in eachindex(posterior), j in eachindex(posterior)
                        @test isapprox(
                            posterior[i] * kernel[i, j], posterior[j] * kernel[j, i];
                            atol = 1.0e-13, rtol = 1.0e-10
                        )
                    end
                    @test isapprox(kernel' * posterior, posterior; atol = 1.0e-12)
                    @test TreeReference.irreducible(kernel)
                end
            end
        end
    end

    @testset "the policies are different priors" begin
        # On tiny_p2 the default prior and the three engine policies give
        # four different one-tree priors; on tiny_p1 they give the same one.
        policies = keys(M4Tiny.POLICIES)
        function normalized(problem, policy)
            enumerated = m4_tiny_support(problem, policy).enumerated
            total = sum(last.(enumerated))
            return Dict(TreeReference.key(tree) => mass / total for (tree, mass) in enumerated)
        end
        p1 = [normalized(M4Tiny.P1, policy) for policy in policies]
        for other in p1[2:end]
            @test keys(other) == keys(p1[1])
            @test all(key -> m2_close(other[key], p1[1][key]), keys(other))
        end
        p2 = [normalized(M4Tiny.P2, policy) for policy in policies]
        for a in eachindex(p2), b in (a + 1):lastindex(p2)
            shared = intersect(keys(p2[a]), keys(p2[b]))
            @test keys(p2[a]) != keys(p2[b]) ||
                maximum(abs(p2[a][key] - p2[b][key]) for key in shared) > 1.0e-3
        end
    end

    @testset "structure kernel as a chain: state frequencies" begin
        for support in supports[2:3]
            @testset "$(support.name)" begin
                trees = first.(GridTreeReference.enumerate_trees(support.reference))
                kernel = GridTreeReference.kernel(
                    support.reference, trees, support.r,
                    support.v, support.tau2; grow_weight = support.grow_weight,
                    prune_weight = support.prune_weight
                )
                exact = TreeReference.posterior(kernel.logprior, kernel.loglik).probabilities
                moduli = sort(abs.(eigvals(kernel.P)); rev = true)
                @test isapprox(moduli[1], 1.0; atol = 1.0e-12)
                @test moduli[2] <= 0.99
                for seed in 1:3
                    batch_means, naccepted, state =
                        m2_chain_batch_means(support, kernel.index, seed)
                    @test validate_state(state, support.data, support.prior, support.r)
                    @test naccepted > 1000
                    estimate, mcse = m3_batch_summary(batch_means)
                    @test isapprox(sum(estimate), 1.0; atol = 1.0e-12)
                    for i in eachindex(exact)
                        @test mcse[i] < M2_CHAIN_MAX_SE
                        # A state of very small posterior mass may never be
                        # visited; its frequency and standard error are then
                        # zero, which is within any multiple of the error only
                        # if the mass is below the resolution of the chain.
                        if mcse[i] == 0
                            @test exact[i] < 10 / (M2_BATCHES * M2_BATCH_LENGTH)
                        else
                            @test abs(estimate[i] - exact[i]) <= M2_CHAIN_Z * mcse[i]
                        end
                    end
                end
            end
        end
    end

    @testset "full sampler against the exact posterior under each engine policy" begin
        cases = [
            m4_exact_case(M4Tiny.P2, :dbarts; joint_states = true),
            m4_exact_case(M4Tiny.P2, :bart_r; joint_states = true),
            m4_exact_case(M4Tiny.P2, :bayestree; joint_states = true),
            m4_exact_case(M4Tiny.P1, :bart_r; joint_states = false),
        ]
        worst_z = 0.0
        for case in cases
            @testset "$(case.name)" begin
                reference, coarse = case.reference, case.coarse
                @test isapprox(sum(reference.probabilities), 1.0; atol = 1.0e-12)
                @test maximum(abs, reference.probabilities .- coarse.probabilities) <=
                    M3_REFERENCE_TOL
                @test isapprox(reference.mean_v, coarse.mean_v; rtol = M3_REFERENCE_TOL)
                @test maximum(abs, reference.probe_mean .- coarse.probe_mean) <=
                    M3_REFERENCE_TOL
                @test case.model.constraint_policy === :globally_conditioned_prior

                targets = m3_exact_targets(case)
                nstates = length(targets) - 2 * size(case.probes, 1) - 2
                for seed in 1:2
                    batch_means, sampler = m3_exact_chain(case, seed)
                    @test validate_sampler(sampler)
                    estimate, mcse = m3_batch_summary(batch_means)
                    @test isapprox(sum(estimate[1:nstates]), 1.0; atol = 1.0e-12)
                    for j in eachindex(targets)
                        scale = j <= nstates ? 0.2 :
                            max(abs(targets[j]), sqrt(case.tau2 * case.m))
                        @test mcse[j] < 0.05 * scale
                        if mcse[j] == 0
                            # A state the chain never visited in 1.2 million
                            # sweeps: its exact mass must be negligible.
                            @test j <= nstates
                            @test targets[j] < 10 / (M3_BATCHES * M3_BATCH_LENGTH)
                            continue
                        end
                        z = abs(estimate[j] - targets[j]) / mcse[j]
                        worst_z = max(worst_z, z)
                        @test z <= M3_Z
                    end
                end
            end
        end
        REFERENCE_MODE.progress &&
            println(stderr, "  exact posterior under the engine policies: worst |z| = ", worst_z)
    end

    @testset "hot path: inference and allocations" begin
        rng = StableRNG(56)
        n = 150
        X = hcat(rand(rng, n, 4), round.(rand(rng, n); digits = 1), fill(1.0, n))
        y = 5 .* X[:, 1] .+ sin.(6 .* X[:, 2]) .+ 0.4 .* randn(rng, n)
        configurations = [
            (
                name = "grid-normalized", kwargs = (
                    ntrees = 25, seed = 1,
                    constraint_policy = :globally_conditioned_prior,
                ),
            ),
            (
                name = "all-variables mass, min_leaf_n = 5", kwargs = (
                    ntrees = 25, seed = 2,
                    constraint_policy = :globally_conditioned_prior, min_leaf_n = 5,
                    variable_mass = :uniform_all_variables,
                ),
            ),
            (
                name = "small-node factor", kwargs = (
                    ntrees = 25, seed = 3,
                    constraint_policy = :globally_conditioned_prior, small_node_n = 5,
                    small_node_split_factor = 0.001,
                ),
            ),
        ]
        for configuration in configurations
            @testset "$(configuration.name)" begin
                sampler = BARTSampler(X, y; configuration.kwargs...)
                @test (@inferred BART._sweep!(sampler)) === sampler
                reserved = [length(state.first) for state in sampler.trees]
                sample!(sampler, 300)
                @test m3_single_sweep_allocations(sampler) == 0
                before = move_counts(sampler)
                @test m3_sweep_allocations(sampler, 250) == 0
                after = move_counts(sampler)
                @test after.grow_accepted > before.grow_accepted
                @test after.prune_accepted > before.prune_accepted
                @test validate_sampler(sampler)
                @test [length(state.first) for state in sampler.trees] == reserved
                # Every leaf of every tree respects the support.
                minimum_leaf = sampler.prior.min_leaf_n
                for state in sampler.trees, node in leaves(state.tree)
                    @test state.tree.nleaves == 1 || state.count[node] >= minimum_leaf
                end
            end
        end
    end
end
