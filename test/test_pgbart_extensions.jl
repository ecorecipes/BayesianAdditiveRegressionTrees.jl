# Backlog gap 10: PyMC-BART's particle-Gibbs extensions (src/pgbart.jl,
# src/submodel_importance.jl). Uses the helpers of test_pgbart.jl
# (pg_targets, pg_compare, pg_se_bounds, count_leaves, PG_Z, PG_BATCHES,
# PG_BATCH_LENGTH), which runtests.jl includes first.
#
# Checks, in the order of CLAUDE.md:
#
# - submodel predictions: the traversal against hand computations and its
#   two closed forms (all predictors: the forest; none: each tree's mean over
#   the training rows), and against PyMC-BART 0.13.1's own submodel
#   predictions, rebuilt from the engine's trees (a stored black-box fixture,
#   atol 1e-11);
# - several outputs with shared trees: the CSMC kernel alone and with the
#   elliptical slice refresh against the exact posterior on the tiny_p1
#   support (complete enumeration of two trees, both outputs' Gaussian
#   leaves integrated); separate trees against the two outputs' exact
#   posteriors; a Geweke joint-distribution test with a negative control
#   (the chain run with a leaf scale that is not the declared one);
# - the adapted split-variable proposal frozen at skewed weights against the
#   exact one-tree posterior on the tiny_p2 support, and the same proposal
#   without its prior-to-proposal ratio (PyMC-BART's uncorrected adaptation)
#   as a negative control that must fail;
# - the burn-in batch, the adaptation's bookkeeping, fit format 5 and the
#   refusals.
#
# Seeds are fixed and were not selected. Thresholds: PG_Z = 5 Monte Carlo
# standard errors, with a bound on every standard error.

using StableRNGs: StableRNG

# Batch means of the functionals of a chain with several outputs: the
# structure of tree `first_tree[o]` for each entry, the number of leaves of
# the trees `leaf_trees`, and f, f^2 at the probes for every output.
function pgx_chain_batches(
        s, trees, probes; first_trees, leaf_trees, burn = 500,
        batches = PG_BATCHES, length = PG_BATCH_LENGTH
    )
    tree_index = Dict(TreeReference.key(tree) => i for (i, tree) in enumerate(trees))
    leaf_count = [count_leaves(tree) for tree in trees]
    maxleaves = Base.length(leaf_trees) * maximum(leaf_count)
    bins = bin_predictors(s.ensemble.data, probes)
    nq = size(bins, 1)
    k = s.noutputs
    T = Base.length(trees)
    F = Base.length(first_trees)
    columns = F * T + maxleaves + 2 * nq * k
    sample!(s, burn)
    bm = zeros(batches, columns)
    for b in 1:batches, _ in 1:length
        sample!(s, 1)
        for (a, J) in enumerate(first_trees)
            bm[b, (a - 1) * T + tree_index[tree_key(s.trees[J].tree)]] += 1
        end
        leaves = sum(leaf_count[tree_index[tree_key(s.trees[J].tree)]] for J in leaf_trees)
        bm[b, F * T + leaves] += 1
        f = predict(s, probes)
        for o in 1:k, q in 1:nq
            bm[b, F * T + maxleaves + (o - 1) * nq + q] += f[q, o]
            bm[b, F * T + maxleaves + k * nq + (o - 1) * nq + q] += f[q, o]^2
        end
    end
    bm ./= length
    return bm
end

# Targets in the column order of pgx_chain_batches from per-output
# references (`marginals[a]`: the first-tree marginal of entry a).
function pgx_targets(trees, marginals, leaves, probe_mean, probe_second)
    return vcat(marginals..., leaves, probe_mean, probe_second)
end

function pgx_first_tree(reference)
    out = zeros(Base.length(reference.trees))
    for (state, p) in zip(reference.states, reference.probabilities)
        out[state[1]] += p
    end
    return out
end

function pgx_leaf_distribution(reference, maxleaves)
    leaf_count = [count_leaves(tree) for tree in reference.trees]
    out = zeros(maxleaves)
    for (state, p) in zip(reference.states, reference.probabilities)
        out[sum(leaf_count[j] for j in state)] += p
    end
    return out
end

function pgx_message(f)
    try
        f()
    catch err
        err isa ArgumentError || rethrow()
        return sprint(showerror, err)
    end
    return "no error"
end

pgx_report(name, z) = get(ENV, "BART_TEST_PROGRESS", "false") == "true" &&
    println(stderr, "  particle Gibbs extensions, ", name, ": worst |z| ", round(z; digits = 2))

@testset "particle Gibbs extensions (backlog gap 10)" begin
    P1 = M4Tiny.P1
    X1 = Matrix{Float64}(P1.X)
    y1 = M4Tiny.transformed(P1.y).ystar
    probes1 = Matrix{Float64}(P1.probes)
    support1 = TreeReference.Support(
        X1, M4Tiny.midpoints(X1), P1.alpha, P1.beta, nothing,
        1, ones(1)
    )

    # ── Submodel predictions ────────────────────────────────────────────────
    @testset "submodel traversal: hand computation and closed forms" begin
        # x1 <= 1.5 left; on the right x2 <= 0.5 left. Rows: three with
        # x1 <= 1.5, two with x1 > 1.5 and x2 = 0, one with x2 = 1.
        X = [0.0 0.0; 1.0 1.0; 1.0 0.0; 2.0 0.0; 3.0 0.0; 3.0 1.0]
        data = BARTData(X, zeros(6))
        tree = Tree()
        a, b = grow!(tree, 1, 1, 2)             # x1 <= 1.5 (cutpoints 0.5, 1.5, 2.5)
        c, d = grow!(tree, b, 2, 1)             # x2 <= 0.5
        tree.value[a] = 1.0
        tree.value[c] = 10.0
        tree.value[d] = 100.0
        counts = BART._submodel_node_counts(tree, data.bins)
        @test counts[[1, a, b, c, d]] == [6, 3, 3, 2, 1]
        out = zeros(6)
        BART._submodel_predict!(out, [tree], [counts], data.bins, [true, true])
        @test out == [tree.value[leaf_node(tree, data.bins, i)] for i in 1:6]
        # x2 left out: the right branch averages 10 and 100 with weights 2:1.
        BART._submodel_predict!(out, [tree], [counts], data.bins, [true, false])
        @test out ≈ [1, 1, 1, 40, 40, 40] atol = 1.0e-12
        # x1 left out: 3/6 of 1, and 3/6 of the x2 branch at the row's x2.
        BART._submodel_predict!(out, [tree], [counts], data.bins, [false, true])
        @test out ≈ [5.5, 50.5, 5.5, 5.5, 5.5, 50.5] atol = 1.0e-12
        # Nothing kept: the tree's mean over the training rows.
        BART._submodel_predict!(out, [tree], [counts], data.bins, [false, false])
        @test out ≈ fill((3 * 1 + 2 * 10 + 100) / 6, 6) atol = 1.0e-12
        # The same identities on the posterior trees of a fit.
        rng = StableRNG(2026113001)
        X = rand(rng, 50, 3)
        y = sin.(3 .* X[:, 1]) .+ X[:, 2] .* X[:, 3]
        fit = bart_particle_gibbs(
            X, mu -> -sum(abs2, y .- mu) / 0.02; leaf_sd = 0.2,
            ntrees = 8, nburn = 30, nsave = 5, seed = 2026113002
        )
        bins = fit.ensemble.data.bins
        full = predict(fit, X; draws = true)
        for (d, forest) in enumerate(fit.forests)
            c = [BART._submodel_node_counts(t, bins) for t in forest]
            out = zeros(50)
            BART._submodel_predict!(out, forest, c, bins, trues(3))
            @test out ≈ full[d, 1, :] atol = 1.0e-12
            BART._submodel_predict!(out, forest, c, bins, falses(3))
            means = sum(sum(t.value[leaf_node(t, bins, i)] for i in 1:50) / 50 for t in forest)
            @test out ≈ fill(means, 50) atol = 1.0e-12
        end
    end

    @testset "submodel predictions against PyMC-BART 0.13.1 (stored black-box run)" begin
        # test/fixtures/pymc-bart-0.13.1-submodels/submodels.json, written by
        # test/reference/adapters/pymc_bart_submodels.py: the engine's trees
        # for every saved draw (heap order, split on x <= value) and the
        # submodel predictions of its compute_variable_importance. Each of
        # those predictions must be the package's traversal of one of the
        # draws, to 1e-11.
        # Unused heap slots hold NaN.
        record = JSON.parsefile(
            joinpath(
                _TESTDIR, "fixtures", "pymc-bart-0.13.1-submodels",
                "submodels.json"
            ); allownan = true
        )
        @test record["version"] == "0.13.1"
        X = permutedims(reduce(hcat, [Float64.(r) for r in record["X"]]))
        n, p = size(X)
        # Cutpoints: the split values of each variable, so that x <= value
        # is a bin rule.
        values = [Float64[] for _ in 1:p]
        for forest in record["forests"], t in forest
            for (v, c) in zip(Int.(t["split_var"]), t["split_val"])
                v >= 0 && push!(values[v + 1], c)
            end
        end
        cutpoints = [sort(unique(vcat(vs, [maximum(X[:, j]) + 1]))) for (j, vs) in enumerate(values)]
        data = BARTData(X, zeros(n); cutpoints = cutpoints)
        function heap_tree(t)
            tree = Tree()
            function build!(heap, node)
                v = Int(t["split_var"][heap + 1])
                if v < 0
                    tree.value[node] = t["leaf_val"][heap + 1]
                    return
                end
                cut = searchsortedfirst(cutpoints[v + 1], t["split_val"][heap + 1])
                l, r = grow!(tree, node, v + 1, cut)
                build!(2heap + 1, l)
                build!(2heap + 2, r)
            end
            build!(0, 1)
            return tree
        end
        forests = [[heap_tree(t) for t in forest] for forest in record["forests"]]
        counts = [[BART._submodel_node_counts(t, data.bins) for t in f] for f in forests]
        full = [
            begin
                out = zeros(n)
                BART._submodel_predict!(out, f, c, data.bins, trues(p))
                out
            end for (f, c) in zip(forests, counts)
        ]
        # The full model reproduces the engine's full-model predictions.
        for row in record["preds_all"]
            @test minimum(maximum(abs.(Float64.(row) .- r)) for r in full) <= 1.0e-11
        end
        order = Int.(record["indices"]) .+ 1
        worst = 0.0
        for (k, rows) in enumerate(record["preds"])
            keep = falses(p)
            keep[order[1:k]] .= true
            subs = [
                begin
                    out = zeros(n)
                    BART._submodel_predict!(out, f, c, data.bins, keep)
                    out
                end for (f, c) in zip(forests, counts)
            ]
            for row in rows
                worst = max(worst, minimum(maximum(abs.(Float64.(row) .- r)) for r in subs))
            end
        end
        @test worst <= 1.0e-11
    end

    @testset "submodel_importance" begin
        rng = StableRNG(2026113003)
        n = 80
        X = rand(rng, n, 4)
        y = 2 .* (X[:, 1] .> 0.5) .+ 1.5 .* X[:, 2] .+ 0.2 .* randn(rng, n)
        fit = bart_particle_gibbs(
            X, mu -> -sum(abs2, y .- mu) / (2 * 0.04); leaf_sd = 0.2,
            ntrees = 10, nburn = 150, nsave = 100, seed = 2026113004
        )
        vi = submodel_importance(fit)
        @test vi.method === :vi
        @test Set(vi.ranking[1:2]) == Set([1, 2])
        @test sort(vi.ranking) == 1:4
        @test size(vi.r2) == (50, 4) && size(vi.predictions) == (50, n, 4)
        @test size(vi.reference) == (50, n)
        @test vi.r2_mean ≈ vec(sum(vi.r2; dims = 1)) ./ 50
        @test all(vi.r2_lower .<= vi.r2_mean .<= vi.r2_upper)
        @test all(0 .<= vi.r2 .<= 1)
        # Two predictors carry the signal: the submodel of both is close to
        # the full model, the first alone is not.
        @test vi.r2_mean[2] > 0.9 && vi.r2_mean[1] < vi.r2_mean[2]
        @test vi.names == fit.ensemble.data.feature_names
        # Reproducible: seeded by default, and the default seed is 1.
        @test submodel_importance(fit).r2 == vi.r2
        @test submodel_importance(fit; seed = 1).r2 == vi.r2
        @test submodel_importance(fit; seed = 2).r2 != vi.r2
        @test submodel_importance(fit; rng = StableRNG(1)).ranking == vi.ranking
        # Backward elimination removes the two noise predictors first.
        back = submodel_importance(fit; method = :backward)
        @test Set(back.ranking[1:2]) == Set([1, 2])
        both = submodel_importance(fit; method = :backward_vi, fixed = 1)
        @test both.ranking[1] == vi.ranking[1] && Set(both.ranking[1:2]) == Set([1, 2])
        # Rows other than the training rows.
        @test size(submodel_importance(fit; X = X[1:10, :], samples = 5).predictions) ==
            (5, 10, 4)
        @test_throws ArgumentError submodel_importance(fit; method = :VI)
        @test_throws ArgumentError submodel_importance(fit; fixed = 1)
        @test_throws ArgumentError submodel_importance(fit; method = :backward_vi)
        @test_throws ArgumentError submodel_importance(fit; method = :backward_vi, fixed = 4)
        @test_throws ArgumentError submodel_importance(fit; output = 2)
        @test_throws ArgumentError submodel_importance(fit; samples = 0)
        @test_throws ArgumentError submodel_importance(fit; X = X[1:1, :])
        @test_throws ArgumentError submodel_importance(fit; seed = 1, rng = StableRNG(1))
    end

    # ── Several outputs ─────────────────────────────────────────────────────
    Y1 = hcat(y1, reverse(y1) .* 0.8)
    m = 2
    tau2 = 0.25 / (P1.k^2 * m)
    v = 0.04
    gaussian2(Y) = M -> -sum(abs2, Y .- M) / (2v)

    # With values proposed from the prior the chain mixes more slowly:
    # batches of 4,000 sweeps (2,000 left a standard error 1.4 times its
    # bound).
    @testset "shared trees: exact posterior ($refresh, $proposal)" for (refresh, proposal, seed, len) in ((:none, :local_gaussian, 2026113005, PG_BATCH_LENGTH), (:elliptical_slice, :prior, 2026113006, 4_000))
        reference = PGReference.gaussian_fixed_v_outputs(support1, Y1, m, tau2, v, probes1)
        @test sum(reference.probabilities) ≈ 1
        # One output reproduces the one-output reference.
        one = PGReference.gaussian_fixed_v_outputs(support1, Y1[:, 1:1], m, tau2, v, probes1)
        single = PGReference.gaussian_fixed_v(support1, y1, m, tau2, v, probes1)
        @test one.probabilities ≈ single.probabilities rtol = 1.0e-12
        @test one.probe_mean ≈ single.probe_mean rtol = 1.0e-12
        s = ParticleGibbsSampler(
            X1, gaussian2(Y1); leaf_sd = sqrt(tau2), ntrees = m,
            alpha = P1.alpha, beta = P1.beta, noutputs = 2, leaf_refresh = refresh,
            leaf_proposal = proposal, seed = seed
        )
        bm = pgx_chain_batches(
            s, reference.trees, probes1; first_trees = [1],
            leaf_trees = [1, 2], length = len
        )
        maxleaves = 2 * maximum(count_leaves.(reference.trees))
        target = pgx_targets(
            reference.trees, [pgx_first_tree(reference)],
            pgx_leaf_distribution(reference, maxleaves), reference.probe_mean,
            reference.probe_second
        )
        nprob = Base.length(target) - 4 * size(probes1, 1)
        result = pg_compare(bm, target, pg_se_bounds(target, nprob))
        pgx_report("shared trees, $refresh, $proposal", result.worst_z)
        @test result.worst_z <= PG_Z
        @test result.worst_se <= 1
    end

    @testset "separate trees: exact posteriors" begin
        r1 = PGReference.gaussian_fixed_v(support1, Y1[:, 1], m, tau2, v, probes1)
        r2 = PGReference.gaussian_fixed_v(support1, Y1[:, 2], m, tau2, v, probes1)
        s = ParticleGibbsSampler(
            X1, gaussian2(Y1); leaf_sd = sqrt(tau2), ntrees = m,
            alpha = P1.alpha, beta = P1.beta, noutputs = 2, separate_trees = true,
            seed = 2026113007
        )
        @test Base.length(s.trees) == 2m
        bm = pgx_chain_batches(
            s, r1.trees, probes1; first_trees = [1, m + 1],
            leaf_trees = [m + 1, m + 2]
        )
        maxleaves = 2 * maximum(count_leaves.(r1.trees))
        nq = size(probes1, 1)
        target = pgx_targets(
            r1.trees, [pgx_first_tree(r1), pgx_first_tree(r2)],
            pgx_leaf_distribution(r2, maxleaves), vcat(r1.probe_mean, r2.probe_mean),
            vcat(r1.probe_second, r2.probe_second)
        )
        nprob = Base.length(target) - 4nq
        result = pg_compare(bm, target, pg_se_bounds(target, nprob))
        pgx_report("separate trees", result.worst_z)
        @test result.worst_z <= PG_Z
        @test result.worst_se <= 1
    end

    @testset "shared trees: Geweke joint-distribution test and negative control" begin
        # Successive conditionals: a particle-Gibbs step given Y, then Y
        # drawn from the likelihood given the trees. The joint law is the
        # prior times the likelihood, so the trees follow the prior: the
        # leaf count of tree 1 has its prior distribution, and f at a row is
        # N(0, m tau2) in each output, the outputs uncorrelated. The
        # negative control runs the chain with leaf_sd * sqrt(2) and is
        # compared with the declared prior: it must fail.
        n = 6
        X = reshape(collect(0.0:(n - 1)), n, 1)
        cuts = [[1.5, 3.5]]
        mg, vg, sd = 2, 0.05, 0.3
        support = TreeReference.Support(X, deepcopy(cuts), 0.95, 2.0, 2, 1, ones(1))
        leafprior = zeros(4)
        for (tree, q) in TreeReference.enumerate_trees(support)
            leafprior[count_leaves(tree)] += q
        end
        exact = vcat(leafprior, [0.0, 0.0, mg * sd^2, mg * sd^2, 0.0])
        bounds = vcat(fill(0.01, 4), fill(0.02 * mg * sd^2, 5))
        for wrong in (false, true)
            rng = StableRNG(2026113008)
            Y = zeros(n, 2)
            s = ParticleGibbsSampler(
                X, gaussian2(Y); leaf_sd = wrong ? sd * sqrt(2) : sd,
                ntrees = mg, noutputs = 2, cutpoints = cuts, max_depth = 2,
                seed = 2026113009
            )
            regenerate!() = (
                Y .= fitted(s) .+ sqrt(vg) .* randn(rng, n, 2);
                set_loglikelihood!(s, M -> -sum(abs2, Y .- M) / (2vg))
            )
            function step!()
                sample!(s, 1)
                regenerate!()
                f = fitted(s)
                leaves = s.trees[1].tree.nleaves
                return vcat(
                    [leaves == c for c in 1:4], [
                        f[1, 1], f[1, 2], f[1, 1]^2,
                        f[1, 2]^2, f[1, 1] * f[1, 2],
                    ]
                )
            end
            regenerate!()
            for _ in 1:1_000
                step!()
            end
            # Batches of 8,000 steps (1,000 left the standard errors of the
            # moments of f up to 2.4 times their bounds); the negative
            # control needs no bound and keeps 1,000.
            batches, len = 50, wrong ? 1_000 : 8_000
            bm = zeros(batches, Base.length(exact))
            for b in 1:batches, _ in 1:len
                bm[b, :] .+= step!()
            end
            bm ./= len
            estimate, mcse = m3_batch_summary(bm)
            # A leaf count the prior gives probability zero is skipped.
            z = maximum(
                abs(estimate[c] - exact[c]) / mcse[c] for c in eachindex(exact)
                    if !(exact[c] == 0 && estimate[c] == 0 && mcse[c] == 0)
            )
            get(ENV, "BART_TEST_PROGRESS", "false") == "true" &&
                println(stderr, "    se / bound ", round.(mcse ./ bounds; digits = 2))
            if wrong
                pgx_report("Geweke negative control (leaf_sd * sqrt(2))", z)
                @test z > 3 * PG_Z
            else
                pgx_report("Geweke, shared trees", z)
                @test z <= PG_Z
                @test all(mcse .<= bounds)
            end
        end
    end

    # ── Adapted split-variable proposal ─────────────────────────────────────
    @testset "adapted split proposal: exact posterior and negative control" begin
        # One tree on tiny_p2's support, Gaussian likelihood with known
        # variance; the proposal frozen at weights (1, 31), which favour the
        # variable the data do not. With its prior-to-proposal ratio the
        # chain targets the exact posterior; without it (the uncorrected
        # adaptation) it targets the posterior under the proposal's variable
        # law and must fail.
        P2 = M4Tiny.P2
        X2 = Matrix{Float64}(P2.X)
        y2 = M4Tiny.transformed(P2.y).ystar
        probes2 = Matrix{Float64}(P2.probes)
        support2 = TreeReference.Support(
            X2, M4Tiny.midpoints(X2), P2.alpha, P2.beta,
            nothing, 1, ones(2)
        )
        tau2_2 = 0.25 / P2.k^2
        reference = PGReference.gaussian_fixed_v(support2, y2, 1, tau2_2, v, probes2)
        target = pg_targets(reference, 1)
        nprob = Base.length(target) - 2 * size(probes2, 1)
        for (corrected, seed) in ((true, 2026113010), (false, 2026113011))
            s = BART._particle_gibbs_sampler(
                X2, mu -> -sum(abs2, y2 .- mu) / (2v);
                leaf_sd = sqrt(tau2_2), ntrees = 1, alpha = P2.alpha, beta = P2.beta,
                adapt_split_variables = true, seed = seed
            )
            s.rule_counts .= [0.0, 30.0]
            s.adapting = false
            s.rule_correction = corrected
            bm = pg_chain_batches(s, reference.trees, probes2)
            result = pg_compare(bm, target, pg_se_bounds(target, nprob))
            if corrected
                pgx_report("adapted proposal, corrected", result.worst_z)
                @test result.worst_z <= PG_Z
                @test result.worst_se <= 1
                @test s.rule_counts == [0.0, 30.0]       # frozen
            else
                pgx_report("negative control: uncorrected adapted proposal", result.worst_z)
                @test result.worst_z > 3 * PG_Z
            end
        end
    end

    # ── Interface ───────────────────────────────────────────────────────────
    @testset "interface: outputs, batch, adaptation, format 5" begin
        rng = StableRNG(2026113012)
        n = 30
        X = rand(rng, n, 2)
        Y = hcat(X[:, 1], -X[:, 2])
        ll(M) = -sum(abs2, Y .- M) / 0.02
        for separate in (false, true)
            s = ParticleGibbsSampler(
                X, ll; leaf_sd = 0.3, ntrees = 3, noutputs = 2,
                separate_trees = separate, seed = 1
            )
            sample!(s, 10)
            @test size(fitted(s)) == (n, 2)
            @test predict(s, X) ≈ fitted(s)
            @test s.loglik_value ≈ ll(fitted(s))
            for (J, state) in enumerate(s.trees)
                g = zeros(n)
                BART._pg_tree_values!(g, state)
                @test g == s.fits[1:n, J]
                @test validate_state(state, s.ensemble.data, s.ensemble.prior)
            end
            @test occursin(
                "2 outputs ($(separate ? "separate" : "shared") trees)",
                sprint(show, s)
            )
            fit = bart_particle_gibbs(
                X, ll; leaf_sd = 0.3, ntrees = 3, noutputs = 2,
                separate_trees = separate, nburn = 5, nsave = 6, nchains = 2, seed = 2
            )
            @test size(fit.draws) == (2n, 12)
            @test size(predict(fit, X; draws = true)) == (6, 2, n, 2)
            @test predict(fit, X) ≈ fitted(fit)
            @test size(credible_interval(fit, X).lower) == (n, 2)
            @test length(first(fit.forests)) == 6
            # Shared trees: the outputs' copies have one structure; varcount
            # counts it once.
            forest = first(fit.forests)
            separate || @test all(tree_key(forest[j]) == tree_key(forest[3 + j]) for j in 1:3)
            @test sum(varcount(fit)[1, 1, :]) ==
                sum(count(_ -> true, internal_nodes(t)) for t in forest[1:(separate ? 6 : 3)])
            @test size(submodel_importance(fit; output = 2, samples = 3).r2) == (3, 2)
            io = IOBuffer()
            save_fit(io, fit)
            loaded = load_fit(seekstart(io))
            @test isequal(BART._fit_document(loaded)["fit"], BART._fit_document(fit)["fit"])
            @test predict(loaded, X; draws = true) == predict(fit, X; draws = true)
        end
        # The likelihood sees an n x noutputs matrix.
        seen = Ref{Any}(nothing)
        s = ParticleGibbsSampler(
            X, M -> (seen[] = size(M); 0.0); leaf_sd = 0.3, ntrees = 2,
            noutputs = 3, seed = 1
        )
        @test seen[] == (n, 3)
        # batch = (burn-in, sampling).
        fit = bart_particle_gibbs(
            X, mu -> -sum(abs2, X[:, 1] .- mu) / 0.02; leaf_sd = 0.3,
            ntrees = 4, nburn = 3, nsave = 2, batch = (4, 1), seed = 3
        )
        @test fit.batch == 1 && fit.tuning_batch == 4
        fit = bart_particle_gibbs(
            X, mu -> -sum(abs2, X[:, 1] .- mu) / 0.02; leaf_sd = 0.3,
            ntrees = 4, nburn = 3, nsave = 2, batch = 2, seed = 3
        )
        @test fit.batch == 2 && fit.tuning_batch === nothing
        # Adaptation: the weights are 1 + the burn-in's split counts, fixed after.
        fit = bart_particle_gibbs(
            X, mu -> -sum(abs2, X[:, 1] .- mu) / 0.02; leaf_sd = 0.3,
            ntrees = 4, nburn = 20, nsave = 3, adapt_split_variables = true, nchains = 2,
            seed = 4
        )
        @test size(fit.split_proposal) == (2, 2) && all(fit.split_proposal .>= 1)
        s = BART._particle_gibbs_sampler(
            X, mu -> -sum(abs2, X[:, 1] .- mu) / 0.02;
            leaf_sd = 0.3, ntrees = 4, adapt_split_variables = true, seed = 5
        )
        sample!(s, 5)
        counted = copy(s.rule_counts)
        @test sum(counted) > 0
        s.adapting = false
        sample!(s, 5)
        @test s.rule_counts == counted
        # Format 5: a record of version 4 has none of the new fields and
        # loads as a one-output fit without the options.
        plain = bart_particle_gibbs(
            X, mu -> -sum(abs2, X[:, 1] .- mu) / 0.02;
            leaf_sd = 0.3, ntrees = 2, nburn = 2, nsave = 2, seed = 6
        )
        document = BART._fit_document(plain)
        @test document["version"] == BART._FIT_FORMAT_VERSION
        old = deepcopy(document)
        old["version"] = 4
        @test occursin(
            "older than version 5 has the field",
            pgx_message(() -> BART._fit_from_document(deepcopy(old)))
        )
        BART._strip_added_fields!(old["fit"], 4)
        loaded = BART._fit_from_document(old)
        @test loaded.noutputs == 1 && !loaded.separate_trees
        @test loaded.tuning_batch === nothing && loaded.split_proposal === nothing
        @test predict(loaded, X; draws = true) == predict(plain, X; draws = true)
        # Refusals.
        @test_throws ArgumentError ParticleGibbsSampler(X, ll; leaf_sd = 0.3, noutputs = 0)
        @test_throws ArgumentError ParticleGibbsSampler(
            X, ll; leaf_sd = 0.3, ntrees = 2,
            noutputs = 2, separate_trees = true, batch = 5
        )
        @test_throws ArgumentError ParticleGibbsSampler(
            X, ll; leaf_sd = 0.3,
            adapt_split_variables = true
        )
        @test_throws ArgumentError bart_particle_gibbs(
            X, ll; leaf_sd = 0.3, nburn = 0,
            adapt_split_variables = true
        )
        @test_throws ArgumentError bart_particle_gibbs(
            X, ll; leaf_sd = 0.3, ntrees = 2,
            batch = (1, 3)
        )
        @test_throws ArgumentError bart_particle_gibbs(X, ll; leaf_sd = 0.3, batch = (1, 2, 3))
        @test_throws ArgumentError BART._pg_sampler(
            BART._pg_ensemble(
                X; leaf_sd = 0.3,
                ntrees = 2
            ), ll; noutputs = 2, trees = [
                BART.TreeState(
                    BART.BARTData(
                        X,
                        zeros(n)
                    ), TreePrior()
                ) for _ in 1:2
            ]
        )
    end
end
