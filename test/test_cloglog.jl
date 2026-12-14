# Complementary log-log binary and ordinal outcomes, native sampler (milestone
# M7, part 4, src/cloglog.jl).
#
# The authority is the mathematics, computed here without the package:
#
# - each conditional of the Gibbs sweep against its stated law: the latent
#   truncated exponential (empirical distribution function against
#   (1 - exp(-r z)) / (1 - exp(-r))), a leaf against Gamma(a + S_s, b + S_w)
#   (moments of exp(leaf)), a cutpoint increment against
#   Gamma(a_g + A_k, b_g + B_k), and the integrated likelihood of a leaf
#   against quadrature over exp(leaf) of the complete-data likelihood;
# - the exact posterior over the trees of a one-tree binary model, whose
#   leaves integrate in closed form,
#     int prod_i P(y_i | theta) Gamma(theta; a, b) dtheta
#       = sum_j C(n0, j) (-1)^j (b / (b + j + n1))^a,
#   n0 and n1 the counts of the two labels in the leaf;
# - the exact posterior over the trees and the mean of the free cutpoint of a
#   one-tree three-category model, the leaves in closed form given
#   c = exp(gamma_1) and c integrated by Simpson's rule in log c;
#
# both chains' frequencies over independent chains must match within 5
# standard errors, each standard error bounded. Then recovery of
# probabilities, label handling, determinism and refusals. Seeds are fixed
# and were not selected.

using Statistics: mean, std, var
using SpecialFunctions: loggamma

const CL_Z = 5.0

# Leaf labels of a reference tree, by walking it.
function cl_leaf_rows(support, tree)
    out = Vector{Vector{Int}}()
    function walk(t, rows)
        if t === nothing
            push!(out, rows)
            return
        end
        variable, k, left, right = t
        l, r = TreeReference.split_rows(support, rows, variable, k)
        walk(left, l)
        return walk(right, r)
    end
    walk(tree, collect(axes(support.X, 1)))
    return out
end

# log of sum_j C(n0, j) (-1)^j (b / (b + j + rest))^a, by exact terms.
function cl_binary_leaf(n0, rest, a, b)
    total = 0.0
    for j in 0:n0
        total += binomial(n0, j) * (-1)^j * (b / (b + j + rest))^a
    end
    return log(total)
end

# The three-category leaf given c: sum over j <= n0, l <= n1 of
# C(n0, j) C(n1, l) (-1)^(j + l) (b / (b + j + n1 + l c + n2 (1 + c)))^a.
function cl_ordinal_leaf(n0, n1, n2, c, a, b)
    total = 0.0
    for j in 0:n0, l in 0:n1
        total += binomial(n0, j) * binomial(n1, l) * (-1)^(j + l) *
            (b / (b + j + n1 + l * c + n2 * (1 + c)))^a
    end
    return log(total)
end

function cl_chain_stats(run, nstates, chains)
    freq = zeros(nstates, chains)
    extra = zeros(chains)
    for c in 1:chains
        states, value = run(c)
        for s in states
            freq[s, c] += 1 / length(states)
        end
        extra[c] = value
    end
    return (vec(mean(freq; dims = 2)), vec(std(freq; dims = 2)) ./ sqrt(chains), extra)
end

@testset "Complementary log-log outcomes (M7)" begin
    BART = BayesianAdditiveRegressionTrees

    @testset "conditionals" begin
        rng = StableRNG(5)
        # The truncated exponential on (0, 1).
        for rate in (0.05, 1.0, 12.0)
            draws = [BART._rand_truncated_exponential(rng, rate) for _ in 1:40_000]
            @test all(0 .< draws .< 1)
            for q in (0.1, 0.3, 0.5, 0.8)
                p = expm1(-rate * q) / expm1(-rate)
                se = sqrt(p * (1 - p) / length(draws))
                @test abs(mean(draws .<= q) - p) / se < CL_Z
            end
        end
        # A leaf and a cutpoint increment of a small state.
        X = reshape(collect(0.0:7.0), 8, 1)
        y = [0, 0, 1, 2, 1, 2, 2, 0]
        fit = bart_cloglog(X, y; ntrees = 2, nsave = 1, nburn = 0, seed = 1)
        st = BART._CloglogState(
            fit.data, BART.TreePrior(), BART.GrowPruneProposal(),
            [BART.TreeState(fit.data, BART.TreePrior()) for _ in 1:2],
            BART.ProposalWorkspace(fit.data), zeros(8), y, 3, 2.0, 3.0, 1.5, 2.5,
            [0.3, -0.2, 0.1, 0.0, 0.4, -0.5, 0.2, 0.1], [0.2, 0.7, 0.5, 1.0, 0.1, 1.0, 1.0, 0.9],
            [0.0, 0.4], zeros(3), zeros(8), zeros(8), StableRNG(6)
        )
        foreach(t -> BART.refresh_leaf_stats!(t, zeros(8)), st.trees)
        BART._cloglog_seg!(st)
        @test st.seg ≈ [0.0, 1.0, 1.0 + exp(0.4)]
        # Tree 1 is a root at zero, so eta_{-1} = eta.
        w = [
            exp(st.eta[i]) * (
                (y[i] < 2 ? st.z[i] * exp(st.gamma[y[i] + 1]) : 0.0) +
                    st.seg[y[i] + 1]
            ) for i in 1:8
        ]
        S_s, S_w = count(<(2), y), sum(w)
        # Integrated likelihood of the root against quadrature over theta of
        # theta^S_s exp(-theta S_w) Gamma(theta; a, b).
        st.w .= w
        st.s .= Float64.(y .< 2)
        got = BART._cloglog_leaf_log_marginal(st, 1:8)
        grid = range(1.0e-6, 12.0; length = 200_001)
        f = [
            exp(
                S_s * log(t) - t * S_w + 2.0 * log(3.0) - loggamma(2.0) + (2.0 - 1) * log(t) -
                    3.0 * t
            ) for t in grid
        ]
        quad = log((sum(f) - (f[1] + f[end]) / 2) * step(grid))
        @test got ≈ quad rtol = 1.0e-7
        draws = Float64[]
        for _ in 1:40_000
            BART._cloglog_draw_leaves!(st, 1)
            push!(draws, exp(st.trees[1].tree.value[1]))
        end
        shape, rate = 2.0 + S_s, 3.0 + S_w
        @test abs(mean(draws) - shape / rate) / (sqrt(shape) / rate / sqrt(40_000)) < CL_Z
        # The variance of a sample variance is sigma^4 (2 + excess kurtosis) / n,
        # and a gamma variate's excess kurtosis is 6 / shape.
        @test abs(var(draws) - shape / rate^2) /
            (shape / rate^2 * sqrt((2 + 6 / shape) / 40_000)) < CL_Z
        # The increment of category 1: A = #{y = 1}, B = sum_{y=1} z e^eta + sum_{y=2} e^eta.
        A = count(==(1), y)
        B = sum(st.z[i] * exp(st.eta[i]) for i in 1:8 if y[i] == 1) +
            sum(exp(st.eta[i]) for i in 1:8 if y[i] == 2)
        increments = Float64[]
        first_fixed = true
        for _ in 1:40_000
            BART._cloglog_cutpoints!(st)
            first_fixed &= st.gamma[1] == 0.0
            push!(increments, exp(st.gamma[2]))
        end
        @test first_fixed
        shape, rate = 1.5 + A, 2.5 + B
        @test abs(mean(increments) - shape / rate) / (sqrt(shape) / rate / sqrt(40_000)) < CL_Z
    end

    @testset "exact posterior of one tree, binary outcome" begin
        X = reshape(collect(0.0:6.0), 7, 1)
        y = [0, 0, 1, 0, 1, 1, 1]
        a, b = 2.0, 2.0
        data = BARTData(X, Float64.(y))
        support = TreeReference.Support(
            Matrix{Float64}(X), deepcopy(data.cutpoints), 0.95, 2.0,
            2, 1, ones(1)
        )
        trees = TreeReference.enumerate_trees(support)
        logpost = map(trees) do (tree, prior)
            log(prior) + sum(
                cl_binary_leaf(count(==(0), y[rows]), count(==(1), y[rows]), a, b)
                    for rows in cl_leaf_rows(support, tree)
            )
        end
        exact = exp.(logpost .- maximum(logpost))
        exact ./= sum(exact)
        @test count(>(0.02), exact) >= 4
        index = Dict(TreeReference.key(t) => i for (i, (t, _)) in enumerate(trees))
        got, se, _ = cl_chain_stats(length(trees), 40) do c
            fit = bart_cloglog(
                X, y; ntrees = 1, max_depth = 2, leaf_shape = a, leaf_rate = b,
                nsave = 10_000, nburn = 500, seed = 700 + c
            )
            ([index[tree_key(fit.trees[d][1])] for d in 1:fit.nsave], 0.0)
        end
        z = abs.(got .- exact) ./ max.(se, 1.0e-12)
        @test maximum(z[exact .> 1.0e-3]) < CL_Z
        @test all(got[exact .<= 1.0e-3] .< 5.0e-3)
        @test maximum(se) < 0.01
        get(ENV, "BART_TEST_PROGRESS", "false") == "true" &&
            println(
            "  cloglog binary, exact posterior: worst |z| = ",
            round(maximum(z[exact .> 1.0e-3]); digits = 2), ", largest se = ",
            round(maximum(se); digits = 4)
        )
        # The same frequencies are far from the posterior with the roles of the
        # two labels exchanged: a check that the test can fail.
        wrong = map(trees) do (tree, prior)
            log(prior) + sum(
                cl_binary_leaf(count(==(1), y[rows]), count(==(0), y[rows]), a, b)
                    for rows in cl_leaf_rows(support, tree)
            )
        end
        wrong = exp.(wrong .- maximum(wrong))
        wrong ./= sum(wrong)
        @test maximum(abs.(got .- wrong) ./ max.(se, 1.0e-12)) > CL_Z

        # Backlog gap 11: chains started by five grow-from-root sweeps and
        # no other burn-in target the same posterior.
        got_w, se_w, _ = cl_chain_stats(length(trees), 40) do c
            fit = bart_cloglog(
                X, y; ntrees = 1, max_depth = 2, leaf_shape = a, leaf_rate = b,
                nsave = 10_000, nburn = 0, ngfr = 5, seed = 1700 + c
            )
            ([index[tree_key(fit.trees[d][1])] for d in 1:fit.nsave], 0.0)
        end
        z_w = abs.(got_w .- exact) ./ max.(se_w, 1.0e-12)
        @test maximum(z_w[exact .> 1.0e-3]) < CL_Z
        @test all(got_w[exact .<= 1.0e-3] .< 5.0e-3)
        @test maximum(se_w) < 0.01
        get(ENV, "BART_TEST_PROGRESS", "false") == "true" &&
            println(
            "  cloglog binary after grow-from-root: worst |z| = ",
            round(maximum(z_w[exact .> 1.0e-3]); digits = 2)
        )
    end

    @testset "exact posterior of one tree and the cutpoint, three categories" begin
        X = reshape(collect(0.0:6.0), 7, 1)
        y = [0, 1, 0, 2, 1, 2, 2]
        a, b, ag, bg = 2.0, 2.0, 2.0, 2.0
        data = BARTData(X, Float64.(y))
        support = TreeReference.Support(
            Matrix{Float64}(X), deepcopy(data.cutpoints), 0.95, 2.0,
            1, 1, ones(1)
        )
        trees = TreeReference.enumerate_trees(support)
        intervals = 2000
        u = range(-12.0, 8.0; length = intervals + 1)        # u = log c
        h = step(u)
        weights = [
            i == 1 || i == intervals + 1 ? 1.0 : (iseven(i) ? 4.0 : 2.0)
                for i in 1:(intervals + 1)
        ] .* (h / 3)
        # log of Gamma(c; ag, bg) dc/du.
        log_prior_c = ag * log(bg) - loggamma(ag) .+ ag .* u .- bg .* exp.(u)
        logpost = zeros(length(trees))
        mean_gamma = zeros(length(trees))
        for (k, (tree, prior)) in enumerate(trees)
            leaves = cl_leaf_rows(support, tree)
            lw = [
                log_prior_c[g] + sum(
                    cl_ordinal_leaf(
                        count(==(0), y[r]), count(==(1), y[r]),
                        count(==(2), y[r]), exp(u[g]), a, b
                    ) for r in leaves
                )
                    for g in eachindex(u)
            ]
            top = maximum(lw)
            dens = exp.(lw .- top) .* weights
            logpost[k] = log(prior) + top + log(sum(dens))
            mean_gamma[k] = sum(dens .* u) / sum(dens)
        end
        exact = exp.(logpost .- maximum(logpost))
        exact ./= sum(exact)
        want_gamma = sum(exact .* mean_gamma)
        @test count(>(0.02), exact) >= 3
        index = Dict(TreeReference.key(t) => i for (i, (t, _)) in enumerate(trees))
        got, se, gammas = cl_chain_stats(length(trees), 40) do c
            fit = bart_cloglog(
                X, y; ntrees = 1, max_depth = 1, leaf_shape = a, leaf_rate = b,
                cutpoint_shape = ag, cutpoint_rate = bg, nsave = 10_000, nburn = 500,
                seed = 800 + c
            )
            ([index[tree_key(fit.trees[d][1])] for d in 1:fit.nsave], mean(fit.gamma[2, :]))
        end
        z = abs.(got .- exact) ./ max.(se, 1.0e-12)
        @test maximum(z[exact .> 1.0e-3]) < CL_Z
        @test all(got[exact .<= 1.0e-3] .< 5.0e-3)
        @test maximum(se) < 0.01
        se_g = std(gammas) / sqrt(length(gammas))
        zg = abs(mean(gammas) - want_gamma) / se_g
        @test zg < CL_Z
        @test se_g < 0.05
        get(ENV, "BART_TEST_PROGRESS", "false") == "true" &&
            println(
            "  cloglog ordinal, exact posterior: worst |z| = ",
            round(maximum(z[exact .> 1.0e-3]); digits = 2), ", largest se = ",
            round(maximum(se); digits = 4), ", |z| of E[gamma_1] = ", round(zg; digits = 2)
        )
    end

    @testset "recovery, labels and refusals" begin
        rng = StableRNG(31)
        n = 600
        X = rand(rng, n, 2)
        eta = ifelse.(X[:, 1] .> 0.5, 0.8, -0.8) .+ X[:, 2] .- 0.5
        c = cumsum(exp.([0.0, 0.5, 0.25]))                      # K = 4
        pk(e) = (s = exp.(-exp(e) .* c); [1 - s[1], s[1] - s[2], s[2] - s[3], s[3]])
        truth = reduce(vcat, (pk(e)' for e in eta))
        labels = [1 + findfirst(cumsum(truth[i, :]) .>= rand(rng)) for i in 1:n]   # 2 .. 5
        fit = bart_cloglog(X, labels; ntrees = 20, nsave = 400, nburn = 400, seed = 9)
        @test fit.labels == [2, 3, 4, 5]
        p = fitted(fit)
        @test size(p) == (n, 4)
        @test all(row -> isapprox(sum(row), 1; atol = 1.0e-12), eachrow(p))
        @test mean(abs.(p .- truth)) < 0.05
        # The increments' posterior means are near the truth (log c_k - log c_{k-1}).
        @test abs(mean(fit.gamma[2, :]) - 0.5) < 0.35
        s = class_probabilities(fit, X[1:5, :])
        @test s.probability ≈ predict(fit, X[1:5, :])
        @test all(s.lower .<= s.upper)
        # A binary outcome from the model, on more rows (a binary label carries
        # less information than four categories).
        nb = 1500
        Xb = rand(rng, nb, 2)
        etab = ifelse.(Xb[:, 1] .> 0.5, 0.8, -0.8) .+ Xb[:, 2] .- 0.5
        yb = Int.(rand(rng, nb) .< 1 .- exp.(-exp.(etab)))     # P(y = 1) = 1 - exp(-e^eta)
        fb = bart_cloglog(Xb, 1 .- yb; ntrees = 20, nsave = 400, nburn = 400, seed = 10)
        @test mean(abs.(fitted(fb)[:, 1] .- (1 .- exp.(-exp.(etab))))) < 0.06
        # Determinism and seeds.
        Xs = reshape(collect(0.01:0.02:0.99), 50, 1)
        ys = Int.(vec(Xs) .> 0.5)
        f1 = bart_cloglog(Xs, ys; ntrees = 3, nsave = 10, nburn = 5, seed = 4)
        f2 = bart_cloglog(Xs, ys; ntrees = 3, nsave = 10, nburn = 5, seed = 4)
        @test fitted(f1) == fitted(f2) && f1.seed == 4
        f3 = bart_cloglog(Xs, ys; ntrees = 3, nsave = 10, nburn = 5)
        @test f3.seed isa UInt64
        @test fitted(bart_cloglog(Xs, ys; ntrees = 3, nsave = 10, nburn = 5, seed = f3.seed)) ==
            fitted(f3)
        @test sprint(show, f1) == "CloglogFit(10 draws, 3 trees, 2 categories)"
        # The default leaf prior: shape m / c^2 + 1/2 and rate m / c^2.
        @test (f1.leaf_shape, f1.leaf_rate) == (3 / 1.5^2 + 0.5, 3 / 1.5^2)
        f4 = bart_cloglog(
            Xs, ys; ntrees = 3, leaf_shape = 2.0, leaf_rate = 2.0, nsave = 2,
            nburn = 0, seed = 1
        )
        @test (f4.leaf_shape, f4.leaf_rate) == (2.0, 2.0)
        @test_throws ArgumentError bart_cloglog(Xs, ys; leaf_prior_calibration = 0.0, nsave = 2)
        # Refusals: non-integer, non-consecutive, single category, bad priors.
        @test_throws ArgumentError bart_cloglog(Xs, vec(Xs); nsave = 2, nburn = 0)
        @test_throws ArgumentError bart_cloglog(Xs, 2 .* ys; nsave = 2, nburn = 0)
        @test_throws ArgumentError bart_cloglog(Xs, zeros(Int, 50); nsave = 2, nburn = 0)
        @test_throws ArgumentError bart_cloglog(Xs, Bool.(ys); nsave = 2, nburn = 0)
        @test_throws ArgumentError bart_cloglog(Xs, ys; leaf_rate = 0.0, nsave = 2, nburn = 0)
        @test_throws ArgumentError bart_cloglog(Xs, ys; nsave = 0)
        @test_throws ArgumentError bart_cloglog(Xs, ys; seed = 1, rng = StableRNG(1), nsave = 2)
    end
end
