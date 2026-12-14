# Murray's (2021) log-linear multinomial logistic BART (decision 0021, item 2;
# src/loglinear_multinomial.jl).
#
# The authority is the mathematics of the paper, computed here without the
# package's code:
#
# - log K_nu(x) against SpecialFunctions, the closed forms of K_{1/2} and
#   K_{3/2}, and the three-term recurrence in the order where
#   SpecialFunctions overflows;
# - the calibration of the leaf prior P(c, d) (Proposition 4.1): trigamma(c) =
#   a0^2 / m, and the variance of log(lambda) under P(c, d) by quadrature;
# - the integrated likelihood of a leaf (equation (16)) and the leaf
#   conditional (section 4.2) against quadrature over u = log(lambda) of
#   lambda^r exp(-s lambda) p(lambda);
# - the GIG sampler against quadrature of its log-scale density;
# - the augmentation (equation (8)): its integral over phi is the
#   multinomial probability, and the latent draws have the stated gamma law;
# - the exact conditional posterior over the trees of one category given the
#   latent variables, by complete enumeration, under all four moves;
# - the exact joint posterior over the trees of a two-category model with one
#   tree per category, by quadrature, under the full sampler;
# - prior draws against the sampler run on data drawn from them (Geweke's
#   successive-conditional test).
#
# Statistical comparisons are at 5 Monte Carlo standard errors with a bound on
# each standard error, over independent chains; each has a negative control
# that must fail. Seeds are fixed and were not selected.

using Statistics: mean, std, var
using StableRNGs: StableRNG
import MCMCChains
using SpecialFunctions: besselkx, loggamma, trigamma, digamma, polygamma

const LLM_Z = 5.0

llm_logaddexp(a, b) = a > b ? a + log1p(exp(b - a)) : b + log1p(exp(a - b))

function llm_logsumexp(x)
    m = maximum(x)
    return m + log(sum(exp.(x .- m)))
end

# log density of u = log(lambda) under P(c, d): the equal mixture of log W and
# -log W, W ~ Gamma(c, rate d).
llm_logprior(u, c, d) = log(0.5) + c * log(d) - loggamma(c) +
    llm_logaddexp(c * u - d * exp(u), -c * u - d * exp(-u))
# The log-gamma prior with the same parameters (log W alone): the negative
# controls.
llm_loggamma_prior(u, c, d) = c * log(d) - loggamma(c) + c * u - d * exp(u)

# A grid over u wide enough for P(c, d) and the likelihoods below.
llm_grid(c; step = 1.0e-3) = range(-(60 / c + 15), 60 / c + 15; step = step)

# log int exp(r u - s e^u) p(u) du by a Riemann sum on the grid.
llm_quad_marginal(r, s, c, d; prior = llm_logprior, grid = llm_grid(c)) =
    llm_logsumexp([r * u - s * exp(u) + prior(u, c, d) for u in grid]) + log(step(grid))

# Rows of the leaves of a reference tree.
function llm_leaf_rows(support, tree)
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

# Means and standard errors over chains of state frequencies, from `run(c)`
# returning the visited state indices of chain c.
function llm_chain_freqs(run, nstates, chains)
    freq = zeros(nstates, chains)
    for c in 1:chains
        states = run(c)
        for s in states
            freq[s, c] += 1 / length(states)
        end
    end
    return (vec(mean(freq; dims = 2)), vec(std(freq; dims = 2)) ./ sqrt(chains))
end

llm_progress(args...) =
    get(ENV, "BART_TEST_PROGRESS", "false") == "true" && println("  ", args...)

@testset "Log-linear multinomial BART (Murray 2021)" begin
    BART = BayesianAdditiveRegressionTrees

    @testset "log K_nu(x)" begin
        worst = 0.0
        for nu in (0.0, 0.3, 0.5, 1.0, 2.5, -4.2, 10.0, 30.3, 80.0),
                x in (1.0e-3, 0.1, 1.0, 5.0, 50.0, 500.0)

            reference = try
                besselkx(nu, x)
            catch
                NaN
            end
            (isfinite(reference) && reference > 0) || continue
            expected = log(reference) - x
            got = BART._llm_log_besselk(nu, x)
            worst = max(worst, abs(got - expected) / max(1.0, abs(expected)))
        end
        @test worst < 1.0e-12
        for x in (0.01, 0.7, 3.0, 40.0, 900.0)
            @test BART._llm_log_besselk(0.5, x) ≈ 0.5 * log(pi / (2x)) - x rtol = 1.0e-13
            @test BART._llm_log_besselk(1.5, x) ≈ 0.5 * log(pi / (2x)) - x + log1p(1 / x) rtol = 1.0e-13
        end
        # K_{nu+1}(x) = K_{nu-1}(x) + (2 nu / x) K_nu(x) (DLMF 10.29.1), at
        # orders where K overflows a Float64.
        for nu in (200.3, 1000.0, 5000.5), x in (0.5, 30.0, 3000.0)
            lhs = BART._llm_log_besselk(nu + 1, x)
            rhs = llm_logaddexp(
                BART._llm_log_besselk(nu - 1, x),
                log(2nu / x) + BART._llm_log_besselk(nu, x)
            )
            @test lhs ≈ rhs rtol = 1.0e-12
        end
        @test_throws ArgumentError BART._llm_log_besselk(1.0, 0.0)
    end

    @testset "the leaf prior and its calibration" begin
        for (a0, m) in ((3.5 / sqrt(2), 100), (3.5 / sqrt(2), 33), (1.5, 2), (1.5, 1), (0.2, 400))
            c, d = BART._llm_calibrate(a0, m)
            @test trigamma(c) ≈ a0^2 / m rtol = 1.0e-12
            @test d == exp(digamma(c))
            grid = llm_grid(c)
            w = exp.(llm_logprior.(grid, c, d)) .* step(grid)
            @test sum(w) ≈ 1 rtol = 1.0e-9
            @test abs(sum(w .* grid)) < 1.0e-9
            @test sum(w .* grid .^ 2) ≈ a0^2 / m rtol = 1.0e-8
        end
        # Proposition 4.2: c ≈ m / a0^2 + 1/2 and d ≈ m / a0^2. For the
        # multinomial default (m = 100, a0 = 3.5 / sqrt(2)) the supplement
        # states a relative error below 0.03%; the exact solution gives
        # 0.0303% for c and 0.0156% for d.
        c, d = BART._llm_calibrate(3.5 / sqrt(2), 100)
        v = (3.5 / sqrt(2))^2 / 100
        @test abs((1 / v + 0.5) / c - 1) < 3.1e-4
        @test abs((1 / v) / d - 1) < 2.0e-4
        @test_throws ArgumentError bart_loglinear_multinomial(ones(3, 1), [1, 2, 1]; a0 = -1.0)
    end

    @testset "integrated likelihood and conditional of a leaf" begin
        for (a0, m) in ((3.5 / sqrt(2), 100), (1.5, 2))
            c, d = BART._llm_calibrate(a0, m)
            for (r, s) in (
                    (0.0, 0.5), (1.0, 0.3), (5.0, 2.0), (40.0, 35.0), (3.0, 0.01),
                    (0.0, 10.0), (2.0, 7.0),
                )
                expected = llm_quad_marginal(r, s, c, d) - llm_quad_marginal(0.0, 0.0, c, d)
                @test BART._llm_leaf_log_marginal(r, s, c, d) ≈ expected atol = 1.0e-9
            end
            @test BART._llm_leaf_log_marginal(0.0, 0.0, c, d) == 0.0
        end
        # The conditional: draws of mu against the quadrature distribution
        # function and mean, and a control with the wrong prior.
        rng = StableRNG(21)
        N = 40_000
        for (a0, m, r, s) in (
                (1.5, 2, 2.0, 1.5), (1.5, 1, 0.0, 0.8), (3.5 / sqrt(2), 100, 4.0, 3.0),
                (1.5, 1, 9.0, 1.0),
            )
            c, d = BART._llm_calibrate(a0, m)
            draws = [BART._llm_draw_leaf(rng, r, s, c, d) for _ in 1:N]
            grid = llm_grid(c)
            logpost = [r * u - s * exp(u) + llm_logprior(u, c, d) for u in grid]
            w = exp.(logpost .- llm_logsumexp(logpost))
            mu = sum(w .* grid)
            sd = sqrt(sum(w .* (grid .- mu) .^ 2))
            @test abs(mean(draws) - mu) / (sd / sqrt(N)) < LLM_Z
            cdf = cumsum(w)
            for p in (0.1, 0.3, 0.5, 0.8, 0.95)
                q = grid[searchsortedfirst(cdf, p)]
                pq = cdf[searchsortedlast(grid, q)]
                @test abs(mean(draws .<= q) - pq) / sqrt(pq * (1 - pq) / N) < LLM_Z
            end
            # Negative control: the gamma (asymmetric) prior's conditional,
            # where c is small enough for the two priors to differ (for m =
            # 100 they nearly agree, as the paper's Figure 2 shows).
            c < 2 || continue
            wrong = [r * u - s * exp(u) + llm_loggamma_prior(u, c, d) for u in grid]
            ww = exp.(wrong .- llm_logsumexp(wrong))
            @test abs(mean(draws) - sum(ww .* grid)) / (sd / sqrt(N)) > LLM_Z
        end
    end

    @testset "data augmentation" begin
        # Equation (8): int_0^inf phi^(n - 1) / Gamma(n) prod_j f_j^y_j
        # exp(-phi f_j) dphi = prod_j f_j^y_j / (sum_j f_j)^n, the multinomial
        # probability without its coefficient.
        for (f, y) in (([0.3, 1.7, 0.9], [2, 0, 1]), ([2.0, 0.5], [1, 4]), ([1.0, 1.0, 1.0, 5.0], [0, 0, 0, 1]))
            n = sum(y)
            grid = range(-30, 10; step = 1.0e-4)    # log phi
            integrand = [
                (n - 1) * t + t - loggamma(n) + sum(y .* log.(f)) - exp(t) * sum(f)
                    for t in grid
            ]
            @test llm_logsumexp(integrand) + log(step(grid)) ≈
                sum(y .* log.(f)) - n * log(sum(f)) atol = 1.0e-9
        end
        # The package's latent draws: phi_i ~ Gamma(n_i, rate sum_j exp(eta_ij)).
        X = reshape(collect(1.0:3.0), 3, 1)
        counts = [1 0 0; 2 1 3; 0 4 0]
        fit = bart_loglinear_multinomial(X, counts; ntrees = 1, nsave = 1, nburn = 0, seed = 1)
        c, d = fit.leaf_shape, fit.leaf_rate
        st = BART._LLMState(
            fit.data, BART.TreePrior(), BART.MoveProposal(), Float64.(counts),
            1, c, d, StableRNG(23)
        )
        st.eta .= [0.2 -0.4 1.1; -1.0 0.0 0.3; 0.5 0.5 -2.0]
        N = 40_000
        draws = zeros(N, 3)
        for k in 1:N
            BART._llm_latents!(st)
            draws[k, :] = st.phi
        end
        for i in 1:3
            shape, rate = sum(counts[i, :]), sum(exp.(st.eta[i, :]))
            @test abs(mean(draws[:, i]) - shape / rate) / (sqrt(shape) / rate / sqrt(N)) < LLM_Z
            @test abs(var(draws[:, i]) - shape / rate^2) /
                (shape / rate^2 * sqrt((2 + 6 / shape) / N)) < LLM_Z
            # Negative control: the rate without the row's first category.
            wrong = sum(exp.(st.eta[i, 2:3]))
            @test abs(mean(draws[:, i]) - shape / wrong) / (sqrt(shape) / rate / sqrt(N)) > LLM_Z
        end
    end

    @testset "exact conditional posterior of one category's tree" begin
        # Given the latent phi, category 1 with one tree has the posterior
        # p(T) prod_leaves M(r, s) with r the leaf's count of category 1 and
        # s the sum of phi over its rows; enumerated over every tree of the
        # support, each M by quadrature. The chain runs only this update
        # (grow, prune, change and swap) with phi held fixed.
        X = [0.0 1.0; 1.0 0.0; 2.0 2.0; 3.0 1.0; 4.0 0.0]
        counts = [3 0; 0 2; 2 1; 0 1; 1 0]
        phi = [0.4, 1.3, 0.7, 2.0, 0.9]
        a0, m = 1.5, 1
        c, d = BART._llm_calibrate(a0, m)
        data = BARTData(X, ones(5))
        prior = BART.TreePrior(; alpha = 0.95, beta = 1.0, max_depth = 2)
        support = TreeReference.Support(
            Matrix{Float64}(X), deepcopy(data.cutpoints), 0.95, 1.0,
            2, 1, ones(2)
        )
        trees = TreeReference.enumerate_trees(support)
        cache = Dict{Vector{Int}, Tuple{Float64, Float64}}()
        function leaf_terms(rows)
            get!(cache, rows) do
                r, s = Float64(sum(counts[rows, 1])), sum(phi[rows])
                (
                    llm_quad_marginal(r, s, c, d; grid = llm_grid(c; step = 2.0e-3)),
                    llm_quad_marginal(
                        r, s, c, d; prior = llm_loggamma_prior,
                        grid = llm_grid(c; step = 2.0e-3)
                    ),
                )
            end
        end
        logpost = [
            log(p) + sum(first(leaf_terms(rows)) for rows in llm_leaf_rows(support, t))
                for (t, p) in trees
        ]
        exact = exp.(logpost .- llm_logsumexp(logpost))
        wrongpost = [
            log(p) + sum(last(leaf_terms(rows)) for rows in llm_leaf_rows(support, t))
                for (t, p) in trees
        ]
        wrong = exp.(wrongpost .- llm_logsumexp(wrongpost))
        @test count(>(0.02), exact) >= 4
        index = Dict(TreeReference.key(t) => i for (i, (t, _)) in enumerate(trees))
        proposal = BART.MoveProposal(;
            grow_weight = 0.25, prune_weight = 0.25,
            change_weight = 0.4, swap_weight = 0.1
        )
        swaps = Ref(0)
        got, se = llm_chain_freqs(length(trees), 24) do chain
            st = BART._LLMState(
                data, prior, proposal, Float64.(counts), 1, c, d,
                StableRNG(3100 + chain)
            )
            st.phi .= phi
            visited = Int[]
            for k in 1:8_500
                BART._llm_update_tree!(st, 1, 1)
                k > 500 && push!(visited, index[tree_key(st.trees[1][1].tree)])
            end
            swaps[] += st.moves[8]
            visited
        end
        z = abs.(got .- exact) ./ max.(se, 1.0e-12)
        @test maximum(z[exact .> 1.0e-3]) < LLM_Z
        @test all(got[exact .<= 1.0e-3] .< 5.0e-3)
        @test maximum(se) < 0.01
        @test swaps[] > 0       # swaps were accepted, so they were exercised
        llm_progress(
            "log-linear multinomial, conditional tree posterior: worst |z| = ",
            round(maximum(z[exact .> 1.0e-3]); digits = 2), ", largest se = ",
            round(maximum(se); digits = 4)
        )
        # Negative control: the posterior under the log-gamma leaf prior.
        @test maximum(abs.(got .- wrong) ./ max.(se, 1.0e-12)) > LLM_Z
    end

    @testset "exact joint posterior of a two-category model" begin
        # Two rows, two categories, one tree per category of depth at most 1:
        # each tree is the root (R) or the split (S). The posterior of the
        # four structures integrates the leaves against P(c, d) on a grid in
        # u = log(lambda); the likelihood of row i is the multinomial
        # probability without its coefficient, a^y1 b^y2 / (a + b)^n.
        X = reshape([0.0, 1.0], 2, 1)
        Y = [3 1; 0 4]
        alpha, a0 = 0.5, 1.5
        c, d = BART._llm_calibrate(a0, 1)
        function exact_posterior(prior)
            grid = range(-(50 / c + 10), 50 / c + 10; step = 0.04)
            lw = [prior(u, c, d) + log(step(grid)) for u in grid]
            G = length(grid)
            lrow = [
                [
                    Y[i, 1] * grid[p] + Y[i, 2] * grid[q] -
                        sum(Y[i, :]) * llm_logaddexp(grid[p], grid[q]) for p in 1:G, q in 1:G
                ]
                    for i in 1:2
            ]
            pair(L) = llm_logsumexp(vec(L .+ lw .+ lw'))
            rr = pair(lrow[1] .+ lrow[2])
            ss = pair(lrow[1]) + pair(lrow[2])
            # Category 1 split, category 2 root: a per row, b shared.
            inner1 = [llm_logsumexp(lrow[i][:, q] .+ lw) for i in 1:2, q in 1:G]
            sr = llm_logsumexp(vec(sum(inner1; dims = 1)) .+ lw)
            inner2 = [llm_logsumexp(lrow[i][p, :] .+ lw) for i in 1:2, p in 1:G]
            rs = llm_logsumexp(vec(sum(inner2; dims = 1)) .+ lw)
            # States: 1 = (R, R), 2 = (S, R), 3 = (R, S), 4 = (S, S).
            l = [
                2log(1 - alpha) + rr, log(alpha * (1 - alpha)) + sr,
                log(alpha * (1 - alpha)) + rs, 2log(alpha) + ss,
            ]
            return exp.(l .- llm_logsumexp(l))
        end
        exact = exact_posterior(llm_logprior)
        wrong = exact_posterior(llm_loggamma_prior)
        @test minimum(exact) > 0.03
        got, se = llm_chain_freqs(4, 24) do chain
            fit = bart_loglinear_multinomial(
                X, Y; ntrees = 1, max_depth = 1, alpha = alpha,
                a0 = a0, nsave = 8_000, nburn = 300, seed = 4100 + chain
            )
            [
                1 + (fit.trees[k][1][1].nleaves > 1) + 2 * (fit.trees[k][2][1].nleaves > 1)
                    for k in 1:fit.nsave
            ]
        end
        z = abs.(got .- exact) ./ se
        @test maximum(z) < LLM_Z
        @test maximum(se) < 0.01
        llm_progress(
            "log-linear multinomial, joint posterior: worst |z| = ",
            round(maximum(z); digits = 2), ", largest se = ", round(maximum(se); digits = 4)
        )
        # Negative control: the posterior under the log-gamma leaf prior.
        @test maximum(abs.(got .- wrong) ./ se) > LLM_Z
    end

    @testset "prior draws against the sampler (Geweke)" begin
        # Successive conditionals: draw y | f (one observation per row), then
        # one sweep given y. The chain's stationary marginal of the trees and
        # leaves is the prior, whose moments are known: log f_j(x) has mean 0
        # and variance a0^2 (ntrees leaves, each of variance a0^2 / ntrees); a
        # leaf's mu has third moment 0 (the log-gamma prior's would be
        # polygamma(2, c)); the tree sizes follow the enumerated tree prior.
        X = [0.0 1.0; 1.0 0.0; 2.0 2.0; 3.0 1.0; 4.0 0.0]
        n, K, m, a0 = 5, 3, 2, 1.5
        c, d = BART._llm_calibrate(a0, m)
        data = BARTData(X, ones(n))
        prior = BART.TreePrior(; alpha = 0.95, beta = 1.0, max_depth = 2)
        support = TreeReference.Support(
            Matrix{Float64}(X), deepcopy(data.cutpoints), 0.95, 1.0,
            2, 1, ones(2)
        )
        trees = TreeReference.enumerate_trees(support)
        leaves_of(t) = t === nothing ? 1 : leaves_of(t[3]) + leaves_of(t[4])
        prior_leaves = sum(p * leaves_of(t) for (t, p) in trees)
        prior_root = sum(p for (t, p) in trees if t === nothing)
        chains = 30
        stats = zeros(chains, 5)
        for chain in 1:chains
            rng = StableRNG(5100 + chain)
            st = BART._LLMState(
                data, prior, BART.MoveProposal(;
                    grow_weight = 0.25,
                    prune_weight = 0.25, change_weight = 0.4, swap_weight = 0.1
                ),
                [ones(n) zeros(n, K - 1)], m, c, d, rng
            )
            # Start from a prior draw of the leaves (the trees start at the root).
            for j in 1:K, h in 1:m
                st.trees[j][h].tree.value[1] = BART._llm_rand_prior_leaf(rng, c, d)
                BART._llm_apply!(st, j, h, 1.0)
            end
            total = zeros(5)
            kept = 0
            for k in 1:3_500
                for i in 1:n
                    p = exp.(st.eta[i, :] .- maximum(st.eta[i, :]))
                    u = rand(rng) * sum(p)
                    j = findfirst(>(u), cumsum(p))
                    st.counts[i, :] .= 0.0
                    st.counts[i, j] = 1.0
                end
                BART._llm_sweep!(st)
                k > 500 || continue
                tree = st.trees[1][1].tree
                mu = tree.value[leaf_node(tree, data.bins, 1)]
                total .+= (
                    st.eta[1, 1], st.eta[1, 1]^2, mu^3, tree.nleaves == 1,
                    st.trees[2][1].tree.nleaves,
                )
                kept += 1
            end
            stats[chain, :] = total ./ kept
        end
        got = vec(mean(stats; dims = 1))
        se = vec(std(stats; dims = 1)) ./ sqrt(chains)
        expected = [0.0, a0^2, 0.0, prior_root, prior_leaves]
        z = abs.(got .- expected) ./ se
        @test maximum(z) < LLM_Z
        @test se[1] < 0.06 && se[2] < 0.15 && se[3] < 0.15 && se[4] < 0.02 && se[5] < 0.06
        llm_progress(
            "log-linear multinomial, Geweke: |z| = ", round.(z; digits = 2),
            ", se = ", round.(se; digits = 4)
        )
        # Negative control: the log-gamma prior's third moment of a leaf.
        @test abs(got[3] - polygamma(2, c)) / se[3] > LLM_Z
    end

    @testset "recovery of class probabilities" begin
        rng = StableRNG(31)
        n = 300
        X = rand(rng, n, 2)
        truth(x) = (
            e = exp.([2.5 * (x[1] - 0.5), -2.5 * (x[1] - 0.5), 2.0 * (x[2] - 0.5)]);
            e ./ sum(e)
        )
        P = reduce(vcat, (truth(X[i, :])' for i in 1:n))
        y = [findfirst(>(rand(rng)), cumsum(P[i, :])) for i in 1:n]
        fit = bart_loglinear_multinomial(X, y; ntrees = 20, nsave = 300, nburn = 300, seed = 7)
        Xtest = rand(rng, 200, 2)
        Ptest = reduce(vcat, (truth(Xtest[i, :])' for i in 1:200))
        phat = predict(fit, Xtest)
        @test all(sum(phat; dims = 2) .≈ 1)
        error = mean(abs.(phat .- Ptest))
        @test error < 0.08
        # A model that ignores the predictors does worse.
        @test mean(abs.(ones(200) * (vec(mean(P; dims = 1)))' .- Ptest)) > error
        llm_progress(
            "log-linear multinomial, recovery: mean absolute error = ",
            round(error; digits = 4)
        )
    end

    @testset "interface" begin
        X = reshape(collect(0.01:0.02:0.99), 50, 1)
        labels = [x < 0.4 ? :low : x < 0.7 ? :mid : :high for x in vec(X)]
        kw = (ntrees = 4, nsave = 12, nburn = 10)
        fit = bart_loglinear_multinomial(X, labels; kw..., seed = 11)
        @test fit.categories == [:high, :low, :mid]
        @test sprint(show, fit) == "LogLinearMultinomialFit(12 draws, 4 trees per category, " *
            "3 categories)"
        @test length(fit.trees) == 12 && all(length.(fit.trees) .== 3)
        @test all(length(f[j]) == 4 for f in fit.trees for j in 1:3)
        # Deterministic given the seed; the one-hot count matrix is the same data.
        again = bart_loglinear_multinomial(X, labels; kw..., seed = 11)
        @test [tree_key.(t) for f in again.trees for t in f] ==
            [tree_key.(t) for f in fit.trees for t in f]
        @test predict(again, X) == predict(fit, X)
        onehot = [Int(l == k) for l in labels, k in fit.categories]
        counted = bart_loglinear_multinomial(
            X, onehot; categories = fit.categories, kw...,
            seed = 11
        )
        @test predict(counted, X) == predict(fit, X)
        # Chain c of a run with several chains is the one-chain run of its
        # stream, whatever the number of threads.
        two = bart_loglinear_multinomial(X, labels; kw..., nchains = 2, seed = 11)
        @test predict(two, X; draws = true)[:, 1, :, :] == predict(fit, X; draws = true)[:, 1, :, :]
        @test size(predict(two, X; draws = true)) == (12, 2, 50, 3)
        unseeded = bart_loglinear_multinomial(X, labels; kw..., rng = StableRNG(3))
        @test unseeded.seed === nothing
        # Reading the fit.
        p = predict(fit, X[1:3, :])
        @test size(p) == (3, 3) && all(sum(p; dims = 2) .≈ 1)
        s = class_probabilities(fit, X[1:3, :]; level = 0.9)
        @test s.probability ≈ p
        @test all(s.lower .<= s.probability .<= s.upper)
        @test fitted(fit) ≈ predict(fit, X)
        ci = credible_interval(fit, X[1:3, :])
        @test size(ci.lower) == (3, 3) && all(ci.lower .<= ci.upper)
        outcomes = posterior_predictive(fit, X[1:3, :]; rng = StableRNG(4))
        @test size(outcomes) == (12, 1, 3) && all(in(fit.categories), outcomes)
        # Split counts, inclusion, acceptance, diagnostics, partial dependence.
        counts = varcount(two)
        @test size(counts) == (12, 2, 1)
        @test counts[3, 2, 1] == sum(
            length(collect(internal_nodes(t)))
                for f in two.trees[12 + 3] for t in f
        )
        inclusion = variable_inclusion(two)
        @test inclusion.names == ["x1"] && size(inclusion.counts) == (12, 2, 1)
        rates = acceptance_rates(fit)
        @test keys(rates) == (:grow, :prune, :change, :swap, :overall)
        @test sum(fit.acceptance) > 0
        @test fit.acceptance.grow_proposed + fit.acceptance.prune_proposed +
            fit.acceptance.change_proposed + fit.acceptance.swap_proposed <= 3 * 4 * 22
        diagnostics = convergence_diagnostics(two)
        @test diagnostics.parameters == ["mean_f[1]", "mean_f[2]", "mean_f[3]"]
        @test isequal(diagnostics.acceptance, acceptance_rates(two))
        chains = MCMCChains.Chains(two)
        @test size(chains) == (12, 3, 2)
        pd = partial_dependence(fit, 1; ngrid = 5)
        @test size(pd.mean) == (5, 3)
        # Saving: predictions of the loaded fit are bit-identical.
        for format in (:binary, :json)
            io = IOBuffer()
            save_fit(io, two; format = format)
            loaded = load_fit(seekstart(io))
            @test loaded isa LogLinearMultinomialFit
            @test predict(loaded, X; draws = true) == predict(two, X; draws = true)
            @test loaded.categories == two.categories && loaded.acceptance == two.acceptance
        end
        document = BART._fit_document(fit)
        @test document["version"] == 16
        document["version"] = 10
        message = try
            BART._fit_from_document(document)
            ""
        catch err
            sprint(showerror, err)
        end
        @test occursin(
            "record of version 10 holds a LogLinearMultinomialFit, added in version 11",
            message
        )
    end

    @testset "refusals" begin
        X = reshape(collect(1.0:6.0), 6, 1)
        y = [1, 2, 1, 2, 2, 1]
        kw = (ntrees = 2, nsave = 2, nburn = 0, seed = 1)
        message(f) = try
            f()
            ""
        catch err
            sprint(showerror, err)
        end
        @test occursin(
            "weights", message(
                () -> bart_loglinear_multinomial(
                    X, y; kw...,
                    weights = ones(6)
                )
            )
        )
        @test_throws ArgumentError bart_loglinear_multinomial(X, y; kw..., weights = ones(6))
        @test occursin(
            "at least two categories",
            message(() -> bart_loglinear_multinomial(X, ones(Int, 6); kw...))
        )
        @test occursin(
            "categories is a keyword of the count-matrix form",
            message(() -> bart_loglinear_multinomial(X, y; kw..., categories = [1, 2]))
        )
        @test occursin(
            "missing", message(
                () -> bart_loglinear_multinomial(
                    X,
                    [1, 2, missing, 2, 1, 1]; kw...
                )
            )
        )
        counts = [1 0; 0 1; 2 1; 0 1; 1 1; 1 0]
        @test occursin(
            "nonnegative integers", message(
                () -> bart_loglinear_multinomial(
                    X,
                    Float64.(counts) .+ 0.5; kw...
                )
            )
        )
        @test occursin(
            "nonnegative integers", message(
                () -> bart_loglinear_multinomial(
                    X,
                    -counts; kw...
                )
            )
        )
        zero_row = copy(counts)
        zero_row[3, :] .= 0
        @test occursin(
            "all-zero counts at row 3",
            message(() -> bart_loglinear_multinomial(X, zero_row; kw...))
        )
        @test occursin(
            "at least two categories (columns)",
            message(() -> bart_loglinear_multinomial(X, counts[:, 1:1]; kw...))
        )
        @test occursin(
            "categories must name the 2 columns",
            message(() -> bart_loglinear_multinomial(X, counts; kw..., categories = [:a]))
        )
        @test_throws DimensionMismatch bart_loglinear_multinomial(X[1:5, :], y; kw...)
        @test_throws ArgumentError bart_loglinear_multinomial(X, y; kw..., ntrees = 0)
        @test_throws ArgumentError bart_loglinear_multinomial(X, y; kw..., grow_weight = 0.0)
        @test_throws MethodError bart_loglinear_multinomial(X, y; kw..., ngfr = 2)
    end
end
