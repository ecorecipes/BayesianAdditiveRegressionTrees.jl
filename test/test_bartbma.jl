# M9, BART-BMA (src/bartbma.jl), an approximate method: unit tests of each
# deterministic component against references written here.
#
# - the model score: the log marginal likelihood differs from the exact
#   multivariate t density of y* (dense n x n algebra) by a constant common
#   to all models; the tree prior by hand;
# - changepoints: the exact minimiser of the penalised cost, against a brute
#   force over all segmentations of short sequences;
# - candidate rules: screening, ranking, the percentage and its rounding, the
#   grid;
# - Occam's window and the model weights;
# - the search with one tree and one split against an enumeration of all
#   one-split models; every retained model's score recomputed;
# - point prediction and the exact mixture-of-t interval against dense
#   algebra and a direct quantile of one t distribution;
# - backlog gap 20 (specification addendum 1): the calibration of lambda
#   against closed forms of the non-central chi-squared distribution; the
#   spike-and-tree prior summed over its whole space; the search options;
#   probit; the exact credible interval and treatment effects against dense
#   algebra; the post-hoc Gibbs sampler's stationary law (Student t, Monte
#   Carlo standard errors) and pooling; fit format 8.

using LinearAlgebra: det, I, diag
import SpecialFunctions

@testset "M9: BART-BMA (approximate)" begin
    BART = BayesianAdditiveRegressionTrees

    # The exact log density of y* ~ multivariate t with nu degrees of freedom
    # and scale matrix lambda (I + W W' / a).
    function bma_ref_logdensity(W, y, a, nu, lambda)
        n = length(y)
        S = lambda * (Matrix(1.0I, n, n) + W * W' / a)
        return SpecialFunctions.loggamma((n + nu) / 2) - SpecialFunctions.loggamma(nu / 2) -
            n / 2 * log(nu * pi) - log(det(S)) / 2 -
            (n + nu) / 2 * log1p(y' * (S \ y) / nu)
    end
    function bma_incidence(trees)
        cols = Matrix{Float64}[]
        for t in trees
            leaves = BART._bma_leaves(t)
            push!(cols, Float64[t.leaf[i] == v for i in eachindex(t.leaf), v in leaves])
        end
        return reduce(hcat, cols)
    end

    X = [0.1 5.0; 0.4 3.0; 0.2 1.0; 0.9 4.0; 0.7 2.0; 0.5 6.0; 0.3 7.0; 0.8 0.5]
    y = [0.3, -0.1, 0.2, -0.4, -0.2, 0.1, 0.5, -0.5]
    n = length(y)
    h = BART._BMAHyper(3.0, 3.0, 0.05, 0.95, 2.0)

    @testset "score: marginal likelihood and tree prior" begin
        s = BART._bma_stump(n)
        t1 = BART._bma_grow(s, 1, 1, 0.45, X)
        t2 = BART._bma_grow(t1, t1.left[1], 2, 3.0, X)
        t3 = BART._bma_grow(s, 1, 2, 2.5, X)
        models = [[s], [t1], [t2], [t1, t3], [t2, t3, s]]
        diffs = [
            bma_ref_logdensity(bma_incidence(m), y, h.a, h.nu, h.lambda) -
                BART._bma_loglik(m, y, h) for m in models
        ]
        @test all(d -> isapprox(d, diffs[1]; atol = 1.0e-11), diffs)
        # Tree prior by hand: a stump, and a tree with splits at depths 0 and 1.
        p(d) = 0.95 * (1 + d)^-2.0
        @test BART._bma_tree_logprior(s, 0.95, 2.0) ≈ log(1 - p(0))
        @test BART._bma_tree_logprior(t2, 0.95, 2.0) ≈
            log(p(0)) + log(p(1)) + 2 * log(1 - p(2)) + log(1 - p(1))
        @test BART._bma_bic([t1, t3], y, h) ≈
            -2 * (
            BART._bma_loglik([t1, t3], y, h) + BART._bma_tree_logprior(t1, 0.95, 2.0) +
                BART._bma_tree_logprior(t3, 0.95, 2.0)
        )
        # Fitted values: the posterior mean W M^-1 W'y.
        W = bma_incidence([t1, t3])
        @test BART._bma_fitted([t1, t3], y, h.a) ≈ W * ((W' * W + h.a * I) \ (W' * y))
    end

    @testset "changepoints: exact penalised minimum" begin
        cost(z) = (
            m = length(z); v = max(sum(abs2, z .- sum(z) / m) / m, 1.0e-11);
            m * (log(2pi) + log(v) + 1)
        )
        function brute(z, pen)
            local n = length(z)
            best, arg = Inf, Int[]
            for mask in 0:(2^(n - 1) - 1)
                cps = [t for t in 1:(n - 1) if (mask >> (t - 1)) & 1 == 1]
                ends = vcat(0, cps, n)
                any(diff(ends) .< 2) && continue
                c = sum(cost(z[(ends[k] + 1):ends[k + 1]]) for k in 1:(length(ends) - 1)) +
                    pen * length(cps)
                c < best - 1.0e-12 && ((best, arg) = (c, cps))
            end
            return arg
        end
        rng = Xoshiro(3)
        for trial in 1:30
            m = rand(rng, 4:11)
            z = vcat(randn(rng, m ÷ 2), 3 .+ 0.3 .* randn(rng, m - m ÷ 2))
            for pen in (0.0, 2.0, 12.0)
                @test BART._bma_changepoints(z, pen) == brute(z, pen)
            end
        end
        @test BART._bma_changepoints([1.0, 2.0, 3.0], 1.0) == Int[]
    end

    @testset "candidate rules: screening, ranking, percentage, grid" begin
        # A step in the residuals at x1 = 0.45.
        r = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0] .+ 0.01 .* (1:8)
        rules = BART._bma_candidate_rules(
            X, r; rules = :grid, penalty = 12.0, gridsize = 5,
            percent = 100.0
        )
        # Grid values of each predictor: min + h (max - min) / 4, h = 1, 2, 3,
        # kept when more than two rows fall on each side.
        for (v, s) in rules
            col = X[:, v]
            lo, hi = extrema(col)
            @test any(k -> isapprox(s, lo + k * (hi - lo) / 4; atol = 1.0e-15), 1:3)
            @test count(<=(s), col) > 2 && count(>(s), col) > 2
        end
        rss(v, s) = (
            L = X[:, v] .<= s; sum(abs2, r[L] .- sum(r[L]) / count(L)) +
                sum(abs2, r[.!L] .- sum(r[.!L]) / count(.!L))
        )
        scores = [rss(v, s) for (v, s) in rules]
        @test issorted(scores)
        all_rules = rules
        # Percentages: round(N * percent / 100), all when that is zero.
        N = length(all_rules)
        for pct in (0.0, 1.0, 20.0, 50.0, 100.0)
            kept = BART._bma_candidate_rules(
                X, r; rules = :grid, penalty = 12.0,
                gridsize = 5, percent = pct
            )
            k = round(Int, N * pct / 100)
            @test kept == all_rules[1:(k == 0 ? N : k)]
        end
        # PELT rules are changepoint values of the ordered predictor.
        pelt = BART._bma_candidate_rules(
            X, r; rules = :pelt, penalty = 0.0, gridsize = 10,
            percent = 100.0
        )
        for (v, s) in pelt
            @test s in X[:, v]
        end
        @test_throws ArgumentError BART._bma_candidate_rules(
            X[1:5, :], r[1:5]; rules = :grid,
            penalty = 12.0, gridsize = 4, percent = 100.0
        )
        # After round 1 an empty list means no split extension, not an error.
        @test isempty(
            BART._bma_candidate_rules(
                X[1:5, :], r[1:5]; rules = :grid,
                penalty = 12.0, gridsize = 4, percent = 100.0, allow_empty = true
            )
        )
    end

    @testset "Occam's window and weights" begin
        s = BART._bma_stump(n)
        models = [BART._BMAModel([s], b) for b in (10.0, 3.0, 9.0, 3.5, 12.0, 4.0)]
        kept = BART._bma_window!(copy(models), 3.0, log(1000), 100)
        @test [m.bic for m in kept] == [3.0, 3.5, 4.0, 9.0]          # 3 + log 1000 = 9.9
        @test [m.bic for m in BART._bma_window!(copy(models), 3.0, log(1000), 2)] == [3.0, 3.5]
        fit = bart_bma(X, y; ntrees = 2, rules = :grid, gridsize = 6)
        w = exp.(-fit.bic ./ 2)
        @test fit.weights ≈ w ./ sum(w)
        @test all(fit.bic .<= minimum(fit.bic) + log(1000))
    end

    @testset "search: one tree, one split, against enumeration" begin
        rng = Xoshiro(11)
        Xs = rand(rng, 30, 3)
        ys = Float64.(Xs[:, 1] .> 0.5) .+ 0.2 .* randn(rng, 30)
        fit = bart_bma(
            Xs, ys; ntrees = 1, max_splits = 1, rules = :grid, gridsize = 8,
            percent_rules = 100
        )
        ystar = (ys .- minimum(ys)) ./ (maximum(ys) - minimum(ys)) .- 0.5
        hh = BART._BMAHyper(fit.a, fit.nu, fit.lambda, fit.alpha, fit.beta)
        stump = BART._bma_stump(30)
        rules = BART._bma_candidate_rules(
            Xs, ystar; rules = :grid, penalty = 12.0,
            gridsize = 8, percent = 100.0
        )
        cands = [[stump]]
        for (v, s) in rules
            nl = count(<=(s), Xs[:, v])
            (nl > 2 && 30 - nl > 2) && push!(cands, [BART._bma_grow(stump, 1, v, s, Xs)])
        end
        bics = [BART._bma_bic(m, ystar, hh) for m in cands]
        keep = bics .<= minimum(bics) + log(1000)
        # Models with the same partition are the same model once.
        bykey = Dict(BART._bma_model_key(m) => b for (m, b) in zip(cands[keep], bics[keep]))
        @test length(fit.bic) == length(bykey)
        @test sort(fit.bic) ≈ sort(collect(values(bykey)))
        @test minimum(fit.bic) ≈ minimum(bics)
        for (k, trees) in enumerate(fit.models)
            @test fit.bic[k] ≈ BART._bma_bic(trees, ystar, hh)
        end
        # A deeper search keeps only models within the window of its best.
        deep = bart_bma(Xs, ys; ntrees = 3, max_splits = 3, rules = :grid)
        @test deep.rounds == 3
        @test all(deep.bic .<= minimum(deep.bic) + log(1000))
        @test length(unique(BART._bma_model_key(m) for m in deep.models)) == length(deep.models)
    end

    @testset "prediction and exact intervals" begin
        fit = bart_bma(X, y; ntrees = 2, rules = :grid, gridsize = 6)
        ystar = (y .- minimum(y)) ./ (maximum(y) - minimum(y)) .- 0.5
        Xn = [0.15 2.0; 0.85 6.5]
        manual = zeros(2)
        for (k, trees) in enumerate(fit.models)
            W = bma_incidence(trees)
            coef = (W' * W + fit.a * I) \ (W' * ystar)
            for i in 1:2
                w = Float64[]
                for t in trees, v in BART._bma_leaves(t)
                    push!(w, BART._bma_route(t, Xn[i, :]) == v)
                end
                manual[i] += fit.weights[k] * (w' * coef)
            end
        end
        @test predict(fit, Xn) ≈ (manual .+ 0.5) .* fit.y_range .+ fit.y_min
        # One model: the interval is the t quantile.
        single = bart_bma(X, y; ntrees = 1, rules = :grid, gridsize = 6, max_models = 1)
        @test length(single.bic) == 1
        loc, s2 = BART._bma_row_predictive(single, Xn[1, :])
        df = single.n + single.nu
        ci = predictive_interval(single, Xn[1:1, :]; level = 0.9)
        zq = (ci.upper[1] - single.y_min) / single.y_range - 0.5
        @test isapprox(BART._student_t_cdf((zq - loc[1]) / sqrt(s2[1]), df), 0.95; atol = 1.0e-4)
        @test isapprox(
            ci.median[1], (loc[1] + 0.5) * single.y_range + single.y_min;
            atol = 1.0e-4 * single.y_range
        )
        # The t distribution function against a numerical integral.
        tdens(x, d) = exp(SpecialFunctions.loggamma((d + 1) / 2) - SpecialFunctions.loggamma(d / 2)) /
            sqrt(d * pi) * (1 + x^2 / d)^(-(d + 1) / 2)
        grid = range(-60, 1.3; length = 200001)
        @test isapprox(
            BART._student_t_cdf(1.3, 4.0),
            step(grid) * (sum(tdens.(grid, 4.0)) - (tdens(-60, 4.0) + tdens(1.3, 4.0)) / 2);
            atol = 1.0e-6
        )
        @test BART._student_t_cdf(0.0, 7.0) ≈ 0.5
        # Variable importance.
        vi = variable_inclusion(fit)
        @test sum(vi.pooled_proportion) ≈ 1
        @test all(0 .<= vi.inclusion_probability .<= 1 + 1.0e-12)
        @test occursin("approximate", sprint(show, fit))
        # Errors.
        @test_throws ArgumentError bart_bma([1.0 missing; 2.0 3.0], [1.0, 2.0])
        @test_throws ArgumentError bart_bma(X, fill(1.0, n))
        @test_throws ArgumentError bart_bma(X, y; rules = :quantile)
        @test_throws ArgumentError bart_bma(X, y; percent_rules = 120)
        @test_throws ArgumentError predict(fit, [1.0 2.0 3.0])
    end

    # ─── Backlog gap 20 (specification addendum 1) ─────────────────────────

    @testset "calibration of lambda: non-central chi-squared, ncp 1" begin
        # nu = 1: X = (Z + 1)^2, P(X <= x) = Phi(sqrt x - 1) - Phi(-sqrt x - 1).
        Phi(x) = BART._normal_cdf(x)
        for x in (0.05, 0.7, 2.0, 6.5, 15.0)
            lower, upper = BART._bma_nchisq_tails(x, 1.0, 1.0)
            @test isapprox(lower, Phi(sqrt(x) - 1) - Phi(-sqrt(x) - 1); atol = 1.0e-14)
            @test isapprox(lower + upper, 1; atol = 1.0e-14)
        end
        # nu = 3: X = (Z + 1)^2 + chi^2_2, P(chi^2_2 <= t) = 1 - exp(-t / 2);
        # P(X <= x) = integral of phi(z) (1 - exp(-(x - (z + 1)^2) / 2)) over
        # (z + 1)^2 < x, by the trapezoidal rule.
        function cdf3(x)
            lo, hi = -sqrt(x) - 1, sqrt(x) - 1
            zs = range(lo, hi; length = 200_001)
            g(z) = exp(-z^2 / 2) / sqrt(2pi) * (1 - exp(-(x - (z + 1)^2) / 2))
            v = g.(zs)
            return step(zs) * (sum(v) - (v[1] + v[end]) / 2)
        end
        for x in (0.5, 3.0, 8.0)
            @test isapprox(BART._bma_nchisq_tails(x, 3.0, 1.0)[1], cdf3(x); atol = 1.0e-9)
        end
        # The quantile inverts the distribution function, and the values and
        # implied prior probabilities of the addendum's table hold.
        table = [
            (0.75, 3.0, 5.495, 0.139), (0.9, 3.0, 8.237, 0.041),
            (0.99, 3.0, 14.561, 0.002), (0.9, 10.0, 17.561, 0.063),
        ]
        for (q, nu, value, prior) in table
            x = BART._bma_nchisq_quantile(q, nu, 1.0)
            lower, upper = BART._bma_nchisq_tails(x, nu, 1.0)
            @test isapprox(lower, q; atol = 1.0e-14) && isapprox(upper, 1 - q; atol = 1.0e-14)
            @test round(x; digits = 3) == value
            # P(sigma < sigma_hat) = P(chi^2_nu > q) for nu lambda / sigma^2 ~ chi^2_nu.
            @test round(BART._chisq_tails(nu, x)[2]; digits = 3) == prior
        end
        # bart_bma: lambda = sd(y*)^2 q / nu; :central is calibrate_lambda.
        fit = bart_bma(X, y; ntrees = 1, rules = :grid, gridsize = 6)
        ystar = (y .- minimum(y)) ./ (maximum(y) - minimum(y)) .- 0.5
        s = sqrt(sum(abs2, ystar .- sum(ystar) / n) / (n - 1))
        @test fit.sigma_hat ≈ s
        @test fit.lambda ≈ s^2 * BART._bma_nchisq_quantile(0.9, 3.0, 1.0) / 3
        @test fit.calibration === :noncentral
        central = bart_bma(
            X, y; ntrees = 1, rules = :grid, gridsize = 6,
            calibration = :central, calibration_q = 0.8, nu = 5
        )
        @test central.lambda ≈ calibrate_lambda(s, 5.0, 0.8)
        @test central.calibration === :central
        # At the defaults lambda is about 14 times the central calibration.
        @test 14 < fit.lambda / calibrate_lambda(s, 3.0, 0.9) < 14.2
        @test_throws ArgumentError bart_bma(X, y; calibration = :quantile)
    end

    @testset "spike-and-tree prior: a proper prior" begin
        # Stirling numbers of the second kind against the explicit sum.
        S(m, q) = sum((-1)^j * binomial(q, j) * (q - j)^m for j in 0:q) / factorial(q)
        for m in 0:8, q in 0:m
            if S(m, q) > 0
                @test BART._bma_log_stirling2(m, q) ≈ log(S(m, q))
            else
                @test BART._bma_log_stirling2(m, q) == -Inf
            end
        end
        # Trees with k leaves and q distinct split variables on n rows: a chain
        # of k - 1 splits, split j on variable 1 + (j - 1) mod q.
        n6, p3 = 6, 3
        Xc = Float64[i for i in 1:n6, _ in 1:p3]
        function chain_tree(k, q)
            t = BART._bma_stump(n6)
            leaf = Int32(1)
            for j in 1:(k - 1)
                t = BART._bma_grow(t, leaf, 1 + (j - 1) % q, Float64(j), Xc)
                leaf = t.right[leaf]
            end
            return t
        end
        logN(k, q) = q == 0 ? 0.0 :
            log(factorial(n6 - 1)) + log(S(k - 1, q)) + log(factorial(q)) -
            log(factorial(n6 - k))
        for spike in (
                (hyperprior = :beta, p = 0.5, a = 1.0, b = 3.0, poisson = 10.0),
                (hyperprior = :beta, p = 0.5, a = 2.0, b = 5.0, poisson = 4.0),
                (hyperprior = :fixed, p = 0.2, a = 1.0, b = 3.0, poisson = 4.0),
            )
            # Summing p(T) over the variable sets (binomial(p, q) of each size),
            # the leaf counts (q < k <= n, or k = 1 for q = 0) and the
            # constructions gives one.
            total = 0.0
            for q in 0:p3, k in (q + 1):n6
                (q == 0) != (k == 1) && continue    # a stump has no variable
                t = chain_tree(k, q)
                @test count(==(0), t.left) == k
                total += binomial(p3, q) * exp(
                    BART._bma_spike_logprior(t, spike, n6, p3) +
                        logN(k, q)
                )
            end
            @test isapprox(total, 1; atol = 1.0e-12)
        end
        # By hand for one tree: k = 3, q = 2, beta-binomial (a, b) = (1, 3).
        t = chain_tree(3, 2)
        spike = (hyperprior = :beta, p = 0.5, a = 1.0, b = 3.0, poisson = 10.0)
        lam = 10.0
        D = sum(exp(-lam) * lam^k / factorial(k) for k in 3:n6)
        hand = log(SpecialFunctions.beta(2 + 1.0, 1 + 3.0) / SpecialFunctions.beta(1.0, 3.0)) +
            log(exp(-lam) * lam^3 / factorial(3) / D) - logN(3, 2)
        @test BART._bma_spike_logprior(t, spike, n6, p3) ≈ hand
        # A spike-and-tree fit scores with this prior; keywords are checked.
        sp = bart_bma(
            X, y; ntrees = 2, rules = :grid, gridsize = 6,
            tree_prior = :spike_and_tree, spike_hyperprior = :fixed, spike_p = 0.3
        )
        ystar = (y .- minimum(y)) ./ (maximum(y) - minimum(y)) .- 0.5
        hs = BART._BMAHyper(sp.a, sp.nu, sp.lambda, NaN, NaN, :spike_and_tree, sp.spike, n, 2)
        for (k, trees) in enumerate(sp.models)
            @test sp.bic[k] ≈ -2 * (
                BART._bma_loglik(trees, ystar, hs) +
                    sum(tr -> BART._bma_spike_logprior(tr, sp.spike, n, 2), trees)
            )
        end
        @test sp.tree_prior === :spike_and_tree && sp.spike.p == 0.3
        @test_throws ArgumentError bart_bma(X, y; spike_p = 0.3)
        @test_throws ArgumentError bart_bma(X, y; tree_prior = :spike_and_tree, alpha = 0.9)
        @test_throws ArgumentError bart_bma(X, y; tree_prior = :spike_and_tree, spike_p = 0.3)
        @test_throws ArgumentError bart_bma(
            X, y; tree_prior = :spike_and_tree,
            spike_hyperprior = :fixed, spike_a = 2.0
        )
        @test_throws ArgumentError bart_bma(
            X, y; tree_prior = :spike_and_tree,
            spike_hyperprior = :uniform
        )
        @test_throws ArgumentError bart_bma(X, y; tree_prior = :bayesian)
    end

    @testset "search options" begin
        rng = Xoshiro(23)
        Xs = rand(rng, 60, 3)
        ys = 2 .* (Xs[:, 1] .> 0.5) .+ Xs[:, 2] .+ 0.3 .* randn(rng, 60)
        ystar = (ys .- minimum(ys)) ./ (maximum(ys) - minimum(ys)) .- 0.5
        base = (rules = :grid, gridsize = 8, percent_rules = 100)
        hh(f) = BART._BMAHyper(f.a, f.nu, f.lambda, f.alpha, f.beta)
        # rebuild_rules: with one split per tree it changes nothing; with two,
        # every second split is a rule of the list rebuilt from the residual
        # of the parent less the tree's shrunken fit after its first split.
        one = bart_bma(Xs, ys; ntrees = 1, max_splits = 1, base...)
        @test bart_bma(
            Xs, ys; ntrees = 1, max_splits = 1, rebuild_rules = true,
            base...
        ).bic == one.bic
        rb = bart_bma(Xs, ys; ntrees = 1, max_splits = 2, rebuild_rules = true, base...)
        checked = 0
        for trees in rb.models
            t = trees[1]
            internal = [v for v in eachindex(t.var) if t.left[v] != 0]
            length(internal) == 2 || continue
            first_split = BART._bma_grow(BART._bma_stump(60), 1, t.var[1], t.cut[1], Xs)
            r = ystar .- BART._bma_tree_shrunk(first_split, ystar, rb.a)
            list = BART._bma_candidate_rules(
                Xs, r; rules = :grid, penalty = 12.0,
                gridsize = 8, percent = 100.0, allow_empty = true
            )
            @test (t.var[internal[2]], t.cut[internal[2]]) in list
            checked += 1
        end
        @test checked > 0
        for f in (
                rb, bart_bma(Xs, ys; ntrees = 3, carry_shorter = true, base...),
                bart_bma(Xs, ys; ntrees = 3, less_greedy = true, base...),
            )
            @test all(f.bic .<= minimum(f.bic) + log(1000) + 1.0e-9)
            for (k, trees) in enumerate(f.models)
                @test f.bic[k] ≈ BART._bma_bic(trees, ystar, hh(f))
            end
        end
        # The shrunken fit of a tree: sum(r) / (n_leaf + a) on each leaf.
        t = BART._bma_grow(BART._bma_stump(60), 1, 1, 0.5, Xs)
        left = Xs[:, 1] .<= 0.5
        @test BART._bma_tree_shrunk(t, ystar, 3.0)[findfirst(left)] ≈
            sum(ystar[left]) / (count(left) + 3)
        # less_greedy is not capped at max_models.
        @test length(
            bart_bma(
                Xs, ys; ntrees = 2, max_models = 1, less_greedy = true,
                base...
            ).bic
        ) >= 1
        @test length(bart_bma(Xs, ys; ntrees = 2, max_models = 1, base...).bic) == 1
        # carry_shorter: a model none of whose extensions survive is kept with
        # fewer trees. With window 1 (only the best is kept) and splits that
        # cost more than they gain, every second tree scores worse than the
        # best one-tree model, which is carried; without the option round 2
        # keeps its best.
        # (A small alpha makes a split cost about 6 on the score scale.)
        xs = collect(range(0, 1; length = 40))
        ystep = Float64.(xs .> 0.5) .+ 0.3 .* randn(Xoshiro(1), 40)
        cbase = (base..., allow_stumps = false, alpha = 0.05)
        cs = bart_bma(
            reshape(xs, :, 1), ystep; ntrees = 2, window = 1, carry_shorter = true,
            cbase...
        )
        plain = bart_bma(reshape(xs, :, 1), ystep; ntrees = 2, window = 1, cbase...)
        @test cs.ntrees == [1] && plain.ntrees == [2]
        @test cs.bic[1] < plain.bic[1]
        # One round returns its single-tree models (bartBMA 1.0 stops with
        # "Not a matrix."; a recorded divergence).
        r1 = bart_bma(Xs, ys; ntrees = 1, base...)
        @test r1.rounds == 1 && all(==(1), r1.ntrees)
    end

    @testset "probit: fixed latents" begin
        rng = Xoshiro(5)
        Xp = rand(rng, 80, 3)
        yp = Float64.(rand(rng, 80) .< BART._normal_cdf.(6 .* (Xp[:, 1] .- 0.5)))
        fit = bart_bma(Xp, yp; outcome = ProbitOutcome(), ntrees = 2)
        Z = ifelse.(yp .== 1, 3.1, -3.1)
        @test fit.ystar == (Z .+ 3.1) ./ 6.2 .- 0.5
        @test (fit.y_min, fit.y_range) == (-3.1, 6.2)
        @test fit.lambda ≈ BART._bma_lambda(fit.sigma_hat, 3.0, 0.9, :noncentral)
        @test fit.sigma_hat ≈ sqrt(sum(abs2, Z .- sum(Z) / 80) / 79) / 6.2
        # The same search as a Gaussian fit to the latents.
        g = bart_bma(Xp, Z; ntrees = 2)
        @test g.bic == fit.bic
        @test predict_latent(fit, Xp) ≈ predict(g, Xp)
        @test predict(fit, Xp) ≈ BART._normal_cdf.(predict(g, Xp))
        @test count((predict(fit, Xp) .> 0.5) .== (yp .== 1)) / 80 > 0.8
        @test bart_bma(Xp, Bool.(yp); outcome = ProbitOutcome(), ntrees = 2).bic == fit.bic
        @test occursin("probit", sprint(show, fit))
        @test_throws ArgumentError bart_bma(Xp, 2 .* yp; outcome = ProbitOutcome())
        @test_throws ArgumentError bart_bma(Xp, ones(80); outcome = ProbitOutcome())
        @test_throws ArgumentError bart_bma(Xp, yp; outcome = ProbitOutcome(offset = 0.2))
        @test_throws ArgumentError bart_bma(Xp, yp; outcome = LogitOutcome())
        @test_throws ArgumentError predictive_interval(fit, Xp)
        @test_throws ArgumentError credible_interval(fit, Xp)
        @test_throws ArgumentError predict(fit, Xp; method = :gibbs, seed = 1)
        @test_throws ArgumentError predict_latent(g, Xp)
    end

    @testset "exact credible interval and treatment effects against dense algebra" begin
        rng = Xoshiro(7)
        Xc = rand(rng, 100, 2)
        z = Float64.(rand(rng, 100) .< 0.5)
        ye = 2 .* Xc[:, 1] .+ (1 .+ 2 .* (Xc[:, 2] .> 0.5)) .* z .+ 0.3 .* randn(rng, 100)
        fit = bart_bma(hcat(z, Xc), ye; ntrees = 2)
        ystar = fit.ystar
        df = fit.n + fit.nu
        dense(k) = (
            W = bma_incidence(fit.models[k]);
            M = W' * W + fit.a * I;
            (
                W, M, (fit.nu * fit.lambda + ystar' * ystar - ystar' * W * (M \ (W' * ystar))) /
                    (fit.nu + fit.n),
            )
        )
        inc(k, x) = Float64[
            BART._bma_route(t, x) == v for t in fit.models[k]
                for v in BART._bma_leaves(t)
        ]
        # Individual effects: the weighted mean of d' M^-1 W'y over models.
        effects = cate(fit, Xc; precision = 1.0e-10)
        tau = zeros(100)
        for k in eachindex(fit.models)
            W, M, s2 = dense(k)
            @test s2 ≈ fit.scales[k]
            for i in 1:100
                d = inc(k, [1.0, Xc[i, :]...]) .- inc(k, [0.0, Xc[i, :]...])
                tau[i] += fit.weights[k] * (d' * (M \ (W' * ystar)))
            end
        end
        @test effects.estimate ≈ tau .* fit.y_range
        # Averages: over all rows, the treated and the untreated.
        for rows in (Colon(), findall(==(1), z), findall(==(0), z))
            a = ate(fit, Xc; rows = rows, precision = 1.0e-10)
            @test a.estimate ≈ sum(effects.estimate[rows]) / length(effects.estimate[rows])
            @test a.lower < a.median < a.upper
        end
        @test_throws ArgumentError ate(fit, Xc; rows = Int[])
        @test_throws ArgumentError cate(fit, hcat(z, Xc))
        @test_throws ArgumentError cate(fit, Xc; treatment = 4)
        # One model: the bounds are t quantiles of the dense location and scale.
        one = bart_bma(hcat(z, Xc), ye; ntrees = 1, max_models = 1)
        @test length(one.bic) == 1
        W = bma_incidence(one.models[1])
        M = W' * W + one.a * I
        s2 = one.scales[1]
        D = reduce(
            vcat, [
                permutedims(
                    Float64[
                        BART._bma_route(t, [1.0, Xc[i, :]...]) == v for t in one.models[1]
                            for v in BART._bma_leaves(t)
                    ] .-
                        Float64[
                        BART._bma_route(t, [0.0, Xc[i, :]...]) == v for t in one.models[1]
                            for v in BART._bma_leaves(t)
                    ]
                ) for i in 1:100
            ]
        )
        e1 = cate(one, Xc; level = 0.9, precision = 1.0e-10)
        loc = D * (M \ (W' * one.ystar))
        sd = sqrt.(s2 .* diag(D * (M \ D')))
        for i in (1, 17, 60)
            if sd[i] > 0
                zq = (e1.upper[i] / one.y_range - loc[i]) / sd[i]
                @test isapprox(BART._student_t_cdf(zq, one.n + one.nu), 0.95; atol = 1.0e-8)
            else
                @test e1.lower[i] == e1.upper[i] == loc[i] * one.y_range
            end
        end
        u = fill(1 / 100, 100)
        a1 = ate(one, Xc; level = 0.9, precision = 1.0e-10)
        zq = (a1.upper / one.y_range - u' * loc) / sqrt(s2 * (u' * D * (M \ (D' * u))))
        @test isapprox(BART._student_t_cdf(zq, one.n + one.nu), 0.95; atol = 1.0e-8)
        # The exact credible interval of f(x): no `1 +` in the scale.
        x0 = [1.0, 0.3, 0.7]
        w0 = Float64[
            BART._bma_route(t, x0) == v for t in one.models[1]
                for v in BART._bma_leaves(t)
        ]
        ci = credible_interval(one, permutedims(x0); level = 0.9, precision = 1.0e-10)
        zq = ((ci.upper[1] - one.y_min) / one.y_range - 0.5 - w0' * (M \ (W' * one.ystar))) /
            sqrt(s2 * (w0' * (M \ w0)))
        @test isapprox(BART._student_t_cdf(zq, one.n + one.nu), 0.95; atol = 1.0e-8)
        pint = predictive_interval(one, permutedims(x0); level = 0.9)
        @test pint.lower[1] < ci.lower[1] < ci.upper[1] < pint.upper[1]
        # Options of the other method are refused.
        @test_throws ArgumentError credible_interval(one, permutedims(x0); nsave = 10)
        @test_throws ArgumentError credible_interval(
            one, permutedims(x0); method = :gibbs,
            precision = 1.0e-6
        )
        @test_throws ArgumentError credible_interval(one, permutedims(x0); method = :draws)
    end

    @testset "post-hoc Gibbs sampler: stationary law and pooling" begin
        rng = Xoshiro(13)
        Xg = rand(rng, 61, 2)
        yg = 2 .* (Xg[:, 1] .> 0.5) .+ Xg[:, 2] .+ 0.3 .* randn(rng, 61)
        one = bart_bma(Xg, yg; ntrees = 2, max_models = 1)
        @test length(one.bic) == 1
        x0 = [0.3 0.7]
        W = bma_incidence(one.models[1])
        M = W' * W + one.a * I
        w0 = Float64[
            BART._bma_route(t, x0[1, :]) == v for t in one.models[1]
                for v in BART._bma_leaves(t)
        ]
        loc = w0' * (M \ (W' * one.ystar))
        df = one.n + one.nu
        # With the trees fixed the chain's stationary law of f(x) is Student t
        # (df, loc, s2 w'M^-1 w), and of a new y the same with 1 + w'M^-1 w.
        for (observation, factor) in ((false, w0' * (M \ w0)), (true, 1 + w0' * (M \ w0)))
            scale2 = one.scales[1] * factor
            draws = vec(
                BART._bma_gibbs_chain(
                    one, 1, Matrix(x0), 200, 40_000, Xoshiro(99),
                    observation
                )
            )
            # Batch-means standard errors (100 batches).
            nb = 100
            bsize = length(draws) ÷ nb
            batches(v) = [sum(v[((b - 1) * bsize + 1):(b * bsize)]) / bsize for b in 1:nb]
            mcse(v) = (
                bm = batches(v); m = sum(bm) / nb;
                sqrt(sum(abs2, bm .- m) / (nb - 1) / nb)
            )
            m = sum(draws) / length(draws)
            se_m = mcse(draws)
            @test abs(m - loc) / se_m < 4.5
            @test se_m < 0.05 * sqrt(scale2)
            sq = (draws .- loc) .^ 2
            target = scale2 * df / (df - 2)
            se_v = mcse(sq)
            @test abs(sum(sq) / length(sq) - target) / se_v < 4.5
            @test se_v < 0.05 * target
            # The probability below a point in the upper tail.
            thr = loc + 1.3 * sqrt(scale2)
            pq = BART._student_t_cdf(1.3, df)
            ind = Float64.(draws .<= thr)
            @test abs(sum(ind) / length(ind) - pq) / mcse(ind) < 4.5
        end
        # Reproducible from a seed; the pooled draws per model are
        # round(w * nsave), drawn without replacement.
        fit = bart_bma(Xg, yg; ntrees = 2)
        a = credible_interval(fit, x0; method = :gibbs, nburn = 20, nsave = 200, seed = 4)
        b = credible_interval(fit, x0; method = :gibbs, nburn = 20, nsave = 200, seed = 4)
        @test a == b
        D = BART._bma_gibbs(fit, Matrix(x0), 20, 200, UInt64(4), false)
        @test size(D, 2) == sum(round(Int, w * 200) for w in fit.weights)
        @test predict(fit, x0; method = :gibbs, nburn = 20, nsave = 200, seed = 4) ≈
            [BART._bma_back(fit, sum(D) / length(D))]
        p = predictive_interval(fit, x0; method = :gibbs, nburn = 20, nsave = 200, seed = 4)
        @test p.lower[1] < a.lower[1] < a.upper[1] < p.upper[1]
        @test_throws ArgumentError credible_interval(fit, x0; method = :gibbs, nsave = 0)
        @test_throws ArgumentError credible_interval(
            fit, x0; method = :gibbs, seed = 1,
            rng = Xoshiro(1)
        )
        @test_throws ArgumentError predict(fit, x0; nsave = 10)
    end

    @testset "fit format 8" begin
        fit = bart_bma(X, y; ntrees = 2, rules = :grid, gridsize = 6)
        document = BART._fit_document(fit)
        @test document["version"] == BART._FIT_FORMAT_VERSION
        @test BART._FIELDS_ADDED[8 - 3] == (8 => BART._FIELDS_ADDED_V8)
        @test Dict(t => first.(l) for (t, l) in BART._FIELDS_ADDED_V8) ==
            Dict("BMAFit" => ["calibration", "outcome", "tree_prior", "spike", "ystar"])
        loaded = BART._fit_from_document(deepcopy(document))
        @test predict(loaded, X) == predict(fit, X) && loaded.ystar == fit.ystar
        sp = bart_bma(
            X, y; ntrees = 2, rules = :grid, gridsize = 6,
            tree_prior = :spike_and_tree
        )
        again = BART._fit_from_document(BART._fit_document(sp))
        @test again.spike == sp.spike && again.bic == sp.bic
        for format in (:binary, :json)
            io = IOBuffer()
            save_fit(io, sp; format = format)
            back = load_fit(seekstart(io))
            @test back.spike == sp.spike && predict(back, X) == predict(sp, X)
        end
        # A record of version 7 loads as a fit with the central calibration
        # (what bart_bma used then) and without the transformed response.
        old = deepcopy(document)
        old["version"] = 7
        BART._strip_added_fields!(old["fit"], 7)
        seven = BART._fit_from_document(old)
        @test seven.calibration === :central && seven.outcome === :gaussian
        @test seven.ystar === nothing && seven.tree_prior === :cgm
        @test predict(seven, X) == predict(fit, X)
        @test_throws ArgumentError credible_interval(seven, X; method = :gibbs, seed = 1)
    end
end
