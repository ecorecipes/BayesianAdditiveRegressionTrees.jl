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
#   algebra and a direct quantile of one t distribution.

using LinearAlgebra: det, I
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
        diffs = [bma_ref_logdensity(bma_incidence(m), y, h.a, h.nu, h.lambda) -
                 BART._bma_loglik(m, y, h) for m in models]
        @test all(d -> isapprox(d, diffs[1]; atol = 1e-11), diffs)
        # Tree prior by hand: a stump, and a tree with splits at depths 0 and 1.
        p(d) = 0.95 * (1 + d)^-2.0
        @test BART._bma_tree_logprior(s, 0.95, 2.0) ≈ log(1 - p(0))
        @test BART._bma_tree_logprior(t2, 0.95, 2.0) ≈
              log(p(0)) + log(p(1)) + 2 * log(1 - p(2)) + log(1 - p(1))
        @test BART._bma_bic([t1, t3], y, h) ≈
              -2 * (BART._bma_loglik([t1, t3], y, h) + BART._bma_tree_logprior(t1, 0.95, 2.0) +
                    BART._bma_tree_logprior(t3, 0.95, 2.0))
        # Fitted values: the posterior mean W M^-1 W'y.
        W = bma_incidence([t1, t3])
        @test BART._bma_fitted([t1, t3], y, h.a) ≈ W * ((W' * W + h.a * I) \ (W' * y))
    end

    @testset "changepoints: exact penalised minimum" begin
        cost(z) = (m = length(z); v = max(sum(abs2, z .- sum(z) / m) / m, 1e-11);
                   m * (log(2pi) + log(v) + 1))
        function brute(z, pen)
            n = length(z)
            best, arg = Inf, Int[]
            for mask in 0:(2^(n-1)-1)
                cps = [t for t in 1:(n-1) if (mask >> (t - 1)) & 1 == 1]
                ends = vcat(0, cps, n)
                any(diff(ends) .< 2) && continue
                c = sum(cost(z[ends[k]+1:ends[k+1]]) for k in 1:(length(ends)-1)) +
                    pen * length(cps)
                c < best - 1e-12 && ((best, arg) = (c, cps))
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
        rules = BART._bma_candidate_rules(X, r; rules = :grid, penalty = 12.0, gridsize = 5,
            percent = 100.0)
        # Grid values of each predictor: min + h (max - min) / 4, h = 1, 2, 3,
        # kept when more than two rows fall on each side.
        for (v, s) in rules
            col = X[:, v]
            lo, hi = extrema(col)
            @test any(k -> isapprox(s, lo + k * (hi - lo) / 4; atol = 1e-15), 1:3)
            @test count(<=(s), col) > 2 && count(>(s), col) > 2
        end
        rss(v, s) = (L = X[:, v] .<= s; sum(abs2, r[L] .- sum(r[L]) / count(L)) +
                                        sum(abs2, r[.!L] .- sum(r[.!L]) / count(.!L)))
        scores = [rss(v, s) for (v, s) in rules]
        @test issorted(scores)
        all_rules = rules
        # Percentages: round(N * percent / 100), all when that is zero.
        N = length(all_rules)
        for pct in (0.0, 1.0, 20.0, 50.0, 100.0)
            kept = BART._bma_candidate_rules(X, r; rules = :grid, penalty = 12.0,
                gridsize = 5, percent = pct)
            k = round(Int, N * pct / 100)
            @test kept == all_rules[1:(k == 0 ? N : k)]
        end
        # PELT rules are changepoint values of the ordered predictor.
        pelt = BART._bma_candidate_rules(X, r; rules = :pelt, penalty = 0.0, gridsize = 10,
            percent = 100.0)
        for (v, s) in pelt
            @test s in X[:, v]
        end
        @test_throws ArgumentError BART._bma_candidate_rules(X[1:5, :], r[1:5]; rules = :grid,
            penalty = 12.0, gridsize = 4, percent = 100.0)
        # After round 1 an empty list means no split extension, not an error.
        @test isempty(BART._bma_candidate_rules(X[1:5, :], r[1:5]; rules = :grid,
            penalty = 12.0, gridsize = 4, percent = 100.0, allow_empty = true))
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
        fit = bart_bma(Xs, ys; ntrees = 1, max_splits = 1, rules = :grid, gridsize = 8,
            percent_rules = 100)
        ystar = (ys .- minimum(ys)) ./ (maximum(ys) - minimum(ys)) .- 0.5
        hh = BART._BMAHyper(fit.a, fit.nu, fit.lambda, fit.alpha, fit.beta)
        stump = BART._bma_stump(30)
        rules = BART._bma_candidate_rules(Xs, ystar; rules = :grid, penalty = 12.0,
            gridsize = 8, percent = 100.0)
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
        @test isapprox(BART._student_t_cdf((zq - loc[1]) / sqrt(s2[1]), df), 0.95; atol = 1e-4)
        @test isapprox(ci.median[1], (loc[1] + 0.5) * single.y_range + single.y_min;
            atol = 1e-4 * single.y_range)
        # The t distribution function against a numerical integral.
        tdens(x, d) = exp(SpecialFunctions.loggamma((d + 1) / 2) - SpecialFunctions.loggamma(d / 2)) /
                      sqrt(d * pi) * (1 + x^2 / d)^(-(d + 1) / 2)
        grid = range(-60, 1.3; length = 200001)
        @test isapprox(BART._student_t_cdf(1.3, 4.0),
            step(grid) * (sum(tdens.(grid, 4.0)) - (tdens(-60, 4.0) + tdens(1.3, 4.0)) / 2);
            atol = 1e-6)
        @test BART._student_t_cdf(0.0, 7.0) ≈ 0.5
        # Variable importance.
        vi = variable_inclusion(fit)
        @test sum(vi.pooled_proportion) ≈ 1
        @test all(0 .<= vi.inclusion_probability .<= 1 + 1e-12)
        @test occursin("approximate", sprint(show, fit))
        # Errors.
        @test_throws ArgumentError bart_bma([1.0 missing; 2.0 3.0], [1.0, 2.0])
        @test_throws ArgumentError bart_bma(X, fill(1.0, n))
        @test_throws ArgumentError bart_bma(X, y; rules = :quantile)
        @test_throws ArgumentError bart_bma(X, y; percent_rules = 120)
        @test_throws ArgumentError predict(fit, [1.0 2.0 3.0])
    end
end
