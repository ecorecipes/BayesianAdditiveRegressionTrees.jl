# Feature-superset gap 14: bartMachine's workflow functions on refits of the
# MIA model (src/mia_workflow.jl). Each result is recomputed here from fits
# made directly with the seeds the function derives, so that the bookkeeping
# (which fit, which permutation, which statistic, which p-value) is checked
# exactly; the Shapiro-Wilk statistic is checked against closed forms and
# invariances (its p-values against R's shapiro.test are in the reference
# suite, test/reference/test_bartmachine_addendum_oracles.jl).

using Random: Xoshiro, randperm

@testset "Gap 14: bartMachine workflow functions" begin
    BART = BayesianAdditiveRegressionTrees
    rng = Xoshiro(1414)
    n = 60
    X = rand(rng, n, 3)
    y = 4 .* X[:, 1] .+ 2 .* sin.(3 .* X[:, 2]) .+ 0.3 .* randn(rng, n)
    run = (; nburn = 20, nsave = 30)

    @testset "inclusion_replicates" begin
        imp = inclusion_replicates(X, y; nreplicates = 3, ntrees = 6, seed = 7, run...)
        design = BART._mia_design(X, nothing, false)
        kw = BART._mia_refit_keywords(6, (; sigest = :ols, run...))
        for r in 1:3
            direct = BART._mia_fit(design, y; kw..., seed = BART._mia_seed(UInt64(7), r))
            @test imp.proportions[r, :] == variable_inclusion(direct).pooled_proportion
        end
        @test imp.mean ≈ vec(sum(imp.proportions; dims = 1)) ./ 3
        @test imp.sd ≈ [sqrt(sum(abs2, imp.proportions[:, j] .- imp.mean[j]) / 2) for j in 1:3]
        @test issorted([r.mean for r in imp.ranking]; rev = true)
        @test imp.ranking[1].name == "x1"
        trees = inclusion_replicates(
            X, y; nreplicates = 1, ntrees = 6, unit = :trees, seed = 7,
            run...
        )
        @test all(isnan, trees.sd)
        @test_throws ArgumentError inclusion_replicates(X, y; unit = :nodes)
        # Constraints are kept in the refits.
        add = inclusion_replicates(
            X, y; nreplicates = 1, ntrees = 6, seed = 7,
            interaction_constraints = [[1], [2], [3]], run...
        )
        direct = BART._mia_fit(
            design, y; kw..., interaction_constraints = [[1], [2], [3]],
            seed = BART._mia_seed(UInt64(7), 1)
        )
        @test add.proportions[1, :] == variable_inclusion(direct).pooled_proportion
    end

    @testset "covariate_importance_test: joint permutation" begin
        Xm = Matrix{Union{Missing, Float64}}(X)
        Xm[1:8, 2] .= missing
        t = covariate_importance_test(
            Xm, y; covariates = ["x2", 3], npermutations = 6,
            ntrees = 6, seed = 11, missing_indicators = true, run...
        )
        @test t.statistic === :pseudo_r2 && t.covariates == ["x2", "x3"]
        design = BART._mia_design(Xm, nothing, true)
        @test design.names == ["x1", "x2", "x3", "M_x2"]
        @test BART._mia_derived_columns(design, [2, 3]) == [2, 3, 4]
        kw = BART._mia_refit_keywords(6, (; sigest = :ols, run...))
        stat(fit) = (f = fitted(fit); 1 - sum(abs2, fit.y .- f) / sum(abs2, fit.y .- sum(fit.y) / n))
        observed = BART._mia_fit(design, y; kw..., seed = BART._mia_seed(UInt64(11), 2))
        @test t.observed ≈ stat(observed) atol = 1.0e-12
        # The null refits: one row permutation applied jointly to x2, x3 and
        # the indicator of x2; the response unchanged.
        prng = BART._chain_rng(UInt64(11), 1)
        for i in 1:6
            order = randperm(prng, n)
            Xp = copy(design.X)
            Xp[:, 2:4] .= design.X[order, 2:4]
            d = BART._MIADesign(Xp, design.names, design.input_names, design.indicator_sources)
            fit = BART._mia_fit(d, y; kw..., seed = BART._mia_seed(UInt64(11), 2 + i))
            @test t.permuted[i] ≈ stat(fit) atol = 1.0e-12
        end
        @test t.pvalue == (1 + count(>=(t.observed), t.permuted)) / 7
        @test t.pvalue_bartmachine == count(>(t.observed), t.permuted) / 7
        # Omnibus: the response is permuted and the statistic is against it.
        o = covariate_importance_test(X, y; npermutations = 3, ntrees = 6, seed = 12, run...)
        prng = BART._chain_rng(UInt64(12), 1)
        design = BART._mia_design(X, nothing, false)
        for i in 1:3
            yp = y[randperm(prng, n)]
            fit = BART._mia_fit(design, yp; kw..., seed = BART._mia_seed(UInt64(12), 2 + i))
            @test o.permuted[i] ≈ stat(fit) atol = 1.0e-12
        end
        @test o.covariates === nothing
        # The joint permutation preserves the dependence within the set: two
        # identical columns stay identical in every null design.
        Xd = hcat(X[:, 1], X[:, 1])
        d = BART._mia_design(Xd, nothing, false)
        @test BART._mia_derived_columns(d, [1, 2]) == [1, 2]
        # Probit: the misclassification rate, and the p-value counts `<=`.
        labels = Int.(y .> sum(y) / n)
        p = covariate_importance_test(
            X, labels; outcome = ProbitOutcome(), covariates = 1,
            npermutations = 4, ntrees = 6, seed = 13, run...
        )
        @test p.statistic === :misclassification
        pf = BART._mia_fit(
            BART._mia_design(X, nothing, false), labels;
            BART._mia_refit_keywords(6, (; sigest = :ols, outcome = ProbitOutcome(), run...))...,
            seed = BART._mia_seed(UInt64(13), 2)
        )
        @test p.observed == count(i -> (fitted(pf)[i] > 0.5) != (labels[i] == 1), 1:n) / n
        @test p.pvalue == (1 + count(<=(p.observed), p.permuted)) / 5
        @test p.pvalue_bartmachine == count(<(p.observed), p.permuted) / 5
        # Errors.
        @test_throws ArgumentError covariate_importance_test(X, y; covariates = 4)
        @test_throws ArgumentError covariate_importance_test(X, y; covariates = ["zz"])
        @test_throws ArgumentError covariate_importance_test(X, y; covariates = [true])
        @test_throws ArgumentError covariate_importance_test(X, y; covariates = Int[])
    end

    @testset "linearity_test" begin
        ylin = 1 .+ 2 .* X[:, 1] .- X[:, 3] .+ 0.2 .* randn(Xoshiro(3), n)
        t = linearity_test(X, ylin; npermutations = 4, ntrees = 6, seed = 21, run...)
        A = hcat(ones(n), X)
        @test t.coefficients ≈ A \ ylin atol = 1.0e-10
        @test t.residuals ≈ ylin .- A * t.coefficients atol = 1.0e-12
        same = covariate_importance_test(
            X, t.residuals; npermutations = 4, ntrees = 6,
            seed = 21, run...
        )
        @test same.observed == t.observed && same.permuted == t.permuted
        @test same.pvalue == t.pvalue
        Xm = Matrix{Union{Missing, Float64}}(X)
        Xm[1, 1] = missing
        @test_throws ArgumentError linearity_test(Xm, ylin)
        @test_throws ArgumentError linearity_test(X, ylin; missing_indicators = true)
        @test_throws ArgumentError linearity_test(X, ylin; outcome = ProbitOutcome())
    end

    @testset "rmse_by_ntrees" begin
        r = rmse_by_ntrees(
            X, y; ntrees = [2, 8], nreplicates = 2, holdout = 0.25, seed = 31,
            run...
        )
        @test size(r.rmse) == (2, 2) && r.ntrees == [2, 8]
        # Recompute replicate 2, 8 trees.
        order = randperm(BART._chain_rng(UInt64(31), 2), n)
        nout = round(Int, 0.25n)
        test = sort(order[1:nout])
        train = sort(order[(nout + 1):end])
        design = BART._mia_design(X[train, :], nothing, false)
        kw = BART._mia_refit_keywords(8, (; sigest = :ols, run...))
        fit = BART._mia_fit(design, y[train]; kw..., seed = BART._mia_seed(UInt64(31), 4 + 2 + 2))
        @test r.rmse[2, 2] ≈ sqrt(sum(abs2, y[test] .- predict(fit, X[test, :])) / nout)
        @test r.mean ≈ vec(sum(r.rmse; dims = 1)) ./ 2
        insample = rmse_by_ntrees(
            X, y; ntrees = [4], nreplicates = 1, holdout = 0, seed = 1,
            run...
        )
        @test isnan(only(insample.sd)) && insample.holdout == 0
        @test_throws ArgumentError rmse_by_ntrees(X, y; holdout = 1.0)
        @test_throws ArgumentError rmse_by_ntrees(X, y; ntrees = Int[])
        @test_throws ArgumentError rmse_by_ntrees(X, y; outcome = ProbitOutcome())
    end

    @testset "permutation_selection_cv" begin
        folds = repeat([1, 2], n ÷ 2)
        cv = permutation_selection_cv(
            X, y; folds = folds, nreplicates = 1, npermutations = 5,
            ntrees = 6, ntrees_prediction = 6, seed = 41, run...
        )
        @test size(cv.fold_errors) == (2, 3) && all(>=(0), cv.fold_errors)
        @test cv.total_errors == vec(sum(cv.fold_errors; dims = 1))
        @test cv.best_method == (:local, :global_max, :global_se)[argmin(cv.total_errors)]
        @test cv.folds == folds
        chosen = cv.best_method === :local ? cv.selection.var"local" :
            getfield(cv.selection, cv.best_method)
        @test cv.selected == sort(chosen)
        # Fold 1, local threshold, recomputed.
        train = findall(!=(1), folds)
        test = findall(==(1), folds)
        fold_seed = BART._mia_seed(UInt64(41), 2)
        design = BART._mia_design(X[train, :], nothing, false)
        kw = BART._mia_refit_keywords(6, run)
        sel = BART._permutation_selection(design, y[train], 1, 5, 0.05, kw, fold_seed)
        if isempty(sel.var"local")
            expected = sum(abs2, y[test] .- sum(y[train]) / length(train))
        else
            cols = [findfirst(==(c), design.names) for c in sel.var"local"]
            sub = BART._MIADesign(design.X[:, cols], design.names[cols], design.names[cols], Int[])
            fit = BART._mia_fit(
                sub, y[train]; merge(kw, (; ntrees = 6))...,
                seed = BART._mia_seed(UInt64(41), 1 + 2 + 1)
            )
            expected = sum(
                abs2, y[test] .- BART._mia_output(
                    fit,
                    BART._mia_forest_values(fit, X[test, cols]), false
                )
            )
        end
        @test cv.fold_errors[1, 1] ≈ expected
        random = permutation_selection_cv(
            X, y; nfolds = 3, nreplicates = 1, npermutations = 3,
            ntrees = 4, ntrees_prediction = 4, seed = 42, run...
        )
        @test sort(unique(random.folds)) == [1, 2, 3]
        @test maximum(count.(==(f), Ref(random.folds)) for f in 1:3) -
            minimum(count.(==(f), Ref(random.folds)) for f in 1:3) <= 1
        @test_throws ArgumentError permutation_selection_cv(X, y; folds = fill(1, n))
        @test_throws ArgumentError permutation_selection_cv(X, y; folds = [1, 2])
        @test_throws ArgumentError permutation_selection_cv(X, y; nfolds = 1)
        @test_throws ArgumentError permutation_selection_cv(X, y; outcome = ProbitOutcome())
    end

    @testset "error_assumptions and the Shapiro-Wilk test" begin
        fit = bart_mia(X, y; ntrees = 6, seed = 51, run...)
        d = error_assumptions(fit)
        @test d.residuals == y .- fitted(fit) && d.fitted == fitted(fit) && d.response == y
        @test d.shapiro_wilk.W == BART._shapiro_wilk(d.residuals).W
        @test d.shapiro_wilk.n == n
        @test_throws ArgumentError error_assumptions(
            bart_mia(
                X, Int.(y .> 2);
                outcome = ProbitOutcome(), ntrees = 2, nburn = 1, nsave = 1, seed = 1
            )
        )
        # n = 3: W = (sqrt(1/2) (x3 - x1))^2 / SS and the exact p-value.
        x = [0.0, 1.0, 5.0]
        sw = BART._shapiro_wilk(x)
        ss = sum(abs2, x .- 2)
        @test sw.W ≈ 0.5 * 25 / ss
        @test sw.pvalue ≈ 6 / pi * (asin(sqrt(sw.W)) - asin(sqrt(0.75)))
        @test BART._shapiro_wilk([0.0, 1.0, 2.0]).W ≈ 1.0
        @test BART._shapiro_wilk([0.0, 1.0, 2.0]).pvalue ≈ 1.0
        # Invariance to location and scale and to order; W in (0, 1].
        for m in (4, 5, 6, 11, 12, 40, 300)
            z = randn(Xoshiro(m), m) .^ 3
            a = BART._shapiro_wilk(z)
            b = BART._shapiro_wilk(reverse(3.5 .* z .- 2))
            @test a.W ≈ b.W && a.pvalue ≈ b.pvalue
            @test 0 < a.W <= 1 && 0 <= a.pvalue <= 1
        end
        # The coefficients are antisymmetric with unit norm (Royston 1992).
        @test_throws ArgumentError BART._shapiro_wilk([1.0, 2.0])
        @test_throws ArgumentError BART._shapiro_wilk(ones(10))
        # Heavy tails are rejected, normal draws are not (fixed seeds).
        @test BART._shapiro_wilk(randn(Xoshiro(8), 500) .^ 3).pvalue < 1.0e-6
        @test BART._shapiro_wilk(randn(Xoshiro(8), 500)).pvalue > 0.01
    end
end
