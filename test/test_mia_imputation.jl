# Feature-superset gap 14: mean and random-forest imputation of the MIA
# model's predictors (src/mia.jl, src/mia_imputation.jl,
# ext/BayesianAdditiveRegressionTreesDecisionTreeExt.jl).
#
# The two imputation loops are checked with forest backends written here,
# whose trees are fixed partitions or fixed predictions, so that the result
# is known in closed form: the proximity imputer gives the mean of the
# observed values in the missing row's cell, the out-of-bag proximity equals
# an independent recount from the recorded bootstrap samples, and the chained
# imputer's order, update and stopping rule give the values stated. The
# DecisionTree backend is then checked for reproducibility, for the
# placement of the copies, and for recovering a column that is a function of
# another. Mean imputation is checked against fills by hand.

import DecisionTree
using Random: Xoshiro

# A backend whose tree puts every row in one leaf and predicts the mean of
# its training response.
struct OneLeafBackend <: BayesianAdditiveRegressionTrees._ForestBackend end
BayesianAdditiveRegressionTrees._forest_grow(::OneLeafBackend, rng, X, y, c, mtry, leaf) =
    sum(y) / length(y)
BayesianAdditiveRegressionTrees._forest_leaves(::OneLeafBackend, tree, X) = ones(Int, size(X, 1))
BayesianAdditiveRegressionTrees._forest_predict(::OneLeafBackend, tree, X) =
    fill(tree, size(X, 1))

# A backend whose leaves are the cells of a fixed partition given by column
# `col` of the matrix (rounded) in odd-numbered trees and by column `alt` in
# even-numbered ones, and which records each tree's training rows through an
# identifier column `id`.
mutable struct CellBackend <: BayesianAdditiveRegressionTrees._ForestBackend
    col::Int
    alt::Int
    id::Int
    grown::Vector{Vector{Int}}
end
function BayesianAdditiveRegressionTrees._forest_grow(b::CellBackend, rng, X, y, c, mtry, leaf)
    push!(b.grown, round.(Int, X[:, b.id]))
    return length(b.grown)
end
BayesianAdditiveRegressionTrees._forest_leaves(b::CellBackend, tree, X) =
    round.(Int, X[:, isodd(tree) ? b.col : b.alt])

# A backend whose tree predicts 42 everywhere.
struct ConstantBackend <: BayesianAdditiveRegressionTrees._ForestBackend end
BayesianAdditiveRegressionTrees._forest_grow(::ConstantBackend, rng, X, y, c, mtry, leaf) =
    nothing
BayesianAdditiveRegressionTrees._forest_predict(::ConstantBackend, tree, X) =
    fill(42.0, size(X, 1))

# A backend whose tree predicts its first feature (for the chained imputer).
struct FirstFeatureBackend <: BayesianAdditiveRegressionTrees._ForestBackend end
BayesianAdditiveRegressionTrees._forest_grow(::FirstFeatureBackend, rng, X, y, c, mtry, leaf) =
    nothing
BayesianAdditiveRegressionTrees._forest_predict(::FirstFeatureBackend, tree, X) = X[:, 1]

@testset "Gap 14: mean and random-forest imputation" begin
    BART = BayesianAdditiveRegressionTrees

    @testset "mean imputation" begin
        rng = Xoshiro(14)
        n = 60
        X = Matrix{Union{Missing, Float64}}(rand(rng, n, 3))
        y = 3 .* X[:, 1] .+ X[:, 2] .+ 0.1 .* randn(rng, n)
        X[1:10, 1] .= missing
        X[5:7, 3] .= missing
        fit = bart_mia(X, y; ntrees = 5, nburn = 10, nsave = 10, seed = 1, impute_mean = true)
        # (Compared with a tolerance: the two sums may be reduced in different
        # orders on different processors; the fills below use the stored means.)
        @test fit.imputation_means ≈
            [sum(skipmissing(X[:, j])) / count(!ismissing, X[:, j]) for j in 1:3] rtol = 1.0e-14
        means = fit.imputation_means
        @test fit.names == ["x1", "x2", "x3"]
        @test !any(isnan, fit.design.X)
        @test fit.design.X[1, 1] == means[1] && fit.design.X[5, 3] == means[3]
        Xn = [missing 0.2 missing; 0.5 missing 0.3]
        filled = [means[1] 0.2 means[3]; 0.5 means[2] 0.3]
        @test predict(fit, Xn) == predict(fit, filled)
        @test predict(fit, Xn; draws = true) == predict(fit, filled; draws = true)
        @test occursin("mean-imputed", sprint(show, fit))
        # A table: columns matched by name (a reordered table is refused).
        tbl = (x1 = X[:, 1], x2 = X[:, 2], x3 = X[:, 3])
        tfit = bart_mia(tbl, y; ntrees = 5, nburn = 10, nsave = 10, seed = 1, impute_mean = true)
        @test predict(tfit, (x1 = [missing], x2 = [0.2], x3 = [0.4])) ==
            predict(tfit, (x1 = [means[1]], x2 = [0.2], x3 = [0.4]))
        @test_throws ArgumentError predict(tfit, (x2 = [0.2], x1 = [missing], x3 = [0.4]))
        # Errors: with indicators, and a column with no observed value.
        @test_throws ArgumentError bart_mia(X, y; impute_mean = true, missing_indicators = true)
        Xe = copy(X)
        Xe[:, 2] .= missing
        err = try
            bart_mia(Xe, y; impute_mean = true)
        catch e
            sprint(showerror, e)
        end
        @test occursin("x2 has no observed training value", err)
        # Round trip.
        loaded = BART._fit_from_document(deepcopy(BART._fit_document(fit)))
        @test loaded.imputation_means == means
        @test predict(loaded, Xn) == predict(fit, Xn)
    end

    @testset "proximity imputer: closed forms with fixed partitions" begin
        # One leaf: every missing value becomes the mean of the column's
        # observed values (all pairs are out of bag together in some tree).
        Z = [1.0 0.0; 2.0 NaN; 4.0 1.0; NaN 3.0; 7.0 5.0; 3.0 NaN]
        out = BART._rf_impute(
            OneLeafBackend(), Xoshiro(1), Z, [1.0, 2, 3, 4, 5, 6], false;
            iterations = 2, ntree = 300
        )
        @test out[[1, 2, 3, 5, 6], 1] == Z[[1, 2, 3, 5, 6], 1]
        @test isapprox(out[4, 1], (1 + 2 + 4 + 7 + 3) / 5; rtol = 1.0e-14)
        @test isapprox(out[2, 2], (0 + 1 + 3 + 5) / 4; rtol = 1.0e-14)
        @test isapprox(out[6, 2], (0 + 1 + 3 + 5) / 4; rtol = 1.0e-14)
        # Cells of a fixed partition (column 3): the mean of the observed
        # values in the missing row's cell; a row whose cell has no observed
        # value keeps its median start.
        Z = [1.0 0 1; 2.0 1 1; NaN 2 1; 10.0 3 2; 20.0 4 2; NaN 5 2; NaN 6 3; 5.0 7 4]
        b = CellBackend(3, 3, 2, Vector{Int}[])
        out = BART._rf_impute(
            b, Xoshiro(2), Z, collect(1.0:8.0), false; iterations = 1,
            ntree = 400
        )
        @test isapprox(out[3, 1], 1.5; rtol = 1.0e-14)
        @test isapprox(out[6, 1], 15.0; rtol = 1.0e-14)
        @test out[7, 1] == BART._mia_median([1.0, 2.0, 10.0, 20.0, 5.0])
        @test length(b.grown) == 400
        # Median start, and a complete matrix is returned unchanged.
        @test BART._mia_median([3.0, 1.0, 2.0]) == 2.0
        @test BART._mia_median([4.0, 1.0, 2.0, 3.0]) == 2.5
        @test BART._rf_impute(
            OneLeafBackend(), Xoshiro(1), [1.0 2; 3 4], [1.0, 2], false;
            iterations = 1, ntree = 1
        ) == [1.0 2; 3 4]
    end

    @testset "out-of-bag proximity: the package's normalisation" begin
        # Rows carry an identifier (column 2); the backend records each
        # tree's bootstrap rows, and the leaves alternate between two fixed
        # partitions (columns 1 and 3), so the expected proximity is a recount
        # of the trees in which both rows are out of bag.
        n = 12
        Z = hcat(Float64.(mod.(1:n, 3)), collect(1.0:n), Float64.(1:n .> 6))
        b = CellBackend(1, 3, 2, Vector{Int}[])
        targets = [2, 5, 11]
        prox = BART._oob_proximity(
            b, Xoshiro(9), Z, zeros(n), false, targets; ntree = 50,
            mtry = 1, min_leaf = 1
        )
        for (r, i) in enumerate(targets), k in 1:n
            both = 0
            same = 0
            for (t, rows) in enumerate(b.grown)
                (i in rows || k in rows) && continue
                cell = round.(Int, Z[:, isodd(t) ? 1 : 3])
                both += 1
                same += cell[i] == cell[k]
            end
            @test prox[r, k] == (both == 0 ? 0.0 : same / both)
        end
        @test all(prox[r, targets[r]] == 1.0 for r in eachindex(targets))
        @test any(p -> 0 < p < 1, prox)   # the normalisation is visible
    end

    @testset "chained imputer: order, update and stopping" begin
        # A forest predicting a constant: every missing value becomes it
        # (pass 2 changes nothing, pass 3 neither, and pass 2 is returned);
        # observed values never change.
        Z = [1.0 NaN 2; 2.0 3.0 NaN; 3.0 5.0 4; NaN 7.0 6]
        out = BART._miss_forest(ConstantBackend(), Xoshiro(1), Z; maxiter = 10, ntree = 3)
        @test out[1, 2] == 42.0 && out[2, 3] == 42.0 && out[4, 1] == 42.0
        @test out[.!isnan.(Z)] == Z[.!isnan.(Z)]
        # A tree that predicts its first feature: column 2 (one missing value)
        # is visited before column 1 (two), each predicted from the first of
        # the other usable columns at its current value. Pass 1: z[1,2] =
        # z[1,1] = 1; z[3,1], z[4,1] = z[.,2] = 6, 8. Pass 2 repeats it, the
        # change is 0 < the first pass's, pass 3 changes nothing again and the
        # second pass's matrix is returned.
        Z = [1.0 NaN; 2.0 4.0; NaN 6.0; NaN 8.0]
        out = BART._miss_forest(FirstFeatureBackend(), Xoshiro(1), Z; maxiter = 10, ntree = 2)
        @test out == [1.0 1.0; 2.0 4.0; 6.0 6.0; 8.0 8.0]
        # maxiter = 1 returns the first pass.
        @test BART._miss_forest(FirstFeatureBackend(), Xoshiro(1), Z; maxiter = 1, ntree = 2) ==
            out
        # A column missing everywhere is left alone and not used; a column
        # without another usable column keeps its observed mean.
        Z = [1.0 NaN; NaN NaN; 3.0 NaN]
        out = BART._miss_forest(FirstFeatureBackend(), Xoshiro(1), Z; maxiter = 5, ntree = 2)
        @test out[2, 1] == 2.0 && all(isnan, out[:, 2])
    end

    @testset "forest imputation with DecisionTree" begin
        rng = Xoshiro(2026)
        n = 150
        X = rand(rng, n, 4)
        X[:, 2] .= X[:, 1] .+ 0.01 .* randn(rng, n)   # x2 is nearly x1
        y = 5 .* X[:, 1] .+ X[:, 3] .+ 0.1 .* randn(rng, n)
        Xm = Matrix{Union{Missing, Float64}}(X)
        miss = 1:6:n
        Xm[miss, 1] .= missing
        fit = bart_mia(
            Xm, y; ntrees = 5, nburn = 10, nsave = 10, seed = 5, impute_forest = true,
            missing_indicators = true, forest_options = (ntree = 60, iterations = 2)
        )
        @test fit.names == ["x1", "x2", "x3", "x4", "x1_imp", "M_x1"]
        @test fit.imputed_sources == [1] && fit.indicator_sources == [1]
        copies = fit.design.X[:, 5]
        present = setdiff(1:n, miss)
        @test copies[present] == X[present, 1]
        @test all(isnan, fit.design.X[miss, 1])         # the original keeps its gaps
        @test fit.design.X[:, 6] == Float64.(in.(1:n, Ref(miss)))
        # The imputed values follow the truth (x1 is recoverable from x2 and y).
        err = copies[miss] .- X[miss, 1]
        @test sqrt(sum(abs2, err) / length(miss)) < 0.15
        # The seed reproduces the copies; another seed changes them.
        again = bart_mia(
            Xm, y; ntrees = 5, nburn = 10, nsave = 10, seed = 5,
            impute_forest = true, missing_indicators = true,
            forest_options = (ntree = 60, iterations = 2)
        )
        @test again.design.X[:, 5] == copies
        other = bart_mia(
            Xm, y; ntrees = 5, nburn = 10, nsave = 10, seed = 6,
            impute_forest = true, missing_indicators = true,
            forest_options = (ntree = 60, iterations = 2)
        )
        @test other.design.X[miss, 5] != copies[miss]
        # Prediction: copies of present values are the values; missing ones
        # come from the chained imputer, reproducibly by default and from the
        # rng when one is given.
        Xn = Matrix{Union{Missing, Float64}}(X[1:4, :])
        Xn[2, 1] = missing
        rows = BART._mia_new_rows(fit.design, Xn)
        @test rows[[1, 3, 4], 5] == X[[1, 3, 4], 1]
        @test isnan(rows[2, 1]) && rows[:, 6] == [0, 1, 0, 0]
        @test abs(rows[2, 5] - X[2, 1]) < 0.2
        @test isequal(BART._mia_new_rows(fit.design, Xn), rows)
        @test predict(fit, Xn) == predict(fit, Xn)
        r1 = BART._mia_new_rows(fit.design, Xn; rng = Xoshiro(1))
        r2 = BART._mia_new_rows(fit.design, Xn; rng = Xoshiro(2))
        @test r1[2, 5] != r2[2, 5]
        @test predict(fit, Xn; rng = Xoshiro(1)) == predict(fit, Xn; rng = Xoshiro(1))
        # A complete batch needs no imputation (copies equal the values, not 0).
        @test BART._mia_new_rows(fit.design, X[1:3, :])[:, 5] == X[1:3, 1]
        @test occursin("1 forest-imputed copies", sprint(show, fit))
        # Round trip through the saved format, prediction included.
        loaded = BART._fit_from_document(deepcopy(BART._fit_document(fit)))
        @test loaded.imputed_sources == [1]
        @test predict(loaded, Xn) == predict(fit, Xn)
        # Mean and forest together: originals mean-filled, copies from the
        # forest; at prediction the copies of missing values are imputed (not
        # the mean fill).
        both = bart_mia(
            Xm, y; ntrees = 5, nburn = 10, nsave = 10, seed = 5,
            impute_forest = true, impute_mean = true, forest_options = (ntree = 60, iterations = 2)
        )
        @test both.names == ["x1", "x2", "x3", "x4", "x1_imp"]
        @test both.design.X[:, 5] == copies
        brow = BART._mia_new_rows(both.design, Xn)
        @test brow[2, 1] == both.imputation_means[1]
        @test brow[2, 5] != both.imputation_means[1]
        # A probit outcome uses classification forests of the labels.
        labels = Int.(y .> BART._mia_median(y))
        pfit = bart_mia(
            Xm, labels; outcome = ProbitOutcome(), ntrees = 5, nburn = 10,
            nsave = 10, seed = 5, impute_forest = true,
            forest_options = (ntree = 40, iterations = 1)
        )
        @test pfit.names[end] == "x1_imp" && !any(isnan, pfit.design.X[:, end])
        # Nothing to impute: a warning, and no copy.
        @test_logs (:warn, r"no training predictor has a missing value") bart_mia(
            X, y;
            ntrees = 2, nburn = 1, nsave = 1, seed = 1, impute_forest = true
        )
        # Errors: a column with no observed value; bad options; no backend.
        Xe = copy(Xm)
        Xe[:, 4] .= missing
        @test_throws ArgumentError bart_mia(Xe, y; impute_forest = true)
        @test_throws ArgumentError bart_mia(
            Xm, y; impute_forest = true,
            forest_options = (trees = 3,)
        )
        @test_throws ArgumentError bart_mia(
            Xm, y; impute_forest = true,
            forest_options = (ntree = 0,)
        )
        saved = BART._FOREST_BACKEND[]
        try
            BART._FOREST_BACKEND[] = nothing
            msg = try
                bart_mia(Xm, y; impute_forest = true)
            catch e
                sprint(showerror, e)
            end
            @test occursin("import DecisionTree", msg)
        finally
            BART._FOREST_BACKEND[] = saved
        end
    end

    @testset "DecisionTree backend: leaves and predictions" begin
        backend = BART._forest_backend()
        X = [0.0 1.0; 1.0 0.0; 2.0 1.0; 3.0 0.0; 4.0 1.0; 5.0 0.0]
        y = [0.0, 0.0, 0.0, 10.0, 10.0, 10.0]
        tree = BART._forest_grow(backend, Xoshiro(1), X, y, false, 2, 1)
        @test BART._forest_predict(backend, tree, X) == y
        leaves = BART._forest_leaves(backend, tree, X)
        @test leaves[1] == leaves[2] == leaves[3] && leaves[4] == leaves[5] == leaves[6]
        @test leaves[1] != leaves[4]
        ctree = BART._forest_grow(backend, Xoshiro(1), X, [0.0, 0, 0, 1, 1, 1], true, 1, 1)
        @test BART._forest_predict(backend, ctree, X) == [0.0, 0, 0, 1, 1, 1]
    end
end
