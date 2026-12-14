# Backlog gap 31: parametric survival regression (`survival_regression`) and
# stepwise selection (`stepwise_survival`, the counterpart of R BART's
# `srstepwise`), src/survreg.jl.
#
# - Closed forms: the uncensored log-normal model is least squares on the log
#   times (coefficients, the scale RSS/n, the covariance σ²(A'A)⁻¹ and
#   1/(2n), the log-likelihood); the censored exponential model with an
#   intercept, or two groups, has β = log(T/d) and standard error 1/√d.
# - The analytic derivatives of every error law against central differences,
#   and the normal tail against BigFloat.
# - survival::survreg 3.8.6 on ten stored data sets
#   (test/fixtures/survreg-survival-3.8.6, test/reference/make_survreg_fixture.jl),
#   at atol = rtol = 1e-11.
# - Stepwise selection: against an independent least-squares implementation of
#   the classical procedure on uncensored log-normal data; invariance to the
#   column order; the engine's failure cases (one variable selected, one
#   candidate left) and its endless cycle now terminate; aliased columns;
#   refusals.

using StableRNGs: StableRNG
using LinearAlgebra: Symmetric, inv

@testset "Survival regression and stepwise selection (gap 31)" begin

    @testset "closed forms" begin
        rng = StableRNG(3101)
        n = 50
        X = randn(rng, n, 2)
        logt = 0.5 .+ X * [0.7, -0.3] .+ 0.4 .* randn(rng, n)
        t = exp.(logt)
        fit = survival_regression(X, t, ones(Int, n))
        A = hcat(ones(n), X)
        beta = A \ logt
        rss = sum(abs2, logt .- A * beta)
        sigma2 = rss / n
        @test isapprox(fit.coef, beta; rtol = 1.0e-11, atol = 1.0e-11)
        @test isapprox(fit.scale, sqrt(sigma2); rtol = 1.0e-11)
        @test isapprox(fit.vcov[1:3, 1:3], sigma2 .* inv(A' * A); rtol = 1.0e-10, atol = 1.0e-13)
        @test isapprox(fit.vcov[4, 4], 1 / (2n); rtol = 1.0e-10)
        @test maximum(abs, fit.vcov[1:3, 4]) <= 1.0e-12
        loglik = -n / 2 * log(2pi * sigma2) - n / 2 - sum(logt)
        @test isapprox(fit.loglikelihood, loglik; rtol = 1.0e-12)
        @test fit.stderror ≈ sqrt.([fit.vcov[j, j] for j in 1:3])
        @test fit.pvalue ≈ [BART.erfc(abs(z) / sqrt(2)) for z in fit.coef ./ fit.stderror]
        # The Gaussian model on the log times is the same fit without the Jacobian.
        g = survival_regression(X, logt, ones(Int, n); distribution = :gaussian)
        @test isapprox(g.coef, fit.coef; rtol = 1.0e-11, atol = 1.0e-12)
        @test isapprox(g.loglikelihood, fit.loglikelihood + sum(logt); rtol = 1.0e-12)
        @test nobs(fit) == n && fit.nevents == n && !fit.fixed_scale

        # Censored exponential, intercept only: β = log(T/d), se = 1/√d,
        # log-likelihood d log(d/T) - d.
        times = rand(rng, 30) .* 5 .+ 0.1
        status = Int.(rand(rng, 30) .< 0.6)
        T, d = sum(times), sum(status)
        e = survival_regression(nothing, times, status; distribution = :exponential)
        @test e.fixed_scale && e.scale == 1.0
        @test isapprox(only(e.coef), log(T / d); rtol = 1.0e-12)
        @test isapprox(only(e.stderror), 1 / sqrt(d); rtol = 1.0e-10)
        @test isapprox(e.loglikelihood, d * log(d / T) - d; rtol = 1.0e-12)
        # Two groups: the contrast is log(T1/d1) - log(T0/d0), with standard
        # error sqrt(1/d0 + 1/d1).
        group = Float64.(rand(rng, 30) .< 0.5)
        T0, T1 = sum(times[group .== 0]), sum(times[group .== 1])
        d0, d1 = sum(status[group .== 0]), sum(status[group .== 1])
        e2 = survival_regression(group, times, status; distribution = :exponential)
        @test isapprox(e2.coef, [log(T0 / d0), log(T1 / d1) - log(T0 / d0)]; rtol = 1.0e-11)
        @test isapprox(e2.stderror[2], sqrt(1 / d0 + 1 / d1); rtol = 1.0e-10)
        # Rayleigh is the Weibull with scale 1/2.
        r = survival_regression(group, times, status; distribution = :rayleigh)
        @test r.scale == 0.5 && r.fixed_scale
    end

    @testset "analytic derivatives and tails" begin
        for family in (:extreme, :normal, :logistic), event in (true, false),
                z in (-30.0, -3.0, -0.4, 0.0, 0.7, 2.5, 8.0, 35.0)
            family === :extreme && z > 5 && continue
            l, g, h = BART._survreg_terms(family, z, event)
            step = 1.0e-5
            lp = first(BART._survreg_terms(family, z + step, event))
            lm = first(BART._survreg_terms(family, z - step, event))
            gp = BART._survreg_terms(family, z + step, event)[2]
            gm = BART._survreg_terms(family, z - step, event)[2]
            @test isapprox(g, (lp - lm) / (2step); rtol = 1.0e-6, atol = 1.0e-7)
            @test isapprox(h, (gp - gm) / (2step); rtol = 1.0e-6, atol = 1.0e-7)
        end
        # The normal upper tail and hazard in BigFloat.
        setprecision(BigFloat, 256) do
            for z in (-12.0, -2.0, 0.0, 1.0, 6.0, 30.0, 200.0)
                upper = BART.erfc(big(z) / sqrt(big(2))) / 2
                logS, m = BART._normal_upper(z)
                @test isapprox(logS, Float64(log(upper)); rtol = 1.0e-13)
                @test isapprox(
                    m, Float64(exp(-big(z)^2 / 2) / sqrt(2 * big(pi)) / upper);
                    rtol = 1.0e-13
                )
            end
        end
        # The gradient and Hessian of the log-likelihood against differences.
        rng = StableRNG(3102)
        A = hcat(ones(20), randn(rng, 20))
        y = randn(rng, 20)
        event = Vector{Bool}(rand(rng, 20) .< 0.7)
        for family in (:extreme, :normal, :logistic)
            θ = [0.2, -0.3, log(0.8)]
            _, g, H = BART._survreg_eval(A, y, event, family, θ, nothing)
            for j in 1:3
                δ = zeros(3)
                δ[j] = 1.0e-6
                lp, gp, _ = BART._survreg_eval(A, y, event, family, θ .+ δ, nothing)
                lm, gm, _ = BART._survreg_eval(A, y, event, family, θ .- δ, nothing)
                @test isapprox(g[j], (lp - lm) / 2.0e-6; rtol = 1.0e-6, atol = 1.0e-6)
                @test isapprox(H[:, j], (gp .- gm) ./ 2.0e-6; rtol = 1.0e-5, atol = 1.0e-5)
            end
        end
    end

    @testset "survival::survreg 3.8.6 fixtures" begin
        fixture = JSON.parsefile(
            joinpath(
                _TESTDIR, "fixtures", "survreg-survival-3.8.6",
                "fixture.json"
            )
        )
        @test length(fixture["cases"]) == 10
        for (id, case) in sort(collect(fixture["cases"]); by = first)
            X = isempty(case["X"]) ? nothing :
                reduce(hcat, [Float64.(column) for column in case["X"]])
            fit = survival_regression(
                X, Float64.(case["time"]), Int.(case["status"]);
                distribution = Symbol(case["distribution"])
            )
            se = fit.fixed_scale ? fit.stderror : vcat(fit.stderror, sqrt(fit.vcov[end, end]))
            @test isapprox(fit.coef, Float64.(case["coef"]); atol = 1.0e-11, rtol = 1.0e-11)
            @test isapprox(fit.scale, case["scale"]; atol = 1.0e-11, rtol = 1.0e-11)
            @test isapprox(fit.loglikelihood, case["loglik"]; atol = 1.0e-11, rtol = 1.0e-11)
            @test isapprox(se, Float64.(case["stderror"]); atol = 1.0e-11, rtol = 1.0e-11)
        end
    end

    # An independent implementation of the classical procedure for uncensored
    # log-normal data, where the maximum-likelihood Wald test is least squares
    # with the variance RSS/n.
    function ols_pvalue(Xc, logt, columns)
        n = length(logt)
        A = hcat(ones(n), Xc[:, columns])
        beta = A \ logt
        sigma2 = sum(abs2, logt .- A * beta) / n
        se = sqrt.(sigma2 .* [inv(A' * A)[j, j] for j in 1:size(A, 2)])
        return [BART.erfc(abs(b / s) / sqrt(2)) for (b, s) in zip(beta, se)][2:end]
    end
    function ols_stepwise(Xc, logt, enter, stay)
        p = size(Xc, 2)
        selected, removed_last, seen = Int[], 0, Set([Int[]])
        while true
            candidates = setdiff(1:p, selected)
            isempty(candidates) && return selected
            pv = [last(ols_pvalue(Xc, logt, vcat(selected, c))) for c in candidates]
            best = candidates[argmin(pv)]
            (minimum(pv) < enter && best != removed_last) || return selected
            push!(selected, best)
            while !isempty(selected)
                q = ols_pvalue(Xc, logt, selected)
                maximum(q) >= stay || break
                removed_last = selected[argmax(q)]
                deleteat!(selected, argmax(q))
            end
            sort(selected) in seen && return selected
            push!(seen, sort(selected))
        end
    end

    @testset "stepwise: classical procedure, order invariance" begin
        for seed in 1:12
            rng = StableRNG(3110 + seed)
            n, p = 120, 6
            Xc = randn(rng, n, p)
            beta = [0.5, 0.25, 0.0, 0.15, 0.0, -0.3]
            logt = 1.0 .+ Xc * beta .+ randn(rng, n)
            for (enter, stay) in ((0.15, 0.15), (0.3, 0.3), (0.05, 0.1))
                s = stepwise_survival(Xc, exp.(logt), ones(Int, n); enter = enter, stay = stay)
                @test s.selected == ols_stepwise(Xc, logt, enter, stay)
                @test s.fit.coef ≈ survival_regression(
                    Xc[:, s.selected], exp.(logt),
                    ones(Int, n)
                ).coef
                # Order invariance: the same columns whatever the column order.
                perm = BART._shuffle_indices(StableRNG(seed), p)
                t2 = stepwise_survival(
                    Xc[:, perm], exp.(logt), ones(Int, n); enter = enter,
                    stay = stay
                )
                @test sort(perm[t2.selected]) == sort(s.selected)
                @test s.termination in (:no_entry, :no_candidates, :reentry, :repeated_set)
                @test all(
                    step -> step.action === :enter ? step.pvalue < enter :
                        step.pvalue >= stay, s.steps
                )
            end
        end
    end

    @testset "stepwise: the engine's failures do not occur" begin
        # Review run 3a: two strong columns and a null one; the engine fails
        # whenever the null column does not enter. Here it returns.
        for seed in 1:6
            rng = StableRNG(3120 + seed)
            n = 300
            a, b, c = randn(rng, n), randn(rng, n), randn(rng, n)
            logt = a .+ 0.6 .* b .+ randn(rng, n)
            logc = log.(-log.(rand(rng, n)) ./ 0.2)
            times = exp.(min.(logt, logc))
            status = Int.(logt .<= logc)
            s = stepwise_survival(hcat(a, b, c), times, status)
            @test 1 in s.selected && 2 in s.selected
            # Review run 3b, with a fourth (null) column: the engine alternates
            # {a}, {b, a} for ever in some seeds. Here every call stops.
            d = randn(rng, n)
            s4 = stepwise_survival(hcat(a, b, c, d), times, status)
            @test 1 in s4.selected && 2 in s4.selected
        end
        # One candidate column and one selected; no candidate left.
        rng = StableRNG(3130)
        n = 80
        x = randn(rng, n)
        times = exp.(2 .* x .+ 0.5 .* randn(rng, n))
        one = stepwise_survival(reshape(x, n, 1), times, ones(Int, n))
        @test one.selected == [1] && one.termination === :no_candidates
        w = randn(StableRNG(3131), n)
        two = stepwise_survival(hcat(x, w), times, ones(Int, n); enter = 1.0e-6)
        @test two.selected == [1] && two.termination === :no_entry
        # A pure-noise outcome: nothing enters; an empty selection.
        none = stepwise_survival(
            hcat(w, randn(StableRNG(3132), n)),
            exp.(randn(StableRNG(3133), n)), ones(Int, n); enter = 1.0e-4
        )
        @test isempty(none.selected) && none.termination === :no_entry
        @test length(none.fit.coef) == 1
        # enter above stay: a column that enters and is removed at once is not
        # re-entered (Efroymson's rule), so the procedure stops.
        rng = StableRNG(3134)
        x1 = randn(rng, n)
        x2 = randn(rng, n)
        logt = x1 .+ 0.2 .* x2 .+ randn(rng, n)
        p2 = last(ols_pvalue(hcat(x1, x2), logt, [1, 2]))
        s = stepwise_survival(
            hcat(x1, x2), exp.(logt), ones(Int, n); enter = 0.99,
            stay = p2 / 2
        )
        @test s.termination in (:reentry, :repeated_set) && s.selected == [1]
        @test any(step -> step.action === :remove && step.variable == 2, s.steps)
        @test occursin("StepwiseSelection", sprint(show, s))
    end

    @testset "aliased columns and refusals" begin
        rng = StableRNG(3140)
        n = 60
        x1, x2 = randn(rng, n), randn(rng, n)
        times = exp.(x1 .+ 0.5 .* x2 .+ 0.5 .* randn(rng, n))
        s = stepwise_survival(hcat(x1, x2, x1 .+ x2), times, ones(Int, n))
        @test sort(s.selected) in ([1, 2], [1, 3], [2, 3]) && !isempty(s.aliased)
        @test_throws ArgumentError survival_regression(hcat(x1, 2 .* x1), times, ones(Int, n))
        @test_throws ArgumentError survival_regression(x1, times, zeros(Int, n))
        @test_throws ArgumentError survival_regression(x1, -times, ones(Int, n))
        @test_throws ArgumentError survival_regression(x1, times, fill(2, n))
        @test_throws ArgumentError survival_regression(
            x1, times, ones(Int, n);
            distribution = :cox
        )
        @test_throws ArgumentError survival_regression(
            vcat(x1[1:(end - 1)], NaN), times,
            ones(Int, n)
        )
        @test_throws ArgumentError survival_regression(x1[1:10], times, ones(Int, n))
        @test_throws ArgumentError stepwise_survival(nothing, times, ones(Int, n))
        @test_throws ArgumentError stepwise_survival(x1, times, ones(Int, n); enter = 0)
        @test_throws ArgumentError stepwise_survival(x1, times, ones(Int, n); stay = 1.5)
        message = sprint(
            showerror, try
                survival_regression(
                    x1, times, ones(Int, n);
                    distribution = :cox
                )
            catch err
                err
            end
        )
        @test occursin(":cox", message)
        # A covariate that separates the events from the censored rows has no
        # maximum-likelihood estimate: an error, not a silent value.
        sep = Float64.(1:20)
        status = Int.(sep .<= 10)
        @test_throws BART.NumericalStateError survival_regression(
            Float64.(status .== 1),
            sep, status; distribution = :weibull
        )
        @test occursin(
            "SurvivalRegressionFit(lognormal",
            sprint(show, survival_regression(x1, times, ones(Int, n)))
        )
    end
end
