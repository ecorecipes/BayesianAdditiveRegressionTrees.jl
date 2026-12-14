# M8: time-to-event models (src/survival.jl).
#
# - Expansions against the black-box observations recorded in the approved
#   specification (design note specs/bart-r-survival, observations 1 to 3
#   and 8) and against further black-box runs of R BART 2.9.10's
#   surv.pre.bart, crisk.pre.bart and recur.pre.bart made in the M8 session
#   (outputs copied below as literals).
# - The likelihood identities that make independent binary fits exact: for
#   arbitrary hazards, the sum of the person-time Bernoulli log likelihoods
#   equals the discrete-time survival log likelihood; likewise for the two
#   competing-risk constructions. S + F1 + F2 = 1 draw by draw.
# - The accelerated failure time sampler against the exact posterior of tiny
#   one-tree problems with censoring and with standard-deviation multipliers
#   (m8_aft_reference.jl): tree frequencies, the noise variance and the
#   function at probes, batch means, 5 standard errors.
# - Survival, hazard, cumulative incidence and intensity functions against
#   their definitions applied to the component fits' draws; refusals.

using StableRNGs: StableRNG
using SpecialFunctions: erfc

function m8s_batch_series(series::AbstractMatrix)
    estimate, mcse = m3_batch_summary(series)
    return estimate, mcse
end

@testset "Time-to-event models" begin
    @testset "expansions match the recorded black-box outputs" begin
        # Observation 1 (the paper's three-subject example).
        e = survival_expansion([2.5, 1.5, 3.0], [1, 1, 0], reshape([10.0, 20, 30], 3, 1))
        @test e.times == [1.5, 2.5, 3.0]
        @test e.y == [0, 1, 1, 0, 0, 0]
        @test e.X == [1.5 10; 2.5 10; 1.5 20; 1.5 30; 2.5 30; 3.0 30]
        @test e.subject == [1, 1, 2, 3, 3, 3] && e.index == [1, 2, 1, 1, 2, 3]
        @test e.design([7.0; 8.0;;]) == [1.5 7; 2.5 7; 3.0 7; 1.5 8; 2.5 8; 3.0 8]
        # Observation 2: K = 2 rounds the times up to the quantile grid.
        k2 = survival_expansion([2.5, 1.5, 3.0, 0.7], [1, 1, 1, 1]; K = 2)
        @test k2.times == [2.0, 3.0]
        # Session black-box run: K = 3 on six times.
        k3 = survival_expansion([2.5, 1.5, 3.0, 0.7, 4.2, 1.1], [1, 1, 0, 1, 1, 0]; K = 3)
        @test k3.times ≈ [1.366666666666667, 2.666666666666667, 4.2]
        @test k3.y == [0, 1, 0, 1, 0, 0, 0, 1, 0, 0, 1, 0]
        @test k3.X[:, 1] ≈ k3.times[[1, 2, 1, 2, 1, 2, 3, 1, 1, 2, 3, 1]]
        # Observation 3: events beyond the last grid point become censorings.
        ev = survival_expansion([2.5, 1.5, 3.0], [1, 1, 1]; events = [1.0, 2.0])
        @test ev.times == [1.0, 2.0] && ev.y == [0, 0, 0, 1, 0, 0]
        @test ev.X[:, 1] == [1.0, 2.0, 1.0, 2.0, 1.0, 2.0]
        # Recurrent events (session black-box run of recur.pre.bart).
        r = recurrent_expansion(
            [3.0 8.0 9.0; 3.0 4.0 NaN], [1 1 0; 0 1 0],
            reshape([5.0, 6.0], 2, 1)
        )
        @test r.times == [3.0, 4.0, 8.0, 9.0]
        @test hcat(r.y, r.X) == [
            1 3 3 0 5; 0 4 1 1 5; 1 8 5 1 5; 0 9 1 2 5; 0 3 3 0 6;
            1 4 4 0 6
        ]
        @test r.test == [
            3 3 0 5; 4 1 1 5; 8 5 1 5; 9 1 2 5; 3 3 0 6; 4 4 0 6; 8 4 1 6;
            9 5 1 6
        ]
        # Observation 8: the paper's example with event end times. R BART's
        # sojourn time is measured from the start of the last event.
        times = [3.0 8.0 9.0; 4.0 12.0 NaN]
        delta = [1 1 0; 1 0 0]
        tstop = [7.0 0.0 0.0; 7.0 0.0 0.0]
        start = recurrent_expansion(times, delta; tstop = tstop, sojourn = :since_event_start)
        @test start.times == [3.0, 4.0, 7.0, 8.0, 9.0, 12.0]
        @test hcat(start.y, start.X) == [
            1 3 3 0; 1 8 5 1; 0 9 1 2; 0 3 3 0; 1 4 4 0; 0 8 4 1;
            0 9 5 1; 0 12 8 1
        ]
        @test length(recurrent_expansion(times, delta).y) == 9
        # The paper's definition measures from the end of the last event.
        finish = recurrent_expansion(times, delta; tstop = tstop)
        @test finish.X[:, 2] == [3, 1, 1, 3, 4, 1, 2, 5]
        # Refusals.
        @test_throws "status must hold 0 or 1" survival_expansion([1.0, 2.0], [1, 2])
        @test_throws "positive finite times" survival_expansion([0.0, 2.0], [1, 1])
        @test_throws "at most one of K and events" survival_expansion(
            [1.0, 2.0], [1, 1];
            K = 2, events = [1.0]
        )
        @test_throws "events must be distinct" survival_expansion(
            [1.0, 2.0], [1, 1];
            events = [1.0, 1.0]
        )
        @test_throws "sojourn must be one of" recurrent_expansion(
            times, delta;
            sojourn = :since_start
        )
        @test_throws "tstop must be 0" recurrent_expansion(
            times, delta;
            tstop = [2.0 0 0; 0 0 0]
        )
    end

    @testset "likelihoods factorize into the binary likelihoods" begin
        rng = StableRNG(82)
        n, K = 40, 6
        grid = collect(1.0:K)
        s = rand(rng, 1:K, n)
        status = rand(rng, 0:2, n)
        bern(y, p) = y == 1 ? log(p) : log(1 - p)
        # Survival with one cause: hazards h[i, j] for subject i at time j.
        h = rand(rng, n, K) .* 0.6
        e = survival_expansion(grid[s], Int.(status .> 0))
        direct = sum(
            begin
                prefix = sum(log(1 - h[i, l]) for l in 1:(s[i] - 1); init = 0.0)
                status[i] > 0 ? prefix + log(h[i, s[i]]) : prefix + log(1 - h[i, s[i]])
            end for i in 1:n
        )
        @test isapprox(
            direct, sum(
                bern(e.y[r], h[e.subject[r], e.index[r]])
                    for r in eachindex(e.y)
            ); rtol = 1.0e-12
        )
        # Cause-specific: p1, p2; an event of cause 2 at j has the factor
        # S(t_{j-1}) (1 - p1_j) p2_j.
        p1 = rand(rng, n, K) .* 0.5
        p2 = rand(rng, n, K) .* 0.5
        direct = sum(
            begin
                prefix = sum(log((1 - p1[i, l]) * (1 - p2[i, l])) for l in 1:(s[i] - 1); init = 0.0)
                j = s[i]
                status[i] == 1 ? prefix + log(p1[i, j]) :
                    status[i] == 2 ? prefix + log((1 - p1[i, j]) * p2[i, j]) :
                    prefix + log((1 - p1[i, j]) * (1 - p2[i, j]))
            end for i in 1:n
        )
        first = survival_expansion(grid[s], Int.(status .== 1))
        second = survival_expansion(grid[s], Int.(status .== 2))
        keep = findall(==(0), first.y)
        binary = sum(
            bern(first.y[r], p1[first.subject[r], first.index[r]])
                for r in eachindex(first.y)
        ) +
            sum(bern(second.y[r], p2[second.subject[r], second.index[r]]) for r in keep)
        @test isapprox(direct, binary; rtol = 1.0e-12)
        # Any cause, then the cause: p, pi.
        p = rand(rng, n, K) .* 0.5
        q = rand(rng, n, K)
        direct = sum(
            begin
                prefix = sum(log(1 - p[i, l]) for l in 1:(s[i] - 1); init = 0.0)
                j = s[i]
                status[i] == 1 ? prefix + log(p[i, j] * q[i, j]) :
                    status[i] == 2 ? prefix + log(p[i, j] * (1 - q[i, j])) :
                    prefix + log(1 - p[i, j])
            end for i in 1:n
        )
        any = survival_expansion(grid[s], Int.(status .> 0))
        binary = sum(bern(any.y[r], p[any.subject[r], any.index[r]]) for r in eachindex(any.y)) +
            sum(bern(Int(status[i] == 1), q[i, s[i]]) for i in 1:n if status[i] > 0)
        @test isapprox(direct, binary; rtol = 1.0e-12)
    end

    @testset "survival and incidence functions from the draws" begin
        times = [1.0, 2.0, 2.0, 3.0, 4.0, 4.0, 5.0, 6.0, 6.0, 7.0, 7.0, 8.0]
        status = [1, 2, 0, 1, 2, 1, 0, 2, 1, 1, 2, 0]
        x = reshape([0.0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1], 12, 1)
        common = (ntrees = 5, nburn = 30, nsave = 25, nchains = 2, seed = 9)
        fit = bart_survival(times, Int.(status .> 0), x; outcome = LogitOutcome(), common...)
        @test fit.fit.model isa LogitModelConfig && fit.times == unique(sort(times))
        xn = [0.0; 1.0;;]
        hazard = hazard_function(fit, xn; draws = true)
        @test hazard[:, :, 2, :] ≈ reshape(
            predict(
                fit.fit, hcat(fit.times, fill(1.0, 8));
                draws = true
            ), 25, 2, 8
        )
        S = survival_function(fit, xn; draws = true)
        @test S ≈ cumprod(1 .- hazard; dims = 4)
        @test survival_function(fit, xn) ≈ dropdims(sum(S; dims = (1, 2)); dims = (1, 2)) ./ 50
        @test_throws "covariate columns" survival_function(fit, [0.0 1.0])
        @test occursin("SurvivalFit(logit", sprint(show, fit))
        for construction in (:cause_specific, :any_cause)
            cr = bart_competing_risks(times, status, x; construction = construction, common...)
            r = cumulative_incidence(cr, xn; draws = true)
            @test maximum(abs, r.survival .+ r.cif1 .+ r.cif2 .- 1) < 1.0e-12
            h1 = hazard_function(SurvivalFit(cr.fit1, cr.times, 1), xn; draws = true)
            h2 = hazard_function(SurvivalFit(cr.fit2, cr.times, 1), xn; draws = true)
            S = construction === :cause_specific ? cumprod((1 .- h1) .* (1 .- h2); dims = 4) :
                cumprod(1 .- h1; dims = 4)
            @test r.survival ≈ S
            previous = cat(ones(25, 2, 2, 1), S[:, :, :, 1:(end - 1)]; dims = 4)
            F1 = construction === :cause_specific ? cumsum(previous .* h1; dims = 4) :
                cumsum(previous .* h1 .* h2; dims = 4)
            @test r.cif1 ≈ F1
            if construction === :cause_specific
                @test size(cr.fit2.data.bins, 1) ==
                    count(==(0), survival_expansion(times, Int.(status .== 1)).y)
            else
                @test size(cr.fit2.data.bins, 1) == count(>(0), status)
            end
        end
        @test_throws "status must hold 0, 1 or 2" bart_competing_risks(
            times, status .+ 1;
            common...
        )
        @test_throws "construction must be one of" bart_competing_risks(
            times, status;
            construction = :fine_gray, common...
        )
        # Recurrent events: intensities from the event probabilities.
        rtimes = [1.0 3.0 6.0; 2.0 5.0 NaN; 2.0 4.0 7.0; 1.0 6.0 NaN]
        rdelta = [1 1 0; 1 0 0; 1 1 0; 1 0 0]
        rec = bart_recurrent(rtimes, rdelta; common...)
        out = cumulative_intensity(rec; draws = true)
        widths = diff(vcat(0.0, rec.times))
        @test out.intensity ≈ out.probability ./ reshape(widths, 1, 1, 1, :)
        @test out.cumulative ≈ cumsum(out.probability; dims = 4)
        @test out.probability[:, :, 1, :] ≈ reshape(
            predict(
                rec.fit, rec.test[1:7, :];
                draws = true
            ), 25, 2, 7
        )
        @test_throws "whole blocks" cumulative_intensity(rec, rec.test[1:5, :])
        @test_throws "retain must keep :trees" bart_survival(
            times, Int.(status .> 0);
            retain = :fitted, common...
        )
    end

    @testset "accelerated failure time: exact posterior, case $case" for case in 1:2
        X = reshape([0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0], 9, 1)
        times = [1.2, 0.8, 2.0, 2.5, 1.9, 3.1, 0.9, 1.4, 1.1]
        status = [1, 0, 1, 1, 1, 0, 0, 1, 1]
        w = case == 1 ? ones(9) : [1.0, 2.0, 0.5, 1.0, 1.5, 1.0, 0.8, 1.0, 1.2]
        probes = reshape([-1.0, 1.4, 5.0], 3, 1)
        y = log.(times)
        o = sum(y) / 9
        range = maximum(y) - minimum(y)
        k, alpha, beta, sigest = 1.0, 0.95, 1.0, 0.4
        build(seed) = BARTSampler(
            X, y; response_transform = ResponseTransform{Float64}(
                o,
                range
            ), k = k, alpha = alpha, beta = beta, sigest = sigest, ntrees = 1,
            weights = case == 1 ? nothing : w, weight_convention = :sd_multiplier, seed = seed
        )
        model = build(0).model
        support = TreeReference.Support(
            X, deepcopy(build(0).data.cutpoints), alpha, beta,
            nothing, 1, ones(1)
        )
        ystar = (y .- o) ./ range
        reference = AFTReference.posterior(
            support, ystar, status .== 1, w, 0.25 / k^2, 3.0,
            model.lambda, probes
        )
        fine = AFTReference.posterior(
            support, ystar, status .== 1, w, 0.25 / k^2, 3.0,
            model.lambda, probes; nodes = 80, vnodes = 400
        )
        @test maximum(abs, reference.probabilities .- fine.probabilities) < 1.0e-8
        @test abs(reference.mean_v - fine.mean_v) < 1.0e-8
        exact = vcat(reference.probabilities, reference.mean_v, reference.probe_mean)
        tree_index = Dict(TreeReference.key(t) => i for (i, t) in enumerate(reference.trees))
        ntrees_support = length(reference.trees)
        censored = findall(==(0), status)
        worst = 0.0
        for seed in 1:2
            sampler = build(seed)
            completed = copy(y)
            for _ in 1:1_000
                BART._aft_sweep!(sampler, y, censored, w, completed)
            end
            means = zeros(60, length(exact))
            for batch in 1:60, _ in 1:2_000
                BART._aft_sweep!(sampler, y, censored, w, completed)
                means[batch, tree_index[tree_key(sampler.trees[1].tree)]] += 1
                means[batch, ntrees_support + 1] += sampler.sigma2
                f = (predict(sampler, probes) .- o) ./ range
                for q in 1:3
                    means[batch, ntrees_support + 1 + q] += f[q]
                end
            end
            means ./= 2_000
            @test validate_sampler(sampler)
            @test all(completed[censored] .>= y[censored])
            estimate, mcse = m3_batch_summary(means)
            for j in eachindex(exact)
                @test mcse[j] < 0.02
                exact[j] > 1.0e-3 && @test mcse[j] > 0
                z = abs(estimate[j] - exact[j]) / max(mcse[j], 1.0e-12)
                worst = max(worst, z)
                @test z <= 5
            end
        end
        REFERENCE_MODE.progress && println(
            stderr, "  AFT exact, case ", case, ": worst |z| ",
            round(worst; digits = 2)
        )
    end

    @testset "accelerated failure time: fit and survival function" begin
        x = collect(0.05:0.05:2.0)
        times = exp.(0.5 .* x .+ 0.1 .* sin.(7 .* x))
        status = [isodd(i) ? 1 : 0 for i in 1:40]
        fit = bart_aft(
            times, status, reshape(x, 40, 1); ntrees = 10, nburn = 30, nsave = 20,
            nchains = 2, seed = 3
        )
        @test fit.offset ≈ sum(log.(times)) / 40
        @test fit.grid == sort(times)       # 40 distinct times, at most min(n, 100)
        @test length(
            bart_aft(
                times, status, reshape(x, 40, 1); K = 10, ntrees = 5,
                nburn = 2, nsave = 2, seed = 1
            ).grid
        ) == 10
        @test fit.fit.y == log.(times)
        @test size(fit.fit.sigma) == (20, 2)
        @test fit.model_fingerprint != fit.fit.model_fingerprint
        xn = [0.3; 1.7;;]
        S = survival_function(fit, xn; draws = true, times = [0.8, 1.5])
        mean = predict(fit.fit, xn; draws = true)
        for d in (1, 7), c in (1, 2), h in (1, 2), (j, t) in enumerate((0.8, 1.5))
            @test S[d, c, h, j] ≈ erfc(
                (log(t) - mean[d, c, h]) / fit.fit.sigma[d, c] /
                    sqrt(2)
            ) / 2
        end
        again = bart_aft(
            times, status, reshape(x, 40, 1); ntrees = 10, nburn = 30, nsave = 20,
            nchains = 2, seed = 3
        )
        @test isequal(again.fit.sigma, fit.fit.sigma)
        @test occursin("AFTFit(40 subjects, 20 censored", sprint(show, fit))
        @test_throws "not an option of bart_aft" bart_aft(
            times, status, reshape(x, 40, 1);
            outcome = ProbitOutcome()
        )
        @test_throws "status must hold 0 or 1" bart_aft(times, status .+ 1, reshape(x, 40, 1))
    end

    @testset "accelerated failure time: tau_numerator (abart's tau.num, gap 27)" begin
        x = collect(0.05:0.05:2.0)
        times = exp.(0.5 .* x .+ 0.1 .* sin.(7 .* x))
        status = [isodd(i) ? 1 : 0 for i in 1:40]
        X = reshape(x, 40, 1)
        run = (ntrees = 10, nburn = 30, nsave = 20, nchains = 2, seed = 27)
        default = bart_aft(times, status, X; run...)
        y = log.(times)
        range = maximum(y) - minimum(y)
        # Half the range is the default leaf scale exactly (scaling by two is
        # exact), so the fit is the default one draw for draw.
        same = bart_aft(times, status, X; tau_numerator = range / 2, run...)
        @test same.fit.data.transform == default.fit.data.transform
        @test same.fit.sigma == default.fit.sigma
        @test same.fit.fitted_mean == default.fit.fitted_mean
        @test same.model_fingerprint == default.model_fingerprint
        for tau in (0.3, 1.5)
            fit = bart_aft(times, status, X; tau_numerator = tau, k = 2.0, run...)
            model = fit.fit.model
            @test fit.fit.data.transform.scale == 2tau
            @test model.response_scale == 2tau
            # The leaf standard deviation in log-time units is tau / (k sqrt(m)).
            @test model.response_scale * sqrt(0.25 / (model.k^2 * model.ntrees)) ≈
                tau / (2.0 * sqrt(10)) rtol = 1.0e-14
            # The noise prior in log-time units is unchanged: the same sigest,
            # and lambda * scale^2 equal to the default's.
            @test fit.fit.sigest == default.fit.sigest
            @test model.lambda * model.response_scale^2 ≈
                default.fit.model.lambda * default.fit.model.response_scale^2 rtol = 1.0e-12
            @test fit.model_fingerprint != default.model_fingerprint
            @test fit.offset == default.offset && fit.grid == default.grid
            @test all(isfinite, survival_function(fit, [0.5;;]))
        end
        @test_throws "tau_numerator must be positive" bart_aft(
            times, status, X;
            tau_numerator = 0.0, run...
        )
        @test_throws "tau_numerator must be positive" bart_aft(
            times, status, X;
            tau_numerator = -1, run...
        )
    end

    @testset "competing risks with component fits of different bin types" begin
        # 300 distinct covariate values give the first model more than 255
        # cutpoints (UInt16 bins); the 30 subjects with an event give the
        # cause model fewer (UInt8). Both constructions must accept that.
        rng = StableRNG(2026112911)
        x = reshape(rand(rng, 300), 300, 1)
        times = 1 .+ rand(rng, 1:4, 300) .+ 0.0
        status = [i <= 30 ? 1 + i % 2 : 0 for i in 1:300]
        for construction in (:any_cause, :cause_specific)
            fit = bart_competing_risks(
                times, status, x; construction = construction,
                ntrees = 3, nburn = 2, nsave = 2, seed = 1
            )
            construction === :any_cause &&
                @test eltype(fit.fit1.data.bins) != eltype(fit.fit2.data.bins)
            r = cumulative_incidence(fit, [0.5;;]; draws = true)
            @test all(r.survival .+ r.cif1 .+ r.cif2 .≈ 1)
        end
    end

    @testset "time-dependent covariates match the recorded black-box outputs" begin
        # Black-box runs of surv.pre.bart (BART 2.9.10) with ztimes and zdelta,
        # M8 follow-up session; outputs copied as literals. Columns of X:
        # a covariate, the covariate event time u, its indicator e.
        times, status = [2.5, 1.5, 3.0], [1, 1, 0]
        X = [0.1 1.0 1.0; 0.2 5.0 0.0; 0.3 2.0 1.0]
        e = survival_expansion(times, status, X; time_dependent = 2 => 3)
        @test e.y == [0, 1, 1, 0, 0, 0]
        @test e.X == [
            1.5 0.1 0.5 1; 2.5 0.1 1.5 1; 1.5 0.2 1.5 0; 1.5 0.3 1.5 0;
            2.5 0.3 0.5 1; 3.0 0.3 1.0 1
        ]
        @test e.design(X) == [
            1.5 0.1 0.5 1; 2.5 0.1 1.5 1; 3.0 0.1 2.0 1; 1.5 0.2 1.5 0;
            2.5 0.2 2.5 0; 3.0 0.2 3.0 0; 1.5 0.3 1.5 0; 2.5 0.3 0.5 1; 3.0 0.3 1.0 1
        ]
        # Two pairs act on their own columns.
        X2 = hcat(X, [2.0, 1.0, 4.0], [1.0, 1.0, 1.0])
        e2 = survival_expansion(times, status, X2; time_dependent = [2 => 3, 4 => 5])
        @test e2.X == [
            1.5 0.1 0.5 1 1.5 0; 2.5 0.1 1.5 1 0.5 1; 1.5 0.2 1.5 0 0.5 1;
            1.5 0.3 1.5 0 1.5 0; 2.5 0.3 0.5 1 2.5 0; 3.0 0.3 1.0 1 3.0 0
        ]
        # u at a grid time switches on there; with K the grid moves, u does not.
        Xu = [0.1 1.5 1.0; 0.2 5.0 0.0; 0.3 2.5 1.0]
        @test survival_expansion(times, status, Xu; time_dependent = 2 => 3).X[:, 3:4] ==
            [0.0 1; 1.0 1; 1.5 0; 1.5 0; 0.0 1; 0.5 1]
        eK = survival_expansion(times, status, X; K = 2, time_dependent = 2 => 3)
        @test eK.y == [1, 1, 0, 0]
        @test eK.X == [2.5 0.1 1.5 1; 2.5 0.2 2.5 0; 2.5 0.3 0.5 1; 3.0 0.3 1.0 1]
        # Without pairs, nothing changes.
        @test survival_expansion(times, status, X).X[:, 3:4] == X[[1, 1, 2, 3, 3, 3], 2:3]
        # Refusals: the engine accepts an indicator of 2 (it then subtracts 2u)
        # and a ztimes without zdelta is its own error; here both are errors.
        @test_throws "must hold 0 or 1" survival_expansion(
            times, status,
            [0.1 1.0 1.0; 0.2 5.0 0.0; 0.3 2.0 2.0]; time_dependent = 2 => 3
        )
        @test_throws "must lie in 1:3" survival_expansion(
            times, status, X;
            time_dependent = 2 => 4
        )
        @test_throws "must be distinct" survival_expansion(
            times, status, X2;
            time_dependent = [2 => 3, 3 => 4]
        )
        @test_throws "vector of pairs" survival_expansion(
            times, status, X;
            time_dependent = (2, 3)
        )
    end

    @testset "time-dependent covariates: survival function from the draws" begin
        rng = StableRNG(2026112910)
        n = 60
        x = rand(rng, n)
        u = 0.5 .+ 2 .* rand(rng, n)
        indicator = Float64.(rand(rng, n) .< 0.6)
        times = 0.2 .+ 3 .* rand(rng, n)
        status = Int.(rand(rng, n) .< 0.7)
        X = hcat(x, u, indicator)
        fit = bart_survival(
            times, status, X; K = 8, time_dependent = 2 => 3, ntrees = 10,
            nburn = 30, nsave = 20, nchains = 2, seed = 11
        )
        @test fit.time_dependent == [2 => 3]
        expansion = survival_expansion(times, status, X; K = 8, time_dependent = 2 => 3)
        @test fit.fit.data.y == expansion.y
        Xn = [0.3 1.0 1.0; 0.3 1.0 0.0; 0.7 9.0 1.0]
        S = survival_function(fit, Xn; draws = true)
        h = hazard_function(fit, Xn; draws = true)
        p = predict(fit.fit, expansion.design(Xn); draws = true)
        K = length(fit.times)
        for d in (1, 13), c in (1, 2), r in 1:3
            hazards = [p[d, c, (r - 1) * K + j] for j in 1:K]
            @test h[d, c, r, :] ≈ hazards
            @test S[d, c, r, :] ≈ cumprod(1 .- hazards)
        end
        # A row whose indicator is 0 has the design of a row whose event is
        # never reached: the time column holds t_j in both.
        @test expansion.design(Xn[2:2, :]) == expansion.design([0.3 100.0 1.0])
        @test_throws "must hold 0 or 1" survival_function(fit, [0.3 1.0 0.5])
    end
end
