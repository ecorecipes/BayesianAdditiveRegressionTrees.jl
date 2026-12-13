# Bayesian causal forests, native sampler (milestone M7, part 4, src/bcf.jl).
#
# The authority is the mathematics, computed here without the package's
# sampler:
#
# - the exact joint posterior of one prognostic tree and one treatment tree
#   on a small support, with every leaf value integrated (the dense normal of
#   the whole response, N(y*; 0, v I + t_mu D D' + t_tau E E') with E the
#   treatment-weighted leaf design) and the noise variance integrated by
#   Simpson's rule in log v against its inverse-gamma prior; the tree priors
#   come from the independent enumeration of tree_reference.jl. The sampler's
#   frequencies over 40 independent chains must match within 5 standard
#   errors, each standard error bounded, and so must the posterior mean of v;
# - recovery of a heterogeneous effect of a binary and of a continuous
#   treatment, determinism, the stored draws and the refusals.
#
# Seeds are fixed and were not selected.

using LinearAlgebra: Symmetric, cholesky, logdet, dot, I
using Statistics: mean, std, cor

const BCF_Z = 5.0

# The n x leaves design of a reference tree (rows in leaf order of a walk).
function bcf_design(support, tree)
    n = size(support.X, 1)
    leaf = Vector{Int}(undef, n)
    count = Ref(0)
    function walk(t, rows)
        if t === nothing
            count[] += 1
            leaf[rows] .= count[]
            return
        end
        variable, k, left, right = t
        l, r = TreeReference.split_rows(support, rows, variable, k)
        walk(left, l)
        return walk(right, r)
    end
    walk(tree, collect(1:n))
    D = zeros(n, count[])
    for i in 1:n
        D[i, leaf[i]] = 1.0
    end
    return D
end

function bcf_logpdf(r, C)
    F = cholesky(Symmetric(C))
    w = F.L \ r
    return -length(r) / 2 * log(2pi) - logdet(F) / 2 - dot(w, w) / 2
end

@testset "Bayesian causal forests (M7)" begin
    BART = BayesianAdditiveRegressionTrees

    @testset "exact joint posterior of one prognostic and one treatment tree" begin
        X = reshape(collect(0.0:6.0), 7, 1)
        z = [0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0]
        y = [0.1, 0.9, 0.7, -0.2, 1.6, 0.4, 1.9]
        kw = (;
            propensity = nothing, ntrees_mu = 1, ntrees_tau = 1, max_depth_mu = 1,
            max_depth_tau = 1,
        )
        # The prior constants: transformed response, leaf variances
        # 0.25 / (k^2 m) and the calibrated noise prior, from the samplers
        # bcf builds.
        data = BARTData(X, y)
        ystar = Float64.(data.y)
        model = BARTSampler(X, y; ntrees = 1, seed = 0).model
        nu, lambda = model.nu, model.lambda
        t_mu = 0.25 / (2.0^2 * 1)
        t_tau = 0.25 / (2.0^2 * 1)
        s_mu = TreeReference.Support(
            Matrix{Float64}(X), deepcopy(data.cutpoints), 0.95, 2.0, 1,
            1, ones(1)
        )
        s_tau = TreeReference.Support(
            Matrix{Float64}(X), deepcopy(data.cutpoints), 0.25, 3.0, 1,
            1, ones(1)
        )
        trees_mu = TreeReference.enumerate_trees(s_mu)
        trees_tau = TreeReference.enumerate_trees(s_tau)
        @test length(trees_mu) == length(trees_tau) == 7
        # Simpson's rule in u = log v.
        intervals = 4000
        u = range(-25.0, 15.0; length = intervals + 1)
        h = step(u)
        weights = [
            i == 1 || i == intervals + 1 ? 1.0 : (iseven(i) ? 4.0 : 2.0)
                for i in 1:(intervals + 1)
        ] .* (h / 3)
        a, b = nu / 2, nu * lambda / 2
        log_prior_v = a * log(b) - BART.loggamma(a) .- a .* u .- b ./ exp.(u)
        nm, nt = length(trees_mu), length(trees_tau)
        logpost = zeros(nm, nt)
        vsum = zeros(nm, nt)
        for (i, (tm, pm)) in enumerate(trees_mu), (j, (tt, pt)) in enumerate(trees_tau)
            Dm = bcf_design(s_mu, tm)
            E = z .* bcf_design(s_tau, tt)
            K = t_mu .* (Dm * Dm') .+ t_tau .* (E * E')
            lw = [log_prior_v[g] + bcf_logpdf(ystar, exp(u[g]) * I + K) for g in eachindex(u)]
            top = maximum(lw)
            dens = exp.(lw .- top) .* weights
            logpost[i, j] = log(pm) + log(pt) + top + log(sum(dens))
            vsum[i, j] = sum(dens .* exp.(u)) / sum(dens)
        end
        exact = exp.(logpost .- maximum(logpost))
        exact ./= sum(exact)
        mean_v = sum(exact .* vsum)
        @test count(>(0.02), exact) >= 4
        index_mu = Dict(TreeReference.key(t) => i for (i, (t, _)) in enumerate(trees_mu))
        index_tau = Dict(TreeReference.key(t) => i for (i, (t, _)) in enumerate(trees_tau))
        chains = 40
        freq = zeros(nm * nt, chains)
        vmean = zeros(chains)
        for c in 1:chains
            fit = bcf(X, z, y; kw..., nsave = 20_000, nburn = 500, seed = 900 + c)
            scale = Float64(fit.mu_data.transform.scale)
            for d in 1:fit.nsave
                i = index_mu[tree_key(fit.mu_trees[d][1])]
                j = index_tau[tree_key(fit.tau_trees[d][1])]
                freq[(j - 1) * nm + i, c] += 1 / fit.nsave
            end
            vmean[c] = mean((fit.sigma ./ scale) .^ 2)
        end
        got = vec(mean(freq; dims = 2))
        se = vec(std(freq; dims = 2)) ./ sqrt(chains)
        want = vec(exact)
        zscores = abs.(got .- want) ./ max.(se, 1.0e-12)
        @test maximum(zscores[want .> 1.0e-3]) < BCF_Z
        @test all(got[want .<= 1.0e-3] .< 5.0e-3)
        @test maximum(se) < 0.01
        se_v = std(vmean) / sqrt(chains)
        get(ENV, "BART_TEST_PROGRESS", "false") == "true" &&
            println(
            "  bcf, exact joint posterior: worst |z| = ",
            round(maximum(zscores[want .> 1.0e-3]); digits = 2), ", largest se = ",
            round(maximum(se); digits = 4), ", |z| of E[v] = ",
            round(abs(mean(vmean) - mean_v) / se_v; digits = 2)
        )
        @test abs(mean(vmean) - mean_v) / se_v < BCF_Z
        @test se_v < 0.05 * mean_v
        # The same frequencies are far from the posterior without the
        # treatment forest's leaf design weighted by z (a basis of ones).
        wrong = zeros(nm, nt)
        for (i, (tm, pm)) in enumerate(trees_mu), (j, (tt, pt)) in enumerate(trees_tau)
            Dm = bcf_design(s_mu, tm)
            E = bcf_design(s_tau, tt)
            K = t_mu .* (Dm * Dm') .+ t_tau .* (E * E')
            lw = [log_prior_v[g] + bcf_logpdf(ystar, exp(u[g]) * I + K) for g in eachindex(u)]
            top = maximum(lw)
            wrong[i, j] = log(pm) + log(pt) + top + log(sum(exp.(lw .- top) .* weights))
        end
        wrong = exp.(wrong .- maximum(wrong))
        wrong ./= sum(wrong)
        @test maximum(abs.(got .- vec(wrong)) ./ max.(se, 1.0e-12)) > 20

        # Backlog gap 11: chains started by five grow-from-root sweeps of
        # both forests and no other burn-in target the same posterior.
        freq_w = zeros(nm * nt, chains)
        vmean_w = zeros(chains)
        for c in 1:chains
            fit = bcf(X, z, y; kw..., nsave = 20_000, nburn = 0, ngfr = 5, seed = 1900 + c)
            @test fit.ngfr == 5
            scale = Float64(fit.mu_data.transform.scale)
            for d in 1:fit.nsave
                i = index_mu[tree_key(fit.mu_trees[d][1])]
                j = index_tau[tree_key(fit.tau_trees[d][1])]
                freq_w[(j - 1) * nm + i, c] += 1 / fit.nsave
            end
            vmean_w[c] = mean((fit.sigma ./ scale) .^ 2)
        end
        got_w = vec(mean(freq_w; dims = 2))
        se_w = vec(std(freq_w; dims = 2)) ./ sqrt(chains)
        z_w = abs.(got_w .- want) ./ max.(se_w, 1.0e-12)
        @test maximum(z_w[want .> 1.0e-3]) < BCF_Z
        @test all(got_w[want .<= 1.0e-3] .< 5.0e-3)
        @test maximum(se_w) < 0.01
        se_vw = std(vmean_w) / sqrt(chains)
        @test abs(mean(vmean_w) - mean_v) / se_vw < BCF_Z
        @test se_vw < 0.05 * mean_v
        get(ENV, "BART_TEST_PROGRESS", "false") == "true" &&
            println(
            "  bcf after grow-from-root: worst |z| = ",
            round(maximum(z_w[want .> 1.0e-3]); digits = 2), ", |z| of E[v] = ",
            round(abs(mean(vmean_w) - mean_v) / se_vw; digits = 2)
        )
    end

    @testset "recovery of heterogeneous effects" begin
        rng = StableRNG(2024)
        n = 400
        X = rand(rng, n, 3)
        propensity = 0.2 .+ 0.6 .* X[:, 1]
        z = Float64.(rand(rng, n) .< propensity)
        effect = 1.0 .+ 2.0 .* (X[:, 2] .> 0.5)
        mu = 2.0 .* X[:, 1] .+ sin.(3 .* X[:, 3])
        y = mu .+ effect .* z .+ 0.3 .* randn(rng, n)
        fit = bcf(
            X, z, y; propensity, ntrees_mu = 50, ntrees_tau = 20, nsave = 500,
            nburn = 500, seed = 11
        )
        draws = ate(fit)
        lo, hi = sort(draws)[[13, 488]]
        @test lo < mean(effect) < hi
        c = vec(mean(cate(fit); dims = 2))
        @test mean(c[X[:, 2] .> 0.6]) - mean(c[X[:, 2] .< 0.4]) > 1.2
        @test cor(c, effect) > 0.8
        @test 0.2 < mean(sigma(fit)) < 0.4
        # Effect on the treated: the mean over the treated rows.
        att = ate(fit; rows = findall(==(1.0), z))
        @test att ≈ vec(mean(cate(fit)[z .== 1.0, :]; dims = 1))
        # The posterior mean fit is mu + tau z, and predict agrees with fitted.
        @test predict(fit, X, z; propensity) ≈ fitted(fit)
        @test sqrt(mean(abs2, fitted(fit) .- (mu .+ effect .* z))) < 0.3
    end

    @testset "continuous treatment" begin
        rng = StableRNG(77)
        n = 300
        X = rand(rng, n, 2)
        z = X[:, 1] .+ randn(rng, n)
        slope = 0.5 .+ X[:, 2]
        y = X[:, 1] .+ slope .* z .+ 0.2 .* randn(rng, n)
        fit = bcf(
            X, z, y; propensity = X[:, 1], ntrees_mu = 30, ntrees_tau = 20, nsave = 400,
            nburn = 400, seed = 12
        )
        c = vec(mean(cate(fit); dims = 2))
        @test cor(c, slope) > 0.8
        @test abs(mean(ate(fit)) - mean(slope)) < 0.1
    end

    @testset "determinism, seeds and refusals" begin
        X = reshape(collect(0.01:0.02:0.99), 50, 1)
        z = repeat([0.0, 1.0], 25)
        y = vec(X) .+ 2 .* z
        kw = (; propensity = nothing, ntrees_mu = 4, ntrees_tau = 2, nsave = 20, nburn = 5)
        a = bcf(X, z, y; kw..., seed = 3)
        b = bcf(X, z, y; kw..., seed = 3)
        @test sigma(a) == sigma(b) && cate(a) == cate(b)
        @test a.seed == 3
        unseeded = bcf(X, z, y; kw...)
        @test unseeded.seed isa UInt64
        @test cate(bcf(X, z, y; kw..., seed = unseeded.seed)) == cate(unseeded)
        @test size(cate(a)) == (50, 20) && length(ate(a)) == 20
        @test ate(a) ≈ vec(mean(cate(a); dims = 1))
        # The propensity is a required keyword.
        @test_throws UndefKeywordError bcf(
            X, z, y; ntrees_mu = 2, ntrees_tau = 2, nsave = 2,
            nburn = 0
        )
        @test_throws ArgumentError bcf(X, z[1:49], y; kw...)
        @test_throws ArgumentError bcf(X, [NaN; z[2:end]], y; kw...)
        @test_throws ArgumentError bcf(X, z, y; kw..., propensity = fill(0.5, 49))
        @test_throws ArgumentError bcf(X, z, y; kw..., nsave = 0)
        @test_throws ArgumentError bcf(X, z, y; kw..., seed = 1, rng = StableRNG(1))
        @test_throws ArgumentError predict(a, X, z; propensity = fill(0.5, 50))
        p = bcf(X, z, y; kw..., propensity = fill(0.5, 50), seed = 4)
        @test_throws ArgumentError predict(p, X, z; propensity = nothing)
        @test_throws ArgumentError ate(a; rows = Int[])
        @test sprint(show, a) == "BCFFit(20 draws, 4 prognostic trees, 2 treatment trees)"
    end

    @testset "a treatment that never varies is refused" begin
        # A constant treatment leaves tau(x) confounded with mu(x): refused
        # for a vector (real, integer or logical, with or without adaptive
        # coding, Gaussian or probit) and for each column of a matrix.
        X = reshape(collect(0.01:0.02:0.99), 50, 1)
        z = repeat([0.0, 1.0], 25)
        y = vec(X) .+ 2 .* z
        kw = (;
            propensity = nothing, ntrees_mu = 2, ntrees_tau = 2, nsave = 2, nburn = 0,
            seed = 1,
        )
        function refusal(f)
            try
                f()
            catch e
                e isa ArgumentError && return e.msg
                rethrow()
            end
            return nothing
        end
        cases = (
            (() -> bcf(X, ones(50), y; kw...), "the treatment Z", "1.0"),
            (() -> bcf(X, zeros(50), y; kw...), "the treatment Z", "0.0"),
            (() -> bcf(X, fill(2.5, 50), y; kw...), "the treatment Z", "2.5"),
            (() -> bcf(X, fill(1, 50), y; kw...), "the treatment Z", "1"),
            (() -> bcf(X, trues(50), y; kw...), "the treatment Z", "true"),
            (() -> bcf(X, falses(50), y; kw...), "the treatment Z", "false"),
            (
                () -> bcf(X, ones(50), y; kw..., adaptive_coding = true), "the treatment Z",
                "1.0",
            ),
            (
                () -> bcf(X, zeros(50), y; kw..., sample_leaf_scale_tau = :half_normal),
                "the treatment Z", "0.0",
            ),
            (
                () -> bcf(X, ones(50), y .> 1; kw..., outcome = ProbitOutcome()),
                "the treatment Z", "1.0",
            ),
            (() -> bcf(X, hcat(z, ones(50)), y; kw...), "treatment column 2 of Z", "1.0"),
            (
                () -> bcf(X, hcat(fill(0.0, 50), z), y; kw...), "treatment column 1 of Z",
                "0.0",
            ),
            (
                () -> bcf(X, hcat(ones(50), vec(X)), y; kw..., groups = repeat(1:2, 25)),
                "treatment column 1 of Z", "1.0",
            ),
            (
                () -> bcf(
                    X, hcat(Int.(z), fill(-3, 50)), y .> 1; kw...,
                    outcome = ProbitOutcome()
                ), "treatment column 2 of Z", "-3",
            ),
        )
        for (f, what, value) in cases
            msg = refusal(f)
            @test msg !== nothing
            msg === nothing && continue
            @test startswith(msg, what * " is constant over the 50 training rows")
            @test occursin("(every row is $value)", msg)
            @test occursin(
                "cannot be estimated from data in which the treatment never varies",
                msg
            )
        end
        # A treatment that varies is accepted, and prediction at a constant
        # treatment (a counterfactual) is not affected.
        a = bcf(X, z, y; kw...)
        @test size(predict(a, X, ones(50); propensity = nothing)) == (50,)
        @test size(predict(a, X, zeros(50); propensity = nothing)) == (50,)
        @test bcf(X, hcat(z, vec(X)), y; kw...).treatment_columns == 2
    end
end
