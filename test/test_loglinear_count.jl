# Murray's (2021) log-linear count regression BART: Poisson, negative
# binomial and their zero-inflated variants (decision 0021;
# src/loglinear_count.jl).
#
# The authority is the mathematics of the paper, computed here without the
# package's code:
#
# - the probability mass functions (section 2.2): normalisation, moments,
#   the Poisson limit;
# - the augmentation (equations (10) to (14), Proposition 3.1): its integral
#   over xi and phi and sum over Z, by quadrature, is the ZINB likelihood,
#   and its restriction xi = 1 the ZIP likelihood;
# - the conditionals of supplement S.1.3: Z from its closed form, xi and phi
#   from their gamma laws, and the dispersion step against the quadrature
#   posterior of kappa with the trees held fixed;
# - the exact posterior over the trees of a one-tree Poisson model with
#   exposures, by enumeration with the leaf integrated by quadrature;
# - the exact joint posterior of the tree and the dispersion of a one-tree
#   negative binomial model, by quadrature;
# - the exact posterior of the mean, the zero-inflation probability and the
#   dispersion of zero-inflated models at one covariate value, by quadrature;
# - prior draws against the sampler run on data drawn from them (Geweke's
#   successive-conditional test) for the zero-inflated negative binomial;
# - the predictive counts against the probability mass function.
#
# Statistical comparisons are at 5 Monte Carlo standard errors with a bound on
# each standard error, over independent chains; each has a negative control
# that must fail. Seeds are fixed and were not selected.

using Statistics: mean, std, var
using StableRNGs: StableRNG
using Random: randexp
import MCMCChains
using SpecialFunctions: loggamma, trigamma, digamma, beta_inc
using SHA: sha256

const LLC_Z = 5.0

llc_logaddexp(a, b) = a > b ? a + log1p(exp(b - a)) : b + log1p(exp(a - b))
llc_logsumexp(x) = (m = maximum(x); m + log(sum(exp.(x .- m))))

# log density of u = log(lambda) under P(c, d) (as in the multinomial tests).
llc_logprior(u, c, d) = log(0.5) + c * log(d) - loggamma(c) +
    llc_logaddexp(c * u - d * exp(u), -c * u - d * exp(-u))

# The pmfs of section 2.2, written out.
llc_nb(y, m, k) = loggamma(k + y) - loggamma(k) - loggamma(y + 1) + k * log(k / (k + m)) +
    y * log(m / (k + m))
llc_pois(y, m) = -m + y * log(m) - loggamma(y + 1)

# log density of v = log(kappa) under the beta prime (a, b) prior (Jacobian
# kappa included), without its normaliser; `jacobian = false` is the negative
# control that treats the density of kappa as one of log(kappa).
llc_logkappa(v, a, b; jacobian = true) = (a - 1) * v - (a + b) * log1p(exp(v)) + (jacobian ? v : 0.0)

# A Poisson variate by counting the arrivals of a unit-rate process before m
# (exact; written here, not the package's).
function llc_rand_poisson(rng, m)
    k, t = 0, randexp(rng)
    while t < m
        k += 1
        t += randexp(rng)
    end
    return k
end

function llc_chain_freqs(run, nstates, chains)
    freq = zeros(nstates, chains)
    for c in 1:chains
        states = run(c)
        for s in states
            freq[s, c] += 1 / length(states)
        end
    end
    return (vec(mean(freq; dims = 2)), vec(std(freq; dims = 2)) ./ sqrt(chains))
end

# Means and standard errors over chains of per-chain means of several
# functionals, `run(c)` returning a vector of per-chain means.
function llc_chain_means(run, chains)
    rows = reduce(hcat, [run(c) for c in 1:chains])
    return (vec(mean(rows; dims = 2)), vec(std(rows; dims = 2)) ./ sqrt(chains))
end

function llc_leaf_rows(support, tree)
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

llc_progress(args...) =
    get(ENV, "BART_TEST_PROGRESS", "false") == "true" && println("  ", args...)

llc_message(f) = try
    f()
    ""
catch err
    sprint(showerror, err)
end

@testset "Log-linear count BART (Murray 2021)" begin
    BART = BayesianAdditiveRegressionTrees

    @testset "probability mass functions" begin
        for (m, k) in ((0.3, 0.7), (4.0, 2.5), (25.0, 50.0))
            ys = 0:2000
            p = exp.(BART._llc_log_nb.(Float64.(ys), m, k))
            @test p ≈ exp.(llc_nb.(ys, m, k)) rtol = 1.0e-12
            @test sum(p) ≈ 1 rtol = 1.0e-12
            @test sum(p .* ys) ≈ m rtol = 1.0e-10
            @test sum(p .* (ys .- m) .^ 2) ≈ m * (1 + m / k) rtol = 1.0e-9
            q = exp.(BART._llc_log_poisson.(Float64.(ys), m))
            @test q ≈ exp.(llc_pois.(ys, m)) rtol = 1.0e-12
            @test sum(q) ≈ 1 rtol = 1.0e-12
            # The Poisson limit as kappa grows (the difference is O(m^2 / kappa)),
            # and the coefficient at a large kappa against BigFloat.
            @test BART._llc_log_nb(3.0, m, 1.0e12) ≈ llc_pois(3, m) atol = 1.0e-9
            for (yy, kk) in ((3, 1.0e9), (150, 1.0e7), (2, 0.01))
                exact = Float64(
                    loggamma(big(kk) + yy) - loggamma(big(kk)) - loggamma(big(yy) + 1) +
                        big(kk) * log(big(kk) / (big(kk) + big(m))) +
                        yy * log(big(m) / (big(kk) + big(m)))
                )
                @test BART._llc_log_nb(Float64(yy), m, kk) ≈ exact rtol = 1.0e-13 atol = 1.0e-12
            end
            # Zero inflation: probabilities sum to one, P(0) has the point mass.
            e0, e1 = -0.4, 0.9
            omega = exp(e1) / (exp(e0) + exp(e1))
            for family in (:zip, :zinb)
                z = exp.(BART._llc_log_lik.(family, Float64.(ys), m, k, e0, e1))
                @test sum(z) ≈ 1 rtol = 1.0e-12
                count0 = family === :zinb ? exp(llc_nb(0, m, k)) : exp(-m)
                @test z[1] ≈ (1 - omega) + omega * count0 rtol = 1.0e-13
                @test z[4] ≈ omega * exp(family === :zinb ? llc_nb(3, m, k) : llc_pois(3, m)) rtol = 1.0e-12
            end
        end
    end

    @testset "data augmentation (Proposition 3.1)" begin
        # Equations (10) to (14) integrated over xi and phi on a log grid and
        # summed over Z (Z = 1 only when y > 0) give equation (9).
        grid = range(-40, 8; step = 2.0e-3)
        logint(g) = llc_logsumexp([g(t) + t for t in grid]) + log(step(grid))
        for (y, mu0, f, f0, f1, k) in (
                (0, 1.3, 0.8, 0.5, 1.7, 2.2), (3, 0.6, 4.0, 2.0, 0.3, 0.9),
                (0, 2.0, 3.0, 1.0, 1.0, 15.0), (7, 1.0, 5.5, 0.2, 2.5, 4.0),
            )
            phi_part(z) = logint(t -> (1 - z) * log(f0) + z * log(f1) - exp(t) * (f0 + f1))
            xi_part = logint(
                t -> y * log(f) - exp(t) * mu0 * f - loggamma(k) - loggamma(y + 1) +
                    k * log(k) + y * log(mu0) + (k + y - 1) * t - exp(t) * k
            )
            augmented = phi_part(1) + xi_part
            # Z = 0: the xi factor is absent (raised to the power 0).
            y == 0 && (augmented = llc_logaddexp(augmented, phi_part(0)))
            m = mu0 * f
            expected = BART._llc_log_lik(:zinb, Float64(y), m, k, log(f0), log(f1))
            @test augmented ≈ expected atol = 1.0e-8
            @test expected ≈ log((y == 0) * f0 / (f0 + f1) + f1 / (f0 + f1) * exp(llc_nb(y, m, k))) atol = 1.0e-12
            # The zero-inflated Poisson: xi = 1.
            zip = phi_part(1) + y * log(m) - m - loggamma(y + 1)
            y == 0 && (zip = llc_logaddexp(zip, phi_part(0)))
            @test zip ≈ BART._llc_log_lik(:zip, Float64(y), m, k, log(f0), log(f1)) atol = 1.0e-8
            # Negative control: without the support constraint (14), a positive
            # count would also be allowed the point mass.
            y > 0 && @test abs(llc_logaddexp(augmented, phi_part(0)) - expected) > 1.0e-3
        end
    end

    # A state with chosen log f, log f0, log f1 and kappa.
    function llc_state(family, y, mu0, eta, eta0, eta1, kappa; rng = StableRNG(1), step = 0.5)
        n = length(y)
        X = reshape(collect(1.0:n), n, 1)
        data = BARTData(X, Float64.(y))
        c, d = BART._llm_calibrate(1.0, 1)
        st = BART._LLCState(
            family, data, BART.TreePrior(), BART.MoveProposal(), Float64.(y),
            Float64.(mu0), 1, c, d, 1, c, d, (5.0, 3.0), kappa, step, rng
        )
        st.mean.eta[:, 1] .= eta
        if st.zero !== nothing
            st.zero.eta[:, 1] .= eta0
            st.zero.eta[:, 2] .= eta1
        end
        return st
    end

    @testset "latent conditionals (S.1.3, steps 1(b) and 1(c))" begin
        y = [0, 0, 4, 0, 1]
        mu0 = [1.0, 0.5, 2.0, 3.0, 1.0]
        eta = [0.3, -1.0, 0.5, 0.8, -0.2]
        eta0 = [0.0, 1.0, -0.5, -1.2, 0.4]
        eta1 = [0.5, -0.3, 0.2, 0.7, 0.0]
        kappa = 1.7
        N = 40_000
        for family in (:zinb, :zip)
            st = llc_state(family, y, mu0, eta, eta0, eta1, kappa; rng = StableRNG(41))
            z = zeros(5)
            phi = zeros(5)
            xi = [Float64[] for _ in 1:5]
            consistent = true
            for _ in 1:N
                BART._llc_draw_z!(st)
                BART._llc_draw_xi!(st)
                BART._llm_latents!(st.zero)
                z .+= st.z
                phi .+= st.zero.phi
                for i in 1:5
                    st.z[i] ? push!(xi[i], st.mean.phi[i] / mu0[i]) :
                        (consistent &= st.mean.phi[i] == 0)
                    consistent &= st.zero.counts[i, :] == (st.z[i] ? [0.0, 1.0] : [1.0, 0.0])
                    consistent &= st.mean.counts[i, 1] == (st.z[i] ? y[i] : 0)
                end
            end
            # Rows with Z = 0 leave the trees of f; the counts of f0 and f1
            # are (1 - Z, Z).
            @test consistent
            for i in 1:5
                m = mu0[i] * exp(eta[i])
                omega = exp(eta1[i]) / (exp(eta0[i]) + exp(eta1[i]))
                p0 = family === :zinb ? exp(llc_nb(0, m, kappa)) : exp(-m)
                expected = y[i] > 0 ? 1.0 : omega * p0 / (1 - omega + omega * p0)
                if y[i] > 0
                    @test z[i] == N
                else
                    se = sqrt(expected * (1 - expected) / N)
                    @test abs(z[i] / N - expected) / se < LLC_Z
                    # Negative control: omega alone, ignoring p(0).
                    @test abs(z[i] / N - omega) / se > LLC_Z
                end
                # phi_i ~ Exp(rate f0 + f1).
                rate = exp(eta0[i]) + exp(eta1[i])
                @test abs(phi[i] / N - 1 / rate) / (1 / rate / sqrt(N)) < LLC_Z
                # xi_i ~ Gamma(kappa + y, rate kappa + m) where Z_i = 1 (xi = 1
                # for the zero-inflated Poisson).
                draws = xi[i]
                if family === :zip
                    @test all(==(1.0), draws)
                else
                    shape, r = kappa + y[i], kappa + m
                    K = length(draws)
                    @test abs(mean(draws) - shape / r) / (sqrt(shape) / r / sqrt(K)) < LLC_Z
                    @test abs(var(draws) - shape / r^2) /
                        (shape / r^2 * sqrt((2 + 6 / shape) / K)) < LLC_Z
                    @test abs(mean(draws) - shape / kappa) / (sqrt(shape) / r / sqrt(K)) > LLC_Z
                end
            end
        end
        # Without zero inflation Z = 1 throughout and every xi is drawn.
        st = llc_state(:negbin, y, mu0, eta, eta0, eta1, kappa; rng = StableRNG(42))
        BART._llc_draw_xi!(st)
        @test all(st.z) && all(>(0), st.mean.phi) && st.zero === nothing
    end

    @testset "the dispersion step against its quadrature posterior" begin
        # The trees held fixed; only step 1(a) runs. The posterior of
        # v = log(kappa) is p(kappa) kappa prod_i p(y_i | kappa) on a grid.
        y = [0, 0, 3, 9, 1, 0]
        mu0 = [1.0, 2.0, 1.5, 3.0, 0.7, 1.0]
        eta = [0.2, -0.5, 0.4, 0.9, 0.0, -0.3]
        eta0 = [0.5, -0.2, 0.0, -1.0, 0.3, 0.8]
        eta1 = [0.1, 0.4, 0.6, 0.2, -0.4, 0.0]
        vgrid = range(-15, 25; step = 1.0e-3)
        for family in (:negbin, :zinb)
            function logpost(v; jacobian = true, ignore_zero = false)
                k = exp(v)
                total = llc_logkappa(v, 5.0, 3.0; jacobian = jacobian)
                for i in eachindex(y)
                    m = mu0[i] * exp(eta[i])
                    nb = llc_nb(y[i], m, k)
                    if family === :zinb && !ignore_zero
                        omega = exp(eta1[i]) / (exp(eta0[i]) + exp(eta1[i]))
                        total += log((y[i] == 0) * (1 - omega) + omega * exp(nb))
                    else
                        total += nb
                    end
                end
                return total
            end
            moments(lp) = (
                w = exp.(lp .- llc_logsumexp(lp)); m = sum(w .* vgrid);
                (m, sqrt(sum(w .* (vgrid .- m) .^ 2)), sum(w[vgrid .<= 0]))
            )
            mu, sd, below = moments(logpost.(vgrid))
            got, se = llc_chain_means(20) do chain
                st = llc_state(
                    family, y, mu0, eta, eta0, eta1, 1.0;
                    rng = StableRNG(4200 + chain), step = 0.8
                )
                vs = Float64[]
                for k in 1:6_000
                    BART._llc_kappa_step!(st)
                    k > 500 && push!(vs, log(st.kappa))
                end
                [mean(vs), mean(vs .<= 0)]
            end
            @test abs(got[1] - mu) / se[1] < LLC_Z
            @test abs(got[2] - below) / se[2] < LLC_Z
            @test se[1] < 0.03 && se[2] < 0.01
            llc_progress(
                "log-linear count, kappa step ($family): z = ",
                round.(abs.(got .- [mu, below]) ./ se; digits = 2), ", se = ", round.(se; digits = 4)
            )
            # Negative controls: the random walk without its Jacobian, and (for
            # zinb) the likelihood without the zero inflation.
            wrong, _, _ = moments(logpost.(vgrid; jacobian = false))
            @test abs(got[1] - wrong) / se[1] > LLC_Z
            if family === :zinb
                wrong, _, _ = moments(logpost.(vgrid; ignore_zero = true))
                @test abs(got[1] - wrong) / se[1] > LLC_Z
            end
        end
    end

    @testset "exact posterior of a one-tree Poisson model with exposures" begin
        X = [0.0 1.0; 1.0 0.0; 2.0 2.0; 3.0 1.0; 4.0 0.0]
        y = [0, 3, 1, 6, 2]
        t = [0.5, 1.0, 2.0, 1.5, 0.8]
        mu0, a0 = 1.2, 1.5
        c, d = BART._llm_calibrate(a0, 1)
        data = BARTData(X, ones(5))
        support = TreeReference.Support(
            Matrix{Float64}(X), deepcopy(data.cutpoints), 0.95, 1.0,
            2, 1, ones(2)
        )
        trees = TreeReference.enumerate_trees(support)
        grid = range(-(60 / c + 15), 60 / c + 15; step = 2.0e-3)
        lp = [llc_logprior(u, c, d) for u in grid]
        marginal(r, s) = llc_logsumexp(r .* grid .- s .* exp.(grid) .+ lp) + log(step(grid))
        posterior(exposure) = (
            l = [
                log(p) + sum(
                    marginal(sum(y[rows]), mu0 * sum(exposure[rows]))
                        for rows in llc_leaf_rows(support, tr)
                )
                    for (tr, p) in trees
            ];
            exp.(l .- llc_logsumexp(l))
        )
        exact = posterior(t)
        wrong = posterior(ones(5))
        @test count(>(0.02), exact) >= 4
        index = Dict(TreeReference.key(tr) => i for (i, (tr, _)) in enumerate(trees))
        got, se = llc_chain_freqs(length(trees), 20) do chain
            # Half the chains give the exposures as an offset.
            keyword = isodd(chain) ? (exposure = t,) : (offset = log.(t),)
            fit = bart_loglinear_count(
                X, y; family = :poisson, keyword..., mu0 = mu0, ntrees = 1,
                a0 = a0, beta = 1.0, max_depth = 2, nsave = 30_000, nburn = 300,
                seed = 5200 + chain
            )
            [index[tree_key(fit.trees[k][1])] for k in 1:fit.nsave]
        end
        z = abs.(got .- exact) ./ max.(se, 1.0e-12)
        @test maximum(z[exact .> 1.0e-3]) < LLC_Z
        @test all(got[exact .<= 1.0e-3] .< 5.0e-3)
        @test maximum(se) < 0.005
        llc_progress(
            "log-linear count, Poisson tree posterior: worst |z| = ",
            round(maximum(z[exact .> 1.0e-3]); digits = 2), ", largest se = ",
            round(maximum(se); digits = 4)
        )
        # Negative control: the posterior that ignores the exposures.
        @test maximum(abs.(got .- wrong) ./ max.(se, 1.0e-12)) > LLC_Z
    end

    @testset "exact joint posterior of a one-tree negative binomial model" begin
        # Two rows, one tree of depth at most 1 (root R or split S), kappa
        # unknown: the posterior of the structure and of log(kappa) with the
        # leaves integrated on a grid in u = log(lambda).
        X = reshape([0.0, 1.0], 2, 1)
        y = [1, 7]
        t = [1.0, 0.6]
        mu0, a0, alpha = 2.0, 1.0, 0.5
        c, d = BART._llm_calibrate(a0, 1)
        ugrid = range(-(60 / c + 15), 60 / c + 15; step = 0.05)
        vgrid = range(-15, 25; step = 0.05)
        lu = [llc_logprior(u, c, d) for u in ugrid] .+ log(step(ugrid))
        function exact_posterior(; jacobian = true, poisson = false)
            lv = [llc_logkappa(v, 5.0, 3.0; jacobian = jacobian) for v in vgrid]
            # l[i][v, u]: the log likelihood of row i.
            l = [
                [
                    poisson ? llc_pois(y[i], mu0 * t[i] * exp(u)) :
                        llc_nb(y[i], mu0 * t[i] * exp(u), exp(v)) for v in vgrid, u in ugrid
                ] for i in 1:2
            ]
            root = [llc_logsumexp(vec(l[1][a, :] .+ l[2][a, :] .+ lu)) for a in eachindex(vgrid)]
            split = [
                sum(llc_logsumexp(vec(l[i][a, :] .+ lu)) for i in 1:2)
                    for a in eachindex(vgrid)
            ]
            wr = log(1 - alpha) .+ lv .+ root
            ws = log(alpha) .+ lv .+ split
            total = llc_logaddexp(llc_logsumexp(wr), llc_logsumexp(ws))
            pr, ps = exp.(wr .- total), exp.(ws .- total)
            return [sum(ps), sum((pr .+ ps) .* vgrid)]
        end
        exact = exact_posterior()
        @test 0.1 < exact[1] < 0.9
        got, se = llc_chain_means(20) do chain
            fit = bart_loglinear_count(
                X, y; family = :negbin, exposure = t, mu0 = mu0, ntrees = 1,
                a0 = a0, alpha = alpha, max_depth = 1, nsave = 8_000, nburn = 500,
                seed = 5300 + chain
            )
            [mean(fit.trees[k][1].nleaves > 1 for k in 1:fit.nsave), mean(log.(fit.kappa))]
        end
        z = abs.(got .- exact) ./ se
        @test maximum(z) < LLC_Z
        @test se[1] < 0.01 && se[2] < 0.03
        llc_progress(
            "log-linear count, negative binomial joint posterior: z = ",
            round.(z; digits = 2), ", se = ", round.(se; digits = 4)
        )
        # Negative controls: the structure under the Poisson likelihood, and
        # log(kappa) under the random walk without its Jacobian.
        @test abs(got[1] - exact_posterior(; poisson = true)[1]) / se[1] > LLC_Z
        @test abs(got[2] - exact_posterior(; jacobian = false)[2]) / se[2] > LLC_Z
    end

    @testset "exact posterior of zero-inflated models at one covariate value" begin
        # One distinct x: every tree is a root. Unknowns: u = log f, the log
        # odds v = log f1 - log f0 (the difference of two P(c, d) leaves, its
        # density by convolution on the grid) and, for zinb, log(kappa).
        y = [0, 0, 0, 0, 5, 2]
        n = length(y)
        mu0 = 1.5
        a0 = 0.5
        c, d = BART._llm_calibrate(a0, 1)
        h = 0.1
        ugrid = collect(-10:h:10)
        lu = [llc_logprior(u, c, d) for u in ugrid] .+ log(h)
        g = collect(-12:h:12)
        lg = [llc_logprior(u, c, d) for u in g]
        G = length(g)
        # v_k = (k - G) h for k = 1:2G-1; h(v_k) = sum_j g(u_j) g(v_k + u_j) h
        # (p and q iid and symmetric).
        vgrid = [(k - G) * h for k in 1:(2G - 1)]
        lvz = [
            llc_logsumexp([lg[j] + lg[j + k - G] for j in max(1, G - k + 1):min(G, 2G - k)]) + log(h)
                for k in 1:(2G - 1)
        ]
        lvz .+= log(h)
        @test sum(exp.(lvz)) ≈ 1 rtol = 1.0e-6
        omega = 1 ./ (1 .+ exp.(-vgrid))
        kgrid = collect(-12:0.2:20)
        for family in (:zip, :zinb)
            ks = family === :zinb ? kgrid : [0.0]
            # Posterior means of u, omega and log(kappa), accumulated over the
            # grid with a running maximum of the log weights.
            function moments(; jacobian = true, ignore_zero = false)
                lk = family === :zinb ? [llc_logkappa(v, 5.0, 3.0; jacobian = jacobian) for v in ks] :
                    [0.0]
                top = -Inf
                sums = zeros(4)          # weight, and weight times u, omega, log(kappa)
                le = zeros(length(omega))
                for (a, v) in enumerate(ks), (b, u) in enumerate(ugrid)
                    m = mu0 * exp(u)
                    count = [family === :zinb ? llc_nb(yi, m, exp(v)) : llc_pois(yi, m) for yi in y]
                    if ignore_zero
                        le[1] = lk[a] + lu[b] + sum(count)
                        range_e = 1:1
                    else
                        for (e, w) in enumerate(omega)
                            ll = 0.0
                            for i in 1:n
                                ll += y[i] == 0 ? log((1 - w) + w * exp(count[i])) :
                                    log(w) + count[i]
                            end
                            le[e] = lk[a] + lu[b] + lvz[e] + ll
                        end
                        range_e = eachindex(omega)
                    end
                    local_top = maximum(view(le, range_e))
                    if local_top > top
                        sums .*= exp(top - local_top)
                        top = local_top
                    end
                    for e in range_e
                        wt = exp(le[e] - top)
                        sums .+= wt .* (1.0, u, omega[e], v)
                    end
                end
                return sums[2:4] ./ sums[1]
            end
            exact = moments()
            got, se = llc_chain_means(20) do chain
                fit = bart_loglinear_count(
                    zeros(n, 1), y; family = family, mu0 = mu0, ntrees = 1,
                    a0 = a0, ntrees_zero = 1, a0_zero = a0, nsave = 15_000, nburn = 500,
                    seed = 5400 + chain
                )
                u = [fit.trees[k][1].value[1] for k in 1:fit.nsave]
                w = [
                    1 / (1 + exp(fit.zero_trees[k][1][1].value[1] - fit.zero_trees[k][2][1].value[1]))
                        for k in 1:fit.nsave
                ]
                lk = family === :zinb ? mean(log.(fit.kappa)) : 0.0
                [mean(u), mean(w), lk]
            end
            checked = family === :zinb ? (1:3) : (1:2)
            z = abs.(got .- exact)[checked] ./ se[checked]
            @test maximum(z) < LLC_Z
            @test se[1] < 0.01 && se[2] < 0.01 && (family === :zip || se[3] < 0.03)
            llc_progress(
                "log-linear count, zero-inflated posterior ($family): z = ",
                round.(z; digits = 2), ", se = ", round.(se[checked]; digits = 4)
            )
            # Negative controls: the mean without the zero inflation; for zinb
            # log(kappa) without the Jacobian.
            @test abs(got[1] - moments(; ignore_zero = true)[1]) / se[1] > LLC_Z
            family === :zinb &&
                @test abs(got[3] - moments(; jacobian = false)[3]) / se[3] > LLC_Z
        end
    end

    @testset "prior draws against the sampler (Geweke), zero-inflated negative binomial" begin
        # Successive conditionals: draw y | f, f0, f1, kappa, then one sweep.
        # The stationary marginal is the prior: log f(x) and log f0 - log f1
        # have mean 0 and variances a0^2 and 2 a0_zero^2; log(kappa) has the
        # mean digamma(a) - digamma(b) and P(kappa <= 1) = I_{1/2}(a, b) of
        # the beta prime; the tree sizes follow the enumerated tree prior.
        X = [0.0 1.0; 1.0 0.0; 2.0 2.0; 3.0 1.0; 4.0 0.0]
        n, m, mz, a0, az = 5, 2, 2, 0.8, 0.7
        ak, bk = 5.0, 3.0
        c, d = BART._llm_calibrate(a0, m)
        cz, dz = BART._llm_calibrate(az, mz)
        data = BARTData(X, ones(n))
        prior = BART.TreePrior(; alpha = 0.95, beta = 1.0, max_depth = 2)
        support = TreeReference.Support(
            Matrix{Float64}(X), deepcopy(data.cutpoints), 0.95, 1.0,
            2, 1, ones(2)
        )
        trees = TreeReference.enumerate_trees(support)
        leaves_of(tr) = tr === nothing ? 1 : leaves_of(tr[3]) + leaves_of(tr[4])
        prior_leaves = sum(p * leaves_of(tr) for (tr, p) in trees)
        prior_root = sum(p for (tr, p) in trees if tr === nothing)
        mu0 = fill(1.5, n)
        chains = 30
        stats = zeros(chains, 8)
        for chain in 1:chains
            rng = StableRNG(5500 + chain)
            ga = BART._rand_gamma(rng, ak)
            st = BART._LLCState(
                :zinb, data, prior, BART.MoveProposal(), zeros(n), mu0, m, c, d,
                mz, cz, dz, (ak, bk), ga / BART._rand_gamma(rng, bk), 0.7, rng
            )
            for h in 1:m
                st.mean.trees[1][h].tree.value[1] = BART._llm_rand_prior_leaf(rng, c, d)
                BART._llm_apply!(st.mean, 1, h, 1.0)
            end
            for j in 1:2, h in 1:mz
                st.zero.trees[j][h].tree.value[1] = BART._llm_rand_prior_leaf(rng, cz, dz)
                BART._llm_apply!(st.zero, j, h, 1.0)
            end
            total = zeros(8)
            kept = 0
            for k in 1:4_000
                for i in 1:n
                    e0, e1 = st.zero.eta[i, 1], st.zero.eta[i, 2]
                    excess = rand(rng) < exp(e0) / (exp(e0) + exp(e1))
                    rate = mu0[i] * exp(st.mean.eta[i, 1]) *
                        BART._rand_gamma(rng, st.kappa) / st.kappa
                    st.y[i] = excess ? 0.0 : llc_rand_poisson(rng, rate)
                end
                BART._llc_sweep!(st)
                k > 500 || continue
                v = log(st.kappa)
                lo = st.zero.eta[1, 1] - st.zero.eta[1, 2]
                total .+= (
                    st.mean.eta[1, 1], st.mean.eta[1, 1]^2, lo, lo^2, v, v <= 0,
                    st.mean.trees[1][1].tree.nleaves == 1, st.zero.trees[2][1].tree.nleaves,
                )
                kept += 1
            end
            stats[chain, :] = total ./ kept
        end
        got = vec(mean(stats; dims = 1))
        se = vec(std(stats; dims = 1)) ./ sqrt(chains)
        expected = [
            0.0, a0^2, 0.0, 2az^2, digamma(ak) - digamma(bk), beta_inc(ak, bk, 0.5)[1],
            prior_root, prior_leaves,
        ]
        z = abs.(got .- expected) ./ se
        @test maximum(z) < LLC_Z
        @test se[1] < 0.05 && se[2] < 0.08 && se[3] < 0.05 && se[4] < 0.1 && se[5] < 0.05 &&
            se[6] < 0.02 && se[7] < 0.02 && se[8] < 0.06
        llc_progress(
            "log-linear count, Geweke (zinb): |z| = ", round.(z; digits = 2),
            ", se = ", round.(se; digits = 4)
        )
        # Negative control: the mean of log(kappa) that the random walk would
        # target without its Jacobian, the beta prime (a - 1, b + 1).
        @test abs(got[5] - (digamma(ak - 1) - digamma(bk + 1))) / se[5] > LLC_Z
    end

    @testset "predictive counts" begin
        # A fit with one draw: its predictive counts against the pmf of that
        # draw (zero-inflated negative binomial), with the Poisson pmf as the
        # negative control.
        X = reshape(collect(0.0:0.25:1.0), 5, 1)
        y = [0, 2, 0, 5, 1]
        fit = bart_loglinear_count(
            X, y; family = :zinb, ntrees = 2, ntrees_zero = 2, nsave = 1,
            nburn = 20, seed = 61
        )
        x = [0.6;;]
        m = predict(fit, x; quantity = :count_mean)[1]
        excess = predict(fit, x; quantity = :excess_zero)[1]
        k = fit.kappa[1, 1]
        N = 60_000
        rng = StableRNG(62)
        counts = [posterior_predictive(fit, x; rng = rng)[1, 1, 1] for _ in 1:N]
        for j in 0:4
            p = (j == 0) * excess + (1 - excess) * exp(llc_nb(j, m, k))
            se = sqrt(p * (1 - p) / N)
            @test abs(mean(counts .== j) - p) / se < LLC_Z
        end
        p0 = (1 - excess) * exp(llc_pois(1, m))
        @test abs(mean(counts .== 1) - p0) / sqrt(p0 * (1 - p0) / N) > LLC_Z
        @test predict(fit, x)[1] ≈ (1 - excess) * m
    end

    @testset "recovery of a mean function and the dispersion" begin
        rng = StableRNG(71)
        n = 400
        X = rand(rng, n, 2)
        truth(x) = exp(0.5 + 1.2 * sin(2pi * x[1]))
        kappa = 3.0
        y = [llc_rand_poisson(rng, truth(X[i, :]) * BART._rand_gamma(rng, kappa) / kappa) for i in 1:n]
        fit = bart_loglinear_count(
            X, y; family = :negbin, ntrees = 50, nsave = 300, nburn = 300,
            seed = 72
        )
        Xtest = rand(rng, 200, 2)
        mtest = [truth(Xtest[i, :]) for i in 1:200]
        error = mean(abs.(predict(fit, Xtest) .- mtest))
        @test error < 0.5
        @test mean(abs.(mean(y) .- mtest)) > 2 * error
        @test 1.5 < mean(fit.kappa) < 6.0
        llc_progress(
            "log-linear count, recovery: mean absolute error = ", round(error; digits = 3),
            ", posterior mean kappa = ", round(mean(fit.kappa); digits = 2)
        )
    end

    @testset "interface" begin
        X = reshape(collect(0.01:0.02:0.99), 50, 1)
        y = [x < 0.4 ? 0 : x < 0.7 ? 3 : 8 for x in vec(X)]
        y[1:3:end] .= 0
        kw = (ntrees = 4, nsave = 12, nburn = 10)
        fit = bart_loglinear_count(X, y; family = :zinb, ntrees_zero = 3, kw..., seed = 11)
        @test sprint(show, fit) ==
            "LogLinearCountFit(:zinb, 12 draws, 4 trees, 3 + 3 zero-inflation trees)"
        @test length(fit.trees) == 12 && all(length.(fit.trees) .== 4)
        @test all(length(f[j]) == 3 for f in fit.zero_trees for j in 1:2)
        @test fit.mu0 == sum(y) / 50 && fit.exposure == ones(50)
        @test fit.kappa_prior == (5.0, 3.0) && size(fit.kappa) == (12, 1)
        @test fit.kappa_acceptance.proposed == 12 && length(fit.kappa_step) == 1
        # Deterministic given the seed.
        again = bart_loglinear_count(X, y; family = :zinb, ntrees_zero = 3, kw..., seed = 11)
        @test predict(again, X; draws = true) == predict(fit, X; draws = true)
        @test again.kappa == fit.kappa
        # Chain c of a several-chain run is the one-chain run of its stream.
        two = bart_loglinear_count(
            X, y; family = :zinb, ntrees_zero = 3, kw..., nchains = 2,
            seed = 11
        )
        @test predict(two, X; draws = true)[:, 1, :] == predict(fit, X; draws = true)[:, 1, :]
        @test size(predict(two, X; draws = true)) == (12, 2, 50)
        @test bart_loglinear_count(X, y; kw..., rng = StableRNG(3)).seed === nothing
        # Exposures and offsets.
        t = collect(range(0.5, 2.0; length = 50))
        e1 = bart_loglinear_count(X, y; family = :negbin, exposure = t, kw..., seed = 12)
        e2 = bart_loglinear_count(X, y; family = :negbin, offset = log.(t), kw..., seed = 12)
        @test e1.exposure ≈ e2.exposure && e1.mu0 ≈ sum(y) / sum(t)
        @test predict(e1, X[1:3, :]; exposure = t[1:3]) ≈ predict(e1, X[1:3, :]) .* t[1:3]
        @test predict(e1, X[1:3, :]; offset = log(2.0)) ≈ 2 .* predict(e1, X[1:3, :])
        @test fitted(e1) ≈ predict(e1, X; exposure = t)
        @test bart_loglinear_count(X, y; mu0 = 2.0, kw..., seed = 1).mu0 == 2.0
        # Reading the fit.
        p = predict(fit, X[1:3, :])
        draws = predict(fit, X[1:3, :]; draws = true)
        @test draws ≈ predict(fit, X[1:3, :]; quantity = :count_mean, draws = true) .*
            (1 .- predict(fit, X[1:3, :]; quantity = :excess_zero, draws = true))
        @test vec(mean(draws; dims = (1, 2))) ≈ p
        ci = credible_interval(fit, X[1:3, :]; level = 0.9)
        @test all(ci.lower .<= p .<= ci.upper)
        exc = credible_interval(fit, X[1:3, :]; quantity = :excess_zero)
        @test all(0 .<= exc.lower .<= exc.upper .<= 1)
        outcomes = posterior_predictive(fit, X[1:3, :]; rng = StableRNG(4))
        @test size(outcomes) == (12, 1, 3) && eltype(outcomes) == Int && all(>=(0), outcomes)
        @test outcomes == posterior_predictive(fit, X[1:3, :]; rng = StableRNG(4))
        interval = predictive_interval(fit, X[1:3, :]; rng = StableRNG(4))
        @test all(interval.lower .<= interval.upper)
        @test fitted(fit) ≈ predict(fit, X)
        # Split counts, inclusion, acceptance, diagnostics, partial dependence.
        counts = varcount(two)
        @test size(counts) == (12, 2, 1)
        @test counts[3, 2, 1] == sum(length(collect(internal_nodes(tr))) for tr in two.trees[15]) +
            sum(
            length(collect(internal_nodes(tr)))
                for f in two.zero_trees[15] for tr in f
        )
        inclusion = variable_inclusion(two)
        @test inclusion.names == ["x1"] && size(inclusion.counts) == (12, 2, 1)
        rates = acceptance_rates(fit)
        @test keys(rates) == (:grow, :prune, :change, :swap, :overall, :kappa)
        @test rates.kappa == fit.kappa_acceptance.accepted / 12
        @test isnan(acceptance_rates(bart_loglinear_count(X, y; kw..., seed = 2)).kappa)
        diagnostics = convergence_diagnostics(two)
        @test diagnostics.parameters == ["mean_f", "kappa"]
        @test isequal(diagnostics.acceptance, acceptance_rates(two))
        @test convergence_diagnostics(
            bart_loglinear_count(
                X, y; family = :zip, kw...,
                seed = 3
            )
        ).parameters == ["mean_f"]
        chains = MCMCChains.Chains(two)
        @test size(chains) == (12, 2, 2)
        pd = partial_dependence(fit, 1; ngrid = 5)
        @test length(pd.mean) == 5
        # Saving: predictions of the loaded fit are bit-identical.
        for f in (two, e1, bart_loglinear_count(X, y; kw..., seed = 5))
            for format in (:binary, :json)
                io = IOBuffer()
                save_fit(io, f; format = format)
                loaded = load_fit(seekstart(io))
                @test loaded isa LogLinearCountFit
                @test predict(loaded, X; draws = true) == predict(f, X; draws = true)
                @test isequal(loaded.kappa, f.kappa) && loaded.acceptance == f.acceptance
                @test loaded.zero_acceptance == f.zero_acceptance && loaded.family == f.family
            end
        end
        document = BART._fit_document(fit)
        @test document["version"] == 15
        document["version"] = 10
        @test occursin(
            "record of version 10 holds a LogLinearCountFit, added in version 11",
            llc_message(() -> BART._fit_from_document(document))
        )
    end

    @testset "a seeded multi-chain run does not depend on the number of threads" begin
        code = """
        using BayesianAdditiveRegressionTrees, SHA
        X = reshape(collect(0.01:0.02:0.99), 50, 1)
        y = [x < 0.4 ? 0 : x < 0.7 ? 3 : 8 for x in vec(X)]; y[1:3:end] .= 0
        f = bart_loglinear_count(X, y; family = :zinb, ntrees = 4, ntrees_zero = 3, nsave = 10,
            nburn = 10, nchains = 3, seed = 9)
        print(bytes2hex(sha256(reinterpret(UInt8, vcat(vec(predict(f, X; draws = true)),
            vec(f.kappa), f.kappa_step)))))
        """
        project = Base.active_project()
        digests = map((1, 2)) do threads
            cmd = addenv(
                `$(Base.julia_cmd()) --project=$project -e $code`,
                "JULIA_NUM_THREADS" => string(threads)
            )
            read(cmd, String)
        end
        @test digests[1] == digests[2] && length(digests[1]) == 64
    end

    @testset "refusals" begin
        X = reshape(collect(1.0:6.0), 6, 1)
        y = [1, 0, 3, 2, 0, 1]
        kw = (ntrees = 2, nsave = 2, nburn = 0, seed = 1)
        @test occursin(
            "weights", llc_message(
                () -> bart_loglinear_count(
                    X, y; kw...,
                    weights = ones(6)
                )
            )
        )
        @test_throws ArgumentError bart_loglinear_count(X, y; kw..., weight_convention = :x)
        @test occursin(
            "family must be one of",
            llc_message(() -> bart_loglinear_count(X, y; kw..., family = :hurdle))
        )
        @test occursin(
            "kappa_prior is a parameter of the negative binomial families",
            llc_message(() -> bart_loglinear_count(X, y; kw..., kappa_prior = (2.0, 2.0)))
        )
        @test occursin(
            "kappa_step is a parameter", llc_message(
                () ->
                bart_loglinear_count(X, y; kw..., family = :zip, kappa_step = 0.5)
            )
        )
        @test occursin(
            "ntrees_zero is a parameter of the zero-inflated families",
            llc_message(() -> bart_loglinear_count(X, y; kw..., family = :negbin, ntrees_zero = 5))
        )
        @test occursin(
            "a0_zero is a parameter", llc_message(
                () ->
                bart_loglinear_count(X, y; kw..., a0_zero = 1.0)
            )
        )
        @test occursin(
            "nonnegative integers", llc_message(
                () ->
                bart_loglinear_count(X, y .+ 0.5; kw...)
            )
        )
        @test occursin("nonnegative integers", llc_message(() -> bart_loglinear_count(X, -y; kw...)))
        @test occursin(
            "nonnegative integers", llc_message(
                () ->
                bart_loglinear_count(X, [1, 0, missing, 2, 0, 1]; kw...)
            )
        )
        @test occursin(
            "nonnegative integers", llc_message(
                () ->
                bart_loglinear_count(X, Bool[1, 0, 1, 1, 0, 1]; kw...)
            )
        )
        @test occursin(
            "every count is zero", llc_message(
                () ->
                bart_loglinear_count(X, zeros(Int, 6); kw...)
            )
        )
        @test bart_loglinear_count(X, zeros(Int, 6); kw..., mu0 = 0.5).mu0 == 0.5
        @test occursin(
            "not both", llc_message(
                () ->
                bart_loglinear_count(X, y; kw..., exposure = 1.0, offset = 0.0)
            )
        )
        @test occursin(
            "exposure must be positive", llc_message(
                () ->
                bart_loglinear_count(X, y; kw..., exposure = [1, 1, 0, 1, 1, 1])
            )
        )
        @test_throws DimensionMismatch bart_loglinear_count(X, y; kw..., exposure = ones(5))
        @test_throws DimensionMismatch bart_loglinear_count(X[1:5, :], y; kw...)
        @test_throws ArgumentError bart_loglinear_count(
            X, y; kw..., family = :negbin,
            kappa_prior = (0.0, 1.0)
        )
        @test_throws ArgumentError bart_loglinear_count(
            X, y; kw..., family = :negbin,
            kappa_step = -1.0
        )
        @test_throws ArgumentError bart_loglinear_count(X, y; kw..., ntrees = 0)
        @test_throws ArgumentError bart_loglinear_count(X, y; kw..., a0 = 0.0)
        @test_throws MethodError bart_loglinear_count(X, y; kw..., ngfr = 2)
        fit = bart_loglinear_count(X, y; kw...)
        @test occursin(
            "needs a zero-inflated family",
            llc_message(() -> predict(fit, X; quantity = :excess_zero))
        )
        @test occursin(
            "quantity must be one of",
            llc_message(() -> predict(fit, X; quantity = :rate))
        )
        @test_throws DimensionMismatch predict(fit, X; exposure = ones(2))
        # A fixed random-walk scale is not adapted.
        nb = bart_loglinear_count(
            X, y; family = :negbin, kappa_step = 0.4, ntrees = 2, nsave = 2,
            nburn = 5, seed = 1
        )
        @test nb.kappa_step == [0.4]
    end
end
