#!/usr/bin/env julia
#
# Data-generation script for the vignette datasets. Every dataset used by a
# vignette is simulated here from the data-generating process stated in that
# vignette's text, with a fixed seed, so that data and narrative cannot drift
# apart. The CSV files are checked in and are never edited by hand.
#
# Usage (from the repository root or from vignettes/):
#   julia --project=vignettes vignettes/generate_data.jl
#
# Each variable is drawn in its own vectorized pass, so that the stream one
# variable consumes does not depend on another variable's sampler.

using Random

const VIGNETTES = @__DIR__

function write_csv(path::String, columns::AbstractVector{<:Pair{String, <:AbstractVector}})
    open(path, "w") do io
        println(io, join((first(column) for column in columns), ","))
        for i in eachindex(last(first(columns)))
            println(io, join((string(last(column)[i]) for column in columns), ","))
        end
    end
    return println("wrote ", path)
end

# Friedman's five-dimensional test function (Friedman 1991, "Multivariate
# adaptive regression splines", Annals of Statistics 19(1), section 4.3).
friedman(x1, x2, x3, x4, x5) = 10 * sin(pi * x1 * x2) + 20 * (x3 - 0.5)^2 + 10 * x4 + 5 * x5

# ── 01_introduction: data.csv, data_test.csv ────────────────────────────────
#   x1, ..., x10 ~ U(0, 1) independently; only x1, ..., x5 enter the mean:
#   f(x) = 10 sin(pi x1 x2) + 20 (x3 - 0.5)^2 + 10 x4 + 5 x5
#   y = f(x) + e,  e ~ N(0, 1)
# 500 training rows (predictors, y and the true f) and 500 test rows
# (predictors and the true f).
function gen_friedman()
    rng = Xoshiro(20261127)
    n, ntest, p = 500, 500, 10
    X = rand(rng, n, p)
    Xtest = rand(rng, ntest, p)
    noise = randn(rng, n)
    f = friedman.(X[:, 1], X[:, 2], X[:, 3], X[:, 4], X[:, 5])
    ftest = friedman.(Xtest[:, 1], Xtest[:, 2], Xtest[:, 3], Xtest[:, 4], Xtest[:, 5])
    names = ["x$j" for j in 1:p]
    write_csv(
        joinpath(VIGNETTES, "01_introduction", "data.csv"),
        vcat([names[j] => X[:, j] for j in 1:p], ["y" => f .+ noise, "f" => f])
    )
    return write_csv(
        joinpath(VIGNETTES, "01_introduction", "data_test.csv"),
        vcat([names[j] => Xtest[:, j] for j in 1:p], ["f" => ftest])
    )
end

# Missing values are written as empty fields, which CSV.jl reads as
# `missing` and R's read.csv reads as NA with na.strings = "".
csv_value(x) = ismissing(x) ? "" : string(x)

function write_csv_missing(path::String, columns)
    open(path, "w") do io
        println(io, join((first(column) for column in columns), ","))
        for i in eachindex(last(first(columns)))
            println(io, join((csv_value(last(column)[i]) for column in columns), ","))
        end
    end
    return println("wrote ", path)
end

# ── 02_priors_and_calibration: data.csv ─────────────────────────────────────
#   x ~ U(0, 1); f(x) = sin(2 pi x) + 2 x^2; y = f(x) + e, e ~ N(0, 0.3^2).
#   150 rows (x, y and the true f).
function gen_priors()
    rng = Xoshiro(20261202)
    n = 150
    x = rand(rng, n)
    noise = randn(rng, n)
    f = sin.(2pi .* x) .+ 2 .* x .^ 2
    return write_csv(
        joinpath(VIGNETTES, "02_priors_and_calibration", "data.csv"),
        ["x" => x, "y" => f .+ 0.3 .* noise, "f" => f]
    )
end

# ── 03_convergence_and_diagnostics: data.csv ────────────────────────────────
#   The Friedman function of 01 on ten U(0, 1) predictors, of which x1..x5
#   matter, with N(0, 1) noise; 300 rows (predictors, y and the true f).
function gen_convergence()
    rng = Xoshiro(20261203)
    n, p = 300, 10
    X = rand(rng, n, p)
    noise = randn(rng, n)
    f = friedman.(X[:, 1], X[:, 2], X[:, 3], X[:, 4], X[:, 5])
    names = ["x$j" for j in 1:p]
    return write_csv(
        joinpath(VIGNETTES, "03_convergence_and_diagnostics", "data.csv"),
        vcat([names[j] => X[:, j] for j in 1:p], ["y" => f .+ noise, "f" => f])
    )
end

# ── 06_categorical_and_missing: data.csv, data_test.csv ─────────────────────
#   x ~ U(0, 1); colour in {red, green, blue} with probabilities
#   0.5, 0.3, 0.2; size in {S, M, L} (ordered) with equal probabilities;
#   w ~ U(0, 1); z ~ U(0, 1) is irrelevant.
#   f = 2 sin(2 pi x) + 1.5 [colour = red] - 1 [colour = blue]
#       + 0.75 (code(size) - 1) + 2 w,      code(S, M, L) = 1, 2, 3
#   y = f + e, e ~ N(0, 0.5^2).
#   w is then made missing with probability 0.5 when colour = blue and 0.1
#   otherwise, so its missingness depends on another predictor (missing at
#   random given colour). 400 training rows (y and f included) and 200 test
#   rows (f only), from the same process.
function gen_categorical()
    rng = Xoshiro(20261206)
    sizes = ["S", "M", "L"]
    function draw(n)
        x = rand(rng, n)
        u = rand(rng, n)
        colour = [ui < 0.5 ? "red" : ui < 0.8 ? "green" : "blue" for ui in u]
        size_code = rand(rng, 1:3, n)
        w = rand(rng, n)
        z = rand(rng, n)
        noise = randn(rng, n)
        hide = rand(rng, n)
        f = 2 .* sin.(2pi .* x) .+ 1.5 .* (colour .== "red") .- 1.0 .* (colour .== "blue") .+
            0.75 .* (size_code .- 1) .+ 2 .* w
        w_observed = Union{Missing, Float64}[
            hide[i] < (colour[i] == "blue" ? 0.5 : 0.1) ?
                missing : w[i] for i in 1:n
        ]
        return (
            x = x, colour = colour, size = sizes[size_code], w = w_observed, z = z,
            y = f .+ 0.5 .* noise, f = f,
        )
    end
    train = draw(400)
    test = draw(200)
    columns(data, keep) = [String(k) => data[k] for k in keep]
    write_csv_missing(
        joinpath(VIGNETTES, "06_categorical_and_missing", "data.csv"),
        columns(train, (:x, :colour, :size, :w, :z, :y, :f))
    )
    return write_csv_missing(
        joinpath(VIGNETTES, "06_categorical_and_missing", "data_test.csv"),
        columns(test, (:x, :colour, :size, :w, :z, :f))
    )
end

# ── 07_migrating: data.csv ──────────────────────────────────────────────────
#   The Friedman function on five U(0, 1) predictors (all of which matter)
#   with N(0, 1) noise; 200 rows (predictors, y and the true f).
function gen_migrating()
    rng = Xoshiro(20261207)
    n, p = 200, 5
    X = rand(rng, n, p)
    noise = randn(rng, n)
    f = friedman.(X[:, 1], X[:, 2], X[:, 3], X[:, 4], X[:, 5])
    names = ["x$j" for j in 1:p]
    return write_csv(
        joinpath(VIGNETTES, "07_migrating", "data.csv"),
        vcat([names[j] => X[:, j] for j in 1:p], ["y" => f .+ noise, "f" => f])
    )
end

# ── 08_grow_from_root: data.csv, data_test.csv ─────────────────────────────
#   Friedman's function on ten U(0, 1) predictors (the first five matter)
#   with N(0, 1) noise; 1000 training rows (predictors, y and the true f) and
#   500 test rows (predictors and the true f).
function gen_gfr()
    rng = Xoshiro(20261208)
    n, ntest, p = 1000, 500, 10
    X = rand(rng, n, p)
    Xtest = rand(rng, ntest, p)
    noise = randn(rng, n)
    f = friedman.(X[:, 1], X[:, 2], X[:, 3], X[:, 4], X[:, 5])
    ftest = friedman.(Xtest[:, 1], Xtest[:, 2], Xtest[:, 3], Xtest[:, 4], Xtest[:, 5])
    names = ["x$j" for j in 1:p]
    write_csv(
        joinpath(VIGNETTES, "08_grow_from_root", "data.csv"),
        vcat([names[j] => X[:, j] for j in 1:p], ["y" => f .+ noise, "f" => f])
    )
    return write_csv(
        joinpath(VIGNETTES, "08_grow_from_root", "data_test.csv"),
        vcat([names[j] => Xtest[:, j] for j in 1:p], ["f" => ftest])
    )
end

# ── 09_leaf_regression: data.csv, data_test.csv ─────────────────────────────
#   x1, ..., x5 ~ U(0, 1) and z ~ N(0, 1) independently; the mean is linear in
#   z with an intercept and a slope that vary with x:
#   a(x) = 2 sin(pi x1),  b(x) = 1 + 2 [x2 > 0.5] - x3
#   y = a(x) + b(x) z + e,  e ~ N(0, 0.5^2)
# 600 training rows (predictors, z, y and the true a and b) and 400 test rows
# (predictors, z and the true a and b).
function gen_leaf_regression()
    rng = Xoshiro(20261209)
    n, ntest, p = 600, 400, 5
    X = rand(rng, n, p)
    Xtest = rand(rng, ntest, p)
    z = randn(rng, n)
    ztest = randn(rng, ntest)
    noise = 0.5 .* randn(rng, n)
    a(X) = [2 * sin(pi * X[i, 1]) for i in axes(X, 1)]
    b(X) = [1 + 2 * (X[i, 2] > 0.5) - X[i, 3] for i in axes(X, 1)]
    names = ["x$j" for j in 1:p]
    write_csv(
        joinpath(VIGNETTES, "09_leaf_regression", "data.csv"),
        vcat(
            [names[j] => X[:, j] for j in 1:p],
            ["z" => z, "y" => a(X) .+ b(X) .* z .+ noise, "a" => a(X), "b" => b(X)]
        )
    )
    return write_csv(
        joinpath(VIGNETTES, "09_leaf_regression", "data_test.csv"),
        vcat(
            [names[j] => Xtest[:, j] for j in 1:p],
            ["z" => ztest, "a" => a(Xtest), "b" => b(Xtest)]
        )
    )
end

# The standard normal distribution function, for the true probabilities
# written next to the simulated data (Base has no erfc, and this script
# depends on nothing but Random): erfc by the Maclaurin series of erf for
# |x| < 3 (absolute error about 1e-12 at the ends) and by the continued
# fraction of the tail beyond.
normal_cdf(z) = 0.5 * erfc_approx(-z / sqrt(2))
function erfc_approx(x::Float64)
    if abs(x) < 3
        term, total, k = x, x, 0
        while abs(term) > 1.0e-17 * abs(total)
            k += 1
            term *= -x^2 / k
            total += term / (2k + 1)
        end
        return 1 - 2 / sqrt(pi) * total
    end
    # Continued fraction for x >= 3 (and the reflection for x <= -3).
    y = abs(x)
    f = y
    for n in 60:-1:1
        f = y + (n / 2) / f
    end
    tail = exp(-y^2) / sqrt(pi) / f
    return x > 0 ? tail : 2 - tail
end

# ── 04_classification: binary.csv, binary_test.csv, classes.csv, classes_test.csv
#   Binary: x1, ..., x5 ~ U(0, 1) (x4 and x5 irrelevant);
#     P(y = 1 | x) = Phi(1.5 sin(pi x1) + 2 (x2 - 0.5) - 1.5 [x3 > 0.7] - 0.5)
#     (a probit model); 500 training rows (predictors, y and the true
#     probability p) and 500 test rows (predictors and p).
#   Classes: x1, x2, x3 ~ U(0, 1) (x3 irrelevant); three classes A, B, C with
#     probabilities proportional to exp(eta), eta_A = 0,
#     eta_B = 3 (x1 - 0.5), eta_C = 2.5 sin(pi x2) - 1.5
#     (a multinomial logit model); 600 training rows (predictors, class and
#     the true probabilities pA, pB, pC) and 300 test rows (predictors and
#     the true probabilities).
function gen_classification()
    rng = Xoshiro(20261204)
    binary_p(X) = [
        normal_cdf(
            1.5 * sin(pi * X[i, 1]) + 2 * (X[i, 2] - 0.5) -
                1.5 * (X[i, 3] > 0.7) - 0.5
        ) for i in axes(X, 1)
    ]
    X = rand(rng, 500, 5)
    Xtest = rand(rng, 500, 5)
    u = rand(rng, 500)
    p = binary_p(X)
    names = ["x$j" for j in 1:5]
    write_csv(
        joinpath(VIGNETTES, "04_classification", "binary.csv"),
        vcat(
            [names[j] => X[:, j] for j in 1:5],
            Pair{String, AbstractVector}["y" => Int.(u .< p), "p" => p]
        )
    )
    write_csv(
        joinpath(VIGNETTES, "04_classification", "binary_test.csv"),
        vcat([names[j] => Xtest[:, j] for j in 1:5], ["p" => binary_p(Xtest)])
    )
    function class_p(X)
        out = zeros(size(X, 1), 3)
        for i in axes(X, 1)
            eta = (0.0, 3 * (X[i, 1] - 0.5), 2.5 * sin(pi * X[i, 2]) - 1.5)
            total = sum(exp, eta)
            out[i, :] .= exp.(eta) ./ total
        end
        return out
    end
    Z = rand(rng, 600, 3)
    Ztest = rand(rng, 300, 3)
    v = rand(rng, 600)
    P = class_p(Z)
    labels = [v[i] < P[i, 1] ? "A" : v[i] < P[i, 1] + P[i, 2] ? "B" : "C" for i in 1:600]
    Ptest = class_p(Ztest)
    write_csv(
        joinpath(VIGNETTES, "04_classification", "classes.csv"),
        vcat(
            [names[j] => Z[:, j] for j in 1:3],
            Pair{String, AbstractVector}[
                "class" => labels, "pA" => P[:, 1], "pB" => P[:, 2],
                "pC" => P[:, 3],
            ]
        )
    )
    return write_csv(
        joinpath(VIGNETTES, "04_classification", "classes_test.csv"),
        vcat(
            [names[j] => Ztest[:, j] for j in 1:3],
            ["pA" => Ptest[:, 1], "pB" => Ptest[:, 2], "pC" => Ptest[:, 3]]
        )
    )
end

# ── 12_survival: data.csv, crisk.csv ────────────────────────────────────────
#   data.csv, a log-normal accelerated failure time model: x1 ~ U(0, 1),
#     x2 ~ Bernoulli(0.5) (a treatment), x3 ~ U(0, 1) irrelevant;
#     log T = 0.5 + sin(pi x1) - 0.6 x2 + 0.5 e, e ~ N(0, 1); censoring
#     C ~ U(0, 8) independently; time = min(T, C), status = [T <= C].
#     300 rows (predictors, time, status).
#   crisk.csv, two competing causes with constant cause-specific hazards:
#     x ~ U(0, 1); lambda1(x) = 0.3 exp(x), lambda2(x) = 0.25 exp(1 - 2 x);
#     censoring C ~ U(0, 6); time = min(T1, T2, C) and status 0 (censored),
#     1 or 2 (the first cause). 300 rows (x, time, status).
function gen_survival()
    rng = Xoshiro(20261212)
    n = 300
    x1 = rand(rng, n)
    x2 = Int.(rand(rng, n) .< 0.5)
    x3 = rand(rng, n)
    e = randn(rng, n)
    c = 8 .* rand(rng, n)
    t = exp.(0.5 .+ sin.(pi .* x1) .- 0.6 .* x2 .+ 0.5 .* e)
    write_csv(
        joinpath(VIGNETTES, "12_survival", "data.csv"),
        Pair{String, AbstractVector}[
            "x1" => x1, "x2" => x2, "x3" => x3, "time" => min.(t, c),
            "status" => Int.(t .<= c),
        ]
    )
    x = rand(rng, n)
    t1 = -log.(rand(rng, n)) ./ (0.3 .* exp.(x))
    t2 = -log.(rand(rng, n)) ./ (0.25 .* exp.(1 .- 2 .* x))
    cc = 6 .* rand(rng, n)
    time = min.(t1, t2, cc)
    status = [t1[i] <= min(t2[i], cc[i]) ? 1 : t2[i] <= cc[i] ? 2 : 0 for i in 1:n]
    return write_csv(
        joinpath(VIGNETTES, "12_survival", "crisk.csv"),
        Pair{String, AbstractVector}["x" => x, "time" => time, "status" => status]
    )
end

for (generator, directory) in (
        (gen_friedman, "01_introduction"),
        (gen_priors, "02_priors_and_calibration"),
        (gen_convergence, "03_convergence_and_diagnostics"),
        (gen_categorical, "06_categorical_and_missing"), (gen_migrating, "07_migrating"),
        (gen_gfr, "08_grow_from_root"), (gen_leaf_regression, "09_leaf_regression"),
        (gen_classification, "04_classification"), (gen_survival, "12_survival"),
    )
    mkpath(joinpath(VIGNETTES, directory))
    generator()
end

# ── 11_random_effects: data.csv, data_test.csv ──────────────────────────────
#   20 schools; x1, ..., x5 ~ U(0, 1) and z ~ N(0, 1) independently;
#   school intercepts u0 ~ N(0, 0.8^2) and slopes on z u1 ~ N(0, 0.5^2);
#   f(x) = 2 sin(pi x1) + 2 (x2 - 0.5)^2 * 4 - x3
#   y = f(x) + u0[s] + u1[s] z + e,  e ~ N(0, 0.5^2)
# 600 training rows (30 per school) and 400 test rows (20 per school), with
# the true f, u0[s] and u1[s] in every row.
function gen_random_effects()
    rng = Xoshiro(20261212)
    G, n_per, ntest_per, p = 20, 30, 20, 5
    u0 = 0.8 .* randn(rng, G)
    u1 = 0.5 .* randn(rng, G)
    school = repeat(1:G, n_per)
    school_test = repeat(1:G, ntest_per)
    n, ntest = length(school), length(school_test)
    X = rand(rng, n, p)
    Xtest = rand(rng, ntest, p)
    z = randn(rng, n)
    ztest = randn(rng, ntest)
    noise = 0.5 .* randn(rng, n)
    f(X) = [2 * sin(pi * X[i, 1]) + 8 * (X[i, 2] - 0.5)^2 - X[i, 3] for i in axes(X, 1)]
    names = ["x$j" for j in 1:p]
    label(s) = "school$(lpad(s, 2, '0'))"
    write_csv(
        joinpath(VIGNETTES, "11_random_effects", "data.csv"),
        vcat(
            [names[j] => X[:, j] for j in 1:p],
            [
                "z" => z, "school" => label.(school),
                "y" => f(X) .+ u0[school] .+ u1[school] .* z .+ noise, "f" => f(X),
                "u0" => u0[school], "u1" => u1[school],
            ]
        )
    )
    return write_csv(
        joinpath(VIGNETTES, "11_random_effects", "data_test.csv"),
        vcat(
            [names[j] => Xtest[:, j] for j in 1:p],
            [
                "z" => ztest, "school" => label.(school_test), "f" => f(Xtest),
                "u0" => u0[school_test], "u1" => u1[school_test],
            ]
        )
    )
end

for (generator, directory) in ((gen_random_effects, "11_random_effects"),)
    mkpath(joinpath(VIGNETTES, directory))
    generator()
end

# ── 17_heteroskedastic: data.csv, data_test.csv ─────────────────────────────
#   x1, ..., x5 ~ U(0, 1) independently;
#   f(x) = 4 sin(pi x1) + 2 x2,   s(x) = 0.1 + 1.4 x3^2
#   y = f(x) + s(x) e,  e ~ N(0, 1)
# 800 training rows (predictors, y, the true f and s) and 500 test rows
# (predictors, a fresh response y, the true f and s).
function gen_heteroskedastic()
    rng = Xoshiro(20261217)
    n, ntest, p = 800, 500, 5
    X = rand(rng, n, p)
    Xtest = rand(rng, ntest, p)
    e = randn(rng, n)
    etest = randn(rng, ntest)
    f(X) = [4 * sin(pi * X[i, 1]) + 2 * X[i, 2] for i in axes(X, 1)]
    s(X) = [0.1 + 1.4 * X[i, 3]^2 for i in axes(X, 1)]
    names = ["x$j" for j in 1:p]
    write_csv(
        joinpath(VIGNETTES, "17_heteroskedastic", "data.csv"),
        vcat(
            [names[j] => X[:, j] for j in 1:p],
            ["y" => f(X) .+ s(X) .* e, "f" => f(X), "s" => s(X)]
        )
    )
    return write_csv(
        joinpath(VIGNETTES, "17_heteroskedastic", "data_test.csv"),
        vcat(
            [names[j] => Xtest[:, j] for j in 1:p],
            ["y" => f(Xtest) .+ s(Xtest) .* etest, "f" => f(Xtest), "s" => s(Xtest)]
        )
    )
end

for (generator, directory) in ((gen_heteroskedastic, "17_heteroskedastic"),)
    mkpath(joinpath(VIGNETTES, directory))
    generator()
end

# ── 10_causal_forests: data.csv, data_test.csv ──────────────────────────────
#   x1, ..., x5 ~ U(0, 1) independently;
#   propensity pi(x) = 0.1 + 0.8 x1, treatment z ~ Bernoulli(pi(x));
#   prognostic mu(x) = 1 + 3 x1 + sin(pi x2), effect tau(x) = 0.5 + 2 x3
#   y = mu(x) + tau(x) z + e,  e ~ N(0, 0.5^2)
# x1 drives both the treatment and the prognosis (confounding). 600 training
# rows (predictors, z, the true propensity, y, the true mu and tau) and 400
# test rows (predictors, the true propensity, mu and tau).
function gen_causal()
    rng = Xoshiro(20261210)
    n, ntest, p = 600, 400, 5
    X = rand(rng, n, p)
    Xtest = rand(rng, ntest, p)
    u = rand(rng, n)
    e = randn(rng, n)
    prop(X) = [0.1 + 0.8 * X[i, 1] for i in axes(X, 1)]
    mu(X) = [1 + 3 * X[i, 1] + sin(pi * X[i, 2]) for i in axes(X, 1)]
    tau(X) = [0.5 + 2 * X[i, 3] for i in axes(X, 1)]
    z = Float64.(u .< prop(X))
    names = ["x$j" for j in 1:p]
    write_csv(
        joinpath(VIGNETTES, "10_causal_forests", "data.csv"),
        vcat(
            [names[j] => X[:, j] for j in 1:p],
            [
                "z" => z, "pi" => prop(X), "y" => mu(X) .+ tau(X) .* z .+ 0.5 .* e,
                "mu" => mu(X), "tau" => tau(X),
            ]
        )
    )
    return write_csv(
        joinpath(VIGNETTES, "10_causal_forests", "data_test.csv"),
        vcat(
            [names[j] => Xtest[:, j] for j in 1:p],
            ["pi" => prop(Xtest), "mu" => mu(Xtest), "tau" => tau(Xtest)]
        )
    )
end

# ── 18_cloglog: data.csv, data_test.csv ─────────────────────────────────────
#   x1, ..., x4 ~ U(0, 1) independently;
#   eta(x) = 1.5 sin(pi x1) + 2 (x2 - 0.5) - 2;
#   four ordered categories 1..4 with the discrete hazards
#   P(Y = k | Y >= k, x) = 1 - exp(-exp(g_k + eta(x))), (g_1, g_2, g_3) = (0, 0.5, 1),
#   so P(Y <= k | x) = 1 - exp(-exp(eta(x)) c_k), c_k = sum_{j <= k} exp(g_j).
# Y is drawn by inversion of one uniform per row. 800 training rows
# (predictors, y, eta) and 500 test rows (predictors, eta and the true
# probabilities p1, ..., p4).
function gen_cloglog()
    rng = Xoshiro(20261218)
    n, ntest, p = 800, 500, 4
    X = rand(rng, n, p)
    Xtest = rand(rng, ntest, p)
    u = rand(rng, n)
    eta(X) = [1.5 * sin(pi * X[i, 1]) + 2 * (X[i, 2] - 0.5) - 2 for i in axes(X, 1)]
    c = cumsum(exp.([0.0, 0.5, 1.0]))
    function probabilities(e)
        s = exp.(-exp(e) .* c)
        return [1 - s[1], s[1] - s[2], s[2] - s[3], s[3]]
    end
    P = reduce(vcat, (probabilities(e)' for e in eta(X)))
    y = [something(findfirst(>=(u[i]), cumsum(P[i, :])), 4) for i in 1:n]
    Ptest = reduce(vcat, (probabilities(e)' for e in eta(Xtest)))
    names = ["x$j" for j in 1:p]
    write_csv(
        joinpath(VIGNETTES, "18_cloglog", "data.csv"),
        vcat([names[j] => X[:, j] for j in 1:p], ["y" => y, "eta" => eta(X)])
    )
    return write_csv(
        joinpath(VIGNETTES, "18_cloglog", "data_test.csv"),
        vcat(
            [names[j] => Xtest[:, j] for j in 1:p],
            ["eta" => eta(Xtest)], ["p$k" => Ptest[:, k] for k in 1:4]
        )
    )
end

for (generator, directory) in ((gen_causal, "10_causal_forests"), (gen_cloglog, "18_cloglog"))
    mkpath(joinpath(VIGNETTES, directory))
    generator()
end

# ── 13_soft_trees: data.csv, data_test.csv ──────────────────────────────────
#   x1, ..., x10 ~ U(0, 1) independently; only x1, x2, x3 enter the mean:
#   f(x) = sin(2 pi x1) + 2 x2^2 + x3,  y = f(x) + 0.3 e,  e ~ N(0, 1)
# 300 training rows and 500 test rows (predictors, y and the true f).
function gen_soft_trees()
    rng = Xoshiro(20261301)
    n, ntest, p = 300, 500, 10
    X = rand(rng, n, p)
    Xtest = rand(rng, ntest, p)
    e = randn(rng, n)
    etest = randn(rng, ntest)
    f(X) = [sin(2pi * X[i, 1]) + 2 * X[i, 2]^2 + X[i, 3] for i in axes(X, 1)]
    names = ["x$j" for j in 1:p]
    write_csv(
        joinpath(VIGNETTES, "13_soft_trees", "data.csv"),
        vcat([names[j] => X[:, j] for j in 1:p], ["y" => f(X) .+ 0.3 .* e, "f" => f(X)])
    )
    return write_csv(
        joinpath(VIGNETTES, "13_soft_trees", "data_test.csv"),
        vcat(
            [names[j] => Xtest[:, j] for j in 1:p],
            ["y" => f(Xtest) .+ 0.3 .* etest, "f" => f(Xtest)]
        )
    )
end

for (generator, directory) in ((gen_soft_trees, "13_soft_trees"),)
    mkpath(joinpath(VIGNETTES, directory))
    generator()
end

# ── 19_categorical_subsets: data.csv, network.csv ───────────────────────────
#   data.csv: g has levels g1, ..., g8, each row missing with probability
#   0.1 (an empty field); z ~ N(0, 1);
#   y = b0(g) + b1(g) z + 0.5 e,  e ~ N(0, 1), with
#   b0 = (1, 1, 1, -1, -1, 0, 0, 2) and b1 = (1, 1, 0, 0, -1, -1, 0.5, 0.5)
#   by level, b0 = 0.5 and b1 = 0 when g is missing. 400 rows, with the true
#   b0 and b1.
#   network.csv: v has levels v01, ..., v12, the cells of a 3 x 4 grid
#   (v((r - 1) 4 + c) in row r, column c); 20 rows per level;
#   y = f(v) + 0.5 e with f = 0.8 (r - 2) + 0.6 sin(c). 240 rows, with the
#   true f.
function gen_subsets()
    rng = Xoshiro(20261218)
    n = 400
    b0 = [1.0, 1.0, 1.0, -1.0, -1.0, 0.0, 0.0, 2.0]
    b1 = [1.0, 1.0, 0.0, 0.0, -1.0, -1.0, 0.5, 0.5]
    level = rand(rng, 1:8, n)
    is_missing = rand(rng, n) .< 0.1
    z = randn(rng, n)
    e = randn(rng, n)
    g = [is_missing[i] ? missing : "g$(level[i])" for i in 1:n]
    tb0 = [is_missing[i] ? 0.5 : b0[level[i]] for i in 1:n]
    tb1 = [is_missing[i] ? 0.0 : b1[level[i]] for i in 1:n]
    write_csv_missing(
        joinpath(VIGNETTES, "19_categorical_subsets", "data.csv"),
        ["g" => g, "z" => z, "y" => tb0 .+ tb1 .* z .+ 0.5 .* e, "b0" => tb0, "b1" => tb1]
    )
    cells = repeat(1:12, 20)
    noise = randn(rng, length(cells))
    f = [0.8 * (cld(k, 4) - 2) + 0.6 * sin(k - 4 * (cld(k, 4) - 1)) for k in cells]
    return write_csv(
        joinpath(VIGNETTES, "19_categorical_subsets", "network.csv"),
        [
            "v" => [string("v", lpad(k, 2, '0')) for k in cells], "y" => f .+ 0.5 .* noise,
            "f" => f,
        ]
    )
end

for (generator, directory) in ((gen_subsets, "19_categorical_subsets"),)
    mkpath(joinpath(VIGNETTES, directory))
    generator()
end

# ── 20_missing_data_selection: data.csv, data_test.csv ──────────────────────
#   x1, ..., x8 ~ U(0, 1) independently; only x1, ..., x5 enter the mean:
#   f(x) = Friedman's function, y = f(x) + 3 m4 + e, e ~ N(0, 1),
#   where x1 is missing completely at random with probability 0.15 and x4 is
#   missing with probability 0.3 (m4 = 1), in which case y is 3 higher
#   (informative missingness). 400 training rows and 400 test rows with a
#   fresh response; the column f is the mean f(x) + 3 m4; a missing value is
#   written as NA.
function gen_missing_data_selection()
    rng = Xoshiro(20261129)
    p = 8
    function draw(n)
        X = rand(rng, n, p)
        e = randn(rng, n)
        m1 = rand(rng, n) .< 0.15
        m4 = rand(rng, n) .< 0.3
        f = [friedman(X[i, 1], X[i, 2], X[i, 3], X[i, 4], X[i, 5]) for i in 1:n]
        y = f .+ 3 .* m4 .+ e
        cols = Any[X[:, j] for j in 1:p]
        cols[1] = [m1[i] ? "NA" : string(X[i, 1]) for i in 1:n]
        cols[4] = [m4[i] ? "NA" : string(X[i, 4]) for i in 1:n]
        return Pair{String, AbstractVector}[vcat(["x$j" => cols[j] for j in 1:p], ["y" => y, "f" => f .+ 3 .* m4])...]
    end
    write_csv(joinpath(VIGNETTES, "20_missing_data_selection", "data.csv"), draw(400))
    return write_csv(joinpath(VIGNETTES, "20_missing_data_selection", "data_test.csv"), draw(400))
end

for (generator, directory) in ((gen_missing_data_selection, "20_missing_data_selection"),)
    mkpath(joinpath(VIGNETTES, directory))
    generator()
end

# ── 21_bart_bma: data.csv, data_test.csv ────────────────────────────────────
#   x1, ..., x5 ~ U(0, 1) independently, f(x) = Friedman's function,
#   y = f(x) + e, e ~ N(0, 1); 300 training rows and 500 test rows (with a
#   fresh response and the true f).
function gen_bart_bma()
    rng = Xoshiro(20261130)
    p = 5
    function draw(n)
        X = rand(rng, n, p)
        e = randn(rng, n)
        f = [friedman(X[i, 1], X[i, 2], X[i, 3], X[i, 4], X[i, 5]) for i in 1:n]
        return vcat(["x$j" => X[:, j] for j in 1:p], ["y" => f .+ e, "f" => f])
    end
    write_csv(joinpath(VIGNETTES, "21_bart_bma", "data.csv"), draw(300))
    return write_csv(joinpath(VIGNETTES, "21_bart_bma", "data_test.csv"), draw(500))
end

for (generator, directory) in ((gen_bart_bma, "21_bart_bma"),)
    mkpath(joinpath(VIGNETTES, directory))
    generator()
end

# ── 14_bart_in_turing: data.csv, data_test.csv ──────────────────────────────
#   x1, x2 ~ U(0, 1) independently; f(x) = 1 + sin(2 pi x1) + 0.5 x2;
#   y | x ~ NegativeBinomial with mean exp(f(x)) and size r = 3, drawn as
#   Poisson(lambda), lambda ~ Gamma(shape 3, scale exp(f) / 3) (the gamma as a
#   sum of three exponentials, the Poisson by inversion).
# 300 training rows and 200 test rows (predictors, y and the true f).
function gen_bart_in_turing()
    rng = Xoshiro(20261401)
    r = 3
    function draw(n)
        X = rand(rng, n, 2)
        f = [1 + sin(2pi * X[i, 1]) + 0.5 * X[i, 2] for i in 1:n]
        y = zeros(Int, n)
        for i in 1:n
            lambda = exp(f[i]) / r * sum(randexp(rng) for _ in 1:r)
            u = rand(rng)
            k, p = 0, exp(-lambda)
            c = p
            while u > c
                k += 1
                p *= lambda / k
                c += p
            end
            y[i] = k
        end
        return X, y, f
    end
    X, y, f = draw(300)
    Xtest, ytest, ftest = draw(200)
    write_csv(
        joinpath(VIGNETTES, "14_bart_in_turing", "data.csv"),
        ["x1" => X[:, 1], "x2" => X[:, 2], "y" => y, "f" => f]
    )
    return write_csv(
        joinpath(VIGNETTES, "14_bart_in_turing", "data_test.csv"),
        ["x1" => Xtest[:, 1], "x2" => Xtest[:, 2], "y" => ytest, "f" => ftest]
    )
end

for (generator, directory) in ((gen_bart_in_turing, "14_bart_in_turing"),)
    mkpath(joinpath(VIGNETTES, directory))
    generator()
end

# ── 22_multivariate: data.csv, data_test.csv ────────────────────────────────
#   x1, ..., x4 ~ U(0, 1) independently;
#   f1 = 2 sin(pi x1) + x3, f2 = x2 + [x1 > 0.5],
#   f3 = 1.5 [x4 > 0.5] - 0.75 + (x1 - 0.5) (a latent probit scale);
#   (y1, y2) = (f1, f2) + (e1, e2) with (e1, e2) ~ N(0, [0.25 0.15; 0.15 0.36])
#   (error correlation 0.5), and y3 = [f3 + e3 > 0] with e3 ~ N(0, 1).
#   300 training rows and 500 test rows (with a fresh response and the true
#   f1, f2, f3).
function gen_multivariate()
    rng = Xoshiro(20261201)
    p = 4
    function draw(n)
        X = rand(rng, n, p)
        z1 = randn(rng, n)
        z2 = randn(rng, n)
        e3 = randn(rng, n)
        f1 = 2 .* sin.(pi .* X[:, 1]) .+ X[:, 3]
        f2 = X[:, 2] .+ (X[:, 1] .> 0.5)
        f3 = 1.5 .* (X[:, 4] .> 0.5) .- 0.75 .+ (X[:, 1] .- 0.5)
        y1 = f1 .+ 0.5 .* z1
        y2 = f2 .+ 0.3 .* z1 .+ sqrt(0.27) .* z2
        y3 = Int.(f3 .+ e3 .> 0)
        return vcat(
            ["x$j" => X[:, j] for j in 1:p],
            ["y1" => y1, "y2" => y2, "y3" => y3, "f1" => f1, "f2" => f2, "f3" => f3]
        )
    end
    write_csv(joinpath(VIGNETTES, "22_multivariate", "data.csv"), draw(300))
    return write_csv(joinpath(VIGNETTES, "22_multivariate", "data_test.csv"), draw(500))
end

for (generator, directory) in ((gen_multivariate, "22_multivariate"),)
    mkpath(joinpath(VIGNETTES, directory))
    generator()
end

# ── 05_sparse_prior: data.csv, data_test.csv ────────────────────────────────
#   x1, ..., x100 ~ U(0, 1) independently; only x1, ..., x5 enter the mean,
#   through Friedman's function: f(x) = 10 sin(pi x1 x2) + 20 (x3 - 0.5)^2
#   + 10 x4 + 5 x5; y = f(x) + e, e ~ N(0, 1). 500 training rows (predictors,
#   y and the true f) and 500 test rows (predictors and the true f).
#   Predictors are rounded to four decimals (before f is computed) to keep
#   the files small.
function gen_sparse()
    rng = Xoshiro(20261501)
    n, ntest, p = 500, 500, 100
    X = round.(rand(rng, n, p); digits = 4)
    Xtest = round.(rand(rng, ntest, p); digits = 4)
    noise = randn(rng, n)
    f = friedman.(X[:, 1], X[:, 2], X[:, 3], X[:, 4], X[:, 5])
    ftest = friedman.(Xtest[:, 1], Xtest[:, 2], Xtest[:, 3], Xtest[:, 4], Xtest[:, 5])
    names = ["x$j" for j in 1:p]
    write_csv(
        joinpath(VIGNETTES, "05_sparse_prior", "data.csv"),
        vcat([names[j] => X[:, j] for j in 1:p], ["y" => f .+ noise, "f" => f])
    )
    return write_csv(
        joinpath(VIGNETTES, "05_sparse_prior", "data_test.csv"),
        vcat([names[j] => Xtest[:, j] for j in 1:p], ["f" => ftest])
    )
end

# ── 15_gpu_sampling: data.csv ───────────────────────────────────────────────
#   Friedman's function on ten U(0, 1) predictors (the first five matter) with
#   N(0, 1) noise; 10,000 rows (predictors, y and the true f). Predictors are
#   rounded to four decimals before f is computed, and y and f are written
#   rounded to four decimals, to keep the file small. The vignette builds its
#   larger timing problems by repeating these rows.
function gen_gpu()
    rng = Xoshiro(20261502)
    n, p = 10_000, 10
    X = round.(rand(rng, n, p); digits = 4)
    noise = randn(rng, n)
    f = friedman.(X[:, 1], X[:, 2], X[:, 3], X[:, 4], X[:, 5])
    names = ["x$j" for j in 1:p]
    return write_csv(
        joinpath(VIGNETTES, "15_gpu_sampling", "data.csv"),
        vcat(
            [names[j] => X[:, j] for j in 1:p],
            ["y" => round.(f .+ noise; digits = 4), "f" => round.(f; digits = 4)]
        )
    )
end

# ── 16_performance_and_memory: data.csv ─────────────────────────────────────
#   Friedman's function on ten U(0, 1) predictors (the first five matter) with
#   N(0, 1) noise; 2,000 rows (predictors, y and the true f), rounded as for
#   15_gpu_sampling.
function gen_performance()
    rng = Xoshiro(20261601)
    n, p = 2_000, 10
    X = round.(rand(rng, n, p); digits = 4)
    noise = randn(rng, n)
    f = friedman.(X[:, 1], X[:, 2], X[:, 3], X[:, 4], X[:, 5])
    names = ["x$j" for j in 1:p]
    return write_csv(
        joinpath(VIGNETTES, "16_performance_and_memory", "data.csv"),
        vcat(
            [names[j] => X[:, j] for j in 1:p],
            ["y" => round.(f .+ noise; digits = 4), "f" => round.(f; digits = 4)]
        )
    )
end

for (generator, directory) in (
        (gen_sparse, "05_sparse_prior"), (gen_gpu, "15_gpu_sampling"),
        (gen_performance, "16_performance_and_memory"),
    )
    mkpath(joinpath(VIGNETTES, directory))
    generator()
end
