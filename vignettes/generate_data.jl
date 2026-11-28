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

function write_csv(path::String, columns::AbstractVector{<:Pair{String,<:AbstractVector}})
    open(path, "w") do io
        println(io, join((first(column) for column in columns), ","))
        for i in eachindex(last(first(columns)))
            println(io, join((string(last(column)[i]) for column in columns), ","))
        end
    end
    println("wrote ", path)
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
    write_csv(joinpath(VIGNETTES, "01_introduction", "data.csv"),
        vcat([names[j] => X[:, j] for j in 1:p], ["y" => f .+ noise, "f" => f]))
    write_csv(joinpath(VIGNETTES, "01_introduction", "data_test.csv"),
        vcat([names[j] => Xtest[:, j] for j in 1:p], ["f" => ftest]))
end

gen_friedman()
