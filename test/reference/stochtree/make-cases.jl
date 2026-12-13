# Write the cases the StochTree parity fixtures are generated from.
#
#   julia test/reference/stochtree/make-cases.jl <output directory>
#
# One directory per case, each holding case.txt (key=value lines), X.f64le
# (n * p doubles, column-major) and y.f64le (n doubles). The engine is not
# involved and neither is the package.
#
# The data are made with integer arithmetic only, from a 64-bit linear
# congruential generator written out below, and every value is a dyadic
# rational with few bits. So the files are identical on every platform and do
# not depend on any library's random-number generator or elementary
# functions. Predictors take values on a coarse grid on purpose: ties are what
# make the engine's split-range and minimum-leaf-size paths interesting.

module StochTreeCases

    mutable struct LCG
        state::UInt64
    end

    # Knuth's MMIX multiplier and increment; the top 31 bits are returned.
    function next!(g::LCG)
        g.state = g.state * 0x5851f42d4c957f2d + 0x14057b7ef767814f
        return Int(g.state >> 33)
    end

    # A dyadic rational k / 2^bits with 0 <= k < 2^bits.
    unit(g::LCG, bits::Int) = (next!(g) >> (31 - bits)) / 2.0^bits

    # The sum of four such numbers, centred: exact, mean zero, range (-1, 1).
    noise(g::LCG) = (unit(g, 8) + unit(g, 8) + unit(g, 8) + unit(g, 8) - 2.0) / 2.0

    struct Case
        name::String
        note::String
        X::Matrix{Float64}
        y::Vector{Float64}
        options::Vector{Pair{String, String}}
        # Whether the engine writes its state around every tree update (step
        # fixtures) or only at the end of each sweep.
        steps::Bool
    end

    const DEFAULTS = [
        "standardize" => "true", "sample_sigma2_global" => "true",
        "sigma2_global_shape" => "0", "sigma2_global_scale" => "0", "alpha" => "0.95",
        "beta" => "2", "min_samples_leaf" => "5", "max_depth" => "10",
        "sample_sigma2_leaf" => "true", "sigma2_leaf_shape" => "3",
    ]

    function options(; num_trees, num_mcmc, seed, overrides...)
        out = Dict{String, String}(DEFAULTS)
        for (key, value) in overrides
            haskey(out, String(key)) || error("unknown option $key")
            out[String(key)] = string(value)
        end
        return vcat(
            [
                "num_trees" => string(num_trees), "num_mcmc" => string(num_mcmc),
                "seed" => string(seed),
            ], [key => out[key] for (key, _) in DEFAULTS]
        )
    end

    function small()
        g = LCG(0x0000000000000101)
        n, p = 40, 3
        X = [unit(g, 6) for _ in 1:n, _ in 1:p]
        y = [10.0 + 2.0 * X[i, 1] - X[i, 2] * X[i, 2] + noise(g) / 4.0 for i in 1:n]
        return Case(
            "small", "Engine defaults apart from the ensemble size: 5 trees, 40 " *
                "observations, 3 predictors on a grid of 64 values.", X, y,
            options(num_trees = 5, num_mcmc = 200, seed = 101), true
        )
    end

    function shallow()
        g = LCG(0x0000000000000202)
        n, p = 31, 2
        X = [unit(g, 4) for _ in 1:n, _ in 1:p]
        y = [(X[i, 1] > 0.5 ? 1.0 : -1.0) + X[i, 2] + noise(g) / 8.0 for i in 1:n]
        return Case(
            "shallow", "Depth limit 2 and minimum leaf size 3 on 31 observations, so " *
                "that proposals stop at the depth limit and at the leaf-size " *
                "check; an odd n gives a half-integer gamma shape.", X, y,
            options(
                num_trees = 3, num_mcmc = 100, seed = 202, max_depth = 2,
                min_samples_leaf = 3
            ), true
        )
    end

    function signed()
        g = LCG(0x0000000000000303)
        n = 36
        X = Matrix{Float64}(undef, n, 3)
        for i in 1:n
            X[i, 1] = unit(g, 5) - 1.0          # all negative
            X[i, 2] = Float64(next!(g) & 1)     # binary
            X[i, 3] = unit(g, 5) - 0.5          # both signs
        end
        y = [3.0 * X[i, 1] + X[i, 2] - 2.0 * X[i, 3] + noise(g) / 4.0 for i in 1:n]
        return Case(
            "signed", "A negative predictor, a binary one and one of both signs, with " *
                "minimum leaf size 2: the engine's split-range and " *
                "non-constancy tests depend on signs and on order.", X, y,
            options(num_trees = 3, num_mcmc = 100, seed = 303, min_samples_leaf = 2), true
        )
    end

    function unstandardized()
        g = LCG(0x0000000000000404)
        n, p = 30, 2
        X = [unit(g, 5) for _ in 1:n, _ in 1:p]
        y = [10.0 + X[i, 1] - X[i, 2] + noise(g) / 4.0 for i in 1:n]
        return Case(
            "unstandardized", "standardize = FALSE with a response whose mean is " *
                "about 10: the engine's starting residual adjustment " *
                "is then visibly wrong.", X, y,
            options(num_trees = 4, num_mcmc = 60, seed = 404, standardize = false), false
        )
    end

    function fixed_variances()
        g = LCG(0x0000000000000505)
        n, p = 30, 2
        X = [unit(g, 5) for _ in 1:n, _ in 1:p]
        y = [X[i, 1] * X[i, 2] + noise(g) / 4.0 for i in 1:n]
        return Case(
            "fixed-variances", "Neither variance is sampled.", X, y,
            options(
                num_trees = 3, num_mcmc = 60, seed = 505, sample_sigma2_global = false,
                sample_sigma2_leaf = false
            ), false
        )
    end

    function moderate()
        g = LCG(0x0000000000000606)
        n, p = 250, 5
        X = [unit(g, 8) for _ in 1:n, _ in 1:p]
        y = [
            4.0 * X[i, 1] * X[i, 2] + 2.0 * (X[i, 3] - 0.5) * (X[i, 3] - 0.5) + X[i, 4] +
                noise(g) / 2.0 for i in 1:n
        ]
        return Case(
            "moderate", "Every engine default except num_gfr: 200 trees, 250 " *
                "observations, 5 predictors.", X, y,
            options(num_trees = 200, num_mcmc = 60, seed = 606), false
        )
    end

    all_cases() = [small(), shallow(), signed(), unstandardized(), fixed_variances(), moderate()]

    function write_case(root::AbstractString, case::Case)
        dir = joinpath(root, case.name)
        mkpath(dir)
        n, p = size(case.X)
        open(joinpath(dir, "case.txt"), "w") do io
            println(io, "# ", case.note)
            println(io, "name=", case.name)
            println(io, "n=", n)
            println(io, "p=", p)
            println(io, "steps=", case.steps)
            for (key, value) in case.options
                println(io, key, "=", value)
            end
        end
        write(joinpath(dir, "X.f64le"), htol.(vec(case.X)))
        write(joinpath(dir, "y.f64le"), htol.(case.y))
        return dir
    end

end # module

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 1 || error("usage: julia make-cases.jl <output directory>")
    for case in StochTreeCases.all_cases()
        println(StochTreeCases.write_case(ARGS[1], case))
    end
end
