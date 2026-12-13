# Write the cases the StochTree 0.4.5 parity fixtures of milestone M7 (part 2)
# are generated from.
#
#   julia test/reference/stochtree/m7/make-m7-cases.jl <output directory>
#
# The layout and the data generator are those of ../make-cases.jl, which this
# file includes: one directory per case with case.txt, X.f64le and y.f64le,
# made with integer arithmetic only, and for the leaf-regression cases
# basis.f64le (n * k doubles, column-major) and the key `k`. Every case also
# sets `num_gfr`; its sweeps are kept and come first.

isdefined(Main, :StochTreeCases) ||
    Base.include(Main, joinpath(@__DIR__, "..", "make-cases.jl"))

module StochTreeM7Cases

    using Main.StochTreeCases: StochTreeCases, LCG, next!, unit, noise, options

    struct M7Case
        name::String
        note::String
        X::Matrix{Float64}
        y::Vector{Float64}
        basis::Union{Nothing, Matrix{Float64}}
        options::Vector{Pair{String, String}}
    end

    m7_options(; num_gfr, kwargs...) = vcat(options(; kwargs...), ["num_gfr" => string(num_gfr)])

    # A basis value on a grid of 1/16 in [-1, 2): both signs and zero occur.
    basis_value(g) = unit(g, 4) * 3.0 - 1.0

    function basis_case(name, note, seed, n, p, k; num_trees, num_gfr, num_mcmc, kwargs...)
        g = LCG(UInt64(seed))
        X = [unit(g, 5) for _ in 1:n, _ in 1:p]
        basis = k == 1 ? [basis_value(g) for _ in 1:n, _ in 1:1] :
            hcat(ones(n), [basis_value(g) for _ in 1:n])
        y = Vector{Float64}(undef, n)
        for i in 1:n
            slope = X[i, 1] > 0.5 ? 2.0 : -1.0
            intercept = X[i, 2] > 0.25 ? 1.0 : 0.0
            w = basis[i, end]
            y[i] = intercept + slope * w + (k == 1 ? 0.5 * X[i, 2] * w : 0.0) + noise(g) / 4.0
        end
        return M7Case(
            name, note, X, y, basis,
            m7_options(; num_trees, num_mcmc, seed, num_gfr, kwargs...)
        )
    end

    all_cases() = [
        basis_case(
            "basis-uni-mcmc", "Leaf regression on one basis column with both signs and " *
                "zeros, MCMC only, leaf scale sampled: 5 trees, 48 " *
                "observations, 3 predictors.", 0x0a01, 48, 3, 1;
            num_trees = 5, num_gfr = 0, num_mcmc = 40
        ),
        basis_case(
            "basis-uni-gfr", "Leaf regression on one basis column: 3 grow-from-root " *
                "sweeps, then 15 MCMC sweeps from the last; 4 trees, 60 " *
                "observations, minimum leaf size 3.", 0x0a02, 60, 2, 1;
            num_trees = 4, num_gfr = 3, num_mcmc = 15, min_samples_leaf = 3
        ),
        basis_case(
            "basis-mv-mcmc", "Leaf regression on two basis columns (an intercept and a " *
                "slope), MCMC only; the engine does not sample the leaf " *
                "scale of this model. 4 trees, 48 observations.", 0x0a03, 48,
            3, 2; num_trees = 4, num_gfr = 0, num_mcmc = 30, sample_sigma2_leaf = false
        ),
        basis_case(
            "basis-mv-gfr", "Leaf regression on two basis columns: 3 grow-from-root " *
                "sweeps, then 15 MCMC sweeps; 3 trees, 60 observations.",
            0x0a04, 60, 2, 2; num_trees = 3, num_gfr = 3, num_mcmc = 15,
            sample_sigma2_leaf = false, min_samples_leaf = 3
        ),
        basis_case(
            "basis-mv-moderate", "Leaf regression on two basis columns with the " *
                "engine's default schedule of five grow-from-root " *
                "sweeps and 20 trees, then 20 MCMC sweeps: 200 " *
                "observations, 4 predictors.", 0x0a05, 200, 4, 2;
            num_trees = 20, num_gfr = 5, num_mcmc = 20, sample_sigma2_leaf = false
        ),
    ]

    function write_case(root::AbstractString, case::M7Case)
        dir = joinpath(root, case.name)
        mkpath(dir)
        n, p = size(case.X)
        k = case.basis === nothing ? 0 : size(case.basis, 2)
        open(joinpath(dir, "case.txt"), "w") do io
            println(io, "# ", case.note)
            println(io, "name=", case.name)
            println(io, "function=bart")
            println(io, "n=", n)
            println(io, "p=", p)
            println(io, "k=", k)
            for (key, value) in case.options
                println(io, key, "=", value)
            end
        end
        write(joinpath(dir, "X.f64le"), htol.(vec(case.X)))
        write(joinpath(dir, "y.f64le"), htol.(case.y))
        case.basis === nothing || write(joinpath(dir, "basis.f64le"), htol.(vec(case.basis)))
        return dir
    end

end # module

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 1 || error("usage: julia make-m7-cases.jl <output directory>")
    for case in StochTreeM7Cases.all_cases()
        println(StochTreeM7Cases.write_case(ARGS[1], case))
    end
end
