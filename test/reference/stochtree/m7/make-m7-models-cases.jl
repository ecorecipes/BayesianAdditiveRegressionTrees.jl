# Write the cases the StochTree 0.4.5 parity fixtures of milestone M7 (part 3:
# random effects and the models after them) are generated from.
#
#   julia test/reference/stochtree/m7/make-m7-models-cases.jl <output directory>
#
# The layout and the data generator are those of ../make-cases.jl and
# make-m7-cases.jl: one directory per case with case.txt, X.f64le and y.f64le,
# made with integer arithmetic only; random-effects cases add rfx_group.f64le
# (integer labels as doubles), rfx_basis.f64le (n * rfx_k doubles,
# column-major) and the key `rfx_k`.

isdefined(Main, :StochTreeCases) ||
    Base.include(Main, joinpath(@__DIR__, "..", "make-cases.jl"))

module StochTreeM7ModelCases

    using Main.StochTreeCases: StochTreeCases, LCG, next!, unit, noise, options

    struct ModelCase
        name::String
        note::String
        X::Matrix{Float64}
        y::Vector{Float64}
        files::Vector{Pair{String, Vector{Float64}}}
        options::Vector{Pair{String, String}}
    end

    model_options(; num_gfr, extra = Pair{String, String}[], kwargs...) =
        vcat(options(; kwargs...), ["num_gfr" => string(num_gfr)], extra)

    # Random intercepts (and, with `k = 2`, random slopes on a covariate on a grid
    # of 1/16 in [-1, 1)) for `G` groups with the given labels and sizes; the
    # observations of a group are spread over the data in a fixed shuffled order.
    function rfx_case(
            name, note, seed, sizes, labels, k; p = 2, num_trees, num_gfr, num_mcmc,
            kwargs...
        )
        g = LCG(UInt64(seed))
        n = sum(sizes)
        group = reduce(vcat, [fill(labels[j], sizes[j]) for j in eachindex(sizes)])
        for i in n:-1:2                       # Fisher-Yates with the integer generator
            j = next!(g) % i + 1
            group[i], group[j] = group[j], group[i]
        end
        X = [unit(g, 5) for _ in 1:n, _ in 1:p]
        w = [unit(g, 4) * 2.0 - 1.0 for _ in 1:n]
        basis = k == 1 ? ones(n, 1) : hcat(ones(n), w)
        effect = Dict(labels[j] => (Float64(j) - (length(labels) + 1) / 2) / 2 for j in eachindex(labels))
        slope = Dict(labels[j] => (isodd(j) ? 0.5 : -0.5) for j in eachindex(labels))
        y = Vector{Float64}(undef, n)
        for i in 1:n
            y[i] = (X[i, 1] > 0.5 ? 1.0 : 0.0) + X[i, 2] / 2 + effect[group[i]] +
                (k == 2 ? slope[group[i]] * w[i] : 0.0) + noise(g) / 4.0
        end
        return ModelCase(
            name, note, X, y,
            ["rfx_group.f64le" => Float64.(group), "rfx_basis.f64le" => vec(basis)],
            model_options(;
                num_trees, num_mcmc, seed, num_gfr, extra = ["rfx_k" => string(k)],
                kwargs...
            )
        )
    end

    # A heteroskedastic response: the mean steps in x1 and the standard deviation
    # grows with x2 (from 0.25 to 1.5); optional random intercepts.
    function variance_case(
            name, note, seed, n, p; num_trees, num_trees_variance, num_mcmc,
            groups = 0, variance_options = Pair{String, String}[], kwargs...
        )
        g = LCG(UInt64(seed))
        X = [unit(g, 6) for _ in 1:n, _ in 1:p]
        group = [1 + next!(g) % max(groups, 1) for _ in 1:n]
        y = [
            (X[i, 1] > 0.5 ? 1.0 : -1.0) + (groups > 0 ? (group[i] - (groups + 1) / 2) / 2 : 0.0) +
                (0.25 + 1.25 * X[i, 2]) * noise(g) for i in 1:n
        ]
        extra = vcat(
            [
                "num_trees_variance" => string(num_trees_variance), "alpha_variance" => "0.95",
                "beta_variance" => "2", "min_samples_leaf_variance" => "5",
                "max_depth_variance" => "10",
            ], variance_options
        )
        files = Pair{String, Vector{Float64}}[]
        if groups > 0
            push!(extra, "rfx_k" => "1")
            files = ["rfx_group.f64le" => Float64.(group), "rfx_basis.f64le" => ones(n)]
        end
        options = model_options(;
            num_trees, num_mcmc, seed, num_gfr = 0, extra,
            sample_sigma2_global = false, kwargs...
        )
        # Replace the defaults of the variance forest given in `variance_options`.
        keys_seen = Set{String}()
        options = reverse(
            [
                kv for kv in reverse(options) if !(first(kv) in keys_seen) &&
                    (push!(keys_seen, first(kv)); true)
            ]
        )
        return ModelCase(name, note, X, y, files, options)
    end

    all_cases() = [
        rfx_case(
            "rfx-intercept-mcmc", "Random intercepts for four groups with labels 3, 7, 10 " *
                "and 42 and unequal sizes (8 to 30 observations), MCMC " *
                "only: 5 trees, 70 observations.", 0x0c01,
            [8, 12, 20, 30], [7, 42, 3, 10], 1; num_trees = 5, num_gfr = 0, num_mcmc = 30
        ),
        rfx_case(
            "rfx-intercept-gfr", "Random intercepts for five groups of 16 to 60 " *
                "observations: 3 grow-from-root sweeps, then 15 MCMC " *
                "sweeps from the last; 4 trees, fixed error variance.",
            0x0c02, [16, 20, 24, 30, 60], [1, 2, 3, 4, 5], 1; num_trees = 4, num_gfr = 3,
            num_mcmc = 15, sample_sigma2_global = false
        ),
        rfx_case(
            "rfx-slope-mcmc", "Random intercepts and slopes (two basis columns) for four " *
                "groups of at most 15 observations, MCMC only: 4 trees, 48 " *
                "observations.", 0x0c03, [9, 11, 13, 15], [1, 2, 3, 4], 2;
            num_trees = 4, num_gfr = 0, num_mcmc = 25
        ),
        rfx_case(
            "rfx-slope-gfr", "Random intercepts and slopes for three groups of 16 to 40 " *
                "observations, where the engine's Eigen uses its blocked matrix " *
                "product: 3 grow-from-root sweeps then 15 MCMC sweeps; 3 trees.",
            0x0c04, [16, 30, 40], [2, 5, 9], 2; num_trees = 3, num_gfr = 3, num_mcmc = 15
        ),
        variance_case(
            "variance-mcmc", "A variance forest of 4 trees with the engine's calibrated " *
                "leaf prior beside a mean forest of 4 trees, MCMC only: 120 " *
                "observations, 2 predictors, standard deviation rising " *
                "with x2.", 0x0d01, 120, 2;
            num_trees = 4, num_trees_variance = 4, num_mcmc = 30
        ),
        variance_case(
            "variance-larger", "A variance forest of 10 trees and a mean forest of 10 " *
                "trees, MCMC only: 200 observations, 3 predictors.",
            0x0d02, 200, 3; num_trees = 10, num_trees_variance = 10, num_mcmc = 25
        ),
        variance_case(
            "variance-rfx", "A variance forest of 3 trees, a mean forest of 3 trees and " *
                "random intercepts for four groups, MCMC only: 100 " *
                "observations, minimum leaf size 8 in the variance forest.",
            0x0d03, 100, 2; num_trees = 3, num_trees_variance = 3, num_mcmc = 20, groups = 4,
            variance_options = ["min_samples_leaf_variance" => "8"]
        ),
    ]

    function write_case(root::AbstractString, case::ModelCase)
        dir = joinpath(root, case.name)
        mkpath(dir)
        n, p = size(case.X)
        open(joinpath(dir, "case.txt"), "w") do io
            println(io, "# ", case.note)
            println(io, "name=", case.name)
            println(io, "function=bart")
            println(io, "n=", n)
            println(io, "p=", p)
            for (key, value) in case.options
                println(io, key, "=", value)
            end
        end
        write(joinpath(dir, "X.f64le"), htol.(vec(case.X)))
        write(joinpath(dir, "y.f64le"), htol.(case.y))
        for (name, values) in case.files
            write(joinpath(dir, name), htol.(values))
        end
        return dir
    end

end # module

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 1 || error("usage: julia make-m7-models-cases.jl <output directory>")
    for case in StochTreeM7ModelCases.all_cases()
        println(StochTreeM7ModelCases.write_case(ARGS[1], case))
    end
end
