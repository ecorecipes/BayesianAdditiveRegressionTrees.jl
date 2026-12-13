# Write the cases the StochTree 0.4.5 parity fixtures of milestone M7, part 4
# (Bayesian causal forests and complementary log-log outcomes) are generated
# from.
#
#   julia test/reference/stochtree/m7/make-m7-part4-cases.jl <output directory>
#
# The layout and the data generator are those of ../make-cases.jl and
# make-m7-models-cases.jl: one directory per case with case.txt, X.f64le and
# y.f64le, made from the integer generator (a cloglog case's labels compare a
# dyadic uniform with 1 - exp(-exp(.)), so a platform's exp could in principle
# move a label; the fixtures store X and y, so the tests read what the engine
# saw). A causal-forest case
# (`function=bcf`) adds z.f64le (the treatment) and, when the propensity is a
# covariate of the prognostic forest, pi.f64le (the supplied propensity); a
# complementary log-log case (`function=cloglog`) has integer labels in y.

isdefined(Main, :StochTreeCases) ||
    Base.include(Main, joinpath(@__DIR__, "..", "make-cases.jl"))

module StochTreeM7Part4Cases

    using Main.StochTreeCases: StochTreeCases, LCG, next!, unit, noise

    struct Part4Case
        name::String
        note::String
        X::Matrix{Float64}
        y::Vector{Float64}
        files::Vector{Pair{String, Vector{Float64}}}
        options::Vector{Pair{String, String}}
    end

    # The options of a causal-forest run. Keys ending in `_mu` and `_tau` are the
    # prognostic and treatment-effect forests' parameter lists; the profile's
    # restrictions (no intercept, no adaptive coding) are written out.
    function bcf_options(;
            seed, num_gfr, num_mcmc, num_trees_mu, num_trees_tau,
            sample_sigma2_leaf_mu = true, sample_sigma2_leaf_tau = false,
            sample_sigma2_global = true, propensity_covariate = "prognostic",
            min_samples_leaf_mu = 5, max_depth_mu = 10, min_samples_leaf_tau = 5, max_depth_tau = 5
        )
        return [
            "seed" => string(seed), "num_gfr" => string(num_gfr),
            "num_mcmc" => string(num_mcmc), "standardize" => "true",
            "sample_sigma2_global" => string(sample_sigma2_global),
            "propensity_covariate" => propensity_covariate,
            "num_trees_mu" => string(num_trees_mu), "alpha_mu" => "0.95", "beta_mu" => "2",
            "min_samples_leaf_mu" => string(min_samples_leaf_mu),
            "max_depth_mu" => string(max_depth_mu),
            "sample_sigma2_leaf_mu" => string(sample_sigma2_leaf_mu),
            "num_trees_tau" => string(num_trees_tau), "alpha_tau" => "0.25", "beta_tau" => "3",
            "min_samples_leaf_tau" => string(min_samples_leaf_tau),
            "max_depth_tau" => string(max_depth_tau),
            "sample_sigma2_leaf_tau" => string(sample_sigma2_leaf_tau),
            "sample_intercept" => "false", "adaptive_coding" => "false",
        ]
    end

    # A prognostic function that steps in x1 and rises in x2, a treatment effect
    # that steps in x2, and a treatment that is binary (assigned with a
    # probability that rises with x1, given as the propensity) or continuous (a
    # grid in [-1, 1) shifted by x1).
    function bcf_case(
            name, note, seed, n, p; binary, num_gfr, num_mcmc, num_trees_mu,
            num_trees_tau, kwargs...
        )
        g = LCG(UInt64(seed))
        X = [unit(g, 6) for _ in 1:n, _ in 1:p]
        propensity = [0.25 + X[i, 1] / 2 for i in 1:n]
        z = binary ? [unit(g, 10) < propensity[i] ? 1.0 : 0.0 for i in 1:n] :
            [unit(g, 5) * 2.0 - 1.0 + X[i, 1] / 2 for i in 1:n]
        y = [
            (X[i, 1] > 0.5 ? 1.0 : -1.0) + X[i, 2] + (X[i, 2] > 0.5 ? 1.5 : 0.5) * z[i] +
                noise(g) / 4.0 for i in 1:n
        ]
        options = bcf_options(; seed, num_gfr, num_mcmc, num_trees_mu, num_trees_tau, kwargs...)
        files = ["z.f64le" => z]
        get(Dict(options), "propensity_covariate", "prognostic") == "none" ||
            push!(files, "pi.f64le" => propensity)
        return Part4Case(name, note, X, y, files, options)
    end

    # Ordinal labels from a proportional-hazards model on the integer grid: the
    # linear predictor steps in x1 and rises in x2, and the label is the first
    # category whose discrete hazard fires.
    function cloglog_case(
            name, note, seed, n, p, categories; first_label = 0, num_trees, num_gfr,
            num_mcmc, min_samples_leaf = 5, max_depth = 10
        )
        g = LCG(UInt64(seed))
        X = [unit(g, 6) for _ in 1:n, _ in 1:p]
        y = Vector{Float64}(undef, n)
        for i in 1:n
            eta = (X[i, 1] > 0.5 ? 0.75 : -0.75) + X[i, 2] - 0.5
            label = categories - 1
            for k in 0:(categories - 2)
                # P(fire) = 1 - exp(-exp(k / 2 + eta)), drawn with a dyadic uniform.
                if unit(g, 12) < 1 - exp(-exp(k / 2 + eta))
                    label = k
                    break
                end
            end
            y[i] = label + first_label
        end
        options = [
            "seed" => string(seed), "num_gfr" => string(num_gfr),
            "num_mcmc" => string(num_mcmc), "num_trees" => string(num_trees),
            "alpha" => "0.95", "beta" => "2", "min_samples_leaf" => string(min_samples_leaf),
            "max_depth" => string(max_depth),
            "outcome" => categories == 2 ? "binary" : "ordinal",
        ]
        return Part4Case(name, note, X, y, Pair{String, Vector{Float64}}[], options)
    end

    all_cases() = [
        bcf_case(
            "bcf-binary-mcmc", "Binary treatment with the supplied propensity as a covariate " *
                "of the prognostic forest, MCMC only: 6 prognostic and 4 " *
                "treatment trees, 80 observations, 2 predictors.", 0x0e01, 80,
            2; binary = true, num_gfr = 0, num_mcmc = 30, num_trees_mu = 6, num_trees_tau = 4
        ),
        bcf_case(
            "bcf-continuous-mcmc", "Continuous treatment, the propensity a covariate of the " *
                "prognostic forest, both leaf scales sampled, MCMC only: 5 " *
                "and 3 trees, 70 observations, 3 predictors.", 0x0e02, 70,
            3; binary = false, num_gfr = 0, num_mcmc = 25, num_trees_mu = 5, num_trees_tau = 3,
            sample_sigma2_leaf_tau = true
        ),
        bcf_case(
            "bcf-binary-gfr", "Binary treatment: 3 grow-from-root sweeps then 15 MCMC " *
                "sweeps from the last, the treatment forest's leaf scale " *
                "sampled; 5 and 3 trees, 90 observations.", 0x0e03, 90, 2;
            binary = true, num_gfr = 3, num_mcmc = 15, num_trees_mu = 5, num_trees_tau = 3,
            sample_sigma2_leaf_tau = true
        ),
        bcf_case(
            "bcf-continuous-none-gfr", "Continuous treatment without the propensity as a " *
                "covariate (propensity_covariate = none): 2 " *
                "grow-from-root sweeps then 12 MCMC sweeps; 4 and 3 " *
                "trees, 60 observations.", 0x0e04, 60, 2;
            binary = false, num_gfr = 2, num_mcmc = 12, num_trees_mu = 4, num_trees_tau = 3,
            propensity_covariate = "none"
        ),
        cloglog_case(
            "cloglog-binary-mcmc", "Binary outcome (labels 0 and 1) with the " *
                "complementary log-log link, MCMC only: 5 trees, 80 " *
                "observations, 2 predictors.", 0x0f01, 80, 2, 2;
            num_trees = 5, num_gfr = 0, num_mcmc = 30
        ),
        cloglog_case(
            "cloglog-ordinal-mcmc", "Ordinal outcome with four categories labelled 1 to " *
                "4, MCMC only: 6 trees, 100 observations, 3 " *
                "predictors.", 0x0f02, 100, 3, 4; first_label = 1,
            num_trees = 6, num_gfr = 0, num_mcmc = 30
        ),
        cloglog_case(
            "cloglog-ordinal-gfr", "Ordinal outcome with three categories: 3 " *
                "grow-from-root sweeps then 15 MCMC sweeps from the " *
                "last; 4 trees, 90 observations.", 0x0f03, 90, 2, 3;
            num_trees = 4, num_gfr = 3, num_mcmc = 15
        ),
    ]

    function write_case(root::AbstractString, case::Part4Case)
        dir = joinpath(root, case.name)
        mkpath(dir)
        n, p = size(case.X)
        open(joinpath(dir, "case.txt"), "w") do io
            println(io, "# ", case.note)
            println(io, "name=", case.name)
            println(io, "function=", startswith(case.name, "bcf") ? "bcf" : "cloglog")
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
    length(ARGS) == 1 || error("usage: julia make-m7-part4-cases.jl <output directory>")
    for case in StochTreeM7Part4Cases.all_cases()
        println(StochTreeM7Part4Cases.write_case(ARGS[1], case))
    end
end
