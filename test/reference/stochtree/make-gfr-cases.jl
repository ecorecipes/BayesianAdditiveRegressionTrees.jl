# Write the cases the StochTree grow-from-root parity fixtures are generated
# from (milestone M7).
#
#   julia test/reference/stochtree/make-gfr-cases.jl <output directory>
#
# The layout and the data generator are those of make-cases.jl, which this
# file includes: one directory per case with case.txt, X.f64le and y.f64le,
# made with integer arithmetic only. Two keys are added to case.txt:
# `num_gfr`, the number of grow-from-root sweeps run (and kept) before
# `num_mcmc` MCMC sweeps, and `cutpoint_grid_size`.

isdefined(Main, :StochTreeCases) || Base.include(Main, joinpath(@__DIR__, "make-cases.jl"))

module StochTreeGFRCases

    using Main.StochTreeCases: StochTreeCases, LCG, next!, unit, noise, options, Case, write_case

    function gfr_options(; num_gfr, cutpoint_grid_size = 100, kwargs...)
        return vcat(
            options(; kwargs...), [
                "num_gfr" => string(num_gfr),
                "cutpoint_grid_size" => string(cutpoint_grid_size),
            ]
        )
    end

    function gfr_small()
        g = LCG(0x0000000000000707)
        n, p = 40, 3
        X = [unit(g, 6) for _ in 1:n, _ in 1:p]
        y = [10.0 + 2.0 * X[i, 1] - X[i, 2] * X[i, 2] + noise(g) / 4.0 for i in 1:n]
        return Case(
            "gfr-small", "Four grow-from-root sweeps then twenty MCMC sweeps, engine " *
                "defaults otherwise: 5 trees, 40 observations, 3 predictors " *
                "on a grid of 64 values, fewer observations than the cutpoint " *
                "grid size, so every distinct value is a candidate.", X, y,
            gfr_options(num_trees = 5, num_mcmc = 20, seed = 707, num_gfr = 4), true
        )
    end

    function gfr_thinned()
        g = LCG(0x0000000000000808)
        n = 240
        X = Matrix{Float64}(undef, n, 2)
        for i in 1:n
            X[i, 1] = unit(g, 4)                # 16 values, many ties
            X[i, 2] = unit(g, 20) - 0.5         # both signs, almost surely no ties
        end
        y = [(X[i, 1] > 0.5 ? 1.0 : -1.0) + 2.0 * X[i, 2] + noise(g) / 4.0 for i in 1:n]
        # cutpoint_grid_size = 7 is requested and ignored: bart() passes it to
        # createForestModelConfig, which forwards it by position into the
        # cloglog shape, so the sampler uses its default of 100 (divergence
        # gfr_options_dropped_by_bart). Nodes above 100 observations still thin.
        return Case(
            "gfr-thinned", "240 observations, so that the root and its large " *
                "descendants thin their candidates (step 2): a predictor " *
                "with 16 values, whose ties stop a thinned bin from ever " *
                "closing, and one without ties, which thins as intended; " *
                "depth limit 3, minimum leaf size 3. The case requests " *
                "cutpoint_grid_size = 7, which bart() drops.", X, y,
            gfr_options(
                num_trees = 3, num_mcmc = 10, seed = 808, num_gfr = 3,
                cutpoint_grid_size = 7, max_depth = 3, min_samples_leaf = 3
            ), true
        )
    end

    function gfr_moderate()
        g = LCG(0x0000000000000909)
        n, p = 250, 5
        X = [unit(g, 8) for _ in 1:n, _ in 1:p]
        y = [
            4.0 * X[i, 1] * X[i, 2] + 2.0 * (X[i, 3] - 0.5) * (X[i, 3] - 0.5) + X[i, 4] +
                noise(g) / 2.0 for i in 1:n
        ]
        return Case(
            "gfr-moderate", "The engine's default schedule for grow-from-root (five " *
                "sweeps, cutpoint grid size 100) with 50 trees, then 20 " *
                "MCMC sweeps: 250 observations, 5 predictors, so the root " *
                "thins its candidates.", X, y,
            gfr_options(num_trees = 50, num_mcmc = 20, seed = 909, num_gfr = 5), false
        )
    end

    all_cases() = [gfr_small(), gfr_thinned(), gfr_moderate()]

end # module

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 1 || error("usage: julia make-gfr-cases.jl <output directory>")
    for case in StochTreeGFRCases.all_cases()
        println(StochTreeCases.write_case(ARGS[1], case))
    end
end
