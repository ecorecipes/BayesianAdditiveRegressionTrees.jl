using Documenter
using BayesianAdditiveRegressionTrees
# Docstrings of the StatsAPI methods this package defines are listed on the
# API pages under their StatsAPI names.
using StatsAPI

DocMeta.setdocmeta!(
    BayesianAdditiveRegressionTrees,
    :DocTestSetup,
    :(using BayesianAdditiveRegressionTrees);
    recursive = true,
)

# The repository is named explicitly so that the build does not depend on a
# configured `origin`. Source links also need a commit to point at; in a tree
# without one (an unpacked tarball, or a repository before its first commit)
# they are disabled instead of failing the build.
const _ROOT = dirname(@__DIR__)
const _HAS_COMMIT = try
    success(pipeline(`git -C $_ROOT rev-parse --verify HEAD`; stdout = devnull, stderr = devnull))
catch
    false
end
const _remote_kwargs = if _HAS_COMMIT
    (; repo = Remotes.GitHub("ecorecipes", "BayesianAdditiveRegressionTrees.jl"))
else
    @info "No git commit found: building without remote source links"
    (; remotes = nothing)
end

makedocs(;
    modules = [BayesianAdditiveRegressionTrees],
    sitename = "BayesianAdditiveRegressionTrees.jl",
    # No `warnonly`: a failing doctest, a broken cross-reference or a docstring
    # missing from the manual is a build error. Keep it that way.
    _remote_kwargs...,
    format = Documenter.HTML(;
        edit_link = "main",
        repolink = "https://github.com/ecorecipes/BayesianAdditiveRegressionTrees.jl",
        prettyurls = get(ENV, "CI", "false") == "true",
        canonical = "https://ecorecipes.github.io/BayesianAdditiveRegressionTrees.jl",
        # The search index covers every page of the manual and grows with it
        # (560 KiB at M10, over the 500 KiB default warning); 1 MiB still
        # loads quickly. Page sizes keep the default limits: a page over
        # 100 KiB is split instead (design note milestones/m10-completion).
        search_size_threshold_warn = 2^20,
    ),
    # Pages are added as their features land; the site does not document an
    # unbuilt feature (design note plan/package-style).
    pages = [
        "Home" => "index.md",
        "Getting Started" => "getting_started.md",
        "The BART Model" => "model.md",
        "Predictors" => "predictors.md",
        "Outcome Models" => [
            "Binary and Categorical Outcomes" => "outcomes.md",
            "Time-to-Event Outcomes" => "time_to_event.md",
            "Complementary Log-Log Outcomes" => "cloglog.md",
            "Log-Linear Multinomial Outcomes" => "loglinear_multinomial.md",
            "Log-Linear Count Outcomes" => "loglinear_count.md",
            "Heteroskedastic Regression" => "heteroskedastic.md",
            "Multivariate and Mixed Outcomes" => "multivariate.md",
        ],
        "Model Extensions" => [
            "Leaf Regression on a Basis" => "leaf_regression.md",
            "Random Effects" => "random_effects.md",
            "Composite Models" => "composite.md",
            "Bayesian Causal Forests" => "causal_forests.md",
            "Causal Forest Extensions" => "causal_forests_extensions.md",
            "Soft Trees" => "softbart.md",
            "Categorical Subsets and Varying Coefficients" => "categorical_subsets.md",
            "Missing Data, Variable Selection and Interactions" => "missing_data.md",
            "BART-BMA (Approximate)" => "bart_bma.md",
        ],
        "Samplers" => [
            "Grow-from-Root Warm Starts" => "gfr.md",
            "Fixed-Depth Trees and GPU Sampling" => "fixed_depth.md",
            "Particle Gibbs and Turing" => "particle_gibbs.md",
            "Threads Within a Chain" => "threading.md",
        ],
        "Diagnostics" => "diagnostics.md",
        "Integrations" => "integrations.md",
        "Comparison with Other Engines" => "comparison.md",
        "Compatibility Mode" => [
            "Overview" => "compat.md",
            "Variate Sources, Arithmetic and Profiles" => "compat_api.md",
            "The StochTree 0.4.5 Profile" => "compat_stochtree.md",
            "StochTree 0.4.5: Grow-from-Root and Model Extensions" =>
                "compat_stochtree_models.md",
        ],
        "Vignettes" => "vignettes.md",
        "API Reference" => [
            "Overview" => "api.md",
            "Configuration and Data" => "api_config.md",
            "Prior Calibration and Leaf Kernels" => "api_kernels.md",
            "Fitting and Prediction" => "api_fit.md",
            "Outcome Types and Split Priors" => "api_outcomes.md",
            "The Sampler" => "api_sampler.md",
            "Trees and the Tree Prior" => "api_trees.md",
            "Tree Proposals" => "api_moves.md",
            "Inspecting Trees" => "api_inspection.md",
        ],
    ],
)

deploydocs(;
    repo = "github.com/ecorecipes/BayesianAdditiveRegressionTrees.jl.git",
    devbranch = "main",
)
