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
    ),
    # Pages are added as their features land; the site does not document an
    # unbuilt feature (lab/wiki/plan/package-style.md).
    pages = [
        "Home" => "index.md",
        "Getting Started" => "getting_started.md",
        "The BART Model" => "model.md",
        "Predictors" => "predictors.md",
        "Diagnostics" => "diagnostics.md",
        "Integrations" => "integrations.md",
        "Binary, Categorical and Time-to-Event Outcomes" => "outcomes.md",
        "API Reference" => "api.md",
        "API Reference: fitting and prediction" => "api_sampler.md",
        "API Reference: trees and moves" => "api_trees.md",
        "Compatibility Mode" => "compat.md",
        "Comparison with Other Engines" => "comparison.md",
        "Grow-from-Root Warm Starts" => "gfr.md",
        "Leaf Regression on a Basis" => "leaf_regression.md",
        "Random Effects" => "random_effects.md",
        "Heteroskedastic Regression" => "heteroskedastic.md",
        "Bayesian Causal Forests" => "causal_forests.md",
        "Complementary Log-Log Outcomes" => "cloglog.md",
        "Fixed-Depth Trees and GPU Sampling" => "fixed_depth.md",
        "Multivariate and Mixed Outcomes" => "multivariate.md",
        "Soft Trees" => "softbart.md",
        "Categorical Subsets and Varying Coefficients" => "categorical_subsets.md",
        "Missing Data, Variable Selection and Interactions" => "missing_data.md",
        "BART-BMA (Approximate)" => "bart_bma.md",
        "Particle Gibbs and Turing" => "particle_gibbs.md",
    ],
)

deploydocs(;
    repo = "github.com/ecorecipes/BayesianAdditiveRegressionTrees.jl.git",
    devbranch = "main",
)
