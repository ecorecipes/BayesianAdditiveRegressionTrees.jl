# Display of a fit. `show` methods of the other types are next to them.

function Base.show(io::IO, fit::BARTFit{T}) where {T}
    n, p = size(fit.data.bins)
    print(
        io, "BARTFit{", T, "}(", n, " observations, ", p, " predictors, ",
        fit.model.ntrees, " trees, ", fit.transition.nchains, " × ", fit.transition.nsave,
        " draws)"
    )
    return nothing
end

# The outcome model in words, from the likelihood the configuration records.
_outcome_label(model) =
    model.likelihood === :gaussian_identity ? "Gaussian BART" :
    model.likelihood === :probit_bernoulli ? "probit BART" :
    model.likelihood === :logit_bernoulli ? "logit BART" : string(model.likelihood)

function Base.show(io::IO, ::MIME"text/plain", fit::BARTFit{T}) where {T}
    n, p = size(fit.data.bins)
    transition = fit.transition
    println(
        io, "BARTFit{", T, "}: ", _outcome_label(fit.model), ", ", n, " observation",
        n == 1 ? "" : "s", ", ", p, " predictor", p == 1 ? "" : "s"
    )
    println(
        io, "  trees: ", fit.model.ntrees, ", chains: ", transition.nchains,
        ", saved draws per chain: ", transition.nsave, " (burn-in ", transition.nburn,
        ", thinning ", transition.nthin, ")"
    )
    println(io, "  retained: ", join(String.(fit.retain), ", "))
    if isempty(fit.sigma)
        # No noise standard deviation (a probit model's latent variance is one).
        print(io, "  noise standard deviation: none in this model")
    else
        println(
            io, "  noise calibration: sigest = ", round(fit.sigest; sigdigits = 4), " (",
            fit.sigest_method, ")"
        )
        print(
            io, "  posterior mean of sigma: ",
            round(sum(Float64, fit.sigma) / length(fit.sigma); sigdigits = 4)
        )
    end
    map = fit.data.preprocessing
    if !_is_plain(map)
        print(
            io, "\n  predictors: ", length(map.variables), " input variables encoded as ",
            length(map.column_names), " model columns (missing_values = ",
            repr(map.missing_values), ")"
        )
    end
    # Acceptance rates pooled over chains, then the convergence checks.
    counts = fit.move_counts
    print(io, "\n  acceptance:")
    for kind in _move_kinds(counts)
        accepted = sum(getfield(counts, Symbol(kind, :_accepted)))
        proposed = sum(getfield(counts, Symbol(kind, :_proposed)))
        # A move kind the run never proposed (weight zero) is not listed.
        (proposed == 0 && !(kind in (:grow, :prune))) && continue
        print(
            io, " ", kind, " ", proposed == 0 ? "n/a" :
                string(round(100 * accepted / proposed; digits = 1), "%")
        )
    end
    diagnostics = convergence_diagnostics(fit)
    if diagnostics.computed
        print(
            io, "\n  sigma: R-hat ", round(diagnostics.rhat; digits = 3), ", bulk ESS ",
            round(diagnostics.ess_bulk; digits = 1), ", tail ESS ",
            round(diagnostics.ess_tail; digits = 1)
        )
    end
    for warning in diagnostics.warnings
        print(io, diagnostics.computed ? "\n  WARNING: " : "\n  note: ", warning)
    end
    return nothing
end
