# Display of a fit. `show` methods of the other types are next to them.

function Base.show(io::IO, fit::BARTFit{T}) where {T}
    n, p = size(fit.data.bins)
    print(io, "BARTFit{", T, "}(", n, " observations, ", p, " predictors, ",
        fit.model.ntrees, " trees, ", fit.transition.nchains, " × ", fit.transition.nsave,
        " draws)")
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", fit::BARTFit{T}) where {T}
    n, p = size(fit.data.bins)
    transition = fit.transition
    println(io, "BARTFit{", T, "}: Gaussian BART, ", n, " observation", n == 1 ? "" : "s",
        ", ", p, " predictor", p == 1 ? "" : "s")
    println(io, "  trees: ", fit.model.ntrees, ", chains: ", transition.nchains,
        ", saved draws per chain: ", transition.nsave, " (burn-in ", transition.nburn,
        ", thinning ", transition.nthin, ")")
    println(io, "  retained: ", join(String.(fit.retain), ", "))
    println(io, "  noise calibration: sigest = ", round(fit.sigest; sigdigits = 4), " (",
        fit.sigest_method, ")")
    print(io, "  posterior mean of sigma: ",
        round(sum(Float64, fit.sigma) / length(fit.sigma); sigdigits = 4))
    return nothing
end
