# Two default calibrations of StochTree 0.4.5's `bcf()` used by the native
# `bcf` (backlog gap 3, decision 0021 item 3): the prior variance of the
# treatment forest's leaves for a probit outcome, calibrated from the largest
# plausible difference of probabilities `delta_max`, and the default prior
# variance of the treatment intercept `tau_0`.
#
# PORTED FILE. Translated from
#
#   StochTree, https://github.com/StochasticTree/stochtree
#   tag v0.4.5, commit 1c289728d3410b6c97f2991a9c8e3a4b6ae3325b
#   files R/bcf.R (`bcf`: the probit branch of the calibration of
#   `sigma2_leaf_tau` from `delta_max`, and the default of
#   `tau_0_prior_var`) and src/R_utils.cpp (`var_cpp`)
#   Copyright (c) 2023-2025 stochtree authors, MIT License
#
# The upstream notice is reproduced in THIRD_PARTY_NOTICES.md and the
# provenance record is design note provenance/bcf-completion-stochtree-defaults.
# Only these two calibrations are ported; the samplers that use them are the
# package's own (src/bcf.jl, design note provenance/bcf-completion).

# The probability `p` of StochTree's calibration: the prior of the sum of the
# treatment forest's leaves puts probability `p` on |tau| < delta_max / phi(0)
# (`p` is one standard deviation of a normal variable, 0.6827).
const _BCF_DELTA_MAX_P = 0.6827

#     _bcf_delta_max_leaf_variance(delta_max, ntrees) -> Float64
#
# The prior variance of a leaf of the treatment forest of a probit `bcf` on
# the latent scale: `(delta_max / (q phi(0)))^2 / ntrees` with
# `q = Phi^{-1}((p + 1) / 2)`, so that the sum of `ntrees` independent leaves
# has standard deviation `delta_max / (q phi(0))`. `delta_max` (in (0, 1))
# bounds the plausible change of `P(y = 1 | x)` between the arms: near zero
# the probit curve has slope phi(0), so a latent effect of `delta_max / phi(0)`
# moves the probability by about `delta_max`.
function _bcf_delta_max_leaf_variance(delta_max::Real, ntrees::Integer)
    q = _normal_quantile((_BCF_DELTA_MAX_P + 1) / 2)
    phi0 = 1 / sqrt(2 * pi)
    return (Float64(delta_max) / (q * phi0))^2 / ntrees
end

#     _bcf_tau0_default_variance(y) -> Float64
#
# StochTree's default prior variance of the treatment intercept: the sample
# variance (denominator n - 1) of the training outcome, in squared units of
# the response per squared unit of treatment (for a probit outcome, of the
# 0/1 labels, on the latent scale).
function _bcf_tau0_default_variance(y::AbstractVector{Float64})
    n = length(y)
    m = sum(y) / n
    s = 0.0
    for v in y
        s += (v - m) * (v - m)
    end
    return s / (n - 1)
end
