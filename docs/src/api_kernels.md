# API Reference: prior calibration and leaf kernels

Prior calibration, the analytic Gaussian leaf kernels and the sampled leaf
variance. The configuration records and the training data are on
[Configuration and Data](api_config.md); the other API pages are listed on
the [API overview](api.md).

## Prior calibration

```@docs
leaf_scale
calibrate_lambda
check_calibration
gaussian_model_config
```

## Gaussian leaf kernels

The noise variance `v` and the leaf prior variance `tau2` are variances on
the transformed response scale. Each kernel has an optimized form, which
reads sufficient statistics, and a slow reference form, which reads the
residuals; the test suite checks both against a dense-covariance calculation
and a high-precision calculation.

```@docs
LeafSufficientStats
leaf_sufficient_stats
leaf_log_marginal
leaf_log_marginal_reference
leaf_conditional
leaf_conditional_reference
draw_leaf_mean
noise_variance_conditional
draw_noise_variance
```

## Sampled leaf variance

```@docs
InverseGammaLeafScale
leaf_variance_conditional
draw_leaf_variance
```
