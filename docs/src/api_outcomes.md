# API Reference: outcome types and split priors

The outcome objects that [`bart`](@ref) takes, the latent predictions and
class probabilities of a fit, and the split probabilities and posterior
inclusion probabilities it records. Fitting and prediction are on
[Fitting and Prediction](api_fit.md); the binary, categorical and
time-to-event models are on [Binary and Categorical Outcomes](outcomes.md)
and [Time-to-Event Outcomes](time_to_event.md), and the other API pages are
listed on the [API overview](api.md).

```@docs
AbstractOutcome
GaussianOutcome
ProbitOutcome
predict_latent
class_probabilities
split_probabilities
posterior_inclusion_probabilities
```
