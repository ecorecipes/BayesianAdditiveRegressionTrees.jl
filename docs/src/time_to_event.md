# Time-to-Event Outcomes

The time-to-event models of the R package BART (Sparapani, Spanbauer and
McCulloch 2021): discrete-time survival, competing risks, recurrent events
and accelerated failure time with right censoring, and the parametric
survival regression and stepwise selection that accompany them. Like the
binary and categorical models on
[Binary and Categorical Outcomes](outcomes.md), they were written from
functional specifications of BART 2.9.10's behaviour, not from its source,
and they sample the models those specifications state. Where BART 2.9.10's
own sampler does not sample its stated model, the package does not copy it;
the differences are listed below.

The discrete-time models expand the data into binary rows and fit them with
the exact binary samplers of [Binary and Categorical Outcomes](outcomes.md)
(probit by the latent normal variables of Albert and Chib (1993), logit by
the Pólya-Gamma variables of Polson, Scott and Windle (2013)). The
accelerated failure time model samples the censored log times as latent
variables.

## Discrete-time survival

```julia
fit = bart_survival(times, status, X; K = 20)
S = survival_function(fit, Xnew)        # nrows × K survival probabilities
```

The data are expanded into one binary row per subject and grid time up to
the subject's own time ([`survival_expansion`](@ref)); time is the first
predictor, and `p(t_j, x) = F(o + f(t_j, x))` is the probability of an event
at `t_j` given none before. No proportional-hazards assumption is made.
`K` coarsens the time grid to quantiles of the times, as in BART's
`surv.bart`.

A covariate that switches on during follow-up, such as a treatment started
at time `u`, is declared with `time_dependent = a => b` (BART's `ztimes` and
`zdelta`): column `a` of `X` holds `u` and column `b` its indicator `e`. On
the row at grid time `t_j` the indicator becomes `e 1{t_j >= u}` and column
`a` the time since the switch, `t_j - u`, or `t_j` while it is off. The
survival and hazard functions apply the same rule to each new row, so a row
of `Xnew` describes one covariate history.

## Competing risks and recurrent events

[`bart_competing_risks`](@ref) fits two causes either by cause-specific
hazards (`crisk.bart`) or by an any-cause hazard and the probability of
cause 1 given an event (`crisk2.bart`); [`cumulative_incidence`](@ref)
returns the survival function and both cumulative incidence functions.
[`bart_recurrent`](@ref) fits recurrent events with the number of earlier
events and the time since the last one as predictors
([`recurrent_expansion`](@ref)); [`cumulative_intensity`](@ref) returns the
intensity and the cumulative intensity. By default the time since the last
event is measured from its end, as the model is stated; BART 2.9.10 measures
from its start (`sojourn = :since_event_start`). The two agree when events
have no duration.

## Accelerated failure time

```julia
fit = bart_aft(times, status, X)
S = survival_function(fit, Xnew)
```

`log T = o + f(x) + w σ ε` with right censoring, sampled with the censored
log times as latent variables. The package draws `σ²` from its conditional
given the completed log times; BART 2.9.10's `abart` uses the censoring
values for censored rows instead, which is not a conditional of the model.
The leaf standard deviation is `range / (2 k sqrt(ntrees))` of the log times
by default, or `tau_numerator / (k sqrt(ntrees))` with
`bart_aft(...; tau_numerator)`, `abart`'s `tau.num`.

## Parametric survival regression and stepwise selection

[`survival_regression`](@ref) fits the accelerated failure time models of
R's `survival::survreg` (Weibull, exponential, Rayleigh, log-normal,
log-logistic, and their untransformed versions) by maximum likelihood with
right censoring. [`stepwise_survival`](@ref) selects covariates for it by
the classical forward-backward procedure with two-sided Wald tests, the
purpose of R BART's `srstepwise`. Unlike `srstepwise`, the choice does not
depend on the order of the columns and the procedure always stops; its
default levels 0.15 are one-sided, so they correspond to
`enter = stay = 0.30` here. Neither function involves BART.

## Reference

```@docs
survival_expansion
bart_survival
SurvivalFit
survival_function(::SurvivalFit, ::Any)
hazard_function
bart_competing_risks
CompetingRisksFit
cumulative_incidence
recurrent_expansion
bart_recurrent
RecurrentFit
cumulative_intensity
bart_aft
AFTFit
survival_function(::AFTFit, ::Any)
survival_regression
SurvivalRegressionFit
stepwise_survival
StepwiseSelection
```
