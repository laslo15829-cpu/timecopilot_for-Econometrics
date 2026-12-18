# Roadmap

The fork moves by numbered pull requests, each reviewed and merged by the maintainer. Upstream TimeCopilot's own roadmap is on its [issue tracker](https://github.com/TimeCopilot/timecopilot/issues).

## Next

- **Documentation, end-to-end tests and error identification.** This documentation update; end-to-end tests on real data of every frequency (hourly, daily, monthly, yearly), from the input to the report, without regression against upstream `foundationforecast`; a list of the errors found. No new feature or model in this step.

## Proposed, not decided

- **Impulse responses and variance decompositions** of the multivariate models (statsmodels VAR, VECM and VARMAX `impulse_responses`, FEVD), and a cross analysis of the mean and the variance (ARCH effects left in the mean's errors, variance in the mean). A guide and reference code exist; whether it is added is still open.
- **A single configuration object** (`EvalConfig`): windows, step, horizon, quantile levels, time budget, seed and catalogue in one place, with data-driven defaults (number of windows from the length and the horizon, conformal intervals only with enough windows).
- Later ideas, for context only: option pricing and Monte Carlo simulation, portfolio and variance-covariance modules, through maintained packages.

## Not planned

Models and tests without a maintained Python implementation (multivariate GARCH such as DCC and BEKK, Markov-switching GARCH, Realized GARCH, GAS models, Kleibergen-Paap statistics, Arellano-Bond GMM, Pesaran's CD) are not added: R is not used. See the [Model hub](../model-hub.md#what-is-not-in-the-zoo-and-why).
