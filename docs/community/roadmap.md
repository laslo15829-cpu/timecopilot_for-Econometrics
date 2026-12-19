# Roadmap

The fork moves by numbered pull requests, each reviewed and merged by the maintainer. Upstream TimeCopilot's own roadmap is on its [issue tracker](https://github.com/TimeCopilot/timecopilot/issues).

## Next

- **Documentation, end-to-end tests and error identification.** This documentation update; end-to-end tests on real data of every frequency (hourly, daily, monthly, yearly), from the input to the report, without regression against upstream `foundationforecast`; a list of the errors found. No new feature or model in this step.

## Proposed, not decided

- **Impulse responses and variance decompositions** of the multivariate models (statsmodels VAR, VECM and VARMAX `impulse_responses`, FEVD), and a cross analysis of the mean and the variance (ARCH effects left in the mean's errors, variance in the mean). A guide and reference code exist; whether it is added is still open.
- **`EvalConfig`, second step**: the first step (windows, test days, time budgets, threshold of failed estimations) is in PR 20; the VaR level, the quantile levels, the seed and the catalogue are still separate settings.
- **A light install**: extras (`[econ]`, `[ml]`, `[neural]`, `[foundation]`) need the base class of the models in this package first, since `foundationforecast` itself requires torch, transformers and the foundation model packages.
- Later ideas, for context only: option pricing and Monte Carlo simulation, portfolio and variance-covariance modules, through maintained packages.

## Not planned

Models and tests without a maintained Python implementation (multivariate GARCH such as DCC and BEKK, Markov-switching GARCH, Realized GARCH, GAS models, Kleibergen-Paap statistics, Arellano-Bond GMM, Pesaran's CD) are not added: R is not used. See the [Model hub](../model-hub.md#what-is-not-in-the-zoo-and-why).
