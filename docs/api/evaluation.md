# `timecopilot.evaluation`

The evaluation and risk layer: targets, scores, tests, reports and the estimation task. It takes datasets and models and returns tables and factual text; it knows nothing of the agent or the LLM.

## Targets

::: timecopilot.evaluation.targets
    options:
        members:
            - TargetSpec
            - TARGETS
            - get_target
            - target_from_text

## Mean target

::: timecopilot.evaluation.mean
    options:
        members:
            - n_windows
            - history
            - diagnostics
            - usable
            - compare
            - error_text
            - forecast
            - detect
            - factual_text
            - preprocessing
            - report
            - plot
            - estimate
            - input_tests

## Variance target

::: timecopilot.evaluation.variance
    options:
        members:
            - history
            - check_input
            - diagnose
            - one_step_cv
            - compare
            - error_text
            - forecast
            - var_backtest
            - detect
            - factual_text
            - preprocessing
            - report
            - plot
            - estimate
            - mislabelled

## Measures

::: timecopilot.evaluation.measures
    options:
        members:
            - qlike_pointwise
            - qlike
            - mcs_summary
            - dm_summary
            - innovation_law
            - tail_factors
            - add_risk_columns
            - half_life
            - describe_fits
            - christoffersen
            - backtest_summary
            - variance_diagnostics
            - looks_like_prices
            - granger_pvalue
            - integration_order
            - toda_yamamoto_pvalue
            - granger_summary
            - granger_pairs
            - residual_tests
            - error_tests
            - variance_error_tests
            - error_table
            - unit_root_pvalues
            - structural_breaks
            - vif
            - johansen_ranks

## Estimation

::: timecopilot.evaluation.estimation
    options:
        members:
            - EstimationResult
            - estimate_models
            - diagnostic_rows
            - text
            - plot
            - academic_table
            - plot_residuals
