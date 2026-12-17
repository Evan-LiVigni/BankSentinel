# Sebastian's experiments (stage 1): dropping features and weighting recent years

All results are judged on the validation years (2011-2014) against version 2. Every run uses the same walk-forward rule and the locked XGBoost settings (depth 5, 300 trees), and changes one thing only. The 2008-2010 early check is shown for context. The test years (2015-2025) were not scored; that happens once, after the team picks version 3. Every variant was fixed before any result was looked at. Code: `src/sebastian_experiments.py`.

As a check, re-running version 2 here reproduces the stored version 2 predictions exactly (largest difference 0.0), so any gap below comes from the change being tested, not from the setup.

## 1. Dropping features that barely matter

**Reason:** features the model hardly uses add noise and make the app's explanations longer.

**How the features were chosen:** for each validation year, the drop list was chosen using training rows only. The version 2 model was fit on that year's training rows and its mean |SHAP| was measured on those same rows. The k least-used features were removed and the model refit. No validation or test score was used to choose.

| | Validation PR-AUC | vs v2 (95% CI) | Banks caught (top 2%) | 2008-2010 PR-AUC |
|---|---|---|---|---|
| Version 2 (66 features) | 0.468 | | 97.9% | 0.330 |
| Drop 10 (56 left) | 0.450 | -0.018 (-0.050 to +0.021) | 97.3% | 0.336 |
| Drop 20 (46 left) | 0.455 | -0.013 (-0.046 to +0.020) | 96.6% | 0.347 |
| Drop 33 (33 left) | 0.423 | **-0.045 (-0.074 to -0.012)** | 97.3% | 0.362 |

Dropping 10 or 20 features made no clear difference. Dropping half was clearly worse. None of the three improves on version 2.

**Why we should not drop features this way anyway:** the "least-used in training" list includes the SVB-type signals:
- held-to-maturity bond losses (`htm_unrealized_to_equity`): dropped in all 4 years at every k
- uninsured deposit share: dropped in 2 of 4 years at k = 20, and in all 4 at k = 33
- long-term assets: dropped in 1 year at k = 20, and in 3 at k = 33

They look unimportant only because before 2011 almost no bank had large bond losses and then failed. Pruning by training importance removes exactly the features we need for a 2023-style run.

The features dropped in every year at k = 10 were mostly bank profile flags (savings charter, state member charter, mutual), plus HTM losses, net charge-offs, loans 90+ days past due and other borrowings. Full list: `dropped_features_validation.csv`. Importance for every year: `train_importance_by_year.csv`.

## 2. More weight on recent years

**Reason:** banking changes over time (rules, products, funding), so recent years may describe current failures better than 2000-2005.

**Method:** each training row gets weight 0.5^(age / half-life), where age is the number of years before the newest training quarter. Weights are rescaled to average 1.

| | Validation PR-AUC | vs v2 (95% CI) | Banks caught (top 2%) | 2008-2010 PR-AUC | vs v2, 2008-2010 (95% CI) |
|---|---|---|---|---|---|
| Version 2 (no weights) | 0.468 | | 97.9% | 0.330 | |
| Half-life 3 years | 0.464 | -0.004 (-0.042 to +0.028) | 97.9% | 0.391 | +0.061 (+0.047 to +0.076) |
| Half-life 5 years | 0.462 | -0.006 (-0.037 to +0.027) | 97.3% | 0.362 | +0.033 (+0.021 to +0.046) |
| Half-life 10 years | 0.461 | -0.007 (-0.036 to +0.023) | 97.3% | 0.352 | +0.023 (+0.012 to +0.033) |

None of the half-lives made a clear difference on validation, which is the deciding rule.

In the 2008-2010 check, recency weighting is clearly better. The likely reason is that the training years for 2008-2010 run through 2007, and weighting them pulls the model toward the 2005-2007 build-up, just before the crisis. This is context only. It does not meet our validation rule, and we cannot tell from this whether it would help in the calm 2015-2025 years.

**Probabilities:** expected failures (the sum of predicted probabilities) compared with actual failures, by validation year:

| | 2011 | 2012 | 2013 | 2014 | Total |
|---|---|---|---|---|---|
| Actual | 226 | 115 | 71 | 34 | 446 |
| Version 2 | 270 | 154 | 62 | 40 | 526 |
| Half-life 3 years | 304 | 116 | 59 | 33 | 512 |
| Half-life 5 years | 324 | 120 | 56 | 36 | 536 |
| Half-life 10 years | 334 | 123 | 58 | 36 | 551 |

Weighting raises the 2011 estimate, which is right after the crisis, and lowers 2012-2014. Totals and Brier scores (0.0028-0.0029) are about the same as version 2, so the worry that weighting would make probabilities run high did not show up overall.

## Recommendation for version 3

Keep version 2's 66 features and its unweighted training. Neither change beats version 2 on validation. Feature pruning would also remove the SVB-type signals. If the team wants a simpler app explanation, it is safer to show only the top contributions in the app than to drop inputs from the model.

## Files

- `sebastian_results.csv`: every variant, validation and 2008-2010
- `expected_vs_actual_by_year.csv`: calibration check by year
- `dropped_features_validation.csv`: which features each drop variant removed, and in how many years
- `train_importance_by_year.csv`: training-row SHAP importance for each walk-forward year
- Rows added to `results/experiments/RESULTS.md` with `record()`
