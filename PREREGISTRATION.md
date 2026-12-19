# Pre-specified analysis plan for the extended study

Written: December 2026, **before** running `step11_scaled_splits.py`.
Commit this file to the repository before the run, so the git history shows the plan came first.

## Status of earlier results

Everything in `results_tables.md` (100,000 jets per generator, 5 to 15 seeds that vary only the initialisation, many uncorrected comparisons) is **exploratory**. The extended study below is the confirmatory test of the three findings I intend to claim.

## Design

- 300,000 jets per generator (EnergyFlow quark/gluon samples, Pythia 8.226 and Herwig 7.1.4).
- 6 independent random splits (70% train / 15% validation / 15% test, split seed = 1000 + k). The model seed equals the split index. So the uncertainties include data-sampling variation, not just initialisation.
- Same PFN as before (7 inputs, 128 hidden, 256 latent), 30 epochs, epoch chosen by validation AUC on the model's own training generator.
- Per split: one Pythia-trained and one Herwig-trained model, evaluated on that split's test jets of both generators.
- Pruning without retraining, global and layer-wise, at sparsities 0.4, 0.5, 0.6, 0.7, 0.8. Loss = AUC of the unpruned model minus AUC of the pruned model, on the same test jets.

## Primary tests (4; Bonferroni threshold alpha = 0.05 / 4 = 0.0125)

All use per-split values, with the test statistic taken across the 6 splits (paired where noted).

1. **Training mismatch on Herwig test jets is positive:** (AUC of Herwig-trained) minus (AUC of Pythia-trained), on Herwig test jets. One-sided one-sample t-test, H1: greater than 0.
2. **Training mismatch on Pythia test jets is positive:** (AUC of Pythia-trained) minus (AUC of Herwig-trained), on Pythia test jets. Same test.
3. **Global pruning at 70% sparsity:** loss of the Pythia-trained model minus loss of the Herwig-trained model, on Herwig test jets, paired by split. One-sided, H1: greater than 0 (replication of the apparent fragility).
4. **Layer-wise pruning at 70% sparsity:** the same paired difference, two-sided, H0: no difference.

## Interpretation rules, fixed in advance

- A non-significant result in test 4 does **not** show equivalence. I will report the mean difference with its 95% confidence interval (t-distribution, 5 degrees of freedom) and state only the range of effects the interval excludes.
- Test 4 supports the "artefact of global pruning" reading only if test 3 is significant and the test 4 confidence interval is small relative to the test 3 effect.
- Everything else (other sparsities, ratios, test sets, calibration, weight diagnostics) is exploratory and labelled as such.

## Known limitations of this plan

- 6 splits give limited power and approximate confidence intervals.
- One architecture, one generator pair, post-hoc pruning with no fine-tuning.
- Splits share the same pool of 300,000 jets, so they are not fully independent.
