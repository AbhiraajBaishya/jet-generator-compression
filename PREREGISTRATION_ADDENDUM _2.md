# Addendum: exploratory round 2 (written before running `step12_finetune_and_diagnostics.py`)

## Status: EXPLORATORY, not confirmatory

The analyses below reuse the 12 models and 6 data splits from the confirmatory run, and the questions come from having seen those results. So p-values here are descriptive only: no multiple-comparison correction is applied, and nothing here should be called "confirmed". Writing the plan down first is meant to limit forking paths, not to create a second confirmatory test. A confirmatory follow-up would need fresh jets or fresh splits and a new plan.

Commit this file to the repository before running the script.

## Why a second round

In the confirmatory run, the layer-wise pruning comparison (test 4) was inconclusive because uniform pruning at 70% sparsity nearly destroyed the models, giving huge split-to-split variation. Also, post-hoc pruning with no retraining is not how pruning is done in practice.

## Analyses, fixed in advance

**A. Protected layer-wise pruning.** Prune every Linear layer by the same fraction except the first (`phi.0`, only 7 inputs) and the output layer (`F.4`). Per-layer fractions 0.3, 0.4, 0.5, 0.6; the resulting overall sparsity is reported. No retraining.
Question: with the most fragile layers protected, do Pythia-trained and Herwig-trained models lose similar AUC?

**B. Global pruning followed by fine-tuning.** Global magnitude pruning at 0.5, 0.7, 0.8 and 0.9, then 3 epochs of fine-tuning (Adam, learning rate 1e-4, masks kept fixed) on the model's own training generator and split. Also report the same models before fine-tuning.
Question: does the Pythia-trained family still lose more AUC than the Herwig-trained family once models are retrained after pruning?

**C. Weight-scale and confidence diagnostics.** Per layer, mean absolute weight of each family. Mean absolute output logit on test jets of each generator.
Question: do the Pythia-trained models have larger weights or more confident outputs in the output layers, as the earlier diagnostics suggested?

## Hypotheses (stated before looking at results)

- H-A: a loss ratio near 1 in analysis A is what the "artefact of global pruning" reading predicts. A ratio clearly above 1 argues against it.
- H-B: if the asymmetry in B disappears after fine-tuning, it is a post-hoc-pruning effect. If it persists, it is intrinsic to the trained models.
- H-C: I expect larger output-layer weights in the Pythia-trained family, but I have no strong prediction for the logit scale.

## Reporting rules

Report every level and every test set in full tables, with paired differences, standard errors and uncorrected p-values. State clearly which results are exploratory. Do not select the sparsity or the analysis that looks best.

## Limitations

6 splits, one architecture, one generator pair, models reused from the confirmatory run, fine-tuning on only 3 epochs with one learning rate.

---

# Addendum 2: output-layer test (written before running `step14_output_layer_test.py`)

Status: **exploratory**, same models and splits as before.

**Question.** After global pruning plus fine-tuning, the Herwig-trained models recover worse than the Pythia-trained ones at 80 to 90% sparsity. Step 13 showed that global pruning leaves their output layer with only about 2 to 6 of 128 weights, against about 4 to 12 for the Pythia-trained models. Is that output-layer bottleneck the cause?

**Design.** Same models, same splits, global pruning at 0.8 and 0.9, 3 epochs of fine-tuning, with two variants: (1) all layers pruned as in step 12, (2) the output layer `F.4` excluded from pruning. Fine-tuning shuffling is seeded, so variant 1 reproduces step 12 up to GPU nondeterminism.

**Prediction, fixed in advance.** gap = (Herwig-trained loss) minus (Pythia-trained loss) on the same test jets. If the output-layer explanation is right, protecting `F.4` should reduce the gap substantially (the gap moves towards zero or below). If the gap is about the same in both variants, the explanation is wrong.

**Reporting.** Per-level and per-test-set tables with paired differences and uncorrected p-values. No choice of level or test set after seeing the results.
