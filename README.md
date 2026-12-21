# Generator dependence and compression of quark/gluon jet taggers

An independent project by Abhiraaj Baishya asking: **if you shrink a trained jet tagger after training (pruning, quantisation), does it become more or less sensitive to the choice of Monte Carlo generator it was trained on?**

Status: exploratory, not peer reviewed. The headline outcome is mostly a **null result** plus a **methods caution** about pruning comparisons (see below).

## Summary of findings

All numbers use a Particle Flow Network (PFN) on quark/gluon jets from [EnergyFlow](https://energyflow.network) (Pythia 8.226 and Herwig 7.1.4, jet pT 500 to 550 GeV, |y| < 1.7). Uncertainties are standard deviations over random seeds unless stated.

1. **Most of the apparent Pythia-to-Herwig gap is a test-sample effect.** A Pythia-trained PFN scores AUC 0.874 on Pythia jets and 0.806 on Herwig jets (drop 0.068). Training on Herwig as well shows that about 0.057 of this comes from Herwig jets being harder to tag, and only about 0.010 (+0.0104 +/- 0.0016) from genuine training mismatch. The mismatch is also positive in the other direction (+0.0143 +/- 0.0028). Confirmed in a pre-registered run with 300,000 jets per generator and 6 independent splits (`PREREGISTRATION.md`): apparent drop 0.082, of which 0.069 is the test-sample effect and 0.0134 +/- 0.0013 (Herwig test) or 0.0187 +/- 0.0016 (Pythia test) is training mismatch.
2. **Light compression changes nothing.** FP16 and INT8 weight quantisation leave AUC and the generator gap unchanged. Heavier settings (INT2/INT3, pruning above about 80% without retraining) mostly just degrade the model.
3. **Pythia-trained models lose far more accuracy under global pruning, but the cause is unresolved.** In the pre-registered confirmatory run (300,000 jets per generator, 6 independent splits), at 70% sparsity the Pythia-trained models lose 0.131 AUC against 0.031 for Herwig-trained ones on Herwig jets (paired difference +0.094, 95% CI [+0.033, +0.156], p = 0.0055, below the Bonferroni threshold of 0.0125). Under layer-wise pruning (every layer cut by the same fraction) the same comparison is inconclusive (difference +0.086, 95% CI [-0.165, +0.338], p = 0.42): the models are so sensitive to uniform pruning at this sparsity that split-to-split variation swamps any effect. An earlier 100,000-jet analysis suggested the global-pruning asymmetry was largely an artefact of how global pruning allocates cuts across layers; the confirmatory run neither confirms nor excludes that. The two families do differ in weight scale (for example in the output layer), which is a candidate explanation I have not tested. Exploratory follow-up (6 splits, uncorrected p-values; see `PREREGISTRATION_ADDENDUM.md`): (i) with the first and output layers protected, layer-wise pruning still shows Pythia-trained models losing about 3 to 10 times more AUC at 40 to 60% per-layer sparsity, so allocation of cuts across layers alone does not explain the asymmetry; (ii) after 3 epochs of fine-tuning the pattern reverses at high sparsity (at 80 to 90% global sparsity the Herwig-trained models lose more); (iii) Pythia-trained models have larger weights in the later layers (output layer 0.077 vs 0.052) and more confident outputs (mean absolute logit about 1.8 vs 1.3). Whether weight scale or task difficulty explains this is untested. A structural check of the global-pruning masks (`step13_dead_layer_check.py`) found no layer fully removed, but at 90% global sparsity the output layer keeps only about 4 (Pythia-trained) or 2 (Herwig-trained) of its 128 weights, a candidate explanation for the poorer recovery of Herwig-trained models after fine-tuning. A direct test (`step14_output_layer_test.py`, prediction written in advance in Addendum 2) supports it: protecting the output layer from pruning removes most of the reversal (the gap between the families at 80% sparsity falls from about +0.02 to between -0.006 and +0.002) and both families then lose under 0.03 AUC at 90% sparsity after fine-tuning. The 90% comparisons are noisy (p of about 0.06 to 0.07 for the change in the gap), and the separate no-retraining asymmetry at moderate sparsity remains unexplained.

**Take-away:** comparisons of compressibility across models trained on different samples need a layer-wise control. I found no evidence here that compression reduces generator dependence.

![Pruning losses](figures/loss_plot.png)

## Setup

- Data: 100,000 jets per generator, split 70/15/15 (train/validation/test). Test sets are the last 15,000 jets of each sample. Datasets download automatically via EnergyFlow.
- Model: PFN with 7 per-particle inputs (pT fraction, centred rapidity and azimuth, four particle-type flags), 128 hidden units, 256 latent dimensions, about 200k parameters. Adam, learning rate 1e-3, batch 256, 30 epochs, epoch chosen by validation AUC on the model's own training generator.
- Seeds vary the network initialisation only. The data split is fixed.
- Pruning: global or layer-wise L1 magnitude pruning, no retraining. Quantisation: simulated symmetric per-channel weight quantisation (weights only, activations untouched), so it shows accuracy effects, not hardware speed.
- Metrics: AUC, gluon rejection 1/eps_g at fixed quark efficiency, expected calibration error.

## Reproducing

Tested on Google Colab with a T4 GPU. Keep all `.py` files in one folder.

```
pip install energyflow torch scikit-learn scipy matplotlib numpy
python step1_compare_generators.py   # multiplicity comparison
python step2_check_samples.py        # jet pT, width, multiplicity plots
python step3_pfn_transfer.py         # PFN baseline, Pythia -> Herwig
python step4_ablation.py             # input-feature ablation, saves models/
python step5_compress.py             # post-hoc compression, Pythia-trained models
python step6_herwig_control.py       # Herwig-trained control, 2x2 train/test table
python step7_compress_paired.py      # compression applied to both families
python step8_seeds_and_plots.py      # 15 seeds per family, pruning sweep, weight diagnostics
python step9_layerwise_control.py    # layer-wise vs global pruning
python step10_final_figures.py       # decomposition bars and two-panel sparsity figure
# Confirmatory run, specified in PREREGISTRATION.md (commit that file first):
python step11_scaled_splits.py       # 300k jets, 6 splits, needs bigdata.py
# Exploratory round 2, see PREREGISTRATION_ADDENDUM.md:
python step12_finetune_and_diagnostics.py
python step13_dead_layer_check.py     # structure of the pruned networks (no data needed)
python step14_output_layer_test.py    # is the output layer the cause? (exploratory)
```

Steps 4, 6 and 8 save trained models to `models/`, which later steps load. Back this folder up if your runtime resets. Approximate runtimes: [fill in from your runs].

Files: `common.py` (data loading and features), `pfn_lib.py` (model, training, pruning, quantisation, calibration).

## Limitations

- One architecture (PFN), 100,000 jets per generator, one pair of generators.
- Pruning is post hoc with no fine-tuning, which is harsher than typical practice.
- In steps 3 to 9, seeds vary only initialisation. The confirmatory run (step 11) uses independent data splits, but only 6 of them.
- Standard errors from 5 to 15 seeds are approximate, and I ran many comparisons (see the printed tables in `results/`).
- Simulated quantisation only.
- I have not established why the models differ in weight scale.

## Next steps

Pruning followed by fine-tuning, ParticleNet, a size-matched model trained from scratch as a control, more jets per generator, and a second task such as top tagging.

## Related work

- Eur. Phys. J. C 82, 1162 (2022), arXiv:2204.03812: studies how performance depends on the training and test generators for jet tagging. [add authors and title]
- A. Butter, B. M. Dillon, T. Plehn, L. Vogel, "Performance versus resilience in modern quark-gluon tagging", SciPost Phys. Core 6, 085 (2023), arXiv:2212.10493.
- A. Bal, M. Klute, M. Spannowsky, "Bridging the generator gap: weight-space repair of neural networks for jet tagging with Fisher steering", arXiv:2612.00181.
- P. T. Komiske, E. M. Metodiev, J. Thaler, "Energy Flow Networks: Deep Sets for Particle Jets", JHEP 01 (2019) 121, arXiv:1810.05165 (model and dataset).

## Citation and license

Abhiraaj Baishya, 2026. Code released under the MIT License (see `LICENSE`). If archived on Zenodo, cite: [DOI].
