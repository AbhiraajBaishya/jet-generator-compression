# Generator dependence and compression of quark/gluon jet taggers

An independent project by Abhiraaj Baishya asking: **if you shrink a trained jet tagger after training (pruning, quantisation), does it become more or less sensitive to the choice of Monte Carlo generator it was trained on?**

Status: exploratory, not peer reviewed. The headline outcome is mostly a **null result** plus a **methods caution** about pruning comparisons (see below).

## Summary of findings

All numbers use a Particle Flow Network (PFN) on quark/gluon jets from [EnergyFlow](https://energyflow.network) (Pythia 8.226 and Herwig 7.1.4, jet pT 500 to 550 GeV, |y| < 1.7). Uncertainties are standard deviations over random seeds unless stated.

1. **Most of the apparent Pythia-to-Herwig gap is a test-sample effect.** A Pythia-trained PFN scores AUC 0.874 on Pythia jets and 0.806 on Herwig jets (drop 0.068). Training on Herwig as well shows that about 0.057 of this comes from Herwig jets being harder to tag, and only about 0.010 (+0.0104 +/- 0.0016) from genuine training mismatch. The mismatch is also positive in the other direction (+0.0143 +/- 0.0028).
2. **Light compression changes nothing.** FP16 and INT8 weight quantisation leave AUC and the generator gap unchanged. Heavier settings (INT2/INT3, pruning above about 80% without retraining) mostly just degrade the model.
3. **Apparent extra fragility of Pythia-trained models under global pruning is largely an artefact.** Under global magnitude pruning, Pythia-trained models lose 2.6 to 4.6 times more AUC than Herwig-trained models at 40 to 80% sparsity (15 seeds per family, p < 0.03 in most settings). Under layer-wise pruning (every layer cut by the same fraction) the difference is not statistically detectable (p > 0.13 for sparsity of 40% and above), though a modest residual effect cannot be excluded. The two families have different weight scales across layers (for example the output layer), which changes how global pruning allocates cuts.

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
```

Steps 4, 6 and 8 save trained models to `models/`, which later steps load. Back this folder up if your runtime resets. Approximate runtimes: [fill in from your runs].

Files: `common.py` (data loading and features), `pfn_lib.py` (model, training, pruning, quantisation, calibration).

## Limitations

- One architecture (PFN), 100,000 jets per generator, one pair of generators.
- Pruning is post hoc with no fine-tuning, which is harsher than typical practice.
- Seeds vary only initialisation, so uncertainties understate data-sampling variation.
- Standard errors from 5 to 15 seeds are approximate, and I ran many comparisons (see the printed tables in `results/`).
- Simulated quantisation only.
- I have not established why the models differ in weight scale.

## Next steps

Pruning followed by fine-tuning, ParticleNet, a size-matched model trained from scratch as a control, more jets per generator, and a second task such as top tagging.

## Related work

- Furuichi, A., Lim, S.H. & Nojiri, M.M. Jet classification using high-level features from anatomy of top jets. J. High Energ. Phys. 2024, 146 (2024). https://doi.org/10.1007/JHEP07(2024)146
- A. Butter, B. M. Dillon, T. Plehn, L. Vogel, "Performance versus resilience in modern quark-gluon tagging", SciPost Phys. Core 6, 085 (2023), arXiv:2212.10493.
- A. Bal, M. Klute, M. Spannowsky, "Bridging the generator gap: weight-space repair of neural networks for jet tagging with Fisher steering", arXiv:2612.00181.
- P. T. Komiske, E. M. Metodiev, J. Thaler, "Energy Flow Networks: Deep Sets for Particle Jets", JHEP 01 (2019) 121, arXiv:1810.05165 (model and dataset).

## Citation and license

Abhiraaj Baishya, 2026. Code released under the MIT License (see `LICENSE`). If archived on Zenodo, cite: [DOI].
