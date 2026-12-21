# Results tables (all runs so far)

Notes
- "+/-" is a standard deviation over seeds unless a table says standard error (SE).
- Steps 3 to 5 test on the last 15,000 Pythia jets and on all 100,000 Herwig jets. Steps 6 to 9 test on the last 15,000 jets of each generator, so Herwig numbers differ slightly (for example 0.803 vs 0.806).
- Rejection 1/eps_g is at 50% quark efficiency in steps 3 to 5 and at 70% in steps 6 and 7.
- Quantisation is simulated (weights only). Pruning has no retraining.

## Step 1: multiplicity (100,000 jets per generator)

| Generator | Quark mean multiplicity | Gluon mean multiplicity | Multiplicity-only AUC |
|---|---|---|---|
| Pythia | 33.40 +/- 0.06 | 53.22 +/- 0.07 | 0.841 |
| Herwig | 33.42 +/- 0.06 | 48.71 +/- 0.07 | 0.788 |

(Uncertainties on the means are standard errors. The AUC difference is a property of the samples, since no training is involved.)

## Step 3: PFN baseline, trained on Pythia, 5 seeds

| Run | AUC Pythia | AUC Herwig | AUC drop | 1/eps_g Pythia | 1/eps_g Herwig |
|---|---|---|---|---|---|
| Kinematics only, 10 epochs (first run) | 0.8429 +/- 0.0064 | 0.7966 +/- 0.0039 | 0.0462 | 17.4 +/- 1.1 | 10.3 +/- 0.3 |
| With particle type, 30 epochs | 0.8737 +/- 0.0020 | 0.8026 +/- 0.0008 | 0.0711 | 24.4 +/- 0.7 | 11.5 +/- 0.3 |

## Step 4: input ablation, trained on Pythia, 5 seeds

| Inputs | AUC Pythia | AUC Herwig | Drop | 1/eps_g Pythia | 1/eps_g Herwig |
|---|---|---|---|---|---|
| kinematics (pT fraction, position) | 0.8659 +/- 0.0023 | 0.8019 +/- 0.0015 | 0.0640 | 22.9 +/- 0.8 | 11.1 +/- 0.3 |
| kinematics + type | 0.8737 +/- 0.0020 | 0.8026 +/- 0.0008 | 0.0711 | 24.4 +/- 0.7 | 11.5 +/- 0.3 |
| type only (pT fraction + type) | 0.8516 +/- 0.0007 | 0.7997 +/- 0.0006 | 0.0520 | 21.0 +/- 0.5 | 11.6 +/- 0.1 |

## Step 5: post-hoc compression of the Pythia-trained models, 5 seeds

d(drop) is the change in the Pythia-to-Herwig AUC drop versus the same seed's uncompressed model.

| Config | Sparsity | AUC Pythia | AUC Herwig | Drop | d(drop) | 1/eps_g Herwig | ECE Herwig |
|---|---|---|---|---|---|---|---|
| baseline | 0.00 | 0.8737 | 0.8026 +/- 0.0008 | 0.0711 | +0.0000 +/- 0.0000 | 11.5 +/- 0.3 | 0.0864 |
| fp16 | 0.00 | 0.8737 | 0.8026 +/- 0.0008 | 0.0711 | -0.0000 +/- 0.0000 | 11.5 +/- 0.3 | 0.0863 |
| int8 | 0.01 | 0.8735 | 0.8025 +/- 0.0010 | 0.0711 | -0.0001 +/- 0.0003 | 11.5 +/- 0.3 | 0.0869 |
| int6 | 0.04 | 0.8735 | 0.8015 +/- 0.0009 | 0.0720 | +0.0008 +/- 0.0009 | 11.3 +/- 0.3 | 0.0946 |
| int4 | 0.19 | 0.8649 | 0.7973 +/- 0.0054 | 0.0676 | -0.0036 +/- 0.0042 | 10.9 +/- 0.9 | 0.0887 |
| int3 | 0.42 | 0.8457 | 0.7900 +/- 0.0041 | 0.0557 | -0.0155 +/- 0.0042 | 9.7 +/- 0.8 | 0.2157 |
| int2 | 0.86 | 0.6109 | 0.5925 +/- 0.1883 | 0.0184 | -0.0527 +/- 0.0431 | 4.0 +/- 2.2 | 0.0923 |
| prune50 | 0.50 | 0.8683 | 0.7953 +/- 0.0076 | 0.0730 | +0.0018 +/- 0.0063 | 10.4 +/- 1.2 | 0.0771 |
| prune80 | 0.80 | 0.7669 | 0.7142 +/- 0.0382 | 0.0527 | -0.0185 +/- 0.0104 | 5.7 +/- 1.8 | 0.1269 |
| prune90 | 0.90 | 0.6025 | 0.5891 +/- 0.1423 | 0.0134 | -0.0578 +/- 0.0342 | 3.8 +/- 2.1 | 0.0528 |
| prune95 | 0.95 | 0.4632 | 0.4706 +/- 0.1020 | -0.0074 | -0.0785 +/- 0.0153 | 1.9 +/- 0.4 | 0.0137 |
| prune98 | 0.98 | 0.5241 | 0.5205 +/- 0.0459 | 0.0036 | -0.0676 +/- 0.0085 | 2.2 +/- 0.3 | 0.0144 |

## Step 6: matched-training control (5 seeds, 15,000 test jets per generator)

| | Test Pythia AUC | Test Pythia 1/eps_g (70%) | Test Herwig AUC | Test Herwig 1/eps_g (70%) |
|---|---|---|---|---|
| Train Pythia | 0.8737 +/- 0.0020 | 8.9 +/- 0.3 | 0.8061 +/- 0.0013 | 4.4 +/- 0.1 |
| Train Herwig | 0.8594 +/- 0.0020 | 7.2 +/- 0.2 | 0.8165 +/- 0.0009 | 4.6 +/- 0.1 |

Training-mismatch cost (matched minus mismatched, same test jets):

| Test set | dAUC | d(1/eps_g at 70%) | As share of matched rejection |
|---|---|---|---|
| Herwig | +0.0104 +/- 0.0016 | +0.25 +/- 0.10 | 5% |
| Pythia | +0.0143 +/- 0.0028 | +1.62 +/- 0.38 | 18% |

Decomposition of the apparent Pythia-to-Herwig AUC drop:

| Component | AUC |
|---|---|
| Apparent drop (Pythia-trained, test Pythia to test Herwig) | 0.0676 |
| Test-sample effect (matched models, P to P minus H to H) | 0.0572 |
| Training mismatch on Herwig test (H to H minus P to H) | 0.0104 |

## Step 7: compression applied to both families, 5 seeds (mean +/- SE)

cost_H = AUC[H-trained on test H] minus AUC[P-trained on test H]; cost_P is the mirror. d(cost) is the change versus uncompressed, computed per seed. Rejection at 70% quark efficiency. Note the opposite signs of d(cost_H) and d(cost_P) for pruning: this reflects one family degrading faster, not mismatch getting worse (see steps 8 and 9).

| Config | Sparsity | AUC H<-H | AUC H<-P | cost_H | d(cost_H) | cost_P | d(cost_P) | d(rej cost_H) | ECE H<-P |
|---|---|---|---|---|---|---|---|---|---|
| baseline | 0.00 | 0.8165 | 0.8061 | 0.0104 | +0.0000 +/- 0.0000 | 0.0143 | +0.0000 +/- 0.0000 | +0.00 +/- 0.00 | 0.0849 |
| int8 | 0.01 | 0.8165 | 0.8061 | 0.0105 | +0.0000 +/- 0.0002 | 0.0140 | -0.0003 +/- 0.0001 | +0.00 +/- 0.01 | 0.0853 |
| int6 | 0.04 | 0.8164 | 0.8052 | 0.0111 | +0.0007 +/- 0.0004 | 0.0143 | +0.0000 +/- 0.0008 | +0.02 +/- 0.03 | 0.0929 |
| int4 | 0.19 | 0.8128 | 0.8009 | 0.0119 | +0.0015 +/- 0.0009 | 0.0103 | -0.0039 +/- 0.0021 | +0.11 +/- 0.05 | 0.0872 |
| int3 | 0.42 | 0.7916 | 0.7941 | -0.0025 | -0.0129 +/- 0.0069 | 0.0338 | +0.0195 +/- 0.0119 | -0.41 +/- 0.17 | 0.2149 |
| prune30 | 0.30 | 0.8162 | 0.8047 | 0.0115 | +0.0011 +/- 0.0006 | 0.0133 | -0.0010 +/- 0.0002 | +0.04 +/- 0.03 | 0.0861 |
| prune50 | 0.50 | 0.8155 | 0.7998 | 0.0156 | +0.0052 +/- 0.0030 | 0.0099 | -0.0043 +/- 0.0013 | +0.19 +/- 0.11 | 0.0754 |
| prune60 | 0.60 | 0.8135 | 0.7853 | 0.0283 | +0.0179 +/- 0.0078 | -0.0029 | -0.0172 +/- 0.0076 | +0.54 +/- 0.18 | 0.0999 |
| prune70 | 0.70 | 0.8101 | 0.7656 | 0.0445 | +0.0340 +/- 0.0116 | -0.0270 | -0.0413 +/- 0.0114 | +0.76 +/- 0.23 | 0.1281 |

## Steps 8 and 9: AUC lost versus the same unpruned model, 15 seeds per family, Welch t-test

Values are mean +/- SE. Ratio = Pythia-trained loss / Herwig-trained loss. Ratios at 0.2 sparsity are not meaningful (losses near zero).

### Global magnitude pruning

| Sparsity | Test set | P-trained loss | H-trained loss | Ratio P/H | p-value |
|---|---|---|---|---|---|
| 0.2 | Pythia | 0.0003 +/- 0.0001 | -0.0002 +/- 0.0001 | n/a | 0.0107 |
| 0.2 | Herwig | 0.0001 +/- 0.0002 | -0.0000 +/- 0.0000 | n/a | 0.6424 |
| 0.4 | Pythia | 0.0021 +/- 0.0003 | 0.0007 +/- 0.0004 | 3.04 | 0.0177 |
| 0.4 | Herwig | 0.0016 +/- 0.0008 | 0.0004 +/- 0.0002 | 4.60 | 0.1356 |
| 0.5 | Pythia | 0.0051 +/- 0.0007 | 0.0019 +/- 0.0009 | 2.67 | 0.0117 |
| 0.5 | Herwig | 0.0033 +/- 0.0017 | 0.0010 +/- 0.0003 | 3.45 | 0.1812 |
| 0.6 | Pythia | 0.0154 +/- 0.0031 | 0.0046 +/- 0.0011 | 3.35 | 0.0040 |
| 0.6 | Herwig | 0.0123 +/- 0.0038 | 0.0029 +/- 0.0005 | 4.29 | 0.0273 |
| 0.7 | Pythia | 0.0387 +/- 0.0051 | 0.0097 +/- 0.0012 | 4.01 | 0.0000 |
| 0.7 | Herwig | 0.0299 +/- 0.0054 | 0.0068 +/- 0.0006 | 4.38 | 0.0008 |
| 0.8 | Pythia | 0.0934 +/- 0.0105 | 0.0357 +/- 0.0028 | 2.62 | 0.0001 |
| 0.8 | Herwig | 0.0709 +/- 0.0096 | 0.0276 +/- 0.0020 | 2.57 | 0.0005 |

### Layer-wise pruning (each layer cut by the same fraction)

| Sparsity | Test set | P-trained loss | H-trained loss | Ratio P/H | p-value |
|---|---|---|---|---|---|
| 0.2 | Pythia | 0.0017 +/- 0.0004 | 0.0017 +/- 0.0010 | 1.02 | 0.9736 |
| 0.2 | Herwig | -0.0002 +/- 0.0004 | 0.0009 +/- 0.0003 | n/a | 0.0388 |
| 0.4 | Pythia | 0.0166 +/- 0.0026 | 0.0100 +/- 0.0033 | 1.65 | 0.1315 |
| 0.4 | Herwig | 0.0116 +/- 0.0035 | 0.0084 +/- 0.0013 | 1.38 | 0.4007 |
| 0.5 | Pythia | 0.0320 +/- 0.0044 | 0.0318 +/- 0.0114 | 1.01 | 0.9844 |
| 0.5 | Herwig | 0.0222 +/- 0.0054 | 0.0236 +/- 0.0074 | 0.94 | 0.8814 |
| 0.6 | Pythia | 0.0595 +/- 0.0115 | 0.0489 +/- 0.0169 | 1.22 | 0.6083 |
| 0.6 | Herwig | 0.0440 +/- 0.0105 | 0.0359 +/- 0.0112 | 1.23 | 0.5988 |
| 0.7 | Pythia | 0.1141 +/- 0.0147 | 0.0836 +/- 0.0184 | 1.37 | 0.2066 |
| 0.7 | Herwig | 0.0838 +/- 0.0127 | 0.0658 +/- 0.0129 | 1.27 | 0.3274 |
| 0.8 | Pythia | 0.1449 +/- 0.0190 | 0.1092 +/- 0.0228 | 1.33 | 0.2393 |
| 0.8 | Herwig | 0.1035 +/- 0.0159 | 0.0884 +/- 0.0169 | 1.17 | 0.5195 |

## Step 8: weight diagnostics (mean over 15 seeds, +/- SE)

"Pruned at 70%" is the share of each layer's weights removed by global pruning at 70% sparsity.

| Layer | Mean abs weight, Pythia-trained | Mean abs weight, Herwig-trained | Pruned at 70%, Pythia-trained | Pruned at 70%, Herwig-trained |
|---|---|---|---|---|
| phi.0 | 0.2483 +/- 0.0015 | 0.2449 +/- 0.0013 | 0.239 +/- 0.005 | 0.227 +/- 0.004 |
| phi.2 | 0.0800 +/- 0.0007 | 0.0812 +/- 0.0008 | 0.646 +/- 0.003 | 0.617 +/- 0.003 |
| phi.4 | 0.0698 +/- 0.0005 | 0.0696 +/- 0.0006 | 0.679 +/- 0.002 | 0.663 +/- 0.002 |
| F.0 | 0.0618 +/- 0.0006 | 0.0573 +/- 0.0006 | 0.752 +/- 0.002 | 0.771 +/- 0.003 |
| F.2 | 0.0656 +/- 0.0006 | 0.0592 +/- 0.0005 | 0.717 +/- 0.003 | 0.741 +/- 0.002 |
| F.4 | 0.0737 +/- 0.0012 | 0.0575 +/- 0.0012 | 0.590 +/- 0.008 | 0.684 +/- 0.010 |

## Step 11: pre-registered confirmatory run (300,000 jets per generator, 6 independent splits)

Mean +/- SE over splits. Test sets are the 45,000 held-out jets of each split. See `PREREGISTRATION.md`.

AUC per split, as [[P-trained on test P, P-trained on test H], [H-trained on test P, H-trained on test H]]:

| Split | P to P | P to H | H to P | H to H |
|---|---|---|---|---|
| 0 | 0.8898 | 0.8044 | 0.8744 | 0.8200 |
| 1 | 0.8924 | 0.8111 | 0.8719 | 0.8225 |
| 2 | 0.8885 | 0.8109 | 0.8713 | 0.8237 |
| 3 | 0.8886 | 0.8030 | 0.8743 | 0.8216 |
| 4 | 0.8916 | 0.8083 | 0.8712 | 0.8201 |
| 5 | 0.8925 | 0.8110 | 0.8679 | 0.8209 |

| Quantity | Value |
|---|---|
| Apparent drop (P-trained: test P minus test H) | +0.0824 +/- 0.0012 |
| Test-sample effect (P to P minus H to H) | +0.0691 +/- 0.0011 |
| Training mismatch on Herwig test (H to H minus P to H) | +0.0134 +/- 0.0013 |
| Training mismatch on Pythia test (P to P minus H to P) | +0.0187 +/- 0.0016 |

Pre-specified primary tests (Bonferroni alpha = 0.0125, 6 splits):

| Test | Mean | 95% CI | p | Result |
|---|---|---|---|---|
| 1. Mismatch on Herwig test > 0 | +0.0134 | [+0.0100, +0.0167] | 0.0001 | significant |
| 2. Mismatch on Pythia test > 0 | +0.0187 | [+0.0147, +0.0228] | 0.0000 | significant |
| 3. Global 70%: P-trained loses more (Herwig test) | +0.0943 | [+0.0328, +0.1559] | 0.0055 | significant |
| 4. Layer-wise 70%: any difference (Herwig test) | +0.0864 | [-0.1648, +0.3377] | 0.4170 | inconclusive (interval very wide) |

Exploratory: AUC lost by pruning, paired by split (two-sided p). Ratio = P-trained loss / H-trained loss. At 0.8 sparsity both families are near chance and the ratio is not interpretable.

| Scheme | Sparsity | Test | P-trained loss | H-trained loss | Ratio | Diff +/- SE | p |
|---|---|---|---|---|---|---|---|
| global | 0.4 | Pythia | 0.0040 | 0.0019 | 2.15 | +0.0022 +/- 0.0028 | 0.4804 |
| global | 0.4 | Herwig | 0.0068 | 0.0011 | 5.98 | +0.0057 +/- 0.0023 | 0.0549 |
| global | 0.5 | Pythia | 0.0116 | 0.0013 | 8.65 | +0.0102 +/- 0.0040 | 0.0509 |
| global | 0.5 | Herwig | 0.0165 | 0.0031 | 5.32 | +0.0134 +/- 0.0042 | 0.0236 |
| global | 0.6 | Pythia | 0.0436 | 0.0098 | 4.44 | +0.0338 +/- 0.0124 | 0.0414 |
| global | 0.6 | Herwig | 0.0543 | 0.0104 | 5.23 | +0.0439 +/- 0.0111 | 0.0109 |
| global | 0.7 | Pythia | 0.1313 | 0.0315 | 4.17 | +0.0998 +/- 0.0358 | 0.0385 |
| global | 0.7 | Herwig | 0.1270 | 0.0326 | 3.89 | +0.0943 +/- 0.0239 | 0.0110 |
| global | 0.8 | Pythia | 0.2628 | 0.3615 | 0.73 | -0.0987 +/- 0.0702 | 0.2187 |
| global | 0.8 | Herwig | 0.2220 | 0.3203 | 0.69 | -0.0982 +/- 0.0561 | 0.1402 |
| layer-wise | 0.4 | Pythia | 0.0152 | 0.0210 | 0.72 | -0.0058 +/- 0.0194 | 0.7766 |
| layer-wise | 0.4 | Herwig | 0.0162 | 0.0161 | 1.00 | +0.0000 +/- 0.0111 | 0.9986 |
| layer-wise | 0.5 | Pythia | 0.0488 | 0.0906 | 0.54 | -0.0418 +/- 0.0722 | 0.5876 |
| layer-wise | 0.5 | Herwig | 0.0459 | 0.0702 | 0.65 | -0.0243 +/- 0.0528 | 0.6652 |
| layer-wise | 0.6 | Pythia | 0.1008 | 0.1423 | 0.71 | -0.0415 +/- 0.0772 | 0.6141 |
| layer-wise | 0.6 | Herwig | 0.0874 | 0.1134 | 0.77 | -0.0261 +/- 0.0579 | 0.6716 |
| layer-wise | 0.7 | Pythia | 0.3227 | 0.2268 | 1.42 | +0.0959 +/- 0.1241 | 0.4743 |
| layer-wise | 0.7 | Herwig | 0.2663 | 0.1799 | 1.48 | +0.0864 +/- 0.0977 | 0.4170 |
| layer-wise | 0.8 | Pythia | 0.4149 | 0.3353 | 1.24 | +0.0796 +/- 0.1208 | 0.5393 |
| layer-wise | 0.8 | Herwig | 0.3306 | 0.2800 | 1.18 | +0.0506 +/- 0.1053 | 0.6513 |

## Step 12: exploratory round 2 (same 12 models and 6 splits as step 11)

EXPLORATORY: models reused from the confirmatory run, no multiple-comparison correction, p-values are descriptive. Mean over 6 splits; difference is P-trained loss minus H-trained loss, paired by split (+/- SE, two-sided p).

### A. Protected layer-wise pruning (first layer phi.0 and output layer F.4 not pruned; no retraining)

| Per-layer fraction | Overall sparsity | Test | P-trained loss | H-trained loss | Ratio | Diff +/- SE | p |
|---|---|---|---|---|---|---|---|
| 0.3 | 0.30 | Pythia | 0.0006 | -0.0006 | n/a | +0.0013 +/- 0.0006 | 0.0853 |
| 0.3 | 0.30 | Herwig | 0.0008 | 0.0002 | 5.63 | +0.0007 +/- 0.0006 | 0.3193 |
| 0.4 | 0.40 | Pythia | 0.0037 | 0.0003 | 10.80 | +0.0033 +/- 0.0017 | 0.1037 |
| 0.4 | 0.40 | Herwig | 0.0067 | 0.0014 | 4.75 | +0.0053 +/- 0.0021 | 0.0485 |
| 0.5 | 0.49 | Pythia | 0.0119 | 0.0026 | 4.62 | +0.0093 +/- 0.0024 | 0.0126 |
| 0.5 | 0.49 | Herwig | 0.0166 | 0.0052 | 3.22 | +0.0114 +/- 0.0026 | 0.0068 |
| 0.6 | 0.59 | Pythia | 0.0368 | 0.0116 | 3.18 | +0.0252 +/- 0.0103 | 0.0587 |
| 0.6 | 0.59 | Herwig | 0.0411 | 0.0139 | 2.95 | +0.0272 +/- 0.0083 | 0.0222 |

### B1. Global pruning followed by 3 epochs of fine-tuning (masks fixed)

(B0, the same models without fine-tuning, repeats the step 11 numbers at 0.5 to 0.8; at 0.9 sparsity the P-trained loss is 0.3664 (Pythia test) and 0.2844 (Herwig test), H-trained 0.3709 and 0.3204.)

| Sparsity | Test | P-trained loss | H-trained loss | Ratio | Diff +/- SE | p |
|---|---|---|---|---|---|---|
| 0.5 | Pythia | -0.0018 | -0.0010 | n/a | -0.0008 +/- 0.0012 | 0.5361 |
| 0.5 | Herwig | -0.0005 | -0.0014 | n/a | +0.0010 +/- 0.0009 | 0.3341 |
| 0.7 | Pythia | 0.0060 | 0.0020 | 2.95 | +0.0040 +/- 0.0013 | 0.0268 |
| 0.7 | Herwig | 0.0009 | 0.0030 | 0.31 | -0.0021 +/- 0.0010 | 0.0906 |
| 0.8 | Pythia | 0.0141 | 0.0354 | 0.40 | -0.0213 +/- 0.0057 | 0.0130 |
| 0.8 | Herwig | 0.0021 | 0.0271 | 0.08 | -0.0250 +/- 0.0035 | 0.0009 |
| 0.9 | Pythia | 0.0974 | 0.3191 | 0.31 | -0.2217 +/- 0.0708 | 0.0259 |
| 0.9 | Herwig | 0.0650 | 0.2757 | 0.24 | -0.2107 +/- 0.0597 | 0.0167 |

### C. Weight scale and confidence

| Layer | Mean abs weight, Pythia-trained | Mean abs weight, Herwig-trained | Difference (P minus H) |
|---|---|---|---|
| phi.0 | 0.3099 +/- 0.0056 | 0.3121 +/- 0.0045 | -0.0023 +/- 0.0045 |
| phi.2 | 0.1353 +/- 0.0033 | 0.1331 +/- 0.0027 | +0.0021 +/- 0.0016 |
| phi.4 | 0.1134 +/- 0.0016 | 0.1086 +/- 0.0017 | +0.0049 +/- 0.0011 |
| F.0 | 0.0970 +/- 0.0016 | 0.0885 +/- 0.0014 | +0.0084 +/- 0.0011 |
| F.2 | 0.0942 +/- 0.0008 | 0.0787 +/- 0.0019 | +0.0155 +/- 0.0020 |
| F.4 | 0.0772 +/- 0.0021 | 0.0516 +/- 0.0020 | +0.0257 +/- 0.0023 |

Mean absolute output logit (confidence):

| Trained on | Test Pythia | Test Herwig |
|---|---|---|
| Pythia | 1.799 +/- 0.045 | 1.626 +/- 0.045 |
| Herwig | 1.337 +/- 0.035 | 1.241 +/- 0.034 |

## Step 13: structure of the globally pruned networks (no data; 6 splits per family; mean +/- SE)

Exploratory. No model in either family has any layer completely pruned (0 of 6 at every level). The output layer F.4 has 128 weights, so its sparsity converts directly to the weights that remain.

| Global sparsity | F.4 sparsity, Pythia-trained | F.4 sparsity, Herwig-trained | Approx. F.4 weights kept (P / H) | F.2 units with no inputs, P / H |
|---|---|---|---|---|
| 50% | 0.562 +/- 0.018 | 0.714 +/- 0.013 | 56 / 37 | 0.000 / 0.000 |
| 70% | 0.820 +/- 0.012 | 0.883 +/- 0.011 | 23 / 15 | 0.048 / 0.023 |
| 80% | 0.908 +/- 0.008 | 0.954 +/- 0.004 | 12 / 6 | 0.128 / 0.151 |
| 90% | 0.969 +/- 0.006 | 0.987 +/- 0.002 | 4 / 2 | 0.212 / 0.306 |

## Step 14: output-layer test, global pruning + 3 epochs fine-tuning (6 splits; EXPLORATORY)

gap = H-trained loss minus P-trained loss. Prediction fixed in advance (Addendum 2): if the output-layer bottleneck is the cause, protecting F.4 from pruning shrinks the gap towards zero.

| Sparsity | Test | Variant | P-trained loss | H-trained loss | Gap +/- SE | p |
|---|---|---|---|---|---|---|
| 0.8 | Pythia | all layers pruned | 0.0142 | 0.0355 | +0.0213 +/- 0.0057 | 0.0135 |
| 0.8 | Pythia | F.4 protected | 0.0067 | 0.0002 | -0.0064 +/- 0.0008 | 0.0004 |
| 0.8 | Herwig | all layers pruned | 0.0023 | 0.0271 | +0.0248 +/- 0.0035 | 0.0009 |
| 0.8 | Herwig | F.4 protected | 0.0011 | 0.0031 | +0.0020 +/- 0.0012 | 0.1402 |
| 0.9 | Pythia | all layers pruned | 0.1528 | 0.3200 | +0.1672 +/- 0.0768 | 0.0814 |
| 0.9 | Pythia | F.4 protected | 0.0211 | 0.0131 | -0.0079 +/- 0.0013 | 0.0015 |
| 0.9 | Herwig | all layers pruned | 0.1081 | 0.2765 | +0.1684 +/- 0.0650 | 0.0487 |
| 0.9 | Herwig | F.4 protected | 0.0033 | 0.0134 | +0.0102 +/- 0.0012 | 0.0004 |

Change in the gap from protecting F.4 (paired by split):

| Sparsity | Test | Change +/- SE | p | Gap before to after |
|---|---|---|---|---|
| 0.8 | Pythia | -0.0278 +/- 0.0061 | 0.0060 | +0.0213 to -0.0064 |
| 0.8 | Herwig | -0.0228 +/- 0.0034 | 0.0011 | +0.0248 to +0.0020 |
| 0.9 | Pythia | -0.1751 +/- 0.0767 | 0.0713 | +0.1672 to -0.0079 |
| 0.9 | Herwig | -0.1583 +/- 0.0649 | 0.0588 | +0.1684 to +0.0102 |
