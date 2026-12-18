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
