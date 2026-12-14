# Model Validation & Regularization Report

**Dataset:** Breast Cancer Wisconsin (sklearn) - 569 samples, 30 features, 2 classes. Stratified split: train 342 / validation 114 / test 113. Scaler fitted on the training set only.

**Model:** MLP 30-128-128-2 (ReLU, softmax), Adam lr=0.001, batch 32, 300 epochs max, 5 repeats (different train/validation split and initialisation each; same held-out test set).

## 1. Overfitting diagnosis of the baseline

- Lowest validation loss **0.0650** at epoch **19** of 300.
- Final validation loss 0.1247 vs final training loss 0.0000 (validation loss is **1.92x** its minimum).
- Train-validation accuracy gap at the end: 2.6 percentage points.
- Verdict: **overfitting detected** (rule: validation loss > 1.10x its minimum while training loss < validation loss).
- Overfitting flagged in 5/5 baseline repeats.

![baseline](baseline_curves.png)

## 2. Hyperparameter tuning (validation set only)

| Technique | Value | Validation loss (last-10-epoch mean, 2 splits) |
|---|---|---|
| Dropout rate | 0.1 **(selected)** | 0.0946 |
| Dropout rate | 0.2 | 0.1306 |
| Dropout rate | 0.3 | 0.2189 |
| Dropout rate | 0.5 | 0.1650 |
| L2 lambda | 0.0001 | 0.0796 |
| L2 lambda | 0.001 | 0.0527 |
| L2 lambda | 0.01 **(selected)** | 0.0513 |
| L2 lambda | 0.03 | 0.0613 |

![tuning](hyperparameter_tuning.png)

## 3. Learning curves: baseline vs regularized

![curves](learning_curves.png)

## 4. Test-set results (mean ± std over 5 repeats)

| Model | Test accuracy | Test loss | Weight norm | Epochs run |
|---|---|---|---|---|
| Baseline | 98.41% ± 1.17 | 0.0526 ± 0.0388 | 23.9 | 300 |
| Dropout | 98.41% ± 1.30 | 0.0891 ± 0.0578 | 24.1 | 300 |
| L2 weight decay | 99.47% ± 0.43 | 0.0298 ± 0.0063 | 3.3 | 300 |
| Early stopping | 98.94% ± 0.87 | 0.0484 ± 0.0107 | 22.9 | 33 |
| Dropout + L2 + Early stop | 99.12% ± 0.56 | 0.0451 ± 0.0058 | 13.9 | 44 |

![test](test_comparison.png)

## 5. Findings

- Lowest mean test loss: **L2 weight decay** (0.0298 vs baseline 0.0526).
- Dropout did not improve test loss (+0.0365); accuracy +0.00 pp (within run-to-run variation); weight norm 24.1 vs 23.9.
- L2 weight decay improved test loss (-0.0228); accuracy +1.06 pp (within run-to-run variation); weight norm 3.3 vs 23.9.
- Early stopping improved test loss (-0.0042); accuracy +0.53 pp (within run-to-run variation); weight norm 22.9 vs 23.9.
- Dropout + L2 + Early stop improved test loss (-0.0075); accuracy +0.71 pp (within run-to-run variation); weight norm 13.9 vs 23.9.

**Why dropout alone did not help here:** with only 342 training samples and 300 epochs of Adam, the network still drives training loss to ~0 and becomes over-confident in evaluation mode even with dropout noise (a likely cause; dropout is usually more effective for larger networks / datasets). Combining it with weight decay and early stopping gave a better result than dropout alone.

**How to read this:** regularization mainly improves *calibration / loss* (the model stops becoming over-confident on training data); accuracy differences on a small test set are often within noise. Weight norms show L2 shrinking the weights; early stopping halts training near the validation-loss minimum; dropout reduces co-adaptation of hidden units.

**Limitations:** small dataset, so the test set has only 113 samples (one sample = 0.88 pp); results come from one architecture and one dataset; hyperparameters were tuned on 2 train/validation splits with a small grid.
