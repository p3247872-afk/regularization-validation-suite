# Robust Model Validation Suite with Regularization Experiments

A neural-network validation suite that **detects overfitting** from learning curves and compares
**dropout, L2 weight decay and early stopping** against a baseline. The MLP (forward pass, backpropagation,
Adam, dropout, L2) is implemented in **NumPy**, so the whole study runs anywhere (laptop, Colab) with no deep-learning framework.

## Run
```bash
pip install -r requirements.txt
python validation_suite.py                 # ~70 s: runs everything, writes plots + REPORT.md + results.json
python validation_suite.py --csv mydata.csv --target label    # use your own (provided) dataset
python -m unittest test_validation_suite -v                    # 8 tests (includes a numerical gradient check)
```

## Requirement mapping
| Requirement | Where |
|---|---|
| Load + preprocess; train / validation / test split | `load_raw`, `stratified_split`, `make_split` (stratified 60/20/20; scaler fitted on **train only**) |
| Baseline neural network + train/validation loss curves | `MLP`, `fit` (records loss and accuracy every epoch) -> `baseline_curves.png` |
| At least two regularization techniques | dropout (inverted), L2 weight decay, early stopping with best-weight restore, and all three combined |
| Learning-curve plots: baseline vs regularized | `learning_curves.png` |
| Evaluate all models on the test set + brief report | `test_comparison.png`, `REPORT.md`, `results.json` |
| Tune hyperparameters | grid search for dropout rate and L2 lambda on the **validation** set only -> `hyperparameter_tuning.png` |

## Validation design (why the numbers can be trusted)
* **No leakage:** normalisation statistics come from the training split only; the test set is touched once per model, after tuning.
* **Fixed held-out test set** (20%) shared by every repeat; the train/validation split and initialisation change in each of 5 repeats, so results are reported as mean ± std.
* **Overfitting detector** (`diagnose`): flags overfitting when validation loss exceeds 1.10x its minimum while training loss is below it.
* Test loss is the plain cross-entropy (no penalty term) so all models are comparable.

## Results (dataset: Breast Cancer Wisconsin, 5 repeats)
Baseline validation loss is lowest at epoch 19 and then rises while training loss goes to ~0 - clear overfitting.

| Model | Test accuracy | Test loss |
|---|---|---|
| Baseline | 98.41% ± 1.17 | 0.0526 ± 0.0388 |
| Dropout | 98.41% ± 1.30 | 0.0891 ± 0.0578 |
| L2 weight decay | 99.47% ± 0.43 | 0.0298 ± 0.0063 |
| Early stopping | 98.94% ± 0.87 | 0.0484 ± 0.0107 |
| Dropout + L2 + Early stopping | 99.12% ± 0.56 | 0.0451 ± 0.0058 |

Selected hyperparameters (by validation loss): dropout = 0.1, L2 lambda = 0.01.

**Take-aways** (full details in `REPORT.md`):
* L2 weight decay gave the best test loss and the smallest weights; combining all techniques also beat the baseline.
* Early stopping stops training after about 33 of 300 epochs at essentially no cost in accuracy.
* Dropout alone did **not** improve test loss in this setup (small data, long training) - reported honestly, with a likely explanation in the report.
* Accuracy differences are mostly within run-to-run variation on a 113-sample test set, so the loss is the more reliable comparison.

![baseline](baseline_curves.png)
![curves](learning_curves.png)
![test](test_comparison.png)

## Files
```
validation_suite.py        # data, MLP, training loop, experiments, plots, report
test_validation_suite.py   # unit + end-to-end tests
REPORT.md  results.json    # generated report and raw numbers
baseline_curves.png  learning_curves.png  test_comparison.png  hyperparameter_tuning.png
requirements.txt  README.md
```
