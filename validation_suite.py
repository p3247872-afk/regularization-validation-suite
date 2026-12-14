"""Robust model validation suite with regularization experiments (NumPy neural network).

Pipeline
    1. Load + preprocess data; stratified train / validation / test split (scaler fitted on TRAIN only)
    2. Train a baseline MLP and record training / validation loss curves
    3. Regularize: dropout, L2 weight decay, early stopping (and all three combined)
    4. Tune regularization hyperparameters on the VALIDATION set only
    5. Repeat over several train/val splits, then evaluate every model ONCE on the held-out TEST set
    6. Plot learning curves, write results.json and REPORT.md

Run:  python validation_suite.py                       (built-in breast-cancer dataset)
      python validation_suite.py --csv data.csv --target label     (your own dataset)
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# =============================================================================
# 1. Data loading, preprocessing and splitting
# =============================================================================


@dataclass
class Split:
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    n_classes: int


def load_raw(csv: str | None = None, target: str | None = None) -> tuple[np.ndarray, np.ndarray, str]:
    """Return features, integer labels and a dataset name."""
    if csv:
        import pandas as pd
        df = pd.read_csv(csv).dropna()
        target = target or df.columns[-1]
        X = pd.get_dummies(df.drop(columns=[target])).to_numpy(dtype=float)
        y = np.unique(df[target].to_numpy(), return_inverse=True)[1]
        return X, y, Path(csv).name
    from sklearn.datasets import load_breast_cancer
    data = load_breast_cancer()
    return data.data, data.target, "Breast Cancer Wisconsin (sklearn)"


def stratified_split(y: np.ndarray, frac: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Split indices so each class keeps (approximately) the same proportion in both parts."""
    first, second = [], []
    for cls in np.unique(y):
        idx = rng.permutation(np.flatnonzero(y == cls))
        k = int(round(frac * len(idx)))
        first.extend(idx[:k])
        second.extend(idx[k:])
    return np.array(sorted(first)), np.array(sorted(second))


def make_split(X: np.ndarray, y: np.ndarray, repeat: int, test_frac: float = 0.2,
               val_frac: float = 0.2, test_seed: int = 2026) -> Split:
    """Fixed held-out test set (same for every repeat) + a different train/val split per repeat."""
    test_idx, rest_idx = stratified_split(y, test_frac, np.random.default_rng(test_seed))
    val_rel, train_rel = stratified_split(y[rest_idx], val_frac / (1 - test_frac), np.random.default_rng(repeat))
    val_idx, train_idx = rest_idx[val_rel], rest_idx[train_rel]
    mean, std = X[train_idx].mean(0), X[train_idx].std(0) + 1e-8      # statistics from TRAIN only: no leakage
    scale = lambda a: (a - mean) / std
    return Split(scale(X[train_idx]), y[train_idx], scale(X[val_idx]), y[val_idx],
                 scale(X[test_idx]), y[test_idx], int(y.max()) + 1)


# =============================================================================
# 2. Neural network (multi-layer perceptron) with dropout and L2 regularization
# =============================================================================


def softmax(z: np.ndarray) -> np.ndarray:
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


class MLP:
    """ReLU MLP + softmax output, trained with mini-batch Adam.

    dropout : probability of zeroing a hidden unit during training (inverted dropout)
    l2      : lambda of the penalty (lambda / 2) * sum(W^2) added to the loss (biases not penalised)
    """

    def __init__(self, n_in: int, hidden: tuple[int, ...], n_out: int, dropout: float = 0.0,
                 l2: float = 0.0, seed: int = 0):
        self.dropout, self.l2 = dropout, l2
        self.rng = np.random.default_rng(seed)
        sizes = [n_in, *hidden, n_out]
        self.W = [self.rng.normal(0, np.sqrt(2 / a), (a, b)) for a, b in zip(sizes[:-1], sizes[1:])]  # He init
        self.b = [np.zeros(b) for b in sizes[1:]]
        self._m = [np.zeros_like(p) for p in self.W + self.b]
        self._v = [np.zeros_like(p) for p in self.W + self.b]
        self._t = 0

    # -- forward / backward ---------------------------------------------------------
    def forward(self, X: np.ndarray, train: bool = False):
        acts, pre, masks, a = [X], [], [], X
        for W, b in zip(self.W[:-1], self.b[:-1]):
            z = a @ W + b
            pre.append(z)
            a = np.maximum(z, 0)
            mask = None
            if train and self.dropout > 0:
                mask = (self.rng.random(a.shape) >= self.dropout) / (1 - self.dropout)
                a = a * mask
            masks.append(mask)
            acts.append(a)
        return a @ self.W[-1] + self.b[-1], (acts, pre, masks)

    def gradients(self, X: np.ndarray, y: np.ndarray):
        logits, (acts, pre, masks) = self.forward(X, train=True)
        n = len(y)
        d = softmax(logits)
        d[np.arange(n), y] -= 1
        d /= n
        gW, gb = [None] * len(self.W), [None] * len(self.b)
        for i in reversed(range(len(self.W))):
            gW[i] = acts[i].T @ d + self.l2 * self.W[i]
            gb[i] = d.sum(axis=0)
            if i > 0:
                d = d @ self.W[i].T
                if masks[i - 1] is not None:
                    d = d * masks[i - 1]
                d = d * (pre[i - 1] > 0)
        return gW, gb

    def step(self, X: np.ndarray, y: np.ndarray, lr: float, b1: float = 0.9, b2: float = 0.999) -> None:
        gW, gb = self.gradients(X, y)
        self._t += 1
        params = self.W + self.b
        for k, (p, g) in enumerate(zip(params, gW + gb)):
            self._m[k] = b1 * self._m[k] + (1 - b1) * g
            self._v[k] = b2 * self._v[k] + (1 - b2) * g * g
            m_hat = self._m[k] / (1 - b1 ** self._t)
            v_hat = self._v[k] / (1 - b2 ** self._t)
            p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)          # in-place update

    # -- evaluation (dropout OFF) ------------------------------------------------------
    def evaluate(self, X: np.ndarray, y: np.ndarray) -> tuple[float, float]:
        """Cross-entropy WITHOUT the penalty term (so models are comparable) and accuracy."""
        probs = softmax(self.forward(X, train=False)[0])
        loss = float(-np.mean(np.log(probs[np.arange(len(y)), y] + 1e-12)))
        return loss, float(np.mean(probs.argmax(axis=1) == y))

    def penalised_loss(self, X: np.ndarray, y: np.ndarray) -> float:
        return self.evaluate(X, y)[0] + 0.5 * self.l2 * sum(float((W ** 2).sum()) for W in self.W)

    def weight_norm(self) -> float:
        return float(np.sqrt(sum((W ** 2).sum() for W in self.W)))

    def get_state(self):
        return [p.copy() for p in self.W], [p.copy() for p in self.b]

    def set_state(self, state) -> None:
        self.W, self.b = [p.copy() for p in state[0]], [p.copy() for p in state[1]]


# =============================================================================
# 3. Training loop with learning-curve recording and early stopping
# =============================================================================


def fit(model: MLP, data: Split, epochs: int, lr: float, batch_size: int, early_stopping: bool = False,
        patience: int = 15, min_delta: float = 1e-4, seed: int = 0) -> dict:
    """Train and record per-epoch train/validation loss and accuracy.

    Early stopping: stop after `patience` epochs without a validation-loss improvement of `min_delta`,
    then restore the weights from the best epoch.
    """
    rng = np.random.default_rng(seed)
    hist = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best, best_epoch, best_state, wait, stopped = np.inf, 0, None, 0, epochs
    n = len(data.y_train)
    for epoch in range(1, epochs + 1):
        order = rng.permutation(n)
        for s in range(0, n, batch_size):
            sel = order[s:s + batch_size]
            model.step(data.X_train[sel], data.y_train[sel], lr)
        tl, ta = model.evaluate(data.X_train, data.y_train)
        vl, va = model.evaluate(data.X_val, data.y_val)
        for k, v in zip(hist, (tl, vl, ta, va)):
            hist[k].append(v)
        if vl < best - min_delta:
            best, best_epoch, best_state, wait = vl, epoch, model.get_state(), 0
        else:
            wait += 1
        if early_stopping and wait >= patience:
            stopped = epoch
            break
    if early_stopping and best_state is not None:
        model.set_state(best_state)
    hist.update(best_epoch=best_epoch, stopped_epoch=stopped, epochs_run=len(hist["val_loss"]))
    return hist


def diagnose(hist: dict) -> dict:
    """Detect overfitting from the learning curves."""
    val = np.array(hist["val_loss"])
    best_epoch = int(val.argmin()) + 1
    ratio = float(val[-1] / val.min())
    gap = hist["train_acc"][-1] - hist["val_acc"][-1]
    overfit = ratio > 1.10 and hist["train_loss"][-1] < val[-1]
    return {"best_epoch": best_epoch, "min_val_loss": float(val.min()), "final_val_loss": float(val[-1]),
            "final_train_loss": hist["train_loss"][-1], "val_loss_increase_ratio": ratio,
            "acc_gap": float(gap), "overfitting": bool(overfit)}


# =============================================================================
# 4. Experiments
# =============================================================================

SETTINGS = {"hidden": (128, 128), "epochs": 300, "lr": 1e-3, "batch_size": 32, "patience": 20}
MODEL_ORDER = ["baseline", "dropout", "l2", "early_stopping", "combined"]
LABELS = {"baseline": "Baseline", "dropout": "Dropout", "l2": "L2 weight decay",
          "early_stopping": "Early stopping", "combined": "Dropout + L2 + Early stop"}


def model_configs(dropout: float, l2: float) -> dict:
    return {"baseline": dict(dropout=0.0, l2=0.0, es=False), "dropout": dict(dropout=dropout, l2=0.0, es=False),
            "l2": dict(dropout=0.0, l2=l2, es=False), "early_stopping": dict(dropout=0.0, l2=0.0, es=True),
            "combined": dict(dropout=dropout, l2=l2, es=True)}


def train_one(data: Split, cfg: dict, seed: int, st: dict) -> tuple[MLP, dict]:
    model = MLP(data.X_train.shape[1], st["hidden"], data.n_classes, cfg["dropout"], cfg["l2"], seed)
    hist = fit(model, data, st["epochs"], st["lr"], st["batch_size"], cfg["es"], st["patience"], seed=seed)
    return model, hist


def tune(X, y, st: dict, grid_dropout, grid_l2, log, tune_repeats: int = 2) -> dict:
    """Pick dropout / L2 by VALIDATION loss (test set is never touched).

    Score = validation loss averaged over the last 10 epochs and over `tune_repeats` different
    train/validation splits, which removes most of the epoch-to-epoch and split-to-split noise.
    """
    splits = [make_split(X, y, repeat=r) for r in range(tune_repeats)]

    def score(cfg: dict) -> dict:
        runs = [train_one(d, cfg, r, st)[1] for r, d in enumerate(splits)]
        return {"val_loss": float(np.mean([np.mean(h["val_loss"][-10:]) for h in runs])),
                "val_acc": float(np.mean([np.mean(h["val_acc"][-10:]) for h in runs]))}

    out = {"dropout": {}, "l2": {}}
    for p in grid_dropout:
        out["dropout"][p] = score(dict(dropout=p, l2=0.0, es=False))
        log(f"   tune dropout={p:<7} val_loss={out['dropout'][p]['val_loss']:.4f} val_acc={out['dropout'][p]['val_acc']:.3f}")
    for lam in grid_l2:
        out["l2"][lam] = score(dict(dropout=0.0, l2=lam, es=False))
        log(f"   tune l2={lam:<9} val_loss={out['l2'][lam]['val_loss']:.4f} val_acc={out['l2'][lam]['val_acc']:.3f}")
    out["best_dropout"] = min(out["dropout"], key=lambda k: out["dropout"][k]["val_loss"])
    out["best_l2"] = min(out["l2"], key=lambda k: out["l2"][k]["val_loss"])
    return out


def run_experiments(X, y, st: dict, repeats: int, grid_dropout, grid_l2, log=print) -> dict:
    log("[1/3] Tuning regularization hyperparameters on the validation set ...")
    tuning = tune(X, y, st, grid_dropout, grid_l2, log)
    log(f"   -> best dropout={tuning['best_dropout']}, best L2={tuning['best_l2']}")
    cfgs = model_configs(tuning["best_dropout"], tuning["best_l2"])

    log(f"[2/3] Training {len(cfgs)} models x {repeats} repeats ...")
    results = {name: [] for name in cfgs}
    curves = {}
    for r in range(repeats):
        data = make_split(X, y, repeat=r)
        for name, cfg in cfgs.items():
            model, hist = train_one(data, cfg, r, st)
            test_loss, test_acc = model.evaluate(data.X_test, data.y_test)    # test set: evaluated once per model
            results[name].append({"repeat": r, "test_loss": test_loss, "test_acc": test_acc,
                                  "train_loss": hist["train_loss"][min(hist["best_epoch"], len(hist["train_loss"])) - 1]
                                  if cfg["es"] else hist["train_loss"][-1],
                                  "val_loss_final": hist["val_loss"][-1], "weight_norm": model.weight_norm(),
                                  "epochs_run": hist["epochs_run"], "best_epoch": hist["best_epoch"],
                                  "diagnosis": diagnose(hist)})
            if r == 0:
                curves[name] = hist
        log(f"   repeat {r + 1}/{repeats} done")
    data0 = make_split(X, y, 0)
    sizes = {"train": len(data0.y_train), "val": len(data0.y_val), "test": len(data0.y_test)}
    return {"tuning": tuning, "configs": cfgs, "results": results, "curves": curves, "sizes": sizes,
            "n_features": X.shape[1], "n_classes": int(y.max()) + 1, "repeats": repeats, "settings": {
                **st, "hidden": list(st["hidden"])}}


def summarize(results: dict) -> dict:
    summary = {}
    for name, runs in results.items():
        acc, loss = np.array([r["test_acc"] for r in runs]), np.array([r["test_loss"] for r in runs])
        summary[name] = {"test_acc_mean": float(acc.mean()), "test_acc_std": float(acc.std()),
                         "test_loss_mean": float(loss.mean()), "test_loss_std": float(loss.std()),
                         "weight_norm_mean": float(np.mean([r["weight_norm"] for r in runs])),
                         "epochs_mean": float(np.mean([r["epochs_run"] for r in runs])),
                         "overfit_runs": int(sum(r["diagnosis"]["overfitting"] for r in runs))}
    return summary


# =============================================================================
# 5. Plots
# =============================================================================


def plot_baseline(curves: dict, path: Path) -> None:
    h = curves["baseline"]
    ep = np.arange(1, len(h["val_loss"]) + 1)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(ep, h["train_loss"], label="train loss")
    ax[0].plot(ep, h["val_loss"], label="validation loss")
    ax[0].axvline(h["best_epoch"], ls=":", c="k", label=f"best val epoch = {h['best_epoch']}")
    ax[0].set(title="Baseline: loss curves", xlabel="epoch", ylabel="cross-entropy")
    ax[1].plot(ep, h["train_acc"], label="train acc")
    ax[1].plot(ep, h["val_acc"], label="validation acc")
    ax[1].set(title="Baseline: accuracy curves", xlabel="epoch", ylabel="accuracy")
    for a in ax:
        a.legend()
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_learning_curves(curves: dict, configs: dict, path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharey=True)
    base = curves["baseline"]
    for ax, name in zip(axes.ravel(), MODEL_ORDER[1:]):
        h, c = curves[name], configs[name]
        be, he = np.arange(1, len(base["val_loss"]) + 1), np.arange(1, len(h["val_loss"]) + 1)
        ax.plot(be, base["train_loss"], c="tab:gray", ls="--", label="baseline train")
        ax.plot(be, base["val_loss"], c="tab:gray", label="baseline val")
        ax.plot(he, h["train_loss"], c="tab:blue", ls="--", label=f"{LABELS[name]} train")
        ax.plot(he, h["val_loss"], c="tab:red", label=f"{LABELS[name]} val")
        if c["es"]:
            ax.axvline(h["best_epoch"], ls=":", c="k")
        sub = []
        if c["dropout"]:
            sub.append(f"p={c['dropout']}")
        if c["l2"]:
            sub.append(f"lambda={c['l2']}")
        ax.set(title=LABELS[name] + (f" ({', '.join(sub)})" if sub else ""), xlabel="epoch")
        ax.set_ylabel("cross-entropy loss")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle("Learning curves: baseline vs regularized (dashed = train, solid = validation)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_test_comparison(summary: dict, path: Path) -> None:
    names = [n for n in MODEL_ORDER if n in summary]
    x = np.arange(len(names))
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for a, key, title in ((ax[0], "test_acc", "Test accuracy (mean ± std)"), (ax[1], "test_loss", "Test loss (mean ± std)")):
        a.bar(x, [summary[n][f"{key}_mean"] for n in names], yerr=[summary[n][f"{key}_std"] for n in names],
              capsize=4, color=["tab:gray", "tab:blue", "tab:green", "tab:orange", "tab:red"][:len(names)])
        a.set_xticks(x, [LABELS[n].replace(" ", "\n", 1) for n in names], fontsize=8)
        a.set_title(title)
        a.grid(axis="y", alpha=0.3)
    lo = min(summary[n]["test_acc_mean"] - summary[n]["test_acc_std"] for n in names)
    ax[0].set_ylim(max(0.0, lo - 0.03), 1.0)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_tuning(tuning: dict, path: Path) -> None:
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for a, key, title in ((ax[0], "dropout", "Dropout rate"), (ax[1], "l2", "L2 lambda")):
        xs = list(tuning[key])
        a.plot(range(len(xs)), [tuning[key][k]["val_loss"] for k in xs], "o-")
        a.set_xticks(range(len(xs)), [str(k) for k in xs])
        a.set(title=f"Validation loss vs {title}", xlabel=title, ylabel="validation loss (last 10 epochs)")
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# =============================================================================
# 6. Report
# =============================================================================


def build_report(name: str, exp: dict, summary: dict) -> str:
    st, sz, tun = exp["settings"], exp["sizes"], exp["tuning"]
    base_d = diagnose(exp["curves"]["baseline"])
    b = summary["baseline"]
    lines = [f"# Model Validation & Regularization Report", "",
             f"**Dataset:** {name} - {sz['train'] + sz['val'] + sz['test']} samples, {exp['n_features']} features, "
             f"{exp['n_classes']} classes. Stratified split: train {sz['train']} / validation {sz['val']} / test {sz['test']}. "
             "Scaler fitted on the training set only.", "",
             f"**Model:** MLP {exp['n_features']}-{'-'.join(map(str, st['hidden']))}-{exp['n_classes']} (ReLU, softmax), "
             f"Adam lr={st['lr']}, batch {st['batch_size']}, {st['epochs']} epochs max, "
             f"{exp['repeats']} repeats (different train/validation split and initialisation each; same held-out test set).", "",
             "## 1. Overfitting diagnosis of the baseline", "",
             f"- Lowest validation loss **{base_d['min_val_loss']:.4f}** at epoch **{base_d['best_epoch']}** of {st['epochs']}.",
             f"- Final validation loss {base_d['final_val_loss']:.4f} vs final training loss {base_d['final_train_loss']:.4f} "
             f"(validation loss is **{base_d['val_loss_increase_ratio']:.2f}x** its minimum).",
             f"- Train-validation accuracy gap at the end: {base_d['acc_gap'] * 100:.1f} percentage points.",
             f"- Verdict: **{'overfitting detected' if base_d['overfitting'] else 'no strong overfitting detected'}** "
             f"(rule: validation loss > 1.10x its minimum while training loss < validation loss).",
             f"- Overfitting flagged in {b['overfit_runs']}/{exp['repeats']} baseline repeats.", "",
             "![baseline](baseline_curves.png)", "",
             "## 2. Hyperparameter tuning (validation set only)", "",
             "| Technique | Value | Validation loss (last-10-epoch mean, 2 splits) |", "|---|---|---|"]
    for key in ("dropout", "l2"):
        for v, r in tun[key].items():
            star = " **(selected)**" if str(v) == str(tun[f"best_{key}"]) else ""
            lines.append(f"| {'Dropout rate' if key == 'dropout' else 'L2 lambda'} | {v}{star} | {r['val_loss']:.4f} |")
    lines += ["", "![tuning](hyperparameter_tuning.png)", "", "## 3. Learning curves: baseline vs regularized", "",
              "![curves](learning_curves.png)", "",
              f"## 4. Test-set results (mean ± std over {exp['repeats']} repeats)", "",
              "| Model | Test accuracy | Test loss | Weight norm | Epochs run |", "|---|---|---|---|---|"]
    for n in MODEL_ORDER:
        s = summary[n]
        lines.append(f"| {LABELS[n]} | {s['test_acc_mean'] * 100:.2f}% ± {s['test_acc_std'] * 100:.2f} | "
                     f"{s['test_loss_mean']:.4f} ± {s['test_loss_std']:.4f} | {s['weight_norm_mean']:.1f} | {s['epochs_mean']:.0f} |")
    lines += ["", "![test](test_comparison.png)", "", "## 5. Findings", ""]
    best = min(MODEL_ORDER, key=lambda n: summary[n]["test_loss_mean"])
    lines.append(f"- Lowest mean test loss: **{LABELS[best]}** ({summary[best]['test_loss_mean']:.4f} vs baseline {b['test_loss_mean']:.4f}).")
    for n in MODEL_ORDER[1:]:
        s = summary[n]
        d_acc, d_loss = s["test_acc_mean"] - b["test_acc_mean"], s["test_loss_mean"] - b["test_loss_mean"]
        noise = max(s["test_acc_std"], b["test_acc_std"])
        sig = "within run-to-run variation" if abs(d_acc) <= noise else "larger than run-to-run variation"
        verdict = "improved" if d_loss < -0.002 else "did not improve"
        lines.append(f"- {LABELS[n]} {verdict} test loss ({d_loss:+.4f}); accuracy {d_acc * 100:+.2f} pp ({sig}); "
                     f"weight norm {s['weight_norm_mean']:.1f} vs {b['weight_norm_mean']:.1f}.")
    if summary["dropout"]["test_loss_mean"] >= b["test_loss_mean"] - 0.002:
        lines += ["", "**Why dropout alone did not help here:** with only "
                  f"{sz['train']} training samples and {st['epochs']} epochs of Adam, the network still drives training loss "
                  "to ~0 and becomes over-confident in evaluation mode even with dropout noise (a likely cause; dropout is "
                  "usually more effective for larger networks / datasets). Combining it with weight decay and early stopping "
                  "gave a better result than dropout alone."]
    lines += ["", "**How to read this:** regularization mainly improves *calibration / loss* (the model stops becoming "
              "over-confident on training data); accuracy differences on a small test set are often within noise. "
              "Weight norms show L2 shrinking the weights; early stopping halts training near the validation-loss minimum; "
              "dropout reduces co-adaptation of hidden units.", "",
              "**Limitations:** small dataset, so the test set has only "
              f"{sz['test']} samples (one sample = {100 / sz['test']:.2f} pp); results come from one architecture and one dataset; "
              "hyperparameters were tuned on 2 train/validation splits with a small grid.", ""]
    return "\n".join(lines)


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv"), ap.add_argument("--target")
    ap.add_argument("--epochs", type=int, default=SETTINGS["epochs"])
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--out", default=".", help="output directory for plots/report (default: current dir)")
    args = ap.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    X, y, name = load_raw(args.csv, args.target)
    st = {**SETTINGS, "epochs": args.epochs}
    t0 = time.time()
    exp = run_experiments(X, y, st, args.repeats, (0.1, 0.2, 0.3, 0.5), (1e-4, 1e-3, 1e-2, 3e-2))
    summary = summarize(exp["results"])
    print("[3/3] Writing plots and report ...")
    plot_baseline(exp["curves"], out / "baseline_curves.png")
    plot_learning_curves(exp["curves"], exp["configs"], out / "learning_curves.png")
    plot_test_comparison(summary, out / "test_comparison.png")
    plot_tuning(exp["tuning"], out / "hyperparameter_tuning.png")
    (out / "REPORT.md").write_text(build_report(name, exp, summary))
    slim = {k: v for k, v in exp.items() if k != "curves"}
    (out / "results.json").write_text(json.dumps({"summary": summary, **slim}, indent=2, default=str))

    print(f"\n{'model':28}{'test acc':>14}{'test loss':>16}{'epochs':>8}")
    for n in MODEL_ORDER:
        s = summary[n]
        print(f"{LABELS[n]:28}{s['test_acc_mean'] * 100:8.2f}% ±{s['test_acc_std'] * 100:4.2f}"
              f"{s['test_loss_mean']:10.4f} ±{s['test_loss_std']:.3f}{s['epochs_mean']:8.0f}")
    print(f"\nDone in {time.time() - t0:.0f}s. Outputs in {out}/")
    return {"summary": summary, "exp": exp}


if __name__ == "__main__":
    main()
