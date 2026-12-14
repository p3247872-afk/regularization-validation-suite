import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from validation_suite import MLP, SETTINGS, diagnose, fit, load_raw, main, make_split, stratified_split

X, Y, _ = load_raw()
DATA = make_split(X, Y, repeat=0)


class ValidationSuiteTests(unittest.TestCase):
    def test_gradients_match_numerical_gradients(self):
        m = MLP(30, (8, 8), 2, dropout=0.0, l2=0.05, seed=1)
        xs, ys = DATA.X_train[:16], DATA.y_train[:16]
        gW, gb = m.gradients(xs, ys)
        rng = np.random.default_rng(0)
        for params, grads in ((m.W, gW), (m.b, gb)):
            for p, g in zip(params, grads):
                for _ in range(5):
                    i = tuple(rng.integers(s) for s in p.shape)
                    old = p[i]
                    p[i] = old + 1e-5; up = m.penalised_loss(xs, ys)
                    p[i] = old - 1e-5; down = m.penalised_loss(xs, ys)
                    p[i] = old
                    self.assertAlmostEqual((up - down) / 2e-5, g[i], places=5)

    def test_split_is_stratified_disjoint_and_leak_free(self):
        a, b = stratified_split(Y, 0.2, np.random.default_rng(0))
        self.assertFalse(set(a) & set(b))
        self.assertEqual(len(a) + len(b), len(Y))
        self.assertAlmostEqual(Y[a].mean(), Y.mean(), delta=0.02)          # class balance preserved
        self.assertTrue(np.allclose(DATA.X_train.mean(0), 0, atol=1e-8))   # scaler fitted on train
        self.assertFalse(np.allclose(DATA.X_val.mean(0), 0, atol=1e-3))    # ...not on validation
        other = make_split(X, Y, repeat=1)
        self.assertTrue(np.array_equal(other.y_test, DATA.y_test))          # same held-out test set every repeat
        self.assertFalse(np.array_equal(other.y_val, DATA.y_val))           # but a different validation split
        self.assertEqual(len(DATA.y_train) + len(DATA.y_val) + len(DATA.y_test), len(Y))

    def test_dropout_only_active_in_training(self):
        m = MLP(30, (64,), 2, dropout=0.5, seed=0)
        xs = DATA.X_train[:32]
        self.assertTrue(np.array_equal(m.forward(xs, train=False)[0], m.forward(xs, train=False)[0]))
        self.assertFalse(np.array_equal(m.forward(xs, train=True)[0], m.forward(xs, train=True)[0]))
        masks = m.forward(xs, train=True)[1][2][0]
        self.assertAlmostEqual(float(masks.mean()), 1.0, delta=0.1)        # inverted dropout keeps expectation
        self.assertAlmostEqual(float((masks == 0).mean()), 0.5, delta=0.1)

    def test_l2_shrinks_weights(self):
        norms = []
        for lam in (0.0, 0.1):
            m = MLP(30, (32,), 2, l2=lam, seed=0)
            fit(m, DATA, epochs=40, lr=1e-3, batch_size=32, seed=0)
            norms.append(m.weight_norm())
        self.assertLess(norms[1], norms[0])

    def test_early_stopping_stops_and_restores_best_weights(self):
        m = MLP(30, (128, 128), 2, seed=0)
        h = fit(m, DATA, epochs=300, lr=1e-3, batch_size=32, early_stopping=True, patience=5, seed=0)
        self.assertLess(h["epochs_run"], 300)
        self.assertAlmostEqual(m.evaluate(DATA.X_val, DATA.y_val)[0], min(h["val_loss"]), places=9)

    def test_training_is_reproducible(self):
        hs = []
        for _ in range(2):
            m = MLP(30, (16,), 2, dropout=0.2, seed=3)
            hs.append(fit(m, DATA, epochs=10, lr=1e-3, batch_size=32, seed=3)["val_loss"])
        self.assertEqual(hs[0], hs[1])

    def test_overfitting_diagnosis(self):
        over = {"train_loss": [0.5, 0.1, 0.0], "val_loss": [0.5, 0.2, 0.6], "train_acc": [.8, .95, 1.], "val_acc": [.8, .9, .88]}
        fine = {"train_loss": [0.5, 0.3, 0.2], "val_loss": [0.5, 0.35, 0.3], "train_acc": [.8, .9, .93], "val_acc": [.8, .88, .9]}
        self.assertTrue(diagnose(over)["overfitting"])
        self.assertFalse(diagnose(fine)["overfitting"])

    def test_end_to_end_writes_all_outputs(self):
        out = Path(tempfile.mkdtemp())
        res = main(["--epochs", "12", "--repeats", "1", "--out", str(out)])
        for f in ("REPORT.md", "results.json", "learning_curves.png", "baseline_curves.png",
                  "test_comparison.png", "hyperparameter_tuning.png"):
            self.assertTrue((out / f).exists(), f)
        self.assertEqual(set(res["summary"]), {"baseline", "dropout", "l2", "early_stopping", "combined"})
        self.assertIn("summary", json.loads((out / "results.json").read_text()))


if __name__ == "__main__":
    unittest.main()
