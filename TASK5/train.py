"""Train the sign classifier on the samples from collect.py."""
import csv

import joblib
import matplotlib
import numpy as np

matplotlib.use("Agg")
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, classification_report

import common as c


def augment(x, rng, copies=3):
    """Extra copies with small in-plane rotations and noise."""
    out = [x]
    for _ in range(copies):
        a = rng.uniform(-0.25, 0.25, len(x))
        p = x.reshape(len(x), 21, 3).copy()
        u, v = p[..., 0].copy(), p[..., 1].copy()
        p[..., 0] = u * np.cos(a)[:, None] - v * np.sin(a)[:, None]
        p[..., 1] = u * np.sin(a)[:, None] + v * np.cos(a)[:, None]
        out.append(p.reshape(len(x), 63) + rng.normal(0, 0.01, x.shape))
    return np.vstack(out)


def main():
    if not c.DATA_CSV.exists():
        raise SystemExit("No data yet. Run collect.py first.")
    with open(c.DATA_CSV, newline="") as f:
        rows = list(csv.reader(f))
    y = np.array([r[0] for r in rows])
    bursts = np.array([r[1] for r in rows])
    x = np.array([r[2:] for r in rows], dtype=np.float32)

    # hold out whole bursts: neighbouring frames are near-copies and would inflate the score
    rng = np.random.default_rng(42)
    test = np.zeros(len(y), bool)
    words = sorted(set(y))
    if len(words) < 2:
        raise SystemExit("Record at least two words.")
    for word in words:
        ids = sorted(set(bursts[y == word]))
        if len(ids) < 3:
            raise SystemExit(f"Record at least 3 bursts for '{word}' (5 or more is better).")
        held = rng.choice(ids, max(1, len(ids) // 5), replace=False)
        test |= (y == word) & np.isin(bursts, held)

    def fit(xs, ys):
        model = RandomForestClassifier(n_estimators=200, random_state=42)
        return model.fit(augment(xs, rng), np.tile(ys, 4))

    pred = fit(x[~test], y[~test]).predict(x[test])
    report = f"Test accuracy (unseen bursts): {accuracy_score(y[test], pred):.4f}\n\n" + \
        classification_report(y[test], pred, zero_division=0)
    print(report)
    results = c.HERE / "results"
    results.mkdir(exist_ok=True)
    (results / "metrics.txt").write_text(report)
    disp = ConfusionMatrixDisplay.from_predictions(y[test], pred, xticks_rotation=45)
    disp.figure_.savefig(results / "confusion_matrix.png", dpi=120, bbox_inches="tight")

    c.MODEL_FILE.parent.mkdir(exist_ok=True)
    joblib.dump(fit(x, y), c.MODEL_FILE, compress=3)      # final model uses all samples
    print("Saved", c.MODEL_FILE)


if __name__ == "__main__":
    main()
