"""
sweep_risk.py - how often to answer against how often the answer is right, on a room left out of training.

    python train.py --holdout tight --save data/tight.npz
    python tools/sweep_risk.py data/tight.npz

CNN: confidence cut-off and "none" shift. SVM: linear, and RBF for several gammas (in units of 1 / features).
"""
import sys

import numpy as np
from sklearn.svm import SVC

NONE = 4


def line(name, q, yt):
    g = yt != NONE
    print(f"  {name:34s} right {(q == yt)[g].mean():.3f} | of answers right "
          f"{(q == yt)[g].sum() / max((q[g] != NONE).sum(), 1):.3f} | false on none {(q != NONE)[~g].mean():.3f}")


for path in sys.argv[1:]:
    d = np.load(path)
    f, y, ft, yt = d["f"].astype(float), d["y"], d["ft"].astype(float), d["yt"]
    print(path)
    base = ft @ d["wc"].T + d["bc"]
    for shift in (0, 1):
        s = base.copy()
        s[:, NONE] -= shift
        p = np.exp(s - s.max(1, keepdims=True))
        p = p.max(1) / p.sum(1)
        for cut in (0.5, 0.4, 0.3, 0.0):
            q = s.argmax(1)
            q[p < cut] = NONE
            line(f"CNN cut-off {cut} extra shift {shift}", q, yt)
    q = (ft @ d["ws"].T + d["bs"])
    top = q.max(1)
    for cut in (0.0, -0.3, -9):
        c = q.argmax(1)
        c[top < cut] = NONE
        line(f"SVM linear, minimum score {cut}", c, yt)
    mu, sd = f.mean(0), f.std(0) + 1e-3
    a, b = (f - mu) / sd, (ft - mu) / sd
    cw = {c: len(y) / (6 * (y == c).sum()) * (0.3 if c == NONE else 1) for c in range(6)}
    for gamma in (0.03, 0.1, 0.3, 1, 3):
        m = SVC(C=1, gamma=gamma / a.shape[1], class_weight=cw).fit(a, y)
        line(f"SVM RBF gamma {gamma} ({len(m.support_)} vectors)", m.predict(b), yt)
