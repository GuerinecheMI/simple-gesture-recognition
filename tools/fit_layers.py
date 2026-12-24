"""
fit_layers.py - train the final layers on our photos and those of other people, and write them into the firmware.

    python tools/fit_layers.py              # test only: each room scored by layers that never saw it
    python tools/fit_layers.py --write      # the same test, then train on both rooms and write decision_weights.h

CNN layer, SVM layer: gesture or not, and which, from the features of our CNN. Uses the numbers saved by adapt_layers.py
(data/own_features.npz) and by train_wide.py (models/people_features.npz); no photo is opened.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
from evaluate import feature_step
from prepare_crops import LABELS
from train_on_espressif import fit

NONE = LABELS.index("none")
ROOMS = ("hand crops", "full frames")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--data", default=str(ROOT / "data"), help="folder with own_features.npz")
    ap.add_argument("--caution", nargs=2, type=float, default=(0.5, 0), metavar=("CNN", "SVM"), help="added to the none score")
    a = ap.parse_args()
    own, people = dict(np.load(Path(a.data) / "own_features.npz")), np.load(ROOT / "models/people_features.npz")
    f, pf = own["f"].astype(np.float32) * feature_step(), people["f"].astype(np.float32) * feature_step()
    caution = dict(zip(("CNN", "SVM"), a.caution))

    def layer(kind, rooms):
        r = own["found"] & np.isin(own["kind"], rooms)
        w = np.concatenate([np.full(len(pf), 0.5 / len(pf)), np.full(r.sum(), 0.5 / r.sum())])
        W, b = fit(np.concatenate([pf, f[r]]), np.concatenate([people["y"], own["y"][r]]), kind, 1e-5, 100, w)
        b = b.copy()
        b[NONE] += caution[kind]
        return W, b

    photo, y, g = ~own["copy"], own["y"], own["y"] != NONE
    for kind in ("CNN", "SVM"):
        q = np.full(len(y), NONE)
        for r in (0, 1):
            W, b = layer(kind, [1 - r])
            z = own["found"] & ((own["kind"] == r) | (own["kind"] == 2) & (r == 0))       # 2: whole photos without a hand
            q[z] = (f[z] @ W.T + b).argmax(1)
        k = photo & g & (own["kind"] < 2)
        print(f"\n{kind}: right {(q == y)[k].sum()}/{k.sum()} = {(q == y)[k].mean():.1%}, wrong gesture "
              f"{((q != y) & (q != NONE))[k].mean():.1%}")
        for r in (0, 1):
            z = k & (own["kind"] == r)
            print(f"  {ROOMS[r]:12s} {(q == y)[z].sum()}/{z.sum()} = {(q == y)[z].mean():.1%} | " + "  ".join(
                f"{LABELS[c]} {(q == c)[z & (y == c)].mean():.0%}" for c in range(len(LABELS)) if c != NONE))
        c, e = photo & ~g & (own["kind"] < 2), photo & (own["kind"] == 2)
        print(f"  false gestures: {(q[c] != NONE).sum()}/{c.sum()} none crops, {(q[e] != NONE).sum()}/{e.sum()} whole photos without a hand")
    if a.write:
        from train import header
        header(ROOT / "firmware/gesture_cam/decision_weights.h", *layer("CNN", [0, 1]), *layer("SVM", [0, 1]))
        print("\nwrote firmware/gesture_cam/decision_weights.h, trained on both rooms")


if __name__ == "__main__":
    main()
