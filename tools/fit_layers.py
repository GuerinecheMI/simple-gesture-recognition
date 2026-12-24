"""
fit_layers.py - train the final layers on our photos and those of other people, and write them into the firmware.

    python tools/fit_layers.py <img>              # test only: each room scored by layers that never saw it
    python tools/fit_layers.py <img> --write      # the same test, then train on both rooms and write decision_weights.h

CNN layer, SVM layer: gesture or not, and which (features of our CNN). Second look: like, indexleft or indexright
(features of Espressif's gesture network). Uses the numbers saved by adapt_layers.py (data/own_features.npz) and
train_on_espressif.py (data/espressif_features2.npz); photo names are only listed to match the two, no photo is opened.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
from evaluate import LOOK_BELOW, feature_step
from prepare_crops import LABELS, blocks
from train_on_espressif import fit

NONE = LABELS.index("none")
THREE = [LABELS.index(c) for c in ("indexleft", "indexright", "like")]
ROOMS = ("hand crops", "full frames")
# added to the "none" score: about 9 % of the "none" crops then pass as a gesture, and 1 % of whole photos without a hand
CAUTION = {"CNN": 1.0, "SVM": 0.6}


def match(img, own, esp):
    """rows of both files that belong to the same photo"""
    a, b = [], []
    for y, c in enumerate(LABELS):
        crops = [p for s in ("train", "test") for p in sorted((img / s / c).glob("*.jpg"))]
        frames = sorted((img / "source" / f"train_val_{c}").glob("*.jpg"))
        a += [(0, str(p)) for p in crops] + ([(2, str(p)) for p in crops] if y == NONE else []) + [(1, str(p)) for p in frames]
        crops = [p for s in ("train", "test") for p in (img / s / c).glob("*.jpg")]
        for none in (False, True):
            b += [(0, p) for p, _ in blocks([f for f in crops if f.name.startswith("none_") == none])]
        b += [(1, p) for p, _ in blocks(list((img / "source" / f"train_val_{c}").glob("*.jpg")))]
    a = [a[j] for i in range(60) for j in range(i, len(a), 60)]          # order in which adapt_layers.py saved them
    rows = np.nonzero(~own["copy"])[0]
    if len(rows) != len(a) or any(own["kind"][i] != k for i, (k, _) in zip(rows, a)):
        sys.exit("the photos changed: delete data/own_features.npz and data/espressif_features2.npz and make them again")
    at = {b[esp["photo"][i]]: i for i in np.nonzero(esp["kind"] == 0)[0]}
    i, j = np.array([(i, at[k]) for i, k in zip(rows, a) if k[0] != 2]).T
    assert (esp["y"][j] == own["y"][i]).all() and (esp["room"][j] == own["kind"][i]).all()
    assert (own["found"][i] == (esp["how"][j] == 0)).all(), "the detector disagrees between the two files"
    return i, j


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("img")
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--data", default=str(ROOT / "data"), help="folder with the two .npz files")
    a = ap.parse_args()
    own, esp = (dict(np.load(Path(a.data) / n)) for n in ("own_features.npz", "espressif_features2.npz"))
    people = np.load(ROOT / "models/people_features.npz")
    f, pf = own["f"].astype(np.float32) * feature_step(), people["f"].astype(np.float32) * feature_step()
    x = esp["f"].reshape(len(esp["f"]), -1).astype(np.float32)

    def first(layer, rooms):
        r = own["found"] & np.isin(own["kind"], rooms)
        w = np.concatenate([np.full(len(pf), 0.5 / len(pf)), np.full(r.sum(), 0.5 / r.sum())])
        W, b = fit(np.concatenate([pf, f[r]]), np.concatenate([people["y"], own["y"][r]]), layer, 1e-5, 100, w)
        b = b.copy()
        b[NONE] += CAUTION[layer]
        return W, b

    def second(rooms):
        r = np.isin(esp["kind"], (0, 1, 2)) & (esp["how"] == 0) & np.isin(esp["room"], rooms)
        W, b = fit(x[r], esp["y"][r], "SVM", 1e-2)
        return W[THREE], b[THREE]

    i, j = match(Path(a.img), own, esp)
    y, room, found = own["y"][i], own["kind"][i], own["found"][i]
    pick = np.zeros(len(i), int)
    for r in (0, 1):
        W, b = second([1 - r])
        pick[room == r] = np.array(THREE)[(x[j[room == r]] @ W.T + b).argmax(1)]
    empty = np.nonzero(own["kind"] == 2)[0]
    g = y != NONE
    for layer in ("CNN", "SVM"):
        q, lead = np.zeros(len(i), int), np.zeros(len(i))
        for r in (0, 1):
            W, b = first(layer, [1 - r])
            s = f[i[room == r]] @ W.T + b
            q[room == r] = s.argmax(1)
            for c in THREE:
                lead[(room == r) & (q == c)] = (s[:, [c]] - s[:, [k for k in THREE if k != c]]).min(1)[q[room == r] == c]
            if r == 0:
                e = np.where(own["found"][empty], (f[empty] @ W.T + b).argmax(1), NONE)
        q[~found] = NONE
        always, unsure = np.where(np.isin(q, THREE), pick, q), np.where(np.isin(q, THREE) & (lead < LOOK_BELOW[layer]), pick, q)
        for name, z in ((f"{layer} alone", q), (f"{layer} + second look when unsure (as in the firmware)", unsure),
                        (f"{layer} + second look always (version 1.0)", always)):
            print(f"\n{name}: right {(z == y)[g].sum()}/{g.sum()} = {(z == y)[g].mean():.1%}, wrong gesture "
                  f"{((z != y) & (z != NONE))[g].mean():.1%}")
            for r in (0, 1):
                k = g & (room == r)
                print(f"  {ROOMS[r]:12s} {(z == y)[k].sum()}/{k.sum()} = {(z == y)[k].mean():.1%} | " + "  ".join(
                    f"{LABELS[c]} {(z == c)[k & (y == c)].mean():.0%}" for c in range(len(LABELS)) if c != NONE))
        print(f"  false gestures: {(q[~g] != NONE).sum()}/{(~g).sum()} none crops, {(e != NONE).sum()}/{len(e)} whole photos without a hand")
    if a.write:
        from train import header
        header(ROOT / "firmware/gesture_cam/decision_weights.h", *first("CNN", [0, 1]), *first("SVM", [0, 1]),
               look=(THREE, *second([0, 1])))
        print("\nwrote firmware/gesture_cam/decision_weights.h, trained on both rooms")


if __name__ == "__main__":
    main()
