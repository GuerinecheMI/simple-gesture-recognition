"""
adapt_layers.py - let the two decision layers (CNN and SVM, trained separately) also learn from our own photos.

    python tools/adapt_layers.py --tight <img> --frames <img>/source --frames-mirrored           # test only
    python tools/adapt_layers.py ... --write 1.0 0.3      # train on everything, write decision_weights.h

The network that looks at the picture stays as it is. Every number is for a room the layers were NOT trained on.
models/people_features.npz: what that network sees in thousands of other people (train.py --people ... --save).
data/own_features.npz keeps the same for our photos (numbers, no photos) between runs.
"""
import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
from train_on_espressif import fit

FLIP = np.array([0, 2, 1, 3, 4, 5])
CROPS, FRAMES, EMPTY = range(3)
VARIANTS = 6
_p = {}


def varied(canvas, rng, mirror):
    """96x96 out of the 176x176 canvas of prepare_crops.py, slightly moved, scaled and with other light"""
    from pipeline import CLS_SIZE, CROP_SCALE
    from prepare_crops import CANVAS, CANVAS_SCALE
    s = CANVAS * CROP_SCALE / CANVAS_SCALE * rng.uniform(0.75, 1.1)
    c = CANVAS / 2 + rng.uniform(-0.08, 0.08, 2) * s
    k = s / CLS_SIZE
    a = np.deg2rad(rng.uniform(-12, 12))
    r = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) @ np.diag([-k if mirror else k, k])
    m = np.hstack([r, (c - r @ [47.5, 47.5])[:, None]])
    im = cv2.warpAffine(canvas, m, (CLS_SIZE, CLS_SIZE), flags=cv2.INTER_AREA | cv2.WARP_INVERSE_MAP)
    return ((im / 255.0) ** np.exp(rng.uniform(-0.4, 0.4)) * 255).round().astype(np.uint8)


def work(job):
    """-> (kind, class, is a changed copy, hand found, int8 features)"""
    import torch
    from evaluate import weights
    from pipeline import CLS_SIZE, CROP_SCALE, Pipeline, imread_rgb, square_crop, to_camera
    from prepare_crops import CANVAS, CANVAS_SCALE, cut, do_tight
    torch.set_num_threads(1)
    if not _p:
        _p["p"] = Pipeline(ROOT / "models/espdet_pico_224_224_hand.espdl", ROOT / "models/gesture_cnn.espdl", weights()[0])
    p, out = _p["p"], []
    scale = 2.0 ** -p.cls.exp["features"]
    feat = lambda c: np.round(p.features(c) * scale).astype(np.int8)
    for n, kind, path, y, mirrored in job:
        rng = np.random.default_rng(n)
        if kind == CROPS:
            canvas = do_tight((path, y, 0))[0][0]
            s = round(CANVAS * CROP_SCALE / CANVAS_SCALE)
            o = (CANVAS - s) // 2
            c = cv2.resize(canvas[o:o + s, o:o + s], (CLS_SIZE, CLS_SIZE), interpolation=cv2.INTER_AREA)
        else:
            im = imread_rgb(path)
            cam = to_camera(im[:, ::-1] if mirrored else im)
            box, _ = p.detect(cam)
            if box is None:
                out.append((kind, y, False, False, np.zeros(128, np.int8)))
                continue
            c = square_crop(cam, box)
            canvas = cut(cam, (box[0] + box[2]) / 2, (box[1] + box[3]) / 2,
                         max(box[2] - box[0], box[3] - box[1]) * CANVAS_SCALE)
        out.append((kind, y, False, True, feat(c)))
        if kind != EMPTY:
            out += [(kind, FLIP[y] if v % 2 else y, True, True, feat(varied(canvas, rng, v % 2 == 1))) for v in range(VARIANTS)]
    return out


def table(name, s, d, room, margins, labels):
    none = labels.index("none")
    names = [c for c in labels if c != "none"]
    ok = ~d["copy"]
    print(f"\n=== {name} ===\n  none +   ALL right  wrong  none | hand crops ({' '.join(names)}) | full frames, start to finish"
          " | FALSE: none crops, whole photos without a hand")
    for extra in margins:
        t = s.copy()
        t[:, none] += extra
        q = np.where(d["found"], t.argmax(1), none)
        y, part = d["y"], []
        g = ok & (y != none) & np.isin(d["kind"], room)
        for k in room:
            z = g & (d["kind"] == k)
            part.append(f"{(q == y)[z].mean():4.0%} (" + " ".join(f"{(q == y)[z & (y == labels.index(c))].mean():.0%}"
                                                                 for c in names if (z & (y == labels.index(c))).any()) + ")")
        f = [f"{(q[z] != none).sum()}/{z.sum()}" for z in (ok & (y == none) & (d["kind"] == k) for k in (CROPS, EMPTY)) if z.any()]
        print(f"  {extra:+5.1f} {(q == y)[g].sum():5d}/{g.sum()} = {(q == y)[g].mean():.1%} {((q != y) & (q != none))[g].mean():5.1%}"
              f" {(q == none)[g].mean():5.1%} | " + " | ".join(part) + " | " + ", ".join(f))


def main():
    from evaluate import weights
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tight")
    ap.add_argument("--frames")
    ap.add_argument("--frames-mirrored", action="store_true")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--data", default=str(ROOT / "data/own_features.npz"))
    ap.add_argument("--write", nargs=2, type=float, metavar=("CNN", "SVM"),
                    help='train on everything and write the firmware weights; the numbers are added to the "none" scores')
    a = ap.parse_args()
    labels, dec = weights()
    none, cache = labels.index("none"), Path(a.data)
    if cache.exists():
        print(f"reusing {cache}")
        d = dict(np.load(cache))
    else:
        jobs = []
        for y, c in enumerate(labels):
            if a.tight:
                fs = [str(p) for s in ("train", "test") for p in sorted((Path(a.tight) / s / c).glob("*.jpg"))]
                jobs += [(CROPS, f, y, False) for f in fs] + ([(EMPTY, f, y, False) for f in fs] if y == none else [])
            if a.frames:
                jobs += [(FRAMES, str(f), y, a.frames_mirrored) for f in sorted((Path(a.frames) / f"train_val_{c}").glob("*.jpg"))]
        if not jobs:
            sys.exit("no images found: check --tight / --frames")
        jobs = [(n, *j) for n, j in enumerate(jobs)]
        print(f"{len(jobs)} photos ...", flush=True)
        with ProcessPoolExecutor(a.workers) as ex:
            rows = sum(ex.map(work, [jobs[i::60] for i in range(60)]), [])
        d = {n: np.array([r[k] for r in rows]) for k, n in enumerate(("kind", "y", "copy", "found", "f"))}
        cache.parent.mkdir(exist_ok=True)
        np.savez_compressed(cache, **d)
    people = np.load(ROOT / "models/people_features.npz")
    f, pf = d["f"].astype(np.float32) / 64, people["f"].astype(np.float32) / 64      # exponent -6
    from espdl_sim import EspdlModel
    assert EspdlModel(ROOT / "models/gesture_cnn.espdl").exp["features"] == -6, "feature scale changed"

    def train(layer, rows, share=0.5):
        """share: how much our own photos count against the other people"""
        x, y = [pf], [people["y"]]
        w = [np.full(len(pf), (1 - share) / len(pf))]
        if rows.any():
            x.append(f[rows]), y.append(d["y"][rows]), w.append(np.full(rows.sum(), share / rows.sum()))
        return fit(np.concatenate(x), np.concatenate(y), layer, 1e-5, 100, np.concatenate(w))

    own = d["found"] & np.isin(d["kind"], (CROPS, FRAMES))
    if a.write:
        from train import header
        out = []
        for layer, extra in zip(("CNN", "SVM"), a.write):
            W, b = train(layer, own)
            b = b.copy()
            b[none] += extra
            out += [W, b]
        header(ROOT / "firmware/gesture_cam/decision_weights.h", *out)
        print("wrote decision_weights.h")
        return
    margins = dict(CNN=(-3, -2, -1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2), SVM=(-0.8, -0.6, -0.4, -0.2, 0, 0.2, 0.4, 0.6))
    for layer in ("CNN", "SVM"):
        W, b = dec[layer]
        table(f"{layer} as compiled: other people only", f @ W.T + b, d, (CROPS, FRAMES), margins[layer], labels)
        s = np.zeros((len(f), len(labels)))
        for room in (CROPS, FRAMES):                       # scored by the layer that never saw this room
            W, b = train(layer, own & (d["kind"] != room))
            z = d["kind"] == room
            s[z] = f[z] @ W.T + b
            if room == CROPS:                              # the photos without a hand come from the hand crop set
                z = d["kind"] == EMPTY
                s[z] = f[z] @ W.T + b
        table(f"{layer}: other people + our OTHER room", s, d, (CROPS, FRAMES), margins[layer], labels)
        q = np.where(d["found"], s.argmax(1), none)
        g = ~d["copy"] & np.isin(d["kind"], (CROPS, FRAMES))
        print("  what it says (rows: truth) at +0.0:", " ".join(labels))
        for c in range(len(labels)):
            print(f"  {labels[c]:11s}", np.bincount(q[g & (d["y"] == c)], minlength=len(labels)).tolist())


if __name__ == "__main__":
    main()
