"""
test_espressif.py - how well Espressif's own gesture model does on our photos. No training, nothing leaves the PC.

    python tools/test_espressif.py --tight D:/img --frames D:/img/source --frames-mirrored
    python tools/test_espressif.py ... --limit 40         # quick try: at most 40 photos per class and room
    python tools/test_espressif.py ... --ours data/tight.npz data/frames.npz

The model never saw our rooms, so every photo is a fair test. Folders as in prepare_crops.py: --tight holds hand
crops (train|test/<class>), --frames holds full camera frames (train_val_<class>) that go through the hand detector.
It knows like, dislike and five/four (counted as stop). It has no left/right pointing: those photos only show how
often it takes them for another gesture.
--ours: our CNN on a room left out of its training, from  python train.py --holdout tight --save data/tight.npz
(or frames). Those files are the fair comparison; the shipped CNN was trained on these photos.
"""
import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
LABELS = ["dislike", "indexleft", "indexright", "like", "none", "stop"]
NONE = LABELS.index("none")
KNOWN = ["like", "dislike", "stop"]
NAMES = ["one", "two", "three", "four", "five", "like", "ok", "no_gesture", "call", "dislike", "no_hand"]
TO_OURS = np.array([LABELS.index({"four": "stop", "five": "stop"}.get(n, n)) if n in ("four", "five", "like", "dislike")
                    else NONE for n in NAMES])
MEAN, STD = np.array([123.675, 116.28, 103.53]), np.array([58.395, 57.12, 57.375])     # as in Espressif's component
MARGINS = (1.0, 1.1, 1.25)       # crop size relative to the hand box; Espressif uses the box itself
TIGHT_MARGIN = 1.25              # our hand crops already contain this much around the hand
NO_HAND = -1
_models = {}


def nearest(im, x0, y0, w, h, size=128):
    """resize as esp-dl does; outside the image is black"""
    xs, ys = x0 + (np.arange(size) * (w / size)).astype(int), y0 + (np.arange(size) * (h / size)).astype(int)
    inside = ((ys >= 0) & (ys < im.shape[0]))[:, None] & ((xs >= 0) & (xs < im.shape[1]))[None]
    out = im[ys.clip(0, im.shape[0] - 1)][:, xs.clip(0, im.shape[1] - 1)].copy()
    out[~inside] = 0
    return out


def crop(im, box, margin):
    w, h = (box[2] - box[0]) * margin, (box[3] - box[1]) * margin
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    return nearest(im, round(cx - w / 2), round(cy - h / 2), max(round(w), 1), max(round(h), 1))


def work(job):
    """-> for each photo (true class, room, raw Espressif class per margin, its probability per margin)"""
    import torch
    from espdl_sim import EspdlModel
    from pipeline import Pipeline, imread_rgb, to_camera
    files, mirrored = job
    torch.set_num_threads(1)
    if not _models:
        p = Pipeline.__new__(Pipeline)
        p.det = EspdlModel(ROOT / "models/espdet_pico_224_224_hand.espdl")
        _models.update(det=p, cls=EspdlModel(ROOT / "models/mobilenetv2_0_5_128_128_gesture.espdl"))
    out = []
    for path, y, room in files:
        im = imread_rgb(path)
        if room == 0:
            h, w = im.shape[:2]
            k = 160 / max(h, w)
            if k < 1:            # about the size a hand has in a camera frame
                im = cv2.resize(im, (round(w * k), round(h * k)), interpolation=cv2.INTER_AREA)
                h, w = im.shape[:2]
            a, b = w * (1 - 1 / TIGHT_MARGIN) / 2, h * (1 - 1 / TIGHT_MARGIN) / 2
            box = [a, b, w - a, h - b]
        else:
            im = to_camera(im[:, ::-1] if mirrored else im)
            box, _ = _models["det"].detect(im)
        if box is None:
            out.append((y, room, [NO_HAND] * len(MARGINS), [0.0] * len(MARGINS)))
            continue
        x = np.stack([(crop(im, box, m) - MEAN) / STD for m in MARGINS]).transpose(0, 3, 1, 2)
        z = next(iter(_models["cls"].run(torch.from_numpy(x)).values())).numpy()
        q = np.exp(z - z.max(1, keepdims=True))
        q /= q.sum(1, keepdims=True)
        out.append((y, room, q.argmax(1).tolist(), q.max(1).tolist()))
    return out


def photos(a):
    rng = np.random.default_rng(0)
    rows = []
    for y, c in enumerate(LABELS):
        rooms = ([p for s in ("train", "test") for p in (Path(a.tight) / s / c).glob("*.jpg")] if a.tight else [],
                 list((Path(a.frames) / f"train_val_{c}").glob("*.jpg")) if a.frames else [])
        for room, fs in enumerate(rooms):
            fs = sorted(map(str, fs))
            if a.limit and len(fs) > a.limit:
                fs = [fs[i] for i in sorted(rng.choice(len(fs), a.limit, replace=False))]
            rows += [(f, y, room) for f in fs]
    return rows


def pct(n, d):
    return f"{n / d:4.0%} ({n}/{d})" if d else "-"


def summary(name, y, pred, found):
    """pred: our class numbers. right / no answer / wrong over the three gestures both models know"""
    k = np.isin(y, [LABELS.index(c) for c in KNOWN])
    g, right = k.sum(), (k & (pred == y)).sum()
    wrong = (k & (pred != y) & (pred != NONE)).sum()
    others = {t: pct(((y == i) & (pred != NONE)).sum(), (y == i).sum()) for t, i in
              (("none", NONE), ("indexleft", 1), ("indexright", 2))}
    print(f"  {name:30s} right {pct(right, g):16s} no answer {pct(g - right - wrong, g):16s} wrong {pct(wrong, g):14s}"
          f" of answers right {pct(right, right + wrong)}")
    if (k & ~found).any():
        print(f"  {'':30s} only where the detector found a hand: right {pct(right, (k & found).sum())}")
    print(f"  {'':30s} by gesture: " + ", ".join(
        f"{c} {pct(((y == i) & (pred == y)).sum(), (y == i).sum())}" for c, i in ((c, LABELS.index(c)) for c in KNOWN)))
    return others


def ours(path):
    """our CNN as the board decides, on a room it was not trained on"""
    from evaluate import CNN_MIN_PROB
    d = np.load(path)
    s = d["ft"] @ d["wc"].T + d["bc"]
    p = np.exp(s - s.max(1, keepdims=True))
    q = s.argmax(1)
    q[1 / p.sum(1) < CNN_MIN_PROB] = NONE
    summary(f"our CNN, {Path(path).name}", d["yt"], q, np.ones(len(q), bool))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tight")
    ap.add_argument("--frames")
    ap.add_argument("--frames-mirrored", action="store_true")
    ap.add_argument("--ours", nargs="+", default=[], metavar="NPZ")
    ap.add_argument("--limit", type=int, default=0, help="photos per class and room, 0 = all")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    files = photos(a)
    if not files:
        sys.exit("no images found: check --tight / --frames")
    np.random.default_rng(1).shuffle(files)
    files = [(f, int(y), int(r)) for f, y, r in files]
    print(f"{len(files)} photos ...", flush=True)
    parts = [(files[i:i + 25], a.frames_mirrored) for i in range(0, len(files), 25)]
    rows = []
    with ProcessPoolExecutor(a.workers) as ex:
        for i, r in enumerate(ex.map(work, parts), 1):
            rows += r
            print(f"\r{len(rows)}/{len(files)}", end="", file=sys.stderr, flush=True)
    print(file=sys.stderr)
    y, room = np.array([r[0] for r in rows]), np.array([r[1] for r in rows])
    raw, prob = np.array([r[2] for r in rows]), np.array([r[3] for r in rows])
    for k, title in enumerate(("Hand crops (--tight), no detector involved", "Full frames (--frames), detector + classifier")):
        s = room == k
        if not s.any():
            continue
        print(f"\n=== {title} ===")
        yk, found = y[s], raw[s][:, 0] != NO_HAND
        if k:
            hands = yk != NONE
            print(f"  hand found in {pct((found & hands).sum(), hands.sum())} of gesture photos")
        for j, m in enumerate(MARGINS):
            for cut in (0.0, 0.6) if j == 0 else (0.0,):
                r, p = raw[s][:, j], prob[s][:, j]
                pred = np.where((r == NO_HAND) | (p < cut), NONE, TO_OURS[r])
                o = summary(f"crop x{m}" + (f", sure >= {cut}" if cut else ""), yk, pred, found)
                if j == 0:
                    print(f"  {'':30s} false like/dislike/stop on: " + ", ".join(f"{t} {v}" for t, v in o.items()))
        print("\n  What it calls each class (crop x1.0):")
        print("  " + " " * 11 + "".join(f"{n:>11s}" for n in [*NAMES, "not found"]))
        for i, c in enumerate(LABELS):
            v = raw[s][yk == i, 0]
            if len(v):
                print(f"  {c:11s}" + "".join(f"{(v == n).sum() or '.':>11}" for n in [*range(len(NAMES)), NO_HAND]))
    if a.ours:
        print("\n=== For comparison: our CNN in a room left out of training (hand already found) ===")
        for path in a.ours:
            ours(path)


if __name__ == "__main__":
    main()
