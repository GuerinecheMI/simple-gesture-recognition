"""
new_room_test.py - the model and weights compiled into the firmware, on photos it was not trained on.

    python tools/new_room_test.py --tight <img> --frames <img>/source --frames-mirrored

Uses the integer arithmetic of the board. Only prints counts. --tight: hand crops (train|test/<class>), --frames: full
camera frames (train_val_<class>). Photos of "none" also go through the whole pipeline as if the camera had taken them.
"More careful" adds to the "none" score, "twice" averages the crop with its mirror image.
"""
import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
FLIP = [0, 2, 1, 3, 4, 5]
CROPS, FRAMES, EMPTY = range(3)
_p = {}


def work(job):
    """-> (kind, class, hand found, features, features of the mirrored crop)"""
    import torch
    from evaluate import weights
    from pipeline import CLS_SIZE, CROP_SCALE, Pipeline, imread_rgb, square_crop, to_camera
    from prepare_crops import CANVAS, CANVAS_SCALE, do_tight
    torch.set_num_threads(1)
    if not _p:
        _p["p"] = Pipeline(ROOT / "models/espdet_pico_224_224_hand.espdl", ROOT / "models/gesture_cnn.espdl", weights()[0])
    p, out = _p["p"], []
    for kind, path, y, mirrored in job:
        if kind == CROPS:                       # same surroundings as in training: the photo ends at 1.25 x the hand
            c = do_tight((path, y, 0))[0][0]
            s = round(CANVAS * CROP_SCALE / CANVAS_SCALE)
            o = (CANVAS - s) // 2
            c = cv2.resize(c[o:o + s, o:o + s], (CLS_SIZE, CLS_SIZE), interpolation=cv2.INTER_AREA)
        else:
            im = imread_rgb(path)
            cam = to_camera(im[:, ::-1] if mirrored else im)
            box, _ = p.detect(cam)
            if box is None:
                out.append((kind, y, False, np.zeros(128), np.zeros(128)))
                continue
            c = square_crop(cam, box)
        out.append((kind, y, True, p.features(c), p.features(c[:, ::-1])))
    return out


def main():
    from evaluate import weights
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tight")
    ap.add_argument("--frames")
    ap.add_argument("--frames-mirrored", action="store_true")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    labels, dec = weights()
    none, jobs = labels.index("none"), []
    for y, c in enumerate(labels):
        if a.tight:
            fs = [str(p) for s in ("train", "test") for p in sorted((Path(a.tight) / s / c).glob("*.jpg"))]
            jobs += [(CROPS, f, y, False) for f in fs] + ([(EMPTY, f, y, False) for f in fs] if y == none else [])
        if a.frames:
            jobs += [(FRAMES, str(f), y, a.frames_mirrored) for f in sorted((Path(a.frames) / f"train_val_{c}").glob("*.jpg"))]
    if not jobs:
        sys.exit("no images found: check --tight / --frames")
    print(f"{len(jobs)} photos ...", flush=True)
    with ProcessPoolExecutor(a.workers) as ex:
        rows = sum(ex.map(work, [jobs[i::60] for i in range(60)]), [])
    kind, y, found = (np.array([r[k] for r in rows]) for k in range(3))
    f, m = np.stack([r[3] for r in rows]), np.stack([r[4] for r in rows])
    g = y != none
    if (kind == FRAMES).any():
        k = (kind == FRAMES) & g
        print(f"full frames: hand found in {found[k].sum()}/{k.sum()}")
    print(f"photos without a hand: detector sees one in {found[kind == EMPTY].sum()}/{(kind == EMPTY).sum()}")
    names = [c for c in labels if c != "none"]
    for layer in ("CNN", "SVM"):
        W, b = dec[layer]
        for twice in (False, True):
            s = f @ W.T + b
            if twice:
                s = (s + (m @ W.T + b)[:, FLIP]) / 2
            print(f"\n=== {layer}{', looking twice' if twice else ''} ===\n  more careful by   ALL right  wrong  none | hand crops: right ("
                  + " ".join(names) + ") | full frames, start to finish | FALSE: none crops, whole photos without a hand")
            for extra in ((-1, -0.5, 0, 0.5, 1, 2) if layer == "CNN" else (-0.4, -0.2, 0, 0.2, 0.4, 0.8)):
                t = s.copy()
                t[:, none] += extra
                q = np.where(found, t.argmax(1), none)
                part = []
                for k in (CROPS, FRAMES):
                    z = (kind == k) & g
                    if z.any():
                        part.append(f"{(q == y)[z].mean():4.0%} (" + " ".join(
                            f"{(q == y)[z & (y == labels.index(c))].mean():.0%}" for c in names if (z & (y == labels.index(c))).any()) + ")")
                fa = [f"{(q[z] != none).sum()}/{z.sum()}" for z in ((kind == CROPS) & ~g, (kind == EMPTY)) if z.any()]
                print(f"  {extra:+14.1f} {(q == y)[g].sum():5d}/{g.sum()} = {(q == y)[g].mean():.1%} {((q != y) & (q != none))[g].mean():5.1%}"
                      f" {(q == none)[g].mean():5.1%} | " + " | ".join(part) + " | " + ", ".join(fa)
                      + ("   <- as compiled" if extra == 0 else ""))


if __name__ == "__main__":
    main()
