"""
prepare_crops.py - build the CNN's training crops with the SAME detector and crop code the board runs.

    python prepare_crops.py --tight D:/img --frames D:/img/source --frames-mirrored

--tight   folder with train/<class> and test/<class>: images already cropped around the hand (x1.25)
--frames  folder with train_val_<class>: full camera frames; the hand is found with the detector
--frames-mirrored  frames were recorded mirrored (selfie view): flip them back

Label convention: image as an un-mirrored camera sees it, "indexleft" = the person's own left.
Output: data/crops.npz. Each crop is a 176x176 canvas covering 1.625x the detector box, so training can
shift and zoom with real background around the hand.
"""
import argparse
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent / "tools"))
LABELS = ["dislike", "indexleft", "indexright", "like", "none", "stop"]
CANVAS, CANVAS_SCALE = 176, 1.625
DET = str(Path(__file__).parent / "models/espdet_pico_224_224_hand.espdl")
_det = None


def cut(im, cx, cy, side):
    side = max(int(side), 16)
    x0, y0 = int(cx - side / 2), int(cy - side / 2)
    big = cv2.copyMakeBorder(im, side, side, side, side, cv2.BORDER_CONSTANT)
    return cv2.resize(big[y0 + side:y0 + 2 * side, x0 + side:x0 + 2 * side], (CANVAS, CANVAS),
                      interpolation=cv2.INTER_AREA)


def do_tight(job):
    from pipeline import imread_rgb
    path, y, block = job
    im = imread_rgb(path)
    s = int(CANVAS * 1.25 / CANVAS_SCALE)
    b = (CANVAS - s) // 2
    im = cv2.resize(im, (s, s), interpolation=cv2.INTER_AREA)
    im = cv2.copyMakeBorder(im, b, CANVAS - s - b, b, CANVAS - s - b, cv2.BORDER_REFLECT_101)
    return [(im, y, block, 0, path)]


def do_frame(job):
    import torch
    from espdl_sim import EspdlModel
    from pipeline import Pipeline, imread_rgb, to_camera
    global _det
    torch.set_num_threads(1)
    if _det is None:
        _det = Pipeline.__new__(Pipeline)
        _det.det = EspdlModel(DET)
    path, y, block, mirrored = job
    im = imread_rgb(path)
    cam = to_camera(im[:, ::-1] if mirrored else im)
    box, _ = _det.detect(cam)
    if box is None:
        return []
    cx, cy, side = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2, max(box[2] - box[0], box[3] - box[1])
    out = [(cut(cam, cx, cy, side * CANVAS_SCALE), y, block, 1, path)]
    # 'none' from the same frame: faces, clothes, background, never overlapping the hand
    rng = np.random.default_rng(sum(map(ord, Path(path).name)))
    for _ in range(40):
        s = rng.uniform(40, 170)
        x, z = rng.uniform(s / 2, 320 - s / 2), rng.uniform(s / 2, 240 - s / 2)
        ix = min(x + s / 2, box[2]) - max(x - s / 2, box[0])
        iy = min(z + s / 2, box[3]) - max(z - s / 2, box[1])
        if ix <= 0 or iy <= 0:
            out.append((cut(cam, x, z, s), LABELS.index("none"), block, 1, path))
            if len(out) == 3:
                break
    return out


def blocks(files, n=5):
    """5 consecutive recording blocks, so near-identical neighbouring frames never straddle train/test"""
    files = sorted(files, key=lambda p: (re.findall(r"\d{13}", p.name) or [p.name])[0])
    return [(str(p), i * n // len(files)) for i, p in enumerate(files)]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tight")
    ap.add_argument("--frames")
    ap.add_argument("--frames-mirrored", action="store_true")
    ap.add_argument("--out", default="data/crops.npz")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    tight, frames = [], []
    for y, c in enumerate(LABELS):
        if a.tight:
            fs = [p for s in ("train", "test") for p in (Path(a.tight) / s / c).glob("*.jpg")]
            for kind in ("cam_", "none_"):
                tight += [(p, y, b) for p, b in blocks([f for f in fs if f.name.startswith(kind)])]
        d = Path(a.frames or "") / f"train_val_{c}"
        if a.frames and d.is_dir():
            frames += [(p, y, b, a.frames_mirrored) for p, b in blocks(list(d.glob("*.jpg")))]
    rows = []
    with ProcessPoolExecutor(a.workers) as ex:
        for fn, jobs in ((do_tight, tight), (do_frame, frames)):
            for r in ex.map(fn, jobs, chunksize=16):
                rows += r
    x, y, block, src, path = zip(*rows)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out, x=np.stack(x), y=np.array(y), block=np.array(block), src=np.array(src), path=np.array(path))
    for s, name in enumerate(("tight", "frames")):
        print(name, {c: int(((np.array(y) == i) & (np.array(src) == s)).sum()) for i, c in enumerate(LABELS)})
