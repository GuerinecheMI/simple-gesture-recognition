"""
hagrid_wide.py - wide training crops of other people, cut the way the board cuts them.

    python tools/hagrid_wide.py hagrid-sample-30k-384p.zip        # -> data/hagrid_wide.npz (slow: 20 to 40 minutes)

Each public photo becomes a 320x240 camera frame and goes through the hand detector. The detector often leaves the
pointing finger outside its box, so the network has to learn from the detector's boxes, not from perfect ones, and
needs a wide crop to see the finger. Pointing: photos of a raised index finger, turned on their side as a whole.
See hagrid_crops.py for the photos and their licence. The classes are the same.
"""
import argparse
import json
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
from hagrid_crops import DIRECT, OTHER
from prepare_crops import CANVAS, LABELS

NONE = LABELS.index("none")
WIDE_CANVAS = 2.6        # canvas side relative to the longest side of the hand box
_s = {}


def turned(im, boxes, angle):
    """the whole photo turned counter-clockwise, nothing cut off, and the boxes around the turned boxes"""
    h, w = im.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1)
    c, s = abs(m[0, 0]), abs(m[0, 1])
    W, H = int(w * c + h * s), int(w * s + h * c)
    m[:, 2] += (W - w) / 2, (H - h) / 2
    out = []
    for b in boxes:
        p = np.array([[b[0], b[1]], [b[2], b[1]], [b[0], b[3]], [b[2], b[3]]]) @ m[:, :2].T + m[:, 2]
        lo, hi = p.min(0), p.max(0)
        shrink = (1 - 0.1 * (2 * c * s)) if angle else 1
        mid, half = (lo + hi) / 2, (hi - lo) / 2 * shrink
        out.append([*(mid - half), *(mid + half)])
    return cv2.warpAffine(im, m, (W, H), borderMode=cv2.BORDER_REFLECT_101), out


def cut_wide(cam, box):
    cx, cy, side = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2, max(box[2] - box[0], box[3] - box[1], 8) * WIDE_CANVAS
    m = np.array([[side / CANVAS, 0, cx - side / 2], [0, side / CANVAS, cy - side / 2]])
    return cv2.warpAffine(cam, m, (CANVAS, CANVAS), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)      # black outside, as on the board


def work(job):
    """-> (canvas, class, person, box came from the detector)"""
    import torch
    from espdl_sim import EspdlModel
    from pipeline import Pipeline, to_camera
    torch.set_num_threads(1)
    zpath, items = job
    if not _s:
        _s["zip"] = zipfile.ZipFile(zpath)
        _s["det"] = Pipeline.__new__(Pipeline)
        _s["det"].det = EspdlModel(ROOT / "models/espdet_pico_224_224_hand.espdl")
    out = []
    for i, name, bboxes, labels, user, folder in items:
        rng = np.random.default_rng(i)
        im = cv2.cvtColor(cv2.imdecode(np.frombuffer(_s["zip"].read(name), np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        h, w = im.shape[:2]
        boxes = [[x * w, y * h, (x + bw) * w, (y + bh) * h] for x, y, bw, bh in bboxes]
        if folder not in labels:
            continue
        main = labels.index(folder)
        y = LABELS.index(DIRECT[folder]) if folder in DIRECT else NONE
        angle = rng.uniform(-12, 12)
        if folder == "one" and rng.random() < 0.85:
            angle, y = rng.uniform(65, 112), LABELS.index("indexright")       # points to the left of the picture
        elif folder not in ("like", "dislike", "one") and rng.random() < 0.3:
            angle, y = rng.uniform(65, 112), NONE                             # any other hand on its side is no pointing
        im, boxes = turned(im, boxes, angle)
        if rng.random() < 0.5:                                                # both hands, both directions
            im, boxes = im[:, ::-1], [[im.shape[1] - b[2], b[1], im.shape[1] - b[0], b[3]] for b in boxes]
            y = {1: 2, 2: 1}.get(y, y)
        h, w = im.shape[:2]
        b = boxes[main]
        fh = min(h, w * 0.75, max(b[2] - b[0], b[3] - b[1]) * rng.uniform(1.6, 4.5))
        fw = fh * 4 / 3
        x0 = int(np.clip((b[0] + b[2]) / 2 - fw * rng.uniform(0.3, 0.7), 0, w - fw))
        y0 = int(np.clip((b[1] + b[3]) / 2 - fh * rng.uniform(0.3, 0.7), 0, h - fh))
        k = 320 / fw
        cam = to_camera(im[y0:y0 + int(fh), x0:x0 + int(fw)])
        t = [(b[0] - x0) * k, (b[1] - y0) * k, (b[2] - x0) * k, (b[3] - y0) * k]
        box, _ = _s["det"].detect(cam)
        found = box is not None
        if found:
            cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
            if not (t[0] <= cx <= t[2] and t[1] <= cy <= t[3]):               # a face, the other hand, ...
                other = any((q[0] - x0) * k <= cx <= (q[2] - x0) * k and (q[1] - y0) * k <= cy <= (q[3] - y0) * k
                            and labels[n] not in ("no_gesture",) for n, q in enumerate(boxes) if n != main)
                if other:
                    continue
                y = NONE
        else:                                                                 # missed: the true box, badly placed
            s = np.array([t[2] - t[0], t[3] - t[1]]) * rng.uniform(0.6, 1.1)
            c = np.array([(t[0] + t[2]) / 2, (t[1] + t[3]) / 2]) + rng.uniform(-0.15, 0.15, 2) * s
            box = [*(c - s / 2), *(c + s / 2)]
        out.append((cut_wide(cam, box), y, user, found))
        if rng.random() < 0.15:
            s = rng.uniform(40, 150)
            x, z = rng.uniform(0, 320 - s), rng.uniform(0, 240 - s)
            if min(x + s, t[2]) <= max(x, t[0]) or min(z + s, t[3]) <= max(z, t[1]):
                out.append((cut_wide(cam, [x, z, x + s, z + s]), NONE, user, False))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("zip")
    ap.add_argument("--out", default=str(ROOT / "data/hagrid_wide.npz"))
    ap.add_argument("--per-class", type=int, default=1700)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    z, rng, items = zipfile.ZipFile(a.zip), np.random.default_rng(0), []
    images = {Path(n).stem: n for n in z.namelist() if n.endswith(".jpg")}
    share = {"stop": 0.6, "palm": 0.6, "one": 2}                               # one: every photo, twice
    for folder in [*DIRECT, "one", *OTHER]:
        ann = json.loads(z.read(next(n for n in z.namelist() if n.endswith(f"/{folder}.json"))))
        ids = sorted(k for k in ann if k in images)
        n = int(a.per_class * share.get(folder, 1)) if folder not in OTHER else a.per_class // 5
        pick = np.concatenate([rng.permutation(ids) for _ in range(n // len(ids) + 1)])[:n]
        items += [(images[k], ann[k]["bboxes"], ann[k]["labels"], ann[k]["user_id"], folder) for k in pick]
    items = [(i, *t) for i, t in enumerate(items)]
    n, rows = max(len(items) // 30, 1), []
    print(f"{len(items)} photos through the detector ...", flush=True)
    with ProcessPoolExecutor(a.workers) as ex:
        for k, r in enumerate(ex.map(work, [(a.zip, items[i::n]) for i in range(n)]), 1):
            rows += r
            if k % (n // 10 + 1) == 0:
                print(f"  {k * 100 // n}%", flush=True)
    y = np.array([r[1] for r in rows])
    Path(a.out).parent.mkdir(exist_ok=True)
    np.savez(a.out, x=np.stack([r[0] for r in rows]), y=y, person=np.array([r[2] for r in rows]), found=np.array([r[3] for r in rows]))
    print(f"{len(y)} crops, {np.mean([r[3] for r in rows]):.0%} with the detector's own box:", {c: int((y == i).sum()) for i, c in enumerate(LABELS)})


if __name__ == "__main__":
    main()
