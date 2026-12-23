"""
hagrid_crops.py - training crops of thousands of people for train.py, from a public set.

    python tools/hagrid_crops.py hagrid-sample-30k-384p.zip        # -> data/hagrid.npz, used by train.py --extra

The zip (1 GB, CC BY-SA 4.0, a sample of HaGRID, https://github.com/hukenovs/hagrid) is on
https://huggingface.co/datasets/cj-mills/hagrid-sample-30k-384p
Same classes as ours, nothing added. HaGRID has no left/right pointing: its raised index finger ("one") is turned
on its side for that. Idle hands, other hand signs (upright and on their side) and background count as "none".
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
from prepare_crops import CANVAS, CANVAS_SCALE, LABELS

NONE = LABELS.index("none")
DIRECT = {"like": "like", "dislike": "dislike", "stop": "stop", "palm": "stop"}
OTHER = ["call", "fist", "mute", "ok", "peace", "peace_inverted", "rock", "three", "three2", "two_up"]
_zip = {}


def canvas(im, box, angle=0.0):
    """square around the box as in prepare_crops.py, optionally turned (degrees, counter-clockwise) about its centre"""
    a = np.deg2rad(angle)
    w, h = box[2] - box[0], box[3] - box[1]
    if angle:        # box of the turned hand; a hand does not fill the corners, so slightly smaller than exact
        w, h = 0.9 * (abs(w * np.cos(a)) + abs(h * np.sin(a))), 0.9 * (abs(w * np.sin(a)) + abs(h * np.cos(a)))
    k = max(w, h) * CANVAS_SCALE / CANVAS
    c = np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2])
    r = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) * k
    m = np.hstack([r, (c - r @ np.full(2, (CANVAS - 1) / 2))[:, None]])
    return cv2.warpAffine(im, m, (CANVAS, CANVAS), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)


def work(job):
    zpath, items = job
    z, out = _zip.setdefault(zpath, zipfile.ZipFile(zpath)), []
    for i, name, bboxes, labels, user, folder in items:
        rng = np.random.default_rng(i)
        im = cv2.cvtColor(cv2.imdecode(np.frombuffer(z.read(name), np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        h, w = im.shape[:2]
        boxes = [[x * w, y * h, (x + bw) * w, (y + bh) * h] for x, y, bw, bh in bboxes]
        for box, lab in zip(boxes, labels):
            if min(box[2] - box[0], box[3] - box[1]) < 14:
                continue
            if lab in DIRECT:
                out.append((canvas(im, box), LABELS.index(DIRECT[lab]), user))
                if DIRECT[lab] == "stop" and rng.random() < 0.3:
                    out.append((canvas(im, box, rng.uniform(60, 115)), NONE, user))
            elif lab == "one":      # turned counter-clockwise it points to the left of the picture: the person's right
                for _ in range(2):
                    out.append((canvas(im, box, rng.uniform(60, 115)), LABELS.index("indexright"), user))
                if rng.random() < 0.3:
                    out.append((canvas(im, box), NONE, user))
            elif lab == "no_gesture" or folder in OTHER:
                out.append((canvas(im, box), NONE, user))
                if folder in OTHER and lab == folder:       # or every hand lying on its side would pass as pointing
                    out.append((canvas(im, box, rng.uniform(60, 115)), NONE, user))
        for _ in range(8 if i % 4 == 0 else 0):         # background: faces, clothes, rooms
            s = rng.uniform(0.12, 0.5) * min(w, h)
            x, y = rng.uniform(0, w - s), rng.uniform(0, h - s)
            if all(min(x + s, b[2]) <= max(x, b[0]) or min(y + s, b[3]) <= max(y, b[1]) for b in boxes):
                out.append((canvas(im, [x, y, x + s, y + s]), NONE, user))
                break
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("zip")
    ap.add_argument("--out", default=str(ROOT / "data/hagrid.npz"))
    ap.add_argument("--per-class", type=int, default=1700)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    z, rng, items = zipfile.ZipFile(a.zip), np.random.default_rng(0), []
    images = {Path(n).stem: n for n in z.namelist() if n.endswith(".jpg")}
    for folder in [*DIRECT, "one", *OTHER]:
        ann = json.loads(z.read(next(n for n in z.namelist() if n.endswith(f"/{folder}.json"))))
        ids = sorted(k for k in ann if k in images)
        n = min(a.per_class if folder not in OTHER else a.per_class // 6, len(ids))
        items += [(images[k], ann[k]["bboxes"], ann[k]["labels"], ann[k]["user_id"], folder)
                  for k in rng.choice(ids, n, replace=False)]
    items = [(i, *t) for i, t in enumerate(items)]
    n = max(len(items) // 100, 1)
    with ProcessPoolExecutor(a.workers) as ex:
        rows = sum(ex.map(work, [(a.zip, items[i::n]) for i in range(n)]), [])
    y = np.array([r[1] for r in rows])
    users = np.unique([r[2] for r in rows], return_inverse=True)[1]
    Path(a.out).parent.mkdir(exist_ok=True)
    np.savez(a.out, x=np.stack([r[0] for r in rows]), y=y, user=users)
    print(f"{len(y)} crops of {users.max() + 1} people:", {c: int((y == i).sum()) for i, c in enumerate(LABELS)})


if __name__ == "__main__":
    main()
