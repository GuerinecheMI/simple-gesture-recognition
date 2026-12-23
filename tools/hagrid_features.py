"""
hagrid_features.py - what Espressif's gesture network sees in a public set with thousands of people.

    python tools/hagrid_features.py hagrid-sample-30k-384p.zip        # -> data/hagrid_features.npz (numbers, no images)

The zip (1 GB, CC BY-SA 4.0, a sample of HaGRID, https://github.com/hukenovs/hagrid) is on
https://huggingface.co/datasets/cj-mills/hagrid-sample-30k-384p
Only our own classes are used. HaGRID has no left/right pointing: its raised index finger ("one") is turned on its
side for that. Idle hands, other hand signs and background count as "none".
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
from test_espressif import LABELS, MEAN, NONE, STD
from train_on_espressif import FLIP, gesture_net, run_net, varied

DIRECT = {"like": "like", "dislike": "dislike", "stop": "stop", "palm": "stop"}
OTHER = ["call", "fist", "mute", "ok", "peace", "peace_inverted", "rock", "three", "three2", "two_up"]
_zip = {}


def rotated(im, box, angle):
    """the hand turned about the centre of its box, and the box around the turned box"""
    c = ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
    out = cv2.warpAffine(im, cv2.getRotationMatrix2D(c, angle, 1), im.shape[1::-1], borderMode=cv2.BORDER_REFLECT_101)
    a, w, h = np.deg2rad(angle), box[2] - box[0], box[3] - box[1]
    # a hand does not fill the corners of its box, so the turned box is a little smaller than the exact one
    rw = 0.9 * (abs(w * np.cos(a)) + abs(h * np.sin(a)))
    rh = 0.9 * (abs(w * np.sin(a)) + abs(h * np.cos(a)))
    return out, [c[0] - rw / 2, c[1] - rh / 2, c[0] + rw / 2, c[1] + rh / 2]


def work(job):
    zpath, items = job
    z = _zip.setdefault(zpath, zipfile.ZipFile(zpath))
    net, out = gesture_net(), []
    for i, name, bboxes, labels, user, folder in items:
        rng = np.random.default_rng(i)
        im = cv2.cvtColor(cv2.imdecode(np.frombuffer(z.read(name), np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        h, w = im.shape[:2]
        crops, ys = [], []

        def add(image, box, y, n=2):
            for v in range(n):
                m = bool(rng.integers(2)) if n == 1 else v % 2 == 1
                crops.append(varied(image, box, rng, m))
                ys.append(FLIP[y] if m else y)
        boxes = [[x * w, y * h, (x + bw) * w, (y + bh) * h] for x, y, bw, bh in bboxes]
        for box, lab in zip(boxes, labels):
            if min(box[2] - box[0], box[3] - box[1]) < 12:
                continue
            if lab in DIRECT:
                add(im, box, LABELS.index(DIRECT[lab]))
            elif lab == "one":
                add(*rotated(im, box, rng.uniform(55, 115)), LABELS.index("indexright"))      # to the left of the picture: the person's right
                add(im, box, NONE, 1) if rng.random() < 0.3 else None
            elif lab == "no_gesture" or folder in OTHER:
                add(im, box, NONE, 1)
        for _ in range(8 if i % 3 == 0 else 0):         # background: faces, clothes, rooms
            s = rng.uniform(0.12, 0.5) * min(w, h)
            x, y = rng.uniform(0, w - s), rng.uniform(0, h - s)
            if all(min(x + s, b[2]) <= max(x, b[0]) or min(y + s, b[3]) <= max(y, b[1]) for b in boxes):
                add(im, [x, y, x + s, y + s], NONE, 1)
                break
        if crops:
            out += [(y, user, f) for y, f in zip(ys, run_net(net, crops))]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("zip")
    ap.add_argument("--out", default=str(ROOT / "data/hagrid_features.npz"))
    ap.add_argument("--per-class", type=int, default=1700)
    ap.add_argument("--workers", type=int, default=6)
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
    n = max(len(items) // 40, 1)
    rows = []
    print(f"{len(items)} HaGRID images through the network ...", flush=True)
    with ProcessPoolExecutor(a.workers) as ex:
        for k, r in enumerate(ex.map(work, [(a.zip, items[i::n]) for i in range(n)]), 1):
            rows += r
            if k % (n // 5 + 1) == 0:
                print(f"  {k * 100 // n}%", flush=True)
    y = np.array([r[0] for r in rows])
    users = np.unique([r[1] for r in rows], return_inverse=True)[1]
    Path(a.out).parent.mkdir(exist_ok=True)
    np.savez_compressed(a.out, y=y, user=users, f=np.stack([r[2] for r in rows]))
    print(f"{len(y)} crops of {users.max() + 1} people:", {c: int((y == i).sum()) for i, c in enumerate(LABELS)})


if __name__ == "__main__":
    main()
