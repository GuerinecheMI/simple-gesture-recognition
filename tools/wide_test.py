"""
wide_test.py - the CNN with the wider crop on our photos, each room scored by a version that never saw it.

    python tools/wide_test.py <img>                                 # last layers learn from our other room
    python tools/wide_test.py <img> --people data/hagrid_wide.npz   # and: the whole CNN learns from it (slow)

<img> as in the README: train|test/<class> (hand crops), source/train_val_<class> (camera frames, mirrored).
Only prints counts; no photo is saved or copied. Compare with fit_layers.py, the version 1.0 numbers.
The hand crops end just around the hand, so what the wider crop would show there is black. The full frames are the
fair test.
"""
import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
from hagrid_wide import WIDE_CANVAS, cut_wide
from prepare_crops import LABELS

SCALE = 1.8
NONE = LABELS.index("none")
NAMES = [c for c in LABELS if c != "none"]
CROPS, FRAMES, EMPTY, EXTRA = range(4)          # EXTRA: "none" cut from a frame next to the hand, for training only
ROOMS = ("hand crops", "full frames")
_p = {}


def work(job):
    """-> (kind, class, hand found, canvas)"""
    import torch
    from espdl_sim import EspdlModel
    from pipeline import Pipeline, imread_rgb, to_camera
    torch.set_num_threads(1)
    if not _p:
        _p["det"] = Pipeline.__new__(Pipeline)
        _p["det"].det = EspdlModel(ROOT / "models/espdet_pico_224_224_hand.espdl")
    out = []
    for n, kind, path, y in job:
        im = imread_rgb(path)
        if kind == CROPS:
            h, w = im.shape[:2]
            a, b = w * 0.1, h * 0.1                      # the photo is 1.25 x the hand box
            out.append((kind, y, True, cut_wide(im, [a, b, w - a, h - b])))
            continue
        cam = to_camera(im[:, ::-1] if kind == FRAMES else im)
        box, _ = _p["det"].detect(cam)
        out.append((kind, y, box is not None, cut_wide(cam, box or [100, 60, 220, 180])))
        if kind == FRAMES and box is not None:
            rng = np.random.default_rng(n)
            for _ in range(20):
                s = rng.uniform(40, 150)
                x, z = rng.uniform(0, 320 - s), rng.uniform(0, 240 - s)
                if min(x + s, box[2]) <= max(x, box[0]) or min(z + s, box[3]) <= max(z, box[1]):
                    out.append((EXTRA, NONE, True, cut_wide(cam, [x, z, x + s, z + s])))
                    break
    return out


def table(name, s, d, margins, second=None):
    """second: like / left / right as chosen by Espressif's network (version 1.0's second look)"""
    y, kind = d["y"], d["kind"]
    print(f"\n=== {name} ===\n  none +   ALL right  wrong | {ROOMS[0]} ({' '.join(NAMES)}) | {ROOMS[1]}, start to finish"
          " | FALSE: none crops, whole photos without a hand")
    for m in margins:
        t = s.copy()
        t[:, NONE] += m
        q = np.where(d["found"], t.argmax(1), NONE)
        if second is not None:
            q = np.where(np.isin(q, (1, 2, 3)) & (second >= 0), second, q)
        g = (y != NONE) & np.isin(kind, (CROPS, FRAMES))
        part = []
        for k in (CROPS, FRAMES):
            z = g & (kind == k)
            part.append(f"{(q == y)[z].mean():.1%} (" + " ".join(f"{(q == y)[z & (y == LABELS.index(c))].mean():.0%}" for c in NAMES) + ")")
        f = [f"{(q[z] != NONE).sum()}/{z.sum()}" for z in ((kind == CROPS) & (y == NONE), kind == EMPTY)]
        print(f"  {m:+5.1f} {(q == y)[g].sum():5d}/{g.sum()} = {(q == y)[g].mean():.1%} {((q != y) & (q != NONE))[g].mean():6.1%} | "
              + " | ".join(part) + " | " + ", ".join(f), flush=True)


def main():
    import torch
    import train as T
    from train_on_espressif import fit
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("img")
    ap.add_argument("--data", default=str(ROOT / "data"), help="folder with espressif_features2.npz")
    ap.add_argument("--people", help="data/hagrid_wide.npz from hagrid_wide.py")
    ap.add_argument("--steps", type=int, default=2500)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    torch.manual_seed(0)
    T.CROP, T.BACKGROUND = SCALE / WIDE_CANVAS, False
    img, jobs = Path(a.img), []
    for y, c in enumerate(LABELS):                                  # same order as adapt_layers.py: fit_layers.match() needs it
        fs = [str(p) for s in ("train", "test") for p in sorted((img / s / c).glob("*.jpg"))]
        jobs += [(CROPS, f, y) for f in fs] + ([(EMPTY, f, y) for f in fs] if y == NONE else [])
        jobs += [(FRAMES, str(f), y) for f in sorted((img / "source" / f"train_val_{c}").glob("*.jpg"))]
    if not jobs:
        sys.exit("no images found")
    jobs = [(n, *j) for n, j in enumerate(jobs)]
    print(f"{len(jobs)} photos ...", flush=True)
    with ProcessPoolExecutor(a.workers) as ex:
        rows = sum(ex.map(work, [jobs[i::60] for i in range(60)]), [])
    rows = [r for r in rows if r[0] != EXTRA] + [r for r in rows if r[0] == EXTRA]
    d = {n: np.array([r[k] for r in rows]) for k, n in enumerate(("kind", "y", "found"))}
    x, y = torch.from_numpy(np.stack([r[3] for r in rows])).permute(0, 3, 1, 2), torch.from_numpy(d["y"]).long()

    second = {}
    f2 = Path(a.data) / "espressif_features2.npz"
    if f2.exists():
        from fit_layers import THREE, match
        esp = dict(np.load(f2))
        n = int((d["kind"] != EXTRA).sum())
        i, j = match(img, dict(copy=np.zeros(n, bool), kind=d["kind"][:n], y=d["y"][:n], found=d["found"][:n]), esp)
        e = esp["f"].reshape(len(esp["f"]), -1).astype(np.float32)
        pick = np.full(len(y), -1)
        for r in (0, 1):
            tr = np.isin(esp["kind"], (0, 1, 2)) & (esp["how"] == 0) & (esp["room"] == 1 - r)
            W, b = fit(e[tr], esp["y"][tr], "SVM", 1e-2)
            z = d["kind"][i] == r
            pick[i[z]] = np.array(THREE)[(e[j[z]] @ W[THREE].T + b[THREE]).argmax(1)]
        second["with version 1.0's second look"] = pick

    def network(path_or_nets):
        if isinstance(path_or_nets, tuple):
            return path_or_nets[0]
        c = torch.load(path_or_nets)
        net = T.Backbone(c["ch"])
        net.load_state_dict(c["net"])
        return net.eval()

    def features(net, passes=5):
        """clean features of all photos; and of changed copies, with labels, for training"""
        clean = T.embed(lambda b: net(T.clean(b)), x).numpy()
        fs, ys = [clean], [d["y"]]
        with torch.no_grad():
            for _ in range(passes):
                z = [T.augment(b, t) for b, t in zip(x.split(256), y.split(256))]
                fs.append(torch.cat([net(b) for b, _ in z]).numpy())
                ys.append(torch.cat([t for _, t in z]).numpy())
        return clean, fs, ys

    def score(nets, pf, py, title):
        """nets[r]: network used to score room r. Layers: other people + our other room"""
        out = {k: np.zeros((len(y), len(LABELS))) for k in ("CNN", "SVM")}
        for r in (CROPS, FRAMES):
            clean, fs, ys = features(network(nets[r]))
            tr = d["found"] & (d["kind"] == 1 - r) | (d["kind"] == EXTRA) & (r == CROPS)
            X = np.concatenate([pf[r]] + [f[tr] for f in fs])
            Y = np.concatenate([py[r]] + [t[tr] for t in ys])
            w = np.concatenate([np.full(len(pf[r]), 0.5 / len(pf[r])), np.full(len(X) - len(pf[r]), 0.5 / (len(X) - len(pf[r])))])
            to = (d["kind"] == r) | (d["kind"] == EMPTY) & (r == CROPS)     # photos without a hand belong to the hand crops
            for k in out:
                W, b = fit(X.astype(np.float32), Y, k, 1e-5, 100, w)
                out[k][to] = clean[to] @ W.T + b
        for k, margins in (("CNN", (0, 0.5, 1, 1.5, 2, 3)), ("SVM", (0, 0.2, 0.4, 0.6, 0.8, 1.1))):
            table(f"{k}, {title}", out[k], d, margins)
            for n, p in second.items():
                table(f"{k}, {title}, {n}", out[k], d, margins[1:4], p)
        return out

    start = ROOT / "models/gesture_cnn_wide.pt"
    people = np.load(ROOT / "models/people_features_wide.npz")
    pf, py = people["f"].astype(np.float32), people["y"]
    score([start] * 2, [pf] * 2, [py] * 2, "wide crop, last layers learned our other room")
    if not a.people:
        return
    from finetune import tune
    q = np.load(a.people)
    px, pt = torch.from_numpy(q["x"]).permute(0, 3, 1, 2), torch.from_numpy(q["y"]).long()
    nets, pf, py, t0 = [], [], [], time.time()
    for r in (CROPS, FRAMES):
        print(f"\nwhole CNN, without the {ROOMS[r]} ...", flush=True)
        tr = torch.from_numpy(d["found"] & (d["kind"] == 1 - r) | (d["kind"] == EXTRA) & (r == CROPS))
        nets.append(tune(px, pt, x[tr], y[tr], start=start, steps=a.steps))
        i = torch.randperm(len(px))[:8000]
        with torch.no_grad():
            z = [T.augment(px[k], pt[k]) for k in i.split(256)]
            pf.append(torch.cat([nets[-1][0](b) for b, _ in z]).numpy())
            py.append(torch.cat([t for _, t in z]).numpy())
        print(f"  {time.time() - t0:.0f} s", flush=True)
    score(nets, pf, py, "wide crop, whole CNN learned our other room")


if __name__ == "__main__":
    main()
