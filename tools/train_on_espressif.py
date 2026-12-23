"""
train_on_espressif.py - teach Espressif's gesture network our five gestures.

Its network stays as it is; only a small decision layer on top is trained, on what the network sees in our photos.
Each result is for a room the layer was NOT trained on. Nothing leaves the PC and no project file is changed.

    python tools/train_on_espressif.py --tight <img> --frames <img>/source --frames-mirrored

The first run saves the network's outputs (numbers, no photos) in data/espressif_features.npz; later runs reuse them.
Delete that file after changing the photos.
"""
import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
from test_espressif import LABELS, MEAN, NONE, STD, TIGHT_MARGIN, crop, pct

FLIP = np.array([0, 2, 1, 3, 4, 5])          # a mirrored indexleft is an indexright
MARGIN = 1.1                                 # crop used for testing, relative to the hand box
VARIANTS = 5                                 # changed copies of each training photo, half of them mirrored
ROOMS = ("hand crops", "full frames")
_models = {}


def varied(im, box, rng, mirror):
    """hand crop with a slightly different position, size, angle and exposure"""
    side = np.array([box[2] - box[0], box[3] - box[1]]) * rng.uniform(0.95, 1.4)
    c = np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2]) + rng.uniform(-0.1, 0.1, 2) * side
    a = np.deg2rad(rng.uniform(-18, 18))
    s = side / 128
    r = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) * [s[0] * (-1 if mirror else 1), s[1]]
    m = np.hstack([r, (c - r @ [63.5, 63.5])[:, None]])
    out = cv2.warpAffine(im, m, (128, 128), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP) / 255.0
    out = out ** np.exp(rng.uniform(-0.4, 0.4)) * rng.uniform(0.7, 1.25, 1) * rng.uniform(0.9, 1.1, 3)
    return out.clip(0, 1) * 255


def work(job):
    """-> rows of (class, room, block, is a changed copy, photo number, features 2x2x1280 int8 or None)"""
    import torch
    from espdl_sim import EspdlModel
    from pipeline import Pipeline, imread_rgb, to_camera
    files, mirrored = job
    torch.set_num_threads(1)
    if not _models:
        p = Pipeline.__new__(Pipeline)
        p.det = EspdlModel(ROOT / "models/espdet_pico_224_224_hand.espdl")
        net = EspdlModel(ROOT / "models/mobilenetv2_0_5_128_128_gesture.espdl")
        k = [n[0] for n in net.nodes].index("GlobalAveragePool")
        net.outputs, net.nodes = [net.nodes[k][1][0]], net.nodes[:k]          # stop before the average over the picture
        _models.update(det=p, net=net)
    out = []
    for i, path, y, room, block in files:
        rng = np.random.default_rng(i)
        im = imread_rgb(path)
        if room == 0:
            h, w = im.shape[:2]
            k = 160 / max(h, w)
            if k < 1:
                im = cv2.resize(im, (round(w * k), round(h * k)), interpolation=cv2.INTER_AREA)
                h, w = im.shape[:2]
            a, b = w * (1 - 1 / TIGHT_MARGIN) / 2, h * (1 - 1 / TIGHT_MARGIN) / 2
            items = [(y, [a, b, w - a, h - b])]
        else:
            im = to_camera(im[:, ::-1] if mirrored else im)
            box, _ = _models["det"].detect(im)
            if box is None:
                out.append((y, room, block, False, i, None))
                continue
            items = [(y, box)]
            for _ in range(40):                 # "none" from the same frame: never touching the hand
                s = rng.uniform(40, 170)
                x, z = rng.uniform(s / 2, 320 - s / 2), rng.uniform(s / 2, 240 - s / 2)
                o = [x - s / 2, z - s / 2, x + s / 2, z + s / 2]
                if min(o[2], box[2]) <= max(o[0], box[0]) or min(o[3], box[3]) <= max(o[1], box[1]):
                    items.append((NONE, o))
                    if len(items) == 3:
                        break
        for n, (t, box) in enumerate(items):
            crops, rows = [crop(im, box, MARGIN)], [(t, room, block, False, i if n == 0 else -1)]
            for v in range(VARIANTS):
                crops.append(varied(im, box, rng, v % 2 == 1))
                rows.append((FLIP[t] if v % 2 else t, room, block, True, i if n == 0 else -1))
            x = torch.from_numpy(np.stack([(c - MEAN) / STD for c in crops]).transpose(0, 3, 1, 2))
            f = next(iter(_models["net"].run_int(_models["net"].quantize(x)).values()))
            f = torch.nn.functional.adaptive_avg_pool2d(f, 2).permute(0, 2, 3, 1).round().numpy().astype(np.int8)
            out += [(*r, g) for r, g in zip(rows, f)]
    return out


def extract(a, cache):
    from prepare_crops import blocks
    files = []
    for y, c in enumerate(LABELS):
        if a.tight:
            fs = [p for s in ("train", "test") for p in (Path(a.tight) / s / c).glob("*.jpg")]
            for none in (False, True):
                files += [(p, y, 0, b) for p, b in blocks([f for f in fs if f.name.startswith("none_") == none])]
        if a.frames:
            files += [(p, y, 1, b) for p, b in blocks(list((Path(a.frames) / f"train_val_{c}").glob("*.jpg")))]
    if a.limit:
        files = [files[i] for i in np.random.default_rng(0).permutation(len(files))[:a.limit]]
    if not files:
        sys.exit("no images found: check --tight / --frames")
    files = [(i, *f) for i, f in enumerate(files)]
    parts, rows = [(files[i::max(len(files) // 20, 1)], a.frames_mirrored) for i in range(max(len(files) // 20, 1))], []
    print(f"{len(files)} photos through the network ...", flush=True)
    with ProcessPoolExecutor(a.workers) as ex:
        for k, r in enumerate(ex.map(work, parts), 1):
            rows += r
            if k % 10 == 0 or k == len(parts):
                print(f"  {k * 100 // len(parts)}%", flush=True)
    found = np.array([r[5] is not None for r in rows])
    d = {n: np.array([r[k] for r in rows]) for k, n in enumerate(("y", "room", "block", "copy", "photo"))}
    size = next(r[5].shape for r in rows if r[5] is not None)
    d.update(found=found, f=np.stack([r[5] if r[5] is not None else np.zeros(size, np.int8) for r in rows]))
    cache.parent.mkdir(exist_ok=True)
    np.savez_compressed(cache, **d)
    return d


def fit(x, y, kind, decay, steps=60):
    """softmax ("CNN") or one-vs-rest squared hinge ("SVM") layer. -> W, b for the unscaled features"""
    import torch
    torch.manual_seed(0)
    mu, sd = x.mean(0), x.std(0) + 0.05 * x.std() + 1e-3
    z, t = torch.from_numpy((x - mu) / sd / x.shape[1] ** 0.5), torch.from_numpy(y).long()
    n = torch.bincount(t, minlength=len(LABELS)).float()
    w = len(t) / (len(LABELS) * n.clamp(min=1))
    w[NONE] *= 0.5
    w = w[t] / w[t].mean()
    W, b = torch.zeros(len(LABELS), z.shape[1], requires_grad=True), torch.zeros(len(LABELS), requires_grad=True)
    sign = torch.nn.functional.one_hot(t, len(LABELS)).float() * 2 - 1
    opt = torch.optim.LBFGS([W, b], max_iter=steps, history_size=10, line_search_fn="strong_wolfe")

    def loss():
        opt.zero_grad()
        s = z @ W.T + b
        e = torch.nn.functional.cross_entropy(s, t, reduction="none") if kind == "CNN" else \
            (1 - sign * s).clamp(min=0).pow(2).sum(1)
        v = (e * w).mean() + decay * W.pow(2).sum()
        v.backward()
        return v
    opt.step(loss)
    W = W.detach().numpy() / sd / x.shape[1] ** 0.5
    return W, b.detach().numpy() - W @ mu


def scores(kind, W, b, x):
    s = x @ W.T + b
    if kind == "SVM":
        return s
    s = np.exp(s - s.max(1, keepdims=True))
    return s / s.sum(1, keepdims=True)


def choose(s, cut):
    q = s.argmax(1)
    q[s.max(1) < cut] = NONE
    return q


def best_cut(s, y):
    """lowest answer threshold with at most 5 % of the answers wrong"""
    cuts = np.unique(np.quantile(s.max(1), np.linspace(0, 0.9, 60)))
    for c in cuts:
        q = choose(s, c)
        a = q != NONE
        if a.any() and (q != y)[a].mean() <= 0.05:
            return c
    return cuts[-1]


def features(d, where):
    f = d["f"].astype(np.float32)
    return f.mean((1, 2)) if where == "whole" else f.reshape(len(f), -1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tight")
    ap.add_argument("--frames")
    ap.add_argument("--frames-mirrored", action="store_true")
    ap.add_argument("--cache", default=str(ROOT / "data/espressif_features.npz"))
    ap.add_argument("--limit", type=int, default=0, help="use only this many random photos (quick try)")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    cache = Path(a.cache)
    if cache.exists():
        print(f"reusing {cache}")
        d = dict(np.load(cache))
    else:
        d = extract(a, cache)
    y, room, copy, found, main_hand = d["y"], d["room"], d["copy"], d["found"], d["photo"] >= 0
    for where in ("whole", "quarters"):
        x = features(d, where)
        for kind in ("CNN", "SVM"):
            print(f"\n=== {kind} layer, {'average over the crop' if where == 'whole' else 'each quarter of the crop separately'} ===")
            for test in (0, 1):
                tr, te = found & (room != test), (room == test) & ~copy & main_hand
                if not tr.any() or not te.any():
                    continue
                # strength and answer threshold are picked on the last part of the TRAINING room only
                inner, val = tr & (d["block"] < 4), tr & (d["block"] == 4) & ~copy
                if not val.any() or not inner.any():
                    inner = val = tr
                tried = []
                for decay in (1e-4, 1e-3, 1e-2):
                    W, b = fit(x[inner], y[inner], kind, decay)
                    s = scores(kind, W, b, x[val])
                    tried.append(((s.argmax(1) == y[val]).mean(), decay, best_cut(s, y[val])))
                _, decay, cut = max(tried)
                W, b = fit(x[tr], y[tr], kind, decay)
                s = scores(kind, W, b, x[te])
                top = np.where(found[te], s.argmax(1), NONE)
                q, t, f = np.where(found[te], choose(s, cut), NONE), y[te], found[te]
                g = t != NONE
                right, wrong = (g & (q == t)).sum(), (g & (q != t) & (q != NONE)).sum()
                print(f"  never saw the {ROOMS[test]} room: right {pct(right, g.sum())}   wrong {pct(wrong, g.sum())}"
                      f"   no answer {pct(g.sum() - right - wrong, g.sum())}")
                if (~f).any():
                    print(f"      where a hand was found: right {pct(right, (g & f).sum())}")
                print("      by gesture: " + ", ".join(f"{c} {pct(((t == i) & (q == t)).sum(), (t == i).sum())}"
                                                       for i, c in enumerate(LABELS) if i != NONE))
                print(f"      always answering its best guess: right {pct((g & (top == t)).sum(), g.sum())}"
                      + (f"   |   false gesture on none: {pct((~g & (q != NONE)).sum(), (~g).sum())}" if (~g).any() else ""))
                sides = [LABELS.index("indexleft"), LABELS.index("indexright")]
                k = np.isin(t, sides) & np.isin(top, sides)
                print(f"      when it sees a pointing finger, side is right: {pct((k & (top == t)).sum(), k.sum())}")


if __name__ == "__main__":
    main()
