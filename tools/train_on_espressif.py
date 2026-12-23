"""
train_on_espressif.py - teach Espressif's gesture network our five gestures.

Its network stays as it is; only a small decision layer on top is trained, on what the network sees in our photos.
Each result is for a room the layer was NOT trained on. Nothing leaves the PC and no project file is changed.

    python tools/train_on_espressif.py --tight <img> --frames <img>/source --frames-mirrored

data/hagrid_features.npz (from tools/hagrid_features.py) adds thousands of other people to the training if present.
The first run saves the network's outputs (numbers, no photos) in data/espressif_features2.npz and data/scenes.npz;
later runs reuse them. Delete those files after changing the photos.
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
VARIANTS = 8                                 # changed copies of each training photo, half of them mirrored
ROOMS = ("hand crops", "full frames")
MAIN, COPY, MIRROR, HIDDEN, HIDDEN_MIRROR = range(5)
# How the hand was found: the normal detector run; the same frame with a lower threshold; or enlarged parts of it
NORMAL, LOW, ZOOM, MISSED = range(4)
LOW_THR = 0.05
WINDOWS = [(60, 45), (0, 0), (120, 0), (0, 90), (120, 90)]      # 200x150 parts: centre and corners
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


def gesture_net():
    """Espressif's gesture network up to its last picture-shaped output (4x4 cells of 1280 numbers)"""
    import torch
    from espdl_sim import EspdlModel
    if "net" not in _models:
        torch.set_num_threads(1)
        net = EspdlModel(ROOT / "models/mobilenetv2_0_5_128_128_gesture.espdl")
        k = [n[0] for n in net.nodes].index("GlobalAveragePool")
        net.outputs, net.nodes = [net.nodes[k][1][0]], net.nodes[:k]
        _models["net"] = net
    return _models["net"]


def run_net(net, crops):
    """128x128 RGB crops -> int8 features averaged over each quarter of the crop: n,2,2,1280"""
    import torch
    x = torch.from_numpy(np.stack([(c - MEAN) / STD for c in crops]).transpose(0, 3, 1, 2))
    f = next(iter(net.run_int(net.quantize(x)).values()))
    return torch.nn.functional.adaptive_avg_pool2d(f, 2).permute(0, 2, 3, 1).round().numpy().astype(np.int8)


def look(det, cam):
    """-> hand box and how it was found"""
    import pipeline
    box, _ = det.detect(cam)
    if box is not None:
        return box, NORMAL
    normal = pipeline.DET_THR
    try:
        pipeline.DET_THR = LOW_THR
        box, _ = det.detect(cam)
    finally:
        pipeline.DET_THR = normal
    if box is not None:
        return box, LOW
    best = (0.0, None)
    for x, y in WINDOWS:
        box, score = det.detect(cam[y:y + 150, x:x + 200])
        if box is not None and score > best[0]:
            best = score, [box[0] + x, box[1] + y, box[2] + x, box[3] + y]
    return best[1], ZOOM if best[1] is not None else MISSED


def hide(cam, box):
    """the same frame with the hand painted over: a scene without a hand"""
    w, h = (box[2] - box[0]) * 0.2 + 4, (box[3] - box[1]) * 0.2 + 4
    m = np.zeros(cam.shape[:2], np.uint8)
    m[max(int(box[1] - h), 0):int(box[3] + h), max(int(box[0] - w), 0):int(box[2] + w)] = 255
    return cv2.inpaint(cam, m, 3, cv2.INPAINT_TELEA)


def work(job):
    """-> rows of (class, room, block, kind, how it was found, photo number, features 2x2x1280 int8 or None)"""
    import torch
    from espdl_sim import EspdlModel
    from pipeline import Pipeline, imread_rgb, to_camera
    files, mirrored = job
    torch.set_num_threads(1)
    net = gesture_net()
    if "det" not in _models:
        _models["det"] = Pipeline.__new__(Pipeline)
        _models["det"].det = EspdlModel(ROOT / "models/espdet_pico_224_224_hand.espdl")

    def run(crops):
        return run_net(net, crops)

    out = []
    for i, path, y, room, block in files:
        rng = np.random.default_rng(i)
        im = imread_rgb(path)
        how, extra, hidden = NORMAL, [], None
        if room == 0:
            h, w = im.shape[:2]
            k = 160 / max(h, w)
            if k < 1:
                im = cv2.resize(im, (round(w * k), round(h * k)), interpolation=cv2.INTER_AREA)
                h, w = im.shape[:2]
            a, b = w * (1 - 1 / TIGHT_MARGIN) / 2, h * (1 - 1 / TIGHT_MARGIN) / 2
            box = [a, b, w - a, h - b]
        else:
            im = to_camera(im[:, ::-1] if mirrored else im)
            box, how = look(_models["det"], im)
            if how != MISSED:                   # the same scene without the hand
                scene = hide(im, box)
                b, h = look(_models["det"], scene)
                hidden = (scene, b, h)
            for _ in range(40 if how == NORMAL else 0):     # "none" from the same frame: never touching the hand
                s = rng.uniform(40, 170)
                x, z = rng.uniform(s / 2, 320 - s / 2), rng.uniform(s / 2, 240 - s / 2)
                o = [x - s / 2, z - s / 2, x + s / 2, z + s / 2]
                if min(o[2], box[2]) <= max(o[0], box[0]) or min(o[3], box[3]) <= max(o[1], box[1]):
                    extra.append(o)
                    if len(extra) == 2:
                        break
        if how == MISSED:
            out.append((y, room, block, MAIN, how, i, None))
        else:
            c = crop(im, box, MARGIN)
            crops, rows = [c, c[:, ::-1]], [(y, room, block, MAIN, how, i), (FLIP[y], room, block, MIRROR, how, i)]
            for v in range(VARIANTS):
                crops.append(varied(im, box, rng, v % 2 == 1))
                rows.append((FLIP[y] if v % 2 else y, room, block, COPY, how, i))
            out += [(*r, g) for r, g in zip(rows, run(crops))]
        for o in extra:
            out += [(NONE, room, block, COPY, NORMAL, i, g)
                    for g in run([varied(im, o, rng, v % 2 == 1) for v in range(VARIANTS // 2)])]
        if hidden:
            scene, b, h = hidden
            if h == MISSED:
                out.append((NONE, room, block, HIDDEN, h, i, None))
            else:
                c = crop(scene, b, MARGIN)
                f = run([c, c[:, ::-1]] + [varied(scene, b, rng, v % 2 == 1) for v in range(VARIANTS // 2)])
                kinds = [HIDDEN, HIDDEN_MIRROR] + [COPY] * (VARIANTS // 2)
                out += [(NONE, room, block, k, h, i, g) for k, g in zip(kinds, f)]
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
    d = {n: np.array([r[k] for r in rows]) for k, n in enumerate(("y", "room", "block", "kind", "how", "photo"))}
    size = next(r[6].shape for r in rows if r[6] is not None)
    d["f"] = np.stack([r[6] if r[6] is not None else np.zeros(size, np.int8) for r in rows])
    cache.parent.mkdir(exist_ok=True)
    np.savez_compressed(cache, **d)
    return d


def scene_work(job):
    """photos without a hand, as the board sees them: camera frame -> detector -> crop -> network"""
    from espdl_sim import EspdlModel
    from pipeline import Pipeline, imread_rgb, to_camera
    net, out = gesture_net(), []
    if "det" not in _models:
        _models["det"] = Pipeline.__new__(Pipeline)
        _models["det"].det = EspdlModel(ROOT / "models/espdet_pico_224_224_hand.espdl")
    for path in job:
        im = imread_rgb(path)
        h, w = im.shape[:2]
        cam = to_camera(im)
        box, _ = _models["det"].detect(cam)
        if box is None:
            out.append((h, w, None))
        else:
            c = crop(cam, box, MARGIN)
            out.append((h, w, run_net(net, [c, c[:, ::-1]])))
    return out


def scenes(a, cache):
    if cache.exists():
        return dict(np.load(cache))
    fs = sorted(str(p) for s in ("train", "test") for p in (Path(a.tight or "") / s / "none").glob("*.jpg"))
    if not a.tight or not fs:
        return None
    print(f"{len(fs)} photos without a hand through the detector ...", flush=True)
    with ProcessPoolExecutor(a.workers) as ex:
        rows = sum(ex.map(scene_work, [fs[i::20] for i in range(20)]), [])
    d = dict(size=np.array([r[:2] for r in rows]), found=np.array([r[2] is not None for r in rows]),
             f=np.stack([r[2] if r[2] is not None else np.zeros((2, 2, 2, 1280), np.int8) for r in rows]))
    np.savez_compressed(cache, **d)
    return d


def fit(x, y, kind, decay, steps=60, weight=None):
    """softmax ("CNN") or one-vs-rest squared hinge ("SVM") layer. -> W, b for the unscaled features"""
    import torch
    torch.manual_seed(0)
    mu, sd = x.mean(0), x.std(0) + 0.05 * x.std() + 1e-3
    z, t = torch.from_numpy((x - mu) / sd / x.shape[1] ** 0.5), torch.from_numpy(y).long()
    n = torch.bincount(t, minlength=len(LABELS)).float()
    w = len(t) / (len(LABELS) * n.clamp(min=1))
    w[NONE] *= 0.5
    w = w[t] * (1 if weight is None else torch.from_numpy(weight).float())
    w = w / w.mean()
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


def answer(s, margin):
    """the best gesture, if it beats "none" by the margin"""
    g = s.copy()
    g[:, NONE] = -np.inf
    q = g.argmax(1)
    q[g.max(1) - s[:, NONE] <= margin] = NONE
    return q


def own_opinion(f):
    """what Espressif's own last layer says: class numbers as in test_espressif.NAMES"""
    from espdl_sim import EspdlModel
    m = EspdlModel(ROOT / "models/mobilenetv2_0_5_128_128_gesture.espdl")
    last, pool = m.nodes[-1], next(n for n in m.nodes if n[0] == "GlobalAveragePool")
    w, b = last[4]["w"][:, :, 0, 0].numpy(), last[4]["b"].numpy()
    scale = 2.0 ** m.exp[pool[1][0]]
    return (f.astype(np.float32).mean((1, 2)) * scale @ w.T * 2.0 ** last[4]["we"] + b * 2.0 ** last[4]["be"]).argmax(1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tight")
    ap.add_argument("--frames")
    ap.add_argument("--frames-mirrored", action="store_true")
    ap.add_argument("--data", default=str(ROOT / "data"), help="folder for the saved features")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0, help="use only this many random photos (quick try)")
    a = ap.parse_args()
    data = Path(a.data)
    cache = data / "espressif_features2.npz"
    d = dict(np.load(cache)) if cache.exists() else extract(a, cache)
    sc = scenes(a, data / "scenes.npz")
    hag = dict(np.load(data / "hagrid_features.npz")) if (data / "hagrid_features.npz").exists() else None
    y, room, kind, how = d["y"], d["room"], d["kind"], d["how"]
    flat = lambda f: f.reshape(len(f), -1).astype(np.float32)
    if sc is not None:
        print(f"photos without a hand: {len(sc['found'])}, sizes (height, width) "
              f"{[(tuple(int(v) for v in u), int(n)) for u, n in zip(*np.unique(sc['size'], axis=0, return_counts=True))][:6]}"
              f"\n  the detector sees a hand in {pct(sc['found'].sum(), len(sc['found']))}")

    def views(k, mk, r):
        """photo rows of one kind: labels, detector hit, features, features of the mirrored crop"""
        i, j = (np.nonzero((kind == q) & (room == r))[0] for q in (k, mk))
        i = i[np.argsort(d["photo"][i])]
        at = {p: n for p, n in zip(d["photo"][j], j)}
        j = np.array([at.get(p, n) for p, n in zip(d["photo"][i], i)])
        return y[i], how[i] == NORMAL, d["f"][i], d["f"][j]

    sets = {}
    for r in (0, 1):
        t, ok, f, m = views(MAIN, MIRROR, r)
        if not len(t):
            continue
        g = t != NONE
        no_hand = [("none crops, no detector", ok[~g], f[~g], m[~g])] if r == 0 else []
        if r == 0 and sc is not None:
            no_hand.append(("photos without a hand", sc["found"], sc["f"][:, 0], sc["f"][:, 1]))
        if r == 1:
            _, o2, f2, m2 = views(HIDDEN, HIDDEN_MIRROR, 1)
            no_hand.append(("hand painted over", o2, f2, m2))
        sets[r] = (t[g], ok[g], f[g], m[g], no_hand)

    def score(W, b, f, m):
        return (flat(f) @ W.T + b + (flat(m) @ W.T + b)[:, FLIP]) / 2

    def decide(W, b, ok, f, m, margin, check):
        q = np.where(ok, answer(score(W, b, f, m), margin), NONE)
        if check and len(q):                     # Espressif's own layer must not say "no hand" (it often does for pointing)
            q[(own_opinion(f) == 10) & ~np.isin(q, (1, 2))] = NONE
        return q

    for layer in ("SVM", "CNN"):
        margins = (0.0, 0.1, 0.2, 0.3, 0.4, 0.6, 0.8) if layer == "SVM" else (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0)
        for train_on in ("other people + the other set", "other people only", "the other set only"):
            if hag is None and "people" in train_on:
                continue
            fits = {}
            for r in sets:
                x, t, w = [], [], []
                if "people" in train_on:
                    x.append(flat(hag["f"])), t.append(hag["y"]), w.append(np.full(len(hag["y"]), 1 / len(hag["y"])))
                tr = np.isin(kind, (MAIN, COPY, MIRROR)) & (how == NORMAL) & (room != r)
                if "set" in train_on and tr.any():
                    x.append(flat(d["f"][tr])), t.append(y[tr]), w.append(np.full(tr.sum(), 1 / tr.sum()))
                if x:
                    fits[r] = fit(np.concatenate(x), np.concatenate(t), layer, 1e-2, weight=np.concatenate(w))
                del x
            for check in (False, True):
                print(f"\n=== {layer}, trained on {train_on}{', with second check' if check else ''} ===")
                print(f"  {'margin':>6s} {'overall right':>18s} {'wrong':>6s} | " + " | ".join(
                    f"{ROOMS[r]}: right, " + " ".join(c for c in LABELS if c != "none") + "".join(f", FALSE {n[0]}" for n in sets[r][4])
                    for r in fits))
                for margin in margins:
                    parts, right, wrong, n = [], 0, 0, 0
                    for r, (W, b) in fits.items():
                        t, ok, f, m, no_hand = sets[r]
                        q = decide(W, b, ok, f, m, margin, check)
                        right, n = right + (q == t).sum(), n + len(t)
                        wrong += ((q != t) & (q != NONE)).sum()
                        parts.append(f"{(q == t).mean():4.0%}, " + " ".join(
                            f"{(q == t)[t == c].mean():.0%}" for c in range(len(LABELS)) if c != NONE and (t == c).any()) + "".join(
                            f", {(decide(W, b, o, g, h, margin, check) != NONE).mean():.0%}" for _, o, g, h in no_hand))
                    print(f"  {margin:6.1f} {pct(right, n):>18s} {wrong / n:6.0%} | " + " | ".join(parts))


if __name__ == "__main__":
    main()
