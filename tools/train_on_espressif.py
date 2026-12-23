"""
train_on_espressif.py - teach Espressif's gesture network our five gestures.

Its network stays as it is; only a small decision layer on top is trained, on what the network sees in our photos.
Each result is for a room the layer was NOT trained on. Nothing leaves the PC and no project file is changed.

    python tools/train_on_espressif.py --tight <img> --frames <img>/source --frames-mirrored

The first run saves the network's outputs (numbers, no photos) in data/espressif_features2.npz; later runs reuse them.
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
VARIANTS = 8                                 # changed copies of each training photo, half of them mirrored
ROOMS = ("hand crops", "full frames")
MAIN, COPY, MIRROR, HIDDEN, HIDDEN_MIRROR = range(5)
# How the hand was found: the normal detector run; the same frame with a lower threshold; or enlarged parts of it
NORMAL, LOW, ZOOM, MISSED = range(4)
LOOKS = ("detector as now", "+ lower threshold on a miss", "+ enlarged parts on a miss")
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
    if not _models:
        p = Pipeline.__new__(Pipeline)
        p.det = EspdlModel(ROOT / "models/espdet_pico_224_224_hand.espdl")
        net = EspdlModel(ROOT / "models/mobilenetv2_0_5_128_128_gesture.espdl")
        k = [n[0] for n in net.nodes].index("GlobalAveragePool")
        net.outputs, net.nodes = [net.nodes[k][1][0]], net.nodes[:k]          # stop before the average over the picture
        _models.update(det=p, net=net)

    def run(crops):
        x = torch.from_numpy(np.stack([(c - MEAN) / STD for c in crops]).transpose(0, 3, 1, 2))
        f = next(iter(_models["net"].run_int(_models["net"].quantize(x)).values()))
        return torch.nn.functional.adaptive_avg_pool2d(f, 2).permute(0, 2, 3, 1).round().numpy().astype(np.int8)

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


def scores(d, W, b, kind, mirror_kind, use_mirror):
    """class scores per photo, optionally averaged with the mirrored crop -> photo numbers, scores"""
    def of(k):
        i = np.nonzero(d["kind"] == k)[0]
        i = i[np.argsort(d["photo"][i])]
        return i, d["f"][i].reshape(len(i), -1).astype(np.float32) @ W.T + b
    i, s = of(kind)
    if use_mirror:
        j, m = of(mirror_kind)
        at = {p: n for n, p in enumerate(d["photo"][j])}
        for n, p in enumerate(d["photo"][i]):
            if p in at:
                s[n] = (s[n] + m[at[p]][FLIP]) / 2
    return i, s


def answer(s, margin):
    """the best gesture, if it beats "none" by the margin"""
    g = s.copy()
    g[:, NONE] = -np.inf
    q = g.argmax(1)
    q[g.max(1) - s[:, NONE] <= margin] = NONE
    return q


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tight")
    ap.add_argument("--frames")
    ap.add_argument("--frames-mirrored", action="store_true")
    ap.add_argument("--cache", default=str(ROOT / "data/espressif_features2.npz"))
    ap.add_argument("--limit", type=int, default=0, help="use only this many random photos (quick try)")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    cache = Path(a.cache)
    if cache.exists():
        print(f"reusing {cache}")
        d = dict(np.load(cache))
    else:
        d = extract(a, cache)
    y, room, kind, how = d["y"], d["room"], d["kind"], d["how"]
    train = np.isin(kind, (MAIN, COPY, MIRROR)) & (how != MISSED)
    if (room == 1).any():
        m = (room == 1) & (kind == MAIN)
        h = (room == 1) & (kind == HIDDEN)
        print("\nfull frames: hand found by " + ", ".join(
            f"{n} {pct((how[m] <= k).sum(), m.sum())}" for k, n in enumerate(LOOKS)))
        print("same frames with the hand painted over: something still taken for a hand by " + ", ".join(
            f"{n} {pct((how[h] <= k).sum(), h.sum())}" for k, n in enumerate(LOOKS)))
    for layer in ("SVM", "CNN"):
        fits = {}
        for test in (0, 1):
            tr = train & (room != test)
            if not tr.any() or not ((room == test) & (kind == MAIN)).any():
                continue
            x = d["f"][tr].reshape(tr.sum(), -1).astype(np.float32)
            t, last = y[tr], d["block"][tr] == 4
            main_only = last & (kind[tr] == MAIN)
            best = 1e-3
            if main_only.any() and (~last).any():         # strength is picked inside the training room
                got = []
                for decay in (1e-4, 1e-3, 1e-2, 1e-1):
                    W, b = fit(x[~last], t[~last], layer, decay)
                    got.append((((x[main_only] @ W.T + b).argmax(1) == t[main_only]).mean(), decay))
                best = max(got)[1]
            fits[test] = fit(x, t, layer, best)
        for mirror in (False, True):
            for lk, name in enumerate(LOOKS):
                print(f"\n=== {layer}, {'normal + mirrored crop' if mirror else 'one crop'}, {name} ===")
                print(f"  {'gesture must beat none by':26s}{'right':>18s}{'wrong':>8s}{'none':>7s}   "
                      + "".join(f"{c:>11s}" for c in LABELS if c != "none") + f"{'false gesture':>16s}")
                for margin in (0.0, 0.1, 0.2, 0.4) if layer == "SVM" else (0.0, 0.5, 1.0, 2.0):
                    total = np.zeros(4, int)
                    for test, (W, b) in fits.items():
                        i, s = scores(d, W, b, MAIN, MIRROR, mirror)
                        k = room[i] == test
                        t, q = y[i][k], np.where(how[i][k] <= lk, answer(s[k], margin), NONE)
                        g = t != NONE
                        right, wrong, n = (g & (q == t)).sum(), (g & (q != t) & (q != NONE)).sum(), g.sum()
                        if test == 0:
                            false = pct((~g & (q != NONE)).sum(), (~g).sum())
                        else:                             # no hand in view: the frame with the hand painted over
                            i, s = scores(d, W, b, HIDDEN, HIDDEN_MIRROR, mirror)
                            z = np.where(how[i] <= lk, answer(s, margin), NONE)
                            false = pct((z != NONE).sum(), len(z))
                        total += (right, wrong, n, 0)
                        print(f"  {ROOMS[test] + f' (unseen), {margin}':26s}{pct(right, n):>18s}{wrong / n:8.0%}"
                              f"{1 - (right + wrong) / n:7.0%}   " + "".join(
                                  f"{((t == c) & (q == t)).sum() / max((t == c).sum(), 1):11.0%}"
                                  for c in range(len(LABELS)) if c != NONE) + f"{false:>16s}")
                    if len(fits) == 2:
                        print(f"  {f'  both together, {margin}':26s}{pct(total[0], total[2]):>18s}{total[1] / total[2]:8.0%}")


if __name__ == "__main__":
    main()
