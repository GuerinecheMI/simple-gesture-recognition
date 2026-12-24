"""
live_model.py - speed, reaction time and false gestures of the three modes in firmware/gesture_cam/live.h, on paper.

    build/simtools/venv/bin/python tools/live_model.py --photos DIR            # DIR/<class>/*.jpg, as in simulate.py
    build/simtools/venv/bin/python tools/live_model.py                         # the six hands of sim_pictures.py

NOT A MEASUREMENT. It replays what the modes do with ASSUMED durations: hand detector and second look as published by
Espressif for this chip (esp-dl model READMEs: 7.6 + 120.1 + 0.9 and 4.2 + 69.2 + 0.5 ms), the rest estimated. The board
prints the real ones ("SPEED", "REACTION"). The answers come from the Python copy of the pipeline.

Each photo becomes a short film: nothing, the hand slides in, stays and shakes a little, slides out.
"""
import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
WIDEN, DETECT, CNN, LOOK, CAMERA = 8, 129, 55, 74, 80      # ms; WIDEN, CNN (with its crop) and CAMERA are estimates
BOX_MAX_AGE, LOOK_MAX_AGE = 500, 300                       # LiveTiming in live.h
STABLE, STABLE_MS = 3, {"one": 0, "two": 0, "realtime": 200}


def film(im, seed, n=(6, 5, 24, 5, 8)):
    """camera frames as (picture, shown?) and the frame from which the hand is fully in view"""
    rng, out = np.random.default_rng(seed), []
    bg = np.broadcast_to(np.median(im.reshape(-1, 3), 0).astype(np.uint8), im.shape)
    side = rng.choice([-1, 1])

    def moved(dx, dy=0):
        y, x = np.arange(240) - dy, np.arange(320) - dx
        f = im[y.clip(0, 239)][:, x.clip(0, 319)].copy()
        f[:, (x < 0) | (x > 319)] = bg[0, 0]
        return f
    out += [np.array(bg)] * n[0]
    out += [moved(side * 320 * (n[1] - k) // (n[1] + 1)) for k in range(n[1])]
    drift = rng.uniform(-1.5, 1.5, 2)
    out += [moved(*(drift * k + rng.integers(-2, 3, 2)).round().astype(int)) for k in range(n[2])]
    out += [moved(side * 320 * (k + 1) // (n[3] + 1)) for k in range(n[3])]
    out += [np.array(bg)] * n[4]
    return out, n[0] + n[1]


class Steady:
    """live.h"""
    def __init__(self, ms):
        self.ms, self.last, self.n, self.first, self.sent = ms, None, 0, 0, "none"

    def __call__(self, c, t):
        if c != self.last:
            self.n, self.first = 0, t
        self.last, self.n = c, self.n + 1
        if self.n < STABLE or t - self.first < self.ms or c == self.sent:
            return False
        self.sent = c
        return c != "none"


class Brain:
    """the pipeline, remembering what it has already computed"""
    def __init__(self):
        import torch
        from evaluate import decide, second_look, weights
        from pipeline import Pipeline, square_crop
        torch.set_num_threads(1)
        self.labels, self.dec = weights()
        self.look, self.decide, self.crop = second_look(), decide, square_crop
        self.p = Pipeline(ROOT / "models/espdet_pico_224_224_hand.espdl", ROOT / "models/gesture_cnn.espdl", self.labels)

    def start(self, frames):
        self.f, self.m = frames, {}

    def once(self, key, make):
        if key not in self.m:
            self.m[key] = make()
        return self.m[key]

    def box(self, i):
        return self.once(("box", i), lambda: self.p.detect(self.f[i])[0])

    def cnn(self, i, box):
        def make():
            c = self.decide("CNN", *self.dec["CNN"], self.p.features(self.crop(self.f[i], box)), self.labels.index("none"))[0]
            return self.labels[c]
        return self.once(("cnn", i, tuple(box)), make)

    def pick(self, i, box):
        return self.once(("look", i, tuple(box)), lambda: self.labels[self.look.pick(self.look.features(self.f[i], box)[1])[0]])

    def wants(self, c):
        return self.labels.index(c) in self.look.classes


def same_hand(a, b):
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return False
    return 2 * w * h >= (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h


def newest(t, last, n):
    """a frame i is complete at (i + 1) * CAMERA: the newest one after `last`, and when it can be had"""
    i = max(int(t // CAMERA) - 1, last + 1)
    return (i, max(t, (i + 1) * CAMERA)) if i < n else (None, t)


def play(mode, b, n):
    """-> gestures as (name, time, frame), number of answers, end time"""
    steady, events, answers, t, last = Steady(STABLE_MS[mode]), [], 0, 0.0, -1

    def answer(i, c, t):
        if steady(c, i * CAMERA):
            events.append((c, t, i))

    if mode in ("one", "two"):
        free = 0.0                                  # when core 1 has finished the frame before (two cores)
        while (got := newest(t, last, n))[0] is not None:
            last, t = got
            t += WIDEN + DETECT
            box, c, more = b.box(last), "none", 0
            if box is not None:
                c, more = b.cnn(last, box), CNN
                if b.wants(c):
                    c, more = b.pick(last, box), CNN + LOOK
            if mode == "one":
                t += more
                answer(last, c, t)
            else:                                   # the queue holds one frame, so core 0 may have to wait
                begin = max(t, free)
                free = begin + more
                t = begin
                answer(last, c, free)
            answers += 1
        return events, answers, t
    det, box, look = None, None, None               # det: (frame, ready at) of the search that is running
    while (got := newest(t, last, n))[0] is not None:
        last, t = got
        if det and det[1] <= t:
            box, det = (b.box(det[0]), det[0]), None
        if det is None:
            det = (last, t + WIDEN + DETECT)
        c = "none"
        if box and box[0] is not None and (last - box[1]) * CAMERA <= BOX_MAX_AGE:
            c = b.cnn(last, box[0])
            t += CNN
            if b.wants(c):
                if not (look and (last - look[0]) * CAMERA <= LOOK_MAX_AGE and look[1] == c and same_hand(look[2], box[0])):
                    look = (last, c, box[0], b.pick(last, box[0]))
                    t += LOOK
                c = look[3]
            else:
                look = None
        else:
            look = None
        answer(last, c, t)
        answers += 1
    return events, answers, t


def work(items):
    from pipeline import from_rgb565
    from sim_frames import rgb565
    b, out = Brain(), []
    for name, im in items:
        frames, shown = film(im, len(name) + sum(name.encode()))
        b.start([from_rgb565(rgb565(f)) for f in frames])
        out.append((name, shown, {m: play(m, b, len(frames)) for m in STABLE_MS}))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--photos")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    from sim_pictures import pictures
    from simulate import photos
    ims = photos(Path(a.photos)) if a.photos else {f"{n}/hands.png": im for n, im in pictures().items()}
    items = list(ims.items())
    with ProcessPoolExecutor(a.workers) as ex:
        res = sum(ex.map(work, [items[i::4 * a.workers] for i in range(4 * a.workers)]), [])
    hands = [r for r in res if not r[0].startswith("none/")]
    other = [r for r in res if r[0].startswith("none/")]
    print("Estimated, not measured. Each photo is one short film.\n"
          "mode      answers/s | right gesture reported | also a wrong one | seconds until reported: half / 90% | wrong in 'none' films")
    for m in STABLE_MS:
        wait, wrong = [], 0
        for name, shown, r in hands:
            c = name.split("/")[0]
            t = [e[1] for e in r[m][0] if e[0] == c]
            wait += [t[0] / 1000 - shown * CAMERA / 1000] if t else []
            wrong += any(e[0] != c for e in r[m][0])
        rate = sum(r[2][m][1] for r in res) / sum(r[2][m][2] for r in res) * 1000
        q = f"{np.median(wait):.2f} / {np.quantile(wait, 0.9):.2f}" if wait else "-"
        print(f"{m:9s} {rate:9.1f} | {len(wait):4d} of {len(hands):4d}           | {wrong:4d}             | {q:34s} | "
              f"{sum(bool(r[m][0]) for _, _, r in other)} of {len(other)}")


if __name__ == "__main__":
    main()
