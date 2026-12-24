"""
live_sim.py - show photos to the real gesture_cam app through a pretend OV2640, in QEMU.

    python tools/live_sim.py DIR              # DIR/<class>/*.jpg|png, DIR/none/ = scenes without a gesture
    python tools/live_sim.py DIR --no-build --look indoor

The app is unchanged (firmware/live_sim includes gesture_cam.ino); only the camera driver is replaced. A scene without a
gesture comes before every gesture, as in real use. Counted is what the app itself reports: "GESTURE <name>".
Looks: clean = the photo as it is. The others are softer, with less contrast and colour, a colour cast and darker
corners, plus fresh noise in every frame: bright 2.5 grey levels (the 40 dB of the OV2640 datasheet), indoor 5, dim 8 at
less than half the brightness. Only 2.5 comes from the datasheet, everything else is an assumption, not measured on a
module. The hand also shakes by up to 2 pixels. QEMU does not run at the speed of the chip unless you add --chip-speed.
"""
import argparse
import re
import struct
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "tools")]
import chip_speed
import simulate
from sim_frames import rgb565

NOISE = {"clean": 0, "bright": 2.5, "indoor": 5, "dim": 8}          # grey levels of 255
CLASSES = ("like", "dislike", "stop", "indexleft", "indexright")


def load(path):
    """the middle of the photo in 4:3, brought down to 320x240"""
    im = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
    h, w = im.shape[:2]
    ch, cw = min(h, w * 3 // 4), min(w, h * 4 // 3)
    y, x = (h - ch) // 2, (w - cw) // 2
    return cv2.resize(im[y:y + ch, x:x + cw], (320, 240), interpolation=cv2.INTER_AREA)


def look(im, kind, seed):
    if kind == "clean":
        return im
    rng = np.random.default_rng(seed)
    x = cv2.GaussianBlur(im, (0, 0), 0.8).astype(np.float32)
    x = (x - 128) * 0.85 + 122                                         # flat contrast
    grey = x @ np.array([0.3, 0.59, 0.11], np.float32)
    x = grey[..., None] + (x - grey[..., None]) * 0.75                 # weak colours
    x *= np.array([[0.95, 1.05, 0.92], [1.10, 1.0, 0.85], [0.92, 1.0, 1.10]][rng.integers(3)], np.float32)   # white balance off
    yy, xx = np.mgrid[-1:1:240j, -1:1:320j]
    x *= (1 - 0.3 * (xx ** 2 + yy ** 2) / 2)[..., None]                # darker corners
    if kind == "dim":
        x *= 0.45
    return x.clip(0, 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("photos")
    ap.add_argument("--look", nargs="+", default=list(NOISE), choices=list(NOISE))
    ap.add_argument("--per-class", type=int, default=8)
    ap.add_argument("--hold", type=int, default=5000, help="milliseconds each picture stays in view")
    ap.add_argument("--fps", type=float, default=12.5, help="frames per second of the pretend sensor")
    ap.add_argument("--cli", default=str(simulate.SIMTOOLS / "arduino-cli"))
    ap.add_argument("--qemu", default=str(simulate.SIMTOOLS / "qemu-system-xtensa"))
    ap.add_argument("--app", default="live_sim", help="built sketch folder in build/sim")
    ap.add_argument("--no-build", action="store_true")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--chip-speed", action="store_true", help="run as fast as a real ESP32-S3 would (chip_speed.py), and report the speed")
    ap.add_argument("--sheet", help="save the first pictures of every look side by side here")
    a = ap.parse_args()
    simulate.OUT.mkdir(parents=True, exist_ok=True)
    if not a.no_build:
        simulate.build(a.cli, "live_sim")
    rng, photos = np.random.default_rng(0), Path(a.photos)             # drawn at random, not picked by hand
    pick = {c: sorted(p for p in (photos / c).glob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png")) for c in (*CLASSES, "none")}
    if not pick["none"] or not any(pick[c] for c in CLASSES):
        sys.exit("need DIR/none and at least one gesture folder")
    todo = [(c, p) for c in CLASSES for p in rng.permutation(pick[c])[:a.per_class]]
    todo = [todo[i] for i in rng.permutation(len(todo))]
    rest = [pick["none"][i % len(pick["none"])] for i in np.concatenate([rng.permutation(len(pick["none"])) for _ in range(9)])]
    show = []
    for k, t in enumerate(todo):
        show += [("none", rest[k]), t]
    n = simulate.PER_RUN // 2 * 2
    speed = chip_speed.arguments(elf=simulate.OUT / a.app / "live_sim.ino.elf") if a.chip_speed else []
    jobs = [(kind, k, show[k:k + n]) for kind in a.look for k in range(0, len(show), n)]

    def run(job):
        kind, k, part = job
        ims = [look(load(p), kind, 1000 + k + i) for i, (_, p) in enumerate(part)]
        head = struct.pack("<4s5I", b"LIVE", len(part), a.hold, int(1000 / a.fps), int(NOISE[kind] * 10), 2).ljust(4096, b"\0")
        log = simulate.qemu(a.qemu, "live_sim", f"{a.app}_{kind}_{k}", "LIVE END|ERR ", 1800 if a.chip_speed else 600, head + b"".join(map(rgb565, ims)), a.app, speed)
        return kind, part, log, ims

    if a.sheet:
        some = [todo[[c for c, _ in todo].index(c)][1] for c in CLASSES if any(c == t for t, _ in todo)]
        cv2.imwrite(a.sheet, cv2.cvtColor(np.vstack([np.hstack([look(load(p), k, i) for i, p in enumerate(some)]) for k in a.look]), cv2.COLOR_RGB2BGR))
    res, ok, fps, slow = {k: [] for k in a.look}, True, [], []
    with ThreadPoolExecutor(a.jobs) as ex:
        for kind, part, log, _ in ex.map(run, jobs):
            if simulate.CRASH.search(log) or "LIVE END" not in log or "SELFTEST PASS" not in log:
                ok = False
                print(f"FAIL {kind}: crash, failed self-test or no end\n{log[-600:]}")
                continue
            for f, ms in re.findall(r"^SPEED ([\d.]+) fps, slowest frame (\d+) ms", log, re.M):
                fps.append(float(f))
                slow.append(int(ms))
            blocks = re.split(r"LIVE PICTURE (\d+) at \d+ ms", log)[1:]
            for i, text in zip(blocks[::2], blocks[1::2]):
                c, p = part[int(i)]
                res[kind].append((c, p.name, re.findall(r"^GESTURE (\w+)", text, re.M), len(re.findall(r"^FRAME ", text, re.M)), text))
    print("\nWhat the app reported (GESTURE ...) for each picture shown to the pretend camera:")
    for kind, rows in res.items():
        print(f"\n=== {kind} ===")
        good = total = 0
        for c in CLASSES:
            mine = [r[2] for r in rows if r[0] == c]
            if mine:
                right = sum(bool(g) and g[0] == c for g in mine)
                good, total = good + right, total + len(mine)
                other = [g[0] for g in mine if g and g[0] != c]
                print(f"  {c:11s} {right}/{len(mine)} right, {sum(not g for g in mine)} not reported" + (f", wrong: {', '.join(other)}" if other else ""))
        empty = [r for r in rows if r[0] == "none"]
        false = [f"{r[2][0]} ({r[1][:12]})" for r in empty if r[2]]
        print(f"  gestures right {good}/{total}, false gestures in {len(false)} of {len(empty)} scenes without one" + (f": {', '.join(false)}" if false else ""))
        print(f"  {np.mean([r[3] for r in rows]):.1f} frames with a hand per picture" + ("" if a.chip_speed else " (emulator speed, not the chip's)"))
    if a.chip_speed and fps:
        print(f"\n=== speed, as the app reports it every 5 seconds ({len(fps)} times) ===")
        print(f"  {np.mean(fps):.1f} frames per second on average, {min(fps):.1f} in the slowest 5 seconds")
        print(f"  slowest single frame {max(slow)} ms = {1000 / max(slow):.1f} frames per second")
    for r in next(iter(res.values()))[:4]:
        print(f"\n--- serial output while showing: {r[0]} ---\n" + "\n".join(x for x in r[4].splitlines() if re.match(r"FRAME|GESTURE", x)))
    print("\n" + ("PASS" if ok else "FAIL") + "  the real app ran through every picture without a crash")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
