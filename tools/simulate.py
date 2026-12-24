"""
simulate.py - run the real firmware code in Espressif's QEMU and compare it with the Python pipeline.

    python tools/simulate.py                     # build, run, compare; exit code 1 on any difference
    python tools/simulate.py --no-build          # reuse build/sim
    python tools/simulate.py --soak 20           # longer memory test
    python tools/simulate.py --pio               # the same with PlatformIO's build (platformio.ini) instead of arduino-cli's
    python tools/simulate.py --camera-look       # clean pictures and the same with an OV2640-like look (camera_look.py)
    python tools/simulate.py --photos DIR        # feed photos as camera frames: DIR/<class>/*.jpg (or png)

tools/setup_sim.sh installs what this needs (Linux x86_64) in build/simtools. QEMU must have tools/qemu-esp32s3.patch:
Espressif's 20261109 release computes the detector's score layers wrongly.
"""
import argparse
import re
import struct
import subprocess
import sys
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "tools")]
FW, OUT, SIMTOOLS = ROOT / "firmware", ROOT / "build/sim", ROOT / "build/simtools/bin"
FQBN = "esp32:esp32:esp32s3:PSRAM=opi,PartitionScheme=custom,FlashSize=8M,CDCOnBoot=default"
FLASH_SIZE, FRAMES_ADDR, FRAME_BYTES = 8 << 20, 0x400000, 320 * 240 * 2
STEP_MS = 80              # the camera's time per frame, estimated: 400,000 clocks at 10 MHz * 2 / 4 (esp32-camera, ov2640.c)
PER_RUN = (FLASH_SIZE - FRAMES_ADDR - 4096) // FRAME_BYTES
OUTPUTS = ("score0", "box0", "score1", "box1", "score2", "box2")
CRASH = re.compile(r"Guru Meditation|Backtrace:|abort\(\)|assert failed|rst:0x(?!1 )|CORRUPT HEAP|Stack canary")


def build(cli, sketch):
    out = OUT / sketch
    subprocess.run([cli, "compile", "--fqbn", FQBN, "--output-dir", str(out), "--build-property",
                    f"compiler.cpp.extra_flags=-I{FW / 'gesture_cam'}", str(FW / sketch)], check=True)


def built(sketch, pio):
    """(app, whole flash image) of a sketch"""
    if pio:
        return tuple(ROOT / ".pio/build" / sketch / f for f in ("firmware.bin", "firmware.merged.bin"))
    return tuple(OUT / sketch / f"{sketch}.ino{f}" for f in (".bin", ".merged.bin"))


def qemu(exe, files, name, until, timeout, extra=b""):
    """boot a sketch, files from built(), with extra bytes at FRAMES_ADDR; returns the serial output"""
    app = files[0].stat().st_size
    assert files[0].read_bytes() in files[1].read_bytes(), f"{files[1]} is older than {files[0]}: build again"
    assert 0x10000 + app <= FRAMES_ADDR, "the app reaches into the test frames: raise FRAMES_ADDR here and in sim_test.ino"
    flash = bytearray(files[1].read_bytes()[:FRAMES_ADDR])
    flash += b"\xff" * (FRAMES_ADDR - len(flash)) + extra
    flash += b"\xff" * (FLASH_SIZE - len(flash))
    img, log = OUT / f"{name}.bin", OUT / f"{name}.log"
    img.write_bytes(flash)
    log.write_bytes(b"")
    p = subprocess.Popen([exe, "-M", "esp32s3", "-m", "8M", "-display", "none", "-monitor", "none", "-no-reboot",
                          "-drive", f"file={img},if=mtd,format=raw",
                          "-global", "driver=ssi_psram,property=is_octal,value=true",
                          "-serial", f"file:{log}"], stdin=subprocess.DEVNULL)
    t0 = time.time()
    text = ""
    try:
        while time.time() - t0 < timeout and p.poll() is None:
            time.sleep(0.5)
            text = log.read_text(errors="replace")
            if re.search(until, text) or CRASH.search(text):
                time.sleep(3)              # anything that goes wrong right afterwards should be seen too
                break
    finally:
        p.kill()
        p.wait()
        img.unlink()
    return log.read_text(errors="replace")


class Check:
    """collects PASS / FAIL per stage"""
    def __init__(self):
        self.n, self.bad = {}, {}

    def __call__(self, stage, what, ok, detail=""):
        self.n[stage] = self.n.get(stage, 0) + 1
        if not ok:
            self.bad.setdefault(stage, []).append(f"{what}: {detail}")

    def report(self):
        for s, n in self.n.items():
            b = self.bad.get(s, [])
            print(f"{'FAIL' if b else 'PASS'}  {s}: {n - len(b)}/{n}")
            for line in b[:12]:
                print("        " + line)
        return not self.bad


def parse(log):
    d = {}
    for line in re.findall(r"^SIM (.*?)\r?$", log, re.M):
        k, *v = line.split()
        d.setdefault(k, []).append(v)
    return d


def by_id(rows):
    return {int(r[0]): r[1:] for r in rows or []}


def compare(d, names, raws, forced, p, look, dec, labels, check):
    from evaluate import decide
    from pipeline import DET_THR, from_rgb565, level, square_crop
    none = labels.index("none")

    def cnn(kind, i, what, cam, box):
        crop = square_crop(cam, box)
        q = p.cls.quantize(level(crop).transpose(2, 0, 1)[None])
        want = f"{zlib.crc32(q[0].permute(1, 2, 0).numpy().astype(np.int8).tobytes()):08x}"
        got = by_id(d.get(f"{kind}_CROP")).get(i, ["missing"])[0]
        check("crop (96x96x3 int8, CRC)", what, got == want, f"firmware {got}, python {want}")
        f = p.features(crop)
        g = np.array(by_id(d.get(f"{kind}_FEAT")).get(i, []), float)
        same = g.shape == f.shape and np.array_equal(g, f)
        check("CNN features (128 values)", what, same,
              f"{(g != f).sum()} differ, largest {np.abs(g - f).max():.6f}" if g.shape == f.shape else "missing")
        r = by_id(d.get(f"{kind}_DECIDE")).get(i, ["missing", "nan", "missing", "nan"])
        final = []
        for k, layer in enumerate(("CNN", "SVM")):
            c, conf = decide(layer, *dec[layer], f, none)
            check(f"{layer} decision (label, value within 1e-5)", what,
                  r[2 * k] == labels[c] and abs(float(r[2 * k + 1]) - conf) < 1e-5,
                  f"firmware {r[2 * k]} {r[2 * k + 1]}, python {labels[c]} {conf:.6f}")
            final.append(c)
        x, f = look.features(cam, box)
        picked, s = look.pick(f)
        v = by_id(d.get(f"{kind}_LOOK")).get(i, ["missing"] * 8)
        for stage, g, want in (("second look: crop (128x128x3 int8, CRC)", v[0], f"{zlib.crc32(x.tobytes()):08x}"),
                               ("second look: network output (5120 values, CRC)", v[1], f"{zlib.crc32(f.tobytes()):08x}")):
            check(stage, what, g == want, f"firmware {g}, python {want}")
        # 5120 float additions on the board against double here
        check("second look: choice and scores within 1e-3", what, v[2] == labels[picked] and
              np.abs(np.array(v[3:-2], float) - s).max() < 1e-3, f"firmware {v[2:-2]}, python {labels[picked]} {s.round(4)}")
        want = [labels[picked if c in look.classes else c] for c in final]
        check("final answer (CNN and SVM)", what, v[-2:] == want, f"firmware {v[-2:]}, python {want}")
        return [v[-2], r[1], v[-1], r[3]]

    for i, (name, raw) in enumerate(zip(names, raws)):
        cam = from_rgb565(raw)
        check("frame bytes (CRC)", name, by_id(d.get("FRAME")).get(i) == [f"{zlib.crc32(raw):08x}"], "corrupted in flash")
        box, score = p.detect(cam)
        if name == "threshold":
            check("threshold frame sits on the rounding edge", name, box is not None and score < DET_THR,
                  f"python score {score:.6f}: retune it in sim_frames.py")
        want = [f"{zlib.crc32(p.raw[o][0].permute(1, 2, 0).numpy().astype(np.int8).tobytes()):08x}" for o in OUTPUTS]
        got = by_id(d.get("DETOUT")).get(i, [])
        check("detector network (6 output tensors, CRC)", name, got == want,
              "differs in " + " ".join(o for o, a, b in zip(OUTPUTS, got, want) if a != b))
        r = by_id(d.get("DET")).get(i, ["missing"])
        py = ["none"] if box is None else [f"{score:.6f}", *map(str, box)]
        same = r == py or len(r) == len(py) == 5 and r[1:] == py[1:] and abs(float(r[0]) - score) < 2e-6
        check("detector result (box, score)", name, same, f"firmware {' '.join(r)}, python {' '.join(py)}")
        line = f"  {name:18s} firmware: {' '.join(r)}"
        if len(r) == 5:                       # crop and CNN are judged on the firmware's own box
            v = cnn("DET", i, name, cam, [int(x) for x in r[1:]])
            line += f" | cnn {v[0]} {float(v[1]):.2f} | svm {v[2]} {float(v[3]):+.2f}"
        print(line + f" | {'same' if same else 'python: ' + ' '.join(py)}")
    for i, (fr, box) in enumerate(forced):
        cnn("BOX", i, f"{names[fr]} {box}", from_rgb565(raws[fr]), box)


def soak(d, passes, check):
    rows = [list(map(int, r)) for r in d.get("HEAP", [])]
    for n, internal, block, psram, pblock in rows:
        print(f"  after {n:4d} frames: internal free {internal} (largest block {block}), PSRAM free {psram} (largest {pblock})")
    check("memory: free heap and PSRAM equal after every pass", "soak",
          len(rows) == passes > 1 and all(r[1:] == rows[0][1:] for r in rows), str(rows))
    n, changed = d.get("SOAK", [["0", "missing"]])[0]
    print(f"  {n} consecutive frames, results that changed: {changed}; loop task stack never used:",
          d.get("STACK", [["?"]])[0][0], "bytes")
    check("same results on every pass", "soak", changed == "0", changed)


def live_steps(names):
    """the live test: camera frames in a row as (picture, dx, dy), one every STEP_MS"""
    i, out = {n: k for k, n in enumerate(names)}, []
    def show(name, n, x0=0, x1=0):
        out.extend((i[name], round(x0 + (x1 - x0) * k / max(n - 1, 1)) + (k % 3 - 1), k * 2 % 5 - 2) for k in range(n))
    show("empty", 4)
    show("like", 7, 300, 0)              # comes in from the side
    show("like", 12, 0, 25)              # drifts
    show("stop", 12, 25, -10)            # another gesture without leaving
    show("none", 8)
    show("dislike", 12, 0, 30)
    show("dislike", 6, 30, 310)          # leaves
    show("empty", 5)
    show("indexleft", 14, -15, 15)
    return out


def live(d, steps, check):
    """two cores against one, and the realtime mode against both"""
    rows, events, ends = ({}, {}, {})
    for m, n, *v in d.get("LIVE", []):
        rows.setdefault(m, {})[int(n)] = v
    for m, label, n, since in d.get("EVENT", []):
        events.setdefault(m, []).append((label, int(n), int(since)))
    for m, *v in d.get("LIVEEND", []):
        ends[m] = list(map(int, v))
    one = rows.get("one", {})
    print(f"  {len(steps)} camera frames, one every {STEP_MS} ms; the emulator's clock is slowed "
          f"{d.get('SLOW', [['?']])[0][0]} times for the realtime mode")
    for m, (answers, detections, looks, left, errors, most, internal, psram) in ends.items():
        print(f"  {m:10s} {answers:3d} answers, {detections:3d} hand searches, {looks:2d} second looks, at most {most} frames "
              f"in use, free memory {internal} + {psram} | gestures: " + ", ".join(f"{l} (frame {n})" for l, n, _ in events.get(m, [])))
        check("live: every camera frame handed back once", m, left == errors == 0 and most <= 3, f"{left} kept, {errors} twice, {most} in use")
    check("live: one core answers every frame", "one", sorted(one) == list(range(len(steps))), str(len(one)))
    for m in ("two", "two_b"):
        for n in range(len(steps)):
            check("live: two cores give the same answer as one, frame by frame", f"{m} frame {n}",
                  n in one and rows.get(m, {}).get(n) == one[n], f"{rows.get(m, {}).get(n)} instead of {one.get(n)}")
    want = [e[0] for e in events.get("one", [])]
    check("live: gestures of the test sequence (one core)", "one", want == ["like", "stop", "dislike", "indexleft"], str(want))
    for m in ("two", "two_b", "realtime", "realtime_b"):
        got = [e[0] for e in events.get(m, [])]
        check("live: same gestures as one core", m, got == want != [], f"{got} instead of {want}")
    for m in ("two", "realtime"):
        a, b = ends.get(m, [0])[-2:], ends.get(m + "_b", [1])[-2:]
        check("live: free memory the same after a second run", m, a == b, f"{a} then {b}")


def photos(folder):
    """{class/file: 320x240 RGB}: the middle of each photo in the camera's 4:3 shape, brought down to its resolution"""
    import cv2
    out = {}
    for f in sorted(p for p in folder.glob("*/*") if p.suffix.lower() in (".jpg", ".jpeg", ".png")):
        im = cv2.cvtColor(cv2.imread(str(f)), cv2.COLOR_BGR2RGB)
        h, w = im.shape[:2]
        ch, cw = min(h, w * 3 // 4), min(w, h * 4 // 3)
        y, x = (h - ch) // 2, (w - cw) // 2
        out[f"{f.parent.name}/{f.stem[:10]}"] = cv2.resize(im[y:y + ch, x:x + cw], (320, 240), interpolation=cv2.INTER_AREA)
    if not out:
        sys.exit(f"no photos in {folder}/<class>/")
    return out


def tally(names, answers, labels):
    """what the emulated board answered, by true class"""
    print("\nanswers of the emulated board, photo by photo class (no hand found counts as none):")
    for k, layer in enumerate(("CNN", "SVM")):
        right = total = false = empty = 0
        for c in labels:
            mine = [answers.get(n, ("none", "none"))[k] for n in names if n.split("/")[0] == c]
            if not mine:
                continue
            print(f"  {layer} {c:11s} {mine.count(c):3d}/{len(mine)} right   " + ", ".join(
                f"{mine.count(x)} {x}" for x in labels if x != c and mine.count(x)))
            if c == "none":
                false, empty = len(mine) - mine.count(c), len(mine)
            else:
                right, total = right + mine.count(c), total + len(mine)
        print(f"  {layer}: gestures right {right}/{total} = {right / max(total, 1):.1%}, false gestures {false}/{empty}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cli", default=str(SIMTOOLS / "arduino-cli"))
    ap.add_argument("--qemu", default=str(SIMTOOLS / "qemu-system-xtensa"))
    ap.add_argument("--pio", nargs="?", const="pio", metavar="EXE", help="build with PlatformIO (default command: pio)")
    ap.add_argument("--no-build", action="store_true")
    ap.add_argument("--soak", type=int, default=4, metavar="PASSES", help="memory test: passes over the first 27 frames")
    ap.add_argument("--photos", metavar="DIR", help="use these photos as camera frames")
    ap.add_argument("--camera-look", action="store_true", help="add an OV2640-like version of every picture; without "
                    "--photos it uses the six pictures of sim_pictures.py")
    ap.add_argument("--timeout", type=int, default=1800, help="seconds per QEMU run")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if not a.no_build and a.pio:
        subprocess.run([a.pio, "run", "-e", "sim_test", "-e", "gesture_cam"], cwd=ROOT, check=True)
    elif not a.no_build:
        for s in ("sim_test", "gesture_cam"):
            build(a.cli, s)

    from camera_look import LOOKS, with_looks
    from evaluate import second_look, weights
    from pipeline import Pipeline
    from sim_frames import FORCED, frames, rgb565
    from sim_pictures import pictures
    labels, dec = weights()
    look = second_look()
    p = Pipeline(ROOT / "models/espdet_pico_224_224_hand.espdl", ROOT / "models/gesture_cnn.espdl", labels)
    if a.photos:
        ims = photos(Path(a.photos))
    elif a.camera_look:
        ims = {f"{n}/hands.png": im for n, im in pictures().items()}
    else:
        ims = frames()
    fr = {n: rgb565(im) for n, im in (with_looks(ims) if a.camera_look else ims).items()}
    names = list(fr)
    batches = [names[i:i + PER_RUN] for i in range(0, len(names), PER_RUN)]
    # the forced boxes run in the batch that holds their frame, the memory test in the batch with most hands
    forced = [[(b.index(n), box) for n, box in FORCED if n in b and not (a.photos or a.camera_look)] for b in batches]

    steps = [[] for _ in batches]
    if not (a.photos or a.camera_look):         # the live test: a run of its own
        ims = {**pictures(), "empty": np.full((240, 320, 3), (190, 190, 186), np.uint8)}
        fr.update({"live/" + n: rgb565(im) for n, im in ims.items()})
        batches.append(["live/" + n for n in ims])
        forced.append([])
        steps.append(live_steps(ims))

    def image(k):
        head = struct.pack("<4s3Ii2I", b"SIMF", len(batches[k]), len(forced[k]), 0 if k else a.soak, p.cls.exp["input"],
                           len(steps[k]), STEP_MS)
        head += b"".join(struct.pack("<5i", f, *b) for f, b in forced[k])
        head += b"".join(struct.pack("<3i", *s) for s in steps[k])
        assert len(head) <= 4096
        return head.ljust(4096, b"\0") + b"".join(fr[n] for n in batches[k])

    check, answers = Check(), {}
    with ThreadPoolExecutor(4) as ex:
        cam = ex.submit(qemu, a.qemu, built("gesture_cam", a.pio), "gesture_cam", "ERR|READY", 180)
        runs = [ex.submit(qemu, a.qemu, built("sim_test", a.pio), f"sim_test_{k}", "SIM DONE|SIM ERR", a.timeout, image(k))
                for k in range(len(batches))]
    for k, r in enumerate(runs):
        d = parse(r.result())
        print(f"\nrun {k}: {len(batches[k])} frames, {len(forced[k])} given boxes (log: {OUT / f'sim_test_{k}.log'})")
        check("no crash, run completed", f"run {k}", "DONE" in d and not CRASH.search(r.result()), r.result()[-400:])
        check("selfTest()", f"run {k}", d.get("SELFTEST") == [["PASS"]], str(d.get("SELFTEST")))
        compare(d, batches[k], [fr[n] for n in batches[k]], forced[k], p, look, dec, labels, check)
        answers.update({batches[k][i]: r[-2:] for i, r in by_id(d.get("DET_LOOK")).items()})
        if steps[k]:
            live(d, steps[k], check)
        if k == 0 and a.soak:
            soak(d, a.soak, check)
    if a.photos or a.camera_look:
        for look in ("clean", *LOOKS) if a.camera_look else (None,):
            if look:
                print(f"\n===== {look} =====")
            tally([n for n in names if not look or look == (n.split("~") + ["clean"])[1]], answers, labels)
    log = cam.result()
    print("\ngesture_cam without a camera:")
    print("\n".join("  " + x for x in log.splitlines() if re.search(r"SELFTEST|ERR|camera|READY", x)))
    check("gesture_cam stops at camera init, no crash", "boot", "SELFTEST PASS" in log and "ERR camera init" in log
          and not CRASH.search(log), log[-400:])
    print()
    ok = check.report()
    print("\nEmulated, so not covered: camera and image quality, pins, real speed, power.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
