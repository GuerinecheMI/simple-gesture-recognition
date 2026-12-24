"""
chip_speed.py - lets the emulated ESP32-S3 run at the speed of the real one, and checks how well that works.

    python tools/chip_speed.py DIR        # DIR: models/ of espressif/esp-dl at tag v3.3.11

QEMU alone is faster or slower than the chip, depending on the PC. tools/timing/s3_timing.c counts what every instruction
and every access to the slow memory would cost and sets QEMU's clock accordingly, so millis() in the firmware is right.
The two free numbers (BOARD: cpi, wait) were chosen so that networks take as long as Espressif measured on real chips,
with one core and with two; this script repeats that comparison. Used by live_sim.py --chip-speed.
Not in the model: camera transfers, interrupts of other drivers, and the finer points of the processor's pipeline.
"""
import argparse
import re
import struct
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "tools")]
import simulate

PLUGIN = simulate.SIMTOOLS.parent / "s3_timing.so"
BOARD = dict(cpi=1, wait=85, dsize=32768, dline=32, isize=16384, iline=32)           # caches as the Arduino core sets them up
ESPRESSIF = dict(BOARD, dsize=65536, dline=64, isize=32768)                          # as in Espressif's own examples
# milliseconds on a real ESP32-S3, from the README files of esp-dl v3.3.11, the version inside espdlx 1.2.0
MEASURED = {("hand_detect/models/s3/espdet_pico_224_224_hand.espdl", 1): 123.6,
            ("hand_gesture_recognition/models/s3/mobilenetv2_0_5_128_128_gesture.espdl", 1): 115.4,
            ("human_face_detect/models/s3/human_face_detect_msr_s8_v1.espdl", 1): 33.1,
            ("human_face_detect/models/s3/human_face_detect_mnp_s8_v1.espdl", 1): 5.8,
            ("cat_detect/models/s3/espdet_pico_224_224_cat.espdl", 1): 123.9,
            ("pedestrian_detect/models/s3/pedestrian_detect_pico_s8_v1.espdl", 1): 118.3,
            ("imagenet_cls/models/s3/imagenet_cls_mobilenetv2_s8_v1.espdl", 1): 1309.5,
            ("imagenet_cls/models/s3/imagenet_cls_mobilenetv2_s8_v1.espdl", 2): 867.0}


def arguments(settings=BOARD, elf=None):
    """QEMU arguments. elf: the function simRender() in it takes no time, it only makes up the camera pictures"""
    src = ROOT / "tools/timing/s3_timing.c"
    if not PLUGIN.exists() or PLUGIN.stat().st_mtime < src.stat().st_mtime:
        glib = subprocess.run(["pkg-config", "--cflags", "glib-2.0"], capture_output=True, text=True, check=True).stdout.split()
        subprocess.run(["gcc", "-O2", "-shared", "-fPIC", *glib, "-I", str(simulate.SIMTOOLS.parent / "qemu-src/include/qemu"),
                        "-o", str(PLUGIN), str(src), "-lm"], check=True)
    s = dict(settings)
    if elf:
        nm = next((simulate.SIMTOOLS.parent / "arduino").glob("packages/esp32/tools/*/*/bin/xtensa-esp32s3-elf-nm"))
        for line in subprocess.run([str(nm), "-S", str(elf)], capture_output=True, text=True, check=True).stdout.splitlines():
            p = line.split()
            if len(p) == 4 and p[3] == "simRender":
                s.update(free=int(p[0], 16), freeend=int(p[0], 16) + int(p[1], 16))
        assert "free" in s, "simRender not found"
    return ["-plugin", ",".join([str(PLUGIN), *(f"{k}={v}" for k, v in s.items())])]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("models")
    ap.add_argument("--cli", default=str(simulate.SIMTOOLS / "arduino-cli"))
    ap.add_argument("--qemu", default=str(simulate.SIMTOOLS / "qemu-system-xtensa"))
    ap.add_argument("--no-build", action="store_true")
    a = ap.parse_args()
    simulate.OUT.mkdir(parents=True, exist_ok=True)
    if not a.no_build:
        simulate.build(a.cli, "speed_test")
    files = {Path(f).stem[:23]: f for f, _ in MEASURED}
    print("network                   cores   emulator   real chip")
    worst = 0
    for group in ([n for n in files if "imagenet" not in n], [n for n in files if "imagenet" in n]):     # 4 MB at a time
        head, body = struct.pack("<4sI", b"SPEE", len(group)), b""
        for n in group:
            b = (Path(a.models) / files[n]).read_bytes()
            head += struct.pack("<24sII", n.encode(), 65536 + len(body), len(b))
            body += b.ljust((len(b) + 65535) // 65536 * 65536, b"\xff")
        log = simulate.qemu(a.qemu, "speed_test", "speed_test", "SPEED DONE", 600, head.ljust(65536, b"\0") + body,
                            args=arguments(ESPRESSIF))
        for n, cores, us in re.findall(r"^SPEED (\S+) (\d) (\d+)", log, re.M):
            real = MEASURED.get((files[n], int(cores)))
            if real:
                e = int(us) / 1000 / real - 1
                worst = max(worst, abs(e))
                print(f"{n:25s} {cores}     {int(us) / 1000:7.1f} ms  {real:7.1f} ms  {e:+.0%}", flush=True)
    print(("PASS" if 0 < worst < 0.08 else "FAIL") + f"  largest difference {worst:.0%}")
    return 0 if 0 < worst < 0.08 else 1


if __name__ == "__main__":
    sys.exit(main())
