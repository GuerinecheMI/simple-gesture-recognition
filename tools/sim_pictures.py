"""
sim_pictures.py - writes firmware/sim_test/pictures.bin.gz, the pictures that the PlatformIO build of sim_test carries.

    build/simtools/venv/bin/python tools/sim_pictures.py

One picture per gesture, from the hands in firmware/sim_test/hands.png. They were picked because they are recognised:
they show that the firmware works, not how good it is. There is no sideways pointing hand on that sheet, so "one" is
turned on its side; at other sizes that hand is often mistaken for another gesture.
"""
import gzip
import struct
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "tools")]
from sim_frames import H, W, hand, rgb565

OUT = ROOT / "firmware/sim_test/pictures.bin.gz"
# name: (hand, size, quarter turns counter-clockwise). Left is the person's left: the right of the picture.
PICTURES = {"like": ("like", 200, 0), "dislike": ("dislike", 200, 0), "stop": ("five", 200, 0),
            "indexleft": ("one", 200, -1), "indexright": ("one", 230, 1), "none": ("two", 200, 0)}


def pictures():
    out = {}
    for name, (which, size, turns) in PICTURES.items():
        im = np.full((H, W, 3), (190, 190, 186), np.uint8)
        y, x = (H - size) // 2, (W - size) // 2
        im[y:y + size, x:x + size] = np.rot90(hand(which, size), turns)
        out[name] = im
    return out


def main():
    from evaluate import weights
    from pipeline import Pipeline
    p = Pipeline(ROOT / "models/espdet_pico_224_224_hand.espdl", ROOT / "models/gesture_cnn.espdl", weights()[0])
    ims = pictures()
    head = struct.pack("<4s3Ii2I", b"SIMF", len(ims), 0, 0, p.cls.exp["input"], 0, 0).ljust(4096, b"\0")    # see sim_test.ino
    OUT.write_bytes(gzip.compress(head + b"".join(map(rgb565, ims.values())), 9, mtime=0))
    print(f"{OUT.relative_to(ROOT)}: {', '.join(ims)} ({OUT.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
