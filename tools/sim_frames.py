"""
sim_frames.py - 320x240 RGB565 test frames for tools/simulate.py.

Hands are cut from firmware/sim_test/hands.png (see firmware/sim_test/SOURCES.md) and pasted on plain
backgrounds. The frames check that firmware and Python agree; they say nothing about accuracy.
"""
from pathlib import Path

import cv2
import numpy as np

W, H = 320, 240
SHEET = Path(__file__).resolve().parent.parent / "firmware/sim_test/hands.png"
HANDS = dict(one=(58, 84), two=(342, 84), three=(614, 82), four=(894, 81), five=(1184, 80),
             like=(156, 460), ok=(459, 458), call=(762, 455), dislike=(1065, 455))    # top left corners


def hand(name, size):
    x, y = HANDS[name]
    im = cv2.cvtColor(cv2.imread(str(SHEET), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    return cv2.resize(im[y + 4:y + 258, x + 4:x + 258], (size, size), interpolation=cv2.INTER_AREA)


def paste(items, bg=(190, 190, 186)):
    """items: (hand, size, left, top); parts outside the frame are cut off"""
    im = np.full((H, W, 3), bg, np.uint8)
    for name, size, x, y in items:
        x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + size, W), min(y + size, H)
        im[y0:y1, x0:x1] = hand(name, size)[y0 - y:y1 - y, x0 - x:x1 - x]
    return im


def rgb565(im):
    """bytes as the OV2640 driver delivers them: high byte first"""
    r, g, b = (im[..., i].astype(np.uint16) for i in range(3))
    return (((r >> 3) << 11) | ((g >> 2) << 5) | (b >> 3)).astype(">u2").tobytes()


def frames():
    """{name: RGB image}, in a fixed order"""
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[:H, :W]
    f = {"black": np.zeros((H, W, 3), np.uint8), "white": np.full((H, W, 3), 255, np.uint8),
         "grey": np.full((H, W, 3), 114, np.uint8), "noise": rng.integers(0, 256, (H, W, 3), np.uint8),
         "gradient": np.stack([xx * 255 // (W - 1), yy * 255 // (H - 1), (xx + yy) % 256], -1).astype(np.uint8),
         "checker": np.repeat(((xx // 8 + yy // 8) % 2 * 255)[..., None], 3, -1).astype(np.uint8)}
    for n in HANDS:
        f[f"hand_{n}"] = paste([(n, 200, 60, 20)])
    # hands cut off by each edge and corner
    for n in ("five", "like"):
        for edge, (x, y) in dict(left=(-70, 20), right=(190, 20), top=(60, -80), bottom=(60, 110),
                                 topleft=(-60, -60), bottomright=(180, 100)).items():
            f[f"{edge}_{n}"] = paste([(n, 200, x, y)])
    for s in (100, 60, 40, 28, 18):
        f[f"small{s}"] = paste([("five", s, 150, 90)])
    f["large"] = paste([("five", 400, -60, -70)])
    f["two_hands"] = paste([("five", 150, 5, 45), ("like", 150, 165, 45)])
    f["four_hands"] = paste([("one", 115, 10, 3), ("ok", 115, 180, 3), ("call", 115, 10, 122), ("five", 115, 180, 122)])
    # fading contrast walks the score across the detection threshold
    base = paste([("like", 160, 80, 40)]).astype(float)
    for c in (50, 30, 24, 20, 17, 14, 11, 8, 6, 4):
        f[f"contrast{c}"] = (128 + (base - 128) * c / 100).round().astype(np.uint8)
    for s in (10, 20, 40, 60, 90):
        f[f"noisy{s}"] = np.clip(base + rng.normal(0, s, base.shape), 0, 255).astype(np.uint8)
    f["dark"] = (base * 0.12).astype(np.uint8)
    f["threshold"] = paste([("five", 34, 80, 40)])    # best score 0.148: below 0.15, but the int8 threshold rounds down to it
    return f


# crop + CNN on given boxes, without the detector: every edge and corner, tiny, empty, whole frame, upside down
FORCED = [(n, b) for n in ("hand_five", "noise") for b in (
    (0, 0, 319, 239), (0, 80, 60, 160), (260, 80, 319, 160), (100, 0, 180, 50), (100, 190, 180, 239),
    (0, 0, 0, 0), (319, 0, 319, 0), (0, 239, 0, 239), (319, 239, 319, 239), (160, 120, 161, 121),
    (100, 100, 112, 112), (50, 60, 126, 136), (50, 60, 127, 137), (0, 0, 319, 10), (10, 0, 12, 239), (120, 100, 100, 90))]
# flat and low-contrast crops, on both sides of the contrast floor in cropToInput(): inside the frame, the whole
# frame with its black surround, a small flat patch, and a corner that is mostly outside
FORCED += [(n, b) for n in ("black", "white", "grey", "checker", "gradient", "dark", "contrast50", "contrast30", "contrast24",
                            "contrast20", "contrast17", "contrast14", "contrast11", "contrast8", "contrast6", "contrast4")
           for b in ((60, 30, 220, 190), (0, 0, 319, 239), (100, 100, 140, 140), (300, 200, 319, 239))]
# longest sides where side * CROP_SCALE (1.40) lands on a whole number and float32 and double round differently
FORCED += [("hand_five", (70, 30, 70 + n, 30 + n)) for n in (45, 85, 90, 165, 170, 175, 180)]
