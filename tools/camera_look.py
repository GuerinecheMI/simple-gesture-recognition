"""
camera_look.py - makes a clean picture look more like one from the board's OV2640 camera.

    build/simtools/venv/bin/python tools/camera_look.py      # writes docs/camera_look.png from the hands in hands.png

An APPROXIMATION: nobody measured the camera of this project. The two noise figures (S/N 40 dB, dynamic range
50 dB) are what a web search gives for the OV2640 datasheet, not checked against the original; blur, dark corners, colour
cast, contrast and saturation are assumed values. Size and pixel format
(320x240, RGB565) are exact, they are added afterwards by sim_frames.rgb565().
"""
import sys
import zlib
from pathlib import Path

import cv2
import numpy as np

SIGNAL_NOISE, FLOOR = 10 ** (-40 / 20), 10 ** (-50 / 20)       # of full scale: noise at full light, and in the dark
BLUR, CORNERS, CONTRAST, SATURATION = 0.7, 0.35, 0.88, 0.80    # pixels; light lost in the corners; factors
# colour gain (R, G, B) of an automatic white balance that is slightly off, and the light on the sensor
LOOKS = {"green": ((0.94, 1.06, 0.95), 0.80), "warm": ((1.10, 1.00, 0.84), 0.80), "dim": ((1.03, 1.02, 0.92), 0.12)}


def camera_look(im, look, seed=0):
    """320x240 RGB -> the same picture through the assumed camera; the same seed gives the same noise"""
    gain, light = LOOKS[look]
    rng = np.random.default_rng([seed, zlib.crc32(look.encode())])
    h, w = im.shape[:2]
    y, x = np.mgrid[:h, :w]
    r2 = ((x - w / 2) ** 2 + (y - h / 2) ** 2) / (w * w / 4 + h * h / 4)
    v = (im / 255.0) ** 2.2 * (1 - CORNERS * r2)[..., None] * light                # light that reaches the sensor
    v = cv2.GaussianBlur(v, (0, 0), BLUR)
    v = v + rng.normal(size=v.shape) * np.sqrt(FLOOR ** 2 + SIGNAL_NOISE ** 2 * v)
    v = v * gain * min(0.8 / light, 4)                                              # the sensor amplifies at most so much
    v = np.clip(v, 0, 1) ** (1 / 2.2)
    grey = v @ [0.299, 0.587, 0.114]
    v = grey[..., None] + (v - grey[..., None]) * SATURATION
    v = 0.5 * (1 - CONTRAST) + v * CONTRAST if light > 0.5 else v * CONTRAST
    return (np.clip(v, 0, 1) * 255).round().astype(np.uint8)


def with_looks(ims):
    """{name: picture} -> the clean pictures, then every look as "name~look" """
    out = dict(ims)
    for look in LOOKS:
        out.update({f"{n}~{look}": camera_look(im, look, zlib.crc32(n.encode())) for n, im in ims.items()})
    return out


def main():
    sys.path[:0] = [str(Path(__file__).resolve().parent)]
    from sim_pictures import pictures
    ims, pad = pictures(), 26
    sheet = np.full((4 * 240 + pad, 6 * 320 + 90, 3), 255, np.uint8)
    for r, look in enumerate(("clean", *LOOKS)):
        cv2.putText(sheet, look, (6, pad + r * 240 + 125), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2, cv2.LINE_AA)
        for c, (n, im) in enumerate(ims.items()):
            v = im if look == "clean" else camera_look(im, look, zlib.crc32(n.encode()))
            v = v & np.array([0xF8, 0xFC, 0xF8], np.uint8)                          # RGB565
            sheet[pad + r * 240:pad + (r + 1) * 240, 90 + c * 320:90 + (c + 1) * 320] = v
            if r == 0:
                cv2.putText(sheet, n, (90 + c * 320 + 8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2, cv2.LINE_AA)
    out = Path(__file__).resolve().parent.parent / "docs/camera_look.png"
    cv2.imwrite(str(out), cv2.resize(sheet, None, fx=0.45, fy=0.45, interpolation=cv2.INTER_AREA)[..., ::-1])
    print(out)


if __name__ == "__main__":
    main()
