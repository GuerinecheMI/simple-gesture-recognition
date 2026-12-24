"""
pipeline.py - PC copy of firmware/gesture_cam: same resize, crop and thresholds as pipeline.h.
Keep the constants in step with the firmware.
"""
import math

import cv2
import numpy as np
import torch

from espdl_sim import EspdlModel

CLS_SIZE = 96
DET_THR = 0.06          # firmware: DET_SCORE_THR
NMS_IOU = 0.5
DET_W, DET_H = 224, 160 # firmware: the same names
MAX_HANDS = 3           # firmware: MAX_HANDS
CROP_SCALE = 1.80       # firmware: CROP_SCALE


def imread_rgb(path):
    im = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)


def to_camera(rgb):
    """what the OV2640 delivers: 320x240 RGB565, expanded back to 8 bits"""
    im = cv2.resize(rgb, (320, 240), interpolation=cv2.INTER_AREA)
    r, g, b = im[..., 0] >> 3, im[..., 1] >> 2, im[..., 2] >> 3
    return np.stack([(r << 3) | (r >> 2), (g << 2) | (g >> 4), (b << 3) | (b >> 2)], -1).astype(np.uint8)


def from_rgb565(raw, w=320, h=240):
    """frame bytes, high byte first -> the same RGB image as to_camera()"""
    v = np.frombuffer(raw, ">u2").reshape(h, w).astype(int)
    r, g, b = v >> 11, (v >> 5) & 63, v & 31
    return np.stack([(r << 3) | (r >> 2), (g << 2) | (g >> 4), (b << 3) | (b >> 2)], -1).astype(np.uint8)


def shrink(cam):
    """the detector's input, 0..1: smoothed (1 4 6 4 1 both ways, edges repeated) and every 1.43rd / 1.5th pixel taken"""
    raw = np.stack([cam[..., 0] >> 3, cam[..., 1] >> 2, cam[..., 2] >> 3], -1).astype(np.int32)       # the camera's bits
    h, w = raw.shape[:2]
    k = (1, 4, 6, 4, 1)
    xs, ys = np.arange(DET_W) * w // DET_W, np.arange(DET_H) * h // DET_H
    a = sum(v * raw[:, np.clip(xs + i - 2, 0, w - 1)] for i, v in enumerate(k))
    a = sum(v * a[np.clip(ys + i - 2, 0, h - 1)] for i, v in enumerate(k))
    return np.stack([(a[..., 0] >> 4) / 496, (a[..., 1] >> 5) / 504, (a[..., 2] >> 4) / 496], -1)


def square_crop(cam, box, scale=CROP_SCALE):
    """square around the box centre, black outside the frame, box-average resize to 96x96, 0..255"""
    raw = np.stack([cam[..., 0] >> 3, cam[..., 1] >> 2, cam[..., 2] >> 3], -1)
    h, w = raw.shape[:2]
    # float32 like the firmware
    side = max(int(np.float32(max(box[2] - box[0], box[3] - box[1])) * np.float32(scale)), 16)
    x0, y0 = (box[0] + box[2]) // 2 - side // 2, (box[1] + box[3]) // 2 - side // 2
    a = [i * side // CLS_SIZE for i in range(CLS_SIZE + 1)]
    pad = np.zeros((side, side, 3), np.int64)
    sx0, sy0, sx1, sy1 = max(x0, 0), max(y0, 0), min(x0 + side, w), min(y0 + side, h)
    pad[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = raw[sy0:sy1, sx0:sx1]
    ii = np.pad(pad.cumsum(0).cumsum(1), ((1, 0), (1, 0), (0, 0)))
    lo = np.array(a[:-1])
    hi = np.maximum(np.array(a[1:]), lo + 1)
    n = ((hi - lo)[:, None] * (hi - lo)[None])[..., None] * np.array([31, 63, 31])
    s = ii[hi][:, hi] - ii[lo][:, hi] - ii[hi][:, lo] + ii[lo][:, lo]
    return (s * ((255 * 65536 + n // 2) // n) + 32768) >> 16


def level(crop):
    """same brightness and contrast for every crop, -1..1: finish() in train.py, cropToInput() in pipeline.h"""
    v = crop.astype(np.int64)
    mean = v.sum() / v.size
    sd = max(math.sqrt(max((v * v).sum() / v.size - mean * mean, 0)), 0.06 * 255)
    return np.clip((v - mean) / sd * 0.5, -1, 1)


class Pipeline:
    def __init__(self, det_path, cls_path, labels):
        self.det, self.cls, self.labels = EspdlModel(det_path), EspdlModel(cls_path), labels

    def detect_all(self, cam):
        """[([x0, y0, x1, y1], score)], best first, overlapping ones removed: HandDetector in pipeline.h"""
        h, w = cam.shape[:2]
        self.raw = self.det.run_int(self.det.quantize(torch.from_numpy(shrink(cam)).permute(2, 0, 1)[None]))
        found, self.top = [], 0.0             # top: best score that was rejected
        for s in range(3):
            step, side = 2.0 ** self.det.exp[f"score{s}"], 2.0 ** self.det.exp[f"box{s}"] * (8 << s)
            q, st = self.raw[f"score{s}"][0, 0], 8 << s
            sc, bb = torch.sigmoid(q * step), self.raw[f"box{s}"][0]
            # int8 scores: the threshold is rounded to this output's step: 0.06 -> 0.047 or 0.060
            ok = q >= math.floor(math.log(DET_THR / (1 - DET_THR)) / step + 0.5)
            self.top = max(self.top, float(torch.where(ok, 0.0, sc).max()))
            for y, x in ok.nonzero().tolist():
                cx, cy, b = x * st + st // 2, y * st + st // 2, bb[:, y, x].tolist()
                found.append((float(sc[y, x]), [int((cx - b[0] * side) * w / DET_W), int((cy - b[1] * side) * h / DET_H),
                                                int((cx + b[2] * side) * w / DET_W), int((cy + b[3] * side) * h / DET_H)]))
        found.sort(key=lambda t: -t[0])       # stable, like the insertion on the board
        kept, area = [], lambda q: (q[2] - q[0] + 1) * (q[3] - q[1] + 1)
        for score, q in found:
            for _, k in kept:
                w, h = min(q[2], k[2]) - max(q[0], k[0]) + 1, min(q[3], k[3]) - max(q[1], k[1]) + 1
                if w > 0 and h > 0 and w * h / (area(q) + area(k) - w * h) > NMS_IOU:
                    break
            else:
                kept.append((score, q))
        h, w = cam.shape[:2]
        return [([min(max(q[0], 0), w - 1), min(max(q[1], 0), h - 1), min(max(q[2], 0), w - 1), min(max(q[3], 0), h - 1)], score)
                for score, q in kept[:10]]

    def detect(self, cam):
        """best hand as ([x0, y0, x1, y1], score), or (None, best score)"""
        hands = self.detect_all(cam)
        return hands[0] if hands else (None, self.top)

    def features(self, crop):
        """96x96 RGB 0..255 -> feature vector for the decision layers"""
        x = torch.from_numpy(level(crop)).permute(2, 0, 1)[None]
        return self.cls.run(x)["features"][0].numpy()
