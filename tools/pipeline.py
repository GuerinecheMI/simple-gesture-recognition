"""
pipeline.py - PC copy of firmware/gesture_cam: same resize, crop and thresholds as pipeline.h.
Keep the constants in step with the firmware.
"""
import math

import cv2
import numpy as np
import torch

from espdl_sim import EspdlModel

DET_SIZE, CLS_SIZE = 224, 96
DET_THR = 0.06          # firmware: DET_SCORE_THR
NMS_IOU = 0.5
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


def smooth(im):
    """1 4 6 4 1 both ways, edges repeated: HandDetector::detect() in pipeline.h"""
    k = (1, 4, 6, 4, 1)
    h, w = im.shape[:2]
    p = np.pad(im.astype(np.int32), ((0, 0), (2, 2), (0, 0)), "edge")
    p = sum(v * p[:, i:i + w] for i, v in enumerate(k))
    p = np.pad(p, ((2, 2), (0, 0), (0, 0)), "edge")
    return ((sum(v * p[i:i + h] for i, v in enumerate(k)) + 128) >> 8).astype(np.uint8)


def letterbox(im):
    """esp-dl ImagePreprocessor: nearest-neighbour, centred, grey 114 border"""
    h, w = im.shape[:2]
    s = min(DET_SIZE / w, DET_SIZE / h)
    nw, nh = int(w * s), int(h * s)
    x0, y0 = (DET_SIZE - nw) // 2, (DET_SIZE - nh) // 2
    xs = np.minimum((np.arange(nw) * (w / nw)).astype(int), w - 1)
    ys = np.minimum((np.arange(nh) * (h / nh)).astype(int), h - 1)
    out = np.full((DET_SIZE, DET_SIZE, 3), 114, np.uint8)
    out[y0:y0 + nh, x0:x0 + nw] = im[ys][:, xs]
    return out, (w / nw, h / nh, x0, y0)


def square_crop(im, box, scale=CROP_SCALE):
    """square around the box centre, black outside the frame, box-average resize to 96x96"""
    h, w = im.shape[:2]
    # float32 like the firmware
    side = max(int(np.float32(max(box[2] - box[0], box[3] - box[1])) * np.float32(scale)), 16)
    x0, y0 = (box[0] + box[2]) // 2 - side // 2, (box[1] + box[3]) // 2 - side // 2
    a = [i * side // CLS_SIZE for i in range(CLS_SIZE + 1)]
    pad = np.zeros((side, side, 3), np.float64)
    sx0, sy0, sx1, sy1 = max(x0, 0), max(y0, 0), min(x0 + side, w), min(y0 + side, h)
    pad[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = im[sy0:sy1, sx0:sx1]
    ii = np.pad(pad.cumsum(0).cumsum(1), ((1, 0), (1, 0), (0, 0)))
    lo = np.array(a[:-1])
    hi = np.maximum(np.array(a[1:]), lo + 1)
    area = ((hi - lo)[:, None] * (hi - lo)[None])[..., None]
    s = ii[hi][:, hi] - ii[lo][:, hi] - ii[hi][:, lo] + ii[lo][:, lo]
    return (2 * s + area) // (2 * area)       # rounded averages, 0..255


def level(crop):
    """same brightness and contrast for every crop, -1..1: finish() in train.py, cropToInput() in pipeline.h"""
    v = crop.astype(np.int64)
    mean = v.sum() / v.size
    sd = max(math.sqrt(max((v * v).sum() / v.size - mean * mean, 0)), 0.06 * 255)
    return np.clip((v - mean) / sd * 0.5, -1, 1)


class SecondLook:
    """like, indexleft or indexright? SecondLook in pipeline.h; W, b from decision_weights.h"""
    MEAN, STD = np.array([123.675, 116.28, 103.53]), np.array([58.395, 57.12, 57.375])
    SIZE, MARGIN = 128, 1.1

    def __init__(self, path, classes, W, b):
        self.net, self.classes, self.W, self.b = EspdlModel(path), list(classes), W, b
        k = [n[0] for n in self.net.nodes].index("GlobalAveragePool")
        self.net.outputs, self.net.nodes = [self.net.nodes[k][1][0]], self.net.nodes[:k]

    def crop(self, im, box):
        """the box itself, stretched to 128x128, nearest pixel, black outside the frame"""
        w, h = (box[2] - box[0]) * self.MARGIN, (box[3] - box[1]) * self.MARGIN
        x0, y0 = round((box[0] + box[2]) / 2 - w / 2), round((box[1] + box[3]) / 2 - h / 2)
        xs, ys = (o + (np.arange(self.SIZE) * (max(round(v), 1) / self.SIZE)).astype(int) for o, v in ((x0, w), (y0, h)))
        inside = ((ys >= 0) & (ys < im.shape[0]))[:, None] & ((xs >= 0) & (xs < im.shape[1]))[None]
        out = im[ys.clip(0, im.shape[0] - 1)][:, xs.clip(0, im.shape[1] - 1)].copy()
        out[~inside] = 0
        return out

    def features(self, im, box):
        """-> int8 model input, int8 features: 4 quarters of the crop x 1280"""
        x = self.net.quantize(torch.from_numpy((self.crop(im, box) - self.MEAN) / self.STD).permute(2, 0, 1)[None])
        f = next(iter(self.net.run_int(x).values()))
        f = torch.nn.functional.adaptive_avg_pool2d(f, 2).round()
        return x[0].permute(1, 2, 0).numpy().astype(np.int8), f[0].permute(1, 2, 0).numpy().astype(np.int8).ravel()

    def pick(self, f):
        s = self.W @ f.astype(np.float64) + self.b
        return self.classes[int(s.argmax())], s


class Pipeline:
    def __init__(self, det_path, cls_path, labels):
        self.det, self.cls, self.labels = EspdlModel(det_path), EspdlModel(cls_path), labels

    def detect_all(self, cam):
        """[([x0, y0, x1, y1], score)], best first, overlapping ones removed: esp-dl's ESPDetPostProcessor"""
        lb, (sx, sy, bx, by) = letterbox(smooth(cam))
        self.raw = self.det.run_int(self.det.quantize(torch.from_numpy(lb / 255.0).permute(2, 0, 1)[None]))
        o = {k: v * 2.0 ** self.det.exp[k] for k, v in self.raw.items()}
        found, self.top = [], 0.0             # top: best score that was rejected
        for s in range(3):
            sc, bb, st = torch.sigmoid(o[f"score{s}"][0, 0]), o[f"box{s}"][0], 8 << s
            # esp-dl compares int8 scores, so the threshold is rounded to this output's step: 0.06 -> 0.047 or 0.060
            thr = math.floor(math.log(DET_THR / (1 - DET_THR)) * 2.0 ** -self.det.exp[f"score{s}"] + 0.5)
            ok = self.raw[f"score{s}"][0, 0] >= thr
            self.top = max(self.top, float(torch.where(ok, 0.0, sc).max()))
            for y, x in ok.nonzero().tolist():
                cx, cy, b = x * st + st // 2, y * st + st // 2, bb[:, y, x].tolist()
                found.append((float(sc[y, x]), [int((cx - b[0] * st - bx) * sx), int((cy - b[1] * st - by) * sy),
                                                int((cx + b[2] * st - bx) * sx), int((cy + b[3] * st - by) * sy)]))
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
