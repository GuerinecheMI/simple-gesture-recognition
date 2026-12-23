"""
evaluate.py - whole board pipeline on full camera frames, using the weights compiled into the firmware.

    python tools/evaluate.py D:/img/source --mirrored            # the held-out last fifth of each recording
    python tools/evaluate.py D:/newroom --all                    # frames the model has never seen
Folders: train_val_<class> or <class>.
"""
import argparse
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
CNN_MIN_PROB, SVM_MIN_SCORE = 0.0, -9.0     # firmware: pipeline.h


def weights():
    s = (ROOT / "firmware/gesture_cam/decision_weights.h").read_text()
    a = {n: np.array([float(v.strip().rstrip("f")) for v in b.split(",")])
         for n, b in re.findall(r"float (\w+)\[[^\]]*\] = \{([^}]*)\}", s)}
    labels = re.findall(r'"(\w+)"', s)
    return labels, {k: (a[k + "_W"].reshape(len(labels), -1), a[k + "_B"]) for k in ("CNN", "SVM")}


def second_look():
    """the second look with the weights compiled into the firmware"""
    from pipeline import SecondLook
    s = (ROOT / "firmware/gesture_cam/decision_weights.h").read_text()
    a = {n: np.array([float(v.strip().rstrip("f")) for v in b.split(",")])
         for n, b in re.findall(r"float (LOOK_\w+)\[[^\]]*\] = \{([^}]*)\}", s)}
    classes = [int(v) for v in re.search(r"LOOK_CLASSES\[[^\]]*\] = \{([^}]*)\}", s)[1].split(",")]
    return SecondLook(ROOT / "models/mobilenetv2_0_5_128_128_gesture.espdl", classes,
                      a["LOOK_W"].reshape(len(classes), -1), a["LOOK_B"])


def decide(layer, w, b, f, none):
    """-> class, score (SVM) or probability (CNN)"""
    s = w @ f + b
    c = int(s.argmax())
    if layer == "SVM":
        return none if s[c] < SVM_MIN_SCORE else c, s[c]
    p = 1 / np.exp(s - s[c]).sum()
    return none if p < CNN_MIN_PROB else c, p


def work(job):
    import torch
    from pipeline import Pipeline, imread_rgb, square_crop, to_camera
    torch.set_num_threads(1)
    files, mirrored = job
    labels, dec = weights()
    look = second_look()
    none = labels.index("none")
    p = Pipeline(ROOT / "models/espdet_pico_224_224_hand.espdl", ROOT / "models/gesture_cnn.espdl", labels)
    out = []
    for path, y in files:
        im = imread_rgb(path)
        cam = to_camera(im[:, ::-1] if mirrored else im)
        box, _ = p.detect(cam)
        if box is None:
            out.append((y, none, none, 0))
            continue
        f = p.features(square_crop(cam, box))
        q = [decide(k, *dec[k], f, none)[0] for k in ("CNN", "SVM")]
        if set(q) & set(look.classes):
            picked = look.pick(look.features(cam, box)[1])[0]
            q = [picked if c in look.classes else c for c in q]
        out.append((y, *q, 1))
    return out


if __name__ == "__main__":
    from prepare_crops import blocks
    ap = argparse.ArgumentParser()
    ap.add_argument("frames")
    ap.add_argument("--mirrored", action="store_true")
    ap.add_argument("--all", action="store_true", help="use every frame, not only the held-out block")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    labels, _ = weights()
    files = []
    for y, c in enumerate(labels):
        for d in (Path(a.frames) / c, Path(a.frames) / f"train_val_{c}"):
            if d.is_dir():
                files += [(f, y) for f, b in blocks(list(d.glob("*.jpg"))) if a.all or b == 4]
    if not files:
        sys.exit("no images found")
    with ProcessPoolExecutor(a.workers) as ex:
        r = np.array(sum(ex.map(work, [(files[i::a.workers], a.mirrored) for i in range(a.workers)]), []))
    y, found = r[:, 0], r[:, 3] == 1
    print(f"{len(r)} frames, hand found in {found.sum()}")
    for k, name in ((1, "CNN"), (2, "SVM")):
        ok = r[:, k] == y
        wrong = found & ~ok & (r[:, k] != labels.index("none"))
        print(f"{name} layer: right {ok.sum()} ({ok.mean():.1%}) | no answer {(~ok & ~wrong).sum()} | "
              f"wrong gesture {wrong.sum()} | when it answers: {ok.sum() / max((ok | wrong).sum(), 1):.1%}")
        print("   ", {c: f"{(ok & (y == i)).sum()}/{(y == i).sum()}" for i, c in enumerate(labels) if (y == i).any()})
