"""
train_wide.py - train everything after the hand detector on camera-like pictures of other people, and write the firmware files.

    python tools/hagrid_wide.py hagrid-sample-30k-384p.zip      # -> data/hagrid_wide.npz
    python tools/train_wide.py                                  # trains and writes; about 10 minutes on 4 cores
    python tools/train_wide.py --weights data/wide.pt           # keeps the trained CNN there, and starts from it next time

The CNN continues from models/gesture_cnn_wide.pt. The CNN and the SVM layer are trained on other people only. The second
look stays as it is: it learned from our own photos, and only decides when the CNN is unsure (LOOK_BELOW in pipeline.h).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import train as T
from hagrid_wide import WIDE_CANVAS
from pipeline import CROP_SCALE

CH = [16, 32, 64, 128]


def train_cnn(x, y, epochs, start):
    T.NONE_WEIGHT, T.BACKGROUND, T.CROP = 1.0, False, CROP_SCALE / WIDE_CANVAS
    _, (net, head) = T.fit(x, y, CH, epochs, lr=1e-3, batch=64, start=start)
    return net, head


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", nargs="+", default=[str(ROOT / "data/hagrid_wide.npz")])
    ap.add_argument("--weights", help="file for the trained CNN; used instead of training if it exists")
    ap.add_argument("--start", default=str(ROOT / "models/gesture_cnn_wide.pt"))
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--none", nargs=2, type=float, default=(0, 0), metavar=("CNN", "SVM"), help="caution: added to the none score")
    ap.add_argument("--out", help="folder for the result instead of models/ and the firmware")
    a = ap.parse_args()
    torch.manual_seed(0)
    T.NONE_WEIGHT, T.BACKGROUND, T.CROP = 1.0, False, CROP_SCALE / WIDE_CANVAS
    parts = [np.load(f) for f in a.data]
    d = {k: np.concatenate([p[k] for p in parts]) for k in ("x", "y", "person")}
    x, y = torch.from_numpy(d["x"]).permute(0, 3, 1, 2), torch.from_numpy(d["y"]).long()
    print(f"{len(y)} crops of {len(set(d['person']))} people", flush=True)

    if a.weights and Path(a.weights).exists():
        c = torch.load(a.weights)
        net, head = T.Backbone(c["ch"]), torch.nn.Linear(c["ch"][-1], len(T.LABELS))
        net.load_state_dict(c["net"]), head.load_state_dict(c["head"])
        net.eval(), head.eval()
    else:
        net, head = train_cnn(x, y, a.epochs, a.start)
        torch.save(dict(net=net.state_dict(), head=head.state_dict(), ch=CH), a.weights or ROOT / "data/wide.pt")
    wc, bc = head.weight.detach().double().numpy(), head.bias.detach().double().numpy().copy()
    some = torch.randperm(len(y))[:12000]
    ws, bs = T.fit_svm(net, x[some], y[some], passes=1)
    bc[T.NONE] += a.none[0]
    bs[T.NONE] += a.none[1]

    out = Path(a.out) if a.out else None
    T.export(net, x, some, wc, bc, ws, bs, out)
    # what the exported network sees in these people, for tools/fit_layers.py
    from espdl_sim import EspdlModel
    m = EspdlModel(str((out or ROOT / "models") / "gesture_cnn.espdl"))
    with torch.no_grad():
        z = [T.augment(x[i], y[i]) for i in some.split(256)]
        f = torch.cat([m.run_int(m.quantize(b))["features"] for b, _ in z]).numpy().astype(np.int8)
    np.savez_compressed((out or ROOT / "models") / "people_features.npz", f=f, y=torch.cat([t for _, t in z]).numpy())
    if not out:
        torch.save(dict(net=net.state_dict(), head=head.state_dict(), ch=CH), ROOT / "models/gesture_cnn_wide.pt")
        print("now run: python tools/make_headers.py")


if __name__ == "__main__":
    main()
