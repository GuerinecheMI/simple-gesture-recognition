"""
train_wide.py - train everything after the hand detector on camera-like pictures of other people, and write the firmware files.

    python tools/hagrid_wide.py hagrid-sample-30k-384p.zip      # -> data/hagrid_wide.npz
    python tools/train_wide.py                                  # trains and writes; about 20 minutes on 4 cores
    python tools/train_wide.py --weights data/wide.pt           # keeps the trained CNN there, and uses it next time

The CNN is a small one (LeanBackbone in train.py), because the board has to look at up to three hands five times a second.
It learns from the big one of version 1.2, models/gesture_cnn_wide.pt. Everything here is trained on other people only;
tools/fit_layers.py adds our own photos to the last layers.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import train as T
from hagrid_wide import WIDE_CANVAS
from pipeline import CROP_SCALE


def load(path):
    """-> network, last layer; a Backbone or a LeanBackbone"""
    c = torch.load(path)
    net, head = T.LeanBackbone() if c["ch"] == "lean" else T.Backbone(c["ch"]), nn.Linear(128, len(T.LABELS))
    net.load_state_dict(c["net"]), head.load_state_dict(c["head"])
    return net.eval(), head.eval()


def train_cnn(x, y, epochs, teacher, start=None, lr=2e-3, batch=64):
    """the small network learns the right answers and, twice as strongly, what the big one says"""
    tnet, thead = load(teacher)
    if start:
        net, head = load(start)
    else:
        net, head = T.LeanBackbone(), nn.Linear(128, len(T.LABELS))
        old = tnet.state_dict()
        net.load_state_dict({k: old[k] if k in old and old[k].shape == v.shape and int(k.split(".")[1]) < 12 else v
                             for k, v in net.state_dict().items()})              # the first four layers are the same
    both = nn.ModuleList([net, head])
    steps = epochs * (len(x) // batch)
    opt = torch.optim.AdamW(both.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.15)
    avg = torch.optim.swa_utils.AveragedModel(both)
    w = 1.0 / torch.bincount(y, minlength=len(T.LABELS)).float() ** 0.5
    w = w / w.mean()
    n, t0, soft = 0, time.time(), 2.0
    for ep in range(epochs):
        net.train()
        total = 0.0
        for i in torch.randperm(len(x))[:len(x) // batch * batch].split(batch):
            xb, yb = T.augment(x[i], y[i])
            with torch.no_grad():
                want = F.log_softmax(thead(tnet(xb)) / soft, 1)
            s = head(net(xb))
            loss = F.cross_entropy(s, yb, weight=w, label_smoothing=0.05) + 2 * soft ** 2 * F.kl_div(
                F.log_softmax(s / soft, 1), want, reduction="batchmean", log_target=True)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            n += 1
            if n > steps * 0.7:
                avg.update_parameters(both)
            total += loss.item()
        print(f"  epoch {ep + 1}/{epochs} loss {total / (len(x) // batch):.3f}, {time.time() - t0:.0f} s", flush=True)
    net, head = avg.module
    for m in net.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.reset_running_stats()
            m.momentum = None
    net.train()
    with torch.no_grad():
        for i in torch.randperm(len(x))[:20000].split(64):
            net(T.augment(x[i], y[i])[0])
    return net.eval(), head.eval()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", nargs="+", default=[str(ROOT / "data/hagrid_wide.npz")])
    ap.add_argument("--weights", help="file for the trained CNN; used instead of training if it exists")
    ap.add_argument("--teacher", default=str(ROOT / "models/gesture_cnn_wide.pt"), help="the big network it learns from")
    ap.add_argument("--start", help="continue from this small network instead of a new one")
    ap.add_argument("--epochs", type=int, default=14)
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
        net, head = load(a.weights)
    else:
        net, head = train_cnn(x, y, a.epochs, a.teacher, a.start)
        torch.save(dict(net=net.state_dict(), head=head.state_dict(), ch="lean"), a.weights or ROOT / "data/wide.pt")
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
        torch.save(dict(net=net.state_dict(), head=head.state_dict(), ch="lean"), ROOT / "models/gesture_cnn_lean.pt")
        print("now run: python tools/make_headers.py")


if __name__ == "__main__":
    main()
