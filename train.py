"""
train.py - train the gesture CNN, then two interchangeable decision layers on its features.

    crop 96x96 -> CNN backbone (INT8, runs in esp-dl) -> feature vector
                      -> CNN layer:  softmax(W f + b)       trained with the backbone
                      -> SVM layer:  max(W f + b)           linear one-vs-rest SVM

    python train.py                       # train on 4/5 of each recording, test on the rest, export
    python train.py --holdout tight       # honest check: test on a room never trained on (no export)
    python train.py --holdout frames
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.svm import LinearSVC

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "tools"))
LABELS = ["dislike", "indexleft", "indexright", "like", "none", "stop"]
NONE = LABELS.index("none")
FLIP = torch.tensor([0, 2, 1, 3, 4, 5])          # a mirrored indexleft is an indexright
IMG, CANVAS, CROP = 96, 176, 1.25 / 1.625       # CROP: part of the canvas the board feeds the CNN


class Backbone(nn.Module):
    """the original GestureCNN (stride-2 conv blocks) with a second conv in each later stage.
    Conv / ReLU / global pooling only, all supported by esp-dl."""

    def __init__(self, ch):
        super().__init__()
        layers, cin = [], 3
        for i, c in enumerate(ch):
            for stride in (2,) if i == 0 else (2, 1):
                layers += [nn.Conv2d(cin, c, 3, stride, 1, bias=False), nn.BatchNorm2d(c), nn.ReLU()]
                cin = c
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)

    def forward(self, x):
        return self.pool(self.features(x)).flatten(1)


def warp(x, scale, angle, shift, flip):
    co, si = torch.cos(angle) * scale, torch.sin(angle) * scale
    th = torch.stack([torch.stack([co * flip, -si, shift[:, 0]], 1),
                      torch.stack([si * flip, co, shift[:, 1]], 1)], 1)
    return F.grid_sample(x, F.affine_grid(th, (len(x), 3, IMG, IMG), align_corners=False), align_corners=False)


def clean(x):
    """uint8 canvases -> what the board feeds the CNN"""
    n = len(x)
    z = torch.zeros(n)
    return (warp(x.float() / 255, z + CROP, z, torch.zeros(n, 2), z + 1) - 0.5) / 0.5


def augment(x, y):
    n = len(x)
    u = lambda lo, hi, *s: torch.rand(n, *s) * (hi - lo) + lo
    flip = (torch.rand(n) < 0.5).float() * -2 + 1
    y = torch.where(flip < 0, FLIP[y], y)
    x = warp(x.float() / 255, CROP * u(0.85, 1.2), u(-0.26, 0.26), u(-0.09, 0.09, 2), flip)
    x = x.clamp(1e-4, 1) ** torch.exp(u(-0.4, 0.4, 1, 1, 1))                         # exposure curve
    m = x.mean((1, 2, 3), keepdim=True)
    x = (x - m) * u(0.7, 1.4, 1, 1, 1) + m                                          # contrast
    g = x.mean(1, keepdim=True)
    x = g + (x - g) * u(0.0, 1.6, 1, 1, 1)                                          # saturation
    x = x * u(0.85, 1.15, 3, 1, 1) * torch.exp(u(-0.7, 0.5, 1, 1, 1))                 # white balance, brightness
    blur = torch.rand(n) < 0.25
    if blur.any():
        x[blur] = F.avg_pool2d(x[blur], 3, 1, 1)
    x = (x + torch.randn_like(x) * u(0, 0.05, 1, 1, 1)).clamp(0, 1)
    return (x - 0.5) / 0.5, y


def fit(x, y, ch, epochs, lr=2e-3, batch=32):
    net, head = Backbone(ch), nn.Linear(ch[-1], len(LABELS))
    drop = nn.Dropout(0.2)
    params = [*net.parameters(), *head.parameters()]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=2e-2)
    steps = epochs * (len(x) // batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps)
    w = 1.0 / torch.bincount(y, minlength=len(LABELS)).float().clamp(min=1) ** 0.5
    loss_fn = nn.CrossEntropyLoss(weight=w / w.mean(), label_smoothing=0.05)
    for ep in range(epochs):
        net.train()
        tot = 0.0
        for idx in torch.randperm(len(x))[:len(x) // batch * batch].split(batch):
            xb, yb = augment(x[idx], y[idx])
            loss = loss_fn(head(drop(net(xb))), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item()
        if (ep + 1) % 5 == 0:
            print(f"epoch {ep + 1:3d}  loss {tot / (len(x) // batch):.3f}", flush=True)
    return net.eval(), head.eval()


@torch.no_grad()
def embed(f, x, batch=128):
    return torch.cat([f(b) for b in x.split(batch)])


def fit_svm(net, x, y, passes=4):
    """linear SVM on features of clean + augmented crops. Returns W, b with the scaling folded in."""
    with torch.no_grad():
        fs, ys = [embed(lambda b: net(clean(b)), x)], [y]
        for _ in range(passes):
            for i in torch.arange(len(x)).split(128):
                xb, yb = augment(x[i], y[i])
                fs.append(net(xb))
                ys.append(yb)
    f, t = torch.cat(fs).double().numpy(), torch.cat(ys).numpy()
    mu, sd = f.mean(0), f.std(0) + 1e-3
    svm = LinearSVC(C=0.02, class_weight="balanced", dual=False).fit((f - mu) / sd, t)
    w = svm.coef_ / sd
    return w, svm.intercept_ - w @ mu


def report(name, scores, y):
    p = scores.argmax(1)
    cm = np.zeros((len(LABELS), len(LABELS)), int)
    np.add.at(cm, (y, p), 1)
    per = {c: f"{cm[i, i]}/{cm[i].sum()}" for i, c in enumerate(LABELS)}
    print(f"{name}: {(p == y).mean():.3f}  {per}")
    return cm


def header(path, wc, bc, ws, bs):
    def arr(n, v):
        q = [f"{z:.7e}f" for z in np.ravel(v)]
        rows = ",\n".join(", ".join(q[i:i + 8]) for i in range(0, len(q), 8))
        return f"static const float {n} = {{\n{rows}\n}};\n"
    k, d = wc.shape
    s = "// Generated by train.py. Decision layers: score[c] = dot(W[c], features) + B[c]\n#pragma once\n"
    s += f"#define NUM_CLASSES {k}\n#define NUM_FEATURES {d}\n#define CLASS_NONE {NONE}\n"
    s += "static const char *const LABELS[NUM_CLASSES] = {" + ", ".join(f'"{c}"' for c in LABELS) + "};\n"
    for n, w, b in (("CNN", wc, bc), ("SVM", ws, bs)):
        s += arr(f"{n}_W[NUM_CLASSES * NUM_FEATURES]", w) + arr(f"{n}_B[NUM_CLASSES]", b)
    Path(path).write_text(s, newline="\n")


def quantize(net, d, x_calib, out):
    from esp_ppq import QuantizationSettingFactory
    from esp_ppq.api import espdl_quantize_onnx
    onnx = str(out / "gesture_cnn.onnx")
    torch.onnx.export(net, torch.zeros(1, 3, IMG, IMG), onnx, dynamo=False, opset_version=13,
                      input_names=["input"], output_names=["features"])
    s = QuantizationSettingFactory.espdl_setting()
    s.quantize_activation_setting.calib_algorithm = "kl"
    batches = list(x_calib.split(32))
    espdl_quantize_onnx(onnx_import_file=onnx, espdl_export_file=str(out / "gesture_cnn.espdl"),
                        calib_dataloader=batches, calib_steps=len(batches), input_shape=[1, 3, IMG, IMG],
                        target="esp32s3", num_of_bits=8, collate_fn=lambda b: b, setting=s, device="cpu",
                        error_report=False, export_test_values=True, verbose=0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data/crops.npz"))
    ap.add_argument("--holdout", default="blocks", choices=["blocks", "tight", "frames"])
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--channels", type=int, nargs="+", default=[16, 32, 64, 128])
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    d = np.load(a.data)
    x, y, src = torch.from_numpy(d["x"]).permute(0, 3, 1, 2), torch.from_numpy(d["y"]).long(), d["src"]
    test = d["block"] == 4 if a.holdout == "blocks" else src == (0 if a.holdout == "tight" else 1)
    tr, te = torch.from_numpy(~test), torch.from_numpy(test)
    print(f"holdout={a.holdout}  train {int(tr.sum())}  test {int(te.sum())}", flush=True)
    net, head = fit(x[tr], y[tr], a.channels, a.epochs)
    wc, bc = head.weight.detach().double().numpy(), head.bias.detach().double().numpy()
    ws, bs = fit_svm(net, x[tr], y[tr])
    f, yt = embed(lambda b: net(clean(b)), x[te]).double().numpy(), y[te].numpy()
    report("float CNN layer", f @ wc.T + bc, yt)
    print(report("float SVM layer", f @ ws.T + bs, yt))
    if a.holdout == "blocks":
        out = ROOT / "models"
        idx = torch.nonzero(tr)[:, 0]
        quantize(net, wc.shape[1], clean(x[idx[torch.randperm(len(idx))[:256]]]), out)
        header(ROOT / "firmware/gesture_cam/decision_weights.h", wc, bc, ws, bs)
        json.dump(LABELS, open(out / "labels.json", "w"))
        from espdl_sim import EspdlModel
        m = EspdlModel(str(out / "gesture_cnn.espdl"))
        got, want = m.self_test()
        print("INT8 model vs esp-ppq test vector, max difference:", int(np.abs(got - want).max()))
        q = embed(lambda b: m.run(clean(b))["features"], x[te]).numpy()
        report("INT8 CNN layer", q @ wc.T + bc, yt)
        report("INT8 SVM layer", q @ ws.T + bs, yt)
