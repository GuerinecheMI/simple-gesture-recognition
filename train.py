"""
train.py - train the gesture CNN, then two interchangeable decision layers on its features.

    crop 96x96 -> CNN backbone (INT8, runs in esp-dl) -> feature vector
                      -> CNN layer:  softmax(W f + b)       trained with the backbone
                      -> SVM layer:  max(W f + b)           linear one-vs-rest SVM

    python train.py                       # train on 4/5 of each recording, test on the rest, export
    python train.py --holdout tight       # honest check: test on a room never trained on (no export)
    python train.py --holdout frames
    python train.py --people data/hagrid.npz    # train on thousands of other people only (tools/hagrid_crops.py)
                                                # and export: none of our photos are used, so all of them are a fair test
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
IMG, CANVAS, CROP = 96, 176, 1.4 / 1.625        # CROP: part of the canvas the board feeds the CNN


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


class LeanBackbone(nn.Module):
    """Begins like Backbone. After that every 3x3 layer sits between two 1x1 layers with fewer channels, so that no layer
    has more than 18 KB of weights: the ESP32-S3 reads weights again for every pixel, and they have to stay in its 32 KB
    data cache. 17 instead of 193 ms on the board (tools/speed.py) for 18 instead of 25 million multiplications."""
    LAYERS = ((3, 16, 3, 2), (16, 32, 3, 2), (32, 32, 3, 1), (32, 64, 3, 2), (64, 32, 1, 1), (32, 64, 3, 1),
              (64, 32, 1, 1), (32, 64, 3, 2), (64, 128, 1, 1), (128, 32, 1, 1), (32, 64, 3, 1), (64, 128, 1, 1),
              (128, 32, 1, 1), (32, 64, 3, 1), (64, 128, 1, 1))      # in, out, size, step

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(*(m for i, o, k, s in self.LAYERS for m in
                                        (nn.Conv2d(i, o, k, s, k // 2, bias=False), nn.BatchNorm2d(o), nn.ReLU())))
        self.pool = nn.AdaptiveAvgPool2d(1)

    def forward(self, x):
        return self.pool(self.features(x)).flatten(1)


def warp(x, scale, angle, shift, flip):
    co, si = torch.cos(angle) * scale, torch.sin(angle) * scale
    th = torch.stack([torch.stack([co * flip, -si, shift[:, 0]], 1),
                      torch.stack([si * flip, co, shift[:, 1]], 1)], 1)
    return F.grid_sample(x, F.affine_grid(th, (len(x), 3, IMG, IMG), align_corners=False), align_corners=False)


NORM, BACKGROUND = True, True
NONE_WEIGHT = 0.3    # the detector already rejects most scenes without a hand, so do not over-learn "none"
CNN_NONE_SHIFT, SVM_NONE_SHIFT = 1.0, 0.5    # subtracted from the "none" score: both layers are too cautious in unseen rooms
CNN_MIN_PROB, SVM_MIN_SCORE = 0.0, -9.0      # as in pipeline.h; off, the "none" score alone decides
FALSE_GESTURES = 0.05    # --people: "none" is raised until at most this share of other hands and scenes passes as a gesture
RANDCONV, FOURIER = 0.0, 0.0     # share of training crops; 0.4 helped in unseen rooms but cost too much in known ones
FOCAL_GAMMA = 0.0    # focal loss: above 0, training concentrates on the examples it still gets wrong
GRAY = 0.0           # share of training crops shown without colour; 0.5 did not help in unseen rooms


def finish(x):
    """0..1 image -> CNN input. Levels every crop to the same brightness and contrast (pipeline.h does the same)."""
    if NORM:
        m, s = x.mean((1, 2, 3), keepdim=True), x.std((1, 2, 3), keepdim=True, unbiased=False)
        x = ((x - m) / s.clamp(min=0.06) * 0.25 + 0.5).clamp(0, 1)
    return (x - 0.5) / 0.5


def swap_background(x, y, bg):
    """blend other scenery in around the hand, which fills roughly the central ellipse of a crop"""
    n = len(x)
    g = torch.linspace(-1, 1, IMG)
    yy, xx = torch.meshgrid(g, g, indexing="ij")
    a, b = torch.rand(n, 1, 1) * 0.35 + 0.8, torch.rand(n, 1, 1) * 0.35 + 0.8
    d = ((xx - torch.rand(n, 1, 1) * 0.2 + 0.1) / a) ** 2 + ((yy - torch.rand(n, 1, 1) * 0.2 + 0.1) / b) ** 2
    m = torch.sigmoid((d - 1) * (torch.rand(n, 1, 1) * 12 + 4))
    m = (m * ((torch.rand(n) < 0.6) & (y != NONE))[:, None, None])[:, None]
    gain = torch.exp(torch.rand(n, 1, 1, 1) * 1.6 - 0.8)
    return x * (1 - m) + (bg * gain).clamp(0, 1) * m


def random_conv(x, p):
    """RandConv (Xu et al., ICLR 2021): a random filter per image changes texture and colour, not shape"""
    pick = torch.nonzero(torch.rand(len(x)) < p)[:, 0]
    if len(pick) == 0:
        return x
    k = int(torch.tensor([1, 3, 5])[torch.randint(3, (1,))])
    n, z = len(pick), x[pick]
    w = torch.randn(n * 3, 3, k, k) / (3 * k * k) ** 0.5
    y = F.conv2d(F.pad(z, [k // 2] * 4, mode="replicate").reshape(1, n * 3, IMG + k // 2 * 2, -1), w,
                 groups=n).reshape(n, 3, IMG, IMG)
    dims = dict(dim=(1, 2, 3), keepdim=True)
    y = (y - y.mean(**dims)) / y.std(**dims).clamp(min=1e-3) * z.std(**dims) + z.mean(**dims)
    a = torch.rand(n, 1, 1, 1)
    out = x.clone()
    out[pick] = (a * z + (1 - a) * y).clamp(0, 1)
    return out


def fourier_mix(x, p):
    """FACT (Xu et al., CVPR 2021): blend in another image's amplitude spectrum (its look), keep the phase (shapes)"""
    f = torch.fft.rfft2(x)
    lam = (torch.rand(len(x), 1, 1, 1) * (torch.rand(len(x), 1, 1, 1) < p))
    amp = (1 - lam) * f.abs() + lam * f.abs()[torch.randperm(len(x))]
    return torch.fft.irfft2(torch.polar(amp, f.angle()), s=(IMG, IMG)).clamp(0, 1)


def clean(x):
    """uint8 canvases -> what the board feeds the CNN"""
    n = len(x)
    z = torch.zeros(n)
    return finish(warp(x.float() / 255, z + CROP, z, torch.zeros(n, 2), z + 1))


def augment(x, y, pool=None):
    n = len(x)
    u = lambda lo, hi, *s: torch.rand(n, *s) * (hi - lo) + lo
    flip = (torch.rand(n) < 0.5).float() * -2 + 1
    y = torch.where(flip < 0, FLIP[y], y)
    x = warp(x.float() / 255, CROP * u(0.65, 1.15), u(-0.26, 0.26), u(-0.16, 0.16, 2), flip)
    if BACKGROUND and pool is not None:
        bg = pool[torch.randint(len(pool), (n,))].float() / 255
        x = swap_background(x, y, warp(bg, u(0.4, 1.0), u(-0.5, 0.5), u(-0.2, 0.2, 2), flip))
    if FOURIER:
        x = fourier_mix(x, FOURIER)
    if RANDCONV:
        x = random_conv(x, RANDCONV)
    x = x.clamp(1e-4, 1) ** torch.exp(u(-0.4, 0.4, 1, 1, 1))                         # exposure curve
    m = x.mean((1, 2, 3), keepdim=True)
    x = (x - m) * u(0.7, 1.4, 1, 1, 1) + m                                          # contrast
    g = x.mean(1, keepdim=True)
    x = g + (x - g) * (u(0.0, 1.6, 1, 1, 1) * (torch.rand(n, 1, 1, 1) >= GRAY))                                          # saturation
    x = x * u(0.85, 1.15, 3, 1, 1) * torch.exp(u(-0.7, 0.5, 1, 1, 1))                 # white balance, brightness
    blur = torch.rand(n) < 0.25
    if blur.any():
        x[blur] = F.avg_pool2d(x[blur], 3, 1, 1)
    x = (x + torch.randn_like(x) * u(0, 0.05, 1, 1, 1)).clamp(0, 1)
    return finish(x), y


def fit(x, y, ch, epochs, lr=2e-3, batch=32, start=None):
    """start: file with a trained network to continue from"""
    net, head = Backbone(ch), nn.Linear(ch[-1], len(LABELS))
    if start:
        c = torch.load(start)
        net.load_state_dict(c["net"]), head.load_state_dict(c["head"])
    drop = nn.Dropout(0.2)
    params = [*net.parameters(), *head.parameters()]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=2e-2)
    steps = epochs * (len(x) // batch)
    pool = x[y == NONE]
    both = nn.ModuleList([net, head])
    avg = torch.optim.swa_utils.AveragedModel(both)      # SWAD-style: average every step of the last 40 %
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps)
    w = 1.0 / torch.bincount(y, minlength=len(LABELS)).float().clamp(min=1) ** 0.5
    w[NONE] *= NONE_WEIGHT
    w = w / w.mean()

    def loss_fn(logits, t):
        ce = F.cross_entropy(logits, t, weight=w, label_smoothing=0.05, reduction="none")
        focus = (1 - logits.softmax(1).gather(1, t[:, None])[:, 0].detach()) ** FOCAL_GAMMA
        return (ce * focus).sum() / (w[t] * focus).sum()

    for ep in range(epochs):
        net.train()
        tot = 0.0
        for idx in torch.randperm(len(x))[:len(x) // batch * batch].split(batch):
            xb, yb = augment(x[idx], y[idx], pool)
            loss = loss_fn(head(drop(net(xb))), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            if ep >= epochs * 0.6:
                avg.update_parameters(both)
            tot += loss.item()
        if (ep + 1) % 5 == 0:
            print(f"epoch {ep + 1:3d}  loss {tot / (len(x) // batch):.3f}", flush=True)
    anet, ahead = avg.module
    bns = [m for m in anet.modules() if isinstance(m, nn.BatchNorm2d)]
    for m in bns:                                        # batch-norm statistics for the averaged weights
        m.reset_running_stats()
        m.momentum = None
    anet.train()
    with torch.no_grad():
        for idx in torch.randperm(len(x)).split(64):
            if len(idx) > 1:
                anet(augment(x[idx], y[idx], pool)[0])
    return (net.eval(), head.eval()), (anet.eval(), ahead.eval())


@torch.no_grad()
def embed(f, x, batch=128):
    return torch.cat([f(b) for b in x.split(batch)])


def fit_svm(net, x, y, passes=4):
    """linear SVM on features of clean + augmented crops. Returns W, b with the scaling folded in."""
    with torch.no_grad():
        fs, ys = [embed(lambda b: net(clean(b)), x)], [y]
        for _ in range(passes):
            for i in torch.arange(len(x)).split(128):
                xb, yb = augment(x[i], y[i], x[y == NONE])
                fs.append(net(xb))
                ys.append(yb)
    f, t = torch.cat(fs).double().numpy(), torch.cat(ys).numpy()
    mu, sd = f.mean(0), f.std(0) + 1e-3
    cw = {c: len(t) / (len(LABELS) * max((t == c).sum(), 1)) * (NONE_WEIGHT if c == NONE else 1)
          for c in range(len(LABELS))}
    svm = LinearSVC(C=0.02, class_weight=cw, dual=False).fit((f - mu) / sd, t)
    w = svm.coef_ / sd
    b = svm.intercept_ - w @ mu
    b[NONE] -= SVM_NONE_SHIFT
    return w, b


def report(name, scores, y):
    p = scores.argmax(1)
    cm = np.zeros((len(LABELS), len(LABELS)), int)
    np.add.at(cm, (y, p), 1)
    per = {c: f"{cm[i, i]}/{cm[i].sum()}" for i, c in enumerate(LABELS)}
    g = y != NONE
    print(f"{name}: {(p == y).mean():.3f}  gestures {(p == y)[g].mean():.3f}  "
          f"wrong gesture {((p != y) & (p != NONE)).mean():.3f}  {per}")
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


def balance_none(s, y):
    """what to add to the "none" score so that only FALSE_GESTURES of the "none" crops pass as a gesture"""
    g = s.copy()
    g[:, NONE] = -np.inf
    return float(np.quantile((g.max(1) - s[:, NONE])[y == NONE], 1 - FALSE_GESTURES))


def train_on_people(a):
    """thousands of other people, one in ten kept aside to set the caution and to test"""
    d = np.load(a.people)
    x, y = torch.from_numpy(d["x"]).permute(0, 3, 1, 2), torch.from_numpy(d["y"]).long()
    odd = torch.arange(len(y)) % 2 == 1                # pointing goes one way only: mirror half of everything
    x[odd], y = x[odd].flip(3), torch.where(odd, FLIP[y], y)
    te = torch.from_numpy(d["user"] % 10 == 0)
    print(f"train on {int((~te).sum())} crops, test on {int(te.sum())} of other people", flush=True)
    if a.weights and Path(a.weights).exists():
        c = torch.load(a.weights)
        net, head = Backbone(c["ch"]), nn.Linear(c["ch"][-1], len(LABELS))
        net.load_state_dict(c["net"]), head.load_state_dict(c["head"])
        net.eval(), head.eval()
    else:
        _, (net, head) = fit(x[~te], y[~te], a.channels, a.epochs, batch=64)
        if a.weights:
            torch.save(dict(net=net.state_dict(), head=head.state_dict(), ch=a.channels), a.weights)
    wc, bc = head.weight.detach().double().numpy(), head.bias.detach().double().numpy().copy()
    pick = torch.nonzero(~te)[:, 0]
    ws, bs = fit_svm(net, x[pick], y[pick], passes=2)
    f, yt = embed(lambda b: net(clean(b)), x[te]).double().numpy(), y[te].numpy()
    for name, w, b in (("CNN", wc, bc), ("SVM", ws, bs)):
        b[NONE] += balance_none(f @ w.T + b, yt)
        print(report(f"{name}, people it never saw", f @ w.T + b, yt))
    export(net, x, pick, wc, bc, ws, bs, Path(a.out) if a.out else None)
    if a.save:        # what the exported INT8 network sees in these people, for tools/adapt_layers.py
        from espdl_sim import EspdlModel
        m = EspdlModel(str((Path(a.out) if a.out else ROOT / "models") / "gesture_cnn.espdl"))
        with torch.no_grad():
            z = [augment(b, t) for b, t in zip(x.split(256), y.split(256))]      # augment() mirrors half, with labels
            fs = [m.run_int(m.quantize(b))["features"] for b, _ in z]
        np.savez_compressed(a.save, f=torch.cat(fs).numpy().astype(np.int8), user=d["user"],
                            y=torch.cat([t for _, t in z]).numpy())


def export(net, x, idx, wc, bc, ws, bs, folder):
    from hagrid_wide import WIDE_CANVAS
    from pipeline import CROP_SCALE
    if not folder and abs(CROP - CROP_SCALE / WIDE_CANVAS) > 1e-6:
        sys.exit("not written: the firmware shows the CNN a wider crop than this network learned from. Use tools/train_wide.py")
    out = folder or ROOT / "models"
    out.mkdir(parents=True, exist_ok=True)
    quantize(net, wc.shape[1], clean(x[idx[torch.randperm(len(idx))[:256]]]), out)
    header((folder or ROOT / "firmware/gesture_cam") / "decision_weights.h", wc, bc, ws, bs)
    json.dump(LABELS, open(out / "labels.json", "w"))
    from espdl_sim import EspdlModel
    got, want = EspdlModel(str(out / "gesture_cnn.espdl")).self_test()
    print("INT8 model vs esp-ppq test vector, max difference:", int(np.abs(got - want).max()))


def evaluate(net, head, x, y, tr, te):
    wc, bc = head.weight.detach().double().numpy(), head.bias.detach().double().numpy().copy()
    bc[NONE] -= CNN_NONE_SHIFT
    ws, bs = fit_svm(net, x[tr], y[tr])
    f, yt = embed(lambda b: net(clean(b)), x[te]).double().numpy(), y[te].numpy()
    report("float CNN layer", f @ wc.T + bc, yt)
    print(report("float SVM layer", f @ ws.T + bs, yt))
    g = yt != NONE
    for name, sc in (("CNN", f @ wc.T + bc), ("SVM", f @ ws.T + bs)):
        q = sc.argmax(1)
        conf = sc.max(1)
        if name == "CNN":
            conf = 1 / np.exp(sc - conf[:, None]).sum(1)
        q[conf < (CNN_MIN_PROB if name == "CNN" else SVM_MIN_SCORE)] = NONE
        print(f"BOARD {name}: gestures right {(q == yt)[g].mean():.3f}  of answers right "
              f"{(q == yt)[g].sum() / max((q[g] != NONE).sum(), 1):.3f}  false on none {(q != NONE)[~g].mean():.3f}")
    return wc, bc, ws, bs, yt


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data/crops.npz"))
    ap.add_argument("--holdout", default="blocks", choices=["blocks", "tight", "frames"])
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--channels", type=int, nargs="+", default=[16, 32, 64, 128])
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--randconv", type=float, default=RANDCONV)
    ap.add_argument("--fourier", type=float, default=FOURIER)
    ap.add_argument("--focal-gamma", type=float, default=FOCAL_GAMMA)
    ap.add_argument("--save", help="save the unseen-room features here, for tools/sweep_risk.py")
    ap.add_argument("--out", help="write the model and decision_weights.h here instead of into the project")
    ap.add_argument("--gray", type=float, default=GRAY)
    ap.add_argument("--people", metavar="NPZ", help="train on this set of other people instead of our photos")
    ap.add_argument("--weights", help="--people: save the trained network here, or reuse it if the file exists")
    ap.add_argument("--no-norm", action="store_true")
    ap.add_argument("--no-background", action="store_true")
    a = ap.parse_args()
    GRAY, RANDCONV, FOURIER, FOCAL_GAMMA = a.gray, a.randconv, a.fourier, a.focal_gamma
    NORM, BACKGROUND = not a.no_norm, not a.no_background
    if a.threads:
        torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    if a.people:
        NONE_WEIGHT, CNN_NONE_SHIFT, SVM_NONE_SHIFT = 1.0, 0.0, 0.0
        train_on_people(a)
        sys.exit()
    d = np.load(a.data)
    x, y, src = torch.from_numpy(d["x"]).permute(0, 3, 1, 2), torch.from_numpy(d["y"]).long(), d["src"]
    test = d["block"] == 4 if a.holdout == "blocks" else src == (0 if a.holdout == "tight" else 1)
    tr, te = torch.from_numpy(~test), torch.from_numpy(test)
    print(f"holdout={a.holdout}  train {int(tr.sum())}  test {int(te.sum())}", flush=True)
    last, averaged = fit(x[tr], y[tr], a.channels, a.epochs)
    if a.holdout != "blocks":
        print("last step, not averaged:")
        evaluate(*last, x, y, tr, te)
        print("averaged:")
    net, head = averaged
    wc, bc, ws, bs, yt = evaluate(net, head, x, y, tr, te)
    if a.save:
        with torch.no_grad():
            pool, fs, ys = x[tr][y[tr] == NONE], [embed(lambda b: net(clean(b)), x[tr])], [y[tr]]
            for _ in range(2):
                for bx, by in zip(x[tr].split(128), y[tr].split(128)):
                    bx, by = augment(bx, by, pool)
                    fs.append(net(bx))
                    ys.append(by)
            np.savez(a.save, f=torch.cat(fs).numpy(), y=torch.cat(ys).numpy(),
                     ft=embed(lambda b: net(clean(b)), x[te]).numpy(), yt=yt, wc=wc, bc=bc, ws=ws, bs=bs)
    if a.holdout == "blocks":
        export(net, x, torch.nonzero(tr)[:, 0], wc, bc, ws, bs, Path(a.out) if a.out else None)
