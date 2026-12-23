"""
finetune.py - continue training the whole CNN with our own photos next to those of thousands of other people.

    python tools/finetune.py                 # test: train with one of our rooms, score the other, both ways
    python tools/finetune.py --final 1.0 0.3     # train with both rooms and write the model and firmware files

Starts from models/gesture_cnn_people.pt (public photos only). Needs data/crops.npz (prepare_crops.py) and
data/hagrid.npz (tools/hagrid_crops.py). --final takes what to add to the "none" score of the CNN and of the SVM.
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

NONE, LABELS = T.NONE, T.LABELS
ROOMS = ("hand crops", "full frames")
T.NONE_WEIGHT = 1.0


def tune(px, py, ox, oy, epochs=0, lr=1e-3, batch=64, share=0.45, start=None, steps=0):
    """px, py: other people; ox, oy: our photos. share: part of every batch that is ours"""
    c = torch.load(start or ROOT / "models/gesture_cnn_people.pt")
    net, head = T.Backbone(c["ch"]), nn.Linear(c["ch"][-1], len(LABELS))
    net.load_state_dict(c["net"]), head.load_state_dict(c["head"])
    both = nn.ModuleList([net, head])
    ours = int(batch * share)
    steps = steps or epochs * (len(px) // (3 * (batch - ours)))              # a third of the other people per epoch
    opt = torch.optim.AdamW(both.parameters(), lr=lr, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.15)
    avg = torch.optim.swa_utils.AveragedModel(both)
    pool = torch.cat([px[py == NONE][:3000], ox[oy == NONE]])
    pick = torch.multinomial                                         # every class of ours equally often, "none" double
    w = 1.0 / torch.bincount(oy, minlength=len(LABELS)).float().clamp(min=1)
    w[NONE] *= 2
    t0 = time.time()
    for s in range(steps):
        net.train()
        i, j = torch.randint(len(px), (batch - ours,)), pick(w[oy], ours, replacement=True)
        a, ya = T.augment(px[i], py[i], pool)
        b, yb = T.augment(ox[j], oy[j], pool)
        loss = F.cross_entropy(head(F.dropout(net(torch.cat([a, b])), 0.2)), torch.cat([ya, yb]), label_smoothing=0.05)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if s >= steps * 0.6:
            avg.update_parameters(both)
        if s % (steps // 5) == 0:
            print(f"    {s}/{steps} loss {loss.item():.2f} {time.time() - t0:.0f} s", flush=True)
    net, head = avg.module
    for m in net.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.reset_running_stats()
            m.momentum = None
    net.train()
    with torch.no_grad():
        for _ in range(60):
            i, j = torch.randint(len(px), (32,)), pick(w[oy], 32, replacement=True)
            net(torch.cat([T.augment(px[i], py[i], pool)[0], T.augment(ox[j], oy[j], pool)[0]]))
    return net.eval(), head.eval()


def layers(net, head, x, y):
    ws, bs = T.fit_svm(net, x, y, passes=1)
    return dict(CNN=(head.weight.detach().double().numpy(), head.bias.detach().double().numpy().copy()), SVM=(ws, bs))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(ROOT / "data/crops.npz"))
    ap.add_argument("--people", default=str(ROOT / "data/hagrid.npz"))
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--missed", type=int, default=48, help="gesture photos in the full frames without a detected hand")
    ap.add_argument("--final", nargs=2, type=float, metavar=("CNN", "SVM"))
    a = ap.parse_args()
    torch.manual_seed(0)
    d = np.load(a.people)
    px, py = torch.from_numpy(d["x"]).permute(0, 3, 1, 2), torch.from_numpy(d["y"]).long()
    d = np.load(a.data)
    ox, oy, src = torch.from_numpy(d["x"]).permute(0, 3, 1, 2), torch.from_numpy(d["y"]).long(), d["src"]
    print(f"{len(px)} crops of other people, {len(ox)} of ours", flush=True)
    some = torch.randperm(len(px))[:6000]
    if a.final:
        net, head = tune(px, py, ox, oy, a.epochs)
        x, y = torch.cat([ox, px[some]]), torch.cat([oy, py[some]])
        ls = layers(net, head, x, y)
        for (w, b), extra in zip(ls.values(), a.final):
            b[NONE] += extra
        T.export(net, x, torch.arange(len(x)), *ls["CNN"], *ls["SVM"], None)
        torch.save(dict(net=net.state_dict(), head=head.state_dict(), ch=[m.out_channels for m in net.modules()
                        if isinstance(m, nn.Conv2d)][0::2]), ROOT / "data/gesture_cnn_final.pt")
        print("now run: python tools/make_headers.py")
        return
    result = {}
    for room in (0, 1):
        print(f"\ntraining without the {ROOMS[room]} ...", flush=True)
        tr = torch.from_numpy(src != room)
        net, head = tune(px, py, ox[tr], oy[tr], a.epochs)
        f = T.embed(lambda b: net(T.clean(b)), ox[~tr]).double().numpy()
        ls = layers(net, head, torch.cat([ox[tr], px[some]]), torch.cat([oy[tr], py[some]]))
        result[room] = oy[~tr].numpy(), {k: f @ w.T + b for k, (w, b) in ls.items()}
    for layer, margins in (("CNN", (-1, 0, 0.5, 1, 1.5, 2, 3)), ("SVM", (-0.4, -0.2, 0, 0.2, 0.4, 0.6, 0.9))):
        print(f"\n=== {layer}, whole network tuned, each room scored by the one that never saw it ===")
        print("  none +   ALL right  wrong | " + " | ".join(f"{r}: right (" + " ".join(c for c in LABELS if c != "none")
                                                            + "), FALSE on none crops" for r in ROOMS))
        for extra in margins:
            right = wrong = n = 0
            part = []
            for room, (y, s) in result.items():
                t = s[layer].copy()
                t[:, NONE] += extra
                q, g = t.argmax(1), y != NONE
                lost = a.missed if room == 1 else 0                 # start to finish: a hand not found is a miss
                k = g.sum() + lost
                right, n = right + (q == y)[g].sum(), n + k
                wrong += ((q != y) & (q != NONE))[g].sum()
                part.append(f"{(q == y)[g].sum() / k:4.0%} (" + " ".join(
                    f"{(q == y)[y == c].mean():.0%}" for c in range(len(LABELS)) if c != NONE and (y == c).any())
                    + f"), {(q[~g] != NONE).sum()}/{(~g).sum()}")
            print(f"  {extra:+5.1f} {right:5d}/{n} = {right / n:.1%} {wrong / n:5.1%} | " + " | ".join(part))
        for room, (y, s) in result.items():
            q = s[layer].argmax(1)
            print(f"  {ROOMS[room]}, what it says at +0.0 (rows: truth):", " ".join(LABELS))
            for c in range(len(LABELS)):
                print(f"    {LABELS[c]:11s}", np.bincount(q[y == c], minlength=len(LABELS)).tolist())


if __name__ == "__main__":
    main()
