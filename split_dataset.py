"""
split_dataset.py
----------------
Splits the images in the source folder into train / test (85% / 15%), per class.

The source folder should use names like:
    img/source/train_val_like/
    img/source/train_val_dislike/
    img/source/train_val_stop/

The script also supports flat files in format:
    img/source/train_val_like_001.jpg

Output (what train_rf.py / train_mlp_cnn.py read):
    img/train/<class>/
    img/test/<class>/

Run:
    python split_dataset.py
    python split_dataset.py --src "D:/somewhere/img" --move --clean
"""

import os
import re
import shutil
import random
import argparse

CLASSES = ["like", "dislike", "stop", "indexleft", "indexright"]
PREFIX = "train_val_"
IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
SKIP_DIRS = {"train", "test"}

DEFAULT_SRC = os.path.expanduser("~/Desktop/model/img/source")
DEFAULT_OUT = os.path.expanduser("~/Desktop/model/img")


def class_of(name):
    """Return the class name from a folder or filename such as:
    'train_val_like' -> 'like'
    'train_val_like_001.jpg' -> 'like'
    """
    n = os.path.splitext(name)[0].lower() if name.lower().endswith(IMG_EXTS) else name.lower()
    if n.startswith(PREFIX):
        n = n[len(PREFIX):]
    for cls in sorted(CLASSES, key=len, reverse=True):
        if n == cls or re.match(rf"{cls}(?![a-z])", n):
            return cls
    return None


def collect(src):
    """Return {class: [file paths]}."""
    found = {c: [] for c in CLASSES}
    for entry in sorted(os.listdir(src)):
        path = os.path.join(src, entry)
        if os.path.isdir(path):
            if entry.lower() in SKIP_DIRS:
                continue
            cls = class_of(entry)
            if cls is None:
                continue
            for root, _, files in os.walk(path):
                found[cls] += [os.path.join(root, f) for f in sorted(files) if f.lower().endswith(IMG_EXTS)]
        elif entry.lower().endswith(IMG_EXTS):
            cls = class_of(entry)
            if cls is not None:
                found[cls].append(path)
    return found


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=DEFAULT_SRC, help="folder holding the train_val_* images")
    ap.add_argument("--out", default=None, help="where train/ and test/ go (default: ~/Desktop/model/img)")
    ap.add_argument("--test-size", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--move", action="store_true", help="move files instead of copying")
    ap.add_argument("--clean", action="store_true", help="delete existing train/ and test/ first")
    args = ap.parse_args()

    out = args.out or DEFAULT_OUT
    train_root = os.path.join(out, "train")
    test_root = os.path.join(out, "test")

    if not os.path.isdir(args.src):
        raise SystemExit(f"[!] Folder not found: {args.src}")

    found = collect(args.src)
    if not any(found.values()):
        print(f"[!] No class images found in {args.src}. What's in there:")
        for e in sorted(os.listdir(args.src))[:30]:
            print("   ", e)
        raise SystemExit("No valid train_val_<class> folders or files were found.")

    if args.clean:
        for d in (train_root, test_root):
            if os.path.isdir(d):
                shutil.rmtree(d)
    else:
        for d in (train_root, test_root):
            if os.path.isdir(d) and any(os.scandir(d)):
                raise SystemExit(f"[!] {d} is not empty. Re-run with --clean to overwrite.")

    rng = random.Random(args.seed)
    op = shutil.move if args.move else shutil.copy2
    tot_tr = tot_te = 0

    print(f"{'class':12s} {'total':>6} {'train':>6} {'test':>6}")
    for cls in CLASSES:
        files = found[cls]
        if not files:
            print(f"{cls:12s} [no images found]")
            continue
        rng.shuffle(files)
        n_test = max(1, round(len(files) * args.test_size)) if len(files) > 1 else 0
        test_files, train_files = files[:n_test], files[n_test:]

        for root, group in ((train_root, train_files), (test_root, test_files)):
            dst = os.path.join(root, cls)
            os.makedirs(dst, exist_ok=True)
            used = set(os.listdir(dst))
            for p in group:
                name = os.path.basename(p)
                base, ext = os.path.splitext(name)
                k = 1
                while name in used:
                    name = f"{base}_{k}{ext}"
                    k += 1
                used.add(name)
                op(p, os.path.join(dst, name))

        tot_tr += len(train_files)
        tot_te += len(test_files)
        print(f"{cls:12s} {len(files):>6} {len(train_files):>6} {len(test_files):>6}")

    total = tot_tr + tot_te
    print(f"{'TOTAL':12s} {total:>6} {tot_tr:>6} {tot_te:>6}   "
          f"({tot_tr/total*100:.1f}% / {tot_te/total*100:.1f}%)")
    print(f"\nDone → {train_root}\n       {test_root}")


if __name__ == "__main__":
    main()
