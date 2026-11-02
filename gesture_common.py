"""
gesture_common.py
-----------------
Shared stuff for train_mlp_cnn.py and train_rf.py:
config, MediaPipe feature extraction (74-d vector), cached data loading,
plots, backups and per-method/per-run output folders (new_run_dir).
"""

import os
import pickle
import shutil
import hashlib
import warnings
import numpy as np
import cv2
import matplotlib.pyplot as plt
import seaborn as sns

from tqdm import tqdm
from multiprocessing import Pool, cpu_count
from sklearn.metrics import confusion_matrix, f1_score

warnings.filterwarnings("ignore")

try:
    from sklearnex import patch_sklearn
    patch_sklearn()
    print("[OK] scikit-learn-intelex loaded")
except ImportError:
    print("[INFO] scikit-learn-intelex not found — pip install scikit-learn-intelex")

try:
    if cv2.ocl.haveOpenCL():
        cv2.ocl.setUseOpenCL(True)
except Exception:
    pass

BASE_DIR = os.path.expanduser("~/Desktop/model/img")
TRAIN_DIR = os.path.join(BASE_DIR, "train")
TEST_DIR = os.path.join(BASE_DIR, "test")
MODEL_DIR = os.path.expanduser("~/Desktop/model")
BACKUP_DIR = os.path.join(MODEL_DIR, "backup")
CACHE_DIR = os.path.join(MODEL_DIR, "cache")

CLASSES = ["like", "dislike", "stop", "indexleft", "indexright"]
ESP32_CONF_THRESHOLD = 85.0
N_WORKERS = min(6, cpu_count())

DIRECTION_MAP = {
    "like": "UP",
    "dislike": "DOWN",
    "stop": "HOVER",
    "indexleft": "LEFT",
    "indexright": "RIGHT",
}

os.makedirs(CACHE_DIR, exist_ok=True)
TFLITE = os.path.join(MODEL_DIR, "hand_landmarker.task")


def ensure_hand_model():
    """Download hand_landmarker.task once (MediaPipe Tasks API)."""
    import mediapipe as mp
    ver = tuple(int(x) for x in mp.__version__.split(".")[:2])
    legacy = ver < (0, 10)
    if not legacy and not os.path.exists(TFLITE):
        import urllib.request
        print("Downloading hand_landmarker.task (~9 MB) ...")
        urllib.request.urlretrieve(
            "https://storage.googleapis.com/mediapipe-models/"
            "hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task",
            TFLITE,
        )
        print("Done.")
    print(f"MediaPipe {mp.__version__} ({'legacy' if legacy else 'Tasks'} API)  |  Workers: {N_WORKERS}\n")


def _extract(img_path: str):
    """Return a 74-d float32 feature vector."""
    import mediapipe as mp
    import cv2
    import numpy as np

    try:
        if cv2.ocl.haveOpenCL():
            cv2.ocl.setUseOpenCL(True)
    except Exception:
        pass

    ver = tuple(int(x) for x in mp.__version__.split(".")[:2])

    if ver < (0, 10):
        _hands = mp.solutions.hands.Hands(static_image_mode=True, max_num_hands=1, min_detection_confidence=0.3)

        def get_landmarks(bgr):
            res = _hands.process(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            if res.multi_hand_landmarks:
                return np.array([[p.x, p.y, p.z] for p in res.multi_hand_landmarks[0].landmark])
            return None
    else:
        from mediapipe.tasks import python as mp_p
        from mediapipe.tasks.python.vision import HandLandmarker, HandLandmarkerOptions, RunningMode

        tflite = os.path.join(os.path.expanduser("~/Desktop/model"), "hand_landmarker.task")
        _det = HandLandmarker.create_from_options(HandLandmarkerOptions(
            base_options=mp_p.BaseOptions(model_asset_path=tflite),
            running_mode=RunningMode.IMAGE,
            num_hands=1,
            min_hand_detection_confidence=0.3,
            min_hand_presence_confidence=0.3,
            min_tracking_confidence=0.3,
        ))

        def get_landmarks(bgr):
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            res = _det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
            if res.hand_landmarks:
                return np.array([[p.x, p.y, p.z] for p in res.hand_landmarks[0]])
            return None

    def directional_extras(coords):
        index_tip = coords[8]
        index_base = coords[5]
        thumb_tip = coords[4]
        thumb_base = coords[2]
        thumb_vec = thumb_tip - thumb_base
        return np.array([
            index_tip[0],
            index_tip[1],
            index_tip[0] - index_base[0],
            index_tip[1] - index_base[1],
            np.sign(index_tip[0]),
            np.sign(index_tip[1]),
            abs(index_tip[0]) - abs(index_tip[1]),
            thumb_tip[1],
            thumb_vec[1],
            np.sign(thumb_tip[1]),
            thumb_tip[1] - index_tip[1],
        ], dtype=np.float32)

    def preprocess_variants(bgr):
        h, w = bgr.shape[:2]
        target = 320
        scale = target / max(h, w)
        if scale != 1.0:
            bgr = cv2.resize(bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_CUBIC)

        pad = 40
        bgr = cv2.copyMakeBorder(bgr, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(128, 128, 128))
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

        yield bgr

        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        g_clahe = clahe.apply(gray)
        yield cv2.cvtColor(g_clahe, cv2.COLOR_GRAY2BGR)

        g_eq = cv2.equalizeHist(gray)
        yield cv2.cvtColor(g_eq, cv2.COLOR_GRAY2BGR)

        yield cv2.bitwise_not(bgr)

        g_inv = cv2.bitwise_not(gray)
        g_inv_clahe = clahe.apply(g_inv)
        yield cv2.cvtColor(g_inv_clahe, cv2.COLOR_GRAY2BGR)

        yield cv2.bilateralFilter(bgr, 9, 75, 75)

        gamma = 1.8
        lut = np.array([((i / 255.0) ** gamma) * 255 for i in range(256)], dtype=np.uint8)
        g_gamma = cv2.LUT(gray, lut)
        yield cv2.cvtColor(g_gamma, cv2.COLOR_GRAY2BGR)

        g_gc = clahe.apply(g_gamma)
        yield cv2.cvtColor(g_gc, cv2.COLOR_GRAY2BGR)

        kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
        sharp = cv2.filter2D(bgr, -1, kernel)
        yield sharp

        _, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        kernel2 = np.ones((3, 3), np.uint8)
        otsu = cv2.dilate(otsu, kernel2, iterations=1)
        yield cv2.cvtColor(otsu, cv2.COLOR_GRAY2BGR)

    try:
        bgr = cv2.imread(img_path)
        if bgr is None:
            return None

        coords = None
        for variant in preprocess_variants(bgr):
            coords = get_landmarks(variant)
            if coords is not None:
                break

        if coords is not None:
            coords -= coords[0]
            s = np.abs(coords).max()
            if s > 0:
                coords /= s
            return np.concatenate([
                coords.flatten(),
                directional_extras(coords),
            ]).astype(np.float32)

        return None
    except Exception:
        return None


def _cache_path(split_dir):
    files = []
    for root, _, fs in os.walk(split_dir):
        for f in sorted(fs):
            files.append(os.path.join(root, f))
    digest = hashlib.md5("|".join(files).encode()).hexdigest()[:12]
    return os.path.join(CACHE_DIR, f"{os.path.basename(split_dir)}_{digest}.pkl")


def load_split(split_dir):
    cache = _cache_path(split_dir)
    if os.path.exists(cache):
        print(f"  [CACHE HIT] {os.path.basename(cache)}")
        with open(cache, "rb") as f:
            return pickle.load(f)

    class_names = sorted(
        d for d in os.listdir(split_dir)
        if os.path.isdir(os.path.join(split_dir, d)) and d in CLASSES
    )

    paths, labels = [], []
    for cls in class_names:
        cls_path = os.path.join(split_dir, cls)
        files = [
            os.path.join(cls_path, f)
            for f in os.listdir(cls_path)
            if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp"))
        ]
        paths.extend(files)
        labels.extend([cls] * len(files))
        print(f"  {cls:12s}  {len(files):>4} images")

    with Pool(N_WORKERS) as pool:
        results = list(tqdm(
            pool.imap(_extract, paths, chunksize=20),
            total=len(paths),
            desc="  Extracting",
            unit="img",
            ncols=65,
        ))

    X, y = [], []
    skipped_per_class = {}
    loaded_per_class = {}
    for feat, lbl in zip(results, labels):
        if feat is not None and len(feat) == 74:
            X.append(feat)
            y.append(lbl)
            loaded_per_class[lbl] = loaded_per_class.get(lbl, 0) + 1
        else:
            skipped_per_class[lbl] = skipped_per_class.get(lbl, 0) + 1

    print("\n  Detection results:")
    for cls in sorted(set(labels)):
        loaded = loaded_per_class.get(cls, 0)
        skipped = skipped_per_class.get(cls, 0)
        total = loaded + skipped
        rate = loaded / total * 100 if total > 0 else 0
        bar = "█" * int(rate / 5) + "░" * (20 - int(rate / 5))
        print(f"    {cls:12s}: {loaded:>4}/{total:<4} [{bar}] {rate:.0f}%")

    data = (np.array(X, dtype=np.float32), np.array(y), class_names)
    with open(cache, "wb") as f:
        pickle.dump(data, f)
    return data


def load_all():
    """Load train + test features (cached). Returns X_tr, y_tr, X_te, y_te, class_names."""
    ensure_hand_model()
    print("=" * 55 + "\n Training data\n" + "=" * 55)
    X_train, y_train, class_names = load_split(TRAIN_DIR)
    print("\n" + "=" * 55 + "\n Test data\n" + "=" * 55)
    X_test, y_test, _ = load_split(TEST_DIR)
    return X_train, y_train, X_test, y_test, class_names


def plot_results(title, y_true, y_pred, class_names, path, show=True):
    acc = float((np.asarray(y_true) == np.asarray(y_pred)).mean())
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(f"{title}  |  Accuracy: {acc * 100:.1f}%", fontsize=14, fontweight="bold")

    cm = confusion_matrix(y_true, y_pred)
    sns.heatmap(cm, ax=axes[0], annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names)
    axes[0].set_title("Confusion Matrix")
    axes[0].set_ylabel("True")
    axes[0].set_xlabel("Predicted")

    f1s = f1_score(y_true, y_pred, average=None)
    colors = ["#2ecc71" if s >= 0.7 else "#e67e22" if s >= 0.4 else "#e74c3c" for s in f1s]
    bars = axes[1].bar(class_names, f1s, color=colors, edgecolor="white")
    axes[1].axhline(0.7, color="green", linestyle="--", alpha=0.7, label="Good (0.7)")
    axes[1].axhline(0.4, color="orange", linestyle="--", alpha=0.7, label="Ok (0.4)")
    axes[1].set_ylim(0, 1.1)
    axes[1].set_title("F1 per Class")
    axes[1].legend(fontsize=9)
    for bar, s in zip(bars, f1s):
        axes[1].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02, f"{s:.2f}", ha="center", va="bottom", fontsize=10)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    if show:
        plt.show()
    plt.close(fig)


def save_backup(tag, files, acc, report):
    os.makedirs(BACKUP_DIR, exist_ok=True)
    i = 1
    while os.path.exists(os.path.join(BACKUP_DIR, f"{tag}_test{i}")):
        i += 1
    dest = os.path.join(BACKUP_DIR, f"{tag}_test{i}")
    os.makedirs(dest)
    for src, name in files:
        if os.path.exists(src):
            shutil.copy(src, os.path.join(dest, name))
    with open(os.path.join(dest, "summary.txt"), "w") as f:
        f.write(f"Accuracy : {acc * 100:.2f}%\n\n{report}")
    print(f"Backup saved → {dest}")


def new_run_dir(method, root=None):
    method_dir = os.path.join(root or MODEL_DIR, method)
    os.makedirs(method_dir, exist_ok=True)
    i = 1
    while True:
        run_dir = os.path.join(method_dir, f"run_{i:03d}")
        try:
            os.makedirs(run_dir)
            break
        except FileExistsError:
            i += 1
    print(f"Output folder → {run_dir}")
    return run_dir


def save_run_info(run_dir, info: dict):
    with open(os.path.join(run_dir, "run_info.txt"), "w") as f:
        for k, v in info.items():
            f.write(f"{k}: {v}\n")


def header_labels_block(class_names):
    cls_s = ", ".join(f'"{c}"' for c in class_names)
    dir_s = ", ".join(f'"{DIRECTION_MAP.get(str(c), str(c).upper())}"' for c in class_names)
    return (
        f"const char* CLASS_NAMES[{len(class_names)}] = {{{cls_s}}};\n"
        f"const char* DIRECTIONS[{len(class_names)}]  = {{{dir_s}}};\n\n"
    )
