<div align="center">

# ✋ ESP32-S3 gesture recognition

**Hand gestures recognised entirely on a small camera board. No PC, no cloud.**

[![Version](https://img.shields.io/badge/version-1.0-6a4ce2)](CHANGELOG.md)
![Board](https://img.shields.io/badge/board-ESP32--S3-e7352c)
![Camera](https://img.shields.io/badge/camera-OV2640-257de0)
![Models](https://img.shields.io/badge/models-INT8-008a17)
![Firmware](https://img.shields.io/badge/firmware-3.5_MB_of_8_MB-666666)

👍 `like` · 👎 `dislike` · ✋ `stop` · 👈 👉 `indexleft` `indexright`

[Flash it](#-flash-it) · [How it works](#-how-it-works) · [Results](#-results) · [How we got here](docs/ITERATIONS.md) · [Simulate](#-simulate-it-without-a-board) · [VS Code](#-vs-code-and-platformio) · [Retrain](#-retrain)

</div>

## ⚡ Flash it

You need an ESP32-S3 with **8 MB flash** and **OPI PSRAM**, an OV2640 camera, and the `esp32` boards package from
Arduino IDE.

```powershell
.\flash.ps1
```

Open the serial monitor at 115200 baud:

```
SELFTEST PASS
READY, free PSRAM ...
FRAME hand 0.82 [101 85 212 196] | cnn like 0.97 | svm like +1.10 | ...
GESTURE like
REACTION ... ms
SPEED camera ... fps | ... answers/s | hand detector ...
```

Send `c` or `s` to let the CNN or the SVM decide.

<details>
<summary><b>From Arduino IDE</b></summary>

Install the `espdlx` library (1.2.0), open `firmware/gesture_cam/gesture_cam.ino` and choose:

| Setting | Value |
|---|---|
| Board | ESP32S3 Dev Module |
| PSRAM | OPI PSRAM |
| Partition Scheme | Custom (uses `partitions.csv` in the sketch folder) |
| Flash Size | 8MB |
| Flash Mode | QIO |

Messages appear on both the UART port and the S3's native USB port, so either cable works.
</details>

**With VS Code instead:** see [VS Code and PlatformIO](#-vs-code-and-platformio).

<details>
<summary><b>Something is wrong</b></summary>

| Problem | Fix |
|---|---|
| left and right swapped | `HMIRROR 1` in `gesture_cam.ino` |
| `ERR camera init` | change the pins in `initCamera()` to match your board |
| `ERR second look` | PSRAM is off, or too small |
| `SELFTEST FAIL` | the board does not reproduce the PC result: check PSRAM and the espdlx version (1.2.0) |
| keeps restarting | Flash Mode must be QIO unless the board really has octal flash |
</details>

## 🧠 How it works

```mermaid
flowchart LR
    A["📷 Camera<br/>320x240"] --> B["Find the hand<br/><i>Espressif detector</i>"]
    B --> C["Describe it<br/><i>our CNN, 128 numbers</i>"]
    C --> D{"Decide<br/><i>CNN or SVM</i>"}
    D -- "stop, dislike, none" --> F(["Gesture"])
    D -- "like, left, right" --> E["Second look<br/><i>Espressif gesture network<br/>+ our layer</i>"]
    E --> F
```

- **Two separate deciders.** The CNN layer and the SVM are trained and used separately; you choose which one counts.
- **Second look.** Our CNN is good at telling *whether* there is a gesture, but takes many pointing fingers for a thumb.
  For like, left and right a second network looks as well and picks one of the three. It never adds a gesture.
- **Three frames in a row** must agree before `GESTURE` is reported.
- **Both cores work at once** (`live.h`): one looks for the hand in the next frame while the other judges the last one.
- `indexleft` means **the person's own left**.

## 📊 Results

<div align="center"><img src="docs/accuracy.svg" alt="Right answers per iteration in a room not used in training. Final version: 87% on hand crops, 74% on full camera frames" width="760"></div>

On our own photos, each room scored by layers that never saw that room:

| | CNN | SVM |
|---|:-:|:-:|
| **All photos** (2,192) | **83.9%** | 81.8% |
| Hand crops (1,642) | 87.1% | 85.0% |
| **Full camera frames, start to finish** (550) | **74.4%** | 72.5% |
| False gesture, whole photos without a hand (601) | 1.3% | 1.3% |

| Full frames, CNN | stop | dislike | like | left | right |
|---|:-:|:-:|:-:|:-:|:-:|
| Right | 97% | 78% | 70% | 64% | 62% |

> [!NOTE]
> **Expect about 74% on the board, not 84%:** most of the photos are ready-made hand crops, which are easier. The settings
> were chosen on these same photos, and the shipped layers learned from both rooms, so a third room is needed for an
> unbiased figure. **Everything ran in an emulator so far, never on a physical board.**

| Version | What changed | New room: crops / full frames |
|---|---|:-:|
| **1.0** | CNN trained on 4,324 people, second look for like / left / right | **87% / 74%** |
| 0.3 | Same light and contrast for every crop, emulator | 54% / 40% ¹ |
| 0.2 | First version entirely on the board | 30% / 7% ¹ |
| 0.1 | Landmark models in Python | – |

¹ Full frames only where a hand was found.

The whole story, with the attempts that failed, is in **[docs/ITERATIONS.md](docs/ITERATIONS.md)**.

## ⏱ Speed

The goal is at least 5 answers per second. **These are estimates, no board has confirmed them.** They use Espressif's
published times for this chip (hand detector 129 ms, second look 74 ms) and our own guess for the rest. The board prints
the real figures as `SPEED` and `REACTION`.

| `LIVE_MODE` in `gesture_cam.ino` | Answers per second | Right gesture reported ¹ | Also a wrong one ¹ | Typical reaction |
|---|:-:|:-:|:-:|:-:|
| `ONE_CORE`, as in version 1.0 | about 4 for like / left / right | 124 of 200 | 10 | 0.7 s |
| **`TWO_CORES`** (default) | **about 7, always** | **134 of 200** | 16 | **0.5 s** |
| `TWO_CORES`, `STABLE_FRAMES 4` | about 7, always | 125 of 200 | 8 | 0.6 s |
| `REALTIME` (experiment) | about 12 | 145 of 200 | 33 | 0.6 s |

¹ `tools/live_model.py`: short films made from 240 public photos, of people the CNN was not trained on.

`TWO_CORES` gives exactly the same answers as `ONE_CORE`, frame by frame; the emulator checks this. At its 10 MHz clock the
camera should deliver about 12 frames per second, so it is not the limit.

## 📷 With a camera-like picture

The OV2640 is softer, noisier and paler than the photos. `tools/camera_look.py` imitates that. **The values are assumed**,
nobody measured this camera. Same 240 photos, CNN:

| Right answers of 40 | like | dislike | stop | left | right | none |
|---|:-:|:-:|:-:|:-:|:-:|:-:|
| Clean | 33 | 33 | 33 | 19 | 8 | 36 |
| Greenish | 29 | 30 | 31 | 7 | 3 | 34 |
| Warm | 30 | 32 | 31 | 14 | 3 | 30 |
| Dim light | 23 | 23 | 28 | 4 | 1 | 36 |

Dim light hurts most, because the hand is found less often: **use good light.** The left and right photos are upright ones
turned on their side, harder than real pointing.

<div align="center"><img src="docs/camera_look.png" alt="Six hands, clean and with the greenish, warm and dim camera look" width="760"></div>

## 🖥 Simulate it without a board

Runs the compiled firmware in Espressif's QEMU and compares every step with the Python copy, on the same frame bytes.
Linux x86_64:

```bash
sudo apt-get install -y build-essential git ninja-build pkg-config python3-venv libglib2.0-dev libpixman-1-dev libslirp-dev libgcrypt20-dev
PYTHON=python3.12 tools/setup_sim.sh                 # once: toolchain, QEMU, Python packages (about 13 GB)
build/simtools/venv/bin/python tools/simulate.py     # build, run, compare
build/simtools/venv/bin/python tools/simulate.py --photos DIR     # DIR/<class>/*.jpg as 320x240 camera frames
build/simtools/venv/bin/python tools/simulate.py --camera-look    # pictures as they are and with an OV2640-like look
build/simtools/venv/bin/python tools/live_model.py                # estimated speed and reaction of the three modes
```

<details>
<summary><b>What it checks</b></summary>

- `firmware/sim_test` includes the unmodified `gesture_cam/pipeline.h` and reads frames from flash instead of a camera.
- Compared exactly: the detector's six output tensors, box, both crops, the 128 CNN features and the 5,120 of the second
  look. Scores and decisions: to rounding.
- The live test plays 80 moving camera frames (a hand comes in, changes gesture, leaves) in all three modes: same answers
  from two cores as from one, same gestures reported, every frame handed back, no memory lost.
- It also checks free memory over repeated frames, and that `gesture_cam` stops cleanly when there is no camera.
- QEMU is built from source with `tools/qemu-esp32s3.patch`, which fixes two instructions in the 20261109 release:
  `EE.LD.ACCX.IP` dropped the sign of negative values (the detector then sees a hand in every frame), and saturating
  additions stopped at -127 instead of -128.
- It says nothing about camera image quality, pins, speed or power.

It can also run on GitHub: *Actions > Simulate firmware > Run workflow* (the button appears once the workflow is on `main`).
</details>

## 🧩 VS Code and PlatformIO

1. Install [VS Code](https://code.visualstudio.com) and its **PlatformIO IDE** extension.
2. *File > Open Folder* and choose this folder. The first build downloads the ESP32 tools, so it takes a while.
3. At the bottom of the window, pick the environment, then click:

| Environment | What it is |
|---|---|
| `gesture_cam` | the real firmware |
| `sim_test` | the same recognition on six stored pictures, no camera needed |

| Button | Does | In a terminal |
|---|---|---|
| ✓ | Build | `pio run -e gesture_cam` |
| → | Flash the board | `pio run -e gesture_cam -t upload` |
| 🔌 | Serial monitor | `pio device monitor` |

`platformio.ini` uses the same core (3.3.12), library (espdlx 1.2.0) and memory settings as the Arduino build. The sketches
in `firmware/` are not copied or changed.

**Simulate in VS Code (Wokwi).** Install the **Wokwi Simulator** extension and request its free licence
(<kbd>F1</kbd> > *Wokwi: Request a New License*). Build `sim_test`, then <kbd>F1</kbd> > *Wokwi: Start Simulator*. Every
picture with a hand gives a line that ends with two answers, first the CNN's, then the SVM's:

```
SIM DET_LOOK 0 ... like like
```

The pictures are, from 0 to 5: like, dislike, stop, indexleft, indexright, none. They were picked because they are
recognised, so they say nothing about accuracy (`tools/sim_pictures.py`).

> [!WARNING]
> **Wokwi is not tested yet.** The same file runs in Espressif's QEMU. The neural networks use special
> ESP32-S3 instructions; Wokwi [added some of them](https://github.com/wokwi/wokwi-features/issues/988), but nobody has
> checked that all of ours are there. An `IllegalInstruction` error would mean one is missing. Wokwi has no OV2640 camera
> as far as we know, so `gesture_cam` should stop at `ERR camera init`.

On Linux, `tools/simulate.py --pio` runs all the checks above on PlatformIO's build.

## 🔁 Retrain

Our photos are not in this repository. You need Python with `torch onnx esp-ppq scikit-learn opencv-python`, photos in
the layout below, and the [HaGRID sample](https://huggingface.co/datasets/cj-mills/hagrid-sample-30k-384p) (1 GB).

```
img/train/<class>/*.jpg, img/test/<class>/*.jpg     hand crops
img/source/train_val_<class>/*.jpg                  full camera frames
```

```powershell
# 1. The CNN, on thousands of other people
python tools/hagrid_crops.py hagrid-sample-30k-384p.zip
python train.py --people data/hagrid.npz --save models/people_features.npz
python tools/make_headers.py

# 2. What both networks see in our photos (delete data/own_features.npz after changing the CNN or the photos)
python tools/adapt_layers.py --tight img --frames img/source --frames-mirrored
python tools/train_on_espressif.py --tight img --frames img/source --frames-mirrored

# 3. The final layers: prints the test on the room left out, then writes them into the firmware
python tools/fit_layers.py img --write
```

Then compile and upload. More photos from new rooms, above all of pointing left and right, help more than any setting.

## 📁 What is where

| | |
|---|---|
| `firmware/gesture_cam` | the sketch; `pipeline.h` holds everything from frame to answer, `live.h` spreads it over both cores |
| `firmware/sim_test` | the same pipeline on stored frames, for the emulator |
| `platformio.ini`, `pio` | the same two sketches for PlatformIO |
| `wokwi.toml`, `diagram.json` | the Wokwi simulator |
| `models` | the three INT8 networks |
| `tools` | training, testing, emulator |
| `release` | firmware ready to flash |
| `train_rf.py`, `train_mlp_cnn.py`, `gesture_common.py`, `split_dataset.py` | the first, landmark-based version; not used by the firmware |

## 🙏 Credits

- Hand detector and gesture network: [espressif/esp-dl](https://github.com/espressif/esp-dl) (MIT, see `models/LICENSE.esp-dl`)
- Inference library: [espdlx](https://github.com/salernosimone/arduino-espdlx) (MIT)
- Training photos of other people: [HaGRID](https://github.com/hukenovs/hagrid), via the
  [30k sample](https://huggingface.co/datasets/cj-mills/hagrid-sample-30k-384p) (CC BY-SA 4.0). No photo is in this repository.
