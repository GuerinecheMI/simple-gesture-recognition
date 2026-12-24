<div align="center">

# ✋ ESP32-S3 gesture recognition

**Hand gestures recognised entirely on a small camera board. No PC, no cloud.**

[![Version](https://img.shields.io/badge/version-1.3-6a4ce2)](CHANGELOG.md)
![Board](https://img.shields.io/badge/board-ESP32--S3-e7352c)
![Camera](https://img.shields.io/badge/camera-OV2640-257de0)
![Models](https://img.shields.io/badge/models-INT8-008a17)
![Firmware](https://img.shields.io/badge/firmware-1.9_MB_of_8_MB-666666)

👍 `like` · 👎 `dislike` · ✋ `stop` · 👈 👉 `indexleft` `indexright`

[Flash it](#-flash-it) · [How it works](#-how-it-works) · [Results](#-results) · [How we got here](docs/ITERATIONS.md) · [Simulate](#-simulate-it-without-a-board) · [Retrain](#-retrain)

</div>

## ⚡ Flash it

You need an ESP32-S3 with **8 MB flash** and **OPI PSRAM** and an OV2640 camera.

**Paste it into the Arduino IDE:** everything is in one file.

1. Boards Manager: install **esp32** by Espressif. Library Manager: install **espdlx**.
2. Open [gesture_cam_single.ino](https://raw.githubusercontent.com/GuerinecheMI/simple-gesture-recognition/main/arduino/gesture_cam_single/gesture_cam_single.ino),
   press Ctrl+A and Ctrl+C, and paste it into an empty sketch. It is almost 1 MB, so give the IDE a moment.
3. Tools menu: Board **ESP32S3 Dev Module**, PSRAM **OPI PSRAM**, Flash Size **8MB**, Partition Scheme **8M with spiffs
   (3MB APP/1.5MB SPIFFS)**.
4. Does your board wire the camera differently? Change the pins in `initCamera()`. Then Upload.

**Or flash the finished firmware** (Windows, needs only the esp32 boards package):

```powershell
.\flash.ps1
```

Open the serial monitor at 115200 baud:

```
SELFTEST PASS
READY, free PSRAM ..., hand detector in fast memory
FRAME hand 0.82 [101 85 212 196] | cnn like 0.97 | svm like +1.10 | ...
GESTURE like
SPEED 8.7 fps, slowest frame 149 ms
```

Send `c` or `s` to let the CNN or the SVM decide.

<details>
<summary><b>From Arduino IDE, with the sketch in its separate files</b></summary>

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

<details>
<summary><b>Something is wrong</b></summary>

| Problem | Fix |
|---|---|
| left and right swapped | `HMIRROR 1` in `gesture_cam.ino` |
| `ERR camera init` | change the pins in `initCamera()` to match your board |
| `ERR ... damaged` | the text did not arrive complete: copy and paste the whole file again |
| `ERR hand detector` | PSRAM is off, or too small |
| `hand detector in SLOW memory` | something else took the fast memory: it works, but at about 5 instead of 8 fps |
| `SELFTEST FAIL` | the board does not reproduce the PC result: check PSRAM and the espdlx version (1.2.0) |
| keeps restarting | Flash Mode must be QIO unless the board really has octal flash |
</details>

## 🧠 How it works

```mermaid
flowchart LR
    A["📷 Camera<br/>320x240"] --> B["Find the hand<br/><i>Espressif detector</i>"]
    B --> C["Describe it<br/><i>our CNN, 128 numbers</i>"]
    C --> D{"Decide<br/><i>CNN or SVM</i>"}
    D --> F(["Gesture"])
```

- **Two separate deciders.** The CNN layer and the SVM are trained and used separately; you choose which one counts.
- **Up to three hands per frame.** The detector's best guess is often a face or half a hand. If the first box shows no
  gesture, the next ones get a chance.
- **Three of the last five frames** must agree before `GESTURE` is reported.
- `indexleft` means **the person's own left**.

## 📊 Results

### In the emulator, with a pretend camera

The complete app on the emulated ESP32-S3, running as fast as the real chip would, watching people it has never seen through
a pretend OV2640 with sensor noise. Counted is the `GESTURE` line it prints; each gesture is shown for 1.5 seconds.

| | like | dislike | stop | left | right | **all** | false gestures |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| Bright light | 17/20 | 20/20 | 20/20 | 17/20 | 14/20 | **88%** | 6 of 100 scenes |
| Indoor light | 17/20 | 20/20 | 20/20 | 17/20 | 13/20 | **87%** | 5 of 100 |
| Bright, only the hand turned ¹ | ″ | ″ | ″ | 17/20 | 16/20 | **90%** | 4 of 40 |
| Indoor, only the hand turned ¹ | ″ | ″ | ″ | 18/20 | 15/20 | **90%** | 3 of 40 |

It never named a wrong gesture; what is missing was not reported. Nearly all false gestures are other hand signs, the
hardest case.

¹ The public photo set has nobody pointing sideways, so raised index fingers are turned: the whole photo in the first two
rows, only the hand in the last two, which looks more like real pointing.

### Speed

| | frames per second |
|---|:-:|
| Average | **8.7** |
| Slowest 5 seconds | 7.7 |
| Slowest single frame of 750 seconds (183 ms) | **5.5** |
| Version 1.2, for comparison | 1.4 to 2 |

QEMU does not run at the speed of the chip by itself. `tools/timing` counts what every instruction and every access to the slow
memory costs on the ESP32-S3 and sets the clock accordingly. Checked against Espressif's own measurements on real chips:
**within 4% for seven networks**, with one core and with two (`tools/chip_speed.py`). To keep to 5 frames a second whatever
happens, the app looks at no further hand once a frame would take more than 185 ms.

> [!NOTE]
> **Never run on a physical board so far.** The noise levels are partly assumptions (see `tools/live_sim.py`). The app prints
> its real speed every 5 seconds.

### On our own photos

Version 1.0, each room scored by layers that never saw that room. **1.2 and 1.3 have not been scored on these photos yet:**
their CNN learned from other people only.

| | CNN | SVM |
|---|:-:|:-:|
| **Full camera frames, start to finish** (550): what the board sees | **74.4%** | 72.5% |
| Hand crops (1,642): the hand already cut out | 87.1% | 85.0% |
| Both together (2,192) | 83.9% | 81.8% |
| False gesture, whole photos without a hand (601) | 1.3% | 1.3% |

| Full frames, CNN | stop | dislike | like | left | right |
|---|:-:|:-:|:-:|:-:|:-:|
| Right | 97% | 78% | 70% | 64% | 62% |

<div align="center"><img src="docs/accuracy.svg" alt="Right answers per iteration in a room not used in training, up to version 1.0: 87% on hand crops, 74% on full camera frames" width="760"></div>

| Version | What changed | New room: crops / full frames | Firmware |
|---|---|:-:|:-:|
| **[1.3](https://github.com/GuerinecheMI/simple-gesture-recognition/tree/9b1726ed06d629a71e65a3c9870713e818cdc931)** | 8 instead of 2 frames per second: smaller CNN, faster hand detection | not measured yet | [.bin](https://github.com/GuerinecheMI/simple-gesture-recognition/raw/9b1726ed06d629a71e65a3c9870713e818cdc931/release/gesture_cam.bin) |
| [1.2](https://github.com/GuerinecheMI/simple-gesture-recognition/tree/632573a94f5e44eb2915433d7e74fb8129f0b89d) | Sees the whole pointing finger, tries up to three hands per frame, trained on camera-like pictures | not measured yet | [.bin](https://github.com/GuerinecheMI/simple-gesture-recognition/raw/632573a94f5e44eb2915433d7e74fb8129f0b89d/release/gesture_cam.bin) |
| [1.1](https://github.com/GuerinecheMI/simple-gesture-recognition/tree/188e9d4ca55790aa8311d3f89ca4c575d557e5fb) | Smooths the picture before looking for the hand: finds hands in noisy, dim pictures | not measured yet | [.bin](https://github.com/GuerinecheMI/simple-gesture-recognition/raw/188e9d4ca55790aa8311d3f89ca4c575d557e5fb/release/gesture_cam.bin) |
| [1.0](https://github.com/GuerinecheMI/simple-gesture-recognition/tree/f11372f7e72ece7365ef19272067cf9ce1b2a052) | CNN trained on 4,324 people, second look for like / left / right | 87% / 74% | [.bin](https://github.com/GuerinecheMI/simple-gesture-recognition/raw/f11372f7e72ece7365ef19272067cf9ce1b2a052/release/gesture_cam.bin) |
| [0.3](https://github.com/GuerinecheMI/simple-gesture-recognition/tree/0c47c7f26a50226c2893c7e0a707928c645aa815) | Same light and contrast for every crop, emulator | 54% / 40% ² | [.bin](https://github.com/GuerinecheMI/simple-gesture-recognition/raw/0c47c7f26a50226c2893c7e0a707928c645aa815/release/gesture_cam.bin) |
| [0.2](https://github.com/GuerinecheMI/simple-gesture-recognition/tree/a3abf14816b5eee25d917b52365f50574304cc1f) | First version entirely on the board | 30% / 7% ² | [.bin](https://github.com/GuerinecheMI/simple-gesture-recognition/raw/a3abf14816b5eee25d917b52365f50574304cc1f/release/gesture_cam.bin) |
| [0.1](https://github.com/GuerinecheMI/simple-gesture-recognition/tree/415749ec75e43006d7ab01c67cde908c9f603526) | Landmark models in Python | – | – |

The number leads to the code of that version. Its firmware goes to address 0x0 of the board, as in `flash.ps1`.

² Full frames only where a hand was found.

The whole story, with the attempts that failed, is in **[docs/ITERATIONS.md](docs/ITERATIONS.md)**.

## 🖥 Simulate it without a board

Runs the compiled firmware in Espressif's QEMU and compares every step with the Python copy, on the same frame bytes.
Linux x86_64:

```bash
sudo apt-get install -y build-essential git ninja-build pkg-config python3-venv libglib2.0-dev libpixman-1-dev libslirp-dev libgcrypt20-dev
PYTHON=python3.12 tools/setup_sim.sh                 # once: toolchain, QEMU, Python packages (about 13 GB)
build/simtools/venv/bin/python tools/simulate.py     # build, run, compare
build/simtools/venv/bin/python tools/simulate.py --photos DIR     # DIR/<class>/*.jpg as 320x240 camera frames
build/simtools/venv/bin/python tools/live_sim.py DIR              # the whole app with a pretend OV2640
build/simtools/venv/bin/python tools/live_sim.py DIR --chip-speed # the same, as fast as the real chip would be
```

<details>
<summary><b>What it checks</b></summary>

- `firmware/sim_test` includes the unmodified `gesture_cam/pipeline.h` and reads frames from flash instead of a camera.
- Compared exactly: the detector's six output tensors, the boxes, the crop and the 128 CNN features. Scores and decisions:
  to rounding.
- It also checks free memory over repeated frames, and that `gesture_cam` stops cleanly when there is no camera.
- QEMU is built from source with `tools/qemu-esp32s3.patch`, which fixes two instructions in the 20261109 release:
  `EE.LD.ACCX.IP` dropped the sign of negative values (the detector then sees a hand in every frame), and saturating
  additions stopped at -127 instead of -128.
- `firmware/live_sim` is the unmodified `gesture_cam` app; only the four camera driver calls are replaced.
- It says nothing about camera image quality, pins or power.

It can also run on GitHub: *Actions > Simulate firmware > Run workflow* (the button appears once the workflow is on `main`).
</details>

## 🔁 Retrain

Our photos are not in this repository. You need Python with `torch onnx esp-ppq scikit-learn opencv-python`, photos in
the layout below, and the [HaGRID sample](https://huggingface.co/datasets/cj-mills/hagrid-sample-30k-384p) (1 GB).

```
img/train/<class>/*.jpg, img/test/<class>/*.jpg     hand crops
img/source/train_val_<class>/*.jpg                  full camera frames
```

```powershell
# 1. The CNN, on thousands of other people
python tools/hagrid_wide.py hagrid-sample-30k-384p.zip
python tools/train_wide.py
python tools/make_headers.py

# 2. What the CNN sees in our photos (delete data/own_features.npz first)
python tools/adapt_layers.py --tight img --frames img/source --frames-mirrored

# 3. The final layers: prints the test on the room left out, then writes them into the firmware
python tools/fit_layers.py --write
```

Then compile and upload (`python tools/make_single.py` updates the one-file sketch). More photos from new rooms, above all of pointing left and right, help more than any setting.

## 📁 What is where

| | |
|---|---|
| `arduino/gesture_cam_single` | the sketch as one file to paste, made by `tools/make_single.py` |
| `firmware/gesture_cam` | the sketch; `pipeline.h` holds everything from frame to answer |
| `firmware/sim_test` | the same pipeline on stored frames, for the emulator |
| `firmware/live_sim` | the whole app with a pretend camera, for the emulator |
| `firmware/speed_test` | times single networks, to check the speed of the emulator |
| `models` | the INT8 networks |
| `tools` | training, testing, emulator |
| `release` | firmware ready to flash |
| `train_rf.py`, `train_mlp_cnn.py`, `gesture_common.py`, `split_dataset.py` | the first, landmark-based version; not used by the firmware |

## 🙏 Credits

- Hand detector and gesture network: [espressif/esp-dl](https://github.com/espressif/esp-dl) (MIT, see `models/LICENSE.esp-dl`)
- Inference library: [espdlx](https://github.com/salernosimone/arduino-espdlx) (MIT)
- Training photos of other people: [HaGRID](https://github.com/hukenovs/hagrid), via the
  [30k sample](https://huggingface.co/datasets/cj-mills/hagrid-sample-30k-384p) (CC BY-SA 4.0). No photo is in this repository.
