<div align="center">

# ESP32-S3 Gesture Recognition

**Hand gesture recognition running entirely on an ESP32-S3 with an OV2640 camera. No PC and no cloud service is involved.**

[![Version](https://img.shields.io/badge/version-1.3-6a4ce2)](CHANGELOG.md)
![Board](https://img.shields.io/badge/board-ESP32--S3-e7352c)
![Camera](https://img.shields.io/badge/camera-OV2640-257de0)
![Models](https://img.shields.io/badge/models-INT8-008a17)
![Firmware](https://img.shields.io/badge/firmware-1.9_MB_of_8_MB-666666)

[Getting started](#getting-started) · [How it works](#how-it-works) · [Results](#results) · [Simulation](#simulation) · [Retraining](#retraining) · [Documentation](#documentation)

</div>

The firmware finds a hand in the camera picture and recognises five gestures: `like`, `dislike`, `stop`, `indexleft` and
`indexright`. Anything else is reported as `none`. `indexleft` means the person's own left.

> [!IMPORTANT]
> **Project status.** The firmware has been verified in an emulator only. It has not yet run on a physical board. Camera
> quality, wiring and power consumption are untested, and versions 1.1 to 1.3 have not been measured on the project's own photos.

## Getting started

### Hardware

- An ESP32-S3 board with 8 MB flash and octal (OPI) PSRAM
- An OV2640 camera; the pin assignment is listed in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md#camera)

There are four ways to install the firmware.

### Option 1: Arduino IDE, single file

1. Install **esp32** by Espressif in the Boards Manager and **espdlx** in the Library Manager.
2. Open [gesture_cam_single.ino](https://raw.githubusercontent.com/GuerinecheMI/simple-gesture-recognition/main/arduino/gesture_cam_single/gesture_cam_single.ino),
   select and copy everything, and paste it into an empty sketch. The file is almost 1 MB in size.
3. In the Tools menu select Board **ESP32S3 Dev Module**, PSRAM **OPI PSRAM**, Flash Size **8MB** and Partition Scheme
   **8M with spiffs (3MB APP/1.5MB SPIFFS)**.
4. If the board connects the camera differently, change the pins in `initCamera()`. Then upload.

### Option 2: Visual Studio Code with PlatformIO

1. Install [Visual Studio Code](https://code.visualstudio.com) and the **PlatformIO IDE** extension.
2. Open this folder with *File > Open Folder*. The first build downloads the ESP32 tools and takes several minutes.
3. Select the environment in the status bar, then build, upload and open the serial monitor.

| Environment | Purpose |
|---|---|
| `gesture_cam` | The firmware for the board |
| `sim_test` | The same recognition on six stored pictures; no camera needed |

The same steps in a terminal:

```
pio run -e gesture_cam
pio run -e gesture_cam -t upload
pio device monitor
```

### Option 3: Prebuilt firmware (Windows)

`flash.ps1` writes `release/gesture_cam.bin` (version 1.3) to the board. It needs the `esp32` boards package of the Arduino IDE.

### Option 4: Arduino IDE, separate files

Install the `esp32` boards package (3.3.12) and the `espdlx` library (1.2.0), open `firmware/gesture_cam/gesture_cam.ino`
and select:

| Setting | Value |
|---|---|
| Board | ESP32S3 Dev Module |
| PSRAM | OPI PSRAM |
| Partition Scheme | Custom (uses `partitions.csv` in the sketch folder) |
| Flash Size | 8MB |
| Flash Mode | QIO |

### Expected output

The serial monitor runs at 115200 baud. Messages appear on both the UART port and the native USB port.

```
SELFTEST PASS
READY, free PSRAM ..., hand detector in fast memory
FRAME hand 0.82 [101 85 212 196] | cnn like 0.97 | svm like +1.10 | ...
GESTURE like
SPEED 8.7 fps, slowest frame 149 ms
```

Send `c` or `s` to let the CNN or the SVM decide. All messages are described in
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md#serial-protocol).

### Troubleshooting

| Symptom | Action |
|---|---|
| Left and right are swapped | Set `HMIRROR` to 1 in the sketch |
| `ERR camera init` | Adapt the pins in `initCamera()` to the board |
| `ERR ... damaged` | The pasted text is incomplete: copy and paste the whole file again |
| `ERR no PSRAM`, `ERR hand detector` | PSRAM is disabled or too small |
| `hand detector in SLOW memory` | The fast memory was occupied: recognition works, but at about 5 instead of 8 frames per second |
| `SELFTEST FAIL` | The board does not reproduce the reference result: check PSRAM and the espdlx version (1.2.0) |
| The board restarts repeatedly | Flash Mode must be QIO unless the board has octal flash |

## How it works

```mermaid
flowchart LR
    A["Camera<br/>320x240"] --> B["Find the hand<br/><i>Espressif detector</i>"]
    B --> C["Describe it<br/><i>project CNN, 128 numbers</i>"]
    C --> D{"Decide<br/><i>CNN or SVM</i>"}
    D --> F(["Gesture"])
```

- **Two interchangeable deciders.** The CNN layer and the SVM are trained and used separately.
- **Up to three hands per frame.** The detector's best guess is often a face or part of a hand. If the first box shows no
  gesture, the next ones are examined.
- **Three of the last five frames** must agree before a gesture is reported.

## Results

### Recognition in the emulator

The complete application on an emulated ESP32-S3 at the speed of the real chip, watching people it has never seen through an
imitated OV2640 with sensor noise. The `GESTURE` line is counted; each gesture is shown for 1.5 seconds.

| | like | dislike | stop | left | right | **All** | False gestures |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| Bright light | 17/20 | 20/20 | 20/20 | 17/20 | 14/20 | **88%** | 6 of 100 scenes |
| Indoor light | 17/20 | 20/20 | 20/20 | 17/20 | 13/20 | **87%** | 5 of 100 |
| Bright, only the hand turned ¹ | as above | as above | as above | 17/20 | 16/20 | **90%** | 4 of 40 |
| Indoor, only the hand turned ¹ | as above | as above | as above | 18/20 | 15/20 | **90%** | 3 of 40 |

¹ The public photos contain nobody pointing sideways. Raised index fingers are therefore turned: the whole photo in the first two
rows, only the hand in the last two, which resembles real pointing more closely.

### Speed

| | Frames per second |
|---|:-:|
| Average | **8.7** |
| Slowest 5 seconds | 7.7 |
| Slowest single frame of 750 seconds (183 ms) | **5.5** |
| Version 1.2, for comparison | 1.4 to 2 |

The emulator reproduces the timing of the chip to within 4% of Espressif's measurements on real hardware. See
[docs/TESTING.md](docs/TESTING.md#speed).

### Accuracy on the project's own photos

These figures belong to **version 1.0**. Each room was scored by layers that had not been trained on that room. Versions 1.1 to
1.3 have not been measured on these photos.

| | CNN | SVM |
|---|:-:|:-:|
| **Full camera frames, complete pipeline** (550) | **74.4%** | 72.5% |
| Hand crops (1,642) | 87.1% | 85.0% |
| Both together (2,192) | 83.9% | 81.8% |
| False gestures, whole photos without a hand (601) | 1.3% | 1.3% |

| Full camera frames, CNN | stop | dislike | like | left | right |
|---|:-:|:-:|:-:|:-:|:-:|
| Correct | 97% | 78% | 70% | 64% | 62% |

### Versions

| Version | Main change | New room: crops / full frames | Firmware |
|---|---|:-:|:-:|
| **[1.3](https://github.com/GuerinecheMI/simple-gesture-recognition/tree/9b1726ed06d629a71e65a3c9870713e818cdc931)** | 8 instead of 2 frames per second: smaller CNN, faster hand detection | not measured yet | [.bin](https://github.com/GuerinecheMI/simple-gesture-recognition/raw/9b1726ed06d629a71e65a3c9870713e818cdc931/release/gesture_cam.bin) |
| [1.2](https://github.com/GuerinecheMI/simple-gesture-recognition/tree/632573a94f5e44eb2915433d7e74fb8129f0b89d) | Sees the whole pointing finger, tries up to three hands per frame, trained on camera-like pictures | not measured yet | [.bin](https://github.com/GuerinecheMI/simple-gesture-recognition/raw/632573a94f5e44eb2915433d7e74fb8129f0b89d/release/gesture_cam.bin) |
| [1.1](https://github.com/GuerinecheMI/simple-gesture-recognition/tree/188e9d4ca55790aa8311d3f89ca4c575d557e5fb) | Smooths the picture before looking for the hand: finds hands in noisy, dim pictures | not measured yet | [.bin](https://github.com/GuerinecheMI/simple-gesture-recognition/raw/188e9d4ca55790aa8311d3f89ca4c575d557e5fb/release/gesture_cam.bin) |
| [1.0](https://github.com/GuerinecheMI/simple-gesture-recognition/tree/f11372f7e72ece7365ef19272067cf9ce1b2a052) | CNN trained on 4,324 people, second look for like / left / right | 87% / 74% | [.bin](https://github.com/GuerinecheMI/simple-gesture-recognition/raw/f11372f7e72ece7365ef19272067cf9ce1b2a052/release/gesture_cam.bin) |
| [0.3](https://github.com/GuerinecheMI/simple-gesture-recognition/tree/0c47c7f26a50226c2893c7e0a707928c645aa815) | Uniform light and contrast for every crop, emulator | 54% / 40% ² | [.bin](https://github.com/GuerinecheMI/simple-gesture-recognition/raw/0c47c7f26a50226c2893c7e0a707928c645aa815/release/gesture_cam.bin) |
| [0.2](https://github.com/GuerinecheMI/simple-gesture-recognition/tree/a3abf14816b5eee25d917b52365f50574304cc1f) | First version entirely on the board | 30% / 7% ² | [.bin](https://github.com/GuerinecheMI/simple-gesture-recognition/raw/a3abf14816b5eee25d917b52365f50574304cc1f/release/gesture_cam.bin) |
| [0.1](https://github.com/GuerinecheMI/simple-gesture-recognition/tree/415749ec75e43006d7ab01c67cde908c9f603526) | Landmark models in Python | not measured | none |

The firmware file belongs at address 0x0 of the board, as in `flash.ps1`.

² Full camera frames only where a hand was found.

## Simulation

**QEMU (Linux x86_64).** Runs the compiled firmware and compares every step with a Python copy of the pipeline:

```bash
sudo apt-get install -y build-essential git ninja-build pkg-config python3-venv libglib2.0-dev libpixman-1-dev libslirp-dev libgcrypt20-dev
PYTHON=python3.12 tools/setup_sim.sh                       # once: toolchain, QEMU, Python packages (about 13 GB)
build/simtools/venv/bin/python tools/simulate.py           # build with arduino-cli, run, compare
build/simtools/venv/bin/python tools/simulate.py --pio     # the same with the PlatformIO build
build/simtools/venv/bin/python tools/live_sim.py DIR --chip-speed    # the whole application with an imitated camera
```

**Wokwi (Visual Studio Code).** Install the *Wokwi Simulator* extension, request its free licence, build `sim_test` in
PlatformIO and run *Wokwi: Start Simulator* from the command palette. **This route is prepared but untested.** See
[docs/TESTING.md](docs/TESTING.md#wokwi).

## Retraining

The project's own photos are not part of this repository. Retraining requires Python with
`torch onnx esp-ppq scikit-learn opencv-python`, photos in the layout below, and the
[HaGRID sample](https://huggingface.co/datasets/cj-mills/hagrid-sample-30k-384p) (1 GB).

```
img/train/<class>/*.jpg, img/test/<class>/*.jpg     hand crops
img/source/train_val_<class>/*.jpg                  full camera frames
```

```powershell
# 1. The CNN, on thousands of other people
python tools/hagrid_wide.py hagrid-sample-30k-384p.zip
python tools/train_wide.py
python tools/make_headers.py

# 2. What the CNN sees in the project's photos (delete data/own_features.npz first)
python tools/adapt_layers.py --tight img --frames img/source --frames-mirrored

# 3. The final layers: prints the test on the room left out, then writes them into the firmware
python tools/fit_layers.py --write

# 4. The single-file sketch
python tools/make_single.py
```

Then build and upload the firmware. Additional photos from new rooms, above all of pointing left and right, improve the
result more than any setting.

## Documentation

| Document | Content |
|---|---|
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Firmware design: pipeline, memory, configuration, serial protocol |
| [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md) | The complete development record, including rejected approaches and mistakes |
| [docs/TESTING.md](docs/TESTING.md) | Test methods, results and limits |
| [docs/REPOSITORY.md](docs/REPOSITORY.md) | Purpose of every file in the repository |
| [CHANGELOG.md](CHANGELOG.md) | Versions |

## Credits and licences

- Hand detector and gesture network: [espressif/esp-dl](https://github.com/espressif/esp-dl) (MIT, see `models/LICENSE.esp-dl`)
- Inference library: [espdlx](https://github.com/salernosimone/arduino-espdlx) (MIT)
- Training photos of other people: [HaGRID](https://github.com/hukenovs/hagrid), via the
  [30k sample](https://huggingface.co/datasets/cj-mills/hagrid-sample-30k-384p) (CC BY-SA 4.0). No HaGRID photo is included in
  this repository.
- Test hands: `firmware/sim_test/hands.png` from esp-dl, see [firmware/sim_test/SOURCES.md](firmware/sim_test/SOURCES.md)
