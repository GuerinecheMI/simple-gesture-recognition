<div align="center">

# ESP32-S3 Gesture Recognition

**Hand gesture recognition running entirely on an ESP32-S3 with an OV2640 camera. No PC and no cloud service is involved.**

[![Version](https://img.shields.io/badge/version-1.0%20%2B%20unreleased-6a4ce2)](CHANGELOG.md)
![Board](https://img.shields.io/badge/board-ESP32--S3-e7352c)
![Camera](https://img.shields.io/badge/camera-OV2640-257de0)
![Models](https://img.shields.io/badge/models-INT8-008a17)
![Firmware](https://img.shields.io/badge/firmware-3.5_MB_of_8_MB-666666)

[Getting started](#getting-started) · [How it works](#how-it-works) · [Results](#results) · [Simulation](#simulation) · [Retraining](#retraining) · [Documentation](#documentation)

</div>

The firmware finds a hand in the camera picture and recognises five gestures: `like`, `dislike`, `stop`, `indexleft` and
`indexright`. Anything else is reported as `none`. `indexleft` means the person's own left.

> [!IMPORTANT]
> **Project status.** The firmware has been verified in an emulator only. It has not yet run on a physical board. All speed
> figures are estimates, and camera quality, wiring and power consumption are untested.

## Getting started

### Hardware

- An ESP32-S3 board with 8 MB flash and octal (OPI) PSRAM
- An OV2640 camera; the pin assignment is listed in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md#camera)

### Visual Studio Code with PlatformIO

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

### Arduino IDE

Install the `esp32` boards package (3.3.12) and the `espdlx` library (1.2.0), open `firmware/gesture_cam/gesture_cam.ino`
and select:

| Setting | Value |
|---|---|
| Board | ESP32S3 Dev Module |
| PSRAM | OPI PSRAM |
| Partition Scheme | Custom (uses `partitions.csv` in the sketch folder) |
| Flash Size | 8MB |
| Flash Mode | QIO |

### Prebuilt firmware

`flash.ps1` writes `release/gesture_cam.bin` to the board. It needs the `esp32` boards package of the Arduino IDE. **This
file is still version 1.0**; build from source to obtain the two-core version.

### Expected output

The serial monitor runs at 115200 baud. Messages appear on both the UART port and the native USB port.

```
SELFTEST PASS
READY, free PSRAM ...
FRAME hand 0.82 [101 85 212 196] | cnn like 0.97 | svm like +1.10 | ...
GESTURE like
REACTION ... ms
SPEED camera ... fps | ... answers/s | hand detector ...
```

Send `c` or `s` to let the CNN or the SVM decide. All messages are described in
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md#serial-protocol).

### Troubleshooting

| Symptom | Action |
|---|---|
| Left and right are swapped | Set `HMIRROR` to 1 in `gesture_cam.ino` |
| `ERR camera init` | Adapt the pins in `initCamera()` to the board |
| `ERR no PSRAM`, `ERR second look` | PSRAM is disabled or too small |
| `SELFTEST FAIL` | The board does not reproduce the reference result: check PSRAM and the espdlx version (1.2.0) |
| The board restarts repeatedly | Flash Mode must be QIO unless the board has octal flash |
| Too many wrong gestures | Set `STABLE_FRAMES` to 4 in `gesture_cam.ino` |

## How it works

```mermaid
flowchart LR
    A["Camera<br/>320x240"] --> B["Find the hand<br/><i>Espressif detector</i>"]
    B --> C["Describe it<br/><i>project CNN, 128 numbers</i>"]
    C --> D{"Decide<br/><i>CNN or SVM</i>"}
    D -- "stop, dislike, none" --> F(["Gesture"])
    D -- "like, left, right" --> E["Second look<br/><i>Espressif gesture network<br/>+ project layer</i>"]
    E --> F
```

- **Two interchangeable deciders.** The CNN layer and the SVM are trained and used separately.
- **Second look.** The CNN reliably tells whether there is a gesture, but mistakes many pointing fingers for a thumb. For
  like, left and right a second network therefore chooses one of the three. It never adds a gesture.
- **Three matching frames in a row** are required before a gesture is reported.
- **Both processor cores work in parallel.** One searches the next frame for a hand while the other evaluates the last one.

## Results

### Accuracy

Measured on the project's own photos. Each room was scored by layers that had not been trained on that room.

| | CNN | SVM |
|---|:-:|:-:|
| **All photos** (2,192) | **83.9%** | 81.8% |
| Hand crops (1,642) | 87.1% | 85.0% |
| **Full camera frames, complete pipeline** (550) | **74.4%** | 72.5% |
| False gestures, whole photos without a hand (601) | 1.3% | 1.3% |

| Full camera frames, CNN | stop | dislike | like | left | right |
|---|:-:|:-:|:-:|:-:|:-:|
| Correct | 97% | 78% | 70% | 64% | 62% |

About 74% should be expected in practice, not 84%, because most of the photos are ready-made hand crops, which are easier.
The caution settings were chosen on these same photos and the shipped layers learned from both rooms, so an unbiased figure
requires photos from a third room.

### Speed

The requirement is at least 5 answers per second. **The following values are estimates**, based on Espressif's published
times for this chip and on assumptions for the remaining steps.

| Mode | Answers per second | Correct gesture reported | Wrong gesture reported as well | Typical reaction |
|---|:-:|:-:|:-:|:-:|
| `ONE_CORE` (version 1.0) | about 4 for like, left, right | 124 of 200 | 10 | 0.7 s |
| **`TWO_CORES`** (default) | **about 7** | **134 of 200** | **16** | **0.5 s** |
| `TWO_CORES`, `STABLE_FRAMES 4` | about 7 | 125 of 200 | 8 | 0.6 s |
| `REALTIME` (experimental) | about 12 | 145 of 200 | 33 | 0.6 s |

The method, and the results with an imitated OV2640 picture, are described in [docs/TESTING.md](docs/TESTING.md). In short:
dim light reduces recognition considerably, so good lighting is recommended.

## Simulation

**QEMU (Linux x86_64).** Runs the compiled firmware and compares every step with a Python copy of the pipeline:

```bash
sudo apt-get install -y build-essential git ninja-build pkg-config python3-venv libglib2.0-dev libpixman-1-dev libslirp-dev libgcrypt20-dev
PYTHON=python3.12 tools/setup_sim.sh                       # once: toolchain, QEMU, Python packages (about 13 GB)
build/simtools/venv/bin/python tools/simulate.py           # build with arduino-cli, run, compare
build/simtools/venv/bin/python tools/simulate.py --pio     # the same with the PlatformIO build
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
python tools/hagrid_crops.py hagrid-sample-30k-384p.zip
python train.py --people data/hagrid.npz --save models/people_features.npz
python tools/make_headers.py

# 2. What both networks see in the project's photos (delete data/own_features.npz after changing the CNN or the photos)
python tools/adapt_layers.py --tight img --frames img/source --frames-mirrored
python tools/train_on_espressif.py --tight img --frames img/source --frames-mirrored

# 3. The final layers: prints the test on the room left out, then writes them into the firmware
python tools/fit_layers.py img --write
```

Then build and upload the firmware. Additional photos from new rooms, above all of pointing left and right, improve the
result more than any setting.

## Documentation

| Document | Content |
|---|---|
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Firmware design: pipeline, processor cores, memory, configuration, serial protocol |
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
