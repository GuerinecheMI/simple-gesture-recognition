# ESP32-S3 gesture recognition

Recognises **like, dislike, stop, indexleft, indexright** (and "none") on an ESP32-S3 with an OV2640 camera.
Everything runs on the board.

```
camera 320x240 -> hand detector -> square crop -> CNN (INT8) -> decision layer -> GESTURE like
                  Espressif esp-dl                 96x96, 128 features  CNN or SVM
```

The older landmark-based version (`train_rf.py`, `train_mlp_cnn.py`, `gesture_common.py`, `split_dataset.py`)
is still here; the firmware does not use it.

## Flash it

Needs an ESP32-S3 with 8 MB flash and OPI PSRAM, and the `esp32` boards package from Arduino IDE.

```powershell
.\flash.ps1
```

Then open the serial monitor at 115200 baud:

```
SELFTEST PASS
READY, free PSRAM ...
FRAME hand 0.82 [101 85 212 196] | cnn like 0.97 | svm like +1.10 | ...
GESTURE like
```

Send `c` or `s` to let the CNN or the SVM layer decide. Both are printed on every frame.

**From Arduino IDE:** install the `espdlx` library, open `firmware/gesture_cam/gesture_cam.ino`, choose
*ESP32S3 Dev Module*, PSRAM = *OPI PSRAM*, Partition Scheme = *Huge APP*, Flash Size = *8MB*, Flash Mode = *QIO*.
Messages appear on both the UART port and the S3's native USB port, so either cable works.

| Problem | Fix |
|---|---|
| left and right swapped | `HMIRROR 1` in `gesture_cam.ino` |
| `ERR camera init` | change the pins in `initCamera()` to match your board |
| `SELFTEST FAIL` | the board does not reproduce the PC result: check PSRAM and the espdlx version (1.2.0) |
| keeps restarting | Flash Mode must be QIO unless the board really has octal flash |

## The two decision layers

The CNN turns each crop into 128 numbers. Either layer then computes `score[c] = dot(W[c], features) + B[c]`
and takes the highest score:

- **CNN layer**: trained with the network; softmax probability, below 0.60 becomes "none".
- **SVM layer**: a linear one-vs-rest SVM (scikit-learn) trained on the same features; if no class scores above 0,
  the answer is "none".

The arithmetic is the same size, so the SVM costs no extra time. See `decide()` in `pipeline.h`.

## Measured results

INT8 weights, on the PC, with the integer arithmetic the board uses. **Not yet run on a physical board**, only in
[simulation](#simulate-it-without-a-board).

The full-frame rows use the corrected Python detector and the firmware's full-colour detector input. With esp-dl's own
RGB565 conversion, which darkens the picture slightly, the detector finds fewer hands: 73.1% and 75.9%.

| Test | CNN layer | SVM layer |
|---|---|---|
| Hand crops, last fifth of each recording (707) | 97.2% | 97.2% |
| Full camera frames, same split (108): right gesture | 78.7% | 80.6% |
| ... wrong gesture | 0 | 0 |
| Scenes without a hand (601, mostly seen in training): false gestures | 1 | 2 |

The frames without an answer are mostly the detector missing a hand held in front of a face (`indexright`: 7 of 22).
The detector threshold (0.15) was chosen on these same 108 frames, so expect slightly less elsewhere.

**It is reliable only in conditions like its training data.** That data is two recordings in two rooms. Trained on one
room and tested on the other, only 30% (one way) and 7% (the other) of gestures are named correctly, and most errors are "none". For a new place or camera, record there and retrain.

## Simulate it without a board

Runs the compiled firmware in Espressif's QEMU and compares it with the Python pipeline on the same frame bytes.
Linux x86_64:

```bash
sudo apt-get install -y build-essential git ninja-build pkg-config python3-venv libglib2.0-dev libpixman-1-dev libslirp-dev libgcrypt20-dev
PYTHON=python3.12 tools/setup_sim.sh                 # once: toolchain, QEMU, Python packages in build/simtools (about 13 GB)
build/simtools/venv/bin/python tools/simulate.py     # build, run, compare
```

Or on GitHub: *Actions > Simulate firmware > Run workflow* (the button appears once the workflow is on `main`).

- `firmware/sim_test` includes the unmodified `gesture_cam/pipeline.h` and reads frames from flash instead of a camera.
- Compared exactly: the detector's six output tensors, box, crop and 128 features. Score and decisions: to rounding.
- It also checks free memory over repeated frames, and that `gesture_cam` stops cleanly when there is no camera.
- QEMU is built from source with `tools/qemu-accx.patch`. The 20261109 release loads negative 40-bit values without
  their sign (`EE.LD.ACCX.IP`), which makes the detector report a hand with score 1.00 in every frame.

It says nothing about camera image quality, pins, speed or accuracy.

## Retrain

Images are not in this repository. In a Python environment with `torch onnx esp-ppq scikit-learn opencv-python`:

```powershell
python prepare_crops.py --tight D:\img --frames D:\img\source --frames-mirrored
python train.py
python tools/make_headers.py
python tools/evaluate.py D:\img\source --mirrored
```

Then compile and upload. Images use the un-mirrored camera view: `indexleft` means the person's own left.
`python train.py --holdout tight` (or `frames`) repeats the unseen-room test.

## Credits

`models/espdet_pico_224_224_hand.espdl` is from [espressif/esp-dl](https://github.com/espressif/esp-dl/tree/master/models/hand_detect)
(MIT, see `models/LICENSE.esp-dl`). Inference uses [espdlx](https://github.com/salernosimone/arduino-espdlx) (MIT).
