# Repository contents

## Top level

| File | Purpose |
|---|---|
| `README.md` | Introduction, installation and results |
| `CHANGELOG.md` | Versions and their changes |
| `platformio.ini` | PlatformIO build settings |
| `pio/gesture_cam.cpp`, `pio/sim_test.cpp` | PlatformIO entry points; each includes the unchanged Arduino sketch |
| `wokwi.toml`, `diagram.json` | Configuration of the Wokwi simulator |
| `flash.ps1` | Writes the prebuilt firmware to a board (Windows) |
| `requirements.txt` | Python packages of the first, landmark-based version |
| `.gitignore` | Excludes build results, data and photos of people |
| `.github/workflows/simulate.yml` | Runs the emulator test on GitHub; started manually |

## Firmware

| File | Purpose |
|---|---|
| `firmware/gesture_cam/gesture_cam.ino` | The application: camera, start-up, serial output |
| `firmware/gesture_cam/pipeline.h` | Recognition, from camera frame to reported gesture |
| `firmware/gesture_cam/decision_weights.h` | Weights of the final layers (generated) |
| `firmware/gesture_cam/model_hand_detect.h` | Hand detector (generated) |
| `firmware/gesture_cam/model_gesture_cnn.h` | Project CNN (generated) |
| `firmware/gesture_cam/partitions.csv` | Division of the 8 MB flash |
| `firmware/sim_test/sim_test.ino` | Test firmware: the same recognition on stored pictures |
| `firmware/sim_test/partitions.csv` | The same division of the flash |
| `firmware/sim_test/hands.png` | Test hands from Espressif's esp-dl |
| `firmware/sim_test/pictures.bin.gz` | Six test pictures for the PlatformIO build (generated) |
| `firmware/sim_test/SOURCES.md` | Origin and licence of the test pictures |
| `firmware/live_sim/live_sim.ino` | Test firmware: the complete application with an imitated camera |
| `firmware/live_sim/partitions.csv` | The same division of the flash |
| `firmware/speed_test/speed_test.ino` | Test firmware: times single networks to check the timing model |
| `firmware/speed_test/partitions.csv` | The same division of the flash |
| `arduino/gesture_cam_single/gesture_cam_single.ino` | The application in one file for the Arduino IDE (generated) |
| `release/gesture_cam.bin` | Prebuilt firmware, version 1.3 |

## Models

| File | Purpose |
|---|---|
| `models/espdet_pico_224_224_hand.espdl` | Hand detector by Espressif, INT8 |
| `models/mobilenetv2_0_5_128_128_gesture.espdl` | Gesture network by Espressif, INT8; part of the firmware up to version 1.2, now used for comparison |
| `models/LICENSE.esp-dl` | Licence of these two networks |
| `models/gesture_cnn.espdl`, `models/gesture_cnn.onnx` | Project CNN: INT8 for the board, and the exported original |
| `models/gesture_cnn_lean.pt` | Trained weights of the current, small CNN |
| `models/gesture_cnn_wide.pt` | Trained weights of the CNN of version 1.2, from which the small one learned |
| `models/people_features.npz` | Output of the CNN for the public photos (numbers, no pictures) |
| `models/labels.json` | Names and order of the classes |

## Training

| File | Purpose |
|---|---|
| `train.py` | Trains the CNN and the CNN and SVM layers |
| `prepare_crops.py` | Creates training crops with the detector and crop method of the board |
| `tools/hagrid_wide.py` | Creates wide training crops with the boxes of the detector |
| `tools/train_wide.py` | Trains the current CNN and writes the firmware files |
| `tools/hagrid_crops.py` | Creates training crops from the public HaGRID photos |
| `tools/hagrid_features.py` | Output of Espressif's gesture network for the HaGRID photos |
| `tools/adapt_layers.py` | Trains the CNN and SVM layers with the project's photos |
| `tools/train_on_espressif.py` | Trains a layer on top of Espressif's gesture network |
| `tools/fit_layers.py` | Trains all final layers and writes them into the firmware |
| `tools/make_headers.py` | Converts the networks into C arrays for the firmware |

## Evaluation

| File | Purpose |
|---|---|
| `tools/pipeline.py` | Python copy of `pipeline.h` |
| `tools/espdl_sim.py` | Executes the INT8 networks on a PC with integer arithmetic |
| `tools/evaluate.py` | Complete pipeline on full camera frames |
| `tools/new_room_test.py` | Tests the shipped weights on photos not used for training |
| `tools/test_espressif.py` | Tests Espressif's gesture network as supplied |
| `tools/sweep_risk.py` | Relation between the number of answers and their reliability |

## Emulator and build tools

| File | Purpose |
|---|---|
| `tools/setup_sim.sh` | Installs toolchain, QEMU and Python packages |
| `tools/qemu-esp32s3.patch` | Corrects two instructions in QEMU |
| `tools/timing/s3_timing.c`, `tools/timing/qemu-timing.patch` | Timing model of the ESP32-S3 for QEMU |
| `tools/chip_speed.py` | Applies the timing model and checks it against measurements on real chips |
| `tools/live_sim.py` | Runs the complete application with an imitated OV2640 |
| `tools/simulate.py` | Runs the firmware in QEMU and compares it with Python |
| `tools/sim_frames.py` | Generates the standard test frames |
| `tools/sim_pictures.py` | Generates the six pictures in `pictures.bin.gz` |
| `tools/camera_look.py` | Imitates the picture of an OV2640 |
| `tools/make_single.py` | Generates the single-file sketch |
| `tools/publish.ps1` | Publishes all versions on the GitHub releases page (Windows) |
| `tools/pio_image.py` | PlatformIO build step: combines the firmware into one image |
| `tools/pio_pictures.py` | PlatformIO build step: adds the test pictures to `sim_test` |

## Documentation

| File | Purpose |
|---|---|
| `docs/ARCHITECTURE.md` | Design of the firmware |
| `docs/DEVELOPMENT.md` | Development record |
| `docs/TESTING.md` | Test methods, results and limits |
| `docs/REPOSITORY.md` | This list |
| `docs/accuracy.svg`, `docs/make_chart.py` | Accuracy chart and the script that draws it |
| `docs/camera_look.png` | Test hands with the camera looks; drawn by `tools/camera_look.py` |

## First version

These files belong to version 0.1, which recognised gestures from hand landmarks in Python. The firmware does not use them.

| File | Purpose |
|---|---|
| `gesture_common.py` | Shared functions: configuration, feature extraction, diagrams |
| `train_rf.py` | Random forest classifier |
| `train_mlp_cnn.py` | Combined MLP and CNN classifier |
| `split_dataset.py` | Splits photos into training and test sets |

## Not included

The project's own photos, the HaGRID photos and all build results are excluded. Photos of people must not be added.
