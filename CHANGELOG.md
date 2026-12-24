# Changelog

"New room" denotes a room excluded from training: correct answers on hand crops / full camera frames, all five gestures.
The complete history is described in [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md).

## Unreleased
Verified in the emulator only.
- The work is shared by both processor cores: an estimated 7 answers per second, with unchanged answers
- `SPEED` and `REACTION` messages show the measured speed on the serial port
- PlatformIO build for Visual Studio Code; configuration for the Wokwi simulator (untested)
- Tests with an imitated OV2640 picture, and a live test with moving hands
- Repository renamed to `esp32-s3-gesture-recognition`; documentation rewritten and extended

## 1.0
**New room: 87% / 74%**
- CNN trained on 18,972 public crops of 4,324 people, final CNN and SVM layers also on the project's own photos
- Second look: Espressif's gesture network decides between like, left and right
- App of 3.5 MB with its own partition table for 8 MB flash
- Emulator: second QEMU bug fixed, photos can be fed as camera frames
- New README and a record of every iteration

## 0.3
**New room: 54% / 40%** (full frames: only where a hand was found)
- Every crop gets the same brightness and contrast, on the board too
- Training with other backgrounds and badly placed boxes
- The firmware runs in an ESP32-S3 emulator and is compared with Python step by step

## 0.2
**New room: 30% / 7%** (full frames: only where a hand was found)
- First version that runs entirely on the ESP32-S3: hand detector, INT8 CNN, CNN or SVM decision

## 0.1
- Landmark-based models (random forest, MLP, CNN), trained and run in Python
