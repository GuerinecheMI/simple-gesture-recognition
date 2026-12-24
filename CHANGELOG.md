# Versions

"New room" is a room left out of training: right answers on hand crops / full camera frames, all five gestures.
Details and the attempts in between: [docs/ITERATIONS.md](docs/ITERATIONS.md).

## Next (branch `platformio`, never run on a board)
- Both cores share the work: an estimated 7 answers per second instead of 4 to 7, with the same answers
- `SPEED` and `REACTION` on the serial port show the real speed
- Builds with PlatformIO in VS Code; files for the Wokwi simulator (untested)
- Tests with an approximate OV2640 look, and a live test with moving hands in the emulator

## 1.0
**New room: 87% / 74%**
- CNN trained on 18,972 public crops of 4,324 people, final CNN and SVM layers also on our own photos
- Second look: Espressif's gesture network decides between like, left and right
- App of 3.5 MB with its own partition table for 8 MB flash
- Emulator: second QEMU bug fixed, photos can be fed as camera frames
- New README and the story of every iteration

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
