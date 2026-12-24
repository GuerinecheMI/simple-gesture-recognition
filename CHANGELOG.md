# Versions

"New room" is a room left out of training: right answers on hand crops / full camera frames, all five gestures.
Details and the attempts in between: [docs/ITERATIONS.md](docs/ITERATIONS.md).

## 1.1
**New room: not measured yet** (same networks as 1.0)
- Smooths the picture before looking for the hand. Sensor noise alone hid half of the hands
- The whole app runs in the emulator with a pretend OV2640: 23 instead of 17 of 40 gestures with indoor noise, 14
  instead of 0 in dim light, no clear change in clean and bright pictures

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
