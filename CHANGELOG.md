# Changelog

"New room" denotes a room excluded from training: correct answers on hand crops / full camera frames, all five gestures.
The complete history is described in [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md).

## Unreleased
The firmware is unchanged from version 1.3.
- PlatformIO build for Visual Studio Code, verified in the emulator
- Configuration for the Wokwi simulator (untested)
- Tests with an imitated OV2640 picture: `tools/simulate.py --camera-look`
- Project name `esp32-s3-gesture-recognition`; documentation rewritten and extended

## 1.3
**In the emulator at chip speed: 8.7 frames per second, never below 5.5; 88% in bright light, 87% indoors.** The project's own photos:
not measured yet
- New small CNN: 17 instead of 193 ms. Every layer's weights fit into the chip's data cache. It learned from the CNN of 1.2
- Hand detector: 94 instead of 283 ms. No grey bars around the picture, intermediate results in fast memory, both cores,
  smoothing and shrinking in one step
- No second look any more: it took 248 ms and hardly ever had a say
- At most 185 ms per frame, a third camera buffer, serial output that no longer holds up the picture
- Prints its speed every 5 seconds
- The whole sketch as one file to paste into the Arduino IDE: `arduino/gesture_cam_single`
- The emulator can run at the speed of the real chip, checked against Espressif's measurements

## 1.2
**In the emulator, people it has never seen: 91% in bright light, 88% indoors.** The project's own photos: not measured yet
- The CNN sees 1.8 instead of 1.4 times the hand box, so the pointing finger is in the picture. Trained on 38,813
  camera-like crops of 3,920 other people, with noise, blur and dim light
- Up to three boxes per frame are tried, with a lower limit for what counts as a hand
- Reports a gesture when 3 of the last 5 frames agree; a hand lost for one frame no longer interrupts it
- The second look only decides when the CNN is unsure. It had learned from the project's own photos only and took strangers' fingers
  for thumbs

## 1.1
**New room: not measured yet** (same networks as 1.0)
- Smooths the picture before looking for the hand. Sensor noise alone hid half of the hands
- The whole app runs in the emulator with a pretend OV2640: 23 instead of 17 of 40 gestures with indoor noise, 14
  instead of 0 in dim light, no clear change in clean and bright pictures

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
