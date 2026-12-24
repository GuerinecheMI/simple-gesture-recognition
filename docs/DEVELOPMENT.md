# Development record

This document records the development of the project in chronological order, including approaches that were rejected and
mistakes that were made. Part 1 covers recognition up to version 1.0. Part 2 covers the subsequent work on PlatformIO,
simulation, camera-like pictures and speed.

| Date | Milestone |
|---|---|
| 2 November 2026 | Project structure and landmark-based models in Python (version 0.1) |
| 22 December 2026 | First version running entirely on the ESP32-S3 (0.2) |
| 23 December 2026 | Emulator, training on 4,324 people, second look; versions 0.3 and 1.0 |
| 24 December 2026 | PlatformIO, Wokwi files, camera look, two processor cores (unreleased) |

# Part 1: Recognition, up to version 1.0

Accuracy on full camera frames of a room unknown to the model rose from 7% to 74%.

<div align="center"><img src="accuracy.svg" alt="Correct answers per iteration in a room not used in training" width="760"></div>

## Problem

The first CNN was over 96% correct in the two rooms it had been trained in and nearly useless elsewhere. Its training photos
came from two recordings, so it had learned the rooms rather than the gestures.

**Method of measurement.** The model is trained without one room, tested on that room, and vice versa. "Hand crops" are photos
already cut to the hand. "Full frames" are whole camera pictures that also pass through the hand detector, as on the board. All
figures use the integer arithmetic of the chip.

## Summary of the iterations

| No. | Approach | Hand crops | Full frames | False gestures | Outcome |
|--:|---|:-:|:-:|:-:|---|
| 1 | First CNN, two rooms | 30% | 7% ¹ | not measured | Does not transfer to a new room |
| 2 | Uniform light and contrast, other backgrounds, misplaced boxes in training | 54% | 40% ¹ | not measured | Improved, not sufficient |
| 3 | Espressif's gesture network as supplied (like, dislike, stop only) | 91% ² | 66% ² | 6% of crops | Shows that variety of people is decisive |
| 4 | SVM on top of Espressif's network | 66% | 70% | 2% of crops | Left and right appear, but the model hesitates |
| 5 | As 4, less cautious and with a second pass | 85% | 77% | **41%** of crops | Rejected: reports gestures everywhere |
| 6 | Project CNN trained on 4,324 other people | 60% | 50% | 0.2% of photos | Almost no false gestures, pointing fails |
| 7 | As 6, with the project's photos in the last layers | 87% | 62% | 1.3% of photos | Good on crops, pointing weak on full frames |
| 8 | **As 7, with a second look for like, left and right** | **87%** | **74%** | 1.3% of photos | **Released as version 1.0** |

¹ Counts only photos in which the detector found a hand. From iteration 3 on, a missed hand counts as wrong.<br>
² Three gestures only, therefore not comparable with the other rows and not shown in the chart.

False gestures: "crops" are cuttings without a gesture that bypass the detector; "photos" are whole pictures without a hand, as
the board would see them. The two figures cannot be compared with each other.

## Findings per iteration

### Iterations 1 and 2: lighting was not the cause

Lighting was the obvious suspect. Brightness, colour and shadows were varied on hands the CNN had never seen; `stop` remained
correct in 16 of 16 cases. Tilting the hand or changing the person broke recognition. The model had seen too few hands, not
too little variation of light. The SVM could not compensate, because it sees only the 128 numbers supplied by the CNN.

### Iterations 3 and 4: a network trained on many people

Espressif's gesture network was trained on many more people and outperformed the project's CNN without having seen any of its
photos. It has no left or right gesture. Averaging its output over the whole crop loses the side to which a finger points (49 to
60% correct, about chance level). Keeping the four quarters of the crop separate raises this to 87 to 93%.

### Iteration 5: a high score from an unusable model

More permissive answers gave 83% overall, above the target of 80%. The same model reported a gesture in 41% of the crops
without one and was discarded. Since then every score is stated together with its false gestures.

### Iteration 6: training on thousands of people

18,972 crops of 4,324 people from the public HaGRID set were used, with the same small network and speed. The model scored 99% on
people it had never seen. This was implausibly high, and an examination revealed two mistakes:

- **Any hand on its side counted as pointing**, even an open palm, because the only sideways hands in training were pointing
  ones. Sideways fists and palms were added as "none". The corrected score is 95.6%.
- **Left and right were swapped.** In this project left is the person's left, which is on the right of the picture. The
  project's own photos exposed the error: pointing scored exactly 0%.

Even then, the project's photos gave only 58% overall. A test on third-party photos does not replace a test on one's own.

### Iteration 7: adding the project's photos

With the network unchanged and only the last layers trained on both sources, the overall figure rose to 81%. On full frames,
left and right remained at 21% and 31%. The first assumption, that they were swapped again, was wrong: only 18 of 217 were
assigned to the opposite side, while 104 of the 217 had been taken for a thumb.

### Iteration 8: combining the strengths of two networks

The project's CNN rarely invents a gesture. Espressif's network takes only 9 of those 217 fingers for a thumb. The CNN therefore
decides whether there is a gesture, and for like, left and right the other network selects which one. As it only chooses between
those three, it cannot add false gestures.

| Full frames | stop | dislike | like | left | right |
|---|:-:|:-:|:-:|:-:|:-:|
| Before | 97% | 78% | 81% | 21% | 31% |
| After | 97% | 78% | 70% | **64%** | **62%** |

## Transfer to the chip

| Obstacle | Solution |
|---|---|
| The first conversion to INT8 was inaccurate | `esp-ppq` with Espressif's calibration; the result matches the PC exactly |
| Three networks do not fit into 3 MB | Custom partition table; the application uses 3.5 MB of 8 MB flash |
| No board available | The firmware runs in Espressif's emulator, and every step is compared with Python |
| The Python copy deviated in details | The emulator exposed differences in colour, a rounded threshold and one crop size |
| The emulator contained errors as well | Two instructions corrected in `tools/qemu-esp32s3.patch` |

In the emulator, all 17 checks of version 1.0 passed, free memory remained constant over 108 frames, and 5.7 MB of PSRAM
remained free. The firmware was also given 130 public photos at 320x240, showing people excluded from the CNN's training:

| stop | like | dislike | left | right | False gestures |
|:-:|:-:|:-:|:-:|:-:|:-:|
| 20 of 20 | 19 of 20 | 17 of 20 | 11 of 20 | 5 of 20 | 4 of 30 |

The left and right photos are upright ones turned on their side, bodies included, which is harder and less natural than real
pointing. The 30 "none" photos all show other hand signs, the most difficult case for false gestures.

# Part 2: PlatformIO, simulation and speed

This work followed version 1.0 on the branch `platformio`. The networks and `pipeline.h` were not changed.

## 1. PlatformIO build

**Objective.** Build the project in Visual Studio Code with the same settings as the Arduino build, without copying or changing
the sketches.

**Selection of the platform.** The initial assumption was that the official PlatformIO platform supports only version 2.x of the
Arduino core, so that the community fork pioarduino would be needed. This proved to be outdated: the official
`espressif32@8.0.0` contains core 3.3.12, the version already in use. It was chosen because it works with the regular
PlatformIO extension.

**Implementation**

- `platformio.ini` defines the environments `gesture_cam` and `sim_test`.
- `pio/*.cpp` each contain one line that includes the original sketch.
- The library is taken from the PlatformIO registry. Its files were compared with version 1.2.0 in the author's Git
  repository and are identical.
- `tools/simulate.py --pio` applies the complete emulator test to the PlatformIO build.

**Result.** At this stage both sketches built and all 17 checks passed. The bootloader and the partition table of `sim_test`
were identical to those of the Arduino build.

## 2. Wokwi

Wokwi requires a single image when a project has its own partition table. `tools/pio_image.py` therefore writes
`firmware.merged.bin` after every build. For `sim_test`, `tools/pio_pictures.py` adds six pictures at the flash address from
which the test firmware reads them. These six pictures were all recognised correctly in QEMU. Wokwi itself could not be run.

The six pictures are a selection. No sideways pointing hand was available, so an upright one was turned. Of eight combinations of
size and direction, only three were recognised correctly.

## 3. Camera-like pictures

**Objective.** Determine how recognition reacts to pictures resembling those of an OV2640.

**Implementation.** `tools/camera_look.py` adds blur, noise, darker corners, lower contrast and saturation, and a greenish, warm
or dim appearance. The values are assumed. 240 public photos of people the CNN was not trained on were evaluated.

**Result.** Moderate losses under greenish and warm light, considerable losses in dim light: correct answers for like and dislike
fell from 33 to 23 of 40. The main cause is the hand detector, which found a hand in 135 instead of 214 of the 240 pictures. The
complete table is in [TESTING.md](TESTING.md#camera-like-pictures).

## 4. Speed

**Objective.** At least 5 answers per second, with a reaction as immediate as possible.

**Analysis.** Espressif's published times are 129 ms for the hand detector and 74 ms for the gesture network. Version 1.0 executes
all steps in sequence and therefore reaches only about 4 answers per second for like, left and right (estimated).

**Implementation.** `live.h` distributes the work over both processor cores. Two variants were developed:

| Variant | Principle | Outcome |
|---|---|---|
| `TWO_CORES` | The detector works on the next frame while the previous one is evaluated | **Adopted.** About 7 answers per second; answers identical to one core |
| `REALTIME` | Evaluates every camera frame with the most recent hand box | Not adopted as default. About 12 answers per second, but twice as many wrong gestures and no faster reaction |

The expectation that more answers per second would feel faster was not confirmed. The hand box of the `REALTIME` variant lags behind
the hand, which causes additional errors. The variant remains available for experiments.

Compared with version 1.0, `TWO_CORES` is estimated to react in 0.49 instead of 0.68 seconds. Because three matching frames now take
less time, wrong gestures rose from 10 to 16 in 200 films. `STABLE_FRAMES 4` reduces them to 8.

The firmware now prints the measured speed and reaction time, so that the first run on a board will replace these estimates.

## 5. Problems encountered

| Problem | Cause | Resolution |
|---|---|---|
| The emulator ran an outdated firmware after a change | The combined image was written only by the first build: PlatformIO ignores a follow-up step registered by an early script if the target file already exists | The step is now registered after the build is defined; `simulate.py` rejects an outdated image. Verified by changing a sketch, rebuilding and reverting |
| A new check passed although no results were available | It compared two empty lists | The check now requires results |
| 8 bytes less free memory after a second run | The detector retains its last result, and the runs ended on different frames | Every run ends with the same picture; the values are then equal |
| `sim_test` did not build with arduino-cli | Arduino places function declarations before type definitions | The type was moved to the beginning of the sketch |
| A trial with a 20 MHz camera clock gave meaningless values | The trial also doubled the speed of the hand | The values were discarded and are not reported |

The first problem was contained in the initial PlatformIO commit (`bc70f4d`) and corrected in `e0a964f`. Results obtained before the
correction came from first builds and are not affected.

## 6. Changes to existing files

| File | Change |
|---|---|
| `firmware/gesture_cam/gesture_cam.ino` | Uses `live.h`; four camera buffers instead of two; measures the camera rate at start-up; prints `SPEED` and `REACTION`; serial output is buffered |
| `firmware/sim_test/sim_test.ino` | Live test with moving frames in all three modes |
| `tools/simulate.py` | Options `--pio` and `--camera-look`; live test; protection against outdated images |
| `.gitignore`, `CHANGELOG.md`, `firmware/sim_test/SOURCES.md` | Extended |
| `README.md` | Rewritten |
| `docs/ITERATIONS.md` | Renamed to `docs/DEVELOPMENT.md` and extended by part 2 |

New files are listed in [REPOSITORY.md](REPOSITORY.md). `release/gesture_cam.bin` was not changed and still contains version 1.0.

# Open points

1. **Physical board.** Camera quality, wiring, speed and power consumption cannot be emulated. This is the most important next step.
2. **Left and right** are the weakest gestures: 64% and 62% on full frames.
3. **The hand detector** misses 9% of the hands in the project's photos, and more in dim light. This limits the achievable accuracy.
4. **A third room.** The caution settings were chosen on the photos on which they are scored. Only photos from a new room, never
   used for training, allow an unbiased test.
5. **Wokwi** and **PlatformIO on Windows** have not been tried.
6. **Release file.** `release/gesture_cam.bin` should be rebuilt once the new version has run on a board.
