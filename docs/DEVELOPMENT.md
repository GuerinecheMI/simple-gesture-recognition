# Development record

This document records the development of the project in chronological order, including approaches that were rejected and
mistakes that were made. Part 1 covers recognition up to version 1.0, part 2 the versions 1.1 to 1.3, and part 3 the work on
PlatformIO, Wokwi, camera-like pictures and a two-core design. Parts 2 and 3 were developed in parallel and then merged.

| Date | Milestone |
|---|---|
| 2 November 2026 | Project structure and landmark-based models in Python (version 0.1) |
| 22 December 2026 | First version running entirely on the ESP32-S3 (0.2) |
| 23 December 2026 | Emulator, training on 4,324 people, second look; versions 0.3 and 1.0 |
| 24 December 2026 | Versions 1.1, 1.2 and 1.3: imitated camera, small CNN, emulator at chip speed |
| 24 December 2026 | PlatformIO, Wokwi files, camera look, two-core design; merged with version 1.3 |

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
| 9 | As 8, with a wider crop around the hand | 77% ³ | 75% | 1.0% of photos | Rejected at this point |
| 10 | As 8, picture smoothed before the hand is searched | not measured | not measured | not measured | Released as version 1.1 |
| 11 | Wider crop, up to three hands per frame, training on camera-like pictures | not measured | not measured | not measured | Released as version 1.2 |
| 12 | As 11, with a small CNN and a faster detector | not measured | not measured | not measured | **Released as version 1.3** |

¹ Counts only photos in which the detector found a hand. From iteration 3 on, a missed hand counts as wrong.<br>
² Three gestures only, therefore not comparable with the other rows and not shown in the chart.<br>
³ The project's crops end just around the hand, so the wider crop shows black there. Only the full frames are a fair test.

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

# Part 2: Versions 1.1 to 1.3

## Iteration 9: a wider crop

On public photos the detector cut off the pointing finger in 97 of 126 cases. A CNN with a wider crop recognised 80% of the
pointing there instead of 57%. On the project's own full frames it reached only 8% for left and 58% for right by itself, and 75%
overall with the second look, one point more than before. Third-party photos had again been misleading.

## Iteration 10: observation through a camera

The unchanged application was given an imitated OV2640 in the emulator. With noise added it recognised almost nothing. Tested
individually, colours, contrast, softness, dark corners and the INT8 conversion made hardly any difference; noise did:

| 60 hands, noise of 8 grey levels | Hands found |
|---|:-:|
| No noise | 57 |
| Version 1.0: the picture is reduced by selecting single pixels, which preserves the noise | 28 |
| Reduced by averaging | 48 |
| **Smoothed first, then reduced as before (version 1.1)** | **56** |

According to the datasheet figure of 40 dB, noise amounts to about 2.5 grey levels in good light; 8 represents poor light.

## Iteration 11: correcting what the imitated camera revealed

Version 1.1 reported 56 of 100 gestures of strangers: every palm and three quarters of the thumbs, but only 12 of 40 for left
and 1 of 40 for right.

| Cause | Correction |
|---|---|
| A quarter of the pointing hands scored just below the detector's limit | Limit lowered from 0.15 to 0.06; the CNN rejects the additional boxes |
| The best box was a face or part of a hand | If it shows no gesture, the second and third box are examined |
| The finger was outside the crop | Crop of 1.8 instead of 1.4 times the box, with a CNN trained for it |
| The second look mistook strangers' fingers for thumbs | It decided only when the CNN was unsure |
| One lost frame restarted the count | The last box is kept for one frame; 3 of 5 frames instead of 3 in a row |

For the same 100 gestures the result rose from 56% to 85% in bright light and from 56% to 81% indoors. As these pictures had been
used for tuning, the final test used 100 gestures of other people: 91% and 88%, and 90% each when only the hand was turned.

**Rejected:** turning the picture by 90 degrees before searching for the hand found 95% instead of 69% of the left-pointing hands.
The test photos are upright photos turned on their side, so this merely reversed the preparation of the test. With the person
upright the gain was 66% instead of 60%.

## Iteration 12: speed

QEMU does not run at the speed of the chip. It was therefore extended by a timing model: one clock per instruction, plus the time
of every memory access that misses the cache, on a bus shared by both cores. Two parameters were fitted to eight times measured by
Espressif on real chips; the results agree within 4%.

Version 1.2 proved to need 500 to 700 ms per frame, far more than previously assumed:

| Step | Version 1.2 | Version 1.3 | Method |
|---|--:|--:|---|
| Smooth and reduce the picture | 94 ms | 22 ms | One step instead of two, three colours in one number |
| Hand detector | 190 ms | 71 ms | 224x160 without grey bars, intermediate results in fast memory, both cores |
| Crop, per hand | 17 ms | 12 ms | Fewer operations per pixel |
| CNN, per hand | 193 ms | 14 ms | Every layer now fits into the data cache |
| Second look, if unsure | 248 ms | none | Removed |

The last layer of the old CNN had 147 KB of weights, while the data cache holds 32 KB, so all weights were reloaded from slow
memory for every position. The new CNN learned from the old one.

**Result** on people not used for training: 8.7 frames per second, slowest frame 183 ms. 88% of the gestures in bright light and 87%
indoors, where version 1.2 had 91% and 88%. False gestures: 11 in 200 scenes, where version 1.2 had 5.

The simulation also revealed that the networks displaced each other from fast memory depending on the loading order, and that
two camera buffers forced the camera to pause.

# Part 3: PlatformIO, Wokwi, camera look and two-core design

This work started from version 1.0 and was carried out in parallel with part 2.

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

## 2. Wokwi

Wokwi requires a single image when a project has its own partition table. `tools/pio_image.py` therefore writes
`firmware.merged.bin` after every build. For `sim_test`, `tools/pio_pictures.py` adds six pictures at the flash address from
which the test firmware reads them. Wokwi itself could not be run.

The sheet of test hands contains no sideways pointing hand, so an upright one is turned. The networks of version 1.0 recognised it in
only 3 of 8 combinations of size and direction; version 1.3 recognises all 8.

## 3. Camera-like pictures

`tools/camera_look.py` adds blur, noise, darker corners, lower contrast and saturation, and a greenish, warm or dim appearance. The
values are assumed. With the networks of **version 1.0**, 240 public photos gave the following correct answers of 40 (CNN):

| | like | dislike | stop | left | right | none | Hand found, of 240 |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| Clean | 33 | 33 | 33 | 19 | 8 | 36 | 214 |
| Greenish | 29 | 30 | 31 | 7 | 3 | 34 | 185 |
| Warm | 30 | 32 | 31 | 14 | 3 | 30 | 200 |
| Dim light | 23 | 23 | 28 | 4 | 1 | 36 | 135 |

The loss in dim light was caused mainly by the hand detector. This agrees with the independent finding of iteration 10, which was
addressed in version 1.1. The table has not been repeated with version 1.3.

## 4. Two-core design (superseded)

**Objective.** At least 5 answers per second.

**Implementation.** The hand detector ran on one core while the other core evaluated the previous frame (`live.h`). In the emulator the
answers were identical to those of one core in 160 of 160 frames. A second variant, which evaluated every camera frame with the most
recent hand box, was also implemented and tested.

**Incorrect estimate.** The design was reported to reach about 7 answers per second. This figure was wrong. It used Espressif's
newest published times (129 ms and 74 ms), which belong to a newer library than the one available for Arduino, and assumed 55 ms for
crop and CNN. The timing model of iteration 12 shows 190 ms for the detector, 210 ms for crop and CNN and 248 ms for the second look.
From these values the design would have reached only about 2 answers per second for like, left and right. All reaction times and
comparisons of the variants derived from the estimate are invalid and are therefore not listed.

**Outcome.** Version 1.3 achieves the objective by means of smaller calculations and already uses both cores within the hand detector. The
two-core design was removed during the merge. It remains available in commit `3f689b9`.

## 5. Problems encountered

| Problem | Cause | Resolution |
|---|---|---|
| The emulator ran an outdated firmware after a change | The combined image was written only by the first build: PlatformIO ignores a follow-up step registered by an early script if the target file already exists | The step is now registered after the build is defined; `simulate.py` rejects an outdated image. Verified by changing a sketch, rebuilding and reverting |
| A new check passed although no results were available | It compared two empty lists | Corrected; the check was later removed together with the two-core design |
| The speed estimate was too optimistic | Published times of a different library version | See section 4. Speeds are now taken only from the calibrated emulator |

The first problem was contained in the initial PlatformIO commit (`bc70f4d`) and corrected in `e0a964f`.

## 6. Merge with version 1.3

The branches `platformio` and `main` had diverged from version 1.0. The merge was resolved as follows:

| Area | Decision |
|---|---|
| Firmware, networks, release file, single-file sketch | Version 1.3, unchanged |
| PlatformIO, Wokwi, camera look | Taken from `platformio` and adapted to version 1.3 |
| Two-core design and its model calculation | Removed, see section 4 |
| `tools/simulate.py` | Version 1.3, extended by `--pio` and `--camera-look` |
| Documentation | Rewritten; `docs/ITERATIONS.md` is now part of this document |

The complete emulator test was repeated on the merged version, see [TESTING.md](TESTING.md).

# Open points

1. **Physical board.** Camera quality, wiring and power consumption cannot be emulated. This is the most important next step.
2. **The project's own photos.** Versions 1.1 to 1.3 have not been measured on them. The wider crop gained nothing there in iteration 9.
3. **Left and right** remain the weakest gestures.
4. **A third room.** Only photos from a new room, never used for training, allow an unbiased test.
5. **Wokwi** and **PlatformIO on Windows** have not been tried.
