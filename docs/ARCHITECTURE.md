# Firmware architecture

This document describes the firmware in `firmware/gesture_cam`.

## Overview

| Component | File | Responsibility |
|---|---|---|
| Application | `gesture_cam.ino` | Camera, serial output, start-up, reporting |
| Scheduling | `live.h` | Distributes the work over the processor cores; decides when a gesture is stable |
| Recognition | `pipeline.h` | Everything from one camera frame to one answer |
| Weights | `decision_weights.h` | Final layers: CNN, SVM and second look |
| Networks | `model_*.h` | The three INT8 networks as C arrays |

`pipeline.h` and `live.h` contain no camera code. The test firmware `sim_test` therefore runs the same files unchanged on
stored pictures.

## Recognition pipeline

1. **Hand detector.** Espressif's `espdet_pico` at 224x224 pixels. The RGB565 frame is first widened to RGB888 with the high
   bits repeated, because the library's own conversion darkens the picture and loses hands. Boxes below a score of 0.15 are
   discarded.
2. **Crop.** A square of 1.40 times the longest side of the hand box, resized to 96x96 pixels and brought to a uniform
   brightness and contrast, as in training.
3. **CNN.** The project's own network describes the crop with 128 numbers.
4. **Decision.** Either the CNN layer or the SVM turns these numbers into one of six classes. Both are always calculated;
   the selected one is reported.
5. **Second look.** Only for like, indexleft and indexright: Espressif's gesture network (MobileNetV2, 128x128 pixels)
   examines the hand, and a layer trained on the project's photos selects one of the three classes.

`tools/pipeline.py` is the Python copy of these steps. Its constants must be kept in step with `pipeline.h`.

## Use of the processor cores

The mode is selected at compile time with `LIVE_MODE` in `gesture_cam.ino`.

| Mode | Operation |
|---|---|
| `ONE_CORE` | Each frame passes through all networks in sequence. This is the behaviour of version 1.0. |
| `TWO_CORES` | Default. Core 0 runs the hand detector. Core 1 handles crop, CNN, decision and second look of the previous frame. |
| `REALTIME` | Experimental. Core 1 answers on every camera frame with the most recent hand box, and repeats the second look only when the answer or the hand changes, or after 300 ms. |

```mermaid
sequenceDiagram
    participant C0 as Core 0
    participant C1 as Core 1
    C0->>C0: detect hand in frame 1
    C0->>C1: frame 1 and box
    par
        C0->>C0: detect hand in frame 2
    and
        C1->>C1: CNN, decision, second look of frame 1
    end
    C0->>C1: frame 2 and box
```

**Reason for the change.** Processing a like, left or right takes about 266 ms in sequence (estimated), which is below 4
answers per second. In parallel, the hand detector alone sets the pace, at about 137 ms. The frames and calculations are the
same, so the answers are identical.

**Reason for not using `REALTIME` by default.** The hand box always originates from an earlier frame. In the model
calculation this mode reported about twice as many wrong gestures as `TWO_CORES` and did not react faster.

Design points that must be preserved in future changes:

- **Watchdog.** The Arduino core restarts the chip if the idle task of core 0 does not run for 5 seconds. The detector task
  therefore pauses for one tick after every frame.
- **Core affinity.** Both tasks are pinned, because the networks use the vector registers of their core.
- **Separate models.** Each network is used by one task only. The library's own dual-core mode is not used.
- **Frame ownership.** Frames are passed on without copying. Up to three are in use at once, so the camera has four
  buffers. In `REALTIME` both cores may read the same frame, and the last one returns it.

## Stable gestures

A gesture is reported once, after `STABLE_FRAMES` (3) identical answers in a row. `REALTIME` additionally requires 200 ms,
because its frames follow each other more closely. The same gesture is reported again only after another answer has been
stable in between.

## Memory

| Flash address | Content |
|---|---|
| `0x0` | Bootloader |
| `0x8000` | Partition table |
| `0x9000` | Settings (`nvs`) |
| `0xE000` | Selection of the active application (`otadata`) |
| `0x10000` | Application, up to 6 MB; currently about 3.5 MB |
| `0x400000` | Test pictures, `sim_test` only |
| `0x7F0000` | Crash record (`coredump`) |

The stock partition tables leave too little room for three networks, hence the custom `partitions.csv`. In the emulator about
5.7 MB of PSRAM remained free. The two additional camera buffers of 150 KB each are not included in that figure, because the
emulator has no camera.

## Camera

320x240 pixels, RGB565 with the high byte first, 10 MHz clock.

| Signal | GPIO | Signal | GPIO |
|---|:-:|---|:-:|
| D0 | 11 | XCLK | 15 |
| D1 | 9 | PCLK | 13 |
| D2 | 8 | VSYNC | 6 |
| D3 | 10 | HREF | 7 |
| D4 | 12 | SCCB SDA | 4 |
| D5 | 18 | SCCB SCL | 5 |
| D6 | 17 | PWDN | not connected |
| D7 | 16 | RESET | not connected |

At 10 MHz the camera is expected to deliver about 12 frames per second. This is derived from the clock divider in the
esp32-camera driver and agrees with [published measurements](https://github.com/esp-cpp/espp/pull/1011) on other boards. The
firmware measures the real value at start-up.

## Configuration

Constants at the beginning of `gesture_cam.ino`:

| Constant | Default | Meaning |
|---|---|---|
| `decisionLayer` | `DECISION_CNN` | Layer that decides after start-up |
| `LIVE_MODE` | `TWO_CORES` | See above |
| `STABLE_FRAMES` | 3 | Identical answers required; 4 gives fewer wrong gestures and a slower reaction |
| `CAMERA_HZ` | 10000000 | Camera clock; 20000000 doubles the frame rate if the wiring permits it |
| `HMIRROR`, `VFLIP` | 0 | Mirror or flip the picture |
| `PRINT_FRAMES` | 1 | Print a `FRAME` line for every frame with a hand |
| `USE_SERIAL2` | 0 | Send gesture names to another device; also set the pins `SERIAL2_RX` and `SERIAL2_TX` |

## Serial protocol

115200 baud, one message per line.

| Message | Meaning |
|---|---|
| `SELFTEST PASS` / `FAIL` | The CNN reproduces, or does not reproduce, its stored reference result |
| `READY, free PSRAM n` | Start-up complete |
| `FRAME hand s [x0 y0 x1 y1] \| cnn c p \| svm c s \| a+b+c ms` | Hand score and box; answer of each layer; time for detector, CNN and second look |
| `GESTURE name` | A new stable gesture |
| `REACTION n ms` | Time since the first frame that showed the gesture |
| `SPEED ...` | Every 5 seconds: camera rate at start-up, answers per second, average time of each stage |
| `DECISION CNN` / `SVM` | Confirms the commands `c` and `s` |
| `ERR ...` | An error, with its cause |
