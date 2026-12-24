# Testing

## Scope

| Tested | Method |
|---|---|
| Firmware calculates the same as the Python reference | Emulator (QEMU) |
| Two cores give the same answers as one | Emulator |
| No memory loss, no crash, clean stop without a camera | Emulator |
| Recognition with a camera-like picture | Python reference, confirmed on a subset in the emulator |
| Speed, reaction time, wrong gestures of the three modes | Calculation with assumed durations |

| Not tested |
|---|
| Any physical board, including flashing |
| Real camera pictures, camera code, wiring, power consumption |
| Real speed: emulator times say nothing about the board |
| Wokwi |
| PlatformIO on Windows; the builds were made on Linux |

## Emulator test

`tools/simulate.py` builds `sim_test` and `gesture_cam`, runs them in Espressif's QEMU and compares each intermediate result
with `tools/pipeline.py`, using the same frame bytes. Networks, crops and features must match exactly; scores and decisions
must match within rounding.

| Option | Effect |
|---|---|
| `--pio` | Use the PlatformIO build instead of arduino-cli |
| `--no-build` | Reuse the last build |
| `--photos DIR` | Use `DIR/<class>/*.jpg` as camera frames |
| `--camera-look` | Test every picture clean and with three camera looks |
| `--soak N` | Number of passes of the memory test |

QEMU is built from source with `tools/qemu-esp32s3.patch`. The 20261109 release handled two instructions incorrectly:
`EE.LD.ACCX.IP` lost the sign of negative values, and saturating additions stopped at -127 instead of -128.

### Result

Final run of the unreleased version, PlatformIO build: **23 of 23 checks passed.** The arduino-cli build passed the same
checks without the long memory test (21 of 21).

| Check | Passed |
|---|--:|
| Run completed without a crash | 3 of 3 |
| Self-test | 3 of 3 |
| Frame bytes; detector network; detector result | 59 of 59 each |
| Crop; CNN features; CNN decision; SVM decision | 141 of 141 each |
| Second look: crop, network output, choice and scores | 141 of 141 each |
| Final answer | 141 of 141 |
| Threshold case | 1 of 1 |
| Free memory constant over 108 frames; same results on every pass | 1 of 1 each |
| Live test: every frame returned once | 5 of 5 |
| Live test: one core answers every frame | 1 of 1 |
| Live test: two cores give the same answer as one | 160 of 160 |
| Live test: expected gestures; same gestures in all modes | 1 of 1; 4 of 4 |
| Live test: free memory equal after a second run | 2 of 2 |
| `gesture_cam` stops cleanly without a camera | 1 of 1 |

The live test plays 80 moving frames: a hand enters, changes its gesture several times and leaves. The number of hand
searches in `REALTIME` varies between runs, because it depends on the load of the computer.

`ERR camera init 0x106` is the expected result for `gesture_cam`, because the emulator has no camera.

### Build sizes

| | PlatformIO | arduino-cli |
|---|--:|--:|
| `gesture_cam` | 3,475,808 bytes | 3,479,856 bytes |
| `sim_test` | 3,369,840 bytes | 3,373,680 bytes |

The cause of the difference of about 0.1% was not determined.

## Photos of unseen people

240 photos from the public [HaGRID sample](https://huggingface.co/datasets/cj-mills/hagrid-sample-30k-384p), 40 per class,
were used for the next two sections. They show people the CNN was not trained on; the final layers may have seen some of them.
The photos are not included in the repository.

HaGRID has no pointing gestures. The left and right pictures are upright photos turned on their side, which is less natural
and harder than real pointing.

### Camera-like pictures

`tools/camera_look.py` imitates the picture of an OV2640: slight blur, sensor noise, darker corners, lower contrast and
saturation, and a colour cast. **All values are assumptions**, except the picture size and pixel format. The noise figures
(40 dB and 50 dB) come from a web search and were not checked against the datasheet.

<div align="center"><img src="camera_look.png" alt="Six hands, clean and with the greenish, warm and dim camera look" width="760"></div>

Correct answers of 40, CNN / SVM:

| | like | dislike | stop | left | right | none | Hand found, of 240 |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| Clean | 33 / 33 | 33 / 33 | 33 / 33 | 19 / 20 | 8 / 8 | 36 / 36 | 214 |
| Greenish | 29 / 28 | 30 / 30 | 31 / 29 | 7 / 5 | 3 / 3 | 34 / 35 | 185 |
| Warm | 30 / 30 | 32 / 32 | 31 / 31 | 14 / 14 | 3 / 3 | 30 / 34 | 200 |
| Dim light | 23 / 23 | 23 / 23 | 28 / 27 | 4 / 4 | 1 / 1 | 36 / 38 | 135 |

Dim light has the largest effect, because the detector finds fewer hands. In the emulator, 24 of these photos in all four
versions (96 frames) gave exactly the same results as the Python reference.

### Speed and reaction time

`tools/live_model.py` turns each photo into a short film, in which the hand enters, moves slightly and leaves, and replays
the scheduling of the three modes.

| Duration used | Value | Origin |
|---|--:|---|
| Hand detector | 129 ms | Published by Espressif (7.6 + 120.1 + 0.9) |
| Second look | 74 ms | Published by Espressif (4.2 + 69.2 + 0.5) |
| Crop and CNN | 55 ms | Assumed |
| Widening the frame | 8 ms | Assumed |
| Camera, per frame | 80 ms | Derived from the driver settings |

Slowdown from both cores sharing the memory is not included. The hand detector would have to take about 45% longer before
the rate fell below 5 answers per second.

| Mode | Answers per second ¹ | Correct gesture, of 200 | Also a wrong gesture | Reaction: median / 90% | Wrong gesture in 40 films without one |
|---|:-:|:-:|:-:|:-:|:-:|
| `ONE_CORE` | 5.7 | 124 | 10 | 0.68 / 0.88 s | 5 |
| `TWO_CORES` | 7.2 | 134 | 16 | 0.49 / 0.97 s | 6 |
| `TWO_CORES`, `STABLE_FRAMES 4` | 7.2 | 125 | 8 | 0.62 / 1.11 s | 4 |
| `REALTIME` | 12.5 | 145 | 33 | 0.61 / 1.23 s | 7 |

¹ Average over the films, which include frames without a hand. For like, left and right, `ONE_CORE` reaches about 3.8.

The first run on a board should be compared with these values by means of its `SPEED` and `REACTION` messages.

## Wokwi

`wokwi.toml` and `diagram.json` start the PlatformIO build of `sim_test`. The pictures are part of the image
`firmware.merged.bin`, which `tools/pio_image.py` writes after every build. **Wokwi itself has not been tried.** The same
image format runs in QEMU.

1. Install the *Wokwi Simulator* extension and request a licence with *Wokwi: Request a New License*.
2. Build the environment `sim_test` in PlatformIO.
3. Run *Wokwi: Start Simulator*.

Each picture with a hand produces a line that ends with the answers of the CNN and the SVM:

```
SIM DET_LOOK 0 ... like like
```

The pictures 0 to 5 show like, dislike, stop, indexleft, indexright and none. They were selected because they are recognised
and say nothing about accuracy.

The networks use special ESP32-S3 instructions. Wokwi [has added some of them](https://github.com/wokwi/wokwi-features/issues/988);
whether all required ones are supported is unknown. An `IllegalInstruction` error would indicate a missing one.

## Networks with restricted access

PlatformIO needs `api.registry.platformio.org` and `dl.registry.platformio.org`. `tools/setup_sim.sh` needs
`downloads.arduino.cc`, `dl.espressif.com`, GitHub, GitLab and the Python package index.
