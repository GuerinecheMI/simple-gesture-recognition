# Testing

## Scope

| Tested | Method |
|---|---|
| Firmware calculates the same as the Python reference | Emulator, `tools/simulate.py` |
| No memory loss, no crash, clean stop without a camera | Emulator, `tools/simulate.py` |
| Complete application with an imitated camera | Emulator, `tools/live_sim.py` |
| Speed | Emulator with the timing model, `tools/chip_speed.py` |

| Not tested |
|---|
| Any physical board, including flashing |
| Real camera pictures, wiring, power consumption |
| Versions 1.1 to 1.3 on the project's own photos |
| Wokwi |
| PlatformIO on Windows; the builds were made on Linux |

## Comparison with the reference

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

### Result after the merge with version 1.3

PlatformIO build: **15 of 15 checks passed.** The arduino-cli build passed the same checks without the long memory test (13 of 13).

| Check | Passed |
|---|--:|
| Run completed without a crash; self-test | 2 of 2 each |
| Frame bytes; detector network; detector result | 52 of 52 each |
| Whole frame, first hand with a gesture | 52 of 52 |
| Every hand found | 46 of 46 |
| Crop; CNN features; CNN decision; SVM decision | 138 of 138 each |
| Free memory constant over 108 frames; same results on every pass | 1 of 1 each |
| Threshold case | 1 of 1 |
| `gesture_cam` stops cleanly without a camera | 1 of 1 |

`ERR camera init 0x106` is the expected result for `gesture_cam` in this test, because the emulator has no camera.

### Build sizes, version 1.3

| | PlatformIO | arduino-cli |
|---|--:|--:|
| `gesture_cam` | 1,928,928 bytes | 1,931,472 bytes |
| `sim_test` | 1,820,752 bytes | 1,823,296 bytes |

The cause of the difference of about 0.1% was not determined.

## Complete application with an imitated camera

`tools/live_sim.py` runs the unchanged application; only the four functions of the camera driver are replaced. They deliver photos
with sensor noise, a colour cast, darker corners and slight movement. The `GESTURE` lines are counted. The results of version 1.3
are listed in the [README](../README.md#recognition-in-the-emulator).

Of the noise levels, only the one for bright light is based on the OV2640 datasheet figure of 40 dB. All others are assumptions.

After the merge, this test was repeated only as a functional check with six photos; the application ran without a crash. The firmware
is identical to version 1.3, so the published results continue to apply.

## Speed

QEMU does not run at the speed of the chip by itself. `tools/timing` counts the cost of every instruction and of every access to slow
memory and sets the clock accordingly. For seven networks measured by Espressif on real chips, with one and with two cores, the
result is within 4%. Camera transfers and interrupts of other drivers are not modelled.

`tools/live_sim.py DIR --chip-speed` reports the speed of the application: 8.7 frames per second on average and 5.5 for the slowest
frame. Time values printed without `--chip-speed` have no relation to the real speed.

## Camera look

`tools/camera_look.py` provides a second, independent imitation for single pictures. **All values are assumptions**, except the picture
size and pixel format. The noise figures (40 dB and 50 dB) come from a web search and were not checked against the datasheet.

<div align="center"><img src="camera_look.png" alt="Six hands, clean and with the greenish, warm and dim camera look" width="760"></div>

Result of version 1.3 for the six pictures shown, five gestures and one hand without a gesture:

| | Correct gestures | False gestures |
|---|:-:|:-:|
| Clean, greenish, warm | 5 of 5 each | 0 of 1 each |
| Dim light | 3 of 5 | 0 of 1 |

Six pictures of one hand are not a measurement of accuracy. They confirm that dim light remains the most difficult condition.

## Wokwi

`wokwi.toml` and `diagram.json` start the PlatformIO build of `sim_test`. The pictures are part of the image
`firmware.merged.bin`, which `tools/pio_image.py` writes after every build. **Wokwi itself has not been tried.**

1. Install the *Wokwi Simulator* extension and request a licence with *Wokwi: Request a New License*.
2. Build the environment `sim_test` in PlatformIO.
3. Run *Wokwi: Start Simulator*.

Each picture produces a line with the answer of the CNN and the answer of the SVM, each followed by the hand box:

```
SIM READ 0 like ... like ...
```

The pictures 0 to 5 show like, dislike, stop, indexleft, indexright and none.

The networks use special ESP32-S3 instructions. Wokwi [has added some of them](https://github.com/wokwi/wokwi-features/issues/988);
whether all required ones are supported is unknown. An `IllegalInstruction` error would indicate a missing one.

## Networks with restricted access

PlatformIO needs `api.registry.platformio.org` and `dl.registry.platformio.org`. `tools/setup_sim.sh` needs
`downloads.arduino.cc`, `dl.espressif.com`, GitHub, GitLab and the Python package index.
