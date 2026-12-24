# How we got here

From **7% to 74%** on full camera frames of a room the model had never seen. This page lists every step, including the
ones that failed and the mistakes, in the order they happened.

<div align="center"><img src="accuracy.svg" alt="Right answers per iteration" width="760"></div>

## The problem

The first CNN was over 96% right in the two rooms it was trained in and nearly useless anywhere else. Its training
photos came from two recordings, so it had learned those rooms rather than the gestures.

**How we measure.** Train without one room, test on that room, then the other way round. "Hand crops" are photos already
cut to the hand. "Full frames" are whole camera pictures that also go through the hand detector, as on the board.
All numbers use the integer arithmetic of the chip.

## Every step at a glance

| # | What we tried | Hand crops | Full frames | False gestures | Verdict |
|--:|---|:-:|:-:|:-:|---|
| 1 | First CNN, two rooms | 30% | 7% ¹ | – | Does not carry over to a new room |
| 2 | Same light and contrast for every crop, other backgrounds, badly placed boxes | 54% | 40% ¹ | – | Better, not enough |
| 3 | Espressif's gesture network as it ships (like, dislike, stop only) | 91% ² | 66% ² | 6% of crops | Shows that variety of people is what counts |
| 4 | SVM on top of Espressif's network | 66% | 70% | 2% of crops | Left and right appear, but it hesitates |
| 5 | The same, less cautious and looking twice | 85% | 77% | **41%** of crops | ❌ Rejected: sees gestures everywhere |
| 6 | Our CNN trained on 4,324 other people | 60% | 50% | 0.2% of photos | Almost no false gestures, pointing fails |
| 7 | 6 + our photos in the last layers | 87% | 62% | 1.3% of photos | Good crops, pointing still weak on full frames |
| 8 | **7 + second look for like / left / right** | **87%** | **74%** | 1.3% of photos | ✅ **Shipped** (1.0) |
| 9 | 8 with a wider crop around the hand | 77% ³ | 75% | 1.0% of photos | ❌ Not worth it, see below |
| 10 | 8 + picture smoothed before looking for the hand | not measured | not measured | – | ✅ **Shipped** (1.1), for noisy pictures |
| 11 | Wider crop after all, up to three hands per frame, trained on camera-like pictures | not measured | not measured | – | ✅ **Shipped** (1.2), judged with the pretend camera |
| 12 | 11 with a small CNN and a faster detector | not measured | not measured | – | ✅ **Shipped** (1.3), 8 instead of 2 frames per second |

¹ Counts only photos where the detector found a hand. From step 3 on, a missed hand counts as wrong.<br>
² Three gestures only, so not comparable with the other rows. Not in the chart.<br>
³ Our crops end just around the hand, so the wider crop shows black there. Only the full frames are a fair test.

*False gestures*: "crops" are cuttings without a gesture that skip the detector; "photos" are whole pictures without a
hand, which is what the board would see. The two cannot be compared with each other.

## What we learned at each step

### 1–2 · It is not the light
The obvious suspect was lighting. We changed brightness, colour and shadows on hands the CNN had never seen: `stop` stayed
right in 16 of 16 cases. Tilting the hand or changing the person broke it. **It had seen too few hands, not too little
light.** The SVM could not help either: it only sees the 128 numbers the CNN hands over.

### 3–4 · Borrow a network that has seen many people
Espressif's gesture network was trained on many more people and beat ours without seeing a single one of our photos. It
has no left/right gesture. Averaging its output over the whole crop loses the side a finger points to (49–60% right,
about a coin toss); keeping the four quarters apart brings that to 87–93%.

### 5 · A good score can be a bad model
Letting it answer more easily gave 83% overall, above our goal of 80%. It also saw a gesture in 41% of the crops without
one. We threw it away. **From then on every score is shown next to its false gestures.**

### 6 · Train our own CNN on thousands of people
18,972 crops of 4,324 people from the public HaGRID set. Same small network, same speed on the board. It scored 99% on
people it had never seen, which was too good to be true. Looking for the flaw turned up two mistakes:

- **Any hand on its side counted as pointing**, even an open palm, because the only sideways hands in training were
  pointing ones. Fixed by adding sideways fists and palms as "none". The honest score is 95.6%.
- **Left and right were swapped.** In this project left is the *person's* left, which is on the right of the picture.
  Our own photos exposed it: pointing scored exactly 0%.

Even then our own photos gave only 58% overall. **A test on someone else's photos does not replace one on your own.**

### 7 · Add our own photos
Keeping the network and training only the last layers on both sources lifted it to 81% overall. On full frames left and
right stayed at 21% and 31%. The first idea, that they were swapped again, was wrong: only 18 of 217 were on the opposite
side. 104 of the 217 had been taken for a **thumb**.

### 8 · Let each network do what it is good at
Our CNN rarely invents a gesture; Espressif's network calls only 9 of those 217 fingers a thumb. So the CNN decides
whether there is a gesture, and for like, left and right the other network picks which. Because it only chooses between
those three, it cannot add false gestures.

| Full frames | stop | dislike | like | left | right |
|---|:-:|:-:|:-:|:-:|:-:|
| Before | 97% | 78% | 81% | 21% | 31% |
| After | 97% | 78% | 70% | **64%** | **62%** |

### 9 · A wider crop looked great on strangers only
On public photos the detector cut off the pointing finger in 97 of 126 cases. A CNN with a wider crop got 80%
of the pointing right there instead of 57%. On our own full frames it reached 8% for left and 58% for right by itself, and
with the second look 75% overall, one point more than before. Strangers' photos misled us again.

### 10 · Watch through a camera, not at photos
We gave the unchanged app a pretend OV2640 in the emulator. With noise added it saw almost nothing. Tested one by one,
colours, contrast, softness, dark corners and the INT8 conversion made hardly any difference; noise did:

| 60 hands, noise of 8 grey levels | hands found |
|---|:-:|
| No noise | 57 |
| As in 1.0: the picture is shrunk by picking single pixels, which keeps all the noise | 28 |
| Shrunk by averaging instead | 48 |
| **Smoothed first, then shrunk as before (1.1)** | **56** |

It is not a bug: the detector is sensitive to noise, and picking single pixels is simply the fast way to shrink a picture.
The OV2640 datasheet (40 dB) means about 2.5 grey levels in good light, so 8 stands for poor light.

### 11 · Fix what the pretend camera shows
Version 1.1 reported 56 of 100 gestures of strangers: every palm and three quarters of the thumbs, but 12 of 40 for left
and 1 of 40 for right. Looking at where the pointing got lost:

| What was wrong | What we did |
|---|---|
| A quarter of the pointing hands scored just below the detector's limit | Limit from 0.15 to 0.06; the CNN sorts out the extra boxes |
| The best box was a face or half a hand | If it shows no gesture, try the second and third box |
| The finger was outside the crop | Crop 1.8 instead of 1.4 times the box, with a CNN trained for it |
| The second look took strangers' fingers for thumbs | It only decides when the CNN is unsure |
| One lost frame started the count again | Keep the last box for one frame, and report at 3 of 5 instead of 3 in a row |

Same 100 gestures, reported by the app in the emulator: 56% to **85%** in bright light and 56% to **81%** indoors. All of this
was tuned on those pictures, so the last word went to 100 gestures of other people: **91% and 88%**, and
90% and 90% when only the hand is turned and the person stays upright.

**What we left out.** Turning the picture by 90° before looking for the hand found nearly all pointing hands: 95% instead of
69% for left. But our pointing photos are upright photos turned on their side, and turning them back simply undoes that. With
the person upright and only the hand turned it gave 66% instead of 60%, so it would mostly have improved the test.

**The open question** is our own photos. In step 9 the wider crop gained nothing on them. The CNN has since learned from upright
people with only the hand turned, which looks more like our photos, but nobody has checked yet.

### 12 · Make it fast, and first find out how fast it is
QEMU says nothing about speed, so all we had were guesses: 40 ms for our CNN, about 5 frames per second in all. We taught
QEMU the timing of the chip: one clock per instruction, and for every access that misses the cache the time the PSRAM needs,
on a bus that both cores share. Two numbers were fitted to eight times Espressif measured on real chips, and all eight came
out within 4%. One trap on the way: Espressif's newest figures belong to a newer library than the one for Arduino.

**The guesses were far off.** Version 1.2 needed 500 to 700 ms per frame, so at best 2 frames per second:

| Step | 1.2 | 1.3 | How |
|---|--:|--:|---|
| Smooth and shrink the picture | 94 ms | 22 ms | One step instead of two, three colours in one number |
| Hand detector | 190 ms | 71 ms | 224x160 without grey bars, intermediate results in fast memory, both cores |
| Crop, per hand | 17 ms | 12 ms | Fewer steps per pixel |
| Our CNN, per hand | 193 ms | 14 ms | See below |
| Second look, if unsure | 248 ms | – | Dropped |

**Why the CNN was so slow.** Its last layer has 147 KB of weights and the data cache holds 32 KB. All of them came from the slow
PSRAM again for every single pixel. The new CNN has wide layers only where they are 1x1, and none has more than 18 KB. It
learned from the old one and gets the same score on the pictures used for development.

**Result**, on people it has never seen: 8.7 frames per second, the slowest frame of 750 seconds 183 ms (5.5 per second).
88% of the gestures in bright light and 87% indoors, where 1.2 had 91% and 88%; 90% and 90% when only the hand is turned, as
before. 11 false gestures in 200 scenes, where 1.2 had 5.

**What the simulation found before a board could.** The networks took each other's fast memory, depending on which was loaded
first. With only two buffers the camera had to pause. And one thing it cannot see: every line of serial output would have
held up the picture for 10 ms.

## Getting it onto the chip

| Obstacle | Solution |
|---|---|
| Converting to INT8 went badly at first | `esp-ppq` with Espressif's calibration. The result matches the PC number for number |
| Three networks do not fit in 3 MB | Own partition table; the app takes 3.5 MB of the 8 MB flash |
| No board at hand | The real firmware runs in Espressif's emulator, and every step is compared with Python |
| The Python copy was wrong in small ways | The emulator exposed it: colours, a rounded threshold and one crop size differed |
| The emulator was wrong too | Two instructions fixed in `tools/qemu-esp32s3.patch` |

The final firmware on the emulated ESP32-S3: every one of the 17 checks passes, free memory stays the same over 108
frames, and 5.7 MB of PSRAM is left. It was also fed 130 public photos at the camera's own 320x240, of people kept out
of the CNN's training:

| stop | like | dislike | left | right | false gestures |
|:-:|:-:|:-:|:-:|:-:|:-:|
| 20/20 | 19/20 | 17/20 | 11/20 | 5/20 | 4/30 |

The left and right photos are upright ones turned on their side, bodies included, which is harder and less natural than
real pointing. The 30 "none" photos all show other hand signs, the hardest case for false gestures.

## What is still open

- **Left and right** are the weakest gestures: 64% and 62% on full frames.
- **The hand detector** misses 9% of the hands, so 91% is the ceiling for now.
- **A third room.** The caution settings were chosen on the photos they are scored on. Photos from a new room, never used
  for training, are the only unbiased test.
- **A physical board.** Camera quality, wiring, speed and power cannot be emulated.
