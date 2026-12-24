"""
make_single.py - the whole of firmware/gesture_cam as one file to paste into the Arduino IDE.

    python tools/make_single.py        # -> arduino/gesture_cam_single/gesture_cam_single.ino

Same code, same networks. Only the networks are stored differently: as text (base64), which keeps the file below 1 MB, and
unpacked into PSRAM at the start. Run it again after every change in firmware/gesture_cam.
"""
import base64
import re
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FW = ROOT / "firmware/gesture_cam"
OUT = ROOT / "arduino/gesture_cam_single/gesture_cam_single.ino"
MODELS = dict(hand_detect_espdl="espdet_pico_224_224_hand.espdl", gesture_cnn_espdl="gesture_cnn.espdl")

HEAD = """/*
  Hand gestures on an ESP32-S3 with an OV2640 camera: like, dislike, stop, indexleft, indexright.
  Everything is in this one file. Paste it into an empty sketch, set up the IDE as below, press Upload.

  1. Boards Manager:   install "esp32" by Espressif Systems     (tested with 3.3.12)
  2. Library Manager:  install "espdlx" by Simone Salerno       (tested with 1.2.0)
  3. Tools menu:
       Board             ESP32S3 Dev Module
       PSRAM             OPI PSRAM                              <- without it: "ERR no PSRAM"
       Flash Size        8MB (64Mb)
       Partition Scheme  8M with spiffs (3MB APP/1.5MB SPIFFS)
       Flash Mode        QIO 80MHz
  4. Camera pins:      in initCamera(), search for "pin_d0". Change them if your board is wired differently.
  5. Serial Monitor:   115200 baud. You should see

       SELFTEST PASS
       READY, free PSRAM ..., hand detector in fast memory
       GESTURE like
       SPEED 8.7 fps, slowest frame 149 ms

  Send 'c' or 's' to let the CNN or the SVM decide. Left and right swapped? Set HMIRROR to 1.
  "ERR ... damaged": the text at the end did not arrive complete. Copy and paste the file again.

  Made by tools/make_single.py from https://github.com/GuerinecheMI/simple-gesture-recognition, version @VERSION@
  Hand detector and the way it is read: espressif/esp-dl (MIT). Library espdlx: Simone Salerno (MIT).
*/
"""

UNPACK = """
// ---------- the two networks, stored as text at the end of this file ----------
@DECLARE@
// Unpacks a network into PSRAM. nullptr if there is no room or the text is damaged
static const uint8_t *unpack(const char *text, size_t length, size_t bytes, uint32_t crc) {
  if (length != (bytes + 2) / 3 * 4) return nullptr;
  uint8_t *out = (uint8_t *)heap_caps_aligned_alloc(16, bytes + 2, MALLOC_CAP_SPIRAM);
  if (!out) return nullptr;
  uint8_t value[256] = {};
  const char *letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  for (int i = 0; i < 64; i++) value[(uint8_t)letters[i]] = i;
  const uint8_t *t = (const uint8_t *)text;
  for (uint8_t *o = out; o < out + bytes; o += 3, t += 4) {
    const uint32_t v = value[t[0]] << 18 | value[t[1]] << 12 | value[t[2]] << 6 | value[t[3]];
    o[0] = v >> 16, o[1] = v >> 8, o[2] = v;
  }
  return esp_rom_crc32_le(0, out, bytes) == crc ? out : nullptr;
}
"""


def strip(text):
    """without '#pragma once' and the includes of our own files"""
    return re.sub(r'^#pragma once\n|^#include "(?:pipeline|decision_weights|model_\w+)\.h"\n', "", text, flags=re.M)


def main():
    version = re.search(r"^## ([\d.]+)", (ROOT / "CHANGELOG.md").read_text(), re.M)[1]
    app = (FW / "gesture_cam.ino").read_text()
    app = strip(app[app.index("*/") + 3:])
    pipeline, weights = (FW / "pipeline.h").read_text(), (FW / "decision_weights.h").read_text()
    pipeline = pipeline.replace('#include "decision_weights.h"\n', "\n" + strip(weights))

    # settings and pins first, then the machinery, then setup() and loop()
    cut = app.index("HandDetector *detector")
    settings, rest = app[:cut], app[cut:]
    settings = settings.replace('#include "esp_camera.h"\n', '#include "esp_camera.h"\n#include <esp_rom_crc.h>\n')
    layer = "DecisionLayer decisionLayer = DECISION_CNN;   // starting layer\n"
    assert settings.count(layer) == 1
    settings = settings.replace(layer, "")
    rest = layer + rest

    declare, data = "", ""
    for name, file in MODELS.items():
        b = (ROOT / "models" / file).read_bytes()
        t = base64.b64encode(b).decode()
        declare += f"extern const char {name}_text[{len(t) + 1}];\n"
        data += f"extern const char {name}_text[{len(t) + 1}] =\n" + "\n".join(f'"{t[i:i + 2000]}"' for i in range(0, len(t), 2000)) + ";\n"
        load = f"unpack({name}_text, sizeof {name}_text - 1, {len(b)}, 0x{zlib.crc32(b):08x})"
        assert rest.count(f"({name})") == 1, name
        rest = rest.replace(f"({name})", f"({name})", 1)
        rest = rest.replace("  if (!psramFound())", f"  @{name}@\n  if (!psramFound())", 1)
        line = (f'  const uint8_t *{name} = {load};\n'
                f'  if (!{name}) {{ out.println("ERR {name} damaged, or not enough PSRAM: copy and paste the whole file again"); return; }}\n')
        rest = rest.replace(f"  @{name}@\n", "").replace("  detector = new HandDetector", line + "  detector = new HandDetector", 1)
    text = (HEAD.replace("@VERSION@", version) + settings + "\n// ---------- from picture to gesture (pipeline.h) ----------\n" + strip(pipeline)
            + UNPACK.replace("@DECLARE@", declare) + "\n// ---------- the app ----------\n" + rest
            + "\n// ---------- the networks as text; nothing to change from here on ----------\n" + data)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(text, newline="\n")
    print(OUT.relative_to(ROOT), len(text), "bytes")
    assert len(text) < 1_000_000, "GitHub shows and copies files only up to 1 MB"


if __name__ == "__main__":
    main()
