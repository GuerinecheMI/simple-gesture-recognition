/*
  sim_test - runs the unmodified firmware/gesture_cam pipeline on stored frames, for QEMU (no camera)

  Build and run it with tools/simulate.py, which adds firmware/gesture_cam to the include path, writes the
  frames to flash at FRAMES_ADDR and compares every "SIM" line with the Python copy of the pipeline.

  Flash layout at FRAMES_ADDR: Header, Forced[numForced], and from the next 4 KB boundary the 320x240
  RGB565 frames, high byte first (what the OV2640 driver delivers).
*/
#include <Arduino.h>
#include <esp_flash.h>
#include <esp_rom_crc.h>

#include "pipeline.h"
#include "model_gesture_cnn.h"
#include "model_hand_detect.h"
#include "model_second_look.h"

#define FRAMES_ADDR 0x400000   // inside the 6 MB app partition, but behind the app itself (simulate.py checks)
#define W 320
#define H 240
#define FRAME_BYTES (W * H * 2)

struct Header { uint32_t magic, numFrames, numForced, soakPasses; int32_t cropExponent; };
struct Forced { int32_t frame, box[4]; };   // crop + CNN on a given box, without the detector

static Header hdr;
static HandDetector *detector;
static GestureCNN cnn;
static SecondLook *look;
static GestureReader *reader;
static uint8_t *frame;
static int8_t *crop;

static void readFlash(void *dst, uint32_t offset, size_t n) { ESP_ERROR_CHECK(esp_flash_read(nullptr, dst, FRAMES_ADDR + offset, n)); }
static void loadFrame(int i) { readFlash(frame, 4096 + (uint32_t)i * FRAME_BYTES, FRAME_BYTES); }
static uint32_t crc(const void *p, size_t n) { return esp_rom_crc32_le(0, (const uint8_t *)p, n); }   // = zlib.crc32

static void printCnn(const char *kind, int id, const int *box) {
  float f[NUM_FEATURES], pCnn, sSvm, leadCnn, leadSvm;
  cropToInput(frame, W, H, box, crop, hdr.cropExponent);
  Serial.printf("SIM %s_CROP %d %08x\n", kind, id, (unsigned)crc(crop, CLS_SIZE * CLS_SIZE * 3));
  cnn.run(frame, W, H, box, f);
  Serial.printf("SIM %s_FEAT %d", kind, id);
  for (float v : f) Serial.printf(" %.10f", v);      // exact: multiples of 1/128
  int byCnn = decide(DECISION_CNN, f, &pCnn, &leadCnn), bySvm = decide(DECISION_SVM, f, &sSvm, &leadSvm);
  Serial.printf("\nSIM %s_DECIDE %d %s %.6f %s %.6f\n", kind, id, LABELS[byCnn], pCnn, LABELS[bySvm], sSvm);
  int picked = look->run(frame, W, H, box);
  Serial.printf("SIM %s_LOOK %d %08x %08x %s", kind, id, (unsigned)crc(look->input(), LOOK_SIZE * LOOK_SIZE * 3),
                (unsigned)crc(look->features(), 4 * LOOK_DEPTH), LABELS[picked]);
  for (int c = 0; c < LOOK_NUM_CLASSES; c++) Serial.printf(" %.6f", look->scores()[c]);
  Serial.printf(" %s %s\n", LABELS[SecondLook::wants(DECISION_CNN, byCnn, leadCnn) ? picked : byCnn],
                LABELS[SecondLook::wants(DECISION_SVM, bySvm, leadSvm) ? picked : bySvm]);
}

static void printHeap(int n) {
  Serial.printf("SIM HEAP %d %u %u %u %u\n", n,
                (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL), (unsigned)heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL),
                (unsigned)heap_caps_get_free_size(MALLOC_CAP_SPIRAM), (unsigned)heap_caps_get_largest_free_block(MALLOC_CAP_SPIRAM));
}

// What gesture_cam.ino's loop() does with one frame, reduced to a checksum of the results
static uint32_t runOnce() {
  reader->forget();
  Reading r = reader->read(frame, W, H, DECISION_CNN);
  r.msDetect = r.msCnn = r.msLook = 0;
  return crc(&r.box, sizeof r.box) ^ crc(&r.cls, sizeof r.cls) ^ crc(&r.conf, sizeof r.conf);
}

void setup() {
  Serial.begin(115200);
  Serial.println("\nSIM START");
  if (!psramFound()) { Serial.println("SIM ERR no PSRAM"); return; }
  readFlash(&hdr, 0, sizeof hdr);
  if (hdr.magic != 0x464D4953) { Serial.println("SIM ERR no frames in flash"); return; }
  if (!cnn.load(gesture_cnn_espdl)) { Serial.println("SIM ERR gesture model does not match decision_weights.h"); return; }
  Serial.printf("SIM SELFTEST %s\n", cnn.selfTest() ? "PASS" : "FAIL");
  detector = new HandDetector(hand_detect_espdl);
  look = new SecondLook;
  if (!look->load(second_look_espdl)) { Serial.println("SIM ERR second look"); return; }
  reader = new GestureReader(*detector, cnn, *look);
  frame = (uint8_t *)heap_caps_malloc(FRAME_BYTES, MALLOC_CAP_SPIRAM);
  crop = (int8_t *)heap_caps_malloc(CLS_SIZE * CLS_SIZE * 3, MALLOC_CAP_SPIRAM);
  if (!frame || !crop) { Serial.println("SIM ERR out of PSRAM"); return; }

  static const char *const OUTPUTS[] = {"score0", "box0", "score1", "box1", "score2", "box2"};
  for (int i = 0; i < (int)hdr.numFrames; i++) {
    loadFrame(i);
    Serial.printf("SIM FRAME %d %08x\n", i, (unsigned)crc(frame, FRAME_BYTES));
    uint32_t t0 = millis();
    auto &hands = detector->detect(frame, W, H);
    uint32_t ms = millis() - t0;
    Serial.printf("SIM DETOUT %d", i);
    for (const char *name : OUTPUTS) {
      dl::TensorBase *t = detector->get_raw_model(0)->get_output(name);
      Serial.printf(" %08x", (unsigned)crc(t->data, t->get_bytes()));
    }
    Serial.printf("\nSIM MS %d %u\n", i, (unsigned)ms);
    int id = 0;
    for (auto &h : hands) {
      Serial.printf("SIM HAND %d %.6f %d %d %d %d\n", i * 100 + id, h.score, h.box[0], h.box[1], h.box[2], h.box[3]);
      if (++id == MAX_HANDS) break;
    }
    if (hands.empty()) { Serial.printf("SIM DET %d none\nSIM READ %d none 0 0 0 0 none 0 0 0 0\n", i, i); continue; }
    const auto &b = hands.front().box;
    Serial.printf("SIM DET %d %.6f %d %d %d %d\n", i, hands.front().score, b[0], b[1], b[2], b[3]);
    printCnn("DET", i, b.data());
    Serial.printf("SIM READ %d", i);
    for (int k = 0; k < 2; k++) {
      reader->forget();
      const Reading r = reader->read(frame, W, H, (DecisionLayer)k);
      Serial.printf(" %s %d %d %d %d", LABELS[r.cls[k]], r.box[0], r.box[1], r.box[2], r.box[3]);
    }
    Serial.println();
  }
  for (int i = 0; i < (int)hdr.numForced; i++) {
    Forced fc;
    readFlash(&fc, sizeof hdr + i * sizeof fc, sizeof fc);
    loadFrame(fc.frame);
    printCnn("BOX", i, (const int *)fc.box);
  }

  // The detector keeps its last result list, so free memory is only comparable after the same frame: once per pass.
  uint32_t *first = new uint32_t[hdr.numFrames];
  int changed = 0;
  for (int pass = 0; pass < (int)hdr.soakPasses; pass++) {
    for (int i = 0; i < (int)hdr.numFrames; i++) {
      loadFrame(i);
      uint32_t c = runOnce();
      if (pass == 0) first[i] = c;
      else if (first[i] != c) changed++;
    }
    printHeap((pass + 1) * hdr.numFrames);
  }
  Serial.printf("SIM SOAK %u %d\n", (unsigned)(hdr.soakPasses * hdr.numFrames), changed);
  Serial.printf("SIM STACK %u\n", (unsigned)uxTaskGetStackHighWaterMark(nullptr));
  Serial.println("SIM DONE");
}

void loop() { delay(1000); }
