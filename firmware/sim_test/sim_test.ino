/*
  sim_test - runs the unmodified firmware/gesture_cam pipeline on stored frames, for QEMU (no camera)

  Build and run it with tools/simulate.py, which adds firmware/gesture_cam to the include path, writes the
  frames to flash at FRAMES_ADDR and compares every "SIM" line with the Python copy of the pipeline.

  Flash layout at FRAMES_ADDR: Header, Forced[numForced], Step[numSteps], and from the next 4 KB boundary the 320x240
  RGB565 frames, high byte first (what the OV2640 driver delivers).
*/
#include <Arduino.h>
#include <esp_flash.h>
#include <esp_rom_crc.h>

#include "live.h"
#include "model_gesture_cnn.h"
#include "model_hand_detect.h"
#include "model_second_look.h"

#define FRAMES_ADDR 0x400000   // inside the 6 MB app partition, but behind the app itself (simulate.py checks)
#define W 320
#define H 240
#define FRAME_BYTES (W * H * 2)

struct Header { uint32_t magic, numFrames, numForced, soakPasses; int32_t cropExponent; uint32_t numSteps, stepMs; };
struct Forced { int32_t frame, box[4]; };   // crop + CNN on a given box, without the detector
struct Step { int32_t frame, dx, dy; };     // one camera frame of the live test: a stored picture, moved (its edge pixels fill the gap)

static Header hdr;
static HandDetector *detector;
static GestureCNN cnn;
static SecondLook *look;
static uint8_t *frame;
static int8_t *crop;

static void readFlash(void *dst, uint32_t offset, size_t n) { ESP_ERROR_CHECK(esp_flash_read(nullptr, dst, FRAMES_ADDR + offset, n)); }
static void loadFrame(int i) { readFlash(frame, 4096 + (uint32_t)i * FRAME_BYTES, FRAME_BYTES); }
static uint32_t crc(const void *p, size_t n) { return esp_rom_crc32_le(0, (const uint8_t *)p, n); }   // = zlib.crc32

static void printCnn(const char *kind, int id, const int *box) {
  float f[NUM_FEATURES], pCnn, sSvm;
  cropToInput(frame, W, H, box, crop, hdr.cropExponent);
  Serial.printf("SIM %s_CROP %d %08x\n", kind, id, (unsigned)crc(crop, CLS_SIZE * CLS_SIZE * 3));
  cnn.run(frame, W, H, box, f);
  Serial.printf("SIM %s_FEAT %d", kind, id);
  for (float v : f) Serial.printf(" %.6f", v);
  int byCnn = decide(DECISION_CNN, f, &pCnn), bySvm = decide(DECISION_SVM, f, &sSvm);
  Serial.printf("\nSIM %s_DECIDE %d %s %.6f %s %.6f\n", kind, id, LABELS[byCnn], pCnn, LABELS[bySvm], sSvm);
  int picked = look->run(frame, W, H, box);
  Serial.printf("SIM %s_LOOK %d %08x %08x %s", kind, id, (unsigned)crc(look->input(), LOOK_SIZE * LOOK_SIZE * 3),
                (unsigned)crc(look->features(), 4 * LOOK_DEPTH), LABELS[picked]);
  for (int c = 0; c < LOOK_NUM_CLASSES; c++) Serial.printf(" %.6f", look->scores()[c]);
  Serial.printf(" %s %s\n", LABELS[SecondLook::wants(byCnn) ? picked : byCnn], LABELS[SecondLook::wants(bySvm) ? picked : bySvm]);
}

static void printHeap(int n) {
  Serial.printf("SIM HEAP %d %u %u %u %u\n", n,
                (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL), (unsigned)heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL),
                (unsigned)heap_caps_get_free_size(MALLOC_CAP_SPIRAM), (unsigned)heap_caps_get_largest_free_block(MALLOC_CAP_SPIRAM));
}

// Plays the steps as a camera would. In order: every step, as fast as they are taken. Paced: a new one every stepMs, and
// steps that nobody took in time are lost, on a clock that runs `slow` times slower than the emulator's.
class Player : public FrameSource {
public:
  Player(const Step *steps, float slow) : m_steps(steps), m_slow(slow), m_start(millis()) {
    m_lock = xSemaphoreCreateMutex();
    for (auto &b : m_buf) b = (uint8_t *)heap_caps_malloc(FRAME_BYTES, MALLOC_CAP_SPIRAM);
  }
  ~Player() {
    for (auto &b : m_buf) heap_caps_free(b);
    vSemaphoreDelete(m_lock);
  }
  uint32_t now() override { return m_slow ? (uint32_t)((millis() - m_start) / m_slow) : millis(); }
  bool take(Frame *f) override {
    int n = m_last + 1;
    if (m_slow) while ((n = now() / hdr.stepMs) <= m_last) delay(1);
    if (n >= (int)hdr.numSteps) return false;
    m_last = n;
    int slot;
    while ((slot = freeSlot()) < 0) delay(1);
    const Step &s = m_steps[n];
    loadFrame(s.frame);
    const uint16_t *src = (const uint16_t *)frame;
    uint16_t *dst = (uint16_t *)m_buf[slot];
    for (int y = 0; y < H; y++) {
      const uint16_t *row = src + W * constrain(y - (int)s.dy, 0, H - 1);
      for (int x = 0; x < W; x++) *dst++ = row[constrain(x - (int)s.dx, 0, W - 1)];
    }
    f->px = m_buf[slot];
    f->w = W;
    f->h = H;
    f->ms = n * hdr.stepMs;
    f->owner = (void *)(intptr_t)slot;
    return true;
  }
  void give(const Frame &f) override {
    xSemaphoreTake(m_lock, portMAX_DELAY);
    const int slot = (int)(intptr_t)f.owner;
    if (!m_used[slot] || f.px != m_buf[slot]) errors++;
    m_used[slot] = false;
    xSemaphoreGive(m_lock);
  }
  int inUse() const { int n = 0; for (bool u : m_used) n += u; return n; }
  int errors = 0;          // frames handed back twice
  int mostUsed = 0;

private:
  int freeSlot() {
    xSemaphoreTake(m_lock, portMAX_DELAY);
    int slot = -1;
    for (int i = 0; i < 4 && slot < 0; i++) if (!m_used[i]) slot = i;
    if (slot >= 0) m_used[slot] = true;
    mostUsed = max(mostUsed, inUse());
    xSemaphoreGive(m_lock);
    return slot;
  }
  const Step *m_steps;
  const float m_slow;
  const uint32_t m_start;
  SemaphoreHandle_t m_lock;
  uint8_t *m_buf[4];
  bool m_used[4] = {};
  int m_last = -1;
};

static void playLive(const char *name, LiveMode mode, const Step *steps, float slow) {
  uint32_t answers = 0, looks = 0, detections = 0;
  int left, errors, most;
  {
    Player player(steps, slow);
    {
      Live live(mode, player, *detector, cnn, *look);
      if (!live.start()) { Serial.println("SIM ERR live start"); return; }
      Steady steady(3, mode == REALTIME ? 200 : 0);
      Answer a;
      while (live.next(&a)) {
        answers++;
        looks += a.tLook > 0;
        struct { int found, box[4], cls[2]; float score, conf[2]; } r = {
            a.hand.found, {a.hand.box[0], a.hand.box[1], a.hand.box[2], a.hand.box[3]}, {a.cls[0], a.cls[1]},
            a.hand.score, {a.conf[0], a.conf[1]}};
        Serial.printf("SIM LIVE %s %u %08x %s %s\n", name, (unsigned)(a.ms / hdr.stepMs), (unsigned)crc(&r, sizeof r),
                      a.hand.found ? LABELS[a.cls[0]] : "-", a.hand.found ? LABELS[a.cls[1]] : "-");
        uint32_t since;
        if (steady.update(a.cls[0], a.ms, &since))
          Serial.printf("SIM EVENT %s %s %u %u\n", name, LABELS[a.cls[0]], (unsigned)(a.ms / hdr.stepMs), (unsigned)(a.ms - since));
      }
      live.stop();
      detections = live.detections();
    }
    left = player.inUse(), errors = player.errors, most = player.mostUsed;
  }
  delay(50);               // the idle task frees what the detector task used
  loadFrame(steps[0].frame);
  detector->detect(frame, W, H);      // it keeps its last result: free memory is only comparable after the same frame
  Serial.printf("SIM LIVEEND %s %u %u %u %d %d %d %u %u\n", name, (unsigned)answers, (unsigned)detections, (unsigned)looks, left, errors, most,
                (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL), (unsigned)heap_caps_get_free_size(MALLOC_CAP_SPIRAM));
}

// What gesture_cam.ino's loop() does with one frame, reduced to a checksum of the results
static uint32_t runOnce() {
  auto &hands = detector->detect(frame, W, H);
  if (hands.empty()) return 0;
  struct { float f[NUM_FEATURES], conf[2]; int cls[2], box[4]; } r;
  memcpy(r.box, hands.front().box.data(), sizeof r.box);
  cnn.run(frame, W, H, r.box, r.f);
  for (int k = 0; k < 2; k++) r.cls[k] = decide((DecisionLayer)k, r.f, &r.conf[k]);
  if (SecondLook::wants(r.cls[0]) || SecondLook::wants(r.cls[1])) {
    int picked = look->run(frame, W, H, r.box);
    for (int &c : r.cls) if (SecondLook::wants(c)) c = picked;
  }
  return crc(&r, sizeof r);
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
    if (hands.empty()) { Serial.printf("SIM DET %d none\n", i); continue; }
    const auto &b = hands.front().box;
    Serial.printf("SIM DET %d %.6f %d %d %d %d\n", i, hands.front().score, b[0], b[1], b[2], b[3]);
    printCnn("DET", i, b.data());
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
  if (hdr.numSteps) {
    Step *steps = new Step[hdr.numSteps];
    readFlash(steps, sizeof hdr + hdr.numForced * sizeof(Forced), hdr.numSteps * sizeof(Step));
    loadFrame(steps[0].frame);
    uint32_t t0 = millis();
    for (int i = 0; i < 3; i++) detector->detect(frame, W, H);
    const float slow = std::max(1.0f, (millis() - t0) / 3 / 135.0f * 2);     // the detector needs about 135 ms on the board
    Serial.printf("SIM SLOW %.1f\n", slow);
    playLive("one", ONE_CORE, steps, 0);
    for (int pass = 0; pass < 2; pass++) {
      playLive(pass ? "two_b" : "two", TWO_CORES, steps, 0);
      playLive(pass ? "realtime_b" : "realtime", REALTIME, steps, slow);
    }
    delete[] steps;
  }
  Serial.printf("SIM STACK %u\n", (unsigned)uxTaskGetStackHighWaterMark(nullptr));
  Serial.println("SIM DONE");
}

void loop() { delay(1000); }
