// From a stream of camera frames to gestures, in one of three ways:
//   ONE_CORE   every frame goes through all networks, one after the other
//   TWO_CORES  the same work and the same answers, but the hand detector runs on core 0 while core 1 does the rest of the
//              frame before it
//   REALTIME   core 1 answers on every camera frame with the newest hand box there is, and asks the second look again
//              only when needed; core 0 keeps looking for the hand. An experiment: tools/live_model.py expects more wrong
//              gestures and no quicker reaction than TWO_CORES, because the box lags behind the hand
// No camera in here, so that sim_test can run it on stored pictures.
#pragma once
#include <atomic>
#include <freertos/FreeRTOS.h>
#include <freertos/queue.h>
#include <freertos/semphr.h>
#include <freertos/task.h>

#include "pipeline.h"

enum LiveMode { ONE_CORE, TWO_CORES, REALTIME };

struct Frame {
  const uint8_t *px = nullptr;   // RGB565, high byte first
  int w = 0, h = 0;
  uint32_t ms = 0;               // when it was taken, on the source's own clock
  void *owner = nullptr;
};

// The live modes hold up to 3 frames at once, and give() is called from both cores.
class FrameSource {
public:
  virtual bool take(Frame *f) = 0;         // the newest frame, waits for it; false = none
  virtual void give(const Frame &f) = 0;
  virtual uint32_t now() = 0;
};

struct Hand {
  bool found = false;
  float score = 0;
  int box[4] = {0, 0, 0, 0};
  uint32_t ms = 0;               // time of the frame it was found in
  uint32_t took = 0;             // how long the detector needed
};

struct Answer {
  Hand hand;
  int cls[2] = {CLASS_NONE, CLASS_NONE};    // by DecisionLayer
  float conf[2] = {0, 0};
  uint32_t ms = 0;                          // time of the frame
  uint32_t tCnn = 0, tLook = 0;             // tLook 0 = no second look in this frame
};

// REALTIME only, in milliseconds
struct LiveTiming {
  uint32_t boxMaxAge = 500;      // an older box is not used; the detector renews it about every 150
  uint32_t lookMaxAge = 300;     // the second look's choice is reused for this long while hand and answer stay the same
};

class Live {
public:
  Live(LiveMode mode, FrameSource &source, HandDetector &detector, GestureCNN &cnn, SecondLook &look, LiveTiming timing = {})
      : m_mode(mode), m_source(source), m_detector(detector), m_cnn(cnn), m_look(look), m_timing(timing) {}
  ~Live() { stop(); }

  bool start() {
    if (m_mode == ONE_CORE) return true;
    m_frames = xQueueCreate(1, sizeof(Job));
    m_newest = xQueueCreate(1, sizeof(Hand));
    m_stopped = xSemaphoreCreateBinary();
    m_run = true;
    m_users = 0;
    // Pinned: the networks use the vector registers, which belong to one core
    m_started = m_frames && m_newest && m_stopped &&
                xTaskCreatePinnedToCore([](void *me) { ((Live *)me)->detectorTask(); }, "detector", 8192, this, 1, &m_task, 0) == pdPASS;
    return m_started;
  }

  void stop() {
    m_run = false;
    if (m_started) {
      while (xSemaphoreTake(m_stopped, pdMS_TO_TICKS(10)) != pdTRUE) dropWaiting();     // it may wait for room in the queue
      dropWaiting();
      vTaskDelete(m_task);
      m_started = false;
    }
    if (m_frames) vQueueDelete(m_frames);
    if (m_newest) vQueueDelete(m_newest);
    if (m_stopped) vSemaphoreDelete(m_stopped);
    m_frames = m_newest = nullptr;
    m_stopped = nullptr;
  }

  // Waits for the next frame and answers it; false = no frame
  bool next(Answer *a) {
    *a = Answer();
    Job j;
    if (m_mode == TWO_CORES) {
      if (xQueueReceive(m_frames, &j, pdMS_TO_TICKS(10000)) != pdTRUE || !j.frame.px) return false;
    } else if (!m_source.take(&j.frame)) {
      return false;
    }
    a->ms = j.frame.ms;
    if (m_mode == ONE_CORE) detect(j.frame, &j.hand);
    if (m_mode == REALTIME) {
      if (m_users == 0) {                   // the detector is free: it gets this frame too
        m_shared = j.frame;
        m_users = 2;
        xQueueSend(m_frames, &j, portMAX_DELAY);
      } else {
        m_own = true;
      }
      if (xQueuePeek(m_newest, &j.hand, 0) != pdTRUE || j.frame.ms - j.hand.ms > m_timing.boxMaxAge) j.hand = Hand();
    }
    a->hand = j.hand;
    if (j.hand.found) classify(j.frame, a);
    else m_lookValid = false;
    if (m_mode != REALTIME || m_own) m_source.give(j.frame);
    else release();
    m_own = false;
    return true;
  }

  uint32_t detections() const { return m_detections; }

private:
  struct Job { Frame frame; Hand hand; };      // no pixels = the source had no frame

  void dropWaiting() {
    Job j;
    if (xQueueReceive(m_frames, &j, 0) != pdTRUE || !j.frame.px) return;
    if (m_mode == REALTIME) release();
    else m_source.give(j.frame);
  }

  void detect(const Frame &f, Hand *h) {
    const uint32_t t0 = m_source.now();
    auto &hands = m_detector.detect(f.px, f.w, f.h);      // best hand first
    *h = Hand();
    h->ms = f.ms;
    if (!hands.empty()) {
      h->found = true;
      h->score = hands.front().score;
      memcpy(h->box, hands.front().box.data(), sizeof h->box);
    }
    h->took = m_source.now() - t0;
    m_detections = m_detections + 1;
  }

  void classify(const Frame &f, Answer *a) {
    float feat[NUM_FEATURES];
    uint32_t t0 = m_source.now();
    m_cnn.run(f.px, f.w, f.h, a->hand.box, feat);
    for (int k = 0; k < 2; k++) a->cls[k] = decide((DecisionLayer)k, feat, &a->conf[k]);
    a->tCnn = m_source.now() - t0;
    if (!SecondLook::wants(a->cls[0]) && !SecondLook::wants(a->cls[1])) { m_lookValid = false; return; }
    const bool reuse = m_mode == REALTIME && m_lookValid && f.ms - m_lookMs <= m_timing.lookMaxAge &&
                       a->cls[0] == m_lookFor[0] && a->cls[1] == m_lookFor[1] && sameHand(a->hand.box, m_lookBox);
    if (!reuse) {
      t0 = m_source.now();
      m_picked = m_look.run(f.px, f.w, f.h, a->hand.box);
      a->tLook = m_source.now() - t0;
      memcpy(m_lookFor, a->cls, sizeof m_lookFor);
      memcpy(m_lookBox, a->hand.box, sizeof m_lookBox);
      m_lookMs = f.ms;
      m_lookValid = true;
    }
    for (int &c : a->cls) if (SecondLook::wants(c)) c = m_picked;
  }

  // The two boxes share at least half of their joint area
  static bool sameHand(const int *a, const int *b) {
    const int w = std::min(a[2], b[2]) - std::max(a[0], b[0]), h = std::min(a[3], b[3]) - std::max(a[1], b[1]);
    if (w <= 0 || h <= 0) return false;
    const int both = w * h, sum = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]);
    return 2 * both >= sum - both;
  }

  // REALTIME: both cores read the same frame, the last one hands it back
  void release() {
    const Frame f = m_shared;               // once the count is 0, core 1 may put the next frame there
    if (m_users.fetch_sub(1) == 1) m_source.give(f);
  }

  void detectorTask() {
    while (m_run) {
      Job j;
      if (m_mode == TWO_CORES) {
        if (m_source.take(&j.frame)) detect(j.frame, &j.hand);
        else j = Job();
        xQueueSend(m_frames, &j, portMAX_DELAY);
      } else if (xQueueReceive(m_frames, &j, pdMS_TO_TICKS(20)) == pdTRUE) {
        detect(j.frame, &j.hand);
        xQueueOverwrite(m_newest, &j.hand);
        release();
      }
      vTaskDelay(1);                        // the watchdog restarts the chip if core 0 never gets to its idle task
    }
    xSemaphoreGive(m_stopped);
    vTaskSuspend(nullptr);
  }

  const LiveMode m_mode;
  FrameSource &m_source;
  HandDetector &m_detector;
  GestureCNN &m_cnn;
  SecondLook &m_look;
  const LiveTiming m_timing;
  QueueHandle_t m_frames = nullptr, m_newest = nullptr;
  SemaphoreHandle_t m_stopped = nullptr;
  TaskHandle_t m_task = nullptr;
  bool m_started = false, m_own = false;
  volatile bool m_run = false;
  volatile uint32_t m_detections = 0;
  Frame m_shared;
  std::atomic<int> m_users{0};
  bool m_lookValid = false;
  int m_lookFor[2], m_lookBox[4], m_picked = CLASS_NONE;
  uint32_t m_lookMs = 0;
};

// Reports a gesture once, when the same answer came `count` times in a row over at least `ms` milliseconds
class Steady {
public:
  Steady(int count, uint32_t ms) : m_count(count), m_ms(ms) {}
  // true = new gesture; *since = time of the first frame that showed it
  bool update(int cls, uint32_t ms, uint32_t *since) {
    if (cls != m_last) { m_n = 0; m_first = ms; }
    m_last = cls;
    m_n++;
    *since = m_first;
    if (m_n < m_count || ms - m_first < m_ms || cls == m_sent) return false;
    m_sent = cls;
    return cls != CLASS_NONE;
  }

private:
  const int m_count;
  const uint32_t m_ms;
  int m_last = -1, m_n = 0, m_sent = CLASS_NONE;
  uint32_t m_first = 0;
};
