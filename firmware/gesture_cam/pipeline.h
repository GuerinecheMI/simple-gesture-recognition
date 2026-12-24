// hand detect -> square crop -> CNN features -> decision layer (CNN or SVM)
// tools/pipeline.py is the PC copy of this file: keep the constants in step.
#pragma once
#pragma GCC optimize("O2")   // Arduino builds for size; this file is where the time goes
#include <espdlx.h>
#include <math.h>
#include <string.h>
#include <esp_memory_utils.h>
#include <algorithm>
#include <vector>

#include "decision_weights.h"

#define DET_SCORE_THR 0.06f   // lower = finds more hands, more false boxes; the CNN sorts those out
#define CROP_SCALE    1.80f   // crop side = longest box side x this (same as training)
#define CNN_MIN_PROB  0.0f    // CNN layer: below this -> "none" (0 = the "none" score alone decides)
#define SVM_MIN_SCORE -9.0f   // SVM layer: best score below this -> "none" (the "none" score alone decides)
#define CLS_SIZE      96
#define MAX_HANDS     3       // boxes looked at per frame, best first, until one shows a gesture
#define FRAME_BUDGET  185     // ms; no further box is looked at if that would take the frame beyond it: 5 frames a second
#define HOLD_FRAMES   1       // frames without a hand in which the last box is used once more
#define VOTES         5       // a gesture is reported when it has VOTES_NEEDED of the last VOTES frames
#define VOTES_NEEDED  3

enum DecisionLayer { DECISION_CNN, DECISION_SVM };

#define DET_W         224     // the camera's 320x240 stretched to this: no grey bars that cost time
#define DET_H         160
#define DET_INTERNAL  (100 * 1024)   // fast memory for the networks' intermediate results; PSRAM is far slower
#define CLS_INTERNAL  (48 * 1024)
#define NMS_IOU       0.5f

// A network whose intermediate results live in fast memory as far as "internal" bytes go. Loading scatters small objects
// over the fast memory, so the piece is set aside first and handed over at the end: the network is planned twice.
// The memory of the first plan stays taken, 0.2 MB of the 8 MB PSRAM: the library has no way to give it back.
typedef std::map<std::string, std::vector<int>> Shapes;
class FastModel : public dl::Model {
public:
  FastModel(const uint8_t *espdl, size_t internal, const Shapes &shapes = {})
      : FastModel(heap_caps_malloc(internal + 1024, MALLOC_CAP_INTERNAL), espdl, internal, shapes) {}

private:
  FastModel(void *aside, const uint8_t *espdl, size_t internal, const Shapes &shapes)
      : dl::Model((const char *)espdl, fbs::MODEL_LOCATION_IN_FLASH_RODATA, 0, dl::MEMORY_MANAGER_GREEDY, nullptr, true, shapes) {
    if (!aside) return;                        // not enough: it stays in PSRAM, which works, only slower
    heap_caps_free(aside);
    build(internal, dl::MEMORY_MANAGER_GREEDY, false, shapes);
  }
};

struct Hand { int box[4]; float score; };   // x0, y0, x1, y1 in the camera picture

// Espressif's hand detector (esp-dl models/hand_detect, MIT). The picture is smoothed (1 4 6 4 1 both ways) and shrunk in
// one go: the network gets every 1.43rd / 1.5th pixel, and without smoothing the noise of a small camera hides the hands.
class HandDetector {
public:
  explicit HandDetector(const uint8_t *espdl) {
    m_model = new FastModel(espdl, DET_INTERNAL, {{"images", {1, DET_H, DET_W, 3}}});
    m_model->minimize();
    dl::TensorBase *in = m_model->get_input();
    m_ok = in && in->data && in->size == DET_W * DET_H * 3;
    if (!m_ok) return;
    for (int i = 0; i < 512; i++) {
      m_levelRB[i] = quant(i / 496.0, in->exponent);
      m_levelG[i] = quant(i / 504.0, in->exponent);
    }
  }
  bool ok() const { return m_ok; }
  bool fast() { return esp_ptr_internal(m_model->get_output("score0")->data) || esp_ptr_internal(m_model->get_input()->data); }
  dl::Model *model() { return m_model; }

  // frame = RGB565, high byte first. Best hand first, overlapping ones removed.
  const std::vector<Hand> &detect(const uint8_t *frame, int W, int H) {
    shrink(frame, W, H, (int8_t *)m_model->get_input()->data);
    m_model->run(dl::RUNTIME_MODE_MULTI_CORE);
    static const char *const names[3][2] = {{"score0", "box0"}, {"score1", "box1"}, {"score2", "box2"}};
    m_found.clear();
    for (int s = 0; s < 3; s++) boxes(m_model->get_output(names[s][0]), m_model->get_output(names[s][1]), 8 << s, W, H);
    std::stable_sort(m_found.begin(), m_found.end(), [](const Hand &a, const Hand &b) { return a.score > b.score; });
    m_hands.clear();
    for (const Hand &h : m_found) {
      bool same = false;
      for (const Hand &k : m_hands) same = same || iou(h, k) > NMS_IOU;
      if (!same) m_hands.push_back(h);
      if (m_hands.size() == 10) break;
    }
    for (Hand &h : m_hands)
      for (int i = 0; i < 4; i++) h.box[i] = std::min(std::max(h.box[i], 0), (i % 2 ? H : W) - 1);
    return m_hands;
  }

private:
  static int8_t quant(double x, int exponent) {
    const double q = floor(ldexp(x, -exponent) + 0.5);
    return (int8_t)(q > 127 ? 127 : q);
  }

  // Three colours in one number: blue from bit 0, green from bit 10, red from bit 21, with room for 16 times the value
  static inline uint32_t spread(const uint8_t *p) {
    const uint32_t v = ((uint32_t)p[0] << 8) | p[1];
    return (v & 0x1F) | ((v & 0x7E0) << 5) | ((v & 0xF800) << 10);
  }
  static inline uint32_t redBlue(uint32_t v) { return (v & 0x3FF) | ((v >> 5) & 0x3FF0000); }
  static inline uint32_t green(uint32_t v) { return (v >> 10) & 0x7FF; }

  void shrink(const uint8_t *frame, int W, int H, int8_t *d) {
    static uint32_t wide[320 + 4], lines[5][DET_W];
    static uint16_t from[DET_W];
    for (int x = 0; x < DET_W; x++) from[x] = x * W / DET_W;
    for (int oy = 0, next = 0; oy < DET_H; oy++) {                 // next = first line not yet smoothed sideways
      const int y = oy * H / DET_H;
      for (; next <= y + 2 && next < H; next++) {
        const uint8_t *p = frame + (size_t)next * W * 2;
        for (int x = 0; x < W; x++) wide[x + 2] = spread(p + 2 * x);
        wide[0] = wide[1] = wide[2];
        wide[W + 2] = wide[W + 3] = wide[W + 1];
        uint32_t *l = lines[next % 5];
        for (int x = 0; x < DET_W; x++) {
          const uint32_t *q = wide + from[x];
          l[x] = q[0] + q[4] + 4 * (q[1] + q[3]) + 6 * q[2];
        }
      }
      const uint32_t *l[5];
      for (int i = 0; i < 5; i++) l[i] = lines[std::min(std::max(y + i - 2, 0), H - 1) % 5];
      for (int x = 0; x < DET_W; x++) {
        const uint32_t s = l[0][x] + l[4][x], t = l[1][x] + l[3][x], u = l[2][x];   // up to twice 16 times: still fits
        const uint32_t rb = redBlue(s) + 4 * redBlue(t) + 6 * redBlue(u), g = green(s) + 4 * green(t) + 6 * green(u);
        *d++ = m_levelRB[rb >> 20];
        *d++ = m_levelG[g >> 5];
        *d++ = m_levelRB[(rb & 0xFFFF) >> 4];
      }
    }
  }

  void boxes(dl::TensorBase *score, dl::TensorBase *box, int stride, int W, int H) {
    const int8_t *s = (const int8_t *)score->data, *b = (const int8_t *)box->data;
    const int rows = score->shape[1], cols = score->shape[2];
    const float scale = ldexpf(1, score->exponent), side = ldexpf(1, box->exponent) * stride;
    const int limit = (int)floorf(logf(DET_SCORE_THR / (1 - DET_SCORE_THR)) / scale + 0.5f);
    for (int y = 0; y < rows; y++)
      for (int x = 0; x < cols; x++, s++, b += 4) {
        if (*s < limit) continue;
        const float cx = x * stride + stride / 2, cy = y * stride + stride / 2;
        m_found.push_back({{(int)((cx - b[0] * side) * W / DET_W), (int)((cy - b[1] * side) * H / DET_H),
                            (int)((cx + b[2] * side) * W / DET_W), (int)((cy + b[3] * side) * H / DET_H)},
                           1 / (1 + expf(-*s * scale))});
      }
  }
  static float iou(const Hand &a, const Hand &b) {
    const int w = std::min(a.box[2], b.box[2]) - std::max(a.box[0], b.box[0]) + 1;
    const int h = std::min(a.box[3], b.box[3]) - std::max(a.box[1], b.box[1]) + 1;
    return w > 0 && h > 0 ? (float)(w * h) / (area(a) + area(b) - w * h) : 0;
  }
  static int area(const Hand &a) { return (a.box[2] - a.box[0] + 1) * (a.box[3] - a.box[1] + 1); }

  dl::Model *m_model;
  bool m_ok = false;
  int8_t m_levelRB[512], m_levelG[512];
  std::vector<Hand> m_found, m_hands;
};

// Square around the box, black outside the frame, box-average resize, levelled to the same brightness and
// contrast as in training (finish() in train.py), quantised into the model input. frame = RGB565, high byte first (what the OV2640 driver delivers).
static void cropToInput(const uint8_t *frame, int W, int H, const int *box, int8_t *dst, int exponent) {
  int bw = box[2] - box[0], bh = box[3] - box[1];
  int side = (int)((bw > bh ? bw : bh) * CROP_SCALE);
  if (side < 16) side = 16;
  const int x0 = (box[0] + box[2]) / 2 - side / 2, y0 = (box[1] + box[3]) / 2 - side / 2;
  uint8_t *px = (uint8_t *)dst;   // the 0..255 averages first, replaced by the quantised values below
  uint32_t total = 0;
  uint64_t squares = 0;
  int at[CLS_SIZE + 1];
  for (int i = 0; i <= CLS_SIZE; i++) at[i] = i * side / CLS_SIZE;
  static int16_t from[CLS_SIZE], to[CLS_SIZE], wide[CLS_SIZE];     // columns of the frame that go into each output column
  for (int i = 0; i < CLS_SIZE; i++) {
    const int end = std::max(at[i + 1], at[i] + 1);
    wide[i] = end - at[i];
    from[i] = std::min(std::max(x0 + at[i], 0), W);
    to[i] = std::max((int)from[i], std::min(x0 + end, W));
  }

  for (int oy = 0; oy < CLS_SIZE; oy++) {
    const int sy0 = at[oy], sy1 = std::max(at[oy + 1], sy0 + 1);
    static uint32_t rb[CLS_SIZE], g[CLS_SIZE];                     // sums; rb: blue from bit 8, red from bit 19
    memset(rb, 0, sizeof rb);
    memset(g, 0, sizeof g);
    for (int y = std::max(y0 + sy0, 0); y < std::min(y0 + sy1, H); y++) {
      const uint16_t *line = (const uint16_t *)frame + (size_t)y * W;
      for (int ox = 0; ox < CLS_SIZE; ox++) {
        uint32_t a = 0, b = 0;
        for (const uint16_t *p = line + from[ox], *e = line + to[ox]; p < e; p++) {
          const uint32_t v = *p;                                   // bytes swapped: gggbbbbb rrrrrggg -> low green, blue, red, high green
          a += (v | v << 16) & 0x00F81F00;
          b += ((v & 7) << 3) + (v >> 13);
        }
        rb[ox] += a;
        g[ox] += b;
      }
    }
    uint32_t sum = 0, sq = 0, k5 = 0, k6 = 0;
    for (int ox = 0, last = 0; ox < CLS_SIZE; ox++) {
      if (wide[ox] != last) {                                      // only two widths take turns: divide when it changes
        last = wide[ox];
        const uint32_t n = (sy1 - sy0) * last;
        k5 = (255 * 65536 + 31 * n / 2) / (31 * n), k6 = (255 * 65536 + 63 * n / 2) / (63 * n);
      }
      const uint32_t c[3] = {((rb[ox] >> 19) * k5 + 32768) >> 16, (g[ox] * k6 + 32768) >> 16, ((rb[ox] >> 8 & 0x7FF) * k5 + 32768) >> 16};
      for (uint32_t v : c) {
        *px++ = v;
        sum += v;
        sq += v * v;
      }
    }
    total += sum;
    squares += sq;
  }

  const int count = CLS_SIZE * CLS_SIZE * 3;
  const double mean = (double)total / count;
  double sd = sqrt((double)squares / count - mean * mean);
  if (!(sd > 0.06 * 255)) sd = 0.06 * 255;
  int8_t level[256];
  for (int v = 0; v < 256; v++) {
    double x = (v - mean) / sd * 0.5;            // training: (v - mean) / sd * 0.25 + 0.5, then to -1..1
    x = x < -1 ? -1 : x > 1 ? 1 : x;
    const double s = floor(ldexp(x, -exponent) + 0.5);
    level[v] = (int8_t)(s < -128 ? -128 : s > 127 ? 127 : s);
  }
  px = (uint8_t *)dst;
  for (int i = 0; i < count; i++) dst[i] = level[px[i]];
}

// Both layers are score[c] = dot(W[c], f) + B[c]; they differ in how W and B were trained and in how
// an unsure result is rejected. Returns the class; *conf = probability (CNN) or score (SVM).
static int decide(DecisionLayer layer, const float *f, float *conf) {
  const float *W = layer == DECISION_SVM ? SVM_W : CNN_W;
  const float *B = layer == DECISION_SVM ? SVM_B : CNN_B;
  float s[NUM_CLASSES];
  int best = 0;
  for (int c = 0; c < NUM_CLASSES; c++) {
    s[c] = B[c];
    for (int i = 0; i < NUM_FEATURES; i++) s[c] += W[c * NUM_FEATURES + i] * f[i];
    if (s[c] > s[best]) best = c;
  }
  if (layer == DECISION_SVM) {
    *conf = s[best];
    return s[best] < SVM_MIN_SCORE ? CLASS_NONE : best;
  }
  float sum = 0;
  for (int c = 0; c < NUM_CLASSES; c++) sum += expf(s[c] - s[best]);
  *conf = 1.0f / sum;
  return *conf < CNN_MIN_PROB ? CLASS_NONE : best;
}

class GestureCNN {
public:
  bool load(const uint8_t *espdl) {
    m_model = new FastModel(espdl, CLS_INTERNAL);
    m_in = m_model->get_input();
    m_out = m_model->get_output();
    return m_in && m_out && m_in->dtype == dl::DATA_TYPE_INT8 && m_out->dtype == dl::DATA_TYPE_INT8 &&
           m_in->size == CLS_SIZE * CLS_SIZE * 3 && m_out->size == NUM_FEATURES;
  }
  // Runs the input/output pair stored in the model: proves the board computes what the PC computed.
  bool selfTest() { return m_model->test() == ESP_OK; }
  void run(const uint8_t *frame, int W, int H, const int *box, float *features) {
    cropToInput(frame, W, H, box, (int8_t *)m_in->data, m_in->exponent);
    m_model->run(dl::RUNTIME_MODE_MULTI_CORE);
    const float scale = ldexpf(1.0f, m_out->exponent);
    for (int i = 0; i < NUM_FEATURES; i++) features[i] = ((int8_t *)m_out->data)[i] * scale;
  }

private:
  dl::Model *m_model = nullptr;
  dl::TensorBase *m_in = nullptr, *m_out = nullptr;
};

// One frame, from picture to answer
struct Reading {
  bool hand, held;            // held: no hand found, the box of the frame before was used
  int box[4];
  float score;                // of the detector
  int cls[2];                 // by DecisionLayer
  float conf[2];
  uint32_t msDetect, msCnn;   // finding the hands; the CNN on all boxes that were looked at
};

class GestureReader {
public:
  GestureReader(HandDetector &detector, GestureCNN &cnn, uint32_t budget = FRAME_BUDGET)
      : m_detector(detector), m_cnn(cnn), m_budget(budget) {}
  // The detector's best box is often not the hand that shows the gesture (a face, half a hand): if the deciding layer
  // sees nothing in it, the next ones get a chance.
  Reading read(const uint8_t *frame, int W, int H, DecisionLayer layer) {
    Reading first = {}, r = {};
    const uint32_t start = millis();
    auto &hands = m_detector.detect(frame, W, H);
    first.msDetect = millis() - start;
    first.cls[0] = first.cls[1] = CLASS_NONE;
    if (hands.empty()) {
      if (m_missed++ >= HOLD_FRAMES) return first;
      first.hand = first.held = true;
      look(frame, W, H, m_box, first);
      return first;
    }
    int n = 0;
    for (auto &h : hands) {
      if (n == MAX_HANDS || (n && millis() - start + first.msCnn / n > m_budget)) break;
      r = first;
      r.hand = true;
      r.score = h.score;
      look(frame, W, H, h.box, r);
      first.msCnn = r.msCnn;
      if (n++ == 0) first = r;
      if (r.cls[layer] != CLASS_NONE) break;
    }
    if (r.cls[layer] == CLASS_NONE) {         // nothing in any of them: report the best box
      r = first;
    }
    memcpy(m_box, r.box, sizeof m_box);
    m_missed = 0;
    return r;
  }
  void forget() { m_missed = HOLD_FRAMES; }   // the next frame has nothing to do with the last one

private:
  void look(const uint8_t *frame, int W, int H, const int *box, Reading &r) {
    float f[NUM_FEATURES];
    memcpy(r.box, box, sizeof r.box);
    const uint32_t t = millis();
    m_cnn.run(frame, W, H, box, f);
    for (int k = 0; k < 2; k++) r.cls[k] = decide((DecisionLayer)k, f, &r.conf[k]);
    r.msCnn += millis() - t;
  }

  HandDetector &m_detector;
  GestureCNN &m_cnn;
  uint32_t m_budget;
  int m_box[4] = {}, m_missed = HOLD_FRAMES;
};

// Reports a gesture once, when enough of the last frames show it, and again only after it was gone
class GestureVote {
public:
  GestureVote() { for (int &c : m_last) c = CLASS_NONE; }
  // Returns the class to report now, or CLASS_NONE
  int add(int cls) {
    m_last[m_at++ % VOTES] = cls;
    int count[NUM_CLASSES] = {}, best = -1, gestures = 0;
    for (int c : m_last) count[c]++;
    for (int c = 0; c < NUM_CLASSES; c++) {
      if (c == CLASS_NONE) continue;
      gestures += count[c];
      if (best < 0 || count[c] > count[best]) best = c;
    }
    if (count[best] >= VOTES_NEEDED && cls == best && best != m_sent && 2 * count[best] > gestures) return m_sent = best;
    if (count[CLASS_NONE] >= VOTES_NEEDED) m_sent = CLASS_NONE;
    return CLASS_NONE;
  }

private:
  int m_last[VOTES], m_sent = CLASS_NONE;
  unsigned m_at = 0;
};
