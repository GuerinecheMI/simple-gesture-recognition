// hand detect -> square crop -> CNN features -> decision layer (CNN or SVM) -> unsure which one: second look
// tools/pipeline.py is the PC copy of this file: keep the constants in step.
#pragma once
#include <espdlx.h>
#include <math.h>
#include <string.h>

#include "dl_detect_espdet_postprocessor.hpp"
#include "decision_weights.h"

#define DET_SCORE_THR 0.06f   // lower = finds more hands, more false boxes; the CNN sorts those out
#define CROP_SCALE    1.80f   // crop side = longest box side x this (same as training)
#define CNN_MIN_PROB  0.0f    // CNN layer: below this -> "none" (0 = the "none" score alone decides)
#define SVM_MIN_SCORE -9.0f   // SVM layer: best score below this -> "none" (the "none" score alone decides)
#define CLS_SIZE      96
#define MAX_HANDS     3       // boxes looked at per frame, best first, until one shows a gesture
#define HOLD_FRAMES   1       // frames without a hand in which the last box is used once more
#define LOOK_BELOW_CNN 2.0f   // second look when like / left / right win by less than this (score) ...
#define LOOK_BELOW_SVM 0.6f   // ... over the next of the three
#define VOTES         5       // a gesture is reported when it has VOTES_NEEDED of the last VOTES frames
#define VOTES_NEEDED  3

enum DecisionLayer { DECISION_CNN, DECISION_SVM };

// Espressif's hand detector (esp-dl models/hand_detect, MIT), set up as in its hand_detect.cpp
class HandDetector : public dl::detect::DetectImpl {
public:
  explicit HandDetector(const uint8_t *espdl) {
    m_model = new dl::Model((const char *)espdl);
    m_model->minimize();
    m_image_preprocessor = new dl::image::ImagePreprocessor(m_model, {0, 0, 0}, {255, 255, 255});
    m_image_preprocessor->enable_letterbox({114, 114, 114});
    m_postprocessor = new dl::detect::ESPDetPostProcessor(
        m_model, m_image_preprocessor, DET_SCORE_THR, 0.5f, 10, {{8, 8, 4, 4}, {16, 16, 8, 8}, {32, 32, 16, 16}});
  }
  // frame = RGB565, high byte first. Widened here with the high bits repeated: esp-dl's own conversion fills
  // zeros, which darkens the picture and loses hands. Smoothed as well (1 4 6 4 1 both ways): the detector picks single
  // pixels, so with the noise of a small camera it hardly finds a hand otherwise.
  // Best hand first; empty if none, or if hasMemory() is false.
  std::list<dl::detect::result_t> &detect(const uint8_t *frame, int W, int H) {
    static std::list<dl::detect::result_t> none;
    if (m_size != W * H) {
      heap_caps_free(m_rgb);
      heap_caps_free(m_lines);
      m_rgb = (uint8_t *)heap_caps_aligned_alloc(16, W * H * 3, MALLOC_CAP_SPIRAM);
      m_lines = (uint16_t *)heap_caps_malloc(5 * W * 3 * sizeof(uint16_t), MALLOC_CAP_DEFAULT);
      m_size = m_rgb && m_lines ? W * H : 0;
    }
    if (!m_size) return none;
    const int N = W * 3;
    for (int y = -2, next = 0; y < H; y++) {       // next = first line not yet smoothed sideways
      for (; next <= y + 2 && next < H; next++) smoothLine(frame + (size_t)next * W * 2, W, m_lines + (next % 5) * N);
      if (y < 0) continue;
      const uint16_t *l[5];
      for (int i = 0; i < 5; i++) l[i] = m_lines + (std::min(std::max(y + i - 2, 0), H - 1) % 5) * N;
      uint8_t *d = m_rgb + (size_t)y * N;
      for (int i = 0; i < N; i++) d[i] = (l[0][i] + 4 * l[1][i] + 6 * l[2][i] + 4 * l[3][i] + l[4][i] + 128) >> 8;
    }
    dl::image::img_t img = {};
    img.data = m_rgb;
    img.width = W;
    img.height = H;
    img.pix_type = dl::image::DL_IMAGE_PIX_TYPE_RGB888;
    return run(img);
  }
  bool hasMemory() const { return m_size; }   // valid after detect()

private:
  // One line widened to 8 bits and smoothed sideways, times 16; the edge pixels are repeated
  static void smoothLine(const uint8_t *p, int W, uint16_t *d) {
    uint8_t w[5][3];
    auto wide = [&](int x, uint8_t *o) {
      const uint8_t *q = p + 2 * std::min(std::max(x, 0), W - 1);
      const uint16_t v = ((uint16_t)q[0] << 8) | q[1];
      const uint8_t r = v >> 11, g = (v >> 5) & 0x3F, b = v & 0x1F;
      o[0] = (r << 3) | (r >> 2), o[1] = (g << 2) | (g >> 4), o[2] = (b << 3) | (b >> 2);
    };
    for (int i = 0; i < 4; i++) wide(i - 2, w[i]);
    for (int x = 0; x < W; x++) {
      wide(x + 2, w[(x + 4) % 5]);
      const uint8_t *a = w[x % 5], *b = w[(x + 1) % 5], *c = w[(x + 2) % 5], *e = w[(x + 3) % 5], *f = w[(x + 4) % 5];
      for (int k = 0; k < 3; k++) *d++ = a[k] + 4 * b[k] + 6 * c[k] + 4 * e[k] + f[k];
    }
  }
  uint8_t *m_rgb = nullptr;
  uint16_t *m_lines = nullptr;
  int m_size = 0;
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

  for (int oy = 0; oy < CLS_SIZE; oy++) {
    int sy0 = oy * side / CLS_SIZE, sy1 = (oy + 1) * side / CLS_SIZE;
    if (sy1 <= sy0) sy1 = sy0 + 1;
    for (int ox = 0; ox < CLS_SIZE; ox++) {
      int sx0 = ox * side / CLS_SIZE, sx1 = (ox + 1) * side / CLS_SIZE;
      if (sx1 <= sx0) sx1 = sx0 + 1;
      uint32_t sum[3] = {0, 0, 0};
      for (int y = y0 + sy0; y < y0 + sy1; y++) {
        if (y < 0 || y >= H) continue;
        for (int x = x0 + sx0; x < x0 + sx1; x++) {
          if (x < 0 || x >= W) continue;
          const uint8_t *p = frame + ((size_t)y * W + x) * 2;
          uint16_t v = ((uint16_t)p[0] << 8) | p[1];
          uint8_t r = v >> 11, g = (v >> 5) & 0x3F, b = v & 0x1F;
          sum[0] += (r << 3) | (r >> 2);
          sum[1] += (g << 2) | (g >> 4);
          sum[2] += (b << 3) | (b >> 2);
        }
      }
      const uint32_t n = (sy1 - sy0) * (sx1 - sx0);
      for (int c = 0; c < 3; c++) {
        const uint32_t v = (2 * sum[c] + n) / (2 * n);
        *px++ = v;
        total += v;
        squares += v * v;
      }
    }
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
// an unsure result is rejected. Returns the class; *conf = probability (CNN) or score (SVM);
// *lead = how far the winner is ahead of the best other class of the second look (like, left, right).
static int decide(DecisionLayer layer, const float *f, float *conf, float *lead) {
  const float *W = layer == DECISION_SVM ? SVM_W : CNN_W;
  const float *B = layer == DECISION_SVM ? SVM_B : CNN_B;
  float s[NUM_CLASSES];
  int best = 0;
  for (int c = 0; c < NUM_CLASSES; c++) {
    s[c] = B[c];
    for (int i = 0; i < NUM_FEATURES; i++) s[c] += W[c * NUM_FEATURES + i] * f[i];
    if (s[c] > s[best]) best = c;
  }
  *lead = INFINITY;
  for (int c : LOOK_CLASSES) if (c != best) *lead = std::min(*lead, s[best] - s[c]);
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
    m_model = new dl::Model((const char *)espdl);
    m_in = m_model->get_input();
    m_out = m_model->get_output();
    return m_in && m_out && m_in->dtype == dl::DATA_TYPE_INT8 && m_out->dtype == dl::DATA_TYPE_INT8 &&
           m_in->size == CLS_SIZE * CLS_SIZE * 3 && m_out->size == NUM_FEATURES;
  }
  // Runs the input/output pair stored in the model: proves the board computes what the PC computed.
  bool selfTest() { return m_model->test() == ESP_OK; }
  void run(const uint8_t *frame, int W, int H, const int *box, float *features) {
    cropToInput(frame, W, H, box, (int8_t *)m_in->data, m_in->exponent);
    m_model->run();
    const float scale = ldexpf(1.0f, m_out->exponent);
    for (int i = 0; i < NUM_FEATURES; i++) features[i] = ((int8_t *)m_out->data)[i] * scale;
  }

private:
  dl::Model *m_model = nullptr;
  dl::TensorBase *m_in = nullptr, *m_out = nullptr;
};

// Our CNN is good at telling whether there is a gesture. When it can hardly tell like, indexleft and indexright apart,
// Espressif's gesture network (esp-dl models/hand_gesture_recognition, MIT) looks at the hand as well, and a layer
// trained on our photos picks one of the three. It never adds or removes a gesture.
#define LOOK_SIZE   128
#define LOOK_MARGIN 1.1     // crop size relative to the hand box
#define LOOK_CELLS  4       // the network's last picture-shaped output: 4x4 cells ...
#define LOOK_DEPTH  1280    // ... of 1280 numbers, averaged over each quarter of the crop

class SecondLook {
public:
  bool load(const uint8_t *espdl) {
    m_model = new dl::Model((const char *)espdl);
    dl::TensorBase *in = m_model->get_input();
    if (!in || in->dtype != dl::DATA_TYPE_INT8 || in->size != LOOK_SIZE * LOOK_SIZE * 3) return false;
    m_in = new dl::TensorBase({1, LOOK_SIZE, LOOK_SIZE, 3}, nullptr, in->exponent, dl::DATA_TYPE_INT8, true, MALLOC_CAP_SPIRAM);
    m_out = new dl::TensorBase({1, LOOK_CELLS, LOOK_CELLS, LOOK_DEPTH}, nullptr, LOOK_EXPONENT, dl::DATA_TYPE_INT8, true, MALLOC_CAP_SPIRAM);
    if (!m_in->data || !m_out->data) return false;
    m_inputs[m_model->get_inputs().begin()->first] = m_in;
    static const double mean[3] = {123.675, 116.28, 103.53}, std[3] = {58.395, 57.12, 57.375};
    for (int c = 0; c < 3; c++)
      for (int v = 0; v < 256; v++) {
        const double q = floor(ldexp((v - mean[c]) / std[c], -in->exponent) + 0.5);
        m_level[c][v] = (int8_t)(q < -128 ? -128 : q > 127 ? 127 : q);
      }
    return true;
  }
  static bool wants(DecisionLayer layer, int cls, float lead) {
    for (int c : LOOK_CLASSES) if (c == cls) return lead < (layer == DECISION_SVM ? LOOK_BELOW_SVM : LOOK_BELOW_CNN);
    return false;
  }
  // Returns one of LOOK_CLASSES. frame and box as for GestureCNN::run().
  int run(const uint8_t *frame, int W, int H, const int *box) {
    crop(frame, W, H, box);
    m_model->run(m_inputs, dl::RUNTIME_MODE_SINGLE_CORE, {{LOOK_OUTPUT, m_out}});
    average();
    int best = 0;
    for (int c = 0; c < LOOK_NUM_CLASSES; c++) {
      m_score[c] = LOOK_B[c];
      for (int i = 0; i < 4 * LOOK_DEPTH; i++) m_score[c] += LOOK_W[c * 4 * LOOK_DEPTH + i] * m_quarter[i];
      if (m_score[c] > m_score[best]) best = c;
    }
    return LOOK_CLASSES[best];
  }
  const int8_t *input() const { return (const int8_t *)m_in->data; }
  const int8_t *features() const { return m_quarter; }
  const float *scores() const { return m_score; }

private:
  // The box itself, not a square: stretched to 128x128, nearest pixel, black outside the frame
  void crop(const uint8_t *frame, int W, int H, const int *box) {
    const double w = (box[2] - box[0]) * LOOK_MARGIN, h = (box[3] - box[1]) * LOOK_MARGIN;
    const int x0 = (int)rint((box[0] + box[2]) / 2.0 - w / 2), y0 = (int)rint((box[1] + box[3]) / 2.0 - h / 2);
    const int cw = std::max((int)rint(w), 1), ch = std::max((int)rint(h), 1);
    int8_t *d = (int8_t *)m_in->data;
    for (int oy = 0; oy < LOOK_SIZE; oy++) {
      const int y = y0 + (int)(oy * (ch / (double)LOOK_SIZE));
      for (int ox = 0; ox < LOOK_SIZE; ox++) {
        const int x = x0 + (int)(ox * (cw / (double)LOOK_SIZE));
        uint8_t r = 0, g = 0, b = 0;
        if (x >= 0 && x < W && y >= 0 && y < H) {
          const uint8_t *p = frame + ((size_t)y * W + x) * 2;
          const uint16_t v = ((uint16_t)p[0] << 8) | p[1];
          r = v >> 11, g = (v >> 5) & 0x3F, b = v & 0x1F;
          r = (r << 3) | (r >> 2), g = (g << 2) | (g >> 4), b = (b << 3) | (b >> 2);
        }
        *d++ = m_level[0][r];
        *d++ = m_level[1][g];
        *d++ = m_level[2][b];
      }
    }
  }
  void average() {
    const int8_t *f = (const int8_t *)m_out->data;
    const int half = LOOK_CELLS / 2;
    for (int q = 0; q < 4; q++)
      for (int c = 0; c < LOOK_DEPTH; c++) {
        int sum = 0;
        for (int y = 0; y < half; y++)
          for (int x = 0; x < half; x++) sum += f[(((q / 2) * half + y) * LOOK_CELLS + (q % 2) * half + x) * LOOK_DEPTH + c];
        m_quarter[q * LOOK_DEPTH + c] = (int8_t)rint(sum / (double)(half * half));   // half to even, as in Python
      }
  }

  dl::Model *m_model = nullptr;
  dl::TensorBase *m_in = nullptr, *m_out = nullptr;
  std::map<std::string, dl::TensorBase *> m_inputs;
  int8_t m_level[3][256];
  int8_t m_quarter[4 * LOOK_DEPTH];
  float m_score[LOOK_NUM_CLASSES];
};

// One frame, from picture to answer
struct Reading {
  bool hand, held;            // held: no hand found, the box of the frame before was used
  int box[4];
  float score;                // of the detector
  int cls[2];                 // by DecisionLayer
  float conf[2];
  uint32_t msDetect, msCnn, msLook;
};

class GestureReader {
public:
  GestureReader(HandDetector &detector, GestureCNN &cnn, SecondLook &look) : m_detector(detector), m_cnn(cnn), m_look(look) {}
  // The detector's best box is often not the hand that shows the gesture (a face, half a hand): if the deciding layer
  // sees nothing in it, the next ones get a chance.
  Reading read(const uint8_t *frame, int W, int H, DecisionLayer layer) {
    Reading first = {}, r = {};
    uint32_t t = millis();
    auto &hands = m_detector.detect(frame, W, H);
    first.msDetect = millis() - t;
    first.cls[0] = first.cls[1] = CLASS_NONE;
    if (hands.empty()) {
      if (m_missed++ >= HOLD_FRAMES) return first;
      first.hand = first.held = true;
      look(frame, W, H, m_box, first);
      return first;
    }
    int n = 0;
    for (auto &h : hands) {
      if (n == MAX_HANDS) break;
      r = first;
      r.hand = true;
      r.score = h.score;
      look(frame, W, H, h.box.data(), r);
      first.msCnn = r.msCnn, first.msLook = r.msLook;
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
    float f[NUM_FEATURES], lead[2];
    memcpy(r.box, box, sizeof r.box);
    uint32_t t = millis();
    m_cnn.run(frame, W, H, box, f);
    bool again[2];
    for (int k = 0; k < 2; k++) {
      r.cls[k] = decide((DecisionLayer)k, f, &r.conf[k], &lead[k]);
      again[k] = SecondLook::wants((DecisionLayer)k, r.cls[k], lead[k]);
    }
    r.msCnn += millis() - t;
    if (!again[0] && !again[1]) return;
    t = millis();
    const int picked = m_look.run(frame, W, H, box);
    for (int k = 0; k < 2; k++) if (again[k]) r.cls[k] = picked;
    r.msLook += millis() - t;
  }

  HandDetector &m_detector;
  GestureCNN &m_cnn;
  SecondLook &m_look;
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
