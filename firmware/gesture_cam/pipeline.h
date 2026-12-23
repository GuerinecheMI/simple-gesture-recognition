// hand detect -> square crop -> CNN features -> decision layer (CNN or SVM)
// tools/pipeline.py is the PC copy of this file: keep the constants in step.
#pragma once
#include <espdlx.h>
#include <math.h>
#include <string.h>

#include "dl_detect_espdet_postprocessor.hpp"
#include "decision_weights.h"

#define DET_SCORE_THR 0.15f   // lower = finds more hands, more false boxes
#define CROP_SCALE    1.40f   // crop side = longest box side x this (same as training)
#define CNN_MIN_PROB  0.0f    // CNN layer: below this -> "none" (0 = the "none" score alone decides)
#define SVM_MIN_SCORE -9.0f   // SVM layer: best score below this -> "none" (the "none" score alone decides)
#define CLS_SIZE      96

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
  // zeros, which darkens the picture and loses hands. Best hand first; empty if none, or if hasMemory() is false.
  std::list<dl::detect::result_t> &detect(const uint8_t *frame, int W, int H) {
    static std::list<dl::detect::result_t> none;
    if (m_size != W * H) {
      heap_caps_free(m_rgb);
      m_rgb = (uint8_t *)heap_caps_aligned_alloc(16, W * H * 3, MALLOC_CAP_SPIRAM);
      m_size = m_rgb ? W * H : 0;
    }
    if (!m_rgb) return none;
    uint8_t *d = m_rgb;
    for (int i = 0; i < W * H; i++, frame += 2) {
      uint16_t v = ((uint16_t)frame[0] << 8) | frame[1];
      uint8_t r = v >> 11, g = (v >> 5) & 0x3F, b = v & 0x1F;
      *d++ = (r << 3) | (r >> 2);
      *d++ = (g << 2) | (g >> 4);
      *d++ = (b << 3) | (b >> 2);
    }
    dl::image::img_t img = {};
    img.data = m_rgb;
    img.width = W;
    img.height = H;
    img.pix_type = dl::image::DL_IMAGE_PIX_TYPE_RGB888;
    return run(img);
  }
  bool hasMemory() const { return m_rgb; }   // valid after detect()

private:
  uint8_t *m_rgb = nullptr;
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
