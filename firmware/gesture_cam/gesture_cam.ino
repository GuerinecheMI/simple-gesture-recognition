/*
  gesture_cam - hand gesture recognition on an ESP32-S3 with an OV2640 camera

  camera 320x240 -> hand detector -> crop -> CNN -> CNN or SVM decision -> second look (like / left / right)
                 -> debounced gesture

  Serial, 115200 baud:
    FRAME  one line per frame, both decision layers side by side
    GESTURE <name>   once, when a gesture has been stable for STABLE_FRAMES
  Send 'c' or 's' to switch the deciding layer to CNN or SVM.

  Board: ESP32S3 Dev Module, PSRAM "OPI PSRAM", Partition "Custom" (partitions.csv
  in this folder), Flash 8 MB. Library: espdlx.
*/
#include <Arduino.h>
#include "esp_camera.h"

#include "pipeline.h"
#include "model_gesture_cnn.h"
#include "model_hand_detect.h"
#include "model_second_look.h"

DecisionLayer decisionLayer = DECISION_CNN;   // starting layer

#define STABLE_FRAMES 3
#define HMIRROR       0      // set to 1 if indexleft / indexright come out swapped
#define VFLIP         0      // set to 1 if the camera is mounted upside down
#define PRINT_FRAMES  1

// Send each gesture name to another device over Serial2
#define USE_SERIAL2   0
#define SERIAL2_BAUD  115200
#define SERIAL2_RX    -1
#define SERIAL2_TX    -1

// Everything is printed on both connectors: UART port (Serial0) and the S3's native USB port.
#if ARDUINO_USB_MODE && ARDUINO_USB_CDC_ON_BOOT
#define usbPort HWCDCSerial
#else
HWCDC usbPort;
#endif
class BothPorts : public Print {
public:
  void begin(unsigned long baud) {
    Serial0.begin(baud);
    usbPort.begin(baud);
    usbPort.setTxTimeoutMs(0);   // never wait for a USB port nobody is reading
  }
  size_t write(uint8_t c) override { return write(&c, 1); }
  size_t write(const uint8_t *b, size_t n) override {
    if (usbPort) usbPort.write(b, n);
    return Serial0.write(b, n);
  }
  int read() { return usbPort.available() ? usbPort.read() : Serial0.read(); }   // -1 = nothing waiting
} out;

HandDetector *detector = nullptr;
GestureCNN cnn;
SecondLook *look = nullptr;
bool ready = false;

static bool initCamera() {
  camera_config_t c = {};
  c.ledc_channel = LEDC_CHANNEL_0;
  c.ledc_timer = LEDC_TIMER_0;
  // pins carried over from the earlier sketches for this board
  c.pin_d0 = 11; c.pin_d1 = 9;  c.pin_d2 = 8;  c.pin_d3 = 10;
  c.pin_d4 = 12; c.pin_d5 = 18; c.pin_d6 = 17; c.pin_d7 = 16;
  c.pin_xclk = 15; c.pin_pclk = 13; c.pin_vsync = 6; c.pin_href = 7;
  c.pin_sccb_sda = 4; c.pin_sccb_scl = 5;
  c.pin_pwdn = -1; c.pin_reset = -1;
  c.xclk_freq_hz = 10000000;
  c.pixel_format = PIXFORMAT_RGB565;
  c.frame_size = FRAMESIZE_QVGA;
  c.fb_count = 2;
  c.fb_location = CAMERA_FB_IN_PSRAM;
  c.grab_mode = CAMERA_GRAB_LATEST;
  esp_err_t err = esp_camera_init(&c);
  if (err != ESP_OK) {
    out.printf("ERR camera init 0x%x\n", (unsigned)err);
    return false;
  }
  sensor_t *s = esp_camera_sensor_get();
  s->set_hmirror(s, HMIRROR);
  s->set_vflip(s, VFLIP);
  return true;
}

void setup() {
  out.begin(115200);
  delay(1500);
#if USE_SERIAL2
  Serial2.begin(SERIAL2_BAUD, SERIAL_8N1, SERIAL2_RX, SERIAL2_TX);
#endif
  if (!psramFound()) { out.println("ERR no PSRAM: set Tools > PSRAM > OPI PSRAM"); return; }
  if (!cnn.load(gesture_cnn_espdl)) { out.println("ERR gesture model does not match decision_weights.h"); return; }
  out.println(cnn.selfTest() ? "SELFTEST PASS" : "SELFTEST FAIL");
  detector = new HandDetector(hand_detect_espdl);
  look = new SecondLook;
  if (!look->load(second_look_espdl)) { out.println("ERR second look: wrong model or not enough PSRAM"); return; }
  if (!initCamera()) return;
  ready = true;
  out.printf("READY, free PSRAM %u\n", (unsigned)ESP.getFreePsram());
}

void loop() {
  if (!ready) { delay(1000); return; }
  for (int ch; (ch = out.read()) >= 0;) {
    if (ch != 'c' && ch != 's') continue;
    decisionLayer = ch == 's' ? DECISION_SVM : DECISION_CNN;
    out.printf("DECISION %s\n", ch == 's' ? "SVM" : "CNN");
  }

  camera_fb_t *fb = esp_camera_fb_get();
  if (!fb) { out.println("ERR no frame"); delay(100); return; }

  uint32_t t0 = millis();
  auto &hands = detector->detect(fb->buf, fb->width, fb->height);   // best hand first
  uint32_t tDet = millis() - t0;
  if (!detector->hasMemory()) out.println("ERR not enough PSRAM for the hand detector");

  int cls = CLASS_NONE;
  if (!hands.empty()) {
    float f[NUM_FEATURES], pCnn, sSvm;
    t0 = millis();
    cnn.run(fb->buf, fb->width, fb->height, hands.front().box.data(), f);
    uint32_t tCnn = millis() - t0;
    int byCnn = decide(DECISION_CNN, f, &pCnn), bySvm = decide(DECISION_SVM, f, &sSvm);
    t0 = millis();
    if (SecondLook::wants(byCnn) || SecondLook::wants(bySvm)) {
      int picked = look->run(fb->buf, fb->width, fb->height, hands.front().box.data());
      if (SecondLook::wants(byCnn)) byCnn = picked;
      if (SecondLook::wants(bySvm)) bySvm = picked;
    }
    uint32_t tLook = millis() - t0;
    cls = decisionLayer == DECISION_SVM ? bySvm : byCnn;
#if PRINT_FRAMES
    const auto &b = hands.front().box;
    out.printf("FRAME hand %.2f [%d %d %d %d] | cnn %s %.2f | svm %s %+.2f | %u+%u+%u ms\n", hands.front().score,
                  b[0], b[1], b[2], b[3], LABELS[byCnn], pCnn, LABELS[bySvm], sSvm, (unsigned)tDet, (unsigned)tCnn, (unsigned)tLook);
#endif
  }
  esp_camera_fb_return(fb);

  static int last = CLASS_NONE, stable = 0, sent = CLASS_NONE;
  stable = cls == last ? stable + 1 : 1;
  last = cls;
  if (stable >= STABLE_FRAMES && cls != sent) {
    sent = cls;
    if (cls != CLASS_NONE) {
      out.printf("GESTURE %s\n", LABELS[cls]);
#if USE_SERIAL2
      Serial2.println(LABELS[cls]);
#endif
    }
  }
}
