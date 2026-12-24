/*
  gesture_cam - hand gesture recognition on an ESP32-S3 with an OV2640 camera

  camera 320x240 -> hand detector -> crop -> CNN -> CNN or SVM decision -> second look (like / left / right)
                 -> debounced gesture          (live.h runs this on both cores)

  Serial, 115200 baud:
    FRAME  one line per frame, both decision layers side by side
    GESTURE <name>   once, when a gesture has been stable for STABLE_FRAMES; then REACTION, the time since the first
                     frame that showed it
    SPEED  every 5 seconds: the measured speed of the camera, the answers and each stage
  Send 'c' or 's' to switch the deciding layer to CNN or SVM.

  Board: ESP32S3 Dev Module, PSRAM "OPI PSRAM", Partition "Custom" (partitions.csv
  in this folder), Flash 8 MB. Library: espdlx.
*/
#include <Arduino.h>
#include "esp_camera.h"

#include "live.h"
#include "model_gesture_cnn.h"
#include "model_hand_detect.h"
#include "model_second_look.h"

DecisionLayer decisionLayer = DECISION_CNN;   // starting layer

#define LIVE_MODE     TWO_CORES // or ONE_CORE (version 1.0), or REALTIME (more answers, but more wrong ones); see live.h
#define STABLE_FRAMES 3
#define STABLE_MS     (LIVE_MODE == REALTIME ? 200 : 0)     // frames follow each other faster there, so a minimum time too
#define CAMERA_HZ     10000000  // camera clock. 20000000 doubles its frame rate, if the wiring to it is short and clean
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
    Serial0.setTxBufferSize(2048);   // or printing would hold up the next frame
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

class CameraSource : public FrameSource {
public:
  bool take(Frame *f) override {
    camera_fb_t *fb = esp_camera_fb_get();
    if (!fb) return false;
    f->px = fb->buf;
    f->w = fb->width;
    f->h = fb->height;
    f->ms = fb->timestamp.tv_sec * 1000 + fb->timestamp.tv_usec / 1000;    // same clock as millis()
    f->owner = fb;
    return true;
  }
  void give(const Frame &f) override { esp_camera_fb_return((camera_fb_t *)f.owner); }
  uint32_t now() override { return millis(); }
} camera;

HandDetector *detector = nullptr;
GestureCNN cnn;
SecondLook *look = nullptr;
Live *live = nullptr;
float cameraFps = 0;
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
  c.xclk_freq_hz = CAMERA_HZ;
  c.pixel_format = PIXFORMAT_RGB565;
  c.frame_size = FRAMESIZE_QVGA;
  c.fb_count = 4;     // live.h holds up to 3 while the camera fills the next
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
  Frame f;
  uint32_t t0 = 0;
  for (int i = 0; i < 15; i++) {      // the first ones settle light and colour, then 10 are timed
    if (!camera.take(&f)) { out.println("ERR no frame"); return; }
    if (i == 4) t0 = f.ms;
    camera.give(f);
  }
  cameraFps = f.ms > t0 ? 10000.0f / (f.ms - t0) : 0;
  live = new Live(LIVE_MODE, camera, *detector, cnn, *look);
  if (!live->start()) { out.println("ERR not enough memory for the second core"); return; }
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

  Answer a;
  if (!live->next(&a)) { out.println("ERR no frame"); delay(100); return; }
  if (!detector->hasMemory() && live->detections()) out.println("ERR not enough PSRAM for the hand detector");

#if PRINT_FRAMES
  if (a.hand.found) {
    const int *b = a.hand.box;
    out.printf("FRAME hand %.2f [%d %d %d %d] | cnn %s %.2f | svm %s %+.2f | %u+%u+%u ms\n", a.hand.score,
               b[0], b[1], b[2], b[3], LABELS[a.cls[0]], a.conf[0], LABELS[a.cls[1]], a.conf[1],
               (unsigned)a.hand.took, (unsigned)a.tCnn, (unsigned)a.tLook);
  }
#endif

  static Steady steady(STABLE_FRAMES, STABLE_MS);
  uint32_t since;
  const int cls = a.cls[decisionLayer];
  if (steady.update(cls, a.ms, &since)) {
    out.printf("GESTURE %s\nREACTION %u ms\n", LABELS[cls], (unsigned)(millis() - since));
#if USE_SERIAL2
    Serial2.println(LABELS[cls]);
#endif
  }

  static uint32_t start = millis(), answers = 0, found = 0, detected = 0, tDet = 0, tCnn = 0, tLook = 0, looks = 0;
  answers++;
  if (a.hand.found) { found++; tDet += a.hand.took; tCnn += a.tCnn; }
  if (a.tLook) { looks++; tLook += a.tLook; }
  const uint32_t ms = millis() - start;
  if (ms < 5000) return;
  out.printf("SPEED camera %.1f fps | %.1f answers/s | hand detector %.1f/s", cameraFps, answers * 1000.0f / ms,
             (live->detections() - detected) * 1000.0f / ms);
  if (found) out.printf(", %u ms | cnn %u ms", (unsigned)(tDet / found), (unsigned)(tCnn / found));
  if (looks) out.printf(" | second look %u ms, %u times", (unsigned)(tLook / looks), (unsigned)looks);
  out.println();
  detected = live->detections();
  start = millis();
  answers = found = tDet = tCnn = tLook = looks = 0;
}
