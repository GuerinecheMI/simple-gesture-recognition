/*
  gesture_cam - hand gesture recognition on an ESP32-S3 with an OV2640 camera

  camera 320x240 -> hand detector -> crop -> CNN -> CNN or SVM decision
                 -> 3 of 5 frames agree -> gesture

  Serial, 115200 baud:
    FRAME  one line per frame, both decision layers side by side
    SPEED  frames per second and the slowest frame, every 5 seconds
    GESTURE <name>   once, when 3 of the last 5 frames show it
  Send 'c' or 's' to switch the deciding layer to CNN or SVM.

  Board: ESP32S3 Dev Module, PSRAM "OPI PSRAM", Partition "Custom" (partitions.csv
  in this folder), Flash 8 MB. Library: espdlx.
*/
#include <Arduino.h>
#include "esp_camera.h"

#include "pipeline.h"
#include "model_gesture_cnn.h"
#include "model_hand_detect.h"

DecisionLayer decisionLayer = DECISION_CNN;   // starting layer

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
    Serial0.setTxBufferSize(2048);   // otherwise every line holds up the picture for 10 ms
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
GestureReader *reader = nullptr;
GestureVote vote;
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
  c.fb_count = 3;            // one for the app, one waiting, one being filled: with 2 the camera has to pause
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
  detector = new HandDetector(hand_detect_espdl);      // first: it needs the largest piece of fast memory
  if (!detector->ok()) { out.println("ERR hand detector: not enough memory"); return; }
  if (!cnn.load(gesture_cnn_espdl)) { out.println("ERR gesture model does not match decision_weights.h"); return; }
  out.println(cnn.selfTest() ? "SELFTEST PASS" : "SELFTEST FAIL");
  reader = new GestureReader(*detector, cnn);
  if (!initCamera()) return;
  ready = true;
  out.printf("READY, free PSRAM %u, hand detector in %s memory\n", (unsigned)ESP.getFreePsram(), detector->fast() ? "fast" : "SLOW");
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

  const Reading r = reader->read(fb->buf, fb->width, fb->height, decisionLayer);
  esp_camera_fb_return(fb);
#if PRINT_FRAMES
  if (r.hand)
    out.printf("FRAME %s %.2f [%d %d %d %d] | cnn %s %.2f | svm %s %+.2f | %u+%u ms\n", r.held ? "held" : "hand", r.score,
               r.box[0], r.box[1], r.box[2], r.box[3], LABELS[r.cls[0]], r.conf[0], LABELS[r.cls[1]], r.conf[1],
               (unsigned)r.msDetect, (unsigned)r.msCnn);
#endif

  // How fast it really is, every 5 seconds
  static uint32_t since = millis(), last = since, frames = 0, slowest = 0;
  const uint32_t now = millis();
  frames++;
  slowest = std::max(slowest, now - last);
  last = now;
  if (now - since >= 5000) {
    out.printf("SPEED %.1f fps, slowest frame %u ms\n", frames * 1000.0f / (now - since), (unsigned)slowest);
    since = now;
    frames = slowest = 0;
  }

  const int gesture = vote.add(r.cls[decisionLayer]);
  if (gesture != CLASS_NONE) {
    out.printf("GESTURE %s\n", LABELS[gesture]);
#if USE_SERIAL2
    Serial2.println(LABELS[gesture]);
#endif
  }
}
