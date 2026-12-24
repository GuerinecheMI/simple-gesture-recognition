/*
  live_sim - the real, unchanged gesture_cam app with a pretend OV2640, for QEMU (tools/live_sim.py)

  gesture_cam.ino is included as it is; only the four camera driver calls are answered here. Pictures wait in flash at
  FRAMES_ADDR and are delivered like the sensor does it: 320x240 RGB565, high byte first, a new frame every
  FRAME_MS, always the newest one (CAMERA_GRAB_LATEST). Each picture stays in view for a while, with a little hand
  shake and fresh sensor noise in every frame.
*/
#include <Arduino.h>
#include <esp_camera.h>
#include <esp_flash.h>

#define FRAMES_ADDR 0x400000
#define FRAME_BYTES (320 * 240 * 2)

struct Show { uint32_t magic, pictures, holdMs, frameMs, noise, shake; };
static Show show;
static uint8_t *pictures, *picture, *frame;
static camera_fb_t fb;
static uint32_t startMs;
static int shown = -1, buffers;

static inline __attribute__((always_inline)) uint32_t rnd() {
  static uint32_t x = 2463534242u;
  x ^= x << 13, x ^= x >> 17, x ^= x << 5;
  return x;
}
// v (0..255) with roughly normal noise of show.noise / 10 grey levels, cut to the bits the sensor keeps
static inline __attribute__((always_inline)) int noisy(int v, int drop) {
  int n = 0;
  if (show.noise) {
    const uint32_t r = rnd();                                   // four uniform numbers: spread 147.8 around 510
    n = ((int)((r & 255) + (r >> 8 & 255) + (r >> 16 & 255) + (r >> 24)) - 510) * (int)show.noise / 1478;
  }
  v += n;
  return (v < 0 ? 0 : v > 255 ? 255 : v) >> drop;
}

static esp_err_t simCameraInit(const camera_config_t *c) {
  if (c->pixel_format != PIXFORMAT_RGB565 || c->frame_size != FRAMESIZE_QVGA) return ESP_ERR_NOT_SUPPORTED;
  ESP_ERROR_CHECK(esp_flash_read(nullptr, &show, FRAMES_ADDR, sizeof show));
  buffers = c->fb_count;
  if (show.magic != 0x4556494C) return ESP_ERR_NOT_FOUND;
  pictures = (uint8_t *)heap_caps_malloc(show.pictures * FRAME_BYTES, MALLOC_CAP_SPIRAM);
  frame = (uint8_t *)heap_caps_malloc(FRAME_BYTES, MALLOC_CAP_SPIRAM);
  if (!pictures || !frame) return ESP_ERR_NO_MEM;
  return esp_flash_read(nullptr, pictures, FRAMES_ADDR + 4096, show.pictures * FRAME_BYTES);   // now, not while the app is timed
}

static int simOk(sensor_t *, int) { return 0; }
static sensor_t *simSensor() {
  static sensor_t s = {};
  s.set_hmirror = simOk;
  s.set_vflip = simOk;
  return &s;
}

// Shake and noise. The real camera does this without the processor, so tools/speed.py does not count the time spent here.
extern "C" __attribute__((noinline)) void simRender() {
  const int s = show.shake, dx = s ? (int)(rnd() % (2 * s + 1)) - s : 0, dy = s ? (int)(rnd() % (2 * s + 1)) - s : 0;
  for (int y = 0; y < 240; y++)
    for (int x = 0; x < 320; x++) {
      const int sx = constrain(x + dx, 0, 319), sy = constrain(y + dy, 0, 239);
      const uint8_t *q = picture + (sy * 320 + sx) * 2;
      const int v = (q[0] << 8) | q[1];                         // back to 0..255, middle of each step
      const uint16_t o = (noisy((v >> 11) * 8 + 4, 3) << 11) | (noisy((v >> 5 & 63) * 4 + 2, 2) << 5) | noisy((v & 31) * 8 + 4, 3);
      frame[(y * 320 + x) * 2] = o >> 8;
      frame[(y * 320 + x) * 2 + 1] = o & 255;
    }
}

// The driver (esp32-camera, cam_hal.c) can only begin a picture at the start of a camera frame and into a free buffer. The
// newest finished picture waits in a queue; a newer one takes its place (CAMERA_GRAB_LATEST).
static uint32_t frameNo;                       // camera frames so far
static bool held, capturing;
static int queued = -1;                        // number of the camera frame waiting for the app
static void simDriver() {
  for (const uint32_t now = (millis() - startMs) / show.frameMs; frameNo < now; frameNo++) {
    if (capturing) queued = frameNo;
    capturing = buffers - held - (queued >= 0) > 0;
  }
}

static camera_fb_t *simFrameGet() {
  if (!startMs) startMs = millis();
  for (simDriver(); queued < 0; simDriver()) delay(1);
  const uint32_t p = queued * show.frameMs / show.holdMs;
  queued = -1;
  held = true;
  if (p >= show.pictures) {
    Serial0.println("LIVE END");
    for (;;) delay(1000);
  }
  if ((int)p != shown) {
    shown = p;
    picture = pictures + p * FRAME_BYTES;
    Serial0.printf("LIVE PICTURE %u at %u ms\n", (unsigned)p, (unsigned)(millis() - startMs));
  }
  simRender();
  fb.buf = frame, fb.len = FRAME_BYTES, fb.width = 320, fb.height = 240, fb.format = PIXFORMAT_RGB565;
  return &fb;
}
static void simFrameReturn(camera_fb_t *) {
  simDriver();
  held = false;
}

#define esp_camera_init simCameraInit
#define esp_camera_sensor_get simSensor
#define esp_camera_fb_get simFrameGet
#define esp_camera_fb_return simFrameReturn
#include "gesture_cam.ino"      // the app itself, from firmware/gesture_cam
