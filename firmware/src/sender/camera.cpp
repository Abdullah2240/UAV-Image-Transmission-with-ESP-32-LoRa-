#include "camera.h"

#include <Arduino.h>

#include "board_config.h"
#include "img_converters.h"

esp_err_t camera_begin() {
  camera_config_t c = {};
  c.pin_pwdn = CAM_PWDN;
  c.pin_reset = CAM_RESET;
  c.pin_xclk = CAM_XCLK;
  c.pin_sccb_sda = CAM_SIOD;
  c.pin_sccb_scl = CAM_SIOC;
  c.pin_d7 = CAM_Y9;
  c.pin_d6 = CAM_Y8;
  c.pin_d5 = CAM_Y7;
  c.pin_d4 = CAM_Y6;
  c.pin_d3 = CAM_Y5;
  c.pin_d2 = CAM_Y4;
  c.pin_d1 = CAM_Y3;
  c.pin_d0 = CAM_Y2;
  c.pin_vsync = CAM_VSYNC;
  c.pin_href = CAM_HREF;
  c.pin_pclk = CAM_PCLK;
  c.xclk_freq_hz = 10000000;  // 10 MHz: less heat than 20 MHz, still well above the frame rate we need.
                              // Do not raise this to fix the green cast. 20 MHz was tried on 15 Dec 2026: it
                              // did fix the colour, but the board became too hot to hold and the camera stopped
                              // transmitting after a few minutes (HELLO + one DETECT, then silence).
  c.ledc_timer = LEDC_TIMER_0;
  c.ledc_channel = LEDC_CHANNEL_0;
  c.pixel_format = PIXFORMAT_JPEG;
  c.jpeg_quality = 10;  // high quality: this JPEG is only decoded on the board, never sent
  c.grab_mode = CAMERA_GRAB_LATEST;
  if (psramFound()) {
    c.frame_size = FRAMESIZE_VGA;
    c.fb_location = CAMERA_FB_IN_PSRAM;
    c.fb_count = 1;
  } else {
    c.frame_size = FRAMESIZE_QVGA;
    c.fb_location = CAMERA_FB_IN_DRAM;
    c.fb_count = 1;
  }
  esp_err_t err = esp_camera_init(&c);
  if (err != ESP_OK) return err;
  // White balance. Mean green excess over a full frame, measured 2026-12-15 on this OV5640:
  //   10 MHz, no white balance        +10.8      10 MHz, office preset (wb_mode 3)  +11.3
  //   10 MHz, auto (this setting)     +10.1      20 MHz, auto                        -2.9
  // So at 10 MHz the cast survives whatever we do here: auto never converges and the office preset lifted blue
  // without fixing the under-gained red. These calls are kept because they are no worse than stock and cost
  // nothing; the cast itself is still open (correct it on the ground, or set manual red/blue gains).
  if (sensor_t* s = esp_camera_sensor_get()) {
    s->set_whitebal(s, 1);   // white balance block on
    s->set_awb_gain(s, 1);   // and its gain stage
    s->set_wb_mode(s, 0);    // 0 auto, 1 sunny, 2 cloudy, 3 office, 4 home
  }
  // Let auto-exposure / white balance settle: the first frames after power-up are dark and striped.
  uint32_t t0 = millis();
  while (millis() - t0 < 2500) {
    camera_fb_t* fb = esp_camera_fb_get();
    if (fb) esp_camera_fb_return(fb);
  }
  return ESP_OK;
}

camera_fb_t* camera_grab() {
  static camera_fb_t rgb = {};
  static uint8_t* pixels = nullptr;
  static size_t capacity = 0;
  camera_fb_t* jpg = esp_camera_fb_get();
  if (!jpg) return nullptr;
  size_t need = (size_t)jpg->width * jpg->height * 2;
  if (need > capacity) {
    free(pixels);
    pixels = (uint8_t*)ps_malloc(need);
    capacity = pixels ? need : 0;
  }
  bool ok = pixels && jpg2rgb565(jpg->buf, jpg->len, pixels, JPG_SCALE_NONE);
  // jpg2rgb565 writes each pixel low byte first; the rest of the pipeline uses the camera's high-byte-first order.
  if (ok)
    for (size_t i = 0; i + 1 < need; i += 2) {
      uint8_t t = pixels[i];
      pixels[i] = pixels[i + 1];
      pixels[i + 1] = t;
    }
  rgb.buf = pixels;
  rgb.len = need;
  rgb.width = jpg->width;
  rgb.height = jpg->height;
  rgb.format = PIXFORMAT_RGB565;
  rgb.timestamp = jpg->timestamp;
  esp_camera_fb_return(jpg);
  return ok ? &rgb : nullptr;
}
