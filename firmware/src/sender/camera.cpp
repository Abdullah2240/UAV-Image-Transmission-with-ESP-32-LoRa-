#include "camera.h"

#include <Arduino.h>

#include "board_config.h"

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
  c.xclk_freq_hz = 20000000;
  c.ledc_timer = LEDC_TIMER_0;
  c.ledc_channel = LEDC_CHANNEL_0;
  c.pixel_format = PIXFORMAT_RGB565;
  c.grab_mode = CAMERA_GRAB_LATEST;
  if (psramFound()) {
    c.frame_size = FRAMESIZE_VGA;
    c.fb_location = CAMERA_FB_IN_PSRAM;
    c.fb_count = 2;
  } else {
    c.frame_size = FRAMESIZE_QVGA;
    c.fb_location = CAMERA_FB_IN_DRAM;
    c.fb_count = 1;
  }
  return esp_camera_init(&c);
}
