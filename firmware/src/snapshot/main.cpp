// Camera health check: on boot, takes ONE full 640x480 JPEG straight from the camera (no cropping, no re-encoding)
// and prints it as a single "JPG <hex>" line, then stops the camera (no heat). ground/snapshot.py saves and opens it.
#include <Arduino.h>

#include "board_config.h"
#include "esp_camera.h"

void setup() {
  Serial.begin(115200);
  delay(300);
  camera_config_t c = {};
  c.pin_pwdn = CAM_PWDN; c.pin_reset = CAM_RESET; c.pin_xclk = CAM_XCLK;
  c.pin_sccb_sda = CAM_SIOD; c.pin_sccb_scl = CAM_SIOC;
  c.pin_d7 = CAM_Y9; c.pin_d6 = CAM_Y8; c.pin_d5 = CAM_Y7; c.pin_d4 = CAM_Y6;
  c.pin_d3 = CAM_Y5; c.pin_d2 = CAM_Y4; c.pin_d1 = CAM_Y3; c.pin_d0 = CAM_Y2;
  c.pin_vsync = CAM_VSYNC; c.pin_href = CAM_HREF; c.pin_pclk = CAM_PCLK;
  c.xclk_freq_hz = 10000000;
  c.ledc_timer = LEDC_TIMER_0; c.ledc_channel = LEDC_CHANNEL_0;
  c.pixel_format = PIXFORMAT_JPEG;
  c.frame_size = FRAMESIZE_VGA;
  c.jpeg_quality = 12;
  c.fb_count = 1;
  c.fb_location = CAMERA_FB_IN_PSRAM;
  c.grab_mode = CAMERA_GRAB_LATEST;
  esp_err_t err = esp_camera_init(&c);
  if (err != ESP_OK) {
    Serial.printf("CAMERA FAIL %s\n", esp_err_to_name(err));
    return;
  }
  sensor_t* s = esp_camera_sensor_get();
  Serial.printf("sensor PID 0x%02x\n", s ? s->id.PID : 0);
  uint32_t t0 = millis();  // let exposure settle
  while (millis() - t0 < 2000) {
    camera_fb_t* fb = esp_camera_fb_get();
    if (fb) esp_camera_fb_return(fb);
  }
  camera_fb_t* fb = esp_camera_fb_get();
  if (!fb) {
    Serial.println("CAPTURE FAIL");
    return;
  }
  Serial.printf("frame %ux%u, %u bytes\n", fb->width, fb->height, (unsigned)fb->len);
  static const char hex[] = "0123456789abcdef";
  Serial.print("JPG ");
  for (size_t i = 0; i < fb->len; i++) {
    Serial.write(hex[fb->buf[i] >> 4]);
    Serial.write(hex[fb->buf[i] & 0xF]);
  }
  Serial.println();
  esp_camera_fb_return(fb);
  esp_camera_deinit();  // camera off: no streaming, no heat
  Serial.println("DONE");
}

void loop() { delay(1000); }
