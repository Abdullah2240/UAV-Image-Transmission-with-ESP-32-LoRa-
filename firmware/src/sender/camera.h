#pragma once
#include "esp_camera.h"

// Starts the camera in JPEG mode (VGA with PSRAM, else QVGA). JPEG is the mode that gives correct images on both
// the OV2640 and the OV5640; raw RGB565 came out washed-out pink on our OV5640 board.
esp_err_t camera_begin();

// Captures one frame and decodes it to RGB565 (big-endian, camera byte order) for the detector and ROI codec.
// Returns nullptr on failure. The returned frame stays valid until the next camera_grab(); camera_release() is
// kept so callers read like the esp_camera_fb_get / fb_return pair.
camera_fb_t* camera_grab();
inline void camera_release(camera_fb_t*) {}
