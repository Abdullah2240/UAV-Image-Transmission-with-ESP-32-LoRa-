// Person detector interface. Phase 1 uses a stub (a fixed box) so the link and ROI path can be tested
// before a model exists. Phase 3 replaces detect_people() with an ESP-DL model (docs/06).
#pragma once
#include <stdint.h>

#include "esp_camera.h"

struct Detection {
  uint16_t x, y, w, h;  // box in frame pixels, already including a context margin
  float conf;
};

int detect_people(const camera_fb_t* fb, Detection* out, int max_out);
