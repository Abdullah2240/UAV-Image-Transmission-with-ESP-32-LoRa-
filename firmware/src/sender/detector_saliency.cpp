// Default detector when no neural network is built in (all standard envs, incl. AI-Thinker ESP32-CAM):
// colour-contrast candidates from lib/vision. Candidates have confidence <= 0.55, so the policy only reports a
// "person" seen in 3 of 5 frames, and the ground station's YOLO (--verify) double-checks every picture sent.
#if !defined(USE_ESPDL) && !defined(USE_STUB_DETECTOR) && !defined(USE_TFLM)
#include "detector.h"
#include "vision.h"

int detect_people(const camera_fb_t* fb, Detection* out, int max_out) {
  static vision::Box boxes[16];
  vision::SaliencyConfig cfg;
  int n = vision::saliency_detect(fb->buf, fb->width, fb->height, cfg, boxes, max_out < 16 ? max_out : 16);
  for (int i = 0; i < n; i++)
    out[i] = {(uint16_t)boxes[i].x, (uint16_t)boxes[i].y, (uint16_t)boxes[i].w, (uint16_t)boxes[i].h, boxes[i].conf};
  return n;
}
#endif
