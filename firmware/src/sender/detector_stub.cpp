// Link-test detector (build flag -DUSE_STUB_DETECTOR): one "person" in the centre of the frame,
// a quarter of the width and half the height. Use it to test the radio link without real detections.
#ifdef USE_STUB_DETECTOR
#include "detector.h"

int detect_people(const camera_fb_t* fb, Detection* out, int max_out) {
  if (max_out < 1) return 0;
  out[0].w = fb->width / 4;
  out[0].h = fb->height / 2;
  out[0].x = (fb->width - out[0].w) / 2;
  out[0].y = (fb->height - out[0].h) / 2;
  out[0].conf = 0.9f;
  return 1;
}
#endif
