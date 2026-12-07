// On-board neural person detector (ESP-DL, int8), built only in the *_espdl envs (USE_ESPDL).
//  - Default model: Espressif pedestrian_detect (trained on street-level photos; ~125 ms per 224 px input on S3).
//  - With USE_SAR_MODEL: our aerial model, trained with espressif/esp-detection on SARD/HERIDAL
//    (detector/train_onboard.md), generated as the component components/sarperson_detect (class ESPDetDetect).
// The frame is cut into overlapping tiles (lib/vision) so small people from 20-40 m stay big enough for the
// model's 224 px input; boxes from all tiles are merged.
#ifdef USE_ESPDL
#include <string.h>

#include "detector.h"
#include "esp_heap_caps.h"
#include "vision.h"

#ifdef USE_SAR_MODEL
#include "espdet_detect.hpp"
typedef ESPDetDetect Model;
#else
#include "pedestrian_detect.hpp"
typedef PedestrianDetect Model;
#endif

#define DET_TILE_W 352
#define DET_TILE_H 272
#define DET_MIN_OVERLAP 32
#define DET_MARGIN 0.15f  // context around each box, as in the compression benchmark (docs/03)
#define DET_MAX_BOXES 32

static Model* model = nullptr;
static uint8_t* tile_buf = nullptr;

int detect_people(const camera_fb_t* fb, Detection* out, int max_out) {
  if (!model) model = new Model();
  int tw = fb->width < DET_TILE_W ? fb->width : DET_TILE_W;
  int th = fb->height < DET_TILE_H ? fb->height : DET_TILE_H;
  if (!tile_buf) tile_buf = (uint8_t*)heap_caps_malloc(DET_TILE_W * DET_TILE_H * 2, MALLOC_CAP_SPIRAM);
  if (!tile_buf) return 0;

  int xs[4], ys[4];
  int nx = vision::tile_starts(fb->width, tw, DET_MIN_OVERLAP, xs, 4);
  int ny = vision::tile_starts(fb->height, th, DET_MIN_OVERLAP, ys, 4);
  static vision::Box boxes[DET_MAX_BOXES];
  int nb = 0;
  for (int iy = 0; iy < ny; iy++)
    for (int ix = 0; ix < nx; ix++) {
      for (int y = 0; y < th; y++)
        memcpy(tile_buf + y * tw * 2, fb->buf + ((size_t)(ys[iy] + y) * fb->width + xs[ix]) * 2, tw * 2);
      dl::image::img_t img = {};
      img.data = tile_buf;
      img.width = (uint16_t)tw;
      img.height = (uint16_t)th;
      img.pix_type = dl::image::DL_IMAGE_PIX_TYPE_RGB565BE;  // esp32-camera RGB565 is big-endian
      auto& results = model->run(img);
      for (const auto& r : results) {
        if (nb >= DET_MAX_BOXES) break;
        boxes[nb++] = {xs[ix] + r.box[0], ys[iy] + r.box[1], r.box[2] - r.box[0], r.box[3] - r.box[1], r.score};
      }
    }
  nb = vision::merge_boxes(boxes, nb, 0.5f);

  int n = 0;
  for (int i = 0; i < nb && n < max_out; i++) {
    int mx = (int)(boxes[i].w * DET_MARGIN), my = (int)(boxes[i].h * DET_MARGIN);
    int x1 = boxes[i].x - mx < 0 ? 0 : boxes[i].x - mx;
    int y1 = boxes[i].y - my < 0 ? 0 : boxes[i].y - my;
    int x2 = boxes[i].x + boxes[i].w + mx >= fb->width ? fb->width - 1 : boxes[i].x + boxes[i].w + mx;
    int y2 = boxes[i].y + boxes[i].h + my >= fb->height ? fb->height - 1 : boxes[i].y + boxes[i].h + my;
    if (x2 <= x1 || y2 <= y1) continue;
    out[n++] = {(uint16_t)x1, (uint16_t)y1, (uint16_t)(x2 - x1), (uint16_t)(y2 - y1), boxes[i].conf};
  }
  return n;
}
#endif
