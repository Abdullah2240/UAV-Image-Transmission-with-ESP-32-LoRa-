// One-pass person detector (build flag USE_TFDET, env sender_demo_det). The VGA frame is shrunk to 160x120 grey,
// the model (detector/esp/train_det.py) runs once and returns two or three grids of cells; every cell sure enough becomes a
// box of its own size around a person (vision::decode_grid), overlapping boxes are merged. This replaces the four
// quarters + whole frame of detector_tflm.cpp, which could only say which quarter held a person.
// Estimated ~140 ms per frame on the AI-Thinker at 160 MHz (sender_demo) from the MAC count (9.6 M vs 7.2 M for the old model's
// 103 ms check); not yet measured on the board.
#ifdef USE_TFDET
#include <Arduino.h>
#include <esp_heap_caps.h>

#include "detector.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/schema/schema_generated.h"
#include "tflm/person_det_model_data.h"
#include "vision.h"
#include "camlog.h"  // last: routes Serial to the camera log

// 0.70 gives 0.39 false boxes per picture on the test set with the offsets below (eval_det.py; 0.35 gives ~6). This model's scores
// sit higher than the old classifier's, so the policy thresholds (sar_policy.h, 50/65/85%) need recalibrating
// from its scores before relying on the levels.
#define DET_MIN 0.70f
#define DET_MARGIN 0.10f    // context around each box, per side, so the picture shows the whole person
#define IN_W 160
#define IN_H 120
#define ARENA_BYTES (110 * 1024)
#define MAX_RAW 64

// Must match det_common.HEADS in detector/esp: (stride, anchor) per grid. A model may have the first two or all three.
#define N_HEADS 3
static const int HEAD_STRIDE[N_HEADS] = {8, 16, 32};
static const float HEAD_ANCHOR[N_HEADS] = {16.0f, 48.0f, 100.0f};
// Added to each grid's objectness logit before the cutoff (det_common.HEAD_LOGIT_OFFSETS). The bigger-people grids
// score lower than the stride-8 grid; without this, one cutoff hides them (everyday people 2% found -> 25%,
// people over 160 px 4% -> 51%, water unchanged, on the test set at 0.25 false boxes per picture).
static const float HEAD_LOGIT_OFFSET[N_HEADS] = {0.0f, 1.1f, 1.1f};

static tflite::MicroInterpreter* interp = nullptr;
static TfLiteTensor* input = nullptr;

static bool model_begin() {
  const tflite::Model* model = tflite::GetModel(g_person_det_model_data);
  if (model->version() != TFLITE_SCHEMA_VERSION) {
    Serial.printf("person detector: schema version %lu, runtime expects %d\n", (unsigned long)model->version(),
                  TFLITE_SCHEMA_VERSION);
    return false;
  }
  size_t arena_bytes = ARENA_BYTES;
  uint8_t* arena = nullptr;
  for (size_t want = ARENA_BYTES; !arena && want >= 80 * 1024; want -= 8 * 1024) {
    arena = (uint8_t*)heap_caps_malloc(want, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    if (arena) arena_bytes = want;
  }
  const char* where = "internal";
  if (!arena) {
    arena = (uint8_t*)heap_caps_malloc(ARENA_BYTES, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    arena_bytes = ARENA_BYTES;
    where = "PSRAM (slower)";
  }
  Serial.printf("person detector: arena %u bytes in %s\n", (unsigned)arena_bytes, arena ? where : "nowhere");
  if (!arena) return false;
  static tflite::MicroMutableOpResolver<3> ops;  // the model uses only these (train_det.py checks)
  ops.AddConv2D();
  ops.AddDepthwiseConv2D();
  ops.AddReshape();
  static tflite::MicroInterpreter it(model, ops, arena, arena_bytes);
  if (it.AllocateTensors() != kTfLiteOk) {
    Serial.println("person detector: AllocateTensors failed (arena too small, or the model is not accepted)");
    return false;
  }
  interp = &it;
  input = it.input(0);
  Serial.printf("person detector: arena used %u of %u bytes, %u outputs\n", (unsigned)it.arena_used_bytes(),
                (unsigned)arena_bytes, (unsigned)it.outputs_size());
  return it.outputs_size() >= 2 && it.outputs_size() <= N_HEADS;
}

// Frame (RGB565 big-endian) -> 160x120 camera grey, each pixel the mean of its block, as int8 (grey - 128).
static void shrink(const camera_fb_t* fb, int8_t* dst) {
  int bw = fb->width / IN_W, bh = fb->height / IN_H;
  if (bw < 1) bw = 1;
  if (bh < 1) bh = 1;
  for (int oy = 0; oy < IN_H; oy++)
    for (int ox = 0; ox < IN_W; ox++) {
      uint32_t sum = 0;
      int y0 = oy * fb->height / IN_H, x0 = ox * fb->width / IN_W;
      for (int y = y0; y < y0 + bh; y++) {
        const uint8_t* p = fb->buf + ((size_t)y * fb->width + x0) * 2;
        for (int x = 0; x < bw; x++, p += 2) {
          uint16_t v = (uint16_t)(p[0] << 8 | p[1]);
          uint32_t r = (v >> 11) * 255 / 31, g = ((v >> 5) & 0x3F) * 255 / 63, b = (v & 0x1F) * 255 / 31;
          sum += (305 * r + 600 * g + 119 * b) >> 10;
        }
      }
      dst[oy * IN_W + ox] = (int8_t)((int)(sum / (bw * bh)) - 128);
    }
}

int detect_people(const camera_fb_t* fb, Detection* out, int max_out) {
  static bool ready = false, failed = false;
  if (!ready && !failed) {
    ready = model_begin();
    failed = !ready;
    Serial.printf("person detector: %s\n", ready ? "ok" : "FAILED (memory?)");
  }
  if (!ready) return 0;
  uint32_t t0 = millis();
  shrink(fb, input->data.int8);
  if (interp->Invoke() != kTfLiteOk) return 0;
  vision::Box raw[MAX_RAW];
  int n = 0;
  float sx = (float)fb->width / IN_W, sy = (float)fb->height / IN_H;
  for (int k = 0; k < (int)interp->outputs_size(); k++) {
    TfLiteTensor* o = interp->output(k);
    int gh = o->dims->data[1], gw = o->dims->data[2];
    int h = 0;  // which grid this is, from its width: the converter may reorder the outputs
    while (h < N_HEADS - 1 && gw != (IN_W + HEAD_STRIDE[h] - 1) / HEAD_STRIDE[h]) h++;
    vision::GridHead head = {gw, gh, HEAD_STRIDE[h], HEAD_ANCHOR[h], o->params.scale, o->params.zero_point,
                             HEAD_LOGIT_OFFSET[h]};
    n = vision::decode_grid(o->data.int8, head, DET_MIN, sx, sy, fb->width, fb->height, raw, n, MAX_RAW);
  }
  n = vision::merge_boxes(raw, n, 0.4f);
  int m = 0;
  for (int i = 0; i < n && m < max_out; i++) {
    const vision::Box& b = raw[i];
    int mx = (int)(b.w * DET_MARGIN), my = (int)(b.h * DET_MARGIN);
    int x0 = b.x - mx < 0 ? 0 : b.x - mx, y0 = b.y - my < 0 ? 0 : b.y - my;
    int x1 = b.x + b.w + mx > (int)fb->width ? fb->width : b.x + b.w + mx;
    int y1 = b.y + b.h + my > (int)fb->height ? fb->height : b.y + b.h + my;
    out[m++] = {(uint16_t)x0, (uint16_t)y0, (uint16_t)(x1 - x0), (uint16_t)(y1 - y0), b.conf};
    Serial.printf("box %d (%d,%d %dx%d): person %.2f\n", m - 1, x0, y0, x1 - x0, y1 - y0, b.conf);
  }
  Serial.printf("detector: %d raw cells -> %d people in %lu ms\n", n, m, (unsigned long)(millis() - t0));
  return m;
}
#endif
