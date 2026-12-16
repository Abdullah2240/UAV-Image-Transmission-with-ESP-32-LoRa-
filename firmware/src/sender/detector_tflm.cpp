// On-board person detector for the classic ESP32 (AI-Thinker ESP32-CAM), build flag USE_TFLM.
// ESP-DL does not support the classic ESP32, but TensorFlow Lite Micro's pretrained person model does
// (~380 ms per check with ESP-NN per Espressif; slower without). The model only answers "person in this image?",
// so regions are proposed first and each is checked:
//   candidates = colour-contrast regions (lib/vision) + a 2x2 grid of the frame (so dull-coloured people are not missed)
//   each candidate -> square crop -> 96x96 grey -> model -> keep if P(person) >= DET_PERSON_MIN
#ifdef USE_TFLM
#include <Arduino.h>
#include <TensorFlowLite_ESP32.h>
#include <esp_heap_caps.h>

#include "detector.h"
#include "tensorflow/lite/micro/micro_error_reporter.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "tflm/person_detect_model_data.h"
#include "vision.h"
#include "camlog.h"  // last: routes Serial to the camera log

#define DET_PERSON_MIN 0.55f  // model probability to accept a region as a person
#define DET_MAX_COLOUR 2      // colour-contrast candidates checked per frame (each costs one inference)
#define MODEL_SIZE 96
#define ARENA_BYTES (81 * 1024)

static tflite::MicroInterpreter* interp = nullptr;
static TfLiteTensor* input = nullptr;

static bool model_begin() {
  static tflite::MicroErrorReporter reporter;
  const tflite::Model* model = tflite::GetModel(g_person_detect_model_data);
  if (model->version() != TFLITE_SCHEMA_VERSION) return false;
  uint8_t* arena = (uint8_t*)heap_caps_malloc(ARENA_BYTES, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
  if (!arena) return false;
  static tflite::MicroMutableOpResolver<5> ops;
  ops.AddAveragePool2D();
  ops.AddConv2D();
  ops.AddDepthwiseConv2D();
  ops.AddReshape();
  ops.AddSoftmax();
  static tflite::MicroInterpreter it(model, ops, arena, ARENA_BYTES, &reporter);
  if (it.AllocateTensors() != kTfLiteOk) return false;
  interp = &it;
  input = it.input(0);
  return true;
}

// Probability that the square region around box b contains a person.
static float person_prob(const camera_fb_t* fb, const vision::Box& b) {
  int side = b.w > b.h ? b.w : b.h;  // square crop centred on the box (the model expects a square image)
  int cx = b.x + b.w / 2, cy = b.y + b.h / 2;
  int x0 = cx - side / 2, y0 = cy - side / 2;
  int8_t* dst = input->data.int8;
  for (int oy = 0; oy < MODEL_SIZE; oy++) {
    int sy = y0 + oy * side / MODEL_SIZE;
    for (int ox = 0; ox < MODEL_SIZE; ox++) {
      int sx = x0 + ox * side / MODEL_SIZE;
      uint8_t g = 128;  // outside the frame: mid grey
      if (sx >= 0 && sy >= 0 && sx < fb->width && sy < fb->height) {
        const uint8_t* p = fb->buf + ((size_t)sy * fb->width + sx) * 2;  // RGB565 big-endian
        uint16_t v = (uint16_t)(p[0] << 8 | p[1]);
        uint32_t r = (v >> 11) * 255 / 31, gg = ((v >> 5) & 0x3F) * 255 / 63, bb = (v & 0x1F) * 255 / 31;
        g = (uint8_t)((305 * r + 600 * gg + 119 * bb) >> 10);
      }
      dst[oy * MODEL_SIZE + ox] = (int8_t)(g - 128);
    }
  }
  if (interp->Invoke() != kTfLiteOk) return 0.0f;
  TfLiteTensor* out = interp->output(0);
  float person = (out->data.int8[1] - out->params.zero_point) * out->params.scale;
  float none = (out->data.int8[0] - out->params.zero_point) * out->params.scale;
  float sum = person + none;
  return sum > 0 ? person / sum : 0.0f;
}

int detect_people(const camera_fb_t* fb, Detection* out, int max_out) {
  static bool ready = false, failed = false;
  if (!ready && !failed) {
    ready = model_begin();
    failed = !ready;
    Serial.printf("person model: %s\n", ready ? "ok" : "FAILED (memory?)");
  }
  if (!ready) return 0;

  vision::Box cand[DET_MAX_COLOUR + 4];
  int nc = 0;
  vision::SaliencyConfig cfg;
  nc = vision::saliency_detect(fb->buf, fb->width, fb->height, cfg, cand, DET_MAX_COLOUR);
  for (int gy = 0; gy < 2; gy++)
    for (int gx = 0; gx < 2; gx++)
      cand[nc++] = {gx * fb->width / 2, gy * fb->height / 2, fb->width / 2, fb->height / 2, 0.0f};

  vision::Box found[DET_MAX_COLOUR + 4];
  int nf = 0;
  for (int i = 0; i < nc; i++) {
    uint32_t t0 = millis();
    float p = person_prob(fb, cand[i]);
    Serial.printf("check %d (%d,%d %dx%d): person %.2f in %lu ms\n", i, cand[i].x, cand[i].y, cand[i].w, cand[i].h, p,
                  (unsigned long)(millis() - t0));
    if (p >= DET_PERSON_MIN) {
      found[nf] = cand[i];
      found[nf++].conf = p;
    }
  }
  // A person close to the camera spans the quarters and fits no candidate: check the whole frame, but only
  // when nothing smaller matched, so one person never yields two overlapping boxes.
  if (nf == 0) {
    vision::Box whole = {0, 0, (int)fb->width, (int)fb->height, 0.0f};
    float p = person_prob(fb, whole);
    Serial.printf("check full frame: person %.2f\n", p);
    if (p >= DET_PERSON_MIN) {
      found[nf] = whole;
      found[nf++].conf = p;
    }
  }
  nf = vision::merge_boxes(found, nf, 0.3f);
  int n = 0;
  for (int i = 0; i < nf && n < max_out; i++)
    out[n++] = {(uint16_t)found[i].x, (uint16_t)found[i].y, (uint16_t)found[i].w, (uint16_t)found[i].h, found[i].conf};
  return n;
}
#endif
