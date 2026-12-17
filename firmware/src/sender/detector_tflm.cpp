// On-board person detector for the classic ESP32 (AI-Thinker ESP32-CAM), build flag USE_TFLM.
// ESP-DL does not support the classic ESP32, but TensorFlow Lite Micro's pretrained person model does
// (~380 ms per check with ESP-NN per Espressif; slower without). The model only answers "person in this image?",
// so regions are proposed first and each is checked:
//   candidates = colour-contrast regions (lib/vision) + a 2x2 grid of the frame (so dull-coloured people are not missed)
//   each candidate -> square crop -> 96x96 grey -> model -> keep if P(person) >= DET_PERSON_MIN
#if defined(USE_TFLM) && !defined(USE_TFDET)  // USE_TFDET: the one-pass detector replaces this one
#include <Arduino.h>
#ifndef TFLM_ESP_NN
#include <TensorFlowLite_ESP32.h>
#endif
#include <esp_heap_caps.h>

#include "detector.h"
#ifndef TFLM_ESP_NN
#include "tensorflow/lite/micro/micro_error_reporter.h"
#endif
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#ifdef TFLM_ESP_NN
#include "tensorflow/lite/micro/schema/schema_generated.h"
#else
#include "tensorflow/lite/schema/schema_generated.h"
#endif
#include "tflm/person_detect_model_data.h"
#include "vision.h"
#include "camlog.h"  // last: routes Serial to the camera log

// Only what is clearly nothing is dropped here. This must stay below the policy's possible_mean (sar_policy.h):
// the rules decide on averages, so they have to see the uncertain frames too.
#define DET_PERSON_MIN 0.35f
#define DET_CLEAR 0.50f       // a region this sure makes the whole-frame check unnecessary
#define DET_MAX_COLOUR 2      // colour-contrast candidates checked per frame (each costs one inference)
#define MODEL_SIZE 96
#ifdef TFLM_ESP_NN
#define ARENA_BYTES (110 * 1024)  // ESP-NN takes scratch buffers from the arena as well
#else
#define ARENA_BYTES (81 * 1024)
#endif

static tflite::MicroInterpreter* interp = nullptr;
static TfLiteTensor* input = nullptr;

static bool model_begin() {
#ifndef TFLM_ESP_NN
  static tflite::MicroErrorReporter reporter;
#endif
  const tflite::Model* model = tflite::GetModel(g_person_detect_model_data);
  if (model->version() != TFLITE_SCHEMA_VERSION) {
    Serial.printf("person model: schema version %lu, runtime expects %d\n", (unsigned long)model->version(),
                  TFLITE_SCHEMA_VERSION);
    return false;
  }
  // Fast internal RAM first (largest block that fits), external PSRAM as the last resort (slower).
  size_t arena_bytes = ARENA_BYTES;
  size_t largest = heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
  uint8_t* arena = nullptr;
  for (size_t want = ARENA_BYTES; !arena && want >= 64 * 1024; want -= 8 * 1024) {
    arena = (uint8_t*)heap_caps_malloc(want, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    if (arena) arena_bytes = want;
  }
  const char* where = "internal";
  if (!arena) {
    arena = (uint8_t*)heap_caps_malloc(ARENA_BYTES, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    arena_bytes = ARENA_BYTES;
    where = "PSRAM (slower)";
  }
  Serial.printf("person model: arena %u bytes in %s (largest internal block was %u)\n", (unsigned)arena_bytes,
                arena ? where : "nowhere", (unsigned)largest);
  if (!arena) return false;
  static tflite::MicroMutableOpResolver<5> ops;
  ops.AddAveragePool2D();
  ops.AddConv2D();
  ops.AddDepthwiseConv2D();
  ops.AddReshape();
  ops.AddSoftmax();
#ifdef TFLM_ESP_NN
  static tflite::MicroInterpreter it(model, ops, arena, arena_bytes);
#else
  static tflite::MicroInterpreter it(model, ops, arena, arena_bytes, &reporter);
#endif
  if (it.AllocateTensors() != kTfLiteOk) {
    Serial.println("person model: AllocateTensors failed (arena too small, or the model is not accepted)");
    return false;
  }
  interp = &it;
  input = it.input(0);
#ifdef TFLM_ESP_NN
  Serial.printf("person model: TFLM + ESP-NN, arena used %u of %u bytes\n", (unsigned)it.arena_used_bytes(), (unsigned)arena_bytes);
#endif
  // Self-test on a fixed pattern: the same input run on a PC must give the same two outputs (detector/esp).
  int8_t* in = input->data.int8;
  for (int i = 0; i < MODEL_SIZE * MODEL_SIZE; i++) in[i] = (int8_t)(((i % MODEL_SIZE) * 2 + (i / MODEL_SIZE)) % 256 - 128);
  uint32_t t0 = millis();
  bool ok = it.Invoke() == kTfLiteOk;
  TfLiteTensor* out = it.output(0);
  Serial.printf("person model self-test: %s in %lu ms, outputs %d %d\n", ok ? "ok" : "FAILED", (unsigned long)(millis() - t0),
                out->data.int8[0], out->data.int8[1]);
  return ok;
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
  // A person close to the camera spans the quarters and fits no candidate: check the whole frame when at most
  // one weak part matched. With one weak part, a better whole-frame score means that part was a piece of the same
  // close person, so the whole frame replaces it (one box per person). With two or more parts the whole frame is
  // not checked: they may be different people, and one frame-sized box would erase all but one of them.
  float best = 0.0f;
  for (int i = 0; i < nf; i++) best = found[i].conf > best ? found[i].conf : best;
  if (nf <= 1 && best < DET_CLEAR) {
    vision::Box whole = {0, 0, (int)fb->width, (int)fb->height, 0.0f};
    float p = person_prob(fb, whole);
    Serial.printf("check full frame: person %.2f\n", p);
    if (p >= DET_PERSON_MIN && p > best) {
      found[0] = whole;
      found[0].conf = p;
      nf = 1;
    }
  }
  nf = vision::merge_boxes(found, nf, 0.3f);
  nf = vision::drop_contained(found, nf, 0.6f);  // a colour patch inside a quarter is the same person
  int n = 0;
  for (int i = 0; i < nf && n < max_out; i++)
    out[n++] = {(uint16_t)found[i].x, (uint16_t)found[i].y, (uint16_t)found[i].w, (uint16_t)found[i].h, found[i].conf};
  return n;
}
#endif
