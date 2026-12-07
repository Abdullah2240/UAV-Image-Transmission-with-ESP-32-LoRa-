#include "vision.h"

#include <stdlib.h>
#include <string.h>

namespace vision {

int tile_starts(int length, int tile, int min_overlap, int* out, int max_out) {
  if (max_out < 1) return 0;
  if (length <= tile) {
    out[0] = 0;
    return 1;
  }
  int step = tile - min_overlap;
  int n = (length - min_overlap + step - 1) / step;  // ceil
  if (n < 2) n = 2;
  if (n > max_out) n = max_out;
  for (int i = 0; i < n; i++) out[i] = (int)((long)i * (length - tile) / (n - 1));
  return n;
}

static float iou(const Box& a, const Box& b) {
  int x1 = a.x > b.x ? a.x : b.x, y1 = a.y > b.y ? a.y : b.y;
  int x2 = (a.x + a.w) < (b.x + b.w) ? a.x + a.w : b.x + b.w;
  int y2 = (a.y + a.h) < (b.y + b.h) ? a.y + a.h : b.y + b.h;
  if (x2 <= x1 || y2 <= y1) return 0.0f;
  float inter = (float)(x2 - x1) * (y2 - y1);
  return inter / ((float)a.w * a.h + (float)b.w * b.h - inter);
}

int merge_boxes(Box* boxes, int n, float iou_thr) {
  // sort by confidence, descending (insertion sort: n is small)
  for (int i = 1; i < n; i++) {
    Box k = boxes[i];
    int j = i - 1;
    while (j >= 0 && boxes[j].conf < k.conf) {
      boxes[j + 1] = boxes[j];
      j--;
    }
    boxes[j + 1] = k;
  }
  int kept = 0;
  for (int i = 0; i < n; i++) {
    bool keep = true;
    for (int j = 0; j < kept && keep; j++) keep = iou(boxes[i], boxes[j]) <= iou_thr;
    if (keep) boxes[kept++] = boxes[i];
  }
  return kept;
}

// ------------------------------------------------------------------ colour-contrast finder

static constexpr int MAX_GRID = 80 * 60;  // VGA at 8 px cells; ~48 KB of static RAM (fits the AI-Thinker)

static int median_of_hist(const uint32_t* hist, int total) {
  int acc = 0;
  for (int v = 0; v < 256; v++) {
    acc += hist[v];
    if (acc * 2 >= total) return v;
  }
  return 255;
}

int saliency_detect(const uint8_t* px, int width, int height, const SaliencyConfig& cfg, Box* out, int max_out) {
  const int c = cfg.cell, gw = width / c, gh = height / c;
  if (gw <= 0 || gh <= 0 || gw * gh > MAX_GRID || max_out <= 0) return 0;
  static uint8_t mean[MAX_GRID][3];
  static uint8_t score[MAX_GRID];
  static uint8_t label[MAX_GRID];
  static uint16_t stack[MAX_GRID];
  uint32_t hist[3][256];
  memset(hist, 0, sizeof(hist));

  for (int gy = 0; gy < gh; gy++)
    for (int gx = 0; gx < gw; gx++) {
      uint32_t s[3] = {0, 0, 0};
      for (int y = gy * c; y < gy * c + c; y++) {
        const uint8_t* row = px + ((long)y * width + gx * c) * 2;
        for (int x = 0; x < c; x++) {
          uint16_t v = (uint16_t)(row[2 * x] << 8 | row[2 * x + 1]);
          s[0] += ((v >> 11) & 0x1F) * 255 / 31;
          s[1] += ((v >> 5) & 0x3F) * 255 / 63;
          s[2] += (v & 0x1F) * 255 / 31;
        }
      }
      int i = gy * gw + gx;
      for (int k = 0; k < 3; k++) {
        mean[i][k] = (uint8_t)(s[k] / (c * c));
        hist[k][mean[i][k]]++;
      }
    }
  int bg[3];
  for (int k = 0; k < 3; k++) bg[k] = median_of_hist(hist[k], gw * gh);
  for (int i = 0; i < gw * gh; i++) {
    int d = 0;
    for (int k = 0; k < 3; k++) {
      int e = abs((int)mean[i][k] - bg[k]);
      if (e > d) d = e;
    }
    score[i] = (uint8_t)d;
    label[i] = 0;
  }

  int n = 0;
  for (int start = 0; start < gw * gh; start++) {
    if (score[start] < cfg.threshold || label[start]) continue;
    // flood fill (4-neighbour) one region
    int sp = 0, cells = 0, sum = 0, x0 = gw, y0 = gh, x1 = -1, y1 = -1;
    stack[sp++] = start;
    label[start] = 1;
    while (sp) {
      int i = stack[--sp], gx = i % gw, gy = i / gw;
      cells++;
      sum += score[i];
      if (gx < x0) x0 = gx;
      if (gx > x1) x1 = gx;
      if (gy < y0) y0 = gy;
      if (gy > y1) y1 = gy;
      const int nb[4] = {gx > 0 ? i - 1 : -1, gx < gw - 1 ? i + 1 : -1, gy > 0 ? i - gw : -1, gy < gh - 1 ? i + gw : -1};
      for (int k = 0; k < 4; k++) {
        int j = nb[k];
        if (j >= 0 && !label[j] && score[j] >= cfg.threshold) {
          label[j] = 1;
          stack[sp++] = j;
        }
      }
    }
    int bw = (x1 - x0 + 1) * c, bh = (y1 - y0 + 1) * c;
    if (cells < cfg.min_cells || bw > width * cfg.max_frac || bh > height * cfg.max_frac) continue;
    float conf = 0.3f + (float)(sum / cells - cfg.threshold) / 200.0f;
    if (conf > 0.55f) conf = 0.55f;
    Box b = {x0 * c - c, y0 * c - c, bw + 2 * c, bh + 2 * c, conf};  // one cell of context on each side
    if (b.x < 0) b.x = 0;
    if (b.y < 0) b.y = 0;
    if (b.x + b.w > width) b.w = width - b.x;
    if (b.y + b.h > height) b.h = height - b.y;
    if (n < max_out) {
      out[n++] = b;
    } else {  // keep the strongest max_out candidates
      int weakest = 0;
      for (int k = 1; k < n; k++)
        if (out[k].conf < out[weakest].conf) weakest = k;
      if (b.conf > out[weakest].conf) out[weakest] = b;
    }
  }
  return merge_boxes(out, n, 1.0f);  // just sorts by confidence
}

}  // namespace vision
