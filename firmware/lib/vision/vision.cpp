#include "vision.h"

#include <math.h>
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

int drop_contained(Box* boxes, int n, float frac) {
  int kept = 0;
  for (int i = 0; i < n; i++) {
    bool keep = true;
    for (int j = 0; j < kept && keep; j++) {
      const Box &a = boxes[i], &b = boxes[j];
      int w = (a.x + a.w < b.x + b.w ? a.x + a.w : b.x + b.w) - (a.x > b.x ? a.x : b.x);
      int h = (a.y + a.h < b.y + b.h ? a.y + a.h : b.y + b.h) - (a.y > b.y ? a.y : b.y);
      int small = a.w * a.h < b.w * b.h ? a.w * a.h : b.w * b.h;
      keep = w <= 0 || h <= 0 || (float)w * h <= frac * small;
    }
    if (keep) boxes[kept++] = boxes[i];
  }
  return kept;
}

static float sigmoidf(float x) { return 1.0f / (1.0f + expf(-x)); }

int decode_grid(const int8_t* out, const GridHead& hd, float thr, float sx, float sy, int frame_w, int frame_h,
                Box* boxes, int n, int max_out) {
  if (max_out <= 0) return 0;
  float logit_thr = logf(thr / (1.0f - thr));
  for (int gy = 0; gy < hd.gh; gy++)
    for (int gx = 0; gx < hd.gw; gx++) {
      const int8_t* v = out + (gy * hd.gw + gx) * 5;
      float q[5];
      for (int k = 0; k < 5; k++) q[k] = (v[k] - hd.zero_point) * hd.scale;
      q[0] += hd.logit_offset;
      if (q[0] < logit_thr) continue;
      float lw = q[3] < -4 ? -4 : (q[3] > 4 ? 4 : q[3]), lh = q[4] < -4 ? -4 : (q[4] > 4 ? 4 : q[4]);
      float cx = (gx + sigmoidf(q[1])) * hd.stride, cy = (gy + sigmoidf(q[2])) * hd.stride;
      float w = hd.anchor * expf(lw), h = hd.anchor * expf(lh);
      int x0 = (int)((cx - w / 2) * sx), y0 = (int)((cy - h / 2) * sy);
      int x1 = (int)((cx + w / 2) * sx + 0.5f), y1 = (int)((cy + h / 2) * sy + 0.5f);
      x0 = x0 < 0 ? 0 : x0;
      y0 = y0 < 0 ? 0 : y0;
      x1 = x1 > frame_w ? frame_w : x1;
      y1 = y1 > frame_h ? frame_h : y1;
      if (x1 <= x0 || y1 <= y0) continue;
      Box b = {x0, y0, x1 - x0, y1 - y0, sigmoidf(q[0])};
      if (n < max_out) {
        boxes[n++] = b;
        continue;
      }
      int weakest = 0;  // full: keep the strongest max_out
      for (int i = 1; i < n; i++)
        if (boxes[i].conf < boxes[weakest].conf) weakest = i;
      if (b.conf > boxes[weakest].conf) boxes[weakest] = b;
    }
  return n;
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

uint16_t dominant_colour(const uint8_t* img, int width, int height, int x, int y, int w, int h) {
  // middle 50% of the box, clipped to the image
  int x0 = x + w / 4, y0 = y + h / 4, x1 = x + w - w / 4, y1 = y + h - h / 4;
  if (x0 < 0) x0 = 0;
  if (y0 < 0) y0 = 0;
  if (x1 > width) x1 = width;
  if (y1 > height) y1 = height;
  const int BINS = 12;
  uint32_t cnt[BINS] = {}, sr[BINS] = {}, sg[BINS] = {}, sb[BINS] = {};
  uint32_t ncnt = 0, nr = 0, ng = 0, nb = 0, total = 0;
  for (int yy = y0; yy < y1; yy++)
    for (int xx = x0; xx < x1; xx++) {
      const uint8_t* p = img + ((size_t)yy * width + xx) * 2;
      uint16_t v = (uint16_t)(p[0] << 8 | p[1]);
      int r = (v >> 11) * 255 / 31, g = ((v >> 5) & 0x3F) * 255 / 63, b = (v & 0x1F) * 255 / 31;
      int mx = r > g ? (r > b ? r : b) : (g > b ? g : b);
      int mn = r < g ? (r < b ? r : b) : (g < b ? g : b);
      total++;
      if (mx >= 50 && (mx - mn) * 10 >= mx * 3) {  // saturation >= 0.3 and not too dark
        int d = mx - mn, hue;                       // hue in degrees
        if (mx == r) hue = (60 * (g - b) / d + 360) % 360;
        else if (mx == g) hue = 60 * (b - r) / d + 120;
        else hue = 60 * (r - g) / d + 240;
        int bin = (hue * BINS / 360) % BINS;
        cnt[bin]++;
        sr[bin] += r;
        sg[bin] += g;
        sb[bin] += b;
      } else {
        ncnt++;
        nr += r;
        ng += g;
        nb += b;
      }
    }
  if (total == 0) return 0;
  int best = 0;
  for (int i = 1; i < BINS; i++)
    if (cnt[i] > cnt[best]) best = i;
  uint32_t r, g, b;
  if (cnt[best] * 100 >= total * 15) {  // a strong colour covers at least 15% of the torso area
    r = sr[best] / cnt[best];
    g = sg[best] / cnt[best];
    b = sb[best] / cnt[best];
  } else if (ncnt) {
    r = nr / ncnt;
    g = ng / ncnt;
    b = nb / ncnt;
  } else {
    r = sr[best] / cnt[best];
    g = sg[best] / cnt[best];
    b = sb[best] / cnt[best];
  }
  return (uint16_t)((r * 31 / 255) << 11 | (g * 63 / 255) << 5 | (b * 31 / 255));
}

uint8_t pose_from_box(int w, int h) {
  if (h * 10 >= w * 14) return 1;  // h/w >= 1.4
  if (w * 10 >= h * 14) return 2;  // w/h >= 1.4
  return 0;
}

}  // namespace vision
