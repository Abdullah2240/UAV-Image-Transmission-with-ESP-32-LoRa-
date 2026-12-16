#include "roi_codec.h"

#include <Arduino.h>
#include <string.h>

#include "img_converters.h"

// Camera RGB565 is big-endian: high byte first.
static inline void unpack(const uint8_t* p, uint32_t& r, uint32_t& g, uint32_t& b) {
  uint16_t v = (uint16_t)(p[0] << 8 | p[1]);
  r = v >> 11;
  g = (v >> 5) & 0x3F;
  b = v & 0x1F;
}
static inline void pack(uint8_t* p, uint32_t r, uint32_t g, uint32_t b) {
  uint16_t v = (uint16_t)(r << 11 | g << 5 | b);
  p[0] = v >> 8;
  p[1] = v & 0xFF;
}

bool roi_extract(const camera_fb_t* fb, const Detection& det, Roi* out, int person_px) {
  if (fb->format != PIXFORMAT_RGB565 || det.w == 0 || det.h == 0) return false;
  if (det.x + det.w > fb->width || det.y + det.h > fb->height) return false;
  float s = (float)person_px / det.h;
  if (s > 1.0f) s = 1.0f;  // never upscale
  uint16_t sw = (uint16_t)(det.w * s + 0.5f), sh = (uint16_t)(det.h * s + 0.5f);
  if (sw == 0) sw = 1;
  if (sh == 0) sh = 1;
  out->w = (sw + ROI_TILE - 1) / ROI_TILE * ROI_TILE;
  out->h = (sh + ROI_TILE - 1) / ROI_TILE * ROI_TILE;
  if (roi_tiles(*out) > ROI_MAX_TILES) return false;
  out->px = (uint8_t*)ps_malloc((size_t)out->w * out->h * 2);
  if (!out->px) out->px = (uint8_t*)malloc((size_t)out->w * out->h * 2);
  if (!out->px) return false;

  // The tile grid is larger than the scaled person: fill it with the scene around the person (same scale,
  // centred on the box, shifted to stay inside the frame) instead of flat padding. Only area outside the
  // frame itself stays grey.
  const uint8_t grey[2] = {0x84, 0x10};  // mid grey
  float step_x = (float)det.w / sw, step_y = (float)det.h / sh;  // source pixels per output pixel
  float src_w = out->w * step_x, src_h = out->h * step_y;
  float sx0 = det.x + det.w / 2.0f - src_w / 2.0f, sy0 = det.y + det.h / 2.0f - src_h / 2.0f;
  if (sx0 + src_w > fb->width) sx0 = fb->width - src_w;
  if (sy0 + src_h > fb->height) sy0 = fb->height - src_h;
  if (sx0 < 0) sx0 = 0;
  if (sy0 < 0) sy0 = 0;

  for (uint16_t oy = 0; oy < out->h; oy++) {
    int32_t y0 = (int32_t)(sy0 + oy * step_y), y1 = (int32_t)(sy0 + (oy + 1) * step_y);
    if (y1 <= y0) y1 = y0 + 1;
    if (y1 > fb->height) y1 = fb->height;
    for (uint16_t ox = 0; ox < out->w; ox++) {
      uint8_t* dst = out->px + ((size_t)oy * out->w + ox) * 2;
      int32_t x0 = (int32_t)(sx0 + ox * step_x), x1 = (int32_t)(sx0 + (ox + 1) * step_x);
      if (x1 <= x0) x1 = x0 + 1;
      if (x1 > fb->width) x1 = fb->width;
      if (y0 >= y1 || x0 >= x1) {  // beyond the frame edge
        memcpy(dst, grey, 2);
        continue;
      }
      uint32_t sr = 0, sg = 0, sb = 0, n = 0;
      for (int32_t y = y0; y < y1; y++) {
        const uint8_t* row = fb->buf + (size_t)y * fb->width * 2;
        for (int32_t x = x0; x < x1; x++) {
          uint32_t r, g, b;
          unpack(row + 2 * x, r, g, b);
          sr += r;
          sg += g;
          sb += b;
          n++;
        }
      }
      pack(out->px + ((size_t)oy * out->w + ox) * 2, sr / n, sg / n, sb / n);
    }
  }
  return true;
}

void roi_free(Roi* roi) {
  free(roi->px);
  roi->px = nullptr;
}

// Returns the offset just past the SOS segment, or 0 if not found.
static size_t sos_end(const uint8_t* j, size_t len) {
  size_t i = 2;  // skip SOI
  while (i + 4 <= len) {
    if (j[i] != 0xFF) return 0;
    uint8_t marker = j[i + 1];
    size_t seg = (size_t)j[i + 2] << 8 | j[i + 3];
    if (marker == 0xDA) return i + 2 + seg;
    i += 2 + seg;
  }
  return 0;
}

size_t roi_encode_tile(const Roi& r, int idx, uint8_t q, uint8_t* body, size_t body_max, uint8_t* hdr,
                       size_t hdr_max, size_t* hdr_len) {
  static uint8_t tile[ROI_TILE * ROI_TILE * 2];
  int cols = r.w / ROI_TILE;
  int tx = (idx % cols) * ROI_TILE, ty = (idx / cols) * ROI_TILE;
  for (int y = 0; y < ROI_TILE; y++)
    memcpy(tile + y * ROI_TILE * 2, r.px + ((size_t)(ty + y) * r.w + tx) * 2, ROI_TILE * 2);

  uint8_t* jpg = nullptr;
  size_t jlen = 0;
  if (!fmt2jpg(tile, sizeof(tile), ROI_TILE, ROI_TILE, PIXFORMAT_RGB565, q, &jpg, &jlen)) return 0;
  size_t h = sos_end(jpg, jlen);
  size_t blen = (h && jlen >= h + 2) ? jlen - h - 2 : 0;  // drop EOI (FF D9)
  bool ok = blen > 0 && blen <= body_max;
  if (ok) memcpy(body, jpg + h, blen);
  if (ok && hdr) {
    if (h > hdr_max) ok = false;
    else {
      memcpy(hdr, jpg, h);
      *hdr_len = h;
    }
  }
  free(jpg);
  return ok ? blen : 0;
}
