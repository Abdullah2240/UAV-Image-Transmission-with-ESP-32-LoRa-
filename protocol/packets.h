// Packet format v1 -- C mirror of protocol/packets.py. See protocol/SPEC.md.
// Header-only. Encoders write into a caller buffer (>= 255 bytes) and return the length, or 0 on error.
#pragma once
#include <stddef.h>
#include <stdint.h>
#include <string.h>

enum PktType { PKT_HELLO = 0, PKT_DETECT, PKT_ROI_INFO, PKT_ROI_TILE, PKT_ACK, PKT_LOST, PKT_HDR, PKT_DESCRIBE };
enum PktPose { POSE_UNKNOWN = 0, POSE_UPRIGHT, POSE_LYING };

#define PKT_MAX_PAYLOAD 255
#define PKT_MAX_TILE_DATA (PKT_MAX_PAYLOAD - 5)
#define PKT_MAX_HDR_DATA (PKT_MAX_PAYLOAD - 8)
#define PKT_MAX_PEOPLE ((PKT_MAX_PAYLOAD - 4) / 9)
#define PKT_MAX_TILES 32

typedef struct {
  uint8_t track, cls;
  float conf, east_m, north_m, vx, vy, w_m, h_m;
} PktPerson;

typedef struct {
  uint8_t acked_seq, track, roi;
  uint32_t bitmap;
  int16_t rssi_dbm;
  float snr_db;
} PktAck;

static inline int32_t pkt_clamp(float v, int32_t lo, int32_t hi) {
  int32_t r = (int32_t)(v < 0 ? v - 0.5f : v + 0.5f);
  return r < lo ? lo : (r > hi ? hi : r);
}
static inline size_t pkt_u16(uint8_t* b, uint16_t v) { b[0] = v >> 8; b[1] = v & 0xFF; return 2; }
static inline size_t pkt_u32(uint8_t* b, uint32_t v) { b[0] = v >> 24; b[1] = v >> 16; b[2] = v >> 8; b[3] = v; return 4; }
static inline size_t pkt_head(uint8_t* b, uint8_t type, bool ack_req, uint8_t node, uint8_t seq) {
  b[0] = (uint8_t)((type << 5) | ((ack_req ? 1 : 0) << 4) | (node & 0x0F));
  b[1] = seq;
  return 2;
}
static inline uint16_t pkt_pos(float m) { return (uint16_t)(int16_t)pkt_clamp(m * 2.0f, -32768, 32767); }
static inline uint16_t pkt_ds(float t) { return (uint16_t)((uint32_t)(t * 10.0f + 0.5f) & 0xFFFF); }

static inline size_t pkt_hello(uint8_t* b, uint8_t node, uint8_t seq, double lat, double lon, uint8_t sf,
                               uint16_t frame_w, uint16_t frame_h) {
  size_t n = pkt_head(b, PKT_HELLO, true, node, seq);
  n += pkt_u32(b + n, (uint32_t)(int32_t)(lat * 1e7 + (lat >= 0 ? 0.5 : -0.5)));
  n += pkt_u32(b + n, (uint32_t)(int32_t)(lon * 1e7 + (lon >= 0 ? 0.5 : -0.5)));
  b[n++] = sf;
  b[n++] = (uint8_t)(frame_w / 8);
  b[n++] = (uint8_t)(frame_h / 8);
  return n;
}

static inline size_t pkt_detect(uint8_t* b, uint8_t node, uint8_t seq, bool ack_req, float t_s,
                                const PktPerson* p, size_t count) {
  if (count == 0 || count > PKT_MAX_PEOPLE) return 0;
  size_t n = pkt_head(b, PKT_DETECT, ack_req, node, seq);
  n += pkt_u16(b + n, pkt_ds(t_s));
  for (size_t i = 0; i < count; i++) {
    b[n++] = p[i].track;
    b[n++] = (uint8_t)(((p[i].cls & 0x0F) << 4) | pkt_clamp(p[i].conf * 15.0f, 0, 15));
    n += pkt_u16(b + n, pkt_pos(p[i].east_m));
    n += pkt_u16(b + n, pkt_pos(p[i].north_m));
    b[n++] = (uint8_t)(int8_t)pkt_clamp(p[i].vx * 10.0f, -128, 127);
    b[n++] = (uint8_t)(int8_t)pkt_clamp(p[i].vy * 10.0f, -128, 127);
    b[n++] = (uint8_t)((pkt_clamp(p[i].w_m * 4.0f, 0, 15) << 4) | pkt_clamp(p[i].h_m * 4.0f, 0, 15));
  }
  return n;
}

static inline size_t pkt_roi_info(uint8_t* b, uint8_t node, uint8_t seq, uint8_t track, uint8_t roi, uint16_t w,
                                  uint16_t h, uint8_t tile, uint8_t codec, uint8_t quality, uint8_t n_tiles,
                                  uint8_t rule, uint8_t reason, float score, float t_s) {
  size_t n = pkt_head(b, PKT_ROI_INFO, false, node, seq);
  b[n++] = track;
  b[n++] = roi;
  n += pkt_u16(b + n, w);
  n += pkt_u16(b + n, h);
  b[n++] = tile;
  b[n++] = codec;
  b[n++] = quality;
  b[n++] = n_tiles;
  b[n++] = (uint8_t)((rule << 4) | (reason & 0x0F));  // why this picture was sent
  b[n++] = (uint8_t)pkt_clamp(score * 100.0f, 0, 100);
  n += pkt_u16(b + n, pkt_ds(t_s));  // when the picture was taken: same 0.1 s camera clock as DETECT
  return n;
}

static inline size_t pkt_roi_tile(uint8_t* b, uint8_t node, uint8_t seq, bool ack_req, uint8_t track, uint8_t roi,
                                  uint8_t index, const uint8_t* data, size_t len) {
  if (len > PKT_MAX_TILE_DATA) return 0;
  size_t n = pkt_head(b, PKT_ROI_TILE, ack_req, node, seq);
  b[n++] = track;
  b[n++] = roi;
  b[n++] = index;
  memcpy(b + n, data, len);
  return n + len;
}

static inline size_t pkt_hdr(uint8_t* b, uint8_t node, uint8_t seq, bool ack_req, uint8_t quality, uint8_t tile_w,
                             uint8_t tile_h, uint8_t mode, uint8_t part, uint8_t n_parts, const uint8_t* data,
                             size_t len) {
  if (len > PKT_MAX_HDR_DATA) return 0;
  size_t n = pkt_head(b, PKT_HDR, ack_req, node, seq);
  b[n++] = quality;
  b[n++] = tile_w;
  b[n++] = tile_h;
  b[n++] = mode;
  b[n++] = part;
  b[n++] = n_parts;
  memcpy(b + n, data, len);
  return n + len;
}

static inline size_t pkt_lost(uint8_t* b, uint8_t node, uint8_t seq, uint8_t track, float east_m, float north_m,
                              float t_s) {
  size_t n = pkt_head(b, PKT_LOST, false, node, seq);
  b[n++] = track;
  n += pkt_u16(b + n, pkt_pos(east_m));
  n += pkt_u16(b + n, pkt_pos(north_m));
  n += pkt_u16(b + n, pkt_ds(t_s));
  return n;
}

// What a person looks like: main clothing colour (RGB565) and posture. 6 bytes with the header.
static inline size_t pkt_describe(uint8_t* b, uint8_t node, uint8_t seq, uint8_t track, uint16_t rgb565,
                                  uint8_t pose) {
  size_t n = pkt_head(b, PKT_DESCRIBE, false, node, seq);
  b[n++] = track;
  n += pkt_u16(b + n, rgb565);
  b[n++] = pose;
  return n;
}

static inline size_t pkt_ack(uint8_t* b, uint8_t node, uint8_t seq, const PktAck* a) {
  size_t n = pkt_head(b, PKT_ACK, false, node, seq);
  b[n++] = a->acked_seq;
  b[n++] = a->track;
  b[n++] = a->roi;
  n += pkt_u32(b + n, a->bitmap);
  b[n++] = (uint8_t)pkt_clamp((float)-a->rssi_dbm, 0, 255);
  b[n++] = (uint8_t)(int8_t)pkt_clamp(a->snr_db * 4.0f, -128, 127);
  return n;
}

static inline uint8_t pkt_type(const uint8_t* b) { return b[0] >> 5; }

// Returns true and fills *a when b holds a well-formed ACK.
static inline bool pkt_parse_ack(const uint8_t* b, size_t len, PktAck* a) {
  if (len != 11 || pkt_type(b) != PKT_ACK) return false;
  a->acked_seq = b[2];
  a->track = b[3];
  a->roi = b[4];
  a->bitmap = ((uint32_t)b[5] << 24) | ((uint32_t)b[6] << 16) | ((uint32_t)b[7] << 8) | b[8];
  a->rssi_dbm = -(int16_t)b[9];
  a->snr_db = (int8_t)b[10] / 4.0f;
  return true;
}
