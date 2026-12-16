// ROI extraction and stripped-header JPEG tile coding (codec B3, docs/03).
// The ROI is scaled so the person is person_px tall (default ROI_PERSON_PX), then filled to whole 32x32 tiles.
// Every tile is JPEG-encoded alone; its header (identical for every 32x32 tile at one quality) is
// sent once in HDR packets and removed from the tiles.
#pragma once
#include <stddef.h>
#include <stdint.h>

#include "detector.h"
#include "esp_camera.h"

#define ROI_TILE 32
#define ROI_PERSON_PX 48
#define ROI_MAX_TILES 32

struct Roi {
  uint16_t w, h;   // multiples of ROI_TILE
  uint8_t* px;     // RGB565, camera byte order, w*h*2 bytes (PSRAM)
};

// Crops det from fb, scales and pads it. Caller frees out->px with roi_free(). Returns false on bad input/no memory.
bool roi_extract(const camera_fb_t* fb, const Detection& det, Roi* out, int person_px = ROI_PERSON_PX);
void roi_free(Roi* roi);

inline int roi_tiles(const Roi& r) { return (r.w / ROI_TILE) * (r.h / ROI_TILE); }

// Encodes tile idx at quality q. Writes the entropy-coded body (no header, no EOI) to body (max body_max bytes)
// and, if hdr is not null, the JPEG header to hdr (max hdr_max). Returns body length, 0 on failure or overflow.
size_t roi_encode_tile(const Roi& r, int idx, uint8_t q, uint8_t* body, size_t body_max, uint8_t* hdr,
                       size_t hdr_max, size_t* hdr_len);
