// Detection helpers that need no neural network and no Arduino: unit-tested on the PC (firmware/test_host).
//  - Tiling: people seen from 20-40 m are only 10-35 px tall in a VGA frame, too small once a whole frame is
//    shrunk to a 224 px model input. Running the model on overlapping tiles keeps them large enough.
//  - Colour-contrast finder: a cheap candidate detector for boards that cannot run a neural network
//    (AI-Thinker ESP32-CAM). In floods, people and life jackets stand out in colour against water and mud.
//    It only proposes candidates (confidence <= 0.55): the policy needs them in 3 of 5 frames, and the ground
//    station's YOLO checks every picture (ground_station.py --verify).
#pragma once
#include <stdint.h>

namespace vision {

struct Box {
  int x, y, w, h;
  float conf;
};

// Evenly spaced tile origins covering `length` with tiles of `tile` px overlapping by at least `min_overlap` px.
int tile_starts(int length, int tile, int min_overlap, int* out, int max_out);

// Non-maximum suppression: drops boxes overlapping a higher-confidence box by IoU > iou_thr. Returns new count.
int merge_boxes(Box* boxes, int n, float iou_thr = 0.5f);
// After merge_boxes (sorted by confidence): drops a box when more than frac of the smaller one lies in a kept box.
int drop_contained(Box* boxes, int n, float frac);

// One output grid of the one-pass person detector (detector/esp/train_det.py): gh x gw cells, five int8 values per
// cell (objectness logit, x and y offset logits inside the cell, log width and log height over `anchor`).
struct GridHead {
  int gw, gh, stride;   // grid size and cell size in model-input px
  float anchor;         // box size, in model-input px, that log w = log h = 0 stands for
  float scale;          // int8 output quantisation
  int zero_point;
  float logit_offset = 0.0f;  // added to the objectness logit: per-grid calibration (detector/esp/eval_det.py)
};

// Appends to boxes[n..] every cell whose person probability is >= thr, as a box in frame px: model-input px times
// sx, sy, clipped to frame_w x frame_h. Returns the new count (at most max_out). When boxes[] is full, a new box
// replaces the weakest one if it scores higher, so across several calls (one per grid) the strongest max_out
// survive whatever order the grids come in. Run merge_boxes afterwards.
int decode_grid(const int8_t* out, const GridHead& head, float thr, float sx, float sy, int frame_w, int frame_h,
                Box* boxes, int n, int max_out);

struct SaliencyConfig {
  int cell = 8;               // px per grid cell
  int threshold = 60;         // colour distance (0-255 per channel, max over channels) from the frame background
  int min_cells = 1;          // smallest candidate, in cells
  float max_frac = 0.25f;     // reject regions wider/taller than this fraction of the frame (roofs, boats)
};

// Finds compact regions whose colour differs strongly from the frame's typical (median) colour.
// rgb565be: camera frame, RGB565 big-endian (esp32-camera order). Returns candidates, highest confidence first.
int saliency_detect(const uint8_t* rgb565be, int width, int height, const SaliencyConfig& cfg, Box* out, int max_out);

// Main clothing colour inside box (x, y, w, h) of an RGB565 big-endian image, as RGB565. Looks at the middle of the
// box (the torso, away from background at the edges) and picks the most common strong hue; if the person wears
// neutral colours (white, grey, black), returns their average neutral tone instead.
uint16_t dominant_colour(const uint8_t* rgb565be, int width, int height, int x, int y, int w, int h);

// Posture from the box shape: clearly taller than wide = 1 (upright), clearly wider than tall = 2 (lying),
// otherwise 0 (unknown: sitting, crouching, or seen straight from above).
uint8_t pose_from_box(int w, int h);

}  // namespace vision
