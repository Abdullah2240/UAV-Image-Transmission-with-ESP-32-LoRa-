// Host (PC) tests for the firmware's pure-C++ parts: packets.h and sar_policy.
// Built and run by test_host.py (zig c++). Prints "FAIL ..." lines on failure and "PKT <name> <hex>" lines
// that test_host.py decodes with protocol/packets.py to prove C and Python agree byte for byte.
#include <math.h>
#include <stdio.h>

#include "packets.h"
#include "sar_policy.h"
#include "vision.h"

static int failures = 0;
#define CHECK(c)                                              \
  do {                                                        \
    if (!(c)) {                                               \
      printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c);      \
      failures++;                                             \
    }                                                         \
  } while (0)

static const float DT = 1.0f / 6.0f;

static sar::Detection det(float e, float n, float conf = 0.9f, float size = 1.0f) {
  sar::Detection d = {};
  d.east_m = e;
  d.north_m = n;
  d.conf = conf;
  d.size_m = size;
  return d;
}

static void print_pkt(const char* name, const uint8_t* b, size_t n) {
  printf("PKT %s ", name);
  for (size_t i = 0; i < n; i++) printf("%02x", b[i]);
  printf("\n");
}

static void test_packets() {
  uint8_t b[PKT_MAX_PAYLOAD];
  PktPerson p = {7, 0, 0.8f, 12.5f, -40.0f, 0.3f, -1.1f, 0.5f, 1.75f};
  size_t n = pkt_detect(b, 1, 9, true, 123.4f, &p, 1);
  CHECK(n == 13);
  print_pkt("detect", b, n);
  n = pkt_hello(b, 1, 0, 33.6844202, 73.0478848, 9, 640, 480);
  print_pkt("hello", b, n);
  n = pkt_roi_info(b, 1, 1, 3, 1, 96, 160, 32, 0, 30, 15, sar::RULE_LIKELY_MEAN, (uint8_t)sar::Reason::UPGRADE, 0.71f, 42.5f);
  CHECK(n == 16);
  print_pkt("roi_info", b, n);
  uint8_t data[200];
  for (int i = 0; i < 200; i++) data[i] = (uint8_t)i;
  n = pkt_roi_tile(b, 1, 2, false, 3, 1, 4, data, 200);
  print_pkt("roi_tile", b, n);
  CHECK(pkt_roi_tile(b, 1, 2, false, 3, 1, 4, data, 251) == 0);
  n = pkt_lost(b, 1, 5, 3, -3.5f, 8.0f, 60.0f);
  print_pkt("lost", b, n);
  n = pkt_describe(b, 1, 6, 3, 0xF800, POSE_LYING);
  CHECK(n == 6);
  print_pkt("describe", b, n);
  PktAck a = {2, 3, 1, 0xFFFF0001u, -120, -12.5f};
  n = pkt_ack(b, 0, 4, &a);
  CHECK(n == 11);
  print_pkt("ack", b, n);
  PktAck back;
  CHECK(pkt_parse_ack(b, n, &back));
  CHECK(back.bitmap == 0xFFFF0001u && back.rssi_dbm == -120 && back.snr_db == -12.5f);
}

static void test_tracker_velocity() {
  sar::Tracker tr;
  sar::Track dropped[4];
  for (int k = 0; k < 30; k++) {
    float t = k * DT;
    sar::Detection d = det(1.0f * t, 0.5f * t);
    tr.update(t, &d, 1, dropped, 4);
  }
  CHECK(tr.count() == 1);
  CHECK(fabsf(tr.at(0).x[2] - 1.0f) < 0.15f);
  CHECK(fabsf(tr.at(0).x[3] - 0.5f) < 0.15f);
}

static void test_two_people() {
  sar::Tracker tr;
  sar::Track dropped[4];
  for (int k = 0; k < 5; k++) {
    sar::Detection d[2] = {det(0, 0), det(20, 5)};
    tr.update(k * DT, d, 2, dropped, 4);
  }
  CHECK(tr.count() == 2);
}

struct Counts {
  int detect = 0, roi = 0, lost = 0;
  sar::Reason last_roi = sar::Reason::NONE;
  uint8_t first_level = 0, last_level = 0, last_rule = 0;
};

// frames: conf/size per frame (conf < 0 = no detection). ack_frame: from this frame on, pending ROIs are acked.
static Counts run(sar::Policy& pol, const float* conf, const float* size, int n, int ack_frame = -1) {
  Counts c;
  sar::Action acts[8];
  for (int k = 0; k < n; k++) {
    if (ack_frame >= 0 && k >= ack_frame)
      for (int id = 1; id < 20; id++)
        if (pol.roi_pending((uint8_t)id)) pol.on_roi_acked((uint8_t)id);
    sar::Detection d = det(0, 0, conf[k], size ? size[k] : 1.0f);
    int na = pol.step(k * DT, &d, conf[k] < 0 ? 0 : 1, acts, 8);
    for (int i = 0; i < na; i++) {
      if (acts[i].kind == sar::ActionKind::DETECT) c.detect++;
      if (acts[i].kind == sar::ActionKind::ROI) {
        if (c.roi++ == 0) c.first_level = acts[i].level;
        c.last_roi = acts[i].reason;
        c.last_level = acts[i].level;
        c.last_rule = acts[i].rule;
      }
      if (acts[i].kind == sar::ActionKind::LOST) c.lost++;
    }
  }
  return c;
}

static void test_policy() {
  {  // one 80% frame is not enough (the chair on 11 Dec scored that)
    sar::Policy pol;
    float conf[] = {0.8f, -1, -1, -1};
    Counts c = run(pol, conf, nullptr, 4);
    CHECK(c.roi == 0 && c.detect == 0);
  }
  {  // steady 55%: possible only, one low-quality picture
    sar::Policy pol;
    float conf[] = {0.55f, 0.55f, 0.55f, 0.55f, 0.55f, 0.55f, 0.55f, 0.55f};
    Counts c = run(pol, conf, nullptr, 8, 3);
    CHECK(c.roi == 1 && c.first_level == sar::LEVEL_POSSIBLE);
  }
  {  // possible, then likely: a second, better picture
    sar::Policy pol;
    float conf[] = {0.55f, 0.55f, 0.55f, 0.75f, 0.75f, 0.75f, 0.75f, 0.75f, 0.75f};
    Counts c = run(pol, conf, nullptr, 9, 3);
    CHECK(c.roi == 2 && c.first_level == sar::LEVEL_POSSIBLE && c.last_level == sar::LEVEL_LIKELY &&
          c.last_roi == sar::Reason::UPGRADE);
  }
  {  // one 90% frame waits for a second
    sar::Policy pol;
    float conf[] = {0.9f, 0.9f};
    CHECK(run(pol, conf, nullptr, 1).roi == 0);
    Counts c = run(pol, conf, nullptr, 1);
    CHECK(c.roi == 1 && c.detect == 1 && c.first_level == sar::LEVEL_LIKELY && c.last_rule == sar::RULE_LIKELY_STRONG);
  }
  {  // scattered sightings do not add up, nor do 54% frames with hidden 38% ones between them
    sar::Policy a, b;
    float far_apart[] = {0.6f, -1, -1, -1, 0.6f, -1, -1, -1, 0.6f, -1, -1, -1};
    float uncertain[] = {0.54f, 0.38f, 0.54f, 0.38f, 0.54f, 0.38f};
    CHECK(run(a, far_apart, nullptr, 12).roi == 0);
    CHECK(run(b, uncertain, nullptr, 6).roi == 0);
  }
  {  // 45% never sends
    sar::Policy pol;
    float conf[10];
    for (float& x : conf) x = 0.45f;
    Counts c = run(pol, conf, nullptr, 10);
    CHECK(c.roi == 0 && c.detect == 0);
  }
  {
    sar::PolicyConfig cfg;
    cfg.update_every = 6;
    sar::Policy pol(cfg);
    float conf[30];
    for (float& x : conf) x = 0.9f;
    Counts c = run(pol, conf, nullptr, 30, 2);
    CHECK(c.roi == 1);
    CHECK(c.detect >= 4 && c.detect <= 6);
  }
  {
    sar::PolicyConfig cfg;
    cfg.roi_ack_timeout_s = 1.0f;
    sar::Policy pol(cfg);
    float conf[12];
    for (float& x : conf) x = 0.9f;
    Counts c = run(pol, conf, nullptr, 12);
    CHECK(c.roi == 2 && c.last_roi == sar::Reason::NO_ACK && c.last_level == sar::LEVEL_LIKELY);
  }
  {
    sar::Policy pol;
    float conf[] = {0.86f, 0.86f, 0.86f, 0.99f};
    float size[] = {1.0f, 1.0f, 1.0f, 2.2f};
    Counts c = run(pol, conf, size, 4, 2);
    CHECK(c.roi == 2 && c.last_roi == sar::Reason::BETTER_VIEW);
  }
  {
    sar::PolicyConfig cfg;
    cfg.max_misses = 3;
    sar::Policy pol(cfg);
    float conf[] = {0.9f, 0.9f, -1, -1, -1, -1, -1, -1};
    Counts c = run(pol, conf, nullptr, 8, 2);
    CHECK(c.lost == 1);
  }
  {
    sar::PolicyConfig cfg;
    cfg.max_misses = 3;
    sar::Policy pol(cfg);
    float conf[] = {0.55f, 0.55f, -1, -1, -1, -1, -1, -1};
    Counts c = run(pol, conf, nullptr, 8);
    CHECK(c.lost == 0);
  }
  {
    sar::PolicyConfig cfg;
    cfg.roi_ack_timeout_s = 0.5f;
    cfg.max_roi_retries = 2;
    sar::Policy pol(cfg);
    float conf[30];
    for (float& x : conf) x = 0.9f;
    Counts c = run(pol, conf, nullptr, 30);
    CHECK(c.roi == 3);
  }
  {
    sar::PolicyConfig cfg;
    cfg.roi_ack_timeout_s = 1.0f;
    sar::Policy pol(cfg);
    sar::Action acts[8];
    sar::Detection d = det(0, 0, 0.9f);
    CHECK(pol.step(-0.2f, &d, 1, acts, 8) == 0);
    CHECK(pol.step(0.0f, &d, 1, acts, 8) == 2);
    pol.on_roi_sent(1, 3.0f);
    CHECK(pol.step(3.5f, &d, 1, acts, 8) == 0);
    int n = pol.step(4.1f, &d, 1, acts, 8);
    bool roi = false;
    for (int i = 0; i < n; i++) roi |= acts[i].kind == sar::ActionKind::ROI;
    CHECK(roi);
  }
  CHECK(sar::choose_sf(5.0f) == 7);
  CHECK(sar::choose_sf(-6.0f) == 8);
  CHECK(sar::choose_sf(-9.0f) == 9);
  CHECK(sar::choose_sf(-30.0f) == 12);
}

static void fill(uint8_t* img, int w, int x0, int y0, int bw, int bh, int r, int g, int b) {
  uint16_t v = (uint16_t)(((r * 31 / 255) << 11) | ((g * 63 / 255) << 5) | (b * 31 / 255));
  for (int y = y0; y < y0 + bh; y++)
    for (int x = x0; x < x0 + bw; x++) {
      img[(y * w + x) * 2] = v >> 8;
      img[(y * w + x) * 2 + 1] = v & 0xFF;
    }
}

static void test_vision() {
  int s[8];
  int n = vision::tile_starts(640, 352, 32, s, 8);
  CHECK(n == 2 && s[0] == 0 && s[1] == 288);
  n = vision::tile_starts(480, 272, 32, s, 8);
  CHECK(n == 2 && s[0] == 0 && s[1] == 208);
  n = vision::tile_starts(200, 224, 32, s, 8);
  CHECK(n == 1 && s[0] == 0);

  vision::Box b[3] = {{0, 0, 10, 10, 0.5f}, {1, 1, 10, 10, 0.9f}, {50, 50, 10, 10, 0.4f}};
  n = vision::merge_boxes(b, 3, 0.5f);
  CHECK(n == 2 && b[0].conf == 0.9f && b[1].conf == 0.4f);

  vision::Box q[3] = {{0, 0, 320, 240, 0.9f}, {40, 40, 60, 80, 0.7f}, {320, 0, 320, 240, 0.6f}};
  n = vision::drop_contained(q, 3, 0.6f);  // the patch lies in the first quarter; the other quarter stays
  CHECK(n == 2 && q[0].conf == 0.9f && q[1].conf == 0.6f);

  {  // one-pass detector grid: one sure cell becomes one box in frame px, the rest stay below the threshold
    int8_t g[2 * 2 * 5];
    for (int i = 0; i < 4; i++) {
      int8_t* v = g + i * 5;
      v[0] = -50;  // logit -5 at scale 0.1
      v[1] = v[2] = v[3] = v[4] = 0;
    }
    g[3 * 5 + 0] = 30;  // cell (1,1): logit 3 -> 0.95; offsets 0.5; w = h = anchor
    vision::GridHead head = {2, 2, 8, 16.0f, 0.1f, 0};
    vision::Box out[4];
    int k = vision::decode_grid(g, head, 0.35f, 4.0f, 4.0f, 640, 480, out, 0, 4);
    CHECK(k == 1);
    if (k == 1) CHECK(out[0].x == 16 && out[0].y == 16 && out[0].w == 64 && out[0].h == 64 && fabsf(out[0].conf - 0.9526f) < 0.01f);
    CHECK(vision::decode_grid(g, head, 0.96f, 4.0f, 4.0f, 640, 480, out, 0, 4) == 0);
    for (int i = 0; i < 4; i++) out[i] = {0, 0, 8, 8, 0.4f + 0.01f * i};  // full of weaker boxes
    CHECK(vision::decode_grid(g, head, 0.35f, 4.0f, 4.0f, 640, 480, out, 4, 4) == 4);
    CHECK(out[0].conf > 0.9f && out[0].w == 64 && out[1].conf == 0.41f);  // the weakest (0.40) was replaced
    vision::GridHead raised = {2, 2, 8, 16.0f, 0.1f, 0, 6.0f};  // offset: logit -5 + 6 = 1 -> 0.73
    CHECK(vision::decode_grid(g, raised, 0.35f, 4.0f, 4.0f, 640, 480, out, 0, 4) == 4);
  }

  {  // one grid firing on more than 64 cells (glare, a close body) must not crowd out another grid's sure person
    static int8_t s8[15 * 20 * 5];
    for (int i = 0; i < 15 * 20; i++) {
      int8_t* v = s8 + i * 5;
      v[0] = 10;  // logit 1 -> 0.73, above the cutoff in all 300 cells
      v[1] = v[2] = v[3] = v[4] = 0;
    }
    int8_t s16[2 * 2 * 5] = {0};
    for (int i = 0; i < 4; i++) s16[i * 5] = -50;
    s16[3 * 5] = 40;  // cell (1,1): logit 4 -> 0.98
    vision::GridHead h8 = {20, 15, 8, 16.0f, 0.1f, 0}, h16 = {2, 2, 16, 48.0f, 0.1f, 0};
    vision::Box raw[64];
    int k = vision::decode_grid(s8, h8, 0.35f, 4.0f, 4.0f, 640, 480, raw, 0, 64);
    CHECK(k == 64);
    k = vision::decode_grid(s16, h16, 0.35f, 4.0f, 4.0f, 640, 480, raw, k, 64);
    CHECK(k == 64);
    int strong = 0;
    for (int i = 0; i < k; i++)
      if (raw[i].conf > 0.97f && raw[i].w == 192 && raw[i].h == 192) strong++;
    CHECK(strong == 1);
    // and the other order: the sure box first, then the flood of weaker cells
    k = vision::decode_grid(s16, h16, 0.35f, 4.0f, 4.0f, 640, 480, raw, 0, 64);
    k = vision::decode_grid(s8, h8, 0.35f, 4.0f, 4.0f, 640, 480, raw, k, 64);
    strong = 0;
    for (int i = 0; i < k; i++)
      if (raw[i].conf > 0.97f) strong++;
    CHECK(k == 64 && strong == 1);
  }

  static uint8_t img[160 * 120 * 2];
  vision::SaliencyConfig cfg;
  vision::Box out[4];
  fill(img, 160, 0, 0, 160, 120, 120, 90, 60);  // muddy flood water
  CHECK(vision::saliency_detect(img, 160, 120, cfg, out, 4) == 0);
  fill(img, 160, 64, 40, 16, 24, 230, 40, 30);   // red jacket
  n = vision::saliency_detect(img, 160, 120, cfg, out, 4);
  CHECK(n == 1);
  if (n == 1) {
    CHECK(out[0].x <= 64 && out[0].y <= 40 && out[0].x + out[0].w >= 80 && out[0].y + out[0].h >= 64);
    CHECK(out[0].conf >= 0.4f && out[0].conf <= 0.55f);
  }
  fill(img, 160, 0, 0, 160, 120, 120, 90, 60);
  fill(img, 160, 0, 0, 80, 120, 200, 200, 210);  // half the frame is a roof: too big, not a person
  CHECK(vision::saliency_detect(img, 160, 120, cfg, out, 4) == 0);

  // clothing colour: red jacket on muddy water, box with background at its edges
  fill(img, 160, 0, 0, 160, 120, 120, 90, 60);
  fill(img, 160, 60, 30, 20, 40, 230, 40, 30);
  uint16_t c = vision::dominant_colour(img, 160, 120, 55, 25, 30, 50);
  CHECK((c >> 11) * 255 / 31 > 180 && ((c >> 5) & 0x3F) * 255 / 63 < 80);  // red
  fill(img, 160, 60, 30, 20, 40, 235, 235, 235);  // white shirt: neutral tone
  c = vision::dominant_colour(img, 160, 120, 55, 25, 30, 50);
  CHECK((c >> 11) * 255 / 31 > 180 && (c & 0x1F) * 255 / 31 > 180);
  CHECK(vision::dominant_colour(img, 160, 120, 200, 200, 10, 10) == 0);  // box outside the image
  CHECK(vision::pose_from_box(20, 50) == 1 && vision::pose_from_box(50, 20) == 2 && vision::pose_from_box(40, 40) == 0);
}

int main() {
  test_vision();
  test_packets();
  test_tracker_velocity();
  test_two_people();
  test_policy();
  printf(failures ? "RESULT FAIL %d\n" : "RESULT OK %d\n", failures);
  return failures ? 1 : 0;
}
