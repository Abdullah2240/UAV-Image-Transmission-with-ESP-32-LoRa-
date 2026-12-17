// Drone node. Every frame: detect people -> ground positions -> tracker + send-once policy (lib/sar_policy, the
// algorithm from docs/01 section 6, simulated in docs/07) -> DETECT metadata, ROI pixels (once per person, ACKed,
// missing tiles resent), LOST. ROI quality follows the SNR the ground reports in each ACK.
#include <Arduino.h>
#include <math.h>

#include "board_config.h"
#include "camera.h"
#include "detector.h"
#include "lora_link.h"
#include "packets.h"
#include "pose.h"
#include "roi_codec.h"
#include "sar_policy.h"
#include "vision.h"
#include "camlog.h"  // last: routes Serial to the camera log

CamLog camlog;

#define MAX_FRAME_DETS 8
#define HDR_MAX 1024
#define MIN_QUALITY 5

static uint8_t seq = 0;
static uint8_t roi_id = 0;
// Picture modes (docs/11): JPEG quality and person height per certainty level [none, possible, likely].
//   0 saver, 1 balanced (default), 2 detail. The link can only lower the quality (see link_quality).
#ifndef PICTURE_MODE
#define PICTURE_MODE 1
#endif
static const uint8_t MODE_Q[3][3] = {{0, 15, 30}, {0, 20, 40}, {0, 30, 40}};
static const uint8_t MODE_PX[3][3] = {{48, 48, 48}, {48, 48, 48}, {48, 48, 96}};
static uint8_t link_quality = 100;  // upper limit from the SNR the ground reports; 100 = no limit
static bool hdr_known[101] = {false};  // per quality: ground already has the JPEG header
static uint8_t pkt[PKT_MAX_PAYLOAD];
static uint8_t tiles[ROI_MAX_TILES][PKT_MAX_TILE_DATA];
static size_t tile_len[ROI_MAX_TILES];
static uint32_t airtime_ms_total = 0;
static sar::Policy policy;

static void send(size_t len, const char* what) {
  if (len == 0) {
    Serial.printf("encode failed: %s\n", what);
    return;
  }
  uint32_t t = link_airtime_us(len) / 1000;
  int16_t st = link_send(pkt, len);
  airtime_ms_total += t;
  Serial.printf("-> %-8s %3u B %4lu ms st=%d\n", what, (unsigned)len, (unsigned long)t, st);  // not "TX": see LINE.md
  seq++;
}

// Waits for the ACK of packet ack_seq. For tile ACKs pass the ROI's track/roi: an ACK about another ROI is ignored.
// Use 0xFF/0xFF for packets that are not tiles.
static bool wait_ack(uint8_t ack_seq, PktAck* a, uint8_t track = 0xFF, uint8_t roi = 0xFF) {
  uint8_t rx[PKT_MAX_PAYLOAD];
  RxInfo info;
  uint32_t t0 = millis();
  while (millis() - t0 < ACK_TIMEOUT_MS) {
    int16_t n = link_wait(rx, sizeof(rx), &info, ACK_TIMEOUT_MS - (millis() - t0));
    if (n == 0) return false;  // timeout
    if (n < 0) continue;       // CRC/header error from noise: keep listening
    if (pkt_parse_ack(rx, (size_t)n, a) && a->acked_seq == ack_seq && a->track == track && a->roi == roi) {
      Serial.printf("ACK seq=%u bitmap=%08lx ground rssi=%d snr=%.2f (recommended SF%d)\n", ack_seq,
                    (unsigned long)a->bitmap, a->rssi_dbm, a->snr_db, sar::choose_sf(a->snr_db));
      return true;
    }
  }
  return false;
}

// Sends the JPEG header in parts, each ACKed (up to 3 tries). Returns true when the ground has every part.
static bool send_header(uint8_t q, const uint8_t* hdr, size_t hdr_len) {
  uint8_t parts = (hdr_len + PKT_MAX_HDR_DATA - 1) / PKT_MAX_HDR_DATA;
  for (uint8_t p = 0; p < parts; p++) {
    size_t off = (size_t)p * PKT_MAX_HDR_DATA;
    size_t n = hdr_len - off < PKT_MAX_HDR_DATA ? hdr_len - off : PKT_MAX_HDR_DATA;
    bool ok = false;
    for (int attempt = 0; attempt < 3 && !ok; attempt++) {
      uint8_t ack_seq = seq;
      send(pkt_hdr(pkt, NODE_ID, seq, true, q, ROI_TILE, ROI_TILE, 0, p, parts, hdr + off, n), "HDR");
      PktAck a;
      ok = wait_ack(ack_seq, &a);
    }
    if (!ok) return false;
  }
  return true;
}

static uint8_t encode_roi(const Roi& r, uint8_t q, uint8_t* hdr, size_t* hdr_len) {
  for (; q >= MIN_QUALITY; q -= 5) {
    bool ok = true;
    for (int i = 0; i < roi_tiles(r) && ok; i++) {
      tile_len[i] = roi_encode_tile(r, i, q, tiles[i], PKT_MAX_TILE_DATA, i == 0 ? hdr : nullptr, HDR_MAX, hdr_len);
      ok = tile_len[i] > 0;
    }
    if (ok) return q;
  }
  return 0;
}

// Sends one ROI; returns true when the ground confirmed every tile.
static bool send_roi(const Roi& r, uint8_t track, uint8_t level, uint8_t rule, uint8_t reason, float score,
                     float t_taken) {
  static uint8_t hdr[HDR_MAX];
  size_t hdr_len = 0;
  uint8_t want = MODE_Q[PICTURE_MODE][level > 2 ? 2 : level];
  uint8_t q = encode_roi(r, want < link_quality ? want : link_quality, hdr, &hdr_len);
  if (!q) {
    Serial.println("ROI encode failed");
    return false;
  }
  int n = roi_tiles(r);
  size_t bytes = 0;
  for (int i = 0; i < n; i++) bytes += tile_len[i];
  Serial.printf("ROI track %u: %ux%u, %d tiles, q=%u, %u B\n", track, r.w, r.h, n, q, (unsigned)bytes);
  if (!hdr_known[q]) hdr_known[q] = send_header(q, hdr, hdr_len);

  uint32_t missing = n >= 32 ? 0xFFFFFFFFu : ((1u << n) - 1);
  for (int round = 0; round <= MAX_RESEND_ROUNDS && missing; round++) {
    int last = -1;
    for (int i = 0; i < n; i++)
      if (missing >> i & 1) last = i;
    // ROI_INFO again every round: if it was lost, the ground still learns the ROI's size and quality.
    send(pkt_roi_info(pkt, NODE_ID, seq, track, roi_id, r.w, r.h, ROI_TILE, 0, q, (uint8_t)n, rule, reason, score,
                      t_taken),
         "ROI_INFO");
    uint8_t ack_seq = 0;
    for (int i = 0; i < n; i++) {
      if (!(missing >> i & 1)) continue;
      if (i == last) ack_seq = seq;
      send(pkt_roi_tile(pkt, NODE_ID, seq, i == last, track, roi_id, (uint8_t)i, tiles[i], tile_len[i]), "TILE");
    }
    PktAck a;
    if (!wait_ack(ack_seq, &a, track, roi_id)) continue;
    missing &= ~a.bitmap;
    link_quality = a.snr_db >= 5 ? 100 : a.snr_db >= 0 ? 30 : 20;  // weaker link -> fewer bytes
  }
  Serial.printf("ROI %u %s, airtime so far %lu ms\n", roi_id, missing ? "INCOMPLETE" : "complete",
                (unsigned long)airtime_ms_total);
  roi_id++;
  return missing == 0;
}

static const sar::Track* find_track(uint8_t id) {
  for (int i = 0; i < policy.tracker().count(); i++)
    if (policy.tracker().at(i).id == id) return &policy.tracker().at(i);
  return nullptr;
}

static void queue_view(const camera_fb_t* fb, uint8_t id, const Detection& d, float t, const sar::Action& a);
static void improve_views(const camera_fb_t* fb, float t);
static void send_due_views(float t);

#ifndef FRAME_PERIOD_MS
#define FRAME_PERIOD_MS 250  // ~4 frames/s: a person stays in view > 2 s, and the board runs much cooler
#endif

void setup() {
#ifdef CPU_MHZ
  setCpuFrequencyMhz(CPU_MHZ);  // cooler build: less heat, slower detection (frames are spaced out anyway)
#endif
  Serial.begin(115200);
  delay(1500);
  Serial.println("\n== sender (drone) ==");
  Serial.printf("cpu %lu MHz, frame every %d ms\n", (unsigned long)getCpuFrequencyMhz(), FRAME_PERIOD_MS);
  {
    static const char* const MODE_NAME[3] = {"saver", "balanced", "detail"};
    sar::PolicyConfig pc;
    Serial.printf("picture mode %s: possible q%u %upx, likely q%u %upx\n", MODE_NAME[PICTURE_MODE],
                  MODE_Q[PICTURE_MODE][1], MODE_PX[PICTURE_MODE][1], MODE_Q[PICTURE_MODE][2], MODE_PX[PICTURE_MODE][2]);
    Serial.printf("levels: possible = seen in %d of %d frames, mean >= %.2f; likely = seen in %d of %d, mean >= %.2f, "
                  "or %d of %d >= %.2f\n", pc.possible_seen, pc.window, pc.possible_mean, pc.likely_seen, pc.window,
                  pc.likely_mean, pc.strong_hits, pc.strong_window, pc.strong_conf);
  }
  esp_err_t ce = camera_begin();
  Serial.printf("camera: %s\n", ce == ESP_OK ? "ok" : esp_err_to_name(ce));
  int16_t rs = link_begin();
  Serial.printf("radio: %d (0 = ok) @ %.1f MHz SF%d\n", rs, LORA_FREQ_MHZ, LORA_SF);
  if (ce != ESP_OK || rs != 0) {
    Serial.println("init failed, check board_config.h pins");
    while (true) delay(1000);
  }
  camera_fb_t* fb = camera_grab();
  uint16_t fw = fb ? fb->width : 0, fh = fb ? fb->height : 0;
  if (fb) camera_release(fb);
  for (int attempt = 0; attempt < 5; attempt++) {
    uint8_t ack_seq = seq;
    send(pkt_hello(pkt, NODE_ID, seq, HOME_LAT, HOME_LON, LORA_SF, fw, fh), "HELLO");
    PktAck a;
    if (wait_ack(ack_seq, &a)) break;
    Serial.println("no ACK for HELLO (is the ground node on?), retrying");
  }
}


void loop() {
  static uint32_t last_frame = 0;
  uint32_t wait = millis() - last_frame;
  if (wait < FRAME_PERIOD_MS) delay(FRAME_PERIOD_MS - wait);
  last_frame = millis();
  camera_fb_t* fb = camera_grab();
  if (!fb) {
    Serial.println("capture failed");
    delay(100);
    return;
  }
  float t = millis() / 1000.0f;
  Detection det[MAX_FRAME_DETS];
  static uint32_t frame_no = 0;
  uint32_t t_det = millis();
  int nd = detect_people(fb, det, MAX_FRAME_DETS);
  Serial.printf("frame %lu: %d person box(es) in %lu ms", (unsigned long)++frame_no, nd, (unsigned long)(millis() - t_det));
  for (int i = 0; i < nd; i++) Serial.printf(" [%d,%d %dx%d %.2f]", det[i].x, det[i].y, det[i].w, det[i].h, det[i].conf);
  Serial.println();

  // Image boxes -> ground positions (camera pointing down, rotated by heading).
  Pose pose = get_pose();
  float gsd = 2.0f * pose.alt_m * tanf(POSE_HFOV_DEG * 0.5f * (float)M_PI / 180.0f) / fb->width;
  float hs = sinf(pose.heading_deg * (float)M_PI / 180.0f), hc = cosf(pose.heading_deg * (float)M_PI / 180.0f);
  sar::Detection sd[MAX_FRAME_DETS];
  for (int i = 0; i < nd; i++) {
    float right = ((det[i].x + det[i].w / 2.0f) - fb->width / 2.0f) * gsd;
    float up = (fb->height / 2.0f - (det[i].y + det[i].h / 2.0f)) * gsd;
    sd[i] = {};
    sd[i].east_m = pose.east_m + right * hc + up * hs;
    sd[i].north_m = pose.north_m - right * hs + up * hc;
    sd[i].conf = det[i].conf;
    sd[i].size_m = det[i].h * gsd;
    sd[i].frame_box[0] = (int16_t)det[i].x;
    sd[i].frame_box[1] = (int16_t)det[i].y;
    sd[i].frame_box[2] = (int16_t)det[i].w;
    sd[i].frame_box[3] = (int16_t)det[i].h;
  }

  sar::Action acts[MAX_FRAME_DETS + 2];
  int na = policy.step(t, sd, nd, acts, MAX_FRAME_DETS + 2);
  static const char* const LEVEL_NAME[3] = {"none", "POSSIBLE", "LIKELY"};
  static const char* const RULE_NAME[4] = {"no rule", "possible average", "likely average", "very sure twice"};
  for (int i = 0; i < policy.tracker().count(); i++) {  // every track: what the policy thinks of it now
    const sar::Track& tr = policy.tracker().at(i);
    sar::Evidence ev = policy.evaluate(tr);
    Serial.printf("  track %u: seen %d, missed %d, last %.2f, score %.2f, evidence %s (%s), reported %s, at E%+.1f N%+.1f m\n",
                  tr.id, tr.hits, tr.misses, tr.last_det.conf, ev.score, LEVEL_NAME[ev.level], RULE_NAME[ev.rule],
                  LEVEL_NAME[policy.level_of(tr.id)], tr.x[0], tr.x[1]);
  }
  static const char* const REASON_NAME[] = {"-", "new", "no_ack", "better_view", "upgrade"};
  for (int i = 0; i < na; i++) {
    const sar::Action& a = acts[i];
    if (a.kind == sar::ActionKind::DETECT) Serial.printf("  decide: DETECT for %u person(s)\n", a.n_ids);
    else if (a.kind == sar::ActionKind::ROI)
      Serial.printf("  decide: PICTURE of track %u, %s, rule %s at %.2f, reason %s\n", a.ids[0],
                    LEVEL_NAME[a.level > 2 ? 2 : a.level], RULE_NAME[a.rule & 3], a.score, REASON_NAME[(int)a.reason]);
    else Serial.printf("  decide: LOST track %u\n", a.ids[0]);
  }

  // The pictures the policy asked for are cropped while the frame is still held.
  for (int i = 0; i < na; i++) {
    if (acts[i].kind != sar::ActionKind::ROI) continue;
    const sar::Detection& sd_ = acts[i].det;
    Detection d = {(uint16_t)sd_.frame_box[0], (uint16_t)sd_.frame_box[1], (uint16_t)sd_.frame_box[2],
                   (uint16_t)sd_.frame_box[3], sd_.conf};
    queue_view(fb, acts[i].ids[0], d, t, acts[i]);
  }
#ifdef BEST_VIEW_MS
  improve_views(fb, t);
#endif
  camera_release(fb);

  for (int i = 0; i < na; i++) {
    const sar::Action& a = acts[i];
    if (a.kind == sar::ActionKind::DETECT) {
      PktPerson p[PKT_MAX_PEOPLE];
      size_t np = 0;
      for (int k = 0; k < a.n_ids && np < PKT_MAX_PEOPLE; k++) {
        const sar::Track* tr = find_track(a.ids[k]);
        if (!tr) continue;
        p[np] = {};
        p[np].track = tr->id;
        p[np].cls = policy.level_of(tr->id);  // class nibble = certainty level (1 possible, 2 likely)
        p[np].conf = policy.evaluate(*tr).score;  // what the rules judge, not just the last frame
        p[np].east_m = tr->x[0];
        p[np].north_m = tr->x[1];
        p[np].vx = tr->x[2];
        p[np].vy = tr->x[3];
        p[np].w_m = tr->last_det.size_m * 0.4f;
        p[np].h_m = tr->last_det.size_m;
        np++;
      }
      if (np) send(pkt_detect(pkt, NODE_ID, seq, false, t, p, np), "DETECT");
    } else if (a.kind == sar::ActionKind::LOST) {
      send(pkt_lost(pkt, NODE_ID, seq, a.ids[0], a.det.east_m, a.det.north_m, t), "LOST");
    }
  }
  send_due_views(t);
}

// ---------------------------------------------------------------- pictures
// A picture request waits in a slot. Without BEST_VIEW_MS it is sent in the same frame (original behaviour).
// With BEST_VIEW_MS the person is watched for that long and the clearest view (highest model confidence) is sent:
// the same bytes on air, a better picture. The policy's ACK timer is held while we watch.
struct ViewSlot {
  bool used;
  uint8_t id;
  Roi roi;
  uint8_t level, rule, reason;  // why the policy asked for this picture
  float score;
  float conf;
  float t_taken;  // camera time of the frame this picture was cut from
  uint16_t colour;
  uint8_t pose;
  uint32_t due_ms;
};
static ViewSlot views[4];

static ViewSlot* find_view(uint8_t id) {
  for (auto& v : views)
    if (v.used && v.id == id) return &v;
  return nullptr;
}

static void queue_view(const camera_fb_t* fb, uint8_t id, const Detection& d, float t, const sar::Action& a) {
  const uint8_t level = a.level;
  if (ViewSlot* w = find_view(id)) {  // already watching this person
    if (level > w->level) {           // became likely while still choosing: send one better picture instead
      Roi up = {};
      if (roi_extract(fb, d, &up, MODE_PX[PICTURE_MODE][level])) {
        roi_free(&w->roi);
        w->roi = up;
        w->conf = d.conf;
        w->t_taken = t;
      }
      w->level = level;
      w->rule = a.rule;  // the reason stays: no picture of this person has gone out yet
      w->score = a.score;
    }
    return;
  }
  ViewSlot* v = nullptr;
  for (auto& s : views)
    if (!s.used) {
      v = &s;
      break;
    }
  if (!v || !roi_extract(fb, d, &v->roi, MODE_PX[PICTURE_MODE][level])) return;
  v->used = true;
  v->level = level;
  v->rule = a.rule;
  v->reason = (uint8_t)a.reason;
  v->score = a.score;
  v->id = id;
  v->conf = d.conf;
  v->t_taken = t;
  v->colour = vision::dominant_colour(fb->buf, fb->width, fb->height, d.x, d.y, d.w, d.h);
  v->pose = vision::pose_from_box(d.w, d.h);
#ifdef BEST_VIEW_MS
  v->due_ms = millis() + BEST_VIEW_MS;
  Serial.printf("watching track %u for the best view (conf %.2f)\n", id, d.conf);
#else
  v->due_ms = millis();
#endif
}

#ifdef BEST_VIEW_MS
static void improve_views(const camera_fb_t* fb, float t) {
  for (auto& v : views) {
    if (!v.used) continue;
    policy.on_roi_sent(v.id, t);  // still choosing: the ACK timer must not run out meanwhile
    const sar::Track* tr = find_track(v.id);
    if (!tr || tr->misses != 0 || tr->last_det.conf <= v.conf) continue;
    const sar::Detection& sd_ = tr->last_det;
    Detection d = {(uint16_t)sd_.frame_box[0], (uint16_t)sd_.frame_box[1], (uint16_t)sd_.frame_box[2],
                   (uint16_t)sd_.frame_box[3], sd_.conf};
    Roi better = {};
    if (!roi_extract(fb, d, &better, MODE_PX[PICTURE_MODE][v.level])) continue;
    roi_free(&v.roi);
    v.roi = better;
    v.conf = d.conf;
    v.t_taken = t;
    v.colour = vision::dominant_colour(fb->buf, fb->width, fb->height, d.x, d.y, d.w, d.h);
    v.pose = vision::pose_from_box(d.w, d.h);
    Serial.printf("track %u: better view (conf %.2f)\n", v.id, d.conf);
  }
}
#endif

static void send_due_views(float t) {
  for (auto& v : views) {
    if (!v.used || (int32_t)(millis() - v.due_ms) < 0) continue;
#ifdef SEND_DESCRIBE
    Serial.printf("describe track %u: colour #%02x%02x%02x, pose %s\n", v.id, (v.colour >> 11) * 255 / 31,
                  ((v.colour >> 5) & 0x3F) * 255 / 63, (v.colour & 0x1F) * 255 / 31,
                  v.pose == 1 ? "upright" : v.pose == 2 ? "lying" : "unclear");
    send(pkt_describe(pkt, NODE_ID, seq, v.id, v.colour, v.pose), "DESCRIBE");
#endif
    bool complete = send_roi(v.roi, v.id, v.level, v.rule, v.reason, v.score, v.t_taken);
    (void)t;
#ifdef USE_STUB_DETECTOR
    // Snapshot mode: one picture per boot, then camera off + deep sleep so the sensor does not heat up.
    // A reset (base board RTS / RESET button) takes the next picture.
    {  // also send the full view once (wired test only), so the operator can see the framing
      camera_fb_t* full = esp_camera_fb_get();
      if (full) {
        static const char hx[] = "0123456789abcdef";
        Serial.print("JPG ");
        for (size_t k = 0; k < full->len; k++) {
          Serial.write(hx[full->buf[k] >> 4]);
          Serial.write(hx[full->buf[k] & 0xF]);
        }
        Serial.println();
        esp_camera_fb_return(full);
      }
    }
    Serial.println("picture sent, camera off, sleeping");
    Serial.flush();
    esp_camera_deinit();
    if (CAM_PWDN >= 0) {
      pinMode(CAM_PWDN, OUTPUT);
      digitalWrite(CAM_PWDN, HIGH);  // sensor power-down
    }
    esp_deep_sleep_start();
#endif
    policy.on_roi_sent(v.id, millis() / 1000.0f);  // ACK timer starts when sending really ended
    if (complete) policy.on_roi_acked(v.id);
    roi_free(&v.roi);
    v.used = false;
  }
}
