#include "sar_policy.h"

#include <math.h>
#include <string.h>

namespace sar {

// ------------------------------------------------------------------ tracker

Tracker::Tracker(float gate_m, int max_misses, float meas_sigma_m, float accel_sigma)
    : gate_(gate_m), r_(meas_sigma_m * meas_sigma_m), accel_(accel_sigma), max_misses_(max_misses) {}

Track* Tracker::find(uint8_t id) {
  for (int i = 0; i < n_; i++)
    if (tracks_[i].id == id) return &tracks_[i];
  return nullptr;
}

void Tracker::predict(Track& tr, float t) {
  float dt = t - tr.last_t;
  if (dt <= 0) return;
  tr.x[0] += dt * tr.x[2];
  tr.x[1] += dt * tr.x[3];
  // P = F P F^T + Q, F = [[I, dt I], [0, I]]
  float F[4][4] = {{1, 0, dt, 0}, {0, 1, 0, dt}, {0, 0, 1, 0}, {0, 0, 0, 1}};
  float FP[4][4] = {}, N[4][4] = {};
  for (int i = 0; i < 4; i++)
    for (int j = 0; j < 4; j++)
      for (int k = 0; k < 4; k++) FP[i][j] += F[i][k] * tr.P[k][j];
  for (int i = 0; i < 4; i++)
    for (int j = 0; j < 4; j++)
      for (int k = 0; k < 4; k++) N[i][j] += FP[i][k] * F[j][k];
  float g[4][2] = {{dt * dt / 2, 0}, {0, dt * dt / 2}, {dt, 0}, {0, dt}};
  float a2 = accel_ * accel_;
  for (int i = 0; i < 4; i++)
    for (int j = 0; j < 4; j++) N[i][j] += (g[i][0] * g[j][0] + g[i][1] * g[j][1]) * a2;
  memcpy(tr.P, N, sizeof(N));
  tr.last_t = t;
}

void Tracker::push_conf(Track& tr, float conf) {
  if (tr.n_confs == CONF_HISTORY) {
    memmove(tr.confs, tr.confs + 1, sizeof(float) * (CONF_HISTORY - 1));
    tr.n_confs--;
  }
  tr.confs[tr.n_confs++] = conf;
}

void Tracker::correct(Track& tr, const Detection& d) {
  // H picks the first two states. S = P[0:2,0:2] + R ; K = P[:,0:2] S^-1
  float s00 = tr.P[0][0] + r_, s01 = tr.P[0][1], s10 = tr.P[1][0], s11 = tr.P[1][1] + r_;
  float det = s00 * s11 - s01 * s10;
  float i00 = s11 / det, i01 = -s01 / det, i10 = -s10 / det, i11 = s00 / det;
  float K[4][2];
  for (int i = 0; i < 4; i++) {
    K[i][0] = tr.P[i][0] * i00 + tr.P[i][1] * i10;
    K[i][1] = tr.P[i][0] * i01 + tr.P[i][1] * i11;
  }
  float y0 = d.east_m - tr.x[0], y1 = d.north_m - tr.x[1];
  for (int i = 0; i < 4; i++) tr.x[i] += K[i][0] * y0 + K[i][1] * y1;
  float N[4][4];
  for (int i = 0; i < 4; i++)
    for (int j = 0; j < 4; j++) N[i][j] = tr.P[i][j] - (K[i][0] * tr.P[0][j] + K[i][1] * tr.P[1][j]);
  memcpy(tr.P, N, sizeof(N));
  tr.hits++;
  tr.misses = 0;
  push_conf(tr, d.conf);
  tr.last_det = d;
}

int Tracker::update(float t, const Detection* dets, int n_dets, Track* dropped, int max_dropped) {
  for (int i = 0; i < n_; i++) predict(tracks_[i], t);
  bool t_used[MAX_TRACKS] = {}, d_used[MAX_DETS] = {};
  if (n_dets > MAX_DETS) n_dets = MAX_DETS;
  // Greedy global nearest-pair assignment inside the gate (equals Hungarian for well-separated people).
  while (true) {
    float best = gate_;
    int bi = -1, bj = -1;
    for (int i = 0; i < n_; i++) {
      if (t_used[i]) continue;
      for (int j = 0; j < n_dets; j++) {
        if (d_used[j]) continue;
        float d = hypotf(tracks_[i].x[0] - dets[j].east_m, tracks_[i].x[1] - dets[j].north_m);
        if (d <= best) {
          best = d;
          bi = i;
          bj = j;
        }
      }
    }
    if (bi < 0) break;
    correct(tracks_[bi], dets[bj]);
    t_used[bi] = d_used[bj] = true;
  }
  for (int i = 0; i < n_; i++)
    if (!t_used[i]) {
      tracks_[i].misses++;
      push_conf(tracks_[i], 0.0f);
    }
  for (int j = 0; j < n_dets; j++) {
    if (d_used[j] || n_ >= MAX_TRACKS) continue;
    Track& tr = tracks_[n_++];
    memset(&tr, 0, sizeof(tr));
    tr.id = next_id_++;
    if (next_id_ == 0) next_id_ = 1;  // 0 never used as an id
    tr.x[0] = dets[j].east_m;
    tr.x[1] = dets[j].north_m;
    tr.P[0][0] = tr.P[1][1] = 1.0f;
    tr.P[2][2] = tr.P[3][3] = 4.0f;
    tr.last_t = t;
    tr.hits = 1;
    tr.confs[0] = dets[j].conf;
    tr.n_confs = 1;
    tr.last_det = dets[j];
  }
  int nd = 0, keep = 0;
  for (int i = 0; i < n_; i++) {
    if (tracks_[i].misses > max_misses_) {
      if (nd < max_dropped) dropped[nd++] = tracks_[i];
    } else {
      tracks_[keep++] = tracks_[i];
    }
  }
  n_ = keep;
  return nd;
}

// ------------------------------------------------------------------ spreading factor

float sf_floor_db(int sf) { return -7.5f - 2.5f * (sf - 7); }

int choose_sf(float snr_db, float margin_db) {
  for (int sf = 7; sf <= 12; sf++)
    if (snr_db - sf_floor_db(sf) >= margin_db) return sf;
  return 12;
}

// ------------------------------------------------------------------ policy

Policy::Policy(const PolicyConfig& cfg) : cfg_(cfg), tracker_(cfg.gate_m, cfg.max_misses) {
  memset(states_, 0, sizeof(states_));
}

Policy::State* Policy::state(uint8_t id, bool create) {
  for (auto& s : states_)
    if (s.used && s.id == id) return &s;
  if (!create) return nullptr;
  for (auto& s : states_)
    if (!s.used) {
      memset(&s, 0, sizeof(s));
      s.used = true;
      s.id = id;
      return &s;
    }
  return nullptr;
}

// Counts the last n frames with confidence >= min_conf (and > 0 = seen); *mean is their average.
static int count_last(const Track& tr, int n, float min_conf, float* mean) {
  int hits = 0;
  float s = 0;
  for (int i = tr.n_confs > n ? tr.n_confs - n : 0; i < tr.n_confs; i++)
    if (tr.confs[i] > 0 && tr.confs[i] >= min_conf) {
      hits++;
      s += tr.confs[i];
    }
  *mean = hits ? s / hits : 0.0f;
  return hits;
}

Evidence Policy::evaluate(const Track& tr) const {
  float mean;
  if (count_last(tr, cfg_.strong_window, cfg_.strong_conf, &mean) >= cfg_.strong_hits)
    return {LEVEL_LIKELY, RULE_LIKELY_STRONG, mean};
  int seen = count_last(tr, cfg_.window, 0.0f, &mean);
  if (seen >= cfg_.likely_seen && mean >= cfg_.likely_mean) return {LEVEL_LIKELY, RULE_LIKELY_MEAN, mean};
  if (seen >= cfg_.possible_seen && mean >= cfg_.possible_mean) return {LEVEL_POSSIBLE, RULE_POSSIBLE_MEAN, mean};
  return {LEVEL_NONE, RULE_NONE, mean};
}

uint8_t Policy::level_of(uint8_t id) const {
  for (const auto& s : states_)
    if (s.used && s.id == id) return s.level;
  return LEVEL_NONE;
}

void Policy::mark_roi(const Track& tr, State& st, float t) {
  st.roi_sent = true;
  st.roi_sent_t = t;
  st.roi_acked = false;
  st.sent_conf = tr.last_det.conf;
  st.sent_size = tr.last_det.size_m;
}

void Policy::on_roi_sent(uint8_t id, float t_done) {
  State* st = state(id, false);
  if (st && st->roi_sent) st->roi_sent_t = t_done;
}

void Policy::on_roi_acked(uint8_t id) {
  State* st = state(id, false);
  if (st) st->roi_acked = true;
}

bool Policy::roi_pending(uint8_t id) const {
  for (const auto& s : states_)
    if (s.used && s.id == id) return s.roi_sent && !s.roi_acked;
  return false;
}

int Policy::step(float t, const Detection* dets, int n_dets, Action* out, int max_out) {
  Track dropped[MAX_TRACKS];
  int nd = tracker_.update(t, dets, n_dets, dropped, MAX_TRACKS);
  Action report = {};
  report.kind = ActionKind::DETECT;
  Action rois[MAX_TRACKS];
  int nr = 0;
  for (int i = 0; i < tracker_.count(); i++) {
    const Track& tr = tracker_.at(i);
    if (tr.misses) continue;
    State* st = state(tr.id, true);
    if (!st) continue;
    Evidence ev = evaluate(tr);
    if (ev.level > st->level) {  // first report, or possible -> likely: a (better) picture, sent with a DETECT
      Reason why = st->level == LEVEL_NONE ? Reason::NEW : Reason::UPGRADE;
      st->level = ev.level;
      st->rule = ev.rule;
      st->score = ev.score;
      st->since_update = 0;
      st->retries = 0;
      report.ids[report.n_ids++] = tr.id;
      mark_roi(tr, *st, t);
      rois[nr++] = Action{ActionKind::ROI, why, 1, {tr.id}, tr.last_det, st->level, st->rule, st->score};
      continue;
    }
    if (st->level == LEVEL_NONE) continue;
    if (++st->since_update >= cfg_.update_every) {
      st->since_update = 0;
      report.ids[report.n_ids++] = tr.id;
    }
    const Detection& d = tr.last_det;
    if (!st->roi_acked && st->roi_sent && t - st->roi_sent_t >= cfg_.roi_ack_timeout_s) {
      if (st->retries < cfg_.max_roi_retries) {
        st->retries++;
        mark_roi(tr, *st, t);
        rois[nr++] = Action{ActionKind::ROI, Reason::NO_ACK, 1, {tr.id}, d, st->level, st->rule, st->score};
      }
    } else if (st->level == LEVEL_LIKELY &&
               (d.conf >= st->sent_conf + cfg_.better_conf_gain || d.size_m >= st->sent_size * cfg_.better_size_ratio)) {
      mark_roi(tr, *st, t);
      rois[nr++] = Action{ActionKind::ROI, Reason::BETTER_VIEW, 1, {tr.id}, d, st->level, st->rule, st->score};
    }
  }
  int n = 0;
  if (report.n_ids && n < max_out) out[n++] = report;
  for (int i = 0; i < nr && n < max_out; i++) out[n++] = rois[i];
  for (int i = 0; i < nd; i++) {
    State* st = state(dropped[i].id, false);
    bool was_confirmed = st && st->level != LEVEL_NONE;
    if (st) st->used = false;
    if (was_confirmed && n < max_out) {
      Action lost = {};
      lost.kind = ActionKind::LOST;
      lost.n_ids = 1;
      lost.ids[0] = dropped[i].id;
      lost.det = dropped[i].last_det;
      out[n++] = lost;
    }
  }
  return n;
}

}  // namespace sar
