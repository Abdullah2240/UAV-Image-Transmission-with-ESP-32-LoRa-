// Tracker + send-once policy for the drone node. C++ port of sim/tracker.py and sim/policy.py
// (docs/01 section 6, results in docs/07). No Arduino dependency, so it is unit-tested on the PC
// (firmware/test_host/). Fixed-size arrays only: no heap use per frame.
#pragma once
#include <stddef.h>
#include <stdint.h>

namespace sar {

constexpr int MAX_TRACKS = 16;
constexpr int MAX_DETS = 16;
constexpr int CONF_HISTORY = 10;

struct Detection {
  float east_m, north_m;  // ground position (drone pose already applied)
  float conf;
  float size_m;           // box height on the ground; bigger = better view
  int16_t frame_box[4];   // x, y, w, h in the frame (for cropping the ROI); not used by the tracker
};

struct Track {
  uint8_t id;
  float x[4];     // east, north, vx, vy
  float P[4][4];
  float last_t;
  int hits, misses;
  float confs[CONF_HISTORY];
  int n_confs;
  Detection last_det;
};

class Tracker {
 public:
  Tracker(float gate_m = 5.0f, int max_misses = 6, float meas_sigma_m = 0.5f, float accel_sigma = 0.5f);
  // Advances all tracks to time t and assigns dets. Writes tracks dropped this step to dropped (returns count).
  int update(float t, const Detection* dets, int n_dets, Track* dropped, int max_dropped);
  int count() const { return n_; }
  const Track& at(int i) const { return tracks_[i]; }
  Track* find(uint8_t id);

 private:
  void predict(Track& tr, float t);
  void correct(Track& tr, const Detection& d);
  float gate_, r_, accel_;
  int max_misses_;
  Track tracks_[MAX_TRACKS];
  int n_ = 0;
  uint8_t next_id_ = 1;
};

float sf_floor_db(int sf);
// Fastest spreading factor whose demodulation floor is at least margin_db below the measured SNR.
int choose_sf(float snr_db, float margin_db = 3.0f);

struct PolicyConfig {
  float t_high = 0.6f;
  float t_low = 0.4f;
  int k_hits = 3;
  int n_window = 5;
  int update_every = 6;
  float roi_ack_timeout_s = 1.5f;
  int max_roi_retries = 3;  // NO_ACK resends per person before giving up on pixels
  float better_conf_gain = 0.15f;
  float better_size_ratio = 2.0f;
  int max_misses = 6;
  float gate_m = 5.0f;
};

enum class ActionKind : uint8_t { DETECT, ROI, LOST };
enum class Reason : uint8_t { NONE, NEW, NO_ACK, BETTER_VIEW };

struct Action {
  ActionKind kind;
  Reason reason;
  uint8_t n_ids;
  uint8_t ids[MAX_TRACKS];
  Detection det;  // ROI: the view to crop
};

class Policy {
 public:
  explicit Policy(const PolicyConfig& cfg = PolicyConfig());
  // One camera frame. Writes actions (DETECT first, then ROIs, then LOSTs). Returns the number written.
  int step(float t, const Detection* dets, int n_dets, Action* out, int max_out);
  // Restarts the ACK timer when a (blocking) ROI transmission actually finishes.
  void on_roi_sent(uint8_t track_id, float t_done);
  void on_roi_acked(uint8_t track_id);
  bool roi_pending(uint8_t track_id) const;
  const Tracker& tracker() const { return tracker_; }

 private:
  struct State {
    uint8_t id;
    bool used, confirmed, roi_acked, roi_sent;
    int since_update, retries;
    float roi_sent_t, sent_conf, sent_size;
  };
  State* state(uint8_t id, bool create);
  bool confirms(const Track& tr) const;
  void mark_roi(const Track& tr, State& st, float t);
  PolicyConfig cfg_;
  Tracker tracker_;
  State states_[MAX_TRACKS * 2];
};

}  // namespace sar
