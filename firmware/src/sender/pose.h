// Drone pose used to turn image boxes into ground positions. Phase 1-4: fixed values from here.
// Wire a GPS (e.g. NMEA over UART) + barometer later and fill get_pose() from them.
#pragma once

struct Pose {
  float east_m, north_m;  // drone position relative to the HELLO origin
  float alt_m;            // height above ground
  float heading_deg;      // 0 = image top points north
};

#define POSE_ALT_M 30.0f
#define POSE_HFOV_DEG 55.0f   // docs/02 section A
#define HOME_LAT 33.6844      // placeholder origin; replace with the first GPS fix
#define HOME_LON 73.0479

inline Pose get_pose() { return Pose{0.0f, 0.0f, POSE_ALT_M, 0.0f}; }
