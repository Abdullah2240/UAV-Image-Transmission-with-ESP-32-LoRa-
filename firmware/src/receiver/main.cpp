// Ground node: forwards every LoRa packet to the PC over USB serial and answers ACK requests itself
// (it knows the RSSI/SNR and the tile bitmap immediately). All decoding happens in ground/ground_station.py.
// Serial line format:  PKT <rssi_dbm> <snr_db> <hex bytes>
#include <Arduino.h>

#include "board_config.h"
#include "lora_link.h"
#include "packets.h"

static uint8_t seq = 0;
static uint8_t cur_track = 0xFF, cur_roi = 0xFF;
static uint32_t bitmap = 0;

static void forward(const uint8_t* b, size_t n, const RxInfo& info) {
  Serial.printf("PKT %.1f %.2f ", info.rssi_dbm, info.snr_db);
  for (size_t i = 0; i < n; i++) Serial.printf("%02x", b[i]);
  Serial.print('\n');
}

// The bitmap belongs to one (track, roi). It follows the ids inside ROI_INFO *and* ROI_TILE, so a lost ROI_INFO
// can never make an ACK report another ROI's tiles; a repeated ROI_INFO for the same ROI keeps the bitmap.
static void select_roi(uint8_t track, uint8_t roi) {
  if (track == cur_track && roi == cur_roi) return;
  cur_track = track;
  cur_roi = roi;
  bitmap = 0;
}

static void track_tiles(const uint8_t* b, size_t n) {
  uint8_t t = pkt_type(b);
  if (t == PKT_ROI_INFO && n >= 4) {
    select_roi(b[2], b[3]);
  } else if (t == PKT_ROI_TILE && n >= 5 && b[4] < PKT_MAX_TILES) {
    select_roi(b[2], b[3]);
    bitmap |= 1u << b[4];
  }
}

static void ack(const uint8_t* b, const RxInfo& info) {
  PktAck a = {};
  a.acked_seq = b[1];
  bool tile = pkt_type(b) == PKT_ROI_TILE;
  a.track = tile ? cur_track : 0xFF;
  a.roi = tile ? cur_roi : 0xFF;
  a.bitmap = tile ? bitmap : 0;
  a.rssi_dbm = (int16_t)info.rssi_dbm;
  a.snr_db = info.snr_db;
  uint8_t out[PKT_MAX_PAYLOAD];
  size_t n = pkt_ack(out, 0, seq++, &a);
  delay(5);  // let the sender switch to receive
  link_send(out, n);
  Serial.printf("ACK seq=%u bitmap=%08lx\n", a.acked_seq, (unsigned long)a.bitmap);
}

void setup() {
  Serial.begin(115200);
  delay(1500);
  Serial.println("\n== receiver (ground) ==");
  int16_t rs = link_begin();
  Serial.printf("radio: %d (0 = ok) @ %.1f MHz SF%d\n", rs, LORA_FREQ_MHZ, LORA_SF);
  if (rs != 0) {
    Serial.println("init failed, check board_config.h pins");
    while (true) delay(1000);
  }
}

void loop() {
  uint8_t b[PKT_MAX_PAYLOAD];
  RxInfo info;
  int16_t n = link_poll(b, sizeof(b), &info);
  if (n < 0) {
    Serial.printf("RX error %d\n", n);
    return;
  }
  if (n < 2) return;
  forward(b, (size_t)n, info);
  track_tiles(b, (size_t)n);
  if (b[0] & 0x10) ack(b, info);  // ack_req bit
}
