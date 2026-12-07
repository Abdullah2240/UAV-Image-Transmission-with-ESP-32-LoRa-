// Thin wrapper over RadioLib so sender and receiver share one radio setup for SX1262 / SX1276 / SX1278.
#pragma once
#include <stddef.h>
#include <stdint.h>

struct RxInfo {
  float rssi_dbm;
  float snr_db;
};

// Starts SPI + radio with the settings in board_config.h and leaves it listening. Returns RadioLib status (0 = ok).
int16_t link_begin();

// Blocking transmit, then back to listening. Returns RadioLib status (0 = ok).
int16_t link_send(const uint8_t* data, size_t len);

// Non-blocking. Returns packet length if one arrived (filling buf and info), 0 if none, negative RadioLib error.
int16_t link_poll(uint8_t* buf, size_t max_len, RxInfo* info);

// Waits up to timeout_ms for a packet. Same return values as link_poll.
int16_t link_wait(uint8_t* buf, size_t max_len, RxInfo* info, uint32_t timeout_ms);

// Time on air of a packet with the current settings, in microseconds.
uint32_t link_airtime_us(size_t len);
