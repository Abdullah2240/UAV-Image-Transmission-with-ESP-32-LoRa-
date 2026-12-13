// Line backend (LINK_LINE): packets travel as text lines over a UART (protocol/LINE.md).
//  - LINK_LINE_DIRECT: UART0 (USB-serial adapter) straight to the laptop; ground_station.py --direct answers.
//    Log lines share the same port; parsers ignore anything that is not TX/RX.
//  - otherwise: UART1 to an Arduino Uno + LoRa Shield running the uno_modem firmware.
#ifdef LINK_LINE
#include <Arduino.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "board_config.h"
#include "lora_link.h"

#ifdef LINK_LINE_DIRECT
#define LINE_PORT Serial
#else
#define LINE_PORT Serial1
#ifndef LINE_TX_PIN
#define LINE_TX_PIN 14
#endif
#ifndef LINE_RX_PIN
#define LINE_RX_PIN 15
#endif
#ifndef LINE_BAUD
#define LINE_BAUD 38400  // must match HOST_BAUD in the Uno's uno_modem build
#endif
#endif

static char line[600];
static size_t line_len = 0;
// one received packet waiting for link_poll (may arrive while we wait for TXDONE)
static uint8_t pending[255];
static int16_t pending_len = 0;
static RxInfo pending_info;

static int hexval(char c) {
  if (c >= '0' && c <= '9') return c - '0';
  if (c >= 'a' && c <= 'f') return c - 'a' + 10;
  if (c >= 'A' && c <= 'F') return c - 'A' + 10;
  return -1;
}

// Parses one complete line. Returns 1 for RX (stored in pending), 2 for TXDONE, 3 for ERR, 0 otherwise.
static int handle_line(const char* s) {
  if (strncmp(s, "TXDONE", 6) == 0) return 2;
  if (strncmp(s, "ERR", 3) == 0) return 3;
  if (strncmp(s, "RX ", 3) != 0) return 0;
  char* p;
  float rssi = strtof(s + 3, &p);
  float snr = strtof(p, &p);
  while (*p == ' ') p++;
  int16_t n = 0;
  while (p[0] && p[1] && n < (int16_t)sizeof(pending)) {
    int hi = hexval(p[0]), lo = hexval(p[1]);
    if (hi < 0 || lo < 0) break;
    pending[n++] = (uint8_t)(hi << 4 | lo);
    p += 2;
  }
  if (n < 2) return 0;
  pending_len = n;
  pending_info.rssi_dbm = rssi;
  pending_info.snr_db = snr;
  return 1;
}

// Reads whatever bytes are available; returns the type of the last complete line handled (0-3).
static int pump() {
  int result = 0;
  while (LINE_PORT.available()) {
    char c = (char)LINE_PORT.read();
    if (c == '\r') continue;
    if (c == '\n') {
      line[line_len] = 0;
      int r = handle_line(line);
      if (r) result = r;
      line_len = 0;
    } else if (line_len < sizeof(line) - 1) {
      line[line_len++] = c;
    }
  }
  return result;
}

int16_t link_begin() {
#ifndef LINK_LINE_DIRECT
  LINE_PORT.begin(LINE_BAUD, SERIAL_8N1, LINE_RX_PIN, LINE_TX_PIN);
#endif
  return 0;
}

int16_t link_send(const uint8_t* data, size_t len) {
  static const char hex[] = "0123456789abcdef";
  LINE_PORT.print("TX ");
  for (size_t i = 0; i < len; i++) {
    LINE_PORT.write(hex[data[i] >> 4]);
    LINE_PORT.write(hex[data[i] & 0xF]);
  }
  LINE_PORT.print('\n');
#ifndef LINK_LINE_DIRECT
  // The modem answers TXDONE after the radio finished: keep the same blocking behaviour as a real radio.
  uint32_t t0 = millis();
  while (millis() - t0 < 12000) {
    int r = pump();
    if (r == 2) return 0;
    if (r == 3) return -2;  // the modem rejected the line (garbled on the wire): fail now, the caller resends
    delay(1);
  }
  return -1;  // modem did not answer
#else
  return 0;
#endif
}

int16_t link_poll(uint8_t* buf, size_t max_len, RxInfo* info) {
  pump();
  if (pending_len <= 0) return 0;
  int16_t n = pending_len > (int16_t)max_len ? (int16_t)max_len : pending_len;
  memcpy(buf, pending, n);
  if (info) *info = pending_info;
  pending_len = 0;
  return n;
}

int16_t link_wait(uint8_t* buf, size_t max_len, RxInfo* info, uint32_t timeout_ms) {
  uint32_t t0 = millis();
  while (millis() - t0 < timeout_ms) {
    int16_t n = link_poll(buf, max_len, info);
    if (n != 0) return n;
    delay(2);
  }
  return 0;
}

// Semtech time-on-air formula (same as sim/lora_phy.py) for the settings in board_config.h.
uint32_t link_airtime_us(size_t len) {
  float ts = (float)(1UL << LORA_SF) / (LORA_BW_KHZ * 1000.0f);
  int de = ts > 0.016f ? 1 : 0;
  int num = 8 * (int)len - 4 * LORA_SF + 28 + 16;
  int den = 4 * (LORA_SF - 2 * de);
  int n_payload = 8 + (num > 0 ? ((num + den - 1) / den) * LORA_CR : 0);
  return (uint32_t)(((LORA_PREAMBLE + 4.25f) + n_payload) * ts * 1e6f);
}
#endif  // LINK_LINE
