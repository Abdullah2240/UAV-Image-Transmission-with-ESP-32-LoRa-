// ATmega328P LoRa firmware for the Dragino LoRa Shield v1.4 on an Arduino Uno, and the Dragino LG01-P gateway's
// microcontroller (same radio wiring). One source, three builds (platformio.ini):
//   uno_modem     AVR_MODEM     radio for the ESP32-CAM: "TX <hex>" lines in, "TXDONE"/"RX ..." lines out
//                               (protocol/LINE.md) on SoftwareSerial D4 (RX) / D5 (TX), 38400 baud
//   uno_receiver  AVR_RECEIVER  ground receiver on USB: "PKT <rssi> <snr> <hex>" lines + ACKs (like src/receiver)
//   lg01_receiver AVR_RECEIVER + AVR_LG01: same; the lines go out on the MCU's serial port, which is wired to the
//                 LG01's Linux side (/dev/ttyATH0). ground/ground_station.py --lg01 reads them over SSH.
//                 (The Bridge/Console library was dropped: its service never passed our output through.)
//   uno_ping / lg01_ping  AVR_PING: radio link test, sends a test DETECT every 2 s and reports the ACK + signal
#include <Arduino.h>
#include <LoRa.h>  // sandeepmistry/arduino-LoRa: much smaller than RadioLib, fits the 32 KB Uno

#include "packets.h"

// ---- radio: both boards wire the SX127x as NSS D10, RESET D9, DIO0 D2 ----
// Settings match the ESP32 side (RadioLib, board_config.h): same frequency, SF, BW, CR, sync word, CRC.
#ifdef AVR_RADIO_SX1276  // 868/915 MHz shields (RFM95)
#define AVR_FREQ_MHZ 923.0
#else  // 433 MHz shields and the LG01-P 433 (RFM98 / SX1278)
#define AVR_FREQ_MHZ 433.5
#endif
#define AVR_BW_KHZ 125.0
#define AVR_SF 7
#define AVR_CR 5
#define AVR_SYNC 0x12
#define AVR_POWER_DBM 17  // 50 mW: below Pakistan's 100 mW limit at 433 MHz (docs/02 section E)
#define AVR_PREAMBLE 8

// ---- output port ----
#define OUT Serial
#ifdef AVR_MODEM
#include <SoftwareSerial.h>
SoftwareSerial host(4, 5);  // D4 <- ESP32-CAM GPIO14 (TX), D5 -> divider -> ESP32-CAM GPIO15 (RX)
#ifndef HOST_BAUD
#define HOST_BAUD 38400  // must match LINE_BAUD in the camera's build
#endif
#endif

static uint8_t buf[PKT_MAX_PAYLOAD];
static int16_t radio_status = -1;

static void print_hex(Print& p, const uint8_t* b, size_t n) {
  static const char hex[] = "0123456789abcdef";
  for (size_t i = 0; i < n; i++) {
    p.write(hex[b[i] >> 4]);
    p.write(hex[b[i] & 0xF]);
  }
}

// Returns 0 on success (same convention as RadioLib status codes).
static int16_t radio_tx(const uint8_t* b, size_t n) {
  LoRa.beginPacket();
  LoRa.write(b, n);
  int ok = LoRa.endPacket();  // blocks until sent

  return ok ? 0 : -1;
}

// Returns packet length if one arrived (fills buf, rssi, snr), else 0. CRC errors are dropped by the radio.
static int16_t radio_rx(float& rssi, float& snr) {
  int n = LoRa.parsePacket();
  if (n <= 0) return 0;
  int i = 0;
  while (LoRa.available() && i < (int)sizeof(buf)) buf[i++] = (uint8_t)LoRa.read();
  rssi = (float)LoRa.packetRssi();
  snr = LoRa.packetSnr();
  return (int16_t)i;
}

#ifdef AVR_MODEM
// ---------------------------------------------------------------- modem: hex lines <-> radio
static uint8_t txbuf[PKT_MAX_PAYLOAD];
static uint16_t modem_sent = 0, modem_heard = 0, modem_bad = 0, modem_overflow = 0;
static size_t txlen = 0;
static uint16_t line_chars = 0;  // characters in the current line, to tell an empty line from a garbled one
static uint8_t state = 0;  // 0 'T', 1 'X', 2 ' ', 3 hex, 9 skip to end of line
static int8_t hi = -1;

static int hexval(char c) {
  if (c >= '0' && c <= '9') return c - '0';
  if (c >= 'a' && c <= 'f') return c - 'a' + 10;
  if (c >= 'A' && c <= 'F') return c - 'A' + 10;
  return -1;
}

static void feed(char c) {  // decodes "TX <hex>\n" without buffering the text (2 KB of RAM)
  if (c == '\r') return;
  if (c == '\n') {
#ifdef MODEM_SAFE_LINES
    if (state == 11) {  // end of a camera log line: already forwarded to USB
      Serial.println();
      state = 0;
      line_chars = 0;
      return;
    }
#endif
    bool valid = state == 3 && txlen >= 2 && hi < 0;
    if (!valid && line_chars > 0) {  // garbled on the wire
      modem_bad++;
#ifdef MODEM_SAFE_LINES
      host.println(F("ERR -3"));  // tell the camera at once instead of letting it wait 12 s for TXDONE
#endif
    }
    if (valid) {
      uint32_t t0 = micros();
      int16_t st = radio_tx(txbuf, txlen);
      if (st == 0) {
        modem_sent++;
        host.print(F("TXDONE "));
        host.println(micros() - t0);
      } else {
        host.print(F("ERR "));
        host.println(st);
      }
    }
    state = 0;
    txlen = 0;
    hi = -1;
    line_chars = 0;
    return;
  }
  line_chars++;
  switch (state) {
#ifdef MODEM_SAFE_LINES
    // "L <text>": a line of the camera's own log, forwarded to the laptop on USB as "CAM <text>"
    case 0: state = c == 'T' ? 1 : c == 'L' ? 10 : 9; break;
    case 10:
      state = c == ' ' ? 11 : 9;
      if (state == 11) Serial.print(F("CAM "));
      break;
    case 11: Serial.write(c); break;
#else
    case 0: state = c == 'T' ? 1 : 9; break;
#endif
    case 1: state = c == 'X' ? 2 : 9; break;
    case 2: state = c == ' ' ? 3 : 9; break;
    case 3: {
      int v = hexval(c);
      if (v < 0 || txlen >= sizeof(txbuf)) { state = 9; break; }
      if (hi < 0) { hi = v; } else { txbuf[txlen++] = (uint8_t)(hi << 4 | v); hi = -1; }
      break;
    }
    default: break;
  }
}
#endif

#ifdef AVR_RECEIVER
// ---------------------------------------------------------------- ground receiver (same logic as src/receiver)
static uint8_t seq = 0, cur_track = 0xFF, cur_roi = 0xFF;
static uint32_t bitmap = 0;

static void select_roi(uint8_t track, uint8_t roi) {
  if (track == cur_track && roi == cur_roi) return;
  cur_track = track;
  cur_roi = roi;
  bitmap = 0;
}

static void on_packet(size_t n, float rssi, float snr) {
  OUT.print(F("PKT "));
  OUT.print(rssi, 1);
  OUT.print(' ');
  OUT.print(snr, 2);
  OUT.print(' ');
  print_hex(OUT, buf, n);
  OUT.print('\n');
  uint8_t t = pkt_type(buf);
  if (t == PKT_ROI_INFO && n >= 4) select_roi(buf[2], buf[3]);
  if (t == PKT_ROI_TILE && n >= 5 && buf[4] < PKT_MAX_TILES) {
    select_roi(buf[2], buf[3]);
    bitmap |= 1UL << buf[4];
  }
  if (!(buf[0] & 0x10)) return;  // no ack requested
  bool tile = t == PKT_ROI_TILE;
  PktAck a = {buf[1], tile ? cur_track : (uint8_t)0xFF, tile ? cur_roi : (uint8_t)0xFF, tile ? bitmap : 0,
              (int16_t)rssi, snr};
  uint8_t out[16];
  size_t len = pkt_ack(out, 0, seq++, &a);
  delay(5);  // let the drone switch to receive
  radio_tx(out, len);
}
#endif

#ifdef AVR_PING
// ---------------------------------------------------------------- link test: test DETECT every 2 s, expects an ACK
static uint8_t ping_seq = 0;
static uint16_t sent = 0, acked = 0;

static void ping() {
  PktPerson p = {1, 0, 0.9f, 10.0f, -5.0f, 0.0f, 0.0f, 0.5f, 1.75f};
  uint8_t out[16];
  uint8_t my_seq = ping_seq++;
  size_t n = pkt_detect(out, 2, my_seq, true, millis() / 1000.0f, &p, 1);
  radio_tx(out, n);
  sent++;
  uint32_t t0 = millis();
  while (millis() - t0 < 1000) {
    float rssi, snr;
    int16_t m = radio_rx(rssi, snr);
    PktAck a;
    if (m > 0 && pkt_parse_ack(buf, (size_t)m, &a) && a.acked_seq == my_seq) {
      acked++;
      OUT.print(F("ping "));
      OUT.print(my_seq);
      OUT.print(F(" ACK  here rssi "));
      OUT.print(rssi, 1);
      OUT.print(F(" snr "));
      OUT.print(snr, 2);
      OUT.print(F(" | far side rssi "));
      OUT.print(a.rssi_dbm);
      OUT.print(F(" snr "));
      OUT.print(a.snr_db, 2);
      OUT.print(F(" | "));
      OUT.print(acked);
      OUT.print('/');
      OUT.println(sent);
      return;
    }
  }
  OUT.print(F("ping "));
  OUT.print(my_seq);
  OUT.print(F(" no ACK | "));
  OUT.print(acked);
  OUT.print('/');
  OUT.println(sent);
}
#endif

void setup() {
#ifdef AVR_LG01
  Serial.begin(38400);  // to the LG01's Linux side: 16 MHz AVR makes 38400 almost exact (115200 is ~2% off: lost bytes)
#else
  Serial.begin(115200);
#endif
#ifdef AVR_MODEM
  host.begin(HOST_BAUD);
#endif
  LoRa.setPins(10, 9, 2);
  int16_t st = LoRa.begin((long)(AVR_FREQ_MHZ * 1e6)) ? 0 : -1;
  radio_status = st;
  LoRa.setSpreadingFactor(AVR_SF);
  LoRa.setSignalBandwidth((long)(AVR_BW_KHZ * 1000));
  LoRa.setCodingRate4(AVR_CR);
  LoRa.setSyncWord(AVR_SYNC);
  LoRa.setTxPower(AVR_POWER_DBM);
  LoRa.setPreambleLength(AVR_PREAMBLE);
  LoRa.enableCrc();

  OUT.print(F("radio "));
  OUT.print(st);
  OUT.print(F(" (0 = ok) @ "));
  OUT.print(AVR_FREQ_MHZ, 1);
  OUT.println(F(" MHz SF7"));
}

void loop() {
  float rssi, snr;
#ifndef AVR_MODEM
  int16_t n = radio_rx(rssi, snr);
#endif
#ifdef AVR_MODEM
  // SoftwareSerial cannot receive while it transmits: a reply printed while the camera is sending a line
  // garbles that line. So a received packet waits in the radio buffer until the camera's line is finished.
  static int16_t n = 0;
  static uint32_t last_char = 0;
  static float held_rssi, held_snr;
  if (n == 0) n = radio_rx(held_rssi, held_snr);
#ifdef MODEM_SAFE_LINES
  bool camera_idle = state == 0 && line_chars == 0 && millis() - last_char > 2;
#else
  bool camera_idle = true;  // original behaviour: answer at once
#endif
  rssi = held_rssi;
  snr = held_snr;
  static uint32_t chars = 0, last_report = 0;
  while (host.available()) {
    chars++;
    last_char = millis();
    feed((char)host.read());
  }
  if (host.overflow()) modem_overflow++;
  if (millis() - last_report >= 3000) {  // USB diagnostics: is the ESP32-CAM talking to us?
    last_report = millis();
    Serial.print(F("MODEM chars from camera "));
    Serial.print(chars);
    Serial.print(F(", packets sent "));
    Serial.print(modem_sent);
    Serial.print(F(", replies heard "));
    Serial.print(modem_heard);
    Serial.print(F(", bad lines "));
    Serial.print(modem_bad);
    Serial.print(F(", overflows "));
    Serial.println(modem_overflow);
  }
  if (n > 0 && camera_idle) {
    modem_heard++;
    host.print(F("RX "));
    host.print(rssi, 1);
    host.print(' ');
    host.print(snr, 2);
    host.print(' ');
    print_hex(host, buf, (size_t)n);
    host.print('\n');
    n = 0;
  }
#elif defined(AVR_PING)
  (void)n;
  static uint32_t last = 0;
  if (millis() - last >= 2000) {
    last = millis();
    ping();
  }
#else
  static uint16_t received = 0;
  if (n > 0) {
    received++;
    on_packet((size_t)n, rssi, snr);
  }
  static uint32_t last_stat = 0;  // heartbeat: consoles only show what is printed after they connect
  if (millis() - last_stat >= 5000) {
    last_stat = millis();
    OUT.print(F("STAT radio "));
    OUT.print(radio_status);
    OUT.print(F(" (0 = ok) @ "));
    OUT.print(AVR_FREQ_MHZ, 1);
    OUT.print(F(" MHz, packets "));
    OUT.println(received);
  }
#endif
}
