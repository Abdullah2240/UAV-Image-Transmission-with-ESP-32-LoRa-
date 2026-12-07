// ATmega328P LoRa firmware for the Dragino LoRa Shield v1.4 on an Arduino Uno, and the Dragino LG01-P gateway's
// microcontroller (same radio wiring). One source, three builds (platformio.ini):
//   uno_modem     AVR_MODEM     radio for the ESP32-CAM: "TX <hex>" lines in, "TXDONE"/"RX ..." lines out
//                               (protocol/LINE.md) on SoftwareSerial D4 (RX) / D5 (TX), 38400 baud
//   uno_receiver  AVR_RECEIVER  ground receiver on USB: "PKT <rssi> <snr> <hex>" lines + ACKs (like src/receiver)
//   lg01_receiver AVR_RECEIVER + AVR_LG01: same, but lines go to the LG01's Linux side through the Bridge Console
#include <Arduino.h>
#include <RadioLib.h>

#include "packets.h"

// ---- radio: both boards wire the SX127x as NSS D10, DIO0 D2, RESET D9 ----
#ifdef AVR_RADIO_SX1276  // 868/915 MHz shields (RFM95)
SX1276 radio = new Module(10, 2, 9);
#define AVR_FREQ_MHZ 923.0
#else  // 433 MHz shields and the LG01-P 433 (RFM98 / SX1278)
SX1278 radio = new Module(10, 2, 9);
#define AVR_FREQ_MHZ 433.5
#endif
#define AVR_BW_KHZ 125.0
#define AVR_SF 7
#define AVR_CR 5
#define AVR_SYNC 0x12
#define AVR_POWER_DBM 17  // 50 mW: below Pakistan's 100 mW limit at 433 MHz (docs/02 section E)
#define AVR_PREAMBLE 8

// ---- output port ----
#if defined(AVR_LG01)
#include <Bridge.h>
#include <Console.h>
#define OUT Console
#else
#define OUT Serial
#endif
#ifdef AVR_MODEM
#include <SoftwareSerial.h>
SoftwareSerial host(4, 5);  // D4 <- ESP32-CAM GPIO14 (TX), D5 -> divider -> ESP32-CAM GPIO15 (RX)
#endif

static volatile bool rx_flag = false;
static void on_dio0() { rx_flag = true; }
static uint8_t buf[PKT_MAX_PAYLOAD];

static void print_hex(Print& p, const uint8_t* b, size_t n) {
  static const char hex[] = "0123456789abcdef";
  for (size_t i = 0; i < n; i++) {
    p.write(hex[b[i] >> 4]);
    p.write(hex[b[i] & 0xF]);
  }
}

static int16_t radio_tx(const uint8_t* b, size_t n) {
  int16_t st = radio.transmit((uint8_t*)b, n);
  rx_flag = false;
  radio.startReceive();
  return st;
}

// Returns packet length if one arrived (fills buf, rssi, snr), else 0.
static int16_t radio_rx(float& rssi, float& snr) {
  if (!rx_flag) return 0;
  rx_flag = false;
  size_t n = radio.getPacketLength();
  if (n > sizeof(buf)) n = sizeof(buf);
  int16_t st = radio.readData(buf, n);
  rssi = radio.getRSSI();
  snr = radio.getSNR();
  radio.startReceive();
  return st == RADIOLIB_ERR_NONE ? (int16_t)n : 0;
}

#ifdef AVR_MODEM
// ---------------------------------------------------------------- modem: hex lines <-> radio
static uint8_t txbuf[PKT_MAX_PAYLOAD];
static size_t txlen = 0;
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
    if (state == 3 && txlen >= 2) {
      uint32_t t0 = micros();
      int16_t st = radio_tx(txbuf, txlen);
      if (st == RADIOLIB_ERR_NONE) {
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
    return;
  }
  switch (state) {
    case 0: state = c == 'T' ? 1 : 9; break;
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

void setup() {
#if defined(AVR_LG01)
  Bridge.begin(115200);
  Console.begin();
#else
  Serial.begin(115200);
#endif
#ifdef AVR_MODEM
  host.begin(38400);
#endif
  int16_t st = radio.begin(AVR_FREQ_MHZ, AVR_BW_KHZ, AVR_SF, AVR_CR, AVR_SYNC, AVR_POWER_DBM, AVR_PREAMBLE, 0);
  if (st == RADIOLIB_ERR_NONE) st = radio.setCRC(true);
  radio.setPacketReceivedAction(on_dio0);
  radio.startReceive();
  OUT.print(F("radio "));
  OUT.print(st);
  OUT.print(F(" (0 = ok) @ "));
  OUT.print(AVR_FREQ_MHZ, 1);
  OUT.println(F(" MHz SF7"));
}

void loop() {
  float rssi, snr;
  int16_t n = radio_rx(rssi, snr);
#ifdef AVR_MODEM
  while (host.available()) feed((char)host.read());
  if (n > 0) {
    host.print(F("RX "));
    host.print(rssi, 1);
    host.print(' ');
    host.print(snr, 2);
    host.print(' ');
    print_hex(host, buf, (size_t)n);
    host.print('\n');
  }
#else
  if (n > 0) on_packet((size_t)n, rssi, snr);
#endif
}
