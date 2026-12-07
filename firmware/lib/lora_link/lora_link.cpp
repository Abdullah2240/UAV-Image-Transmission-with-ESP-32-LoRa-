// Radio backend: the LoRa module is wired to this ESP32 (SPI). Not built when LINK_LINE is set.
#ifndef LINK_LINE
#include "lora_link.h"

#include <Arduino.h>
#include <RadioLib.h>
#include <SPI.h>

#include "board_config.h"

#if CONFIG_IDF_TARGET_ESP32
static SPIClass lora_spi(HSPI);  // classic ESP32: FSPI is the flash bus
#else
static SPIClass lora_spi(FSPI);
#endif

#if defined(RADIO_SX1262)
static SX1262 radio = new Module(LORA_NSS, LORA_IRQ, LORA_RST, LORA_BUSY, lora_spi);
#elif defined(RADIO_SX1276)
static SX1276 radio = new Module(LORA_NSS, LORA_IRQ, LORA_RST, RADIOLIB_NC, lora_spi);
#else
static SX1278 radio = new Module(LORA_NSS, LORA_IRQ, LORA_RST, RADIOLIB_NC, lora_spi);
#endif

static volatile bool rx_flag = false;

static void IRAM_ATTR on_packet() { rx_flag = true; }

int16_t link_begin() {
  lora_spi.begin(LORA_SCK, LORA_MISO, LORA_MOSI, LORA_NSS);
#if defined(RADIO_SX1262)
  int16_t st = radio.begin(LORA_FREQ_MHZ, LORA_BW_KHZ, LORA_SF, LORA_CR, LORA_SYNC_WORD, LORA_POWER_DBM,
                           LORA_PREAMBLE, LORA_TCXO_V, false);
  if (st == RADIOLIB_ERR_NONE) st = radio.setDio2AsRfSwitch(true);
#else
  int16_t st = radio.begin(LORA_FREQ_MHZ, LORA_BW_KHZ, LORA_SF, LORA_CR, LORA_SYNC_WORD, LORA_POWER_DBM,
                           LORA_PREAMBLE, 0);
#endif
  if (st != RADIOLIB_ERR_NONE) return st;
  st = radio.setCRC(true);
  if (st != RADIOLIB_ERR_NONE) return st;
  radio.setPacketReceivedAction(on_packet);
  rx_flag = false;
  return radio.startReceive();
}

int16_t link_send(const uint8_t* data, size_t len) {
  int16_t st = radio.transmit(data, len);
  rx_flag = false;
  int16_t rs = radio.startReceive();
  return st != RADIOLIB_ERR_NONE ? st : rs;
}

int16_t link_poll(uint8_t* buf, size_t max_len, RxInfo* info) {
  if (!rx_flag) return 0;
  rx_flag = false;
  size_t len = radio.getPacketLength();
  if (len > max_len) len = max_len;
  int16_t st = radio.readData(buf, len);
  if (info) {
    info->rssi_dbm = radio.getRSSI();
    info->snr_db = radio.getSNR();
  }
  radio.startReceive();
  if (st != RADIOLIB_ERR_NONE) return st;
  return (int16_t)len;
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

uint32_t link_airtime_us(size_t len) { return radio.getTimeOnAir(len); }
#endif  // LINK_LINE
