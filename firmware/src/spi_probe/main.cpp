// Diagnostic: reads the SX127x version register (0x42, expect 0x12) over SPI with several chip-select pins,
// to find why the LoRa Shield does not answer. Prints one line per try, every 3 s.
#include <Arduino.h>
#include <SPI.h>

static const uint8_t NSS_PINS[] = {10, 7, 8, 6};
static const uint8_t RST_PIN = 9;

static uint8_t read_reg(uint8_t nss, uint8_t reg) {
  digitalWrite(nss, LOW);
  SPI.beginTransaction(SPISettings(1000000, MSBFIRST, SPI_MODE0));
  SPI.transfer(reg & 0x7F);
  uint8_t v = SPI.transfer(0x00);
  SPI.endTransaction();
  digitalWrite(nss, HIGH);
  return v;
}

void setup() {
  Serial.begin(115200);
  for (uint8_t p : NSS_PINS) { pinMode(p, OUTPUT); digitalWrite(p, HIGH); }
  pinMode(RST_PIN, OUTPUT);
  digitalWrite(RST_PIN, LOW);
  delay(10);
  digitalWrite(RST_PIN, HIGH);
  delay(10);
  SPI.begin();
}

void loop() {
  for (uint8_t p : NSS_PINS) {
    uint8_t v = read_reg(p, 0x42);
    Serial.print(F("NSS D"));
    Serial.print(p);
    Serial.print(F(": version 0x"));
    Serial.print(v, HEX);
    Serial.println(v == 0x12 ? F("  <- SX127x found") : (v == 0x00 || v == 0xFF) ? F("  (no answer)") : F("  (unexpected)"));
  }
  Serial.println(F("---"));
  delay(3000);
}
