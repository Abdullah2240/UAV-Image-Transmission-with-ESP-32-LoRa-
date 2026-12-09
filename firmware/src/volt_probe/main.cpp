// Diagnostic: measures the Uno's own 5 V supply (internal 1.1 V reference) and the voltage on A0
// (jumpered to the 3.3 V pin) to check whether the LoRa Shield is overloading the 3.3 V regulator.
#include <Arduino.h>

static long read_vcc_mv() {
  ADMUX = _BV(REFS0) | _BV(MUX3) | _BV(MUX2) | _BV(MUX1);  // measure 1.1 V bandgap against AVcc
  delay(2);
  ADCSRA |= _BV(ADSC);
  while (bit_is_set(ADCSRA, ADSC)) {}
  long raw = ADCL;
  raw |= ADCH << 8;
  return raw ? 1125300L / raw : 0;  // 1.1 * 1023 * 1000
}

void setup() { Serial.begin(115200); }

void loop() {
  long vcc = read_vcc_mv();
  long a0 = analogRead(A0) * vcc / 1023;
  Serial.print(F("5V rail "));
  Serial.print(vcc);
  Serial.print(F(" mV | A0 (3.3V pin) "));
  Serial.print(a0);
  Serial.println(F(" mV"));
  delay(250);
}
