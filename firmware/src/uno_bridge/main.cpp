// "Do nothing" program for the Arduino Uno: leaves pins 0 and 1 as inputs, so the Uno's USB chip talks straight
// to whatever is wired to them (used to flash and monitor the ESP32-CAM). Alternative to jumpering RESET to GND.
#include <Arduino.h>

void setup() {
  pinMode(0, INPUT);
  pinMode(1, INPUT);
}

void loop() {}
