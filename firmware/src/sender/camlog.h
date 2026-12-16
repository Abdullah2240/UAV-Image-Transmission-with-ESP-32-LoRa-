// Camera log. Everything the sender prints goes to the USB serial port as before. With LOG_TO_WIRE it is also
// copied, line by line with an "L " prefix, onto the wire to the Uno, which forwards it to its own USB port: the
// laptop then sees the camera's whole log while the camera is wired to the shield and off its USB base.
// Sender sources include this file and keep writing Serial.print...; the macro below routes it here.
#pragma once
#include <Arduino.h>

class CamLog : public Print {
 public:
  void begin(unsigned long baud) { ::Serial.begin(baud); }
  void flush() { ::Serial.flush(); }
  size_t write(uint8_t c) override {
    ::Serial.write(c);
#if defined(LOG_TO_WIRE) && defined(LINK_LINE) && !defined(LINK_LINE_DIRECT)
    if (at_line_start_) Serial1.print("L ");
    Serial1.write(c);
    at_line_start_ = c == '\n';
#endif
    return 1;
  }
  using Print::write;

 private:
  bool at_line_start_ = true;
};

extern CamLog camlog;
#define Serial camlog
