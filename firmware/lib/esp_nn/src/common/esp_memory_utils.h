// Stand-in for ESP-IDF 5.x's esp_memory_utils.h on the Arduino-ESP32 2.x core (ESP-IDF 4.4), where
// esp_ptr_external_ram() and esp_ptr_internal() still live in soc/soc_memory_layout.h. Not part of upstream esp-nn.
#pragma once
#include "soc/soc_memory_layout.h"
