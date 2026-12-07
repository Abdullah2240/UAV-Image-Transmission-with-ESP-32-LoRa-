#pragma once
#include "esp_camera.h"

// Starts the camera in RGB565 (needed to crop and re-encode ROIs). VGA when PSRAM is present, else QVGA.
esp_err_t camera_begin();
