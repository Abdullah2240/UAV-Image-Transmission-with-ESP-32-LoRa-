// Board pins and radio settings. The board is chosen by the PlatformIO env (BOARD_* flag).
// LoRa pins are DEFAULT WIRING SUGGESTIONS: change them to match how you wired the module.
#pragma once

// ---------------- radio chip ----------------
// Define exactly one: RADIO_SX1262 (SX1262/E22/Wio-SX1262), RADIO_SX1276 (RFM95, 868/915 MHz), RADIO_SX1278 (Ra-02, 433 MHz)
#if !defined(RADIO_SX1262) && !defined(RADIO_SX1276) && !defined(RADIO_SX1278)
#define RADIO_SX1262
#endif

// ---------------- radio settings (both nodes must match) ----------------
// Pakistan: 920-925 MHz licence-exempt, <= 200 mW ERP (docs/02 section E). Use 433.5 for Ra-02 modules.
#ifdef RADIO_SX1278
#define LORA_FREQ_MHZ 433.5f
#else
#define LORA_FREQ_MHZ 923.0f
#endif
#define LORA_BW_KHZ 125.0f
#define LORA_SF 7
#define LORA_CR 5               // 4/5
#define LORA_SYNC_WORD 0x12     // private network
#define LORA_POWER_DBM 17       // 50 mW; raise to 20-22 only with a matched antenna and within the limit
#define LORA_PREAMBLE 8
#define LORA_TCXO_V 1.8f        // SX1262 modules with TCXO (E22, Wio-SX1262). Set 0 for crystal modules.

// ---------------- link behaviour ----------------
#define NODE_ID 1
#define ACK_TIMEOUT_MS 1500
#define MAX_RESEND_ROUNDS 2

// ---------------- per-board pins ----------------
#if defined(BOARD_FREENOVE_S3)
// Camera: Freenove ESP32-S3 WROOM CAM (same map as ESP32-S3-EYE)
#define CAM_PWDN -1
#define CAM_RESET -1
#define CAM_XCLK 15
#define CAM_SIOD 4
#define CAM_SIOC 5
#define CAM_Y9 16
#define CAM_Y8 17
#define CAM_Y7 18
#define CAM_Y6 12
#define CAM_Y5 10
#define CAM_Y4 8
#define CAM_Y3 9
#define CAM_Y2 11
#define CAM_VSYNC 6
#define CAM_HREF 7
#define CAM_PCLK 13
// LoRa (suggested free pins)
#define LORA_SCK 21
#define LORA_MISO 14
#define LORA_MOSI 47
#define LORA_NSS 41
#define LORA_RST 42
#define LORA_IRQ 2   // DIO1 on SX1262, DIO0 on SX127x
#define LORA_BUSY 1  // SX1262 only

#elif defined(BOARD_XIAO_S3_SENSE)
// Camera: Seeed XIAO ESP32S3 Sense (OV2640/OV3660/OV5640 board).
#define CAM_PWDN -1
#define CAM_RESET -1
#define CAM_XCLK 10
#define CAM_SIOD 40
#define CAM_SIOC 39
#define CAM_Y9 48
#define CAM_Y8 11
#define CAM_Y7 12
#define CAM_Y6 14
#define CAM_Y5 16
#define CAM_Y4 18
#define CAM_Y3 17
#define CAM_Y2 15
#define CAM_VSYNC 38
#define CAM_HREF 47
#define CAM_PCLK 13
// LoRa wired to the edge pins D0-D3 + SPI (the Wio-SX1262 B2B board clashes with the camera board).
#define LORA_SCK 7   // D8
#define LORA_MISO 8  // D9
#define LORA_MOSI 9  // D10
#define LORA_NSS 1   // D0
#define LORA_IRQ 2   // D1
#define LORA_RST 3   // D2
#define LORA_BUSY 4  // D3

#elif defined(BOARD_AI_THINKER)
// Camera: AI-Thinker ESP32-CAM
#define CAM_PWDN 32
#define CAM_RESET -1
#define CAM_XCLK 0
#define CAM_SIOD 26
#define CAM_SIOC 27
#define CAM_Y9 35
#define CAM_Y8 34
#define CAM_Y7 39
#define CAM_Y6 36
#define CAM_Y5 21
#define CAM_Y4 19
#define CAM_Y3 18
#define CAM_Y2 5
#define CAM_VSYNC 25
#define CAM_HREF 23
#define CAM_PCLK 22
// LoRa uses the SD-card pins (SD card cannot be used). GPIO12 is a boot strap pin: keep it low at boot.
#define LORA_SCK 14
#define LORA_MISO 12
#define LORA_MOSI 13
#define LORA_NSS 15
#define LORA_IRQ 2
#define LORA_RST -1
#define LORA_BUSY 4  // shares the flash LED; SX1262 only

#else
#error "Define a board: BOARD_FREENOVE_S3, BOARD_XIAO_S3_SENSE or BOARD_AI_THINKER (set by platformio.ini env)"
#endif
