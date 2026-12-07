# Line protocol: carrying packets over a serial wire

The ESP32-CAM has no radio of its own. It reaches the radio (or the laptop, for wired tests) over a UART using
one text line per packet. Every packet is the same byte string defined in `SPEC.md`, written as lowercase hex.

| Direction | Line | Meaning |
|---|---|---|
| host → radio | `TX <hex>` | Transmit this packet |
| radio → host | `TXDONE <airtime_us>` | Transmission finished (the host waits for this before sending again) |
| radio → host | `RX <rssi_dbm> <snr_db> <hex>` | A packet was received |
| radio → host | `ERR <code>` | Radio error (RadioLib status code) |
| radio → laptop | `PKT <rssi_dbm> <snr_db> <hex>` | Ground receiver output, unchanged from SPEC.md |

Any other line is a log message and is ignored by parsers.

Where it is used:

| Setup | Host | "Radio" | Build |
|---|---|---|---|
| Wired test (no radio) | ESP32-CAM, UART0 / USB-serial adapter | Laptop: `ground_station.py --direct COMx` answers like the ground receiver | `sender_ai_thinker_wired` |
| Drone with Uno modem | ESP32-CAM, UART1 (GPIO14 TX, GPIO15 RX) | Arduino Uno + LoRa Shield (`uno_modem`) | `sender_ai_thinker_modem` |
| Ground receiver | — | Uno + shield (`uno_receiver`) or LG01-P (`lg01_receiver`) print `PKT` lines | — |

Baud rates: 115200 to the laptop; 38400 between the ESP32-CAM and the Uno (SoftwareSerial limit).
