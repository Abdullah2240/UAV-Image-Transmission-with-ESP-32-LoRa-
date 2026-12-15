# 08 — Dragino LG01-P as the ground receiver

As of 2026-12-07. The unit on hand: label reads **LG01-P, frequency 433**, sn `hei230532`, wifi MAC
`A8:40:41:1B:53:9C`, input 12 V / 1000 mA centre-positive.

## Why it is the ground node

The ESP32-CAM has no radio, so the drone side needs the Uno + LoRa Shield as its modem. The LG01-P is the
**second radio**: it runs our `lg01_receiver` sketch, prints `PKT <rssi> <snr> <hex>` lines, and answers ACKs
on air. Everything else (rebuilding images, logging) happens on the laptop in `ground/ground_station.py`.

Inside the LG01-P: an **ATmega328P** between the AR9331 OpenWrt SoC and an **RFM98 (SX1278) 433 MHz** module,
wired like the LoRa Shield (NSS D10, DIO0 D2, RESET D9) — which is why `firmware/src/avr/main.cpp` builds for
both. The LG01-N and LG02 look identical from outside but hang the radio off the Linux SPI bus: **this
firmware does not apply to them.** Check the label.

## Flash budget (why there is no Bridge library)

The 328P has 32256 bytes of usable flash. Measured 2026-12-07:

| Build | Flash | Note |
|---|---|---|
| `lg01_receiver` with `Bridge` + `Console`, on RadioLib | 34718 | **2.4 kB over**, does not fit |
| `lg01_receiver`, plain `Serial`, RadioLib untrimmed | 32292 | 36 B over |
| `lg01_receiver` on RadioLib, trimmed | 31528 (97.7 %) | RAM 1032 B / 2048 B |

**Re-measured 2026-12-15, after the AVR builds moved to `sandeepmistry/LoRa`:** the squeeze is over.
`lg01_receiver` is now **6936 B (21.5 %)**, RAM 574 B; `uno_modem` **8572 B (26.6 %)**, RAM 964 B;
`uno_modem_demo` **8692 B (26.9 %)**, RAM 1032 B. All three fit with ~23 kB spare, so the
`RADIOLIB_EXCLUDE_*` trimming and the headroom warning above no longer apply — they are kept only as the
record of why the library was changed. The sketch still writes to plain `Serial`.

The MCU's UART is wired to the AR9331, so those `Serial` lines arrive on Linux as **`/dev/ttyATH0`** and a
forwarder there publishes them on TCP. `ground_station.py --tcp HOST:PORT` reads that.

## Procedure

### 1. Build the hex

```
cd firmware
..\sim\.venv\Scripts\pio run -e lg01_receiver
# -> .pio\build\lg01_receiver\firmware.hex
```

### 2. Reach the gateway

Antenna on **before** power (it transmits ACKs). 12 V 1 A centre-positive. Then either join its open WiFi
`dragino2-1B539C` or plug the laptop into the **LAN** port (WAN is for your router). Web UI
<http://10.130.1.1>, `root` / `dragino`; same credentials for `ssh root@10.130.1.1`.

### 3. Flash the MCU

Web UI → **Sensor → Flash MCU** → upload `firmware.hex`. (Equivalent from SSH: `run-avrdude <file>.hex`.)
No USB cable is involved. Nothing else may hold `/dev/ttyATH0` while avrdude runs.

### 4. Free the serial port

OpenWrt runs a login shell on that UART and it will eat the sketch's output. Over SSH:

```
sed -i 's|^::askconsole|#::askconsole|' /etc/inittab
reboot
```

After the reboot `lsof /dev/ttyATH0` (or `fuser /dev/ttyATH0`) should come back empty. If a Dragino daemon
still holds it, find it with `ps | grep -iE 'lora|lg01|sensor|bridge'` and stop its `/etc/init.d/` script.
This removes the serial login only; SSH and the web UI are unaffected, and un-commenting the line undoes it.

### 5. Forward the lines to the laptop

```
opkg update && opkg install socat        # needs the WAN port plugged into a router
stty -F /dev/ttyATH0 115200 raw -echo
while true; do socat TCP-LISTEN:5000,reuseaddr FILE:/dev/ttyATH0,b115200,raw,echo=0; done &
```

Sanity check from the laptop: `telnet 10.130.1.1 5000` should show the sketch's banner
`radio 0 (0 = ok) @ 433.5 MHz SF7` after the MCU resets.

### 6. Run the ground station

```
..\sim\.venv\Scripts\python ground\ground_station.py --tcp 10.130.1.1:5000
```

Images land in `ground/out/roi_t*_r*.png`, detections in `ground/out/detections.csv`, raw lines in
`ground/out/session.log`.

## Radio settings

Hard-coded in `firmware/src/avr/main.cpp`, so both ends match by construction: 433.5 MHz, SF7, BW 125 kHz,
CR 4/5, sync word 0x12, CRC on, **17 dBm (50 mW)** — under Pakistan's 100 mW ERP limit at 433 MHz
(docs/02 section E). Do not raise it for range tests.

## Open

- [x] ~~`uno_modem` is 32744 bytes, 488 over the limit~~ — fixed by the move to `sandeepmistry/LoRa`:
      it builds at 8572 B (26.6 %). Verified 2026-12-15 by flashing and running it.
- [ ] `requirements.txt` needs Python ≥ 3.11 (pillow 13, numpy 2.5); the machine used here has 3.10.
      Worked around on the Windows laptop on 2026-12-15 by installing 3.10-compatible versions into
      `sim/.venv` (numpy 2.2.6, scipy 1.15.3, torch 2.14.1+cpu, ultralytics 8.4.239, paramiko 3.4.1)
      instead of the pinned ones. `paramiko` is required by `ground/lg01_link.py` but is missing from
      `requirements.txt`.
