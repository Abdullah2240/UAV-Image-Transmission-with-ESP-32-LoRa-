# 09 — Hardware results, 15 December 2026

First full over-the-air session with the real rig: **ESP32-CAM (AI-Thinker, OV5640) → Arduino Uno + Dragino
LoRa Shield v1.4 → 433.5 MHz → Dragino LG01-P gateway → laptop**. Everything below is measured on this
hardware, not simulated. Raw data is in `ground/out/demo_*` (kept off GitHub: the frames show faces).

## 1. The chain works end to end

| | |
|---|---|
| Runs with data | 7 |
| Packets received | 205 (4 undecodable — stray 433 MHz traffic at −111 dBm, see note) |
| HELLO / DETECT / DESCRIBE | 13 / 17 / 13 |
| Pictures rebuilt on the laptop | **20** |
| On-board detector confidence | 0.60 – 0.93 |
| RSSI | −33 to −59 dBm (median −47) |
| SNR | +9.2 to +11.8 dB |

Indoor, same room throughout — **no distance test was done**, so the table in `lab-day.md` §6 is still empty.
These RSSI figures are a strong-link baseline only.

## 2. What it costs to send (measured)

Payload is tile data; airtime from `sim/lora_phy.py` at SF7, BW 125 kHz, CR 4/5.

| What | Bytes | Airtime at SF7 |
|---|---|---|
| Position update (DETECT) | 13 | **51 ms** |
| Person description (DESCRIBE) | 6 | **41 ms** |
| One picture (median of 21 observed) | 447 | **722 ms** |
| Picture range observed | 111 – 1257 | — |
| **A full 640×480 JPEG instead** | **15 214 – 19 424** | **24.3 – 31.1 s** |

**This is the core result of the project.** A full frame costs ~34× more bytes and ~34× more airtime than the
crop the system actually sends. At SF7 a single full photo occupies the channel for half a minute; the
selective crop takes under a second.

## 3. The wire speed fix (the main bug found and fixed)

Pictures arrive as four 32×32 JPEG tiles in separate packets. Early runs kept losing tiles — and always the
*same* ones, which is not random loss.

Cause: the Uno's `radio_tx()` **blocks** while transmitting, and `SoftwareSerial` cannot receive during that.
At SF7 a ~144 B packet is ~250 ms on air; at 38400 baud the camera pushes ~960 bytes into a 64-byte buffer in
that window. A big tile therefore destroys the *next* tile — hence every other tile going missing.

The fix was the repo's existing **demo pair** (`sender_demo` + `uno_modem_demo`): 19200 baud, a 128-byte
SoftwareSerial buffer, and `MODEM_SAFE_LINES` so the Uno answers a corrupted line with `ERR` and the camera
resends at once instead of waiting 12 s.

| Configuration | Pictures | Complete | Tiles lost |
|---|---|---|---|
| 38400 pair (`uno_modem` + `sender_ai_thinker_modem_tflm`) | 8 | 6 | 3 |
| **19200 demo pair** (`uno_modem_demo` + `sender_demo`) | **12** | **12** | **0** |

100 % of pictures complete after the fix. Garbled lines still occur (5 over a ~25 min run) but are resent
automatically and cost no tiles. **Always flash the two boards as a pair** — mismatched speeds look exactly
like a dead camera.

## 4. Problems found that are not fixed

### Camera overheating and brown-out resets
The board ran too hot to hold and the ESP32 reset repeatedly (two `HELLO`s in a row, then silence); once
Windows dropped the Uno off USB entirely. The heat is the on-board **AMS1117** 5 V→3.3 V regulator, which is
rated 800 mA but thermally throttles at roughly 400–500 mA on this PCB, dragging the 3.3 V rail down until the
brownout detector fires. Mitigated by running the detector at 1 frame/s (`FRAME_PERIOD_MS=1000`), **not
solved**: the Uno, shield and camera all share one laptop USB port. The fix is a separate 5 V supply for the
camera (`lab-day.md` step 3) plus a 470–1000 µF capacitor across its 5 V/GND.

### Colour cast
At 10 MHz XCLK the OV5640's auto white balance never converges. Mean green excess over a full frame:

| Configuration | Green excess |
|---|---|
| 10 MHz, no white balance | +10.8 |
| 10 MHz, auto AWB | +10.1 |
| 10 MHz, office preset (`wb_mode` 3) | +11.3 |
| 20 MHz, auto AWB | **−2.9** |

Only the 20 MHz clock corrects it — and at 20 MHz the board overheats and stops transmitting. The underlying
defect is an **under-gained red channel**. It is corrected on the ground instead (`ground_station.py`,
`COLOUR_GAIN`), which halves the cast on received pictures; `--raw-colour` disables it. The on-drone
`DESCRIBE` colour names are computed before transmission and are **not** corrected — every person was reported
as "lime" until the lighting improved.

### The on-board detector finds regions, not people
The AI-Thinker board cannot run a neural detector (`00-index.md`), only colour contrast. It repeatedly fired
on background texture — in one run four "people" appeared in a single frame at the four corner positions with
identical 3.75 × 3.75 m boxes. An entire early session detected pieces of **ceiling**, because the camera was
lying flat pointing up.

**Workflow rule that came out of this:** the 64×64 crops that arrive over LoRa do not show you what the camera
sees. Before every run, flash `ai_thinker_snapshot` on the USB base and take one full frame
(`ground/snapshot.py COMx`). It caught the ceiling, wires hanging across the lens, and near-black exposure
(crop brightness 15–33 / 255) — none of which were visible from the crops.

### The ground verifier is wrong
Generic YOLO11n run on the rebuilt crops labelled obvious people *"probably not a person"* — 12 %, 18 %, 25 %
on pictures where a person is plainly visible. It was not trained for 64×64 heavily compressed crops. **Do not
quote these numbers as false-alarm rates.** The SAR-trained model (`lab/run_overnight.sh`) is what makes this
check meaningful; it did not exist on this laptop during the session.

## 5. Corrections to earlier docs

- The flash-budget section of `08-lg01-gateway.md` was stale. Since the AVR builds moved to
  `sandeepmistry/LoRa`: `lg01_receiver` 6936 B (21.5 %), `uno_modem` 8572 B (26.6 %), `uno_modem_demo`
  8692 B (26.9 %). The "488 bytes over the limit" item is closed.
- `wiring-map.html` shows the camera powered from the Uno's 5 V; `lab-day.md` step 3 demands a separate
  supply. **`lab-day.md` is right** — the shared rail browned out repeatedly on this laptop.
- `08-lg01-gateway.md` step 5 describes setting up a `socat` forwarder by hand. `ground/demo.py` does all of
  it over SSH automatically; no manual setup is needed.
- `paramiko` is required by `ground/lg01_link.py` but missing from `requirements.txt`.

## 6. Next, in priority order

1. **Separate 5 V supply for the camera** — until then the rig brown-outs under load and is not demo-safe.
2. **Train the SAR detector** (`lab/run_overnight.sh`) — fixes both the background false alarms and the
   useless ground verifier. The highest-value remaining task.
3. **A distance test** — §6 of `lab-day.md` is still empty; all of today was one room.
