# Demo day: setup, script, and what to do when something goes wrong

Everything here is done by the team, on the laptop, with no extra help. One file starts the whole receiving side: **`demo.bat`** in the project folder.

## The day before (rehearsal checklist)

| ✓ | Item |
|---|---|
| ☐ | Camera and Uno flashed with the **demo pair** (once, see "Flashing" at the end) |
| ☐ | Camera powered from its **own 5 V supply** (charger or power bank), GND joined to the shield's GND |
| ☐ | Resistors on D5 → IO15 (1 kΩ in line, 2 kΩ from IO15 to GND); IO14 → D4 straight |
| ☐ | Power bank charged (drone side away from the laptop); spare USB cables |
| ☐ | Gateway 12 V adapter, LAN cable, USB-C network adapter (or gateway WiFi `dragino-1b4e44`) |
| ☐ | Antennas on the shield and the gateway |
| ☐ | **Rehearsal without hardware:** in a terminal in the project folder, run `demo.bat --replay ground\recordings\lab_recording.txt`. The gallery opens and fills with the recorded pictures. If it does, the laptop side works. |
| ☐ | **Full rehearsal with hardware:** one complete run of the script below |
| ☐ | Trained model pulled (`git pull`): if `detector\results\sar_yolo11n\best.pt` exists, the gallery double-checks every picture |
| ☐ | Gateway password changed from the factory default; either type it when `demo.bat` asks, or run `set LG01_PASSWORD=...` in the same terminal first |

## Setup on the day (10 minutes)

1. **Gateway:** antenna on, 12 V adapter in. Wait 2 minutes (it is booting).
2. **Laptop ↔ gateway:** LAN cable from the gateway's **LAN** port to the USB-C network adapter on the laptop.
3. **Drone side:** shield on the Uno, antenna on; camera wired (5V/GND to its own supply, GND also to the shield, IO14 → D4, D5 → resistors → IO15).
4. **Power the drone side:** Uno USB into the laptop (so you can see its status) or a power bank; camera supply on.
5. **Double-click `demo.bat`.** It prints:
   - `Gateway OK`
   - `Uno found on COMx` (or "not found", fine if it runs on a power bank)
   - `Receiving. Now press RESET on the camera...`
   - the gallery page opens in the browser and refreshes itself every 3 s.
6. Press **RESET** on the camera. `HELLO node 1` appears: the drone is online.

## The demo script (what to show and say)

| Time | Do | Say | Audience sees |
|---|---|---|---|
| 0:00 | Point at the hardware | "Camera with a person-detection model, a LoRa radio, and a ground gateway. No WiFi, no mobile network: this works where the flood took the infrastructure out." | — |
| 0:30 | Press RESET | "The drone announces itself." | `HELLO` line |
| 0:45 | A teammate walks in front of the camera, 2–3 m away, and stays 10 s | "The camera finds a person on board. It does not stream video: when it is fairly sure it sends their position, 13 bytes, and a quick low-quality picture; when it is surer, a better one." | `DETECT POSSIBLE ...`, later `DETECT LIKELY ...` |
| 1:00 | Wait | "It watches for a second and a half to pick the clearest view, then sends what the person looks like in 6 bytes, then one small picture." | `DESCRIBE track 1: wearing blue, upright`, then `ROI ... (complete)` |
| 1:30 | Switch to the gallery | "This picture is about 550 bytes. A normal photo would be 15,000 bytes and take 24 seconds on this radio; this took under a second." | Picture card with colour swatch, bytes, "complete" |
| 2:00 | Teammate walks out | "When the person leaves the view, we keep their last position." | `LOST track 1 ...` |
| 2:15 | Teammate walks back in | "A new person, or the same one returning, gets one new picture. Pixels once per person, positions often." | Second card |
| 2:45 | (If the trained model is in) point at the green/orange line | "On the ground, a larger trained model double-checks each picture, so false alarms are flagged." | "trained model: person (87%)" |

Key numbers to mention: 13 B per position, 6 B per description, ~450–580 B per picture, 46 ms / 36 ms / 0.6–0.9 s on air at SF7, 50 mW at 433 MHz (legal in Pakistan, < 100 mW).

## If something goes wrong

| What you see | Cause | Do this (in front of the audience, calmly) |
|---|---|---|
| `Gateway ... not reachable` | Gateway still booting, cable in WAN, adapter unplugged | Wait 1 minute; check the LAN port; unplug/replug the adapter; run `demo.bat` again |
| No `HELLO` after RESET | Camera → Uno wire, or no shared GND | Check IO14 → D4 and the GND wire; press RESET again |
| `Uno: no data from the camera yet` | Same as above | Same as above |
| `!! The laptop lost the Uno (USB)` | Camera drawing power through the laptop | Camera on its own supply. Run `demo.bat` again. The radio keeps working meanwhile |
| `DETECT` lines but no picture for 30 s | Camera restarted, or person left during the 1.5 s watch | Stand still 10 s; don't press RESET while a picture is being sent |
| Card says "2 piece(s) lost" | Some tiles never arrived | Normal on a weak or disturbed link; the rest of the picture still shows. Mention it: "only the lost tiles are missing, not the whole picture" |
| Picture shows an object, not a person | The small on-board model was wrong | "That's why the ground double-checks": point at the trained-model line |
| Camera very hot | Normal for this board | The demo build already runs it cooler; unplug for 2 minutes between runs if needed |

Nothing works at all: run `demo.bat --replay ground\recordings\lab_recording.txt` and present the recorded run. The pictures and detections from the real hardware sessions play back in the gallery (no descriptions: those sessions were recorded before DESCRIBE existed).

The recording is **not on GitHub**, because it contains recognisable faces. It is only on the team laptop: copy `ground\recordings\lab_recording.txt` by USB stick if another laptop runs the demo. Any run also saves its own recording as `session.log` in its `ground\out\demo_...` folder.

## Flashing (once, before the rehearsal)

Both boards get the **demo pair**: the camera and the Uno must use the same wire speed (19200). The camera build is
**`sender_demo_nn`** (0.8–0.9 s per frame). Plain `sender_demo` uses the old 2020 library and takes about 59 s per frame.
Easier: `python firmware/flash.py camera` and `python firmware/flash.py uno` (see `docs/SETUP-ANY-LAPTOP.md`).

```
cd firmware
..\sim\.venv\Scripts\pio run -e uno_modem_demo -t upload --upload-port COMx      (Uno, by USB)
..\sim\.venv\Scripts\pio run -e sender_demo_nn -t upload --upload-port COMy      (camera on its USB base)
```

To go back to the 38400 pair: `uno_modem` + `sender_ai_thinker_modem_tflm`. Note: these now share the new picture-sending code (without best view or DESCRIBE). The exact program field-tested on 11 Dec is in git commit `107a138` (`git checkout 107a138 -- firmware` to rebuild it).

What the demo pair adds: camera at 160 MHz and at most 2 checks per second (cooler; the camera's USB log shows `check ... in N ms`, so the real rate can be read on the base board), slower and safer wire, best view, DESCRIBE; Uno answers garbled lines with ERR so the camera resends immediately, never talks over the camera, and its status line counts bad lines and overflows.
