# Start here: camera model, sending algorithm, heat, compression

Read this before changing anything on the drone side. It says what the system is, where each part lives, how to build and test it, the rules that keep the hardware working, and the open jobs in priority order.

## 1. The system in one paragraph

Flood search and rescue. An **ESP32-CAM** (AI-Thinker, OV5640, classic ESP32, no PSRAM-heavy features) takes a frame, runs a small person model, tracks people, and decides what to send. It has no radio: it writes text lines (`TX <hex>`) over two wires to an **Arduino Uno + Dragino LoRa Shield** (433.5 MHz, SF7, 125 kHz, 17 dBm), which transmits. A **Dragino LG01-P** gateway receives and ACKs; the laptop reads it over SSH and rebuilds pictures (`ground/`). Principle: **meaning often, pixels once**: a 13-byte position, a 6-byte description, and one ~450-byte picture per person instead of a 16 kB photo (26 s at SF7).

Docs worth reading, in order: `docs/09-hardware-results.md` (what the real hardware measured), `docs/11-airtime-and-picture-modes.md` (costs, levels, modes, open items), `docs/08-compression-and-sending.md`, `docs/10-quantization-tables.md`, `protocol/SPEC.md`, `docs/wiring-map.html`.

## 2. Where things are

| Part | Files |
|---|---|
| Camera main loop: capture → detect → policy → send; best view; picture modes | `firmware/src/sender/main.cpp` |
| Person detector on the camera (TFLM, 96×96 grey; candidates = 4 quarters + up to 2 colour patches + whole frame) | `firmware/src/sender/detector_tflm.cpp`, model bytes in `firmware/src/sender/tflm/person_detect_model_data.cpp` |
| Crop + 32×32 JPEG tiles with the header sent once | `firmware/src/sender/roi_codec.cpp` |
| Camera settings (clock 10 MHz on purpose, white balance) | `firmware/src/sender/camera.cpp` |
| Tracker + three-level sending policy | `firmware/lib/sar_policy/` (C++), mirrored exactly in `sim/policy.py` |
| Colour, posture, saliency helpers | `firmware/lib/vision/` |
| Packet format (both ends) | `protocol/SPEC.md`, `protocol/packets.h`, `protocol/packets.py` |
| Wire link to the Uno, and the Uno modem | `firmware/lib/lora_link/lora_link_line.cpp`, `firmware/src/avr/main.cpp` |
| Build variants | `firmware/platformio.ini` |
| Laptop receiver, gallery | `ground/ground_station.py`, `ground/demo.py`, `demo.bat` |
| Simulation and benchmarks | `sim/run_sim.py`, `sim/bench_scheme.py`, `sim/bench_modes.py`, `sim/bench_quant.py` |
| New tiny camera model pipeline | `detector/esp/` (see its README) |

## 3. Build, test, flash

Windows laptop, PlatformIO and Python from `sim/.venv`:

```
cd firmware
..\sim\.venv\Scripts\pio run -e sender_demo                  # build the camera (takes several minutes the first time)
..\sim\.venv\Scripts\pio run -e sender_demo -t upload --upload-port COMx      # camera on its USB base
..\sim\.venv\Scripts\pio run -e uno_modem_demo -t upload --upload-port COMy   # Uno, by USB
cd ..
sim\.venv\Scripts\python -m pytest -q protocol/tests ground/tests sim/tests detector/tests detector/esp/tests firmware/test_host
```

`firmware/test_host` compiles the policy, tracker, vision and packet code for the PC (zig) and checks the C and Python encoders produce the same bytes. Run all tests after every change; a policy change must change `sim/policy.py` and `firmware/lib/sar_policy` together.

## 4. Rules that keep the hardware working

- **Flash camera and Uno as a pair.** `sender_demo` / `sender_demo_detail` go with `uno_modem_demo` (wire at 19200). `sender_ai_thinker_modem_tflm` goes with `uno_modem` (38400). A mixed pair stays silent.
- **Do not raise the camera clock above 10 MHz** (`camera.cpp`): 20 MHz fixes the green tint but the board overheats and resets within minutes (doc 09). The tint is corrected on the laptop instead.
- **Power:** the camera needs its own 5 V supply (GND shared with the shield). On the Uno's 5 V the regulator overheats and the ESP32 brown-out resets; the laptop's USB ports also drop out.
- **IO15 gets the Uno's 5 V signal through a divider** (1 kΩ in line, 2 kΩ to GND). IO14 → D4 is direct.
- **No PSRAM-hungry changes without checking:** the TFLM arena is 81 KB, the model ~300 KB in a huge_app partition.
- Pictures of people are recorded in `ground/recordings/` and are **kept out of git** (public repo).

## 5. Rules for the repo

- Commit messages: Conventional Commits, imperative, explain why. **No co-author or tool attribution lines.**
- The training PCs get every change through git: they run `git pull` then `tmp/next.ps1` (Windows) or `bash tmp/next.sh` (Ubuntu). Do not send commands any other way. Progress of a training run appears on branch `lab-log`.
- Doc numbers: next free is 12.

## 6. Open jobs, highest value first

1. **Replace the camera's person model.** The current one scores real people 23–79 % and empty corners up to 64 % on our own frames (tested by running the exact model on the PC, so it is the model, not the code). Pipeline: `detector/esp/` → `make_crops.py` (add ground-level pictures from our camera with `--extra`), `train_esp.py` (exports a drop-in `.cpp` with the same interface), `eval_old_vs_new.py`. Its TensorFlow part has never run yet: start with the README's 2-minute trial. On the board, `person model: ok` in the serial log proves it loaded.
2. **Run the three-level policy and picture modes on the board** (`sender_demo`). Built and unit-tested, never flashed. Expect: `DETECT POSSIBLE` then `DETECT LIKELY` on the laptop, a badge per picture in the gallery.
3. **Calibrate 50 / 65 / 85 %** (`PolicyConfig` in `sar_policy.h` and `sim/policy.py`) on the new model's scores: real people vs the 11 Dec false alarms (a chair at 80 %, a wall with text).
4. **Heat:** separate 5 V supply + 470–1000 µF capacitor; then measure whether `FRAME_PERIOD_MS` can go back from 1000 to 500.
5. **Where in the frame:** add one byte to DESCRIBE saying which candidate found the person (quarter, colour patch + its colour, whole frame). Change `protocol/SPEC.md`, `packets.h`, `packets.py`, the tests, `main.cpp` and the gallery together.
6. **Custom quantisation table** `chroma_keep` (doc 10): same sharpness, half the colour error at the same bytes, zero cost per picture (cached header). Needs the ESP32 JPEG encoder (`fmt2jpg`) to accept a custom table.
7. With 1 frame/s the person must stay in view about 8 s before a "likely" picture is sent: tell the demo team (`docs/demo-day.md`).

## 7. What not to do

- Do not change `uno_modem` / `sender_ai_thinker_modem_tflm` behaviour silently: they are the known-good fallback pair. Add new build environments instead.
- Do not send full frames over LoRa or raise the transmit power (17 dBm is under Pakistan's 100 mW limit at 433 MHz).
- Do not commit datasets, `.pt` files outside `detector/results/`, or pictures from the lab sessions.
