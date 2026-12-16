# 12 — On-board detector timing: why nothing is ever detected

> **Update 16 Dec: fixed.** The cause was the 2020 `TensorFlowLite_ESP32` library (reference kernels). The `sender_demo_nn` build uses Espressif's esp-tflite-micro with ESP-NN (ESP32 MAC16 kernels): measured on the board **103 ms per check and 0.78–0.89 s per frame** (99 frames), 81× faster. A self-test on a fixed input gives −49/49 on the board against −51/51 for the same model on the PC. The numbers below describe the old library and are kept as the record of why it was replaced.

As of 2026-12-16. Measured by reading the camera's own serial log (`detector_tflm.cpp` prints every
candidate check) while a person stood in front of it. Raw capture reproduced below.

## The measurement

Camera on its USB base, `sender_demo` firmware (the 16 Dec build with three certainty levels),
one person standing still in front of the lens in good light:

```
 74.5  person model: ok
 83.0  check 0 (488,264 24x24):   person 0.51 in 8322 ms
 91.3  check 1 (224,168 24x32):   person 0.30 in 8322 ms
 99.6  check 2 (0,0 320x240):     person 0.18 in 8323 ms
107.9  check 3 (320,0 320x240):   person 0.29 in 8323 ms
116.3  check 4 (0,240 320x240):   person 0.20 in 8323 ms
124.6  check 5 (320,240 320x240): person 0.42 in 8323 ms
132.9  check full frame:          person 0.17
142.0  check 0 (8,344 24x32):     person 0.14 in 8322 ms   <- next frame begins
```

## Two findings

### 1. One inference takes 8.3 s, so one frame takes 59 s

Every call to the TFLM person model costs **8322–8323 ms**, with no variation. The detector checks up
to seven candidates per frame (colour patches from `vision::saliency_detect`, the four quadrants, and
the whole frame), so a complete frame is **59 s** — measured from `check 0` at 83.0 s to the next
`check 0` at 142.0 s.

**`FRAME_PERIOD_MS` is therefore dead code in practice.** It was set to 1000 (and before that 500) to
control the frame rate and the heat, but the loop never waits on it: it is compute-bound at roughly
1 frame/minute. The comment at `main.cpp:155` —

```c
setCpuFrequencyMhz(CPU_MHZ);  // cooler build: less heat, slower detection (frames are spaced out anyway)
```

— rests on an assumption that is false. Frames are **not** spaced out by the timer; detection is the
only thing setting the pace, so the 160 MHz cooling choice slows the critical path directly.

### 2. The certainty thresholds cannot be reached by a human

`PolicyConfig` (`sar_policy.h`, mirrored in `sim/policy.py`) requires:

| Level | Requirement | Time at 59 s/frame |
|---|---|---|
| POSSIBLE | mean confidence ≥ 0.50 over 3 frames | **~3 minutes** |
| LIKELY | mean ≥ 0.65 over 5 frames, or one frame ≥ 0.85 | **~5 minutes** |

A person must stand still for **three minutes** before the system will even say POSSIBLE. Three
attempts on 16 Dec produced nothing but `HELLO`s, which is exactly what this predicts.

This supersedes the note in `docs/11` that "the person must stay in view about 8 s before a likely
picture is sent": that figure assumes 1 frame/s actually holds, and it does not.

### Scores are marginal as well

Best candidate in the frame above: **0.51**, on a 24×24 colour patch. The four quadrants scored
0.18–0.29 and the whole frame 0.17. So even given three minutes, the mean would sit near or below the
0.50 POSSIBLE threshold. This matches the note in `detector/esp/README.md` that the current model
"gives real people 23-79% and empty corners up to 64%".

## What follows

The two problems compound: a slow model that also scores poorly. Raising the clock back to 240 MHz
would cut inference to roughly 5.5 s and a frame to ~39 s — still far too slow, and it reintroduces the
overheating of doc 09. **Speed cannot be fixed by the clock.**

Options, in the order they are worth doing:

1. **Replace the model** (`detector/esp/`, open job 1). A smaller or better-matched network fixes
   accuracy and speed together. This is already the team's top priority and the pipeline exists.
2. **Check fewer candidates per frame.** Seven inferences per frame is the multiplier that turns an
   8.3 s model into a 59 s frame. Checking only the two best saliency patches would give ~17 s frames
   with no model change, at the cost of missing people outside those patches.
3. **Recalibrate the thresholds** (open job 3) against measured scores rather than placeholders — but
   only after 1 or 2, since at 59 s/frame no threshold makes the system usable.
4. **Stop advertising a frame rate the board cannot reach.** `FRAME_PERIOD_MS` should either be removed
   or documented as a floor that is never the binding constraint.

Until at least one of these lands, **the certainty levels cannot be demonstrated on hardware**, and
`docs/demo-day.md` should not promise a `POSSIBLE` → `LIKELY` transition in front of an audience.

## Method note

Scores and timings come from the firmware's own log, so they are what the board actually computed — not
a PC re-implementation. The camera must be on its USB base to read them; while it is wired to the Uno
its serial port is unused. On the base it makes five `HELLO` attempts at ~13 s each before entering the
main loop, so **nothing is checked for the first ~74 s** after reset. That delay is itself worth knowing:
it means pressing RESET and immediately stepping in front of the camera tests nothing.
