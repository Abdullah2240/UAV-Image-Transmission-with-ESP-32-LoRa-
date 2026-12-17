# Packet protocol v1

Single source of truth for `protocol/packets.py` (ground station, simulation) and `protocol/packets.h` (firmware). All multi-byte integers are **big-endian**. LoRa already provides payload length and a 16-bit CRC, so packets carry neither. Max payload 255 bytes.

## Common header (2 bytes)

| Byte | Bits | Field |
|---|---|---|
| 0 | 7–5 | `type` (table below) |
| 0 | 4 | `ack_req` — sender wants an ACK |
| 0 | 3–0 | `node` — sender id 0–15 |
| 1 | 7–0 | `seq` — wraps at 256 |

| type | Name | Direction |
|---|---|---|
| 0 | HELLO | drone → ground |
| 1 | DETECT | drone → ground |
| 2 | ROI_INFO | drone → ground |
| 3 | ROI_TILE | drone → ground |
| 4 | ACK | ground → drone |
| 5 | LOST | drone → ground |
| 6 | HDR | drone → ground |
| 7 | DESCRIBE | drone → ground |

## Bodies

**HELLO** — origin for all later positions.
`lat_e7:i32, lon_e7:i32, sf:u8, frame_w_div8:u8, frame_h_div8:u8` (11 B)

**DETECT** — `t_ds:u16` (time in 0.1 s, wraps) then 1–27 records of 9 B:
`track:u8, cls_conf:u8 (class<<4 | conf_q4), east_dm5:i16, north_dm5:i16, vx_dms:i8, vy_dms:i8, size:u8 (w_q4<<4 | h_q4)`
- class = certainty level (1 possible, 2 likely). conf = average over the recent frames in which the person was seen, not the last frame.
- conf_q4 = round(conf × 15); east/north in 0.5 m units from HELLO origin; vx/vy in 0.1 m/s; w/h in 0.25 m (0–3.75 m).

**ROI_INFO** — `track:u8, roi:u8, w:u16, h:u16, tile:u8, codec:u8, quality:u8, n_tiles:u8, why:u8 (rule<<4 | reason), score:u8 (%), t_ds:u16` (14 B). `t_ds` is when the picture was taken, in 0.1 s on the same camera clock as DETECT (added 17 Dec, so the ground can show capture → arrival). The ground also reads the older 10 B and 12 B bodies.
- `rule` = the sender rule that triggered the picture: 1 possible (average), 2 likely (average), 3 likely (very sure more than once), 0 not given. `score` = the confidence that rule saw.
- `reason` = the occasion: 1 new person, 2 resent (no ACK), 3 clearer view, 4 raised from possible to likely.
- Cameras flashed before this field send 10 B; the ground accepts both. The Uno and the gateway read only track and roi.
- codec 0 = stripped-JPEG tiles (B3), 1 = luma tiles + chroma/8 (B2), 2 = full JPEG (A).

**ROI_INFO is repeated at the start of every resend round.** The ground ignores a repeated ROI_INFO for the same (track, roi), and keeps tiles per (track, roi) even if their ROI_INFO was lost.

**ROI_TILE** — `track:u8, roi:u8, index:u8, data[...]` (≤ 250 B data). Tiles in raster order; one or more tiles per packet allowed by concatenating `len:u8 + bytes` when codec 0 tiles are small: **v1 rules: one tile per packet; at most 32 tiles per ROI (ACK bitmap is 32 bits); a tile that encodes to more than 250 B is re-encoded at lower quality.**

**HDR** — JPEG header for a (quality, tile_w, tile_h, mode) combination: `quality:u8, tile_w:u8, tile_h:u8, mode:u8 (0 = RGB/YCbCr, 1 = grey), part:u8, n_parts:u8, bytes[...]`. Ground caches by (quality, tile_w, tile_h, mode). Each part is sent with `ack_req` set and repeated until the ground ACKs it; the drone marks a header as known only when every part is ACKed. The ground station keeps headers on disk, so a restarted ground station still decodes tiles.

**ACK** — the ground node tracks the tile bitmap per (track, roi) **taken from the tile headers**, so a lost ROI_INFO never mixes bitmaps of two ROIs. The drone accepts a tile ACK only if its track and roi match the ROI being sent. Fields: `acked_seq:u8, track:u8, roi:u8, bitmap:u32 (bit i = tile i received), rssi_neg:u8 (−dBm), snr_q4:i8 (dB × 4)` (9 B)

**LOST** — `track:u8, east_dm5:i16, north_dm5:i16, t_ds:u16` (7 B)

**DESCRIBE** — what the person looks like, sent once per person just before their picture: `track:u8, colour:u16 (RGB565, main clothing colour), pose:u8 (0 unknown, 1 upright, 2 lying)` (4 B). Six bytes on air (≈ 36 ms at SF7) give a rescuer "red, lying down" even when no picture can be sent.

## Sizes (with header)

| Packet | Bytes | SF7 airtime |
|---|---|---|
| DETECT, 1 person | 13 | 46 ms |
| DETECT, 3 people | 31 | 72 ms |
| ACK | 11 | 46 ms |
| DESCRIBE | 6 | 36 ms |
| ROI_TILE, full | 255 | 400 ms |
