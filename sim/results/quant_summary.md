# Quantization-table benchmark

Crops: 30 (real camera + COCO), ROI 64x64 sent as 4 tiles of 32x32.
Bytes are entropy data only: the header carries the table and is sent once and cached,
so a custom table costs nothing per picture.

## Median payload bytes to reach an SSIM target

| Table | SSIM 0.70 | SSIM 0.80 | SSIM 0.90 | colour error @ SSIM 0.80 |
|---|---|---|---|---|
| `annexk` | 252 | 384 | 862 | 1.2 |
| `flat` | 285 | 445 | 830 | 1.1 |
| `lowfreq` | 263 | 391 | 859 | 0.9 |
| `chroma_keep` | 268 | 396 | 876 | 0.8 |

Lower is better in every column. `annexk` is the table the codec uses today.

## At a fixed byte budget

Matching on SSIM hides the real comparison: what we actually have is an airtime budget,
so the fair question is what each table delivers for the same bytes.

| Budget | Table | median SSIM | median colour error |
|---|---|---|---|
| 300 B | `annexk` | 0.7667 | 1.31 |
| 300 B | `flat` | 0.7537 | 1.85 |
| 300 B | `lowfreq` | 0.7670 | 0.99 |
| 300 B | `chroma_keep` | 0.7685 | 1.00 |
| 450 B | `annexk` | 0.8354 | 0.97 |
| 450 B | `flat` | 0.8175 | 1.28 |
| 450 B | `lowfreq` | 0.8310 | 0.65 |
| 450 B | `chroma_keep` | 0.8327 | 0.49 |
| 600 B | `annexk` | 0.8716 | 0.54 |
| 600 B | `flat` | 0.8617 | 1.10 |
| 600 B | `lowfreq` | 0.8664 | 0.38 |
| 600 B | `chroma_keep` | 0.8678 | 0.36 |

The project's measured median payload on hardware was 447 B (docs/09), so the
450 B rows are the operating point.
