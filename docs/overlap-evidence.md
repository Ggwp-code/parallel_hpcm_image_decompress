# HPCM fusion-overlap evidence — 2026-11-06

This experiment preserves the original baseline and compares actual HPCM-Base decoding of all 24 Kodak photographs. The fixed development set is IDs 01–06; the reporting set is 07–24. No generated images or fake decoder outputs are used as integration or performance evidence.

## Measured outcome

| Split | Images | Overlap speedup vs unchanged HPCM | Corresponding latency reduction | Speedup vs matched serial control |
| --- | --- | --- | --- | --- |
| development | 6 | 1.01880× | 1.845% | 1.02768× |
| reporting | 18 | 1.02013× | 1.973% | 1.02772× |
| all | 24 | 1.01980× | 1.941% | 1.02771× |

Speedups are geometric means of per-image median latency ratios. Each variant has 30 timed decodes per image, collected as six rotating rounds of five samples after 10 warm-ups. Raw paired round ratios and per-image medians are retained. The serial control is slightly slower than unchanged HPCM because it includes the same deferred-output machinery and copy plus an explicit synchronization; its larger ratio must not be presented as the gain over original HPCM.

This is a modest improvement from one controlled session on the RTX 3070 Laptop GPU. It is not a cross-device claim, confidence interval, or publication-novelty result. The historical 173.18 ms one-image result remains intact; speedups above use the same-session unchanged control instead.

## What was actually exercised

The pipeline loads a real photograph, converts to RGB, pads, encodes with the pretrained model and actual rANS coder, writes a `.hpcm` file, reads and checks that file, and decodes it with all three variants. The outputs are compared against actual upstream decoding, including all 12 symbol/index vectors, main latents, and reconstructed tensors. Variant audits are repeated outside clean timers.

All **2160 measured reconstructions** match the reference exactly. Every measured output is checked after its timer stops. Encoding, file I/O, exact tensor audits, PNG writing and profiling are excluded from latency measurements. Hyperprior decoding, probability prediction, transfers, native entropy decoding, synthesis and final cropping remain inside them.

The three variants are:

- `upstream`: original pinned HPCM decoder and weights.
- `deferred-serial`: identical host preparation and deferred fusion output machinery, with a wait before native CPU entropy decoding.
- `fusion-overlap`: submit fusion on the existing CUDA stream, then execute native CPU entropy decoding concurrently. Later dependent GPU work is ordered on that same stream.

The 112-byte research header stores geometry, checkpoint identity and an integrity digest over header metadata and payloads. Complete-container rates count every header and payload byte. All variants decode the identical file; neural weights, coding tables and compressed payloads remain fixed.

## Trace evidence

A separate instrumented decode contains **12 native CPU rANS regions** and **10 GPU fusion regions**. GPU fusion annotation spans total **11.008 ms**; their intersection with native CPU entropy-decoding regions is **4.421 ms**, about **40.2%** of those fusion spans. This supports actual CPU/GPU overlap in that trace. Instrumented span intersections are diagnostic and are not substituted for the clean latency results.

## Per-photograph results

All medians below are milliseconds. Original and decoded image dimensions are either 512 × 768 or 768 × 512. Bytes include the complete research file.

| Kodak ID | Split | Unchanged | Serial control | Fusion overlap | Speedup vs unchanged | File bytes |
| --- | --- | --- | --- | --- | --- | --- |
| 01 | development | 174.153 | 175.520 | 171.004 | 1.01841× | 22804 |
| 02 | development | 173.086 | 174.566 | 169.955 | 1.01842× | 5952 |
| 03 | development | 174.039 | 175.494 | 170.641 | 1.01991× | 5892 |
| 04 | development | 163.825 | 165.750 | 160.903 | 1.01816× | 7648 |
| 05 | development | 177.162 | 178.456 | 173.785 | 1.01943× | 24300 |
| 06 | development | 176.788 | 178.288 | 173.584 | 1.01846× | 17512 |
| 07 | reporting | 175.869 | 177.280 | 172.843 | 1.01751× | 9092 |
| 08 | reporting | 177.744 | 179.513 | 174.075 | 1.02108× | 23388 |
| 09 | reporting | 165.077 | 166.090 | 161.552 | 1.02182× | 7152 |
| 10 | reporting | 165.415 | 166.643 | 161.997 | 1.02110× | 7344 |
| 11 | reporting | 176.579 | 178.112 | 173.332 | 1.01873× | 12888 |
| 12 | reporting | 175.888 | 177.020 | 172.392 | 1.02028× | 5872 |
| 13 | reporting | 179.357 | 180.224 | 175.670 | 1.02099× | 38732 |
| 14 | reporting | 177.280 | 178.861 | 174.063 | 1.01848× | 17740 |
| 15 | reporting | 175.945 | 177.435 | 172.971 | 1.01720× | 7332 |
| 16 | reporting | 176.520 | 177.875 | 173.070 | 1.01993× | 9924 |
| 17 | reporting | 165.585 | 166.988 | 162.352 | 1.01991× | 9016 |
| 18 | reporting | 167.284 | 168.158 | 163.332 | 1.02420× | 20732 |
| 19 | reporting | 166.454 | 167.449 | 162.980 | 1.02131× | 9992 |
| 20 | reporting | 176.116 | 177.700 | 173.064 | 1.01764× | 6780 |
| 21 | reporting | 177.567 | 178.963 | 173.914 | 1.02100× | 16304 |
| 22 | reporting | 177.168 | 178.440 | 173.971 | 1.01838× | 12472 |
| 23 | reporting | 176.266 | 177.655 | 172.994 | 1.01891× | 5456 |
| 24 | reporting | 178.864 | 179.903 | 174.689 | 1.02390× | 20300 |

## Inspect and reproduce

Final verification passed **12 focused unit tests** and **7 real-data CUDA integration scenario groups**, with no skips. The multi-image scenario runs all 24 photographs through actual saved-file round trips and repeated exact variant comparisons. Other scenarios cover header/payload corruption, checkpoint tampering, odd geometry, real interruptions with pending/submitted work, an actual scheduling trace, and a freshly loaded decoder that has never encoded the photograph. Small unit fixtures protect numerical and failure boundaries; they are not presented as real-world integration evidence.

An independent review found three material gaps: checkpoint identity enforcement, paired/control ratio reporting, and interruption-test coverage. They were corrected before the timed run. Regression guards and the complete real-data suite passed afterward. The reviewer did not judge runtime overlap or performance; the subsequent measured run and saved trace provide that machine-specific evidence.

- [Raw experiment report](../results/overlap-kodak-v1/report.json)
- [CSV comparison](../results/overlap-kodak-v1/comparison.csv)
- [Separate CPU/CUDA overlap trace](../results/overlap-kodak-v1/overlap-trace.json)
- [Actual compressed photograph 01](../results/overlap-kodak-v1/files/kodim01.hpcm)
- [Decoded photograph 01](../results/overlap-kodak-v1/files/kodim01-decoded.png)
- [Decoded portrait photograph 04](../results/overlap-kodak-v1/files/kodim04-decoded.png)
- [Frozen original baseline hashes](baseline-reference.json)
- [Real dataset identities and sources](kodak-manifest.json)
- [Measured implementation snapshot](../results/overlap-kodak-v1/source-snapshot/hpcm_bench/evaluate.py)

The report records checkpoint, dataset manifest, native binary, and measured implementation hashes. Source files were copied into the run's `source-snapshot/` after verifying those hashes. Historical baseline source/artifacts and the pinned upstream checkout remain unchanged.

Run commands from the root README with a **new output directory** for every measurement. Existing directories are rejected to preserve evidence. The explicit integration suite fails when required real data, weights, native coder, or CUDA is unavailable.

## Limits

The tests exercise real compressed-file use, accidental corruption, wrong checkpoints, odd-size crops, actual interrupted decoding, and a fresh decoder with no encoder state. Performance evaluation covers the complete Kodak collection at its native sizes, with one checkpoint and one laptop GPU. It does not establish performance for 4K/mobile camera photos, screenshots/documents, other rate points or other devices. Repeated independent sessions and more image domains remain useful next validation steps. Synthesis and fine-scale context prediction still dominate substantial parts of latency, limiting the opportunity from fusion overlap alone.
