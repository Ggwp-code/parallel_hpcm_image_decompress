# HPCM fusion overlap and real-photograph validation

User authorization: continue the overlap experiment, preserve the baseline, and validate real-world use cases with actual photographs and compressed files. Placeholder tests and synthetic-image integration evidence do not meet acceptance.

## Preservation and scope

Keep `hpcm_bench/baseline.py`, `hpcm_bench/protocol.py`, the clean upstream checkout, and all first-baseline measurements unchanged. `docs/baseline-reference.json` records their hashes before this work. New output goes to new, nonexisting experiment directories. Keep the checkpoint and coding tables fixed; do not retrain or change context dependencies.

## Selected experiment

Compare `upstream`, `deferred-serial`, and `fusion-overlap`. The latter two use the same host-index preparation and deferred context-fusion mechanism. Serial control explicitly waits for fusion before native entropy decoding; overlap queues fusion on the current CUDA stream and executes native CPU entropy decoding while the GPU works.

Intercept only the three attention modules and `decompress_symbols` during a decoder call. An attention request records its original function and inputs and returns a private output tensor. After probability indices and CDF tables have reached the CPU, compute the pending fusion and copy its result into that tensor. Decode the current symbols on CPU, then assemble their GPU output as upstream does. The current CUDA stream orders all GPU accesses to the updated context. No thread pool, new GPU stream, dependency pruning, or rANS change is required for this first experiment. Restore every override on exit, including exceptions; reject multiple pending updates or unfinished work.

The private output tensor introduces a copy. The serial control includes that same cost. Report overlap against both the original baseline and the serial control; a speedup against the slower control alone does not establish an improvement over HPCM.

## Real data and file workflow

Download all 24 photographs from https://r0k.us/graphics/kodak/ and record filenames, SHA256, dimensions, and sources. Freeze IDs 01–06 as development and 07–24 as reporting before measuring variants. The collection contains both portrait and landscape photographs; it is a limited benchmark, not proof for all camera resolutions or image domains.

Integration must use real image loading → RGB tensor → encoder → actual entropy payloads → research file serialization → file read → decoder → cropped reconstruction. Also exercise odd-dimension crops from real photographs; label these as derived workloads. Do not use generated random images as integration evidence, replace model methods with fake outputs, or skip missing CUDA/data checks in the explicit integration suite.

Use a small research file format (`HPCMB001`) containing original/padded/hyperprior dimensions, two payload lengths, checkpoint SHA256, and a SHA256 integrity digest over the metadata and payloads, followed by the unchanged main and hyperprior payloads. The header is 112 bytes. The version defines HPCM-Base and the fixed 60-entry scale table. Count every byte of this file when reporting container bitrate. Reject wrong checkpoint, invalid geometry, truncated payload, trailing bytes, bad magic, or failed integrity before codec execution. This is an experimental format, not a standards-compatible codec.

## Correctness

Encode once with upstream HPCM. Capture a reference decode's 12 integer-symbol and probability-index vectors and its main latents and reconstruction. Every variant decodes the exact same file and must match all these tensors exactly. Audit independently of timing and repeat variant decodes to detect state leakage. Verify baseline restoration after success and after an exception. Keep meaningful small unit tests for invalid indices, timing math, provenance and padding; remove the synthetic GPU test and low-value dtype-only test.

## Measurement

Use batch one and fixed single-thread neural CPU settings. For each real image, warm up each variant 10 times, then collect six rounds of five clean samples per variant (30 total). Rotate variant order by round to reduce ordering bias; retain per-round samples and paired ratios. Synchronize CUDA at full decoder timer boundaries, including final crop. Audits, encoding, file I/O, profiling, and result writing stay outside clean timers. Save a baseline measurement in the same session; never compare only with the historical 173 ms result.

Record implementation file hashes, dataset/checkpoint/native hashes, runtime/device settings, payload and full-container bytes, raw samples, latency summaries, per-image ratios, and memory. Report development and reporting summaries separately using geometric mean per-image speedup, plus each image's result. Do not promise or assert a speedup. Profile one real development image separately to inspect CPU rANS/GPU fusion overlap; distinguish measured trace evidence from merely submitted asynchronous work.

## Finish conditions

- Actual full-photograph integration runs pass with all three variants and exact audits.
- Malformed-file and odd-dimension real-photo scenarios are checked.
- Full 24-image repeated evaluation is run and raw results saved; historical baseline hashes still match.
- An independent review checks scheduling safety, restoration, real-data integration, and measurement validity.
- Any regression or limited/no benefit is reported honestly; further mechanisms need separate evidence.
