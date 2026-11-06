# Shared codec integration evidence

## Implemented revisions

- Baseline: `b556b99`, tagged `baseline/hpcm-foundation-2026-11-06`.
- `97be87f`: usable `CodecSession`, file-to-file encode/decode CLI, explicit binary backend and actual-file acceptance checks.
- `62049c7665f4e9881a3646f0d865c1991e21f038`: evaluation consumes that runtime, verified fixture restoration, namespaced source snapshots, and reviewed malformed-stream safeguard.

The feature is on `feat/shared-codec-runtime`. Main and the original/overlap reference manifests remain preserved. Installation and ordinary commands are described in [codec usage](CODEC_USAGE.md).

## Functional proof

Twenty required real-photograph integration groups passed after the review fix in 205.837 seconds; 28 unit checks passed. The public path exercises all 24 Kodak and eight preselected native-resolution CLIC photographs. It actually encodes, saves, reads and decodes compressed files; audits all 12 residual/index vectors, latents and reconstructed tensors across the three backends; and compares saved PNG pixels.

A real odd-sized JPEG crop is encoded outside the repository, its source is deleted, and a fresh process decodes the file from copied packages containing no docs/data/results directories. Explicit model/native paths are the only project artifact prerequisites for ordinary use. Additional checks cover existing-file protection, damaged/checkpoint-mismatched containers and restoration after a real decode interruption.

The fixture restoration command was tested on the actual 334-file archived baseline. It restores missing verified bytes, refuses changed existing files, rejects a symlink destination outside the root, and does not restore old source over current implementation.

## Review finding and fix

Independent review found a real reference-coder defect at the new public boundary. Checksummed real main streams truncated to one or eight bytes incorrectly returned success and wrote PNGs via the original unbounded native decoder. Isolated child-process regression checks reproduced both false successes.

Before any new immutable file reaches that preserved coder, the session now validates a full decode through the bounds-checked native backend. It remembers only one validated file identity; it never caches reconstructed output. Every requested reference decode still executes the original model/coder. Failed validation does not reach it. All modes therefore require the bounded coder. The isolated regression now rejects both cases cleanly; subsequent complete integration and independent narrow review passed.

First-file upstream latency includes this preflight. Repeated-file benchmark audits/warm-ups validate it before timing; metadata records that policy. This is a safety condition on reference use, not an extra claimed codec acceleration.

## Complete integrated Kodak session

`results/shared-codec-kodak-v1/report.json` identifies source revision `62049c7`, snapshots both packages, and passed its final source/native guard. Its early metadata, source snapshots, saved files, raw samples and final report also passed the independent analysis command; see `results/shared-codec-kodak-analysis-v1.json`.

| Fixed split | Images | Native serial speedup vs upstream | Native overlap speedup vs upstream | Overlap speedup vs native serial |
| --- | ---: | ---: | ---: | ---: |
| Development | 6 | 1.04414× | 1.05145× | 1.00701× |
| Reporting | 18 | 1.04222× | 1.05039× | 1.00784× |

Reporting latency reduction is **4.7977%** for native overlap and **4.0514%** for native serial. All 2,160 timed outputs were exact. This completed shared-runtime session supersedes the need to use the earlier recovered Kodak observations for the current revision; those historical records remain explicitly provisional and unchanged.

## Complete integrated native-resolution CLIC session

`results/shared-codec-clic-v1/report.json` completed on the same source revision with all eight preselected native-resolution images and 720 exact timed outputs. Its source/native final guards and metadata/snapshot/file/raw-sample analysis passed; see `results/shared-codec-clic-analysis-v1.json`.

| Fixed split | Images | Native serial speedup vs upstream | Native overlap speedup vs upstream | Overlap speedup vs native serial |
| --- | ---: | ---: | ---: | ---: |
| Development | 2 | 1.02588× | 1.03025× | 1.00426× |
| Reporting | 6 | 1.03788× | 1.04711× | 1.00890× |

Held-out latency reduction is **4.4995%** for native overlap and **3.6495%** for native serial. Together the two complete integrated sessions contain **2,880 exact timed reconstructions**. Their reported speedups compare backends within each session; they are not an additional 4–5% improvement over the already optimized foundation.

## Persistent ordinary-use example

The installed `.venv/bin/hpcm-codec` was invoked from `/tmp` on a saved new-evaluation file. Its actual PNG is `artifacts/examples/shared-codec/kodim01.png`, with command metadata in `decode.json` and a saved pixel/hash check in `verification.json`. PNG pixels match the preserved original-decoder PNG exactly; compressed bytes also match the preserved file.

This cold example recorded setup **2870.63 ms**, synchronized first decode **2072.33 ms**, and full file operation **2117.51 ms** excluding setup. It exposes startup/lazy GPU costs that warmed prepared-session comparisons exclude. Single-command timing is diagnostic; the saved example establishes real file usage outside a test or benchmark runner.

## Measurement limits and research status

Each photo/backend receives 10 warm-ups and 30 measured decodes in six rotated rounds. Timers call the actual public `CodecSession.decode`, including container parsing, the operation gate, context activation/restoration, model work and cropping, with CUDA synchronization. They exclude file I/O, encoding, audit capture and model/table setup. Every timed tensor is compared after its timer. Full user file-operation costs are reported separately by the CLI.

These are controls on one laptop with one fixed pretrained model and small fixed datasets. Current full-model measurements are single sessions for this implementation. They establish integration and observed relative latency, not device generalization, formal confidence across sessions, or a new research method.

Next research remains focused on GPU stage-3 priors and synthesis, after this usable codec integration. Generic compilation or graph capture is a control; a distinct research method still needs its own hypothesis, prior-art check, exact real-file validation and held-out benefit.

## Recorded integration checkpoint

`docs/revisions/2026-11-06-shared-codec.json` records source IDs, model/configuration, verification counts, report summaries and every archived evidence digest. The local archive `artifacts/releases/hpcm-codec-0.1.0/evidence.tar.gz` contains 104 measured/source-snapshot/example files; all member sizes and SHA256 values were verified after packing. Original foundation fixtures remain in their separate baseline archive. No remote publication was performed.
