# Progress — plan: docs/superpowers/plans/2026-11-06-hpcm-overlap.md

- User authorized overlap implementation and explicitly requires preserved baseline and substantive real-world integration.
- Baseline file/artifact hashes captured before editing; baseline code and upstream remain untouched.
- Pre-flight: file format returns the exact upstream strings/shape consumed by validation and evaluator; variants share the original model and require strict restoration. No conflicting interfaces identified.
- Task 1: in progress.
- Ruling: use Kodak's complete 24 real photographs with a fixed development/reporting split, plus real-photo crops for odd dimensions. This establishes natural-image evidence at these sizes, not arbitrary modern camera-resolution performance.

- Task 1: complete. Full 24-photo Kodak dataset downloaded/verified, sources/dimensions/checksums and fixed split saved. Original baseline remains unchanged. Research files include complete byte accounting and integrity checking.
- Task 2: variants and real-data audit implemented. Initial 24-photo + odd-crop + file/exception suite passed (4 scenario groups). A real payload bit-flip initially exposed absent corruption detection; added header/payload SHA256 and targeted regression passed. No generated image integration remains.
- Review: independent reviewer found fixed-checkpoint enforcement, paired/control ratio reporting, and an exception-test coverage gap. All accepted after source inspection. Checkpoint/ratio tests observed RED on missing guards; implementations added and 12 focused unit tests pass. Exception scenario now interrupts actual photograph decoding after fusion is queued and after GPU work is submitted; profile scenario verifies the real fusion/native paths execute.
- Task 2 final expanded GPU suite: running. Task 3 repeated evaluation: pending that verification.

- Task 2 expanded suite: complete. All 6 real-data scenario groups pass, covering every photograph, odd geometry, real corruption, checkpoint tampering, interruption during pending/submitted fusion, and actual fusion/native trace paths. Added one further cold-model file-decode test to run after timed evaluation so GPU tests do not contaminate measurement.
- Task 3: full 24-image rotated 30-repeat/variant evaluation running in results/overlap-kodak-v1/. No HPCM implementation files will change during the run. Progress/result files are marked incomplete until all cases and final preservation checks pass.
- User testing requirements persisted in root AGENTS.md. Focused numerical/boundary tests remain; synthetic GPU integration and dtype-only assertion were removed.

- Active measured run: exec session 26198, results/overlap-kodak-v1/. Poll/resume this run after interruption; do not start a competing GPU job or rewrite its output. At last inspection 16/24 images completed, all timed reconstructions exact. After completion run the expanded 7-group integration suite including the fresh-decoder scenario.

- Active run finished successfully (session 26198 closed). 24 images, 3 variants, 30 measured decodes per variant/image = 2160 exact checked reconstructions. Reporting-set geometric mean speedup vs unchanged HPCM 1.0201298783358506x (1.973266% lower latency); vs serial control 1.0277201423385631x. Original baseline hashes unchanged.
- Separate trace: 12 CPU rANS regions, 10 GPU fusion regions, 11.008342 ms fusion spans and 4.4211865 ms intersection with native CPU entropy decoding. This is instrumented annotation-span evidence, not the unprofiled speedup metric.
- Final verification: 12 unit tests pass and 7 required real-data CUDA scenario groups pass (47.963s), no skips. Includes every real photograph, exact saved-file round trips, fresh decoder without encoder state, odd crop, actual corruption, changed checkpoint, interrupted decode and execution-path trace.
- Review gaps fixed before measurement: checkpoint must match frozen first-baseline digest; paired per-round/per-image and split-level ratios include original and serial controls; exceptions now occur during real deferred/submitted decoding and restoration is verified for all overrides.
- Measured implementation and test files archived in results/overlap-kodak-v1/source-snapshot/ after hash verification. README and docs/overlap-evidence.md contain results, limits, raw links and reproduction commands.
- Task 2: complete. Task 3: complete. No deferred review findings. No GPU jobs remain pending. All acceptance conditions met for this experiment; do not present it as broad device/domain or publication validation.
