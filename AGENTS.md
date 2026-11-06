# Project working rules

- Preserve the original HPCM baseline. `docs/baseline-reference.json` identifies immutable baseline source and first-measurement artifacts. Add separate variants and new result directories; never overwrite historical measurements or edit the pinned upstream checkout.
- Keep the pretrained checkpoint fixed and verify its digest against the preserved baseline before comparisons.
- Decoder, scheduling, and bitstream changes require real-photograph integration: image loading, actual encoding, saved compressed files, reading, native decoding, and exact comparison of residual symbols, table indices, latents, and reconstructed tensors.
- Use the full Kodak manifest and clearly label derived crops or other workloads. Random/generated images, fake decoder outputs, empty assertions, and smoke-only runs do not establish integration correctness or performance.
- Keep small unit fixtures only where they catch meaningful boundary or numerical errors. Deliberate fault injection during a real decode is appropriate for recovery tests; it must not replace decoder results with fabricated successes.
- The explicit integration command must fail on missing data, CUDA, checkpoint, or native coder rather than skip to green. Run it with `.venv/bin/python -m unittest discover -s tests/integration -v`.
- Performance claims require repeated real-image measurements, same-session upstream and serial controls, rotating order, raw samples, and separate development/reporting summaries. Never infer acceleration from the test count or a profiled/smoke timing.
- Report regressions, negative results, limited domains/resolutions, and any unverified behavior honestly. Ordinary documentation changes do not require repeating GPU benchmarks.
