# Shared codec integration contract — implemented

## Goal

Turn the existing validated decoder components into one usable local file-to-file codec path. The same path must serve ordinary usage, regression checks and performance evaluation. This integration promotes existing behavior; it does not claim a new research method.

The baseline-only preparation is complete and recorded as b556b99. The user subsequently authorized starting this contract. The shared runtime, file commands, validation, restoration and evaluation are implemented. Evidence is in docs/shared-codec-evidence.md and progress in docs/superpowers/plans/2026-11-06-shared-codec-progress.md. The GPU research candidate remains a future scope.

## Sequence and alternatives

Recommended sequence: establish the current source checkpoint, integrate the existing codec, then resume GPU optimization research. Continuing GPU experiments immediately would leave the application and revision-tracking gaps unresolved. Building a UI/service now would add scope while the underlying codec boundary remains unsettled.

The recommended approach is a thin integration layer reusing the proven model setup, container handling and native backend. Preserve immutable reference files; do not rewrite the codec or copy a second implementation into a new application. Exact module/package names remain an implementation choice.

## User-visible contract

1. Encode an arbitrary supported RGB photograph into an actual `.hpcm` file with the fixed checkpoint.
2. Decode that file in a fresh process and save a PNG without reading experiment directories or requiring the original photograph.
3. Select original, native binary serial, or native binary plus overlap through one explicit configuration. The initial candidate default is native binary plus overlap.
4. Report input/output dimensions, complete file bytes and the chosen model/backend. Report full operation time separately from synchronized decoder-only time.
5. Reject incompatible checkpoints, malformed files and missing required runtime components with useful errors. Do not silently substitute a different decoder configuration.

PNG serialization must use one documented rounding rule. Compare pre-serialization reconstructed tensors exactly against the original decoder; compare saved PNG bytes/pixels using the same serialization rule. Compression remains lossy with respect to the source photograph.

## Shared runtime boundary

A single codec session should own checkpoint/native loading, prepared tables, device configuration and backend lifetime. It should expose encoding and decoding to both the ordinary file path and the benchmark adapter. Ordinary use may require the model/native artifacts, but not test datasets, frozen benchmark reports or study-selection files.

Keep one active decode per session/process initially because current backend activation changes module-level state. Do not imply thread-safe or multi-request service behavior. Preserve the fixed trained dependency graph and existing file format.

Move experiment-only selection, raw timing, source snapshots and statistics behind the evaluation boundary. The selected baseline configuration must be a declared revision setting, rather than an implicit read of `results/stage-study-*/report.json` during ordinary decoding.

## Proposed implementation revisions

These are future change boundaries, not invented historical commits.

| Revision | Concrete change | Required acceptance evidence |
| --- | --- | --- |
| Baseline checkpoint | Record existing source, evidence inventory and this contract | Hash audit and actual source commit; no decoder changes |
| Codec integration | Shared runtime and file-to-file entry point using existing components | Encode a real external photo, persist file, fresh-process decode, exact upstream-equivalent result |
| Validation integration | Route real-data regression checks through that entry point; declare artifact dependencies | Full 24 Kodak and eight selected CLIC images; selected binary backend; odd geometry, damaged file, wrong checkpoint and cleanup after failure |
| Evaluation integration | Benchmark that same decoder path and retain all controls | New complete runs, rotated control order, raw samples, full file sizes, preparation cost and source revision |
| GPU research candidate | Address a measured stage-3 prior or synthesis bottleneck | Distinct hypothesis and prior-art check, exactness on real files, held-out gains against the integrated strong controls |

Keep each change small enough to review. Attach its meaningful tests to the behavior change. A new test file or new result directory alone does not satisfy a revision.

## Release gates

- Original baseline and overlap manifests still verify; checkpoint and upstream revision remain fixed.
- The user-facing encode/decode path works outside the test runner and on photos outside the repository.
- Fresh-process decoding requires only the compressed file and declared runtime/model dependencies.
- Selected binary plus overlap is tested through the shared runtime. Linear/dense/parallel native modes remain controls or research components unless explicitly selected.
- Exact residual/index/latent/reconstruction parity is checked through the adapter; saved-image serialization is checked separately.
- Full Kodak/CLIC integration fails on missing prerequisites instead of skipping to green.
- Tests obtain archived real fixtures through documented verified artifacts, rather than undocumented personal `results/` state.
- Performance is measured on the shared runtime, including all applicable policy/dispatch costs. I/O and preparation inclusion/exclusion are explicit.
- A revision is promotable only with its source ID and evidence. Independent session repeats remain required before general performance claims.

## Research boundary

Entropy-stream allocation is deferred because the present controls show small remaining full-model gains. Current development profiles point to stage-3 probability prediction and synthesis. First establish strong generic GPU controls; a research contribution must then show a distinct method and a reproducible advantage. Neither a thin application wrapper nor generic compilation alone establishes novelty.
