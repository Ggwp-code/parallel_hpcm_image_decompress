# Shared Codec Integration Progress

See the [integration contract](../../NEXT_INTEGRATION.md) and [final evidence](../../shared-codec-evidence.md).

- Spec approved by user: start the changes in NEXT_INTEGRATION.md.
- Source baseline: b556b996a6509b200c3c7bc4723d067dfd7bcb2f, baseline/hpcm-foundation-2026-11-06.
- Feature branch: feat/shared-codec-runtime; baseline main remains unchanged.
- Baseline verification: 25 unit checks passed before edits.
- Pre-flight: Task 1 produces CodecSession.decode/encode_file, which Task 2's evaluator calls. NativeRuntime gains only extension injection; original coder and overlap methods stay preserved. Audit mode invokes the existing actual evidence capture under the same backend context. Task 2's report namespace handling must preserve legacy source snapshots.
- Ruling: operate in the current feature checkout because runtime assets and active IDE paths are rooted here. No additional worktree or artifact copy; user authorization is to execute the prepared integration.
- Task 1: in progress. Tests first, real images and saved files, no decoder mocks.

## Task 1: runtime and ordinary commands

- RED: external real-JPEG encode CLI failed because hpcm_codec did not exist; session setup failed for the same missing public API.
- Implemented hpcm_codec.CodecSession, explicit artifact paths, fixed checkpoint digest, binary native injection, existing HPCMB001 files, audit mode, scoped backend activation and one-operation gate.
- File commands save compressed files/PNG, refuse overwrite, report setup/full operation/synchronized decode separately, and expose upstream/native-serial/native-overlap.
- Installed editable hpcm-codec 0.1.0 with no dependency changes or network fetches.
- GREEN: five public acceptance groups passed in 91.879 seconds. They exercise all 24 Kodak and eight native CLIC files, exact 12-step/index/latent/tensor parity across three backends, saved PNG pixels, corruption/profile checks, interrupted real decode and file protection.
- External JPEG test uses a real photograph crop with odd dimensions, deletes the source, then decodes in a fresh process from copied packages containing no docs/data/results. Artifact locations are explicit; the decoded pixels match original HPCM.
- Existing 25 unit checks and both preserved reference manifests pass.
- No benchmark result is inferred from these tests. Task 2 will route the evaluator through this public path and add verified artifact restoration.

- Task 1: complete, commit 97be87f.

## Task 2: artifacts and evaluation

- RED: actual archive restoration failed because the command did not exist. Actual-source namespaced snapshot verification failed under the legacy flat-only analyzer.
- GREEN: restore script restored all 334 actual archived files into a fresh root, verified them, rejected a changed real compressed file without overwrite, and rejected a symlink outside the root.
- Evaluator now uses public encode_file and decode for ordinary files, audit mode and all timed controls. Header parsing/gating/context dispatch are included. It records the exact source commit, refuses uncommitted runtime source, and snapshots both source packages. Study selection is optional; binary is a declared runtime configuration.
- Historical flat snapshots remain supported. New namespaced snapshots are verified against metadata. Existing artifact/result directories remain untouched.
- Current unit suite: 28 passing checks, including restoration and actual-source relocation. Independent whole-change review is running before release benchmarks.

## Review fix: malformed original-coder payloads

- Whole-change review found the preserved upstream native decoder reads unbounded payload memory. A checksum-valid container alone does not prove valid entropy streams.
- RED reproduced through isolated actual-photo CLI children: original main streams truncated to both 1 and 8 bytes, with recomputed valid container checksums, incorrectly returned success and wrote PNGs.
- Fix: all session modes prepare the bounded binary backend. A new immutable file is fully decoded/validated by that backend before it reaches the preserved upstream coder. Only one successful file identity is cached; no reconstructed output is cached. Failed preflight never reaches upstream. Original source remains untouched.
- Initial upstream file latency includes bounded preflight; repeated upstream calls still execute full original decoding. The evaluator warms up this file validation before measuring, and metadata explicitly records the policy. Native serial/overlap behavior is unchanged.
- Ruling: upstream mode also requires the bounded stage coder. This changes the earlier implementation-only dependency note, not the user contract; it provides useful malformed-file rejection without rewriting preserved source or adding per-step validation overhead to clean reference timing.
- Earlier complete 19-group integration passed before this review fix; final 20-group suite will be rerun after the targeted regression passes. Do not treat the earlier pass as final post-fix proof.

- Targeted malformed-stream regression passed in 6.990 seconds after the fix. Independent review confirmed the safeguard and found no further P1/P2 issues.
- Final post-fix suite passed: 28 unit checks and all 20 required real-photograph integration groups, 205.837 seconds, no skips. This supersedes the earlier pre-fix 19-group run.
- Fixture verification confirms all 334 archived files and both preserved source/result manifests unchanged.
- Task 2: complete, ready to record. Task 3 release measurements are next; the evaluator requires committed runtime source before clean timing.

## Task 3: release measurements

- Task 2 committed as 62049c7. Runtime source is now committed and the working tree was clean before measurement.
- Full integrated Kodak run started: session 72001, `results/shared-codec-kodak-v1`, 24 photos, three backends, 10 warm-ups and 30 clean exact-checked decodes per photo/backend. Historical v3 is recorded only as the binary-selection identity.
- No code changes should occur while release measurement guards are active. Progress/evidence documentation may be updated without changing runtime bytes.

- Integrated Kodak session 72001 completed. All 2160 timed outputs exact; final source/native guards and full metadata/snapshot/file/raw-sample analysis passed. Source revision 62049c7. Held-out overlap speedup 1.050395×, latency reduction 4.797677%; native serial speedup 1.042224×.
- Full native CLIC run started in session 30629, `results/shared-codec-clic-v1`. Same source/runtime and three controls, all eight preselected native images. No runtime source edits during measurement.
- Functional/revision evidence documented in `docs/shared-codec-evidence.md`; CLIC result intentionally pending until completion.

- Integrated native CLIC session 30629 completed: all eight selected native images and 720 exact timed outputs. Final source/native guards and metadata/snapshot/file/raw-sample analysis passed. Held-out native-overlap speedup 1.047115× (4.499503% lower latency); native serial 1.037877×.
- Both complete integrated datasets total 2880 exact measured outputs on source revision 62049c7. These retain the foundation's modest relative benefit while providing one usable shared runtime, not a new algorithmic result.
- Installed hpcm-codec invoked normally from /tmp produced artifacts/examples/shared-codec/kodim01.png. Its saved pixels and compressed bytes match preserved original outputs. Actual cold setup/first-decode costs are disclosed separately from warmed benchmark numbers.
- Task 3: functional checks, full measured sessions and independent review complete. Source code remained fixed throughout timing. Remaining work in this turn is recording the evidence inventory and documentation revision.

- Task 3: complete. Both reports and all 2880 timed outputs are verified, installed CLI example matches preserved output, and a 104-file evidence archive is digest-verified. Registry: docs/revisions/2026-11-06-shared-codec.json.
- Ruling: keep feat/shared-codec-runtime as the local reviewed implementation branch; do not merge/publish an unrequested remote change. The baseline tag/main remains preserved. The final documentation/evidence commit does not alter runtime bytes measured at 62049c7.
- Work outstanding belongs to future research: independent-session/device generalization and a distinct GPU optimization method. No such result is claimed by this integration.
