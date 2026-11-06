"""Instrument the public shared decoder on the fixed development photographs.

This diagnostic preserves raw CPU/CUDA traces. Its instrumented durations are
not clean decoder timings or acceleration evidence.
"""

import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hpcm_codec import CodecSession
from hpcm_bench.native_analysis import verify_run_metadata
from hpcm_bench.protocol import sha256_file, verify_upstream
from hpcm_bench.stage_corpus import verify_working
from hpcm_bench.stage_study import provenance
from hpcm_bench.validation import assert_evidence, verify_checkpoint
from scripts.profile_native_blocks import summarize_regions

MANIFESTS = {'kodak': ROOT / 'docs/kodak-manifest.json',
             'clic': ROOT / 'docs/clic2020-native-manifest.json'}
TARGETS = {'hpcm.g_s': 1, 'hpcm.y_spatial_prior_s3': 6}
CHECKPOINT_SHA256 = '72ebae1ad25bc895d48f958847d867d5a6779a6738989bb69dc2a6d32d83e379'


def _validate_source(run, dataset):
    """Require completed integrated records and their fixed manifest identities."""
    state = verify_run_metadata(run)
    if not state['verified_final_report']:
        raise ValueError('A completed integrated source run is required')
    metadata = json.loads((run / 'run.json').read_text())
    report = json.loads((run / 'report.json').read_text())
    if metadata.get('dataset') != dataset or metadata.get('decoder_entrypoint') != 'hpcm_codec.CodecSession.decode':
        raise ValueError('Source run must use the public shared decoder for its dataset')
    for name, manifest in MANIFESTS.items():
        if metadata.get('manifest_sha256', {}).get(name) != sha256_file(manifest):
            raise ValueError('Source run differs from the fixed manifest')
    manifest = json.loads(MANIFESTS[dataset].read_text())['images']
    manifest = manifest if dataset == 'kodak' else manifest[:8]
    if dataset == 'kodak' and ([item['id'] for item in manifest] != list(range(1, 25)) or
            any(item['split'] != ('development' if item['id'] <= 6 else 'reporting') for item in manifest)):
        raise ValueError('The fixed full Kodak manifest and split are required')
    count, development = (24, 6) if dataset == 'kodak' else (8, 2)
    by_path = {item['path']: item for item in manifest}
    if len(by_path) != count or sum(item['split'] == 'development' for item in manifest) != development:
        raise ValueError('Incomplete fixed photograph manifest')
    rows = report['images']
    if (metadata['expected_images'] != count or len(rows) != count or
            len({row['image'] for row in rows}) != count or {row['image'] for row in rows} != set(by_path)):
        raise ValueError('A complete unique fixed photograph source run is required')
    records = sorted(run.glob('photo-*.json'))
    selected = []
    for record, row in zip(records, rows):
        item = by_path[row['image']]
        if row['dataset'] != dataset or row['split'] != item['split']:
            raise ValueError('Source photograph or split differs from the fixed manifest')
        if row['image_sha256'] != item['sha256'] or row['original_hw'] != item['hw']:
            raise ValueError('Source photograph hash or dimensions differ from the fixed manifest')
        if row['padded_hw'] != [((dimension + 255) // 256) * 256 for dimension in item['hw']]:
            raise ValueError('Source padded dimensions differ from the fixed photograph')
        expected_audit = {'entropy_calls': 12, 'exact_residuals_and_indices': True,
                          'exact_latents': True, 'exact_reconstruction': True}
        if row.get('encoded_audit') != expected_audit:
            raise ValueError('Complete real encoding audit is required')
        if row.get('public_encode_metadata', {}).get('checkpoint_sha256') != CHECKPOINT_SHA256:
            raise ValueError('Source file was not encoded with the fixed checkpoint')
        relative = Path(row['file'])
        if relative.is_absolute() or '..' in relative.parts:
            raise ValueError('Source compressed path must remain inside its run')
        if row['split'] == 'development':
            selected.append((record, row))
    source_paths = [run / 'run.json', run / 'report.json', *records,
                    *(run / row['file'] for row in rows),
                    *sorted((run / 'source-snapshot').rglob('*.py'))]
    identity = {str(path.relative_to(run)): sha256_file(path) for path in source_paths}
    return selected, {'run': str(run), 'sha256': identity,
                      'source_revision': metadata['source_revision'],
                      'implementation_sha256': metadata['implementation_sha256']}


def _implementation():
    paths = [Path(__file__).resolve(), ROOT / 'scripts/profile_native_blocks.py']
    for package in ['hpcm_codec', 'hpcm_bench']:
        paths.extend(sorted((ROOT / package).rglob('*.py')))
    return {str(path.relative_to(ROOT)): sha256_file(path) for path in paths}


@contextmanager
def _module_regions(model):
    """Hooks observe actual module invocations without replacing their forwards."""
    from torch.profiler import record_function
    handles, stacks = [], {}
    counts = {name: 0 for name in TARGETS}
    try:
        for label in TARGETS:
            stack = stacks.setdefault(label, [])

            def before(_module, _inputs, label=label, stack=stack):
                context = record_function(label)
                context.__enter__()
                stack.append(context)
                counts[label] += 1

            def after(_module, _inputs, _output, stack=stack):
                if stack:
                    stack.pop().__exit__(None, None, None)

            module = model.get_submodule(label.removeprefix('hpcm.'))
            handles.append(module.register_forward_pre_hook(before))
            handles.append(module.register_forward_hook(after, always_call=True))
        yield counts
    finally:
        for handle in handles:
            handle.remove()
        for stack in stacks.values():
            while stack:
                stack.pop().__exit__(*sys.exc_info())


def _evidence_hashes(evidence):
    def tensor(value):
        array = value.detach().contiguous().cpu().numpy()
        return {'shape': list(array.shape), 'dtype': str(array.dtype),
                'sha256': hashlib.sha256(array.tobytes()).hexdigest()}
    return {'steps': [{'residuals': tensor(symbols), 'table_indices': tensor(indexes)}
                      for symbols, indexes in evidence['steps']],
            'latents': tensor(evidence['latents']), 'reconstruction': tensor(evidence['reconstruction'])}


def _trace_details(events):
    """Keep kernel arithmetic, annotation spans and host launch gaps distinct."""
    result = {}
    for label in [*TARGETS, 'hpcm.complete_decode']:
        cpu = [e for e in events if e.get('ph') == 'X' and e.get('cat') == 'user_annotation' and e.get('name') == label]
        gpu = [e for e in events if e.get('ph') == 'X' and e.get('cat') == 'gpu_user_annotation' and e.get('name') == label]
        kernels = [e for e in events if e.get('ph') == 'X' and e.get('cat') == 'kernel' and any(
            e['tid'] == span['tid'] and span['ts'] <= e['ts'] and
            e['ts'] + e['dur'] <= span['ts'] + span['dur'] + 0.01 for span in gpu)]
        names = {}
        for event in kernels:
            entry = names.setdefault(event['name'], {'calls': 0, 'kernel_duration_ms': 0.0})
            entry['calls'] += 1
            entry['kernel_duration_ms'] += event['dur'] / 1000
        launches, gaps = [], 0.0
        for span in cpu:
            calls = sorted((e for e in events if e.get('ph') == 'X' and e.get('cat') == 'cuda_runtime' and
                            e.get('name', '').startswith('cudaLaunchKernel') and e['tid'] == span['tid'] and
                            span['ts'] <= e['ts'] <= span['ts'] + span['dur']), key=lambda e: e['ts'])
            launches.extend(calls)
            gaps += sum(max(0, right['ts'] - left['ts'] - left['dur']) for left, right in zip(calls, calls[1:]))
        result[label] = {'cpu_calls': len(cpu), 'cpu_annotation_duration_ms': sum(e['dur'] for e in cpu) / 1000,
                         'kernel_calls': len(kernels), 'kernel_duration_sum_ms': sum(e['dur'] for e in kernels) / 1000,
                         'top_kernels': [{'name': name, **entry} for name, entry in
                                         sorted(names.items(), key=lambda pair: pair[1]['kernel_duration_ms'], reverse=True)[:10]],
                         'cpu_kernel_launch_calls': len(launches),
                         'cpu_kernel_launch_api_ms': sum(e['dur'] for e in launches) / 1000,
                         'cpu_between_kernel_launch_calls_ms': gaps / 1000}
    return result


def profile_development(kodak_run: Path, clic_run: Path, output: Path) -> dict:
    """Validate two complete runs, then profile precisely six Kodak/two CLIC files."""
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(f'Diagnostic output already exists: {output}')
    selected, sources = [], {}
    for dataset, run in [('kodak', kodak_run), ('clic', clic_run)]:
        run = Path(run).resolve()
        rows, source = _validate_source(run, dataset)
        sources[dataset] = source
        selected.extend((run, record, row) for record, row in rows)
    verify_working()
    checkpoint = ROOT / 'checkpoints/hpcm-base-mse-0.0067.pth.tar'
    digest = verify_checkpoint(ROOT, checkpoint)
    upstream = verify_upstream(ROOT / 'third_party/lic-hpcm')
    implementation = _implementation()

    import torch
    from torch.profiler import ProfilerActivity, profile, record_function
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for the real public-decoder diagnostic')
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    session = CodecSession()
    initial = provenance(session.runtime.backend)
    output.mkdir(parents=True, exist_ok=False)
    for name, expected in implementation.items():
        data = (ROOT / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != expected:
            raise RuntimeError(f'Implementation changed before snapshot: {name}')
        snapshot = output / 'source-snapshot' / name
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        with snapshot.open('xb') as target:
            target.write(data)
    summaries = []
    for number, (run, record, row) in enumerate(selected):
        blob = (run / row['file']).read_bytes()
        if hashlib.sha256(blob).hexdigest() != row['file_sha256']:
            raise RuntimeError('Source compressed file changed before profiling')
        reference = session.decode(blob, backend='upstream', audit=True)
        native = session.decode(blob, backend='native-overlap', audit=True)
        assert_evidence(reference.evidence, native.evidence)
        if len(reference.evidence['steps']) != 12 or len(native.evidence['steps']) != 12:
            raise RuntimeError('A complete 12-step real decode audit is required')
        if (list(reference.original_hw) != row['original_hw'] or list(reference.padded_hw) != row['padded_hw'] or
                not torch.equal(reference.image, native.image)):
            raise RuntimeError('Public audited decode differs from the real photograph record')
        audit = {'upstream_entropy_calls': len(reference.evidence['steps']),
                 'native_overlap_entropy_calls': len(native.evidence['steps']),
                 'exact_residuals_and_table_indices': True, 'exact_latents': True,
                 'exact_reconstruction': True, 'evidence': _evidence_hashes(native.evidence)}
        del native
        for _ in range(10):
            session.decode(blob, backend='native-overlap')
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as trace:
            with _module_regions(session.model) as counts:
                with record_function('hpcm.complete_decode'):
                    actual = session.decode(blob, backend='native-overlap')
                    torch.cuda.synchronize()
        if counts != TARGETS or not torch.equal(actual.image, reference.image):
            raise RuntimeError('Instrumented public decode changed module calls or reconstruction')
        audit['instrumented_reconstruction_exact'] = True
        trace_path = output / f"{number:02d}-{row['dataset']}-trace.json"
        trace.export_chrome_trace(str(trace_path))
        events = json.loads(trace_path.read_text())['traceEvents']
        regions = summarize_regions(events)
        for label, count in {**TARGETS, 'hpcm.complete_decode': 1}.items():
            if regions.get(label, {}).get('calls') != count:
                raise RuntimeError(f'Incomplete real GPU annotation events for {label}')
        summary = {'image': row['image'], 'dataset': row['dataset'], 'split': row['split'],
                   'original_hw': row['original_hw'], 'padded_hw': row['padded_hw'],
                   'image_sha256': row['image_sha256'], 'source_record': record.name,
                   'source_record_sha256': sources[row['dataset']]['sha256'][record.name],
                   'file': row['file'], 'file_sha256': row['file_sha256'],
                   'trace': trace_path.name, 'trace_sha256': sha256_file(trace_path),
                   'exact_evidence': True, 'audit': audit, 'regions': regions,
                   'trace_details': _trace_details(events)}
        summaries.append(summary)
        print(json.dumps({'image': row['image'], 'regions': regions}), flush=True)
        del reference, actual, events, trace
    verify_working()
    if (verify_checkpoint(ROOT, checkpoint) != digest or verify_upstream(ROOT / 'third_party/lic-hpcm') != upstream or
            initial != provenance(session.runtime.backend) or _implementation() != implementation):
        raise RuntimeError('Checkpoint, source or native implementation changed during diagnostic')
    for dataset, source in sources.items():
        if _validate_source(Path(source['run']), dataset)[1] != source:
            raise RuntimeError('Source run changed during diagnostic')
    report = {'scope': 'instrumented development diagnostic', 'backend': 'native-overlap',
              'decoder_entrypoint': 'hpcm_codec.CodecSession.decode', 'warmup_per_image': 10,
              'profiled_decodes_per_image': 1, 'sources': sources,
              'checkpoint_sha256': digest, 'upstream_commit': upstream, 'provenance': initial,
              'implementation_sha256': implementation, 'script_sha256': implementation['scripts/profile_codec_blocks.py'],
              'manifest_sha256': {name: sha256_file(path) for name, path in MANIFESTS.items()},
              'session_setup_ms': session.setup_ms, 'torch_version': torch.__version__,
              'cuda_version': torch.version.cuda, 'gpu': torch.cuda.get_device_name(),
              'timing_scope': 'one instrumented synchronized public decode including parsing, operation gate, backend dispatch and crop; setup, audits, warmup, encoding and file I/O excluded',
              'interpretation': 'GPU annotation unions span module work across streams; regions may overlap. Kernel duration sums can overlap across streams and are separate from annotation spans. CPU gaps between launch calls include other host work and synchronization; they are not isolated launch overhead or evidence of graph speedup.',
              'final_provenance_guard_executed': True, 'images': summaries}
    with (output / 'report.json').open('x') as target:
        target.write(json.dumps(report, indent=2, allow_nan=False) + '\n')
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--kodak-run', required=True, type=Path)
    parser.add_argument('--clic-run', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args(argv)
    profile_development(args.kodak_run, args.clic_run, args.output)


if __name__ == '__main__':
    main()
