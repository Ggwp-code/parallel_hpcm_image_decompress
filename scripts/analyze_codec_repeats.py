"""Validate independent completed codec sessions and summarize paired ratios.

Raw decode samples stay in their original session. Each split first forms a
geometric mean of same-image control/candidate median ratios within a session;
the repeated-session summary reports the median and range of those means.
"""

import argparse
import json
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hpcm_bench.native_analysis import NAMES, analyze
from hpcm_bench.bitstream import unpack_bitstream
from hpcm_bench.measurement import ENVIRONMENT_KEYS
from hpcm_bench.protocol import sha256_file

SPLITS = ('development', 'reporting')
COMPARISONS = {
    'native_serial_vs_upstream': ('upstream', 'native-serial'),
    'native_overlap_vs_upstream': ('upstream', 'native-overlap'),
    'native_overlap_vs_native_serial': ('native-serial', 'native-overlap'),
}
IDENTITY_FIELDS = (
    'dataset', 'expected_images', 'source_revision', 'implementation_sha256',
    'manifest_sha256', 'checkpoint_sha256', 'provenance', 'reference_native',
    'python_version', 'torch_version', 'cuda_version', 'platform', 'hardware',
    'cpu_affinity', 'lookup', 'threads', 'environment', 'numerical_settings',
    'omp_wait_policy', 'omp_dynamic', 'decoder_entrypoint',
    'upstream_validation', 'timing_protocol',
)


def _read_object(path):
    try:
        value = json.loads(path.read_text())
    except (OSError, ValueError) as error:
        raise ValueError(f'Cannot read complete session metadata: {path}') from error
    if not isinstance(value, dict):
        raise ValueError(f'Complete session metadata must be an object: {path}')
    return value


def _require_fields(value, fields, label):
    missing = [key for key in fields if key not in value or value[key] in (None, '', {}, [])]
    if missing:
        raise ValueError(f'Session identity missing {label}: {", ".join(missing)}')


def _validate_identity(metadata, report, dataset):
    _require_fields(metadata, [key for key in IDENTITY_FIELDS if key not in ('omp_wait_policy', 'omp_dynamic')], 'fields')
    if any(key not in metadata for key in ('omp_wait_policy', 'omp_dynamic')):
        raise ValueError('Session identity missing recorded OpenMP settings')
    if metadata['dataset'] != dataset:
        raise ValueError('Session identity dataset differs from the requested dataset')
    for key, fields in [
        ('hardware', ('cpu_model', 'gpu_name', 'gpu_uuid', 'driver_version')),
        ('threads', ('torch_num_threads', 'torch_num_interop_threads')),
        ('numerical_settings', ('deterministic_algorithms', 'cudnn_benchmark',
                                'cudnn_deterministic', 'cudnn_allow_tf32',
                                'cuda_matmul_allow_tf32')),
    ]:
        if not isinstance(metadata[key], dict):
            raise ValueError(f'Session identity {key} must be an object')
        # False is a meaningful recorded numerical setting.
        _require_fields(metadata[key], fields, key)
    if any(type(value) is not int or value < 1 for value in metadata['threads'].values()):
        raise ValueError('Session identity thread counts must be positive integers')
    if any(type(value) is not bool for value in metadata['numerical_settings'].values()):
        raise ValueError('Session identity numerical settings must be explicit booleans')
    if not isinstance(metadata['manifest_sha256'], dict):
        raise ValueError('Session identity manifest digests must be an object')
    environment = metadata['environment']
    if not isinstance(environment, dict) or any(key not in environment for key in ENVIRONMENT_KEYS):
        raise ValueError('Session identity missing explicit environment settings (use null for unset)')
    if any(value is not None and not isinstance(value, str) for value in environment.values()):
        raise ValueError('Session identity environment settings must be strings or null')
    if environment['OMP_WAIT_POLICY'] != metadata['omp_wait_policy'] or environment['OMP_DYNAMIC'] != metadata['omp_dynamic']:
        raise ValueError('Session identity OpenMP settings disagree with environment')
    protocol = metadata['timing_protocol']
    required_protocol = {
        'backends': NAMES, 'warmup_per_backend': 10, 'rounds': 6,
        'samples_per_round': 5, 'order': 'rotating',
        'timer': 'perf_counter_ns', 'synchronization': 'cuda-before-and-after',
    }
    if not isinstance(protocol, dict) or any(protocol.get(key) != value for key, value in required_protocol.items()):
        raise ValueError('Session identity timing protocol differs from complete rotated controls')
    if not protocol.get('scope') or report.get('scope') != protocol['scope']:
        raise ValueError('Session identity timing scope disagrees with completed report')
    expected_checkpoint = _read_object(ROOT / 'results/baseline/report.json')['checkpoint_sha256']
    if metadata['checkpoint_sha256'] != expected_checkpoint:
        raise ValueError('Session identity checkpoint differs from the preserved baseline')


def _ratio_summary(values):
    return {'median': statistics.median(values), 'min': min(values), 'max': max(values)}


def _validate_integration_record(row, run, checkpoint_sha256):
    """Require recorded encoder audits and metadata tied to the actual file."""
    audit = row.get('encoded_audit')
    exact_flags = ('exact_residuals_and_indices', 'exact_latents', 'exact_reconstruction')
    if (not isinstance(audit, dict) or type(audit.get('entropy_calls')) is not int
            or audit['entropy_calls'] != 12 or any(audit.get(key) is not True for key in exact_flags)):
        raise ValueError('Complete encoded audit requires 12 entropy calls and every exactness flag true')
    metadata = row.get('public_encode_metadata')
    if (not isinstance(metadata, dict) or metadata.get('operation') != 'encode'
            or metadata.get('checkpoint_sha256') != checkpoint_sha256):
        raise ValueError('Coherent public encode operation and checkpoint metadata are required')
    blob = (run / row['file']).read_bytes()
    encoded = unpack_bitstream(blob, checkpoint_sha256)
    expected = {'original_hw': list(encoded['original_hw']),
                'padded_hw': list(encoded['padded_hw']), 'container_bytes': len(blob),
                'payload_bytes': sum(map(len, encoded['strings']))}
    for key, value in expected.items():
        if metadata.get(key) != value or (key != 'payload_bytes' and row.get(key) != value):
            raise ValueError(f'Incoherent public encode {key}: metadata and row must match the actual file')
        if key.endswith('_bytes') and type(metadata[key]) is not int:
            raise ValueError(f'Coherent public encode {key} must be an integer')


def _session_ratios(rows):
    result = {}
    for split in SPLITS:
        per_image = []
        for row in rows:
            if row['split'] != split:
                continue
            if set(row['variants']) != set(NAMES):
                raise ValueError('Complete same-session control and candidate backends are required')
            ratios = {key: row['variants'][control]['median_ms'] / row['variants'][candidate]['median_ms']
                      for key, (control, candidate) in COMPARISONS.items()}
            per_image.append({'image': row['image'], 'ratios': ratios})
        if not per_image:
            raise ValueError(f'Complete {split} split is required')
        result[split] = {'images': len(per_image), 'per_image': per_image,
                         'ratios': {key: statistics.geometric_mean(item['ratios'][key] for item in per_image)
                                    for key in COMPARISONS}}
    return result


def summarize_sessions(runs: list[Path], dataset: str) -> dict:
    """Fail closed before treating runs as three independent comparable sessions."""
    if dataset not in ('kodak', 'clic'):
        raise ValueError('Unknown dataset; choose kodak or clic')
    directories = [Path(run).resolve() for run in runs]
    if len(set(directories)) != len(directories):
        raise ValueError('duplicate resolved session directory')
    for directory in directories:
        if not all((directory / filename).is_file() for filename in ('run.json', 'report.json')):
            raise ValueError(f'A complete session requires run.json and report.json: {directory}')
    loaded = [(directory, _read_object(directory / 'run.json'), _read_object(directory / 'report.json'))
              for directory in directories]
    for directory, metadata, report in loaded:
        for key, value in metadata.items():
            if report.get(key) != value or key not in report:
                raise ValueError(f'Session identity {key} differs between run and report: {directory}')
    if loaded:
        reference = loaded[0][1]
        for directory, metadata, _ in loaded[1:]:
            for key in IDENTITY_FIELDS:
                if metadata.get(key) != reference.get(key):
                    raise ValueError(f'Session identity {key} differs across runs: {directory}')
    digests = [sha256_file(directory / 'report.json') for directory in directories]
    if len(set(digests)) != len(digests):
        raise ValueError('duplicate completed report digest; copied reports are not independent sessions')
    if len(directories) < 3:
        raise ValueError('Repeated evidence requires at least three complete unique sessions')

    sessions, session_ratios = [], []
    for (directory, metadata, report), digest in zip(loaded, digests):
        _validate_identity(metadata, report, dataset)
        # This verifies baseline/source snapshots, all real files, fixed manifest,
        # complete rounds, exactness flags and summaries against raw samples.
        checked = analyze(directory, dataset)
        if not checked['source_run_completed'] or not checked['final_provenance_guard_executed']:
            raise ValueError(f'A complete final provenance guard is required: {directory}')
        if metadata['manifest_sha256'].get(dataset) != checked['manifest_sha256']:
            raise ValueError('Session identity manifest differs from the fixed workload')
        if checked['source_snapshot_sha256'] != metadata['implementation_sha256']:
            raise ValueError('Session identity source snapshot differs from implementation')
        for row in report['images']:
            _validate_integration_record(row, directory, metadata['checkpoint_sha256'])
        identity = {'directory': str(directory), 'report_sha256': digest}
        sessions.append({**identity, 'analysis': checked,
                         'observations': {key: value for key, value in report.items()
                                          if key not in (*IDENTITY_FIELDS, 'images', 'summary', 'separate_profiles', 'scope')},
                         'gpu_observations': [{'image': row['image'], 'before': row.get('gpu_before'),
                                               'after': row.get('gpu_after')} for row in report['images']]})
        session_ratios.append({**identity, 'by_split': _session_ratios(report['images'])})

    summaries = {}
    for split in SPLITS:
        regressions = []
        first_images = session_ratios[0]['by_split'][split]['per_image']
        per_session_images = [{row['image']: row['ratios'] for row in session['by_split'][split]['per_image']}
                              for session in session_ratios]
        for image in first_images:
            path = image['image']
            for comparison in COMPARISONS:
                values = [images[path][comparison] for images in per_session_images]
                if any(value < 1 for value in values):
                    regressions.append({'image': path, 'comparison': comparison,
                                        'session_ratios': values, **_ratio_summary(values),
                                        'regression_sessions': [index + 1 for index, value in enumerate(values) if value < 1]})
        summaries[split] = {'images': len(first_images), 'sessions': len(sessions),
                            'ratios': {key: _ratio_summary([session['by_split'][split]['ratios'][key]
                                                          for session in session_ratios]) for key in COMPARISONS},
                            'per_image_regressions': regressions}
    return {'dataset': dataset, 'identity': {key: loaded[0][1][key] for key in IDENTITY_FIELDS},
            'sessions': sessions, 'session_ratios': session_ratios, 'summary_by_split': summaries,
            'ratio_direction': 'control median latency / candidate median latency; below 1 is a regression',
            'sample_semantics': 'Per-image paired ratios, then per-session split geometric means; median/min/max across sessions. Raw decode samples are not pooled.',
            'uncertainty': 'Observed session range only; no confidence interval is inferred from three sessions.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', required=True, choices=['kodak', 'clic'])
    parser.add_argument('--runs', required=True, nargs='+', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    report = summarize_sessions(args.runs, args.dataset)
    with args.output.open('x') as target:
        target.write(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report['summary_by_split'], indent=2))


if __name__ == '__main__':
    main()
