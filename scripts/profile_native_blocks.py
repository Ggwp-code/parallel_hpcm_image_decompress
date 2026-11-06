"""Diagnose GPU module spans on two fixed development photographs.

This is a separate instrumented diagnostic, never a clean latency benchmark.
It uses saved real files and compares the full result against original decoding.
"""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hpcm_bench.baseline import crop_image, load_model, profile_annotations
from hpcm_bench.bitstream import unpack_bitstream
from hpcm_bench.native_runtime import NativeRuntime, native_backend
from hpcm_bench.protocol import sha256_file
from hpcm_bench.stage_corpus import verify_working
from hpcm_bench.stage_study import provenance
from hpcm_bench.validation import decode_evidence, verify_checkpoint
from hpcm_bench.variants import decoder_variant


def summarize_regions(events):
    groups = {}
    for event in events:
        name = event.get('name', '')
        if event.get('ph') == 'X' and event.get('cat') == 'gpu_user_annotation' and name.startswith('hpcm.'):
            groups.setdefault(name, []).append(event)
    result = {}
    for name, spans in groups.items():
        # cuDNN may annotate auxiliary streams with the same external call ID.
        # Count each call once and take interval unions instead of summing
        # nested/concurrent annotation durations from multiple CUDA streams.
        intervals = sorted((event['ts'], event['ts'] + event['dur']) for event in spans)
        start, end = intervals[0]
        total = 0
        for left, right in intervals[1:]:
            if left > end:
                total += end - start
                start, end = left, right
            else:
                end = max(end, right)
        total += end - start
        result[name] = {'calls': len({event['args']['External id'] for event in spans}),
                        'gpu_annotation_union_ms': total / 1000}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--clic-run', required=True, type=Path)
    parser.add_argument('--study', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    import torch
    from torch.profiler import ProfilerActivity, profile, record_function
    verify_working()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    checkpoint = ROOT / 'checkpoints/hpcm-base-mse-0.0067.pth.tar'
    digest = verify_checkpoint(ROOT, checkpoint)
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    model = load_model(ROOT / 'third_party/lic-hpcm', checkpoint, ROOT / '.runtime/hpcm-native')
    runtime = NativeRuntime(model, json.loads(args.study.read_text())['selected_lookup'])
    initial = provenance(runtime.backend)
    rows = [json.loads((ROOT / 'results/native-full-v1/photo-00.json').read_text())]
    clic = json.loads((args.clic_run / 'report.json').read_text())
    rows += [next(row for row in clic['images'] if row['split'] == 'development')]
    summaries = []
    for row in rows:
        run = ROOT / 'results/native-full-v1' if row['dataset'] == 'kodak' else args.clic_run
        path = run / row['file']
        if row['split'] != 'development' or sha256_file(path) != row['file_sha256']:
            raise RuntimeError('Diagnostic must use unchanged development files')
        encoded = unpack_bitstream(path.read_bytes(), digest)
        expected = crop_image(decode_evidence(model, encoded)['reconstruction'], row['original_hw']).clone()
        with torch.inference_mode(), native_backend(model, runtime):
            with decoder_variant(model, 'fusion-overlap'):
                for _ in range(10):
                    model.decompress(encoded['strings'], encoded['shape'])
            torch.cuda.synchronize()
            # Place reference annotations outside the scoped execution wrapper
            # so their method restoration cannot remove an active wrapper.
            with profile_annotations(model), decoder_variant(model, 'fusion-overlap', annotate=True):
                with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as trace:
                    with record_function('hpcm.complete_decode'):
                        actual = crop_image(model.decompress(encoded['strings'], encoded['shape'])['x_hat'], row['original_hw'])
                        torch.cuda.synchronize()
            if not torch.equal(actual, expected):
                raise RuntimeError('Instrumented decode changed the photograph reconstruction')
        trace_path = output / f"{row['dataset']}-trace.json"
        trace.export_chrome_trace(str(trace_path))
        events = json.loads(trace_path.read_text())['traceEvents']
        groups = summarize_regions(events)
        summary = {'image': row['image'], 'dataset': row['dataset'], 'split': row['split'],
                   'file_sha256': row['file_sha256'], 'exact_reconstruction': True, 'regions': groups}
        summaries.append(summary)
        print(json.dumps(summary, indent=2), flush=True)
    verify_working()
    if initial != provenance(runtime.backend):
        raise RuntimeError('Native implementation changed during diagnostic')
    report = {'scope': 'one instrumented decode per fixed development image; per-region unions across CUDA streams; different regions can overlap and are not additive kernel costs or speedup estimates',
              'script_sha256': sha256_file(Path(__file__)), 'provenance': initial, 'images': summaries}
    (output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
