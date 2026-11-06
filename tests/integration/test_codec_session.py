"""Public codec acceptance on actual photographs, files and fresh processes."""

import gc
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image
import torch

from hpcm_bench.baseline import crop_image, load_model
from hpcm_bench.bitstream import pack_bitstream, unpack_bitstream
from hpcm_bench.stage_corpus import ROOT, verify_working
from hpcm_bench.validation import assert_evidence, decode_evidence

CHECKPOINT = ROOT / 'checkpoints/hpcm-base-mse-0.0067.pth.tar'
DIGEST = '72ebae1ad25bc895d48f958847d867d5a6779a6738989bb69dc2a6d32d83e379'
BACKENDS = ['upstream', 'native-serial', 'native-overlap']


def arguments():
    return ['--checkpoint', str(CHECKPOINT), '--upstream', str(ROOT / 'third_party/lic-hpcm'),
            '--native', str(ROOT / '.runtime/hpcm-native'), '--stage-native', str(ROOT / '.runtime/stage-ans')]


class PublicCodecProcessTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        if torch.get_num_interop_threads() != 1:
            torch.set_num_interop_threads(1)

    def test_checksum_valid_truncated_entropy_is_rejected_by_upstream(self):
        original = unpack_bitstream((ROOT / 'results/overlap-kodak-v1/files/kodim01.hpcm').read_bytes(), DIGEST)
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            for length in [1, 8]:
                with self.subTest(truncated_main_bytes=length):
                    damaged = dict(original, strings=[original['strings'][0][:length], original['strings'][1]])
                    path, output = work / f'bad-{length}.hpcm', work / f'bad-{length}.png'
                    path.write_bytes(pack_bitstream(damaged, original['original_hw'], original['padded_hw'], DIGEST))
                    child = subprocess.run([sys.executable, '-m', 'hpcm_codec', 'decode', str(path), str(output),
                                            '--backend', 'upstream', *arguments()], cwd=work,
                                           env={**os.environ, 'PYTHONPATH': str(ROOT)},
                                           capture_output=True, text=True, timeout=60)
                    self.assertEqual(child.returncode, 2, child.stderr)
                    self.assertIn('rANS', child.stderr)
                    self.assertFalse(output.exists())

    def test_fresh_process_decodes_external_odd_jpeg_without_experiment_tree(self):
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            source, compressed, output = work / 'customer photo.jpg', work / 'photo.hpcm', work / 'decoded.png'
            with Image.open(ROOT / 'data/kodak/kodim01.png') as photograph:
                photograph.crop((11, 7, 742, 502)).save(source, quality=91)
            env = {**os.environ, 'PYTHONPATH': str(ROOT)}
            encoded = subprocess.run([sys.executable, '-m', 'hpcm_codec', 'encode', str(source), str(compressed), *arguments()],
                                     cwd=work, env=env, text=True, capture_output=True, timeout=120)
            self.assertEqual(encoded.returncode, 0, encoded.stderr)
            info = json.loads(encoded.stdout)
            self.assertEqual(info['original_hw'], [495, 731])
            self.assertEqual(info['container_bytes'], compressed.stat().st_size)
            source.unlink()  # Fresh decoder cannot consult the source photograph.
            minimal = work / 'standalone'
            for package in ['hpcm_codec', 'hpcm_bench']:
                shutil.copytree(ROOT / package, minimal / package, ignore=shutil.ignore_patterns('__pycache__'))
            self.assertFalse((minimal / 'results').exists())
            self.assertFalse((minimal / 'docs').exists())
            self.assertFalse((minimal / 'data').exists())
            decoded = subprocess.run([sys.executable, '-m', 'hpcm_codec', 'decode', str(compressed), str(output), *arguments()],
                                     cwd=work, env={**env, 'PYTHONPATH': str(minimal)}, text=True, capture_output=True, timeout=120)
            self.assertEqual(decoded.returncode, 0, decoded.stderr)
            report = json.loads(decoded.stdout)
            self.assertEqual(report['backend'], 'native-overlap')
            self.assertEqual(report['lookup'], 'binary')
            self.assertGreaterEqual(report['operation_ms'], report['decode_ms'])
            model = load_model(ROOT / 'third_party/lic-hpcm', CHECKPOINT, ROOT / '.runtime/hpcm-native')
            expected = decode_evidence(model, unpack_bitstream(compressed.read_bytes(), DIGEST))
            pixels = crop_image(expected['reconstruction'], (495, 731)).clamp(0, 1).mul(255).round().byte()[0].permute(1, 2, 0).cpu().numpy()
            np.testing.assert_array_equal(np.array(Image.open(output)), pixels)
            existing = output.read_bytes()
            refused = subprocess.run([sys.executable, '-m', 'hpcm_codec', 'decode', str(compressed), str(output), *arguments()],
                                     cwd=work, env=env, text=True, capture_output=True, timeout=120)
            self.assertNotEqual(refused.returncode, 0)
            self.assertEqual(output.read_bytes(), existing)
            del model, expected
            gc.collect()
            torch.cuda.empty_cache()


class PublicCodecSessionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from hpcm_codec import CodecSession
        torch.set_num_threads(1)
        if torch.get_num_interop_threads() != 1:
            torch.set_num_interop_threads(1)
        verify_working()
        cls.session = CodecSession()

    def test_all_real_kodak_and_native_clic_files_use_the_public_runtime(self):
        manifest = json.loads((ROOT / 'docs/kodak-manifest.json').read_text())['images']
        manifest += json.loads((ROOT / 'docs/clic2020-native-manifest.json').read_text())['images'][:8]
        self.assertEqual(len(manifest), 32)
        with tempfile.TemporaryDirectory() as directory:
            for number, item in enumerate(manifest):
                with self.subTest(photo=item['path']):
                    path = Path(directory) / f'{number}.hpcm'
                    metadata = self.session.encode_file(ROOT / item['path'], path)
                    self.assertEqual(metadata['original_hw'], item['hw'])
                    self.assertEqual(metadata['container_bytes'], path.stat().st_size)
                    blob = path.read_bytes()
                    expected = decode_evidence(self.session.model, unpack_bitstream(blob, DIGEST))
                    for backend in BACKENDS:
                        decoded = self.session.decode(blob, backend=backend, audit=True)
                        assert_evidence(expected, decoded.evidence)
                        self.assertTrue(torch.equal(decoded.image, crop_image(expected['reconstruction'], item['hw'])))
                    png = Path(directory) / f'{number}.png'
                    self.session.decode_file(path, png)
                    pixels = crop_image(expected['reconstruction'], item['hw']).clamp(0, 1).mul(255).round().byte()[0].permute(1, 2, 0).cpu().numpy()
                    np.testing.assert_array_equal(np.array(Image.open(png)), pixels)
                    del expected, decoded, pixels
                    torch.cuda.empty_cache()

    def test_corruption_and_existing_files_do_not_destroy_user_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            path = work / 'photo.hpcm'
            self.session.encode_file(ROOT / 'data/kodak/kodim01.png', path)
            original = path.read_bytes()
            with self.assertRaises(FileExistsError):
                self.session.encode_file(ROOT / 'data/kodak/kodim02.png', path)
            self.assertEqual(path.read_bytes(), original)
            bad = bytearray(original)
            bad[-1] ^= 1
            path.write_bytes(bad)
            output = work / 'bad.png'
            with self.assertRaisesRegex(ValueError, 'integrity'):
                self.session.decode_file(path, output)
            self.assertFalse(output.exists())
            wrong = bytearray(original)
            wrong[48] ^= 1  # Checkpoint identity starts at byte 48.
            with self.assertRaisesRegex(ValueError, 'checkpoint'):
                self.session.decode(bytes(wrong))

    def test_real_decode_interruption_restores_runtime_and_operation_gate(self):
        path = ROOT / 'results/overlap-kodak-v1/files/kodim01.hpcm'
        blob = path.read_bytes()
        expected = self.session.decode(blob, backend='upstream').image
        def interrupt(*_args):
            raise RuntimeError('public decode interrupted')
        hook = self.session.model.attn_s1.register_forward_hook(interrupt)
        try:
            with self.assertRaisesRegex(RuntimeError, 'public decode interrupted'):
                self.session.decode(blob)
        finally:
            hook.remove()
        self.assertTrue(torch.equal(self.session.decode(blob).image, expected))

    def test_wrong_checkpoint_and_unknown_backend_are_rejected(self):
        from dataclasses import replace
        from hpcm_codec import CodecSession
        with tempfile.TemporaryDirectory() as directory:
            bad = Path(directory) / 'wrong.pth.tar'
            with CHECKPOINT.open('rb') as stream:
                bad.write_bytes(stream.read(1024))
            with self.assertRaisesRegex(ValueError, 'checkpoint'):
                CodecSession(replace(self.session.paths, checkpoint=bad))
        blob = (ROOT / 'results/overlap-kodak-v1/files/kodim01.hpcm').read_bytes()
        with self.assertRaisesRegex(ValueError, 'backend'):
            self.session.decode(blob, backend='unknown')
