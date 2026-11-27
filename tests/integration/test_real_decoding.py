"""Required CUDA integration using actual photographs and saved rANS files.

Run explicitly: .venv/bin/python -m unittest discover -s tests/integration -v
Missing data, native coder or GPU is a failure, not a skipped success.
"""

import json
from pathlib import Path
import shutil
import tempfile
import unittest

import numpy as np
from PIL import Image
import torch

from hpcm_bench.baseline import audit_roundtrip, crop_image, load_model, pad_image
from hpcm_bench.bitstream import pack_bitstream, unpack_bitstream
from hpcm_bench.protocol import sha256_file
from hpcm_bench.validation import assert_evidence, decode_evidence, verify_baseline, verify_checkpoint
from hpcm_bench.evaluate import profile_overlap
from hpcm_bench.variants import decoder_variant

ROOT = Path(__file__).resolve().parents[2]


class RealPhotographTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        if torch.get_num_interop_threads() != 1:
            torch.set_num_interop_threads(1)
        verify_baseline(ROOT)
        cls.images = json.loads((ROOT / 'docs/kodak-manifest.json').read_text())['images']
        if len(cls.images) != 24:
            raise RuntimeError('Real integration requires the complete 24-image manifest')
        cls.checkpoint = ROOT / 'checkpoints/hpcm-base-mse-0.0067.pth.tar'
        cls.digest = verify_checkpoint(ROOT, cls.checkpoint)
        cls.model = load_model(ROOT / 'third_party/lic-hpcm', cls.checkpoint, ROOT / '.runtime/hpcm-native')

    def photograph(self, item):
        path = ROOT / item['path']
        self.assertEqual(sha256_file(path), item['sha256'])
        with Image.open(path) as source:
            array = np.array(source.convert('RGB'), copy=True)
        return torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0).float().cuda() / 255

    def exercise_file(self, original):
        padded = pad_image(original)
        encoded, audit = audit_roundtrip(self.model, padded)
        self.assertTrue(audit['exact_latents'])
        blob = pack_bitstream(encoded, original.shape[-2:], padded.shape[-2:], self.digest)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'photograph.hpcm'
            path.write_bytes(blob)
            restored = unpack_bitstream(path.read_bytes(), self.digest)
            self.assertEqual(restored['strings'], encoded['strings'])
            self.assertEqual(restored['shape'], tuple(encoded['shape']))
            self.assertEqual(restored['original_hw'], tuple(original.shape[-2:]))
            self.assertGreater(path.stat().st_size, sum(map(len, encoded['strings'])))
            reference = decode_evidence(self.model, restored)
            for name in ['deferred-serial', 'fusion-overlap']:
                with self.subTest(variant=name), decoder_variant(self.model, name):
                    for _ in range(2):
                        assert_evidence(reference, decode_evidence(self.model, restored))
            assert_evidence(reference, decode_evidence(self.model, restored))
            self.assertEqual(tuple(crop_image(reference['reconstruction'], restored['original_hw']).shape), tuple(original.shape))
        return blob

    def test_all_24_real_photographs_decode_exactly_from_files(self):
        for item in self.images:
            with self.subTest(image=item['path']):
                self.exercise_file(self.photograph(item))

    def test_real_photograph_with_odd_dimensions(self):
        original = self.photograph(self.images[2])[..., :-1, :-3]
        self.assertEqual(original.shape[-2] % 2, 1)
        self.assertEqual(original.shape[-1] % 2, 1)
        self.exercise_file(original)

    def test_fresh_decoder_loads_a_real_file_without_encoder_state(self):
        # Catch hidden reliance on masks/state populated by the encoder instance.
        original = self.photograph(self.images[7])
        padded = pad_image(original)
        with torch.inference_mode():
            encoded = self.model.compress(padded)
        reference = decode_evidence(self.model, encoded)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'saved-photograph.hpcm'
            path.write_bytes(pack_bitstream(encoded, original.shape[-2:], padded.shape[-2:], self.digest))
            restored = unpack_bitstream(path.read_bytes(), self.digest)
            fresh = load_model(ROOT / 'third_party/lic-hpcm', self.checkpoint, ROOT / '.runtime/hpcm-native')
            # This model has never encoded an image. It receives only file data.
            with decoder_variant(fresh, 'fusion-overlap'):
                assert_evidence(reference, decode_evidence(fresh, restored))

    def test_corrupt_and_wrong_profile_files_are_rejected(self):
        original = self.photograph(self.images[0])
        padded = pad_image(original)
        with torch.inference_mode():
            encoded = self.model.compress(padded)
        blob = pack_bitstream(encoded, original.shape[-2:], padded.shape[-2:], self.digest)
        damaged_payload = bytearray(blob)
        damaged_payload[-1] ^= 1
        for bad in [blob[:20], blob[:-1], blob + b'trailing', b'BADMAGIC' + blob[8:], bytes(damaged_payload)]:
            with self.subTest(length=len(bad)), self.assertRaises(ValueError):
                unpack_bitstream(bad, self.digest)
        with self.assertRaisesRegex(ValueError, 'checkpoint'):
            unpack_bitstream(blob, '00' * 32)
        bad_geometry = bytearray(blob)
        bad_geometry[8:12] = (0).to_bytes(4, 'big')
        with self.assertRaisesRegex(ValueError, 'geometry'):
            unpack_bitstream(bytes(bad_geometry), self.digest)

    def test_variant_restores_model_after_exception(self):
        originals = [module.forward for module in [self.model.attn_s1, self.model.attn_s2, self.model.attn_s3]]
        original_decoder = self.model.decompress_symbols
        original = self.photograph(self.images[1])
        with torch.inference_mode():
            encoded = self.model.compress(pad_image(original))
        reference = decode_evidence(self.model, encoded)
        def interrupt(*_args):
            raise RuntimeError('interrupted actual decode')
        for point in [self.model.attn_s1, self.model.g_s]:
            hook = point.register_forward_hook(interrupt)
            try:
                with self.assertRaisesRegex(RuntimeError, 'interrupted actual decode'):
                    with torch.inference_mode(), decoder_variant(self.model, 'fusion-overlap'):
                        self.model.decompress(encoded['strings'], encoded['shape'])
            finally:
                hook.remove()
            for module, forward in zip([self.model.attn_s1, self.model.attn_s2, self.model.attn_s3], originals):
                self.assertEqual(module.forward, forward)
            self.assertEqual(self.model.decompress_symbols, original_decoder)
            self.assertNotIn('_hpcm_execution_variant', self.model.__dict__)
            assert_evidence(reference, decode_evidence(self.model, encoded))
        with decoder_variant(self.model, 'fusion-overlap'):
            assert_evidence(reference, decode_evidence(self.model, encoded))
        assert_evidence(reference, decode_evidence(self.model, encoded))

    def test_replaced_checkpoint_is_rejected_before_model_loading(self):
        with tempfile.TemporaryDirectory() as temp:
            altered = Path(temp) / 'altered-checkpoint.pth.tar'
            shutil.copyfile(self.checkpoint, altered)
            with altered.open('r+b') as stream:
                stream.seek(1024)
                value = stream.read(1)
                stream.seek(1024)
                stream.write(bytes([value[0] ^ 1]))
            with self.assertRaisesRegex(RuntimeError, 'checkpoint'):
                verify_checkpoint(ROOT, altered)

    def test_real_profile_exercises_fusion_and_native_decode_paths(self):
        original = self.photograph(self.images[0])
        with torch.inference_mode():
            encoded = self.model.compress(pad_image(original))
        with tempfile.TemporaryDirectory() as temp:
            trace = profile_overlap(self.model, encoded, original.shape[-2:], Path(temp))
        self.assertEqual(trace['cpu_rans_regions'], 12)
        self.assertEqual(trace['gpu_fusion_regions'], 10)
        self.assertGreater(trace['gpu_fusion_span_ms'], 0)


if __name__ == '__main__':
    unittest.main()
