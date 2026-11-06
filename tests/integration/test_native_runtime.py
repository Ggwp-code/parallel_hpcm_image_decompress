"""Real saved-file model tests for strong serial coder controls."""

from contextlib import nullcontext
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image
import torch

from hpcm_bench.baseline import audit_roundtrip, load_model, pad_image
from hpcm_bench.bitstream import pack_bitstream, unpack_bitstream
from hpcm_bench.native_runtime import NativeRuntime, native_backend
from hpcm_bench.stage_corpus import ROOT, verify_working
from hpcm_bench.validation import assert_evidence, decode_evidence, verify_checkpoint
from hpcm_bench.variants import decoder_variant


class RealNativeRuntimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        if torch.get_num_interop_threads() != 1:
            torch.set_num_interop_threads(1)
        verify_working()
        checkpoint = ROOT / 'checkpoints/hpcm-base-mse-0.0067.pth.tar'
        cls.digest = verify_checkpoint(ROOT, checkpoint)
        cls.model = load_model(ROOT / 'third_party/lic-hpcm', checkpoint, ROOT / '.runtime/hpcm-native')
        cls.runtime = NativeRuntime(cls.model, 'lut')
        cls.originals = {name: getattr(cls.model, name) for name in cls.runtime.buffers}

    def test_all_real_kodak_files_preserve_neural_decoding(self):
        report = json.loads((ROOT / 'results/overlap-kodak-v1/report.json').read_text())
        for item in report['images']:
            encoded = unpack_bitstream((ROOT / 'results/overlap-kodak-v1' / item['file']).read_bytes(), self.digest)
            reference = decode_evidence(self.model, encoded)
            for overlap in [False, True]:
                with self.subTest(photo=item['id'], overlap=overlap), native_backend(self.model, self.runtime):
                    with decoder_variant(self.model, 'fusion-overlap') if overlap else nullcontext():
                        assert_evidence(reference, decode_evidence(self.model, encoded))
            for name, original in self.originals.items():
                self.assertIs(getattr(self.model, name), original)

    def test_selected_native_resolution_clic_files_without_resizing(self):
        selected = json.loads((ROOT / 'docs/clic2020-native-manifest.json').read_text())['images'][:8]
        self.assertEqual(len(selected), 8)
        for item in selected:
            with self.subTest(photo=item['member']):
                with Image.open(ROOT / item['path']) as image:
                    array = np.array(image.convert('RGB'), copy=True)
                self.assertEqual(list(array.shape[:2]), item['hw'])
                original = torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0).float().cuda() / 255
                padded = pad_image(original)
                encoded, audit = audit_roundtrip(self.model, padded)
                self.assertTrue(audit['exact_reconstruction'])
                with tempfile.TemporaryDirectory() as temp:
                    path = Path(temp) / 'native-photograph.hpcm'
                    path.write_bytes(pack_bitstream(encoded, original.shape[-2:], padded.shape[-2:], self.digest))
                    encoded = unpack_bitstream(path.read_bytes(), self.digest)
                    reference = decode_evidence(self.model, encoded)
                    with native_backend(self.model, self.runtime), decoder_variant(self.model, 'fusion-overlap'):
                        assert_evidence(reference, decode_evidence(self.model, encoded))

    def test_native_factory_and_buffers_restore_after_real_decode_failure(self):
        import sys
        entropy = sys.modules['src.entropy_models']
        factory = entropy.ubransDecoder
        path = ROOT / 'results/overlap-kodak-v1/files/kodim01.hpcm'
        encoded = unpack_bitstream(path.read_bytes(), self.digest)
        def fail(*_args):
            raise RuntimeError('interrupt native runtime decode')
        handle = self.model.attn_s1.register_forward_hook(fail)
        try:
            with self.assertRaisesRegex(RuntimeError, 'interrupt native runtime decode'):
                with torch.inference_mode(), native_backend(self.model, self.runtime):
                    self.model.decompress(encoded['strings'], encoded['shape'])
        finally:
            handle.remove()
        self.assertIs(entropy.ubransDecoder, factory)
        self.assertNotIn('_hpcm_native_backend', entropy.__dict__)
        for name, original in self.originals.items():
            self.assertIs(getattr(self.model, name), original)
        reference = decode_evidence(self.model, encoded)
        with native_backend(self.model, self.runtime):
            assert_evidence(reference, decode_evidence(self.model, encoded))


if __name__ == '__main__':
    unittest.main()
